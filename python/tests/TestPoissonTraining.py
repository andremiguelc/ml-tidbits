"""Trains the DeterministicGAE model once per repulsion path and compares the latents."""

import math
import time

import torch
import os, sys
# Add parent directory to path to allow imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from embed_models.EmbedModels import C_WristbandGaussianLoss, W2ToStandardNormalSq
from tests.DeterministicGAE import DeterministicGaussianAutoencoder, make_non_gaussian_data

CAL_FIELDS = ("mean_rep", "std_rep", "mean_rad", "std_rad",
              "mean_ang", "std_ang", "mean_mom", "std_mom", "std_total")


def _MakeLoss(path, batch_size, embed_dim, *, n_features, k_modes, calibration_reps):
   """One loss per path, with everything except the repulsion path held equal."""
   kw = dict(reduction="global", lambda_ang=0., k_modes=k_modes,
             calibration_shape=(batch_size, embed_dim), calibration_reps=calibration_reps)
   if path == "poisson":
      kw["n_features"] = n_features
   return C_WristbandGaussianLoss(repulsion=path, **kw)


def _CopyCalibration(dst, src):
   """Give dst the z-score constants of src, so both losses have one scale."""
   for field in CAL_FIELDS:
      setattr(dst, field, getattr(src, field))


def _TrainOne(train, held_out, in_dim, embed_dim, batch_size, n_epochs, lr,
              lambda_rec, lambda_wb, loss_fn, judge, seed, device):
   """Train one model from a fixed seed and score its latents with the shared judge."""
   torch.manual_seed(seed)                      # identical weights and identical batch order
   model = DeterministicGaussianAutoencoder(in_dim, embed_dim).to(device)
   optimiser = torch.optim.Adam(model.parameters(), lr=lr)

   seconds = []
   for _ in range(n_epochs):
      start = time.perf_counter()
      perm = torch.randperm(train.shape[0], device=device)
      for i in range(0, train.shape[0] - batch_size + 1, batch_size):
         batch = train[perm[i:i + batch_size]]
         x_hat, z = model(batch)
         rec = (x_hat - batch).square().mean()
         (lambda_rec * rec + lambda_wb * loss_fn(z).total).backward()
         optimiser.step()
         optimiser.zero_grad()
      if device.type == "cuda":
         torch.cuda.synchronize()
      seconds.append(time.perf_counter() - start)

   with torch.no_grad():
      x_hat, z = model(held_out)
      return dict(seconds=sum(seconds) / len(seconds),
                  mse=float((x_hat - held_out).square().mean()),
                  judge_rep=float(judge._Compute(z)[0]),
                  judge_w2=float(W2ToStandardNormalSq(z)) / float(z.shape[-1]))


def TestPoissonTrainingRun(*,
   in_dim: int = 15, embed_dim: int = 8, n_samples: int = 20_000, batch_size: int = 1024,
   n_epochs: int = 12, lr: float = 3.e-4, lambda_rec: float = 1., lambda_wb: float = 1.,
   n_features: int = 384, k_modes: int = 6, calibration_reps: int = 256,
   seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
   paths: tuple[str, ...] = ("pairwise", "spectral", "poisson"),
):
   """Every path trains the same model from the same weights; one instrument scores them all.

   The judge is the exact pairwise repulsion plus W2 to N(0,I), computed on a held-out split with
   no gradient. No path trains against it, so none grades its own work. Two modes: shared
   calibration puts all three on one loss scale and isolates the gradient, own calibration is
   what a user gets by default. lambda_wb is 1 rather than the 0.1 of DeterministicGAE.py,
   because at 0.1 reconstruction dominates and the paths finish inside each other's spread.
   """
   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   data = make_non_gaussian_data(n_samples, in_dim, seed=42).to(device)
   data = (data - data.mean(dim=0)) / data.std(dim=0).clamp_min(1.e-6)
   n_train = int(0.8 * data.shape[0]) // batch_size * batch_size
   train, held_out = data[:n_train], data[n_train:n_train + batch_size]

   judge = C_WristbandGaussianLoss(repulsion="pairwise", reduction="global", lambda_rad=0.,
                                   lambda_ang=0., lambda_mom=0., calibration_shape=None)
   with torch.no_grad():
      target = float(judge._Compute(torch.randn(batch_size, embed_dim, device=device))[0])

   print(f"TestPoissonTrainingRun: device={device} embed_dim={embed_dim} batch={batch_size} "
         f"epochs={n_epochs} D={n_features} seeds={list(seeds)}")
   print(f"   the judge on a true N(0,I) batch of this size: {target:.6f}   (lower is better)")

   torch.manual_seed(0)
   built = {p: _MakeLoss(p, batch_size, embed_dim, n_features=n_features, k_modes=k_modes,
                         calibration_reps=calibration_reps) for p in paths}
   print(f"   {'path':<10} {'mean_rep':>11} {'std_rep':>10} {'std_total':>11} {'weight on rep':>15}")
   for p in paths:
      f = built[p]
      print(f"   {p:<10} {f.mean_rep:>11.6f} {f.std_rep:>10.6f} {f.std_total:>11.6f} "
            f"{1. / (f.std_rep * f.std_total):>15.1f}")
   # std_rep is identical across paths because _Calibrate floors the variance at sqrt(machine eps)
   # = 3.45e-04, far above the true component variance of about 1e-08. std_total is not floored,
   # so a sampled estimator inflates it and is handed a quieter loss. Shared calibration removes this.
   print("   std_rep is floored by _Calibrate and carries no information; std_total is not, so a")
   print("   sampled path gets a weaker loss. The shared mode below removes that difference.")

   results = {}
   for mode in ("shared calibration", "own calibration"):
      mode_seeds = seeds if mode == "shared calibration" else seeds[:1]
      print(f"\n   -- {mode}, {len(mode_seeds)} seed(s) --")
      print(f"   {'path':<10} {'s/epoch':>9} {'recon MSE':>18} {'judge: exact rep':>22} "
            f"{'W2 to N(0,I)':>20}")
      rows = {}
      for path in paths:
         runs = []
         for seed in mode_seeds:
            torch.manual_seed(1000 + seed)
            loss_fn = _MakeLoss(path, batch_size, embed_dim, n_features=n_features,
                                k_modes=k_modes, calibration_reps=calibration_reps)
            if mode == "shared calibration":
               _CopyCalibration(loss_fn, built["pairwise"])
            runs.append(_TrainOne(train, held_out, in_dim, embed_dim, batch_size, n_epochs, lr,
                                  lambda_rec, lambda_wb, loss_fn, judge, seed, device))

         def stat(key):
            v = torch.tensor([r[key] for r in runs])
            return float(v.mean()), (float(v.std()) if len(runs) > 1 else 0.)
         mse_m, mse_s = stat("mse")
         rep_m, rep_s = stat("judge_rep")
         w2_m, w2_s = stat("judge_w2")
         rows[path] = dict(seconds=stat("seconds")[0], mse=mse_m, judge_rep=rep_m,
                           judge_w2=w2_m, runs=runs)
         print(f"   {path:<10} {rows[path]['seconds']:>9.2f} {mse_m:>11.5f} +- {mse_s:.5f} "
               f"{rep_m:>15.6f} +- {rep_s:.6f} {w2_m:>13.5f} +- {w2_s:.5f}")

      # Paired by seed: each path saw the same weights and the same batches, so differencing seed
      # by seed cancels the seed-to-seed variation, which is larger than the effect it hides.
      if len(mode_seeds) > 1:
         print("   paired, seed by seed (negative favours the first path):")
         for a, b in (("poisson", "spectral"), ("poisson", "pairwise")):
            for key, name in (("judge_rep", "exact rep"), ("judge_w2", "W2")):
               diff = torch.tensor([rows[a]["runs"][i][key] - rows[b]["runs"][i][key]
                                    for i in range(len(mode_seeds))])
               se = float(diff.std()) / math.sqrt(len(mode_seeds))
               print(f"      {a} minus {b}, {name:<10} {float(diff.mean()):>+10.6f} +- {se:.6f} "
                     f"({abs(float(diff.mean()) / se) if se > 0 else float('inf'):.1f} standard "
                     f"errors, {int((diff < 0).sum())} of {len(mode_seeds)} seeds)")
      results[mode] = rows

   for mode, rows in results.items():
      for path, r in rows.items():
         assert math.isfinite(r["mse"]) and math.isfinite(r["judge_rep"]), \
            f"{mode}/{path}: a result is not finite"
   print("   every path trained under both modes and was scored by the same instrument  OK")
   return dict(results=results, target=target)


def RunAll():
   results = {"training": TestPoissonTrainingRun()}
   print("\nALL TESTS PASSED")
   return results


if __name__ == "__main__":
   RunAll()

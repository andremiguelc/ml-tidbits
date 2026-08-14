"""Trains one small autoencoder per repulsion path and scores the latents with one instrument.

Three choices decide whether this measurement says anything.

**The model is small on purpose.** An earlier benchmark put every path behind a convolutional
encoder that took 83% of the step, so the largest speedup any loss could have shown was 1.2x.
Here the network is a two-layer MLP and the batch is above four thousand, so the repulsion term
is a real share of the step. The share is measured and printed, and if it falls under about a
third the run is reporting the MLP, not the loss.

**The judge is not the training kernel.** Every path is scored by ``UniformityMetrics`` on a
held-out split: an energy distance for the direction, a KS distance for the radius, and a
distance correlation between the two. No path trains against any of them, so none grades its
own work. Scoring with the pairwise repulsion instead would hand the pairwise path its own
objective as the exam.

**Wall-clock, not epochs.** A cheaper path takes more steps in the same time, and that is the
whole claim. The score is plotted against seconds as well as against epochs.

Run: python tests/TestFourierTraining.py
"""

import math
import time

import torch
import torch.nn as nn
import os, sys
# Add parent directory to path to allow imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from embed_models.EmbedModels import C_WristbandGaussianLoss, W2ToStandardNormalSq
from tests.DeterministicGAE import make_non_gaussian_data
from tests.UniformityMetrics import ScoreBatch, FormatScore

CAL_FIELDS = ("mean_rep", "std_rep", "mean_rad", "std_rad",
              "mean_ang", "std_ang", "mean_mom", "std_mom", "std_total")

PATHS = ("pairwise", "spectral", "fourier paired", "fourier phase")


def _MakeLoss(path: str, batch_size: int, embed_dim: int, *, n_features: int, k_modes: int,
              calibration_reps: int) -> C_WristbandGaussianLoss:
   """One loss per path, with everything except the repulsion path held equal.

   A path name carries its own knob: ``fourier paired`` picks the variant, ``pairs 4096`` picks
   the number of drawn pairs. Anything else names a repulsion with no knob.
   """
   kw = dict(reduction="global", lambda_ang=0., k_modes=k_modes,
             calibration_shape=(batch_size, embed_dim), calibration_reps=calibration_reps)
   if path.startswith("fourier"):
      kw["n_features"] = n_features
      kw["fourier_variant"] = path.split()[1]
      return C_WristbandGaussianLoss(repulsion="fourier", **kw)
   if path.startswith("pairs"):
      kw["n_pairs"] = int(path.split()[1])
      return C_WristbandGaussianLoss(repulsion="pairs", **kw)
   return C_WristbandGaussianLoss(repulsion=path, **kw)


def _CopyCalibration(dst, src):
   """Give dst the z-score constants of src, so both losses have one scale."""
   for field in CAL_FIELDS:
      setattr(dst, field, getattr(src, field))


def _PairGiB(n: int, itemsize: int = 4) -> float:
   """Rough peak for the pairwise path: it holds several N by N tensors at one time."""
   return 8. * itemsize * float(n) * float(n) / (1024. ** 3)


########################################################################################################################
# The model: small enough that the loss is visible in the step time
########################################################################################################################

def _Mlp(in_dim: int, out_dim: int, hidden: int) -> nn.Sequential:
   return nn.Sequential(nn.Linear(in_dim, hidden), nn.SiLU(),
                        nn.Linear(hidden, hidden), nn.SiLU(),
                        nn.Linear(hidden, out_dim))


class SmallAutoencoder(nn.Module):
   """Two small MLPs. Deterministic and single-pass: one input always gives one latent."""

   def __init__(self, in_dim: int, embed_dim: int, hidden: int = 64):
      super().__init__()
      self.encoder = _Mlp(in_dim, embed_dim, hidden)
      self.decoder = _Mlp(embed_dim, in_dim, hidden)

   def forward(self, x):
      z = self.encoder(x)
      return self.decoder(z), z


def _BuildModel(model: str, in_dim: int, embed_dim: int, hidden: int):
   """The MLP, or the shipping attention-and-flow model.

   ``"mlp"`` is the default because the loss has to be a real share of the step for any speed
   number to mean anything. ``"full"`` is the architecture that ships; use it to confirm that
   the latent geometry behaves the same, and ignore the speed columns while you do, because
   the encoder then takes most of the step. The printed loss share says which case you are in.
   """
   if model == "mlp":
      return SmallAutoencoder(in_dim, embed_dim, hidden)
   if model == "full":
      from tests.DeterministicGAE import DeterministicGaussianAutoencoder
      return DeterministicGaussianAutoencoder(in_dim, embed_dim)
   raise ValueError("model must be 'mlp' or 'full'")


def _CheckShape(model: str, in_dim: int, embed_dim: int, hidden: int) -> None:
   """Refuse the two shapes whose results would not mean what they appear to mean."""
   if embed_dim >= in_dim:
      raise ValueError(
         f"embed_dim={embed_dim} is not below in_dim={in_dim}, so the autoencoder can carry the "
         f"input through untouched and the reconstruction term applies no pressure at all. The "
         f"latent must be a bottleneck. Raise in_dim -- make_non_gaussian_data takes any width -- "
         f"rather than lowering embed_dim, if the point is to test a wide latent.")
   if model == "mlp" and hidden < 2 * embed_dim:
      raise ValueError(
         f"hidden={hidden} is under twice embed_dim={embed_dim}, so the encoder is narrower than "
         f"what it has to produce. Raise hidden to at least {2 * embed_dim}.")


########################################################################################################################
# How much of the step is the loss
########################################################################################################################

def _TimeCall(fn, reps: int = 5, warmup: int = 2) -> float:
   times = []
   for i in range(warmup + reps):
      if torch.cuda.is_available():
         torch.cuda.synchronize()
      start = time.perf_counter()
      fn()
      if torch.cuda.is_available():
         torch.cuda.synchronize()
      if i >= warmup:
         times.append((time.perf_counter() - start) * 1000.)
   return float(torch.tensor(times).median())


def _AmdahlShare(model, loss_fn, batch: torch.Tensor, embed_dim: int) -> dict:
   """Milliseconds in the network and in the loss, measured apart.

   If the loss is a small share of the step, the run measures the network and no difference
   between the losses can show up. That is the failure this number exists to catch.
   """
   def _network():
      model.zero_grad(set_to_none=True)
      x_hat, z = model(batch)
      (x_hat - batch).square().mean().backward()

   z_only = torch.randn(batch.shape[0], embed_dim, device=batch.device,
                        dtype=batch.dtype, requires_grad=True)

   def _loss():
      if z_only.grad is not None:
         z_only.grad = None
      loss_fn(z_only).total.backward()

   net_ms = _TimeCall(_network)
   loss_ms = _TimeCall(_loss)
   return dict(network_ms=net_ms, loss_ms=loss_ms, share=loss_ms / max(net_ms + loss_ms, 1.e-30))


########################################################################################################################
# One run
########################################################################################################################

def _TrainOne(train, held_out, in_dim, embed_dim, batch_size, n_epochs, lr,
              lambda_rec, lambda_wb, loss_fn, seed, device, hidden, score_kw, model_kind):
   """Train one model from a fixed seed and score its latents after every epoch."""
   torch.manual_seed(seed)                      # identical weights and identical batch order
   model = _BuildModel(model_kind, in_dim, embed_dim, hidden).to(device)
   optimiser = torch.optim.Adam(model.parameters(), lr=lr)

   history = []
   elapsed = 0.
   for epoch in range(n_epochs):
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
      elapsed += time.perf_counter() - start

      with torch.no_grad():
         x_hat, z = model(held_out)
         score = ScoreBatch(z.cpu(), **score_kw)
         history.append(dict(
            epoch=epoch + 1, seconds=elapsed,
            mse=float((x_hat - held_out).square().mean()),
            angular=score.angular_energy, angular_q=score.angular_quantile,
            ks=score.radial_ks, ks_q=score.radial_quantile,
            dcor=score.dcor, dcor_q=score.dcor_quantile,
            w2=float(W2ToStandardNormalSq(z)) / float(z.shape[-1])))
   return dict(history=history, final=history[-1], seconds_per_epoch=elapsed / n_epochs)


def TestFourierTrainingRun(*,
   in_dim: int = 15, embed_dim: int = 8, hidden: int = 64, model: str = "mlp",
   n_samples: int = 40_960,
   batch_size: int = 4096, n_epochs: int = 12, lr: float = 3.e-4,
   lambda_rec: float = 1., lambda_wb: float = 1., n_features: int = 384, k_modes: int = 6,
   calibration_reps: int = 256, seeds: tuple[int, ...] = (0, 1, 2),
   paths: tuple[str, ...] = PATHS, max_pairwise_gib: float = 2.0,
   score_points: int = 2048, score_reps: int = 32,
):
   """Every path trains the same model from the same weights; one instrument scores them all.

   Two modes. Shared calibration puts every path on one loss scale and isolates the gradient.
   Own calibration is what a user gets by default, and it is not the same experiment: a noisy
   path inflates ``std_total`` and is then handed a weaker loss.

   ``lambda_wb`` is 1 rather than the 0.1 of DeterministicGAE.py, because at 0.1 the
   reconstruction dominates and the paths finish inside each other's spread.

   **Testing a wide latent.** ``embed_dim`` is free, and it is not the model that limits it --
   it is ``in_dim``. A latent at least as wide as the input lets the autoencoder pass the input
   through untouched, so the reconstruction term applies no pressure and the run measures the
   wristband term against nothing. ``make_non_gaussian_data`` takes any width, so raise
   ``in_dim`` with ``embed_dim``: ``in_dim=256, embed_dim=64, hidden=256`` is a real bottleneck.
   The differences between the paths grow with ``embed_dim``, so this is worth doing.

   ``model="full"`` swaps the MLP for the attention-and-flow architecture that ships. Use it to
   confirm the latent geometry, not to time anything: that encoder takes most of the step, and
   the printed loss share will say so.
   """
   _CheckShape(model, in_dim, embed_dim, hidden)
   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   data = make_non_gaussian_data(n_samples, in_dim, seed=42).to(device)
   data = (data - data.mean(dim=0)) / data.std(dim=0).clamp_min(1.e-6)
   n_train = int(0.8 * data.shape[0]) // batch_size * batch_size
   train, held_out = data[:n_train], data[n_train:n_train + batch_size]
   score_kw = dict(max_points=score_points, max_points_dcor=min(score_points, 2048),
                   null_reps=score_reps)

   need = _PairGiB(batch_size, train.element_size())
   run_paths = list(paths)
   if "pairwise" in run_paths and need > max_pairwise_gib:
      run_paths.remove("pairwise")
      print(f"   pairwise skipped at batch {batch_size}: its N by N tensors need about "
            f"{need:.1f} GiB, over the {max_pairwise_gib:.1f} GiB budget")

   print(f"TestFourierTrainingRun: device={device} model={model} in_dim={in_dim} "
         f"embed_dim={embed_dim} batch={batch_size} epochs={n_epochs} D={n_features} "
         f"seeds={list(seeds)}")
   print(f"   steps per epoch: {n_train // batch_size}   held-out points: {held_out.shape[0]}")

   # A floor for the judge: what a true N(0, I) batch of this size scores.
   floor = ScoreBatch(torch.randn(held_out.shape[0], embed_dim), **score_kw)
   print(f"   a true N(0, I) batch of this size scores: {FormatScore(floor)}")
   print("   lower is better on all three, and a quantile of 1.00 is outside every target draw")

   torch.manual_seed(0)
   built = {p: _MakeLoss(p, batch_size, embed_dim, n_features=n_features, k_modes=k_modes,
                         calibration_reps=calibration_reps) for p in run_paths}

   # How much of a step is the loss. Under about a third, and the run measures the MLP.
   torch.manual_seed(0)
   probe_model = _BuildModel(model, in_dim, embed_dim, hidden).to(device)
   probe_batch = train[:batch_size]
   print(f"\n   {'path':<16} {'network ms':>11} {'loss ms':>9} {'loss share':>11}")
   shares = {}
   for p in run_paths:
      shares[p] = _AmdahlShare(probe_model, built[p], probe_batch, embed_dim)
      print(f"   {p:<16} {shares[p]['network_ms']:>11.2f} {shares[p]['loss_ms']:>9.2f} "
            f"{100. * shares[p]['share']:>10.1f}%")
   worst = min(s["share"] for s in shares.values())
   if worst < 0.33:
      print(f"   WARNING: the cheapest loss is only {100. * worst:.1f}% of the step. Raise the "
            f"batch or shrink the network, or this run compares MLPs and not losses.")

   print(f"\n   {'path':<16} {'mean_rep':>11} {'std_rep':>10} {'std_total':>11} "
         f"{'weight on rep':>15}")
   for p in run_paths:
      f = built[p]
      print(f"   {p:<16} {f.mean_rep:>11.6f} {f.std_rep:>10.6f} {f.std_total:>11.6f} "
            f"{1. / (f.std_rep * f.std_total):>15.1f}")
   print("   std_rep is floored by _Calibrate and carries no information; std_total is not, so a")
   print("   sampled path gets a weaker loss. The shared mode below removes that difference.")

   results = {}
   for mode in ("shared calibration", "own calibration"):
      mode_seeds = seeds if mode == "shared calibration" else seeds[:1]
      base = built.get("pairwise", built[run_paths[0]])
      print(f"\n   -- {mode}, {len(mode_seeds)} seed(s) --")
      print(f"   {'path':<16} {'s/epoch':>9} {'recon MSE':>18} {'angle':>19} "
            f"{'radius KS':>18} {'dcor':>17} {'W2':>10}")
      rows = {}
      for path in run_paths:
         runs = []
         for seed in mode_seeds:
            torch.manual_seed(1000 + seed)
            loss_fn = _MakeLoss(path, batch_size, embed_dim, n_features=n_features,
                                k_modes=k_modes, calibration_reps=calibration_reps)
            if mode == "shared calibration":
               _CopyCalibration(loss_fn, base)
            runs.append(_TrainOne(train, held_out, in_dim, embed_dim, batch_size, n_epochs,
                                  lr, lambda_rec, lambda_wb, loss_fn, seed, device, hidden,
                                  score_kw, model))

         def stat(key):
            v = torch.tensor([r["final"][key] for r in runs], dtype=torch.float64)
            return float(v.mean()), (float(v.std()) if len(runs) > 1 else 0.)
         mse_m, mse_s = stat("mse")
         ang_m, ang_s = stat("angular")
         ks_m, ks_s = stat("ks")
         dc_m, dc_s = stat("dcor")
         w2_m, _ = stat("w2")
         sec = sum(r["seconds_per_epoch"] for r in runs) / len(runs)
         rows[path] = dict(seconds=sec, mse=mse_m, angular=ang_m, ks=ks_m, dcor=dc_m,
                           w2=w2_m, runs=runs)
         print(f"   {path:<16} {sec:>9.2f} {mse_m:>11.5f} +- {mse_s:.5f} "
               f"{ang_m:>12.6f} +- {ang_s:.6f} {ks_m:>11.5f} +- {ks_s:.5f} "
               f"{dc_m:>10.4f} +- {dc_s:.4f} {w2_m:>10.5f}")

      # Paired by seed: every path saw the same weights and the same batches, so differencing
      # seed by seed cancels the seed-to-seed variation, which is larger than what it hides.
      if len(mode_seeds) > 1 and len(run_paths) > 1:
         reference = "pairwise" if "pairwise" in run_paths else run_paths[0]
         print("   paired, seed by seed (negative favours the first path):")
         for a in run_paths:
            if a == reference:
               continue
            for key, name in (("angular", "angle"), ("ks", "radius"), ("mse", "recon")):
               diff = torch.tensor([rows[a]["runs"][i]["final"][key]
                                    - rows[reference]["runs"][i]["final"][key]
                                    for i in range(len(mode_seeds))], dtype=torch.float64)
               se = float(diff.std()) / math.sqrt(len(mode_seeds))
               ratio = abs(float(diff.mean()) / se) if se > 0 else float("inf")
               print(f"      {a} minus {reference}, {name:<7} {float(diff.mean()):>+11.6f} "
                     f"+- {se:.6f} ({ratio:.1f} standard errors, "
                     f"{int((diff < 0).sum())} of {len(mode_seeds)} seeds)")
      results[mode] = rows

   # The wall-clock view: the score each path reached by a given number of seconds. A cheaper
   # path runs more epochs in the same time, and that is the whole claim.
   print("\n   -- score against wall-clock, shared calibration, first seed --")
   print(f"   {'path':<16} {'epoch':>6} {'seconds':>9} {'angle':>11} {'radius KS':>11} "
         f"{'recon MSE':>11}")
   for path in run_paths:
      for point in results["shared calibration"][path]["runs"][0]["history"]:
         print(f"   {path:<16} {point['epoch']:>6} {point['seconds']:>9.2f} "
               f"{point['angular']:>11.6f} {point['ks']:>11.5f} {point['mse']:>11.5f}")

   for mode, rows in results.items():
      for path, r in rows.items():
         assert math.isfinite(r["mse"]) and math.isfinite(r["angular"]), \
            f"{mode}/{path}: a result is not finite"
   print("\n   every path trained under both modes and was scored by the same instrument  OK")
   return dict(results=results, floor=floor, shares=shares, paths=run_paths)


def RunAll():
   results = {"training": TestFourierTrainingRun()}
   print("\nALL TESTS PASSED")
   return results


if __name__ == "__main__":
   RunAll()

"""Diagnostics for the Poisson mode-sampling repulsion path (python/embed_models/EmbedModels.py)."""

import math
import time

import torch
import os, sys
# Add parent directory to path to allow imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from embed_models.EmbedModels import C_WristbandGaussianLoss
from tests.TestSpectralWristband import _PearsonCorrelation, _MakeStructuredSpectralTestBatch

BETA = 8.
RAW_KW = dict(beta=BETA, angular="chordal", reduction="global",
              lambda_rad=0., lambda_ang=0., lambda_mom=0., calibration_shape=None)


def _MakeLoss(repulsion: str, **extra) -> C_WristbandGaussianLoss:
   """A loss with only the repulsion term active, so raw values compare across paths."""
   kw = dict(RAW_KW)
   kw.update(extra)
   return C_WristbandGaussianLoss(repulsion=repulsion, **kw)


def _ExactFeatureKernelEnergy(loss_fn, u, t, remove_self_pairs: bool = False):
   """Exact O(N^2) energy of the kernel both feature paths approximate: exact angular x K radial cosines.

   Not the 3-image pairwise kernel. Using this as the target separates "is the sampler unbiased"
   from "how do the cosines compare with the reflection", which are different questions.
   """
   d = int(u.shape[-1])
   coeffs = loss_fn._GetSpectralCoefficients(d, u.device, u.dtype)
   a_k = coeffs.a_k.to(device=t.device, dtype=t.dtype)
   k_range = torch.arange(int(a_k.shape[0]), device=t.device, dtype=t.dtype)
   cos_mat = torch.cos(torch.pi * t[..., :, None] * k_range)

   gram = torch.exp(2. * loss_fn.beta_alpha2 * ((u @ u.transpose(-1, -2)).clamp(-1., 1.) - 1.)) \
      * ((cos_mat * a_k) @ cos_mat.transpose(-1, -2))
   n_f = float(u.shape[-2])
   e_total = gram.mean(dim=(-2, -1))
   if remove_self_pairs:
      e_total = (n_f * e_total - gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)) / (n_f - 1.)
   return e_total


def _NormConst(loss_fn, d: int, device, dtype) -> float:
   """lam_0 * a_0, the energy at the uniform target. Both feature paths divide by it."""
   coeffs = loss_fn._GetSpectralCoefficients(d, device, dtype)
   return float(coeffs.lam_0) * float(coeffs.a_k[0])


def TestPoissonUnbiased(*, n: int = 512, d: int = 128, n_features: int = 256,
                        reps: int = 400, k_modes: int = 6, seed: int = 0):
   """The sampled energy converges to the exact one; the cut series does not.

   Measured on the energy, not the reported loss: (1/beta)*log(E) of an unbiased E is itself
   biased low by about Var/(2E^2), which is printed separately. A null batch sits close to the
   target where the discarded degrees carry little mass, so the spectral bias only shows on the
   clustered batch.
   """
   torch.manual_seed(seed)
   batches = [("null gaussian", torch.randn(n, d)),
              ("one quarter clustered",
               _MakeStructuredSpectralTestBatch(0, n, d, torch.device("cpu"), torch.float32)[3].contiguous())]
   pois = _MakeLoss("poisson", n_features=n_features, k_modes=k_modes)
   spec = _MakeLoss("spectral", k_modes=k_modes)

   print(f"TestPoissonUnbiased: n={n} d={d} D={n_features}, {reps} draws per batch")
   print(f"   {'batch':<23} {'exact':>9} {'poisson':>10} {'gap':>9} {'3 s.e.':>9} "
         f"{'spectral':>9} {'its bias':>10}")
   out = {}
   for label, x in batches:
      u, t = pois._WristbandMap(x)
      norm = _NormConst(pois, d, x.device, x.dtype)
      with torch.no_grad():
         exact = float(_ExactFeatureKernelEnergy(pois, u, t))
         e_spec = math.exp(BETA * float(spec._Compute(x)[0])) * norm
         draws = torch.tensor([math.exp(BETA * float(pois._Compute(x)[0])) * norm for _ in range(reps)])
      mean, sd = float(draws.mean()), float(draws.std())
      se3 = 3. * sd / math.sqrt(reps)
      out[label] = dict(exact=exact, poisson=mean, sd=sd, se3=se3, spectral=e_spec,
                        spectral_bias=e_spec - exact,
                        log_bias=float(torch.log(draws).mean()) - math.log(exact))
      print(f"   {label:<23} {exact:>9.6f} {mean:>10.6f} {abs(mean - exact):>9.6f} {se3:>9.6f} "
            f"{e_spec:>9.6f} {e_spec - exact:>+10.6f}")
      assert abs(mean - exact) < se3, f"{label}: poisson off by {abs(mean - exact):.6f} > 3 s.e. {se3:.6f}"

   clust = out["one quarter clustered"]
   print(f"   clustered batch: one draw spreads {clust['sd'] / clust['exact']:.1%}; "
         f"the logarithm adds {clust['log_bias']:+.6f} ({clust['log_bias'] / BETA:+.6f} in loss units)")
   assert abs(clust["spectral_bias"]) > clust["se3"], "the spectral path should be visibly biased here"
   assert abs(clust["spectral_bias"]) > abs(out["null gaussian"]["spectral_bias"]), \
      "the spectral bias should grow on the clustered batch"
   print("   the sampler is centred on both batches; the cut series is not  OK")
   return out


def _AngleQuantiles(n: int, weight, grid: int = 20001) -> torch.Tensor:
   """Angles carrying equal weight under *weight* on [0, 2pi). The loss takes samples, not weights."""
   th = torch.linspace(0., 2. * math.pi, grid, dtype=torch.float64)
   cdf = torch.cat((torch.zeros(1, dtype=torch.float64),
                    torch.cumulative_trapezoid(weight(th).clamp_min(0.), th)))
   cdf = cdf / cdf[-1]
   targets = (torch.arange(n, dtype=torch.float64) + 0.5) / n
   idx = torch.searchsorted(cdf, targets).clamp(1, grid - 1)
   frac = ((targets - cdf[idx - 1]) / (cdf[idx] - cdf[idx - 1]).clamp_min(1.e-15)).clamp(0., 1.)
   return th[idx - 1] + frac * (th[idx] - th[idx - 1])


def _BlindnessConfigurations(n: int, d: int, seed: int):
   """Five direction sets whose mean direction is near zero, so degrees 0 and 1 cannot separate them."""
   torch.manual_seed(seed)

   def circle(thetas):
      u = torch.zeros(len(thetas), d, dtype=torch.float64)
      u[:, 0], u[:, 1] = torch.cos(thetas), torch.sin(thetas)
      return u

   sph = torch.randn(n, d, dtype=torch.float64)
   sph = sph / sph.norm(dim=-1, keepdim=True)
   ramp = torch.arange(n, dtype=torch.float64)
   return [
      ("uniform on the sphere",     sph),
      ("uniform on a great circle", circle(ramp * 2. * math.pi / n)),
      ("a two-lobed belt",          circle(_AngleQuantiles(n, lambda a: 1. + torch.cos(2. * a)))),
      ("four clusters (a square)",  circle((ramp * 4. // n) * (math.pi / 2.))),
      ("one antipodal pair",        circle((ramp * 2. // n) * math.pi)),
   ]


def TestPoissonSeesWhatSpectralCannot(*, n: int = 1024, d: int = 128, n_features: int = 4096,
                                      trials: int = 8, seed: int = 1):
   """Degrees ell <= 1 give four different configurations the same value; sampling separates them.

   Every point sits at the same radius and k_modes is 1, so the radial factor is one constant for
   every pair on every path and all of the spread is angular.
   """
   from scipy.stats import chi2

   radius = math.sqrt(float(chi2.ppf(0.5, d)))
   pair, spec = _MakeLoss("pairwise"), _MakeLoss("spectral", k_modes=1)
   pois = _MakeLoss("poisson", k_modes=1, n_features=n_features)

   print(f"TestPoissonSeesWhatSpectralCannot: n={n} d={d} D={n_features}, all points at t=0.5, k_modes=1")
   print(f"   {'configuration':<28} {'pairwise':>10} {'spectral':>10} {'poisson':>19}")
   rows = []
   for name, u in _BlindnessConfigurations(n, d, seed):
      x = (radius * u).to(torch.float32)
      with torch.no_grad():
         v_pair, v_spec = float(pair._Compute(x)[0]), float(spec._Compute(x)[0])
         draws = torch.tensor([float(pois._Compute(x)[0]) for _ in range(trials)])
      rows.append((name, v_pair, v_spec, float(draws.mean()), float(draws.std())))
      print(f"   {name:<28} {v_pair:>10.6f} {v_spec:>10.6f} {float(draws.mean()):>12.6f} "
            f"+- {float(draws.std()):.6f}")

   span = lambda i: max(r[i] for r in rows) - min(r[i] for r in rows)
   s_pair, s_spec, s_pois = span(1), span(2), span(3)
   # The last four are built from fixed angles, so their mean direction is zero by construction and
   # a degree<=1 loss must give them the same number exactly. The first is a random sample, whose
   # small non-zero mean direction is the whole of the spectral spread.
   s_fixed = max(r[2] for r in rows[1:]) - min(r[2] for r in rows[1:])
   print(f"   {'spread across the five':<28} {s_pair:>10.6f} {s_spec:>10.6f} {s_pois:>12.6f}")
   print(f"   the spectral path keeps {s_spec / s_pair:.2%} of the signal and the poisson path "
         f"{s_pois / s_pair:.1%}; the four fixed configurations differ by {s_fixed:.3e}")

   assert s_fixed < 1.e-9, f"the four fixed configurations should be exactly equal, spread {s_fixed:.3e}"
   assert s_spec < 1.e-2 * s_pair, f"the spectral path should be blind here, spread {s_spec:.3e}"
   assert s_pois > 0.5 * s_pair, f"the poisson spread {s_pois:.6f} is under half of the exact {s_pair:.6f}"
   print("   the cut series cannot tell the five apart; the sampler can  OK")
   return dict(rows=rows, spread_pairwise=s_pair, spread_spectral=s_spec, spread_poisson=s_pois)


def TestPoissonVsPairwise(*, n: int = 1024, dims=(16, 64, 128, 256), seeds=(0, 1, 2, 3),
                          n_features: int = 4096, k_modes: int = 6):
   """Both feature paths against the exact pairwise loss, with the self-pairs removed on both.

   Printed columns:
      offset         fixed difference from the different normalising constant; carries no information
      shape err      mean |difference| once that offset is removed; this is the error
      max shape err  worst of the same
      corr(rep)      Pearson correlation of raw repulsion across cases
      grad cos       cosine of the gradient against the exact one
   """
   print(f"TestPoissonVsPairwise: n={n} D={n_features} k_modes={k_modes}, remove_self_pairs=True")
   print(f"   {'d':>4} {'path':>9} {'offset':>10} {'shape err':>11} {'max shape err':>14} "
         f"{'corr(rep)':>10} {'grad cos':>9} {'min grad cos':>13}")

   results = {}
   for d in dims:
      pair = _MakeLoss("pairwise")
      others = (("spectral", _MakeLoss("spectral", k_modes=k_modes, remove_self_pairs=True)),
                ("poisson", _MakeLoss("poisson", k_modes=k_modes, n_features=n_features,
                                      remove_self_pairs=True)))
      ref, got = [], {k: [] for k, _ in others}
      cosines = {k: [] for k, _ in others}
      for seed in seeds:
         x = _MakeStructuredSpectralTestBatch(seed, n, d, torch.device("cpu"), torch.float32)
         with torch.no_grad():
            ref.append(pair._Compute(x)[0])
            for name, fn in others:
               got[name].append(fn._Compute(x)[0])
         xa = x.clone().requires_grad_(True)
         pair._Compute(xa)[0].sum().backward()
         g_ref = xa.grad.reshape(-1)
         assert torch.isfinite(g_ref).all()
         for name, fn in others:
            xb = x.clone().requires_grad_(True)
            fn._Compute(xb)[0].sum().backward()
            g = xb.grad.reshape(-1)
            assert torch.isfinite(g).all(), f"{name}: non-finite gradient at d={d}"
            cosines[name].append(float(torch.dot(g_ref, g) / (g_ref.norm() * g.norm() + 1.e-12)))

      ref_vec = torch.cat(ref)
      row = {}
      for name, _ in others:
         vec = torch.cat(got[name])
         diff = vec - ref_vec
         offset = float(diff.mean())
         shape = diff - offset
         row[name] = dict(offset=offset, shape_err=float(shape.abs().mean()),
                          max_shape_err=float(shape.abs().max()),
                          corr=_PearsonCorrelation(ref_vec, vec),
                          grad_cos=float(sum(cosines[name]) / len(cosines[name])),
                          min_grad_cos=float(min(cosines[name])))
         r = row[name]
         print(f"   {d:>4} {name:>9} {r['offset']:>10.6f} {r['shape_err']:>11.6f} "
               f"{r['max_shape_err']:>14.6f} {r['corr']:>10.6f} {r['grad_cos']:>9.6f} "
               f"{r['min_grad_cos']:>13.6f}")
      results[int(d)] = row

   for d, row in results.items():
      assert row["poisson"]["shape_err"] < row["spectral"]["shape_err"], \
         f"at d={d} the poisson shape error is not below the spectral one"
   print("   the sampled path tracks the exact shape more closely at every d  OK")
   return results


def TestPoissonVarianceAndD(*, n: int = 512, d: int = 128, k_modes: int = 6,
                            features=(32, 128, 384, 1024, 4096), reps: int = 64, seed: int = 3):
   """The spread and the gradient against D, with the worst-case bound for scale.

   The bound sqrt(exp(2c)/D) is for the worst pair, the one where a point meets itself. The energy
   averages over all N^2 pairs, most of them near right angles in high d, so the bound is loose.
   The gradient column is a separate question: training runs on gradients, not on values.
   """
   torch.manual_seed(seed)
   x = _MakeStructuredSpectralTestBatch(0, n, d, torch.device("cpu"), torch.float32)[3].contiguous()

   probe = _MakeLoss("poisson", k_modes=k_modes, n_features=8)
   norm = _NormConst(probe, d, x.device, x.dtype)
   with torch.no_grad():
      exact = float(_ExactFeatureKernelEnergy(probe, *probe._WristbandMap(x)))
   xr = x.clone().requires_grad_(True)
   (torch.log(_ExactFeatureKernelEnergy(probe, *probe._WristbandMap(xr)) / norm) / BETA).backward()
   g_ref = xr.grad.reshape(-1).clone()

   c = 2. * probe.beta_alpha2
   print(f"TestPoissonVarianceAndD: n={n} d={d}, clustered batch, exact {exact:.6f}, "
         f"exp(2c)={math.exp(2. * c):.1f}")
   print(f"   {'D':>6} {'mean energy':>13} {'rel. spread':>12} {'bound':>9} {'grad cos':>10} "
         f"{'log bias':>10} {'predicted':>10}")
   rows = {}
   for n_feat in features:
      fn = _MakeLoss("poisson", k_modes=k_modes, n_features=n_feat)
      with torch.no_grad():
         vals = torch.tensor([math.exp(BETA * float(fn._Compute(x)[0])) * norm for _ in range(reps)])
      cos_list = []
      for _ in range(8):
         xb = x.clone().requires_grad_(True)
         fn._Compute(xb)[0].backward()
         g = xb.grad.reshape(-1)
         cos_list.append(float(torch.dot(g_ref, g) / (g_ref.norm() * g.norm() + 1.e-12)))

      rel = float(vals.std()) / exact
      bound = math.sqrt(math.exp(2. * c) / n_feat)
      grad_cos = sum(cos_list) / len(cos_list)
      # Expanding the logarithm about the mean gives -Var/(2E^2). Below the noise floor at large D.
      rows[int(n_feat)] = dict(mean=float(vals.mean()), rel_spread=rel, bound=bound,
                               grad_cos=grad_cos, predicted_bias=-0.5 * rel ** 2,
                               log_bias=float(torch.log(vals).mean()) - math.log(exact))
      r = rows[int(n_feat)]
      print(f"   {n_feat:>6} {r['mean']:>13.6f} {rel:>12.4f} {bound:>9.4f} {grad_cos:>10.4f} "
            f"{r['log_bias']:>10.5f} {r['predicted_bias']:>10.5f}")

   first, last = rows[features[0]], rows[features[-1]]
   print(f"   the spread fell by {first['rel_spread'] / max(last['rel_spread'], 1.e-12):.1f} times "
         f"from D={features[0]} to D={features[-1]}; the 1/sqrt(D) law predicts "
         f"{math.sqrt(features[-1] / features[0]):.1f}")
   for n_feat, r in rows.items():
      assert r["rel_spread"] < r["bound"], f"at D={n_feat} the spread exceeds the bound"
   assert last["grad_cos"] > first["grad_cos"], "the gradient did not improve as D grew"
   print("   the spread stays under the bound and falls with D; the gradient improves  OK")
   return rows


def _Time(fn, x, backward: bool, reps: int = 5, warmup: int = 2) -> float:
   """Median wall-clock milliseconds for one call."""
   def once():
      if backward:
         xb = x.clone().requires_grad_(True)
         fn._Compute(xb)[0].sum().backward()
      else:
         with torch.no_grad():
            fn._Compute(x)

   for _ in range(warmup):
      once()
   if x.is_cuda:
      torch.cuda.synchronize()
   times = []
   for _ in range(reps):
      start = time.perf_counter()
      once()
      if x.is_cuda:
         torch.cuda.synchronize()
      times.append((time.perf_counter() - start) * 1000.)
   times.sort()
   return times[len(times) // 2]


def TestPoissonTiming(*, d: int = 128, sizes=(256, 1024, 4096, 16384), n_features: int = 384,
                      k_modes: int = 6, seed: int = 4):
   """Wall-clock time for the three paths. The cost model was never a measurement until this."""
   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   torch.manual_seed(seed)
   paths = [("pairwise", _MakeLoss("pairwise")),
            ("spectral", _MakeLoss("spectral", k_modes=k_modes)),
            ("poisson", _MakeLoss("poisson", k_modes=k_modes, n_features=n_features)),
            ("poisson S=64", _MakeLoss("poisson", k_modes=k_modes, n_features=n_features, flip_pool=64))]

   print(f"TestPoissonTiming: device={device} d={d} D={n_features} k_modes={k_modes}, "
         f"median of 5 calls, milliseconds")
   print(f"   {'N':>7} " + " ".join(f"{name:>15}" for name, _ in paths))
   fwd, both = {}, {}
   for tag, backward in (("forward", False), ("fwd+bwd", True)):
      store = both if backward else fwd
      print(f"   -- {tag} --")
      for n in sizes:
         x = torch.randn(n, d, device=device)
         row = [_Time(fn, x, backward) for _, fn in paths]
         store[int(n)] = {name: row[i] for i, (name, _) in enumerate(paths)}
         print(f"   {n:>7} " + " ".join(f"{v:>15.2f}" for v in row))

   cross = next((int(n) for n in sizes if fwd[int(n)]["poisson"] < fwd[int(n)]["pairwise"]), None)
   big = int(sizes[-1])
   print(f"   the poisson path passes the pairwise path at N="
         + (str(cross) if cross else f"above {sizes[-1]}")
         + f"; at N={big} it is {fwd[big]['pairwise'] / fwd[big]['poisson']:.1f} times faster "
           f"and costs {fwd[big]['poisson'] / fwd[big]['spectral']:.1f} times the spectral path")
   print(f"   the shared pool at S=64 changes the poisson time from {fwd[big]['poisson']:.1f} ms "
         f"to {fwd[big]['poisson S=64']:.1f} ms")
   return dict(forward=fwd, forward_backward=both, crossover=cross, device=str(device))


def RunAll():
   results = {}
   results["unbiased"] = TestPoissonUnbiased()
   print()
   results["blindness"] = TestPoissonSeesWhatSpectralCannot()
   print()
   results["vs_pairwise"] = TestPoissonVsPairwise()
   print()
   results["variance"] = TestPoissonVarianceAndD()
   print()
   results["timing"] = TestPoissonTiming()
   print("\nALL TESTS PASSED")
   return results


if __name__ == "__main__":
   RunAll()

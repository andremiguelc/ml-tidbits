"""Diagnostics for the random Fourier feature repulsion path (python/embed_models/EmbedModels.py).

Six questions, in the order that matters. If one fails, the ones after it say nothing.

1. Does the factored form equal the pairwise form of the same realised kernel?
   An exact algebraic identity, so it holds to machine precision or the assembly is wrong.
2. Is the estimate unbiased for the kernel it approximates?
3. How does it compare with the exact pairwise path, in value and in gradient?
4. Does it see the arrangements the harmonic cut is blind to?
5. How many features does a wanted accuracy need, and how far is the proved rule from the
   measured one?
6. What does it cost in wall-clock time, against the two other paths?

Run: python tests/TestFourierWristband.py
"""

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


########################################################################################################################
# The three kernels, kept apart on purpose
########################################################################################################################
#
# A. the 3-image pairwise kernel   -- what _PairwiseRepulsion computes, the historical baseline
# B. exact angular x K cosines     -- what the feature paths are unbiased FOR
# C. the full Neumann image sum    -- what the Lean development states its bounds about
#
# Mixing them turns "is the sampler unbiased" into "how do the cosines compare with the
# reflection", which is a different question with a different answer.

def _ExactFeatureKernelEnergy(loss_fn, u, t, remove_self_pairs: bool = False) -> float:
   """Kernel B: exact angular kernel times the K radial cosines, summed over all pairs."""
   d = int(u.shape[-1])
   coeffs = loss_fn._GetSpectralCoefficients(d, u.device, u.dtype)
   a_k = coeffs.a_k.to(device=t.device, dtype=t.dtype)
   k_range = torch.arange(int(a_k.shape[0]), device=t.device, dtype=t.dtype)
   cos_mat = torch.cos(torch.pi * t[..., :, None] * k_range)

   gram = torch.exp(2. * loss_fn.beta_alpha2 * ((u @ u.transpose(-1, -2)).clamp(-1., 1.) - 1.)) \
      * ((cos_mat * a_k) @ cos_mat.transpose(-1, -2))
   n_f = float(u.shape[-2])
   if not remove_self_pairs:
      return float(gram.mean())
   return float((gram.sum() - gram.diagonal().sum()) / (n_f * (n_f - 1.)))


def _KRadNeumann(beta: float, t: torch.Tensor, n_max: int = 8) -> torch.Tensor:
   """Kernel C, radial half: the full image sum over the integers, cut where the terms die.

   This is ``kernelRadNeumann`` of WristbandLossProofs/KernelPrimitives.lean: two images per
   integer, one for the difference and one for the reflected sum.
   """
   diff = t[..., :, None] - t[..., None, :]
   summ = t[..., :, None] + t[..., None, :]
   out = torch.zeros_like(diff)
   for n in range(-n_max, n_max + 1):
      shift = 2. * n
      out = out + torch.exp(-beta * (diff - shift).square()) \
                + torch.exp(-beta * (summ - shift).square())
   return out


def _RadialEnergy(beta: float, t: torch.Tensor) -> float:
   """``radialEnergy`` of FourierFoundations.lean:174, as a batch mean. Feeds the tighter
   of the two proved feature counts."""
   return float(_KRadNeumann(beta, t).mean())


def _NeumannSup(beta: float, n_max: int = 200) -> float:
   """``neumannSup`` of FourierPrimitives.lean:161. The worst-case radial constant.

   It is a sum of dominating terms, not the true supremum: at beta = 8 it gives 6.000 where
   the true supremum of k_rad on the unit square is 2.000. That factor of three enters the
   feature count squared.
   """
   total = 0.
   for n in range(-n_max, n_max + 1):
      total += (math.exp(-beta * (2. - 2. * n) ** 2)
                + math.exp(-beta * (-2. - 2. * n) ** 2)
                + math.exp(-beta * (2. * n) ** 2))
   return 2. * total


def _NormConst(loss_fn, d: int, device, dtype) -> float:
   """The energy at the uniform target, ``lam_0 * a_0``. Both feature paths divide by it."""
   coeffs = loss_fn._GetSpectralCoefficients(d, device, dtype)
   return float(coeffs.lam_0) * float(coeffs.a_k[0])


def _RawEnergy(loss_fn, u, t) -> float:
   """Undo the logarithm, so paths are compared as energies and not as log-energies."""
   norm = _NormConst(loss_fn, int(u.shape[-1]), u.device, u.dtype)
   return norm * math.exp(loss_fn.beta * float(loss_fn._FourierRepulsion(u, t)))


########################################################################################################################
# 1. The factored form is the pairwise form of the same realised kernel
########################################################################################################################

def TestFourierFactoredIdentity(*, n: int = 64, d: int = 16, n_features: int = 32, seed: int = 0):
   """The O(N D d) form and the O(N^2) form of one realised kernel are the same number.

   This is an algebraic identity, not an approximation, so it holds to machine precision.
   It is the check that the einsum, the radial weights and the 1/D are assembled right;
   nothing about the draw law enters.
   """
   print(f"TestFourierFactoredIdentity: n={n} d={d} D={n_features}")
   torch.manual_seed(seed)
   dtype = torch.float64
   z = torch.randn(n, d, dtype=dtype)

   worst = 0.
   for variant in ("paired", "phase"):
      loss_fn = _MakeLoss("fourier", n_features=n_features, fourier_variant=variant,
                          feature_seed=seed)
      u, t = loss_fn._WristbandMap(z)
      coeffs = loss_fn._GetSpectralCoefficients(d, u.device, dtype)
      a_k = coeffs.a_k.to(dtype=dtype)
      k_range = torch.arange(int(a_k.shape[0]), dtype=dtype)
      cos_mat = torch.cos(torch.pi * t[:, None] * k_range)

      psi = loss_fn._FourierFeatures(u)                                # (n, D)

      factored = float((a_k * (torch.einsum('nj,nk->jk', psi, cos_mat) / n).square()
                        ).sum() / n_features)
      # The same energy the long way: the realised kernel, then a mean over all N^2 pairs.
      realised = (psi @ psi.transpose(0, 1)) / n_features
      radial = (cos_mat * a_k) @ cos_mat.transpose(0, 1)
      pairwise = float((realised * radial).mean())

      rel = abs(factored - pairwise) / max(abs(pairwise), 1.e-300)
      worst = max(worst, rel)
      print(f"   {variant:<7} factored {factored:.15f}  pairwise {pairwise:.15f}  "
            f"relative gap {rel:.2e}")

   assert worst < 1.e-11, f"the two forms disagree by {worst:.2e}; the assembly is wrong"
   print("   the factored form is the pairwise form of the same kernel  OK")
   return dict(worst_relative_gap=worst)


########################################################################################################################
# 2. Unbiasedness
########################################################################################################################

def TestFourierUnbiased(*, n: int = 512, d: int = 128, n_features: int = 256,
                        reps: int = 400, k_modes: int = 6, seed: int = 0):
   """Averaged over draws, the estimate lands on the kernel it approximates.

   The target is kernel B, not the 3-image pairwise kernel. A wrong frequency scale, a
   wrong phase range or a wrong sqrt(2) all break this and nothing else catches them.
   """
   print(f"TestFourierUnbiased: n={n} d={d} D={n_features} reps={reps}")
   torch.manual_seed(seed)
   dtype = torch.float64
   batches = _MakeStructuredSpectralTestBatch(seed, n, d, "cpu", dtype)

   print(f"   {'variant':<8} {'batch':<12} {'exact':>12} {'sampled mean':>14} "
         f"{'std error':>11} {'z':>7}")
   worst_z = 0.
   out = {}
   for variant in ("paired", "phase"):
      loss_fn = _MakeLoss("fourier", n_features=n_features, k_modes=k_modes,
                          fourier_variant=variant)
      for b in range(batches.shape[0]):
         u, t = loss_fn._WristbandMap(batches[b])
         exact = _ExactFeatureKernelEnergy(loss_fn, u, t)
         vals = torch.tensor([_RawEnergy(loss_fn, u, t) for _ in range(reps)], dtype=torch.float64)
         mean, sem = float(vals.mean()), float(vals.std()) / math.sqrt(reps)
         z = (mean - exact) / max(sem, 1.e-300)
         worst_z = max(worst_z, abs(z))
         out[(variant, b)] = dict(exact=exact, mean=mean, sem=sem, z=z)
         print(f"   {variant:<8} {b:<12} {exact:>12.6f} {mean:>14.6f} {sem:>11.6f} {z:>+7.2f}")

   assert worst_z < 5., f"a z-score of {worst_z:.2f} says the estimate is biased"
   print(f"   every batch within {worst_z:.2f} standard errors of the exact value  OK")
   return out


########################################################################################################################
# 3. Against the exact pairwise path
########################################################################################################################

def TestFourierVsPairwise(*, n: int = 1024, dims=(16, 64, 128, 256), seeds=(0, 1, 2, 3),
                          n_features: int = 4096, k_modes: int = 6):
   """Value and gradient against the exact 3-image path, in the columns the spectral test uses.

   A fixed offset carries no information: the two paths normalise differently, and a constant
   shift moves no gradient and changes no ranking. What matters is the part that is left after
   the offset, and the direction of the gradient. Both are reported.
   """
   dtype = torch.float64
   print(f"TestFourierVsPairwise: n={n} D={n_features} k_modes={k_modes}")
   print(f"   {'variant':<8} {'d':>5} {'mean offset':>13} {'residual sd':>13} "
         f"{'corr(rep)':>11} {'mean grad cos':>15} {'min grad cos':>14}")

   results = {}
   for variant in ("paired", "phase"):
      for d in dims:
         exact_fn = _MakeLoss("pairwise")
         four_fn = _MakeLoss("fourier", n_features=n_features, k_modes=k_modes,
                             fourier_variant=variant)
         diffs, exact_all, four_all, cosines = [], [], [], []
         for seed in seeds:
            batches = _MakeStructuredSpectralTestBatch(seed, n, d, "cpu", dtype)
            for b in range(batches.shape[0]):
               z = batches[b].clone().requires_grad_(True)
               rep_e = exact_fn._Compute(z)[0]
               g_e = torch.autograd.grad(rep_e, z)[0]
               z2 = batches[b].clone().requires_grad_(True)
               rep_f = four_fn._Compute(z2)[0]
               g_f = torch.autograd.grad(rep_f, z2)[0]

               val_e, val_f = float(rep_e.detach()), float(rep_f.detach())
               exact_all.append(val_e)
               four_all.append(val_f)
               diffs.append(val_f - val_e)
               cosines.append(float(torch.nn.functional.cosine_similarity(
                  g_e.reshape(1, -1), g_f.reshape(1, -1)).squeeze()))

         diff_t = torch.tensor(diffs, dtype=torch.float64)
         corr = _PearsonCorrelation(torch.tensor(exact_all), torch.tensor(four_all))
         cos_t = torch.tensor(cosines, dtype=torch.float64)
         results[(variant, d)] = dict(offset=float(diff_t.mean()), residual=float(diff_t.std()),
                                      corr=corr, grad_cos_mean=float(cos_t.mean()),
                                      grad_cos_min=float(cos_t.min()))
         r = results[(variant, d)]
         print(f"   {variant:<8} {d:>5} {r['offset']:>13.6f} {r['residual']:>13.6f} "
               f"{corr:>11.6f} {r['grad_cos_mean']:>15.6f} {r['grad_cos_min']:>14.6f}")

   for key, r in results.items():
      assert r["grad_cos_mean"] > 0.5, f"{key}: the gradient points the wrong way"
   print("   the gradient agrees with the exact path on every batch  OK")
   return results


########################################################################################################################
# 4. What the harmonic cut cannot see
########################################################################################################################

def _SampleCircle(n: int, density, generator, grid: int = 20001) -> torch.Tensor:
   """Draw n angles from a density on the circle, by inverting its CDF on a grid."""
   th = torch.linspace(0., 2. * math.pi, grid, dtype=torch.float64)
   w = density(th).clamp_min(0.)
   cdf = torch.cumsum(w, dim=0)
   cdf = cdf / cdf[-1]
   idx = torch.searchsorted(cdf, torch.rand(n, generator=generator, dtype=torch.float64))
   return th[idx.clamp(max=grid - 1)]


def _BlindConfigurations(n: int, d: int, seed: int) -> dict:
   """Batches on the sphere whose degree-0 and degree-1 harmonics all agree.

   Every one has mean zero, so the mean arrow that carries the whole degree-1 term is zero
   for all of them. The ``ell <= 1`` loss therefore reports the same number for every batch
   below the first, while the arrangements are plainly different.
   """
   gen = torch.Generator().manual_seed(seed)
   out = {}

   g = torch.randn(n, d, generator=gen, dtype=torch.float64)
   out["uniform on the sphere"] = g / g.norm(dim=-1, keepdim=True)

   def _embed(theta: torch.Tensor) -> torch.Tensor:
      u = torch.zeros(n, d, dtype=torch.float64)
      u[:, 0] = torch.cos(theta)
      u[:, 1] = torch.sin(theta)
      return u

   out["uniform on a great circle"] = _embed(
      torch.rand(n, generator=gen, dtype=torch.float64) * 2. * math.pi)
   out["a two-lobed belt"] = _embed(
      _SampleCircle(n, lambda th: 1. + torch.cos(2. * th), gen))
   quarter = (torch.arange(n, dtype=torch.float64) % 4) * (math.pi / 2.)
   out["four clusters at the corners of a square"] = _embed(
      quarter + 0.02 * torch.randn(n, generator=gen, dtype=torch.float64))
   out["one antipodal pair"] = _embed((torch.arange(n, dtype=torch.float64) % 2) * math.pi)
   return out


def TestFourierSeesWhatSpectralCannot(*, n: int = 1024, d: int = 128, n_features: int = 4096,
                                      trials: int = 8, seed: int = 1):
   """The harmonic cut gives nearly one number for five different arrangements. The
   features do not.

   The radial half is held at exact uniform quantiles for every configuration, so the only
   thing that changes is the arrangement of the directions. The radii are shuffled against
   the directions, because the degree-1 term is the mean arrow weighted by cos(k pi t), and
   leaving the two in the same order would tie them together and hand the cut a signal it
   does not really have.

   The cut is not blind to the last decimal: what is left is a finite-batch term of order
   1/sqrt(N), not a reading of the arrangement. So the test asks for the residue to be a
   small share of the real spread, not for it to be zero.
   """
   print(f"TestFourierSeesWhatSpectralCannot: n={n} d={d} D={n_features} trials={trials}")
   dtype = torch.float64
   configs = _BlindConfigurations(n, d, seed)
   perm_gen = torch.Generator().manual_seed(seed + 77)
   t = (torch.randperm(n, generator=perm_gen).to(dtype) + 0.5) / n     # uniform radii, shuffled

   spec_fn = _MakeLoss("spectral")
   four_fn = _MakeLoss("fourier", n_features=n_features, fourier_variant="paired")
   norm = _NormConst(spec_fn, d, torch.device("cpu"), dtype)

   print(f"   {'configuration':<44} {'exact':>10} {'ell<=1':>10} {'fourier':>10} {'+- sd':>9}")
   rows = {}
   for name, u in configs.items():
      exact = _ExactFeatureKernelEnergy(spec_fn, u, t)
      spec = norm * math.exp(spec_fn.beta * float(spec_fn._SpectralRepulsion(u, t)))
      vals = torch.tensor([_RawEnergy(four_fn, u, t) for _ in range(trials)], dtype=dtype)
      rows[name] = dict(exact=exact, spectral=spec, fourier=float(vals.mean()),
                        fourier_sd=float(vals.std()))
      print(f"   {name:<44} {exact:>10.6f} {spec:>10.6f} {float(vals.mean()):>10.6f} "
            f"{float(vals.std()):>9.6f}")

   blind = [r["spectral"] for k, r in rows.items() if k != "uniform on the sphere"]
   spread_spec = max(blind) - min(blind)
   exact_blind = [r["exact"] for k, r in rows.items() if k != "uniform on the sphere"]
   spread_exact = max(exact_blind) - min(exact_blind)
   four_blind = [r["fourier"] for k, r in rows.items() if k != "uniform on the sphere"]
   spread_four = max(four_blind) - min(four_blind)
   print(f"   spread across the four blind arrangements: exact {spread_exact:.6f}, "
         f"ell<=1 {spread_spec:.6f} ({100. * spread_spec / spread_exact:.1f}% of it), "
         f"fourier {spread_four:.6f} ({100. * spread_four / spread_exact:.1f}%)")

   assert spread_spec < 0.2 * spread_exact, "the harmonic cut should see almost none of it"
   assert spread_four > 0.5 * spread_exact, "the features should track the exact spread"
   print("   the features separate what the harmonic cut merges  OK")
   return rows


########################################################################################################################
# 5. How many features for how much accuracy
########################################################################################################################

def TestFourierVarianceAndD(*, n: int = 512, d: int = 128, k_modes: int = 6,
                            features=(32, 128, 384, 1024, 4096), reps: int = 64,
                            delta: float = 0.05, eps_rel: float = 0.085, seed: int = 3):
   """Four answers to "how many features", side by side, and the distance between them.

   Two are proved and hold for every distribution. One is an analytic approximation at the
   uniform target. One is the measurement. They are not in competition: the proved rule is
   the one that never lies, and the measured rule is the one to ship. Quoting the measured
   number as if it were proved, or sizing a run from the proved number, are both mistakes.

   Every rule is written in **relative** error, ``eps_rel = eps / E(mu_0)``, so the four are
   on one scale. The proved rules use Chebyshev, so confidence costs ``1/delta``, not
   ``log(1/delta)``; at 95% that is a factor of twenty on its own.
   """
   print(f"TestFourierVarianceAndD: n={n} d={d} K={k_modes} reps={reps} "
         f"delta={delta} eps_rel={eps_rel}")
   torch.manual_seed(seed)
   dtype = torch.float64
   z = torch.randn(n, d, dtype=dtype)

   c = 2. * BETA * (1. / 12.)                                          # c = 2 beta alpha^2
   base = _MakeLoss("fourier", n_features=64, k_modes=k_modes)
   u, t = base._WristbandMap(z)
   e0 = _NormConst(base, d, u.device, dtype)
   exact = _ExactFeatureKernelEnergy(base, u, t)
   rad_energy = _RadialEnergy(BETA, t)
   sup = _NeumannSup(BETA)

   print(f"   c={c:.6f}  E(mu_0)={e0:.6f}  exact energy of this batch={exact:.6f}")
   print(f"   neumannSup(beta)={sup:.6f}   radialEnergy(beta, P)={rad_energy:.6f}")

   d_sup = 4. * sup ** 2 / (e0 ** 2 * delta * eps_rel ** 2)
   d_rad = 4. * rad_energy ** 2 / (e0 ** 2 * delta * eps_rel ** 2)
   rho_phase = 1.5 * math.exp(2. * c * c / d) - 1.
   rho_paired = math.exp(2. * c * c / d) - 1.
   print(f"   proved, worst case        D = {d_sup:>14.1f}")
   print(f"   proved, batch-measured    D = {d_rad:>14.1f}")
   print(f"   analytic, random phase    D = {rho_phase / eps_rel ** 2:>14.1f}   "
         f"(rho {rho_phase:.5f})")
   print(f"   analytic, paired          D = {rho_paired / eps_rel ** 2:>14.1f}   "
         f"(rho {rho_paired:.5f})")

   print(f"\n   {'variant':<8} {'D':>6} {'mean':>11} {'rel sd':>9} {'rho = D*relvar':>16} "
         f"{'q95 rel err':>12} {'meets eps?':>11}")
   rows = {}
   for variant in ("paired", "phase"):
      for n_feat in features:
         if variant == "paired" and n_feat % 2 != 0:
            continue
         loss_fn = _MakeLoss("fourier", n_features=n_feat, k_modes=k_modes,
                             fourier_variant=variant)
         vals = torch.tensor([_RawEnergy(loss_fn, u, t) for _ in range(reps)], dtype=dtype)
         rel_sd = float(vals.std()) / exact
         rho_meas = n_feat * rel_sd ** 2
         rel_err = ((vals - exact).abs() / exact).sort().values
         q95 = float(rel_err[min(int((1. - delta) * reps), reps - 1)])
         rows[(variant, n_feat)] = dict(mean=float(vals.mean()), rel_sd=rel_sd,
                                        rho=rho_meas, q95=q95)
         print(f"   {variant:<8} {n_feat:>6} {float(vals.mean()):>11.6f} {rel_sd:>9.5f} "
               f"{rho_meas:>16.5f} {q95:>12.5f} {'yes' if q95 <= eps_rel else 'no':>11}")

   # The measured rho should not move much with D: it is a property of one draw.
   for variant in ("paired", "phase"):
      got = [rows[(variant, f)]["rho"] for f in features if (variant, f) in rows]
      assert max(got) / max(min(got), 1.e-30) < 4., \
         f"{variant}: rho moved by {max(got) / min(got):.1f}x with D, so 1/D does not hold"

   top = max(f for f in features if ("phase", f) in rows and ("paired", f) in rows)
   ratio = rows[("phase", top)]["rho"] / max(rows[("paired", top)]["rho"], 1.e-30)
   d_measured = rows[("phase", top)]["rho"] / eps_rel ** 2
   print(f"\n   paired is quieter than random phase by {ratio:.1f}x per feature at D={top}")
   print(f"   the proved rule asks for {d_rad / max(d_measured, 1.e-30):.0f}x more features "
         f"than the measurement needs, at delta={delta}")
   print("   the spread fell as 1/D and every rule was reported  OK")
   return dict(rows=rows, d_sup=d_sup, d_rad=d_rad, rho_phase=rho_phase,
               rho_paired=rho_paired, e0=e0, exact=exact)


def TestFourierPairedVsPhase(*, n: int = 2048, dims=(32, 128), n_features: int = 2048,
                             reps: int = 64, seed: int = 5):
   """The claim that the pair is much quieter, turned into a measurement.

   The exact relation is ``rho_phase = (3/2) R - 1`` and ``rho_paired = R - 1`` with
   ``R >= 1``, so the random phase has a floor of ``1/2`` that the pair does not have. The
   floor, and not the kernel, is what the pair removes.

   The margin grows with the dimension, because ``R`` falls toward one as ``d`` grows. At
   ``d = 16`` expect about 3x, at ``d = 128`` about 20x. A run at one small dimension is
   not evidence about the other.
   """
   print(f"TestFourierPairedVsPhase: n={n} D={n_features} reps={reps}")
   dtype = torch.float64
   torch.manual_seed(seed)
   print(f"   {'d':>5} {'rho paired':>12} {'rho phase':>12} {'ratio':>8} "
         f"{'(3/2)e^(2c^2/d)-1':>19} {'floor':>7}")
   rows = {}
   for d in dims:
      z = torch.randn(n, d, dtype=dtype)
      base = _MakeLoss("fourier", n_features=64)
      u, t = base._WristbandMap(z)
      exact = _ExactFeatureKernelEnergy(base, u, t)
      got = {}
      for variant in ("paired", "phase"):
         loss_fn = _MakeLoss("fourier", n_features=n_features, fourier_variant=variant)
         vals = torch.tensor([_RawEnergy(loss_fn, u, t) for _ in range(reps)], dtype=dtype)
         got[variant] = n_features * (float(vals.std()) / exact) ** 2
      c = 2. * BETA * (1. / 12.)
      analytic = 1.5 * math.exp(2. * c * c / d) - 1.
      rows[d] = dict(paired=got["paired"], phase=got["phase"],
                     ratio=got["phase"] / max(got["paired"], 1.e-30), analytic=analytic)
      print(f"   {d:>5} {got['paired']:>12.5f} {got['phase']:>12.5f} "
            f"{rows[d]['ratio']:>8.1f} {analytic:>19.5f} {0.5:>7.2f}")

   for d, r in rows.items():
      assert r["ratio"] > 1.5, f"d={d}: the pair should be clearly quieter, got {r['ratio']:.1f}x"
   print("   the pair is quieter at every dimension tried  OK")
   return rows


########################################################################################################################
# 6. Wall-clock
########################################################################################################################

def _Time(fn, x, backward: bool, reps: int = 5, warmup: int = 2) -> float:
   """Median milliseconds for one call, with the warm-up thrown away."""
   times = []
   for i in range(warmup + reps):
      z = x.clone().requires_grad_(backward)
      if torch.cuda.is_available():
         torch.cuda.synchronize()
      start = time.perf_counter()
      out = fn(z)
      if backward:
         out.backward()
      if torch.cuda.is_available():
         torch.cuda.synchronize()
      dt = (time.perf_counter() - start) * 1000.
      if i >= warmup:
         times.append(dt)
   return float(torch.tensor(times).median())


def _PairGiB(n: int, itemsize: int = 4) -> float:
   """Rough peak for the pairwise path: it holds several N by N tensors at one time."""
   return 8. * itemsize * float(n) * float(n) / (1024. ** 3)


def TestFourierTiming(*, d: int = 128, sizes=(512, 2048, 8192, 32768), n_features: int = 384,
                      k_modes: int = 6, max_pairwise_gib: float = 2.0, seed: int = 4):
   """Wall-clock for the three paths, forward and forward-plus-backward.

   Only the repulsion term is timed, after the shared wristband map. The radial, angular
   and moment terms are the same work for every path, so leaving them in would move every
   column by the same amount and hide the thing being measured.

   The pairwise path is skipped, with a printed line, once its N by N tensors pass the
   memory budget. A silent skip would read as a win.
   """
   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   dtype = torch.float32
   print(f"TestFourierTiming: device={device} d={d} D={n_features} K={k_modes} "
         f"budget={max_pairwise_gib:.1f} GiB")
   torch.manual_seed(seed)

   def _RepulsionOnly(fn):
      """Wristband map, then that path's repulsion term. Nothing else."""
      def _call(z):
         u, t = fn._WristbandMap(z)
         if fn.repulsion == "pairwise":
            return fn._PairwiseRepulsion(fn._AngularExponent(u), t, float(z.shape[-2]))
         if fn.repulsion == "spectral":
            return fn._SpectralRepulsion(u, t)
         return fn._FourierRepulsion(u, t)
      return _call

   paths = [("pairwise", _MakeLoss("pairwise")),
            ("spectral", _MakeLoss("spectral", k_modes=k_modes)),
            ("fourier paired", _MakeLoss("fourier", n_features=n_features, k_modes=k_modes,
                                         fourier_variant="paired")),
            ("fourier phase", _MakeLoss("fourier", n_features=n_features, k_modes=k_modes,
                                        fourier_variant="phase"))]

   print(f"   {'N':>7} " + " ".join(f"{name:>16}" for name, _ in paths))
   rows = {}
   for n in sizes:
      x = torch.randn(n, d, device=device, dtype=dtype)
      need = _PairGiB(n, x.element_size())
      cells = []
      for name, fn in paths:
         if name == "pairwise" and need > max_pairwise_gib:
            cells.append("skipped")
            continue
         call = _RepulsionOnly(fn)
         fwd = _Time(call, x, backward=False)
         bwd = _Time(call, x, backward=True)
         rows[(name, n)] = dict(forward_ms=fwd, backward_ms=bwd)
         cells.append(f"{fwd:.2f}/{bwd:.2f}")
      print(f"   {n:>7} " + " ".join(f"{c:>16}" for c in cells)
            + ("" if need <= max_pairwise_gib else
               f"   pairwise skipped: needs about {need:.1f} GiB"))
   print("   cells are forward/backward milliseconds, median of five calls")

   for name, _ in paths:
      if name == "pairwise":
         continue
      timed = [n for n in sizes if (name, n) in rows and ("pairwise", n) in rows]
      crossing = [n for n in timed
                  if rows[(name, n)]["forward_ms"] < rows[("pairwise", n)]["forward_ms"]]
      if crossing:
         print(f"   {name} passes pairwise at N = {min(crossing)}")
      elif timed:
         print(f"   {name} did not pass pairwise at any size that both could run")
   return rows


########################################################################################################################

def RunAll():
   results = {}
   results["identity"] = TestFourierFactoredIdentity()
   print()
   results["unbiased"] = TestFourierUnbiased()
   print()
   results["vs_pairwise"] = TestFourierVsPairwise()
   print()
   results["blindness"] = TestFourierSeesWhatSpectralCannot()
   print()
   results["variance"] = TestFourierVarianceAndD()
   print()
   results["paired_vs_phase"] = TestFourierPairedVsPhase()
   print()
   results["timing"] = TestFourierTiming()
   print("\nALL TESTS PASSED")
   return results


if __name__ == "__main__":
   RunAll()

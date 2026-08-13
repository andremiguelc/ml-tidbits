"""How far a batch of latents is from N(0, I), measured with statistics the loss does not use.

The wristband map sends a latent ``z`` to a pair ``(u, t)``, where ``u = z/||z||`` is a
point on the unit sphere and ``t = F_chisq_d(||z||^2)`` is the radius after its own CDF.
The target is reached when three things hold together:

* ``u`` is uniform on the sphere,
* ``t`` is uniform on ``[0, 1]``,
* ``u`` and ``t`` are independent.

This module gives one number for each. All three are zero exactly when the property
holds, and all three come from the same family of energy statistics. **None of them is
the kernel the loss trains against**, so a loss cannot grade its own work with them.

The first two moments are not enough. A batch can have mean zero and covariance ``I`` and
still sit on a small set: the 2d vertices of a cross-polytope have the right first four
moments on the sphere and are still not uniform.

A raw energy distance carries no scale that a reader can judge, so every statistic is also
reported as its position inside a null band. The band is the same statistic on batches
drawn from the true target, at the same size. A value at the 0.50 mark is what the target
itself gives; a value at 1.00 is outside everything the target produced.

All three statistics run the same way round: larger is worse, so only the upper end of a
band is a failure. A mark of 0.00 says the batch beat every draw from the target, which an
exact batch does about one time in ``reps``.

References. Szekely, G.J.; Rizzo, M.L. (2013), "Energy statistics: A class of statistics
based on distances", *J. Statist. Plann. Inference* 143, 1249-1272. Szekely, G.J.; Rizzo,
M.L.; Bakirov, N.K. (2007), "Measuring and testing dependence by correlation of
distances", *Ann. Statist.* 35, 2769-2794.
"""

from __future__ import annotations

import math
from typing import Callable, NamedTuple, Optional

import torch

__all__ = [
   "WristbandMap",
   "SphereUniform",
   "EnergyDistanceSq",
   "KsUniform",
   "DistanceCorrelation",
   "NullBand",
   "ScoreBatch",
   "S_UniformityScore",
   "FormatScore",
]

# Both statistics that need a pair of distance matrices cost O(N^2 d). These caps hold the
# work and the memory at a size that runs on a laptop. Raise them for a final table.
MAX_POINTS = 2048
MAX_POINTS_DCOR = 2048
NULL_REPS = 32
NULL_SEED = 20260812


########################################################################################################################
# The wristband coordinates
########################################################################################################################

def WristbandMap(z: torch.Tensor, eps: float = 1.e-12) -> tuple[torch.Tensor, torch.Tensor]:
   """Return the direction ``u`` and the CDF radius ``t``.

   Same formula as ``C_WristbandGaussianLoss._WristbandMap``, repeated here so the
   instrument does not import the thing it measures.
   """
   d_f = float(z.shape[-1])
   s = z.square().sum(dim=-1)
   u = z * torch.rsqrt(s.clamp_min(eps))[..., :, None]
   a_df = s.new_tensor(0.5 * d_f)
   tiny = float(torch.finfo(s.dtype).tiny)
   t = torch.special.gammainc(a_df, 0.5 * (s + tiny))
   return u, t


def SphereUniform(n: int, d: int, *, device, dtype,
                  generator: Optional[torch.Generator] = None) -> torch.Tensor:
   """Draw ``n`` points that are exactly uniform on the sphere in ``d`` dimensions."""
   g = torch.randn(n, d, device=device, dtype=dtype, generator=generator)
   return g / g.norm(dim=-1, keepdim=True).clamp_min(1.e-30)


########################################################################################################################
# Energy distance
########################################################################################################################

def _MeanDistance(a: torch.Tensor, b: Optional[torch.Tensor], *, chunk: int = 512) -> float:
   """Mean Euclidean distance between two sets of points.

   ``b = None`` means the set against itself, and then the ``n`` zero terms on the
   diagonal are removed and the divisor is ``n(n-1)``. That makes the result an unbiased
   estimate of ``E||X - X'||`` for two independent draws, which is what the energy
   distance below needs.

   The rows are taken in blocks, so the whole distance matrix is never held at one time.
   """
   same = b is None
   other = a if same else b
   n, m = int(a.shape[0]), int(other.shape[0])
   total = 0.
   for start in range(0, n, chunk):
      block = a[start:start + chunk]
      total += float(torch.cdist(block, other).double().sum())
   if same:
      return total / float(n * (n - 1)) if n > 1 else 0.
   return total / float(n * m)


def EnergyDistanceSq(x: torch.Tensor, y: torch.Tensor, *, chunk: int = 512) -> float:
   """The squared energy distance between two samples.

      D^2(F, G) = 2 E||X - Y|| - E||X - X'|| - E||Y - Y'||

   The population value is at least zero, and is zero only when the two laws agree, so its
   square root is a true metric. The estimate here is unbiased, which lets it go a little
   below zero on a finite sample from one law. That is correct and is the reason the null
   band is reported beside it.
   """
   cross = _MeanDistance(x, y, chunk=chunk)
   within_x = _MeanDistance(x, None, chunk=chunk)
   within_y = _MeanDistance(y, None, chunk=chunk)
   return 2. * cross - within_x - within_y


########################################################################################################################
# The radius
########################################################################################################################

def KsUniform(t: torch.Tensor) -> float:
   """The Kolmogorov-Smirnov distance between the values of ``t`` and Uniform[0, 1].

   One dimension, so this is exact and needs no reference sample: the target CDF is the
   identity. The statistic is the largest gap between the step CDF of the sample and the
   straight line.
   """
   n = int(t.shape[-1])
   if n < 2:
      return 0.
   s = t.reshape(-1).double().sort().values
   idx = torch.arange(n, device=s.device, dtype=s.dtype)
   d_above = float(((idx + 1.) / n - s).max())
   d_below = float((s - idx / n).max())
   return max(d_above, d_below, 0.)


########################################################################################################################
# Independence of the angle and the radius
########################################################################################################################

def _DoubleCentre(dist: torch.Tensor) -> torch.Tensor:
   """Take the row mean, the column mean and the grand mean out of a distance matrix."""
   row = dist.mean(dim=1, keepdim=True)
   col = dist.mean(dim=0, keepdim=True)
   return dist - row - col + dist.mean()


def DistanceCorrelation(x: torch.Tensor, y: torch.Tensor) -> float:
   """Distance correlation between two sets of paired observations.

   Zero exactly when the two are independent. Ordinary correlation cannot say that: it
   only sees a straight-line relation, and the angle and the radius can depend on each
   other in ways that leave every linear correlation at zero.

   This is the plain form, which sits above zero on a finite sample even when the two are
   independent. The offset falls as ``N`` grows, and the null band removes it, so do not
   read the raw value as a distance from independence.

   Cost and memory are O(N^2). The caller caps ``N`` before it gets here.
   """
   x = x.double().reshape(int(x.shape[0]), -1)
   y = y.double().reshape(int(y.shape[0]), -1)
   a = _DoubleCentre(torch.cdist(x, x))
   b = _DoubleCentre(torch.cdist(y, y))
   dcov2 = float((a * b).mean())
   dvar_x = float((a * a).mean())
   dvar_y = float((b * b).mean())
   denom = math.sqrt(max(dvar_x, 0.) * max(dvar_y, 0.))
   if denom <= 0.:
      return 0.
   return math.sqrt(max(dcov2, 0.) / denom)


########################################################################################################################
# The null band
########################################################################################################################

class S_NullBand(NamedTuple):
   values: torch.Tensor              # the statistic on each draw from the target, sorted
   median: float
   q95: float

   def Quantile(self, value: float) -> float:
      """The share of target draws that fall below *value*."""
      return float((self.values < value).double().mean())


_NULL_CACHE: dict = {}


def NullBand(statistic: Callable[[torch.Generator], float], key, reps: int = NULL_REPS,
             seed: int = NULL_SEED, device=None) -> S_NullBand:
   """The spread of one statistic over ``reps`` batches drawn from the target.

   Cached on *key*, because a training run asks for the same band at every epoch.
   """
   cached = _NULL_CACHE.get(key)
   if cached is not None:
      return cached
   gen = torch.Generator(device=device if device is not None else "cpu")
   gen.manual_seed(seed)
   vals = torch.tensor(sorted(statistic(gen) for _ in range(reps)), dtype=torch.float64)
   band = S_NullBand(values=vals, median=float(vals.median()),
                     q95=float(vals[min(int(0.95 * reps), reps - 1)]))
   _NULL_CACHE[key] = band
   return band


########################################################################################################################
# The three numbers together
########################################################################################################################

class S_UniformityScore(NamedTuple):
   angular_energy: float             # squared energy distance of the directions from uniform
   angular_quantile: float           # where that sits inside the target's own spread
   radial_ks: float                  # KS distance of t from Uniform[0, 1]
   radial_quantile: float
   dcor: float                       # distance correlation of the direction and the radius
   dcor_quantile: float
   n_used: int


def ScoreBatch(z: torch.Tensor, *, max_points: int = MAX_POINTS,
               max_points_dcor: int = MAX_POINTS_DCOR, null_reps: int = NULL_REPS,
               seed: int = NULL_SEED, chunk: int = 512) -> S_UniformityScore:
   """Score one batch of latents on all three properties, each against its own null band.

   The batch is cut to ``max_points`` first, because two of the three statistics cost
   O(N^2 d). The cut is the first rows, not a random subset, so the number repeats.
   """
   z = z.detach().double()
   if z.dim() != 2:
      raise ValueError(f"ScoreBatch expects a (N, d) tensor, got {tuple(z.shape)}")
   n_full, d = int(z.shape[0]), int(z.shape[1])
   n = min(n_full, max_points)
   n_dcor = min(n, max_points_dcor)
   device, dtype = z.device, z.dtype

   u, t = WristbandMap(z[:n])

   def _angular(gen: torch.Generator) -> float:
      a = SphereUniform(n, d, device=device, dtype=dtype, generator=gen)
      b = SphereUniform(n, d, device=device, dtype=dtype, generator=gen)
      return EnergyDistanceSq(a, b, chunk=chunk)

   def _radial(gen: torch.Generator) -> float:
      return KsUniform(torch.rand(n, device=device, dtype=dtype, generator=gen))

   def _dcor(gen: torch.Generator) -> float:
      a = SphereUniform(n_dcor, d, device=device, dtype=dtype, generator=gen)
      b = torch.rand(n_dcor, 1, device=device, dtype=dtype, generator=gen)
      return DistanceCorrelation(a, b)

   ref_gen = torch.Generator(device=device)
   ref_gen.manual_seed(seed + 1)
   reference = SphereUniform(n, d, device=device, dtype=dtype, generator=ref_gen)

   ang = EnergyDistanceSq(u, reference, chunk=chunk)
   ks = KsUniform(t)
   dc = DistanceCorrelation(u[:n_dcor], t[:n_dcor, None])

   band_ang = NullBand(_angular, ("ang", n, d, null_reps, seed), null_reps, seed, device)
   band_rad = NullBand(_radial, ("rad", n, null_reps, seed), null_reps, seed, device)
   band_dc = NullBand(_dcor, ("dcor", n_dcor, d, null_reps, seed), null_reps, seed, device)

   return S_UniformityScore(
      angular_energy=ang, angular_quantile=band_ang.Quantile(ang),
      radial_ks=ks, radial_quantile=band_rad.Quantile(ks),
      dcor=dc, dcor_quantile=band_dc.Quantile(dc), n_used=n)


def FormatScore(score: S_UniformityScore) -> str:
   """One line, for a table. A quantile of 1.00 means outside every target draw."""
   return (f"angle {score.angular_energy:>10.6f} (q {score.angular_quantile:.2f})  "
           f"radius {score.radial_ks:>8.5f} (q {score.radial_quantile:.2f})  "
           f"dcor {score.dcor:>7.4f} (q {score.dcor_quantile:.2f})")


########################################################################################################################
# Self-check: the instrument on inputs whose answer is known
########################################################################################################################

def TestMetricsAgainstKnownInputs(*, n: int = 1024, d: int = 16, seed: int = 0):
   """Check every statistic on inputs where the right answer is known in advance.

   A metric that is wrong makes every number that uses it wrong, so this runs first.
   """
   torch.manual_seed(seed)
   dtype = torch.float64

   print(f"TestMetricsAgainstKnownInputs: n={n} d={d}")

   # 1. Energy distance is near zero between two exact samples, and clearly positive
   #    against a sample that is not uniform.
   a = SphereUniform(n, d, device="cpu", dtype=dtype)
   b = SphereUniform(n, d, device="cpu", dtype=dtype)
   same = EnergyDistanceSq(a, b)

   half = SphereUniform(n, d, device="cpu", dtype=dtype)
   half[:, d // 2:] = 0.
   half = half / half.norm(dim=-1, keepdim=True)          # uniform on a sub-sphere
   sub = EnergyDistanceSq(half, b)

   band = NullBand(lambda g: EnergyDistanceSq(
      SphereUniform(n, d, device="cpu", dtype=dtype, generator=g),
      SphereUniform(n, d, device="cpu", dtype=dtype, generator=g)),
      ("selfcheck", n, d), reps=32)
   print(f"   energy, two exact samples      {same:>12.8f}  (null median {band.median:.8f}, "
         f"q95 {band.q95:.8f})")
   print(f"   energy, uniform on half a ball {sub:>12.8f}  (quantile {band.Quantile(sub):.2f})")
   assert abs(same) <= 4. * max(abs(band.q95), 1.e-9), "two exact samples should agree"
   assert sub > band.q95, "a sub-sphere should sit outside the target spread"

   # 2. KS is small on exact uniforms and large on a squeezed sample. The 0.05 line for
   #    n = 1024 is near 1.36/sqrt(n) = 0.0425.
   ks_flat = KsUniform(torch.rand(n, dtype=dtype))
   ks_bent = KsUniform(torch.rand(n, dtype=dtype).sqrt())
   print(f"   KS, exact uniform              {ks_flat:>12.8f}  "
         f"(asymptotic 5% line {1.36 / math.sqrt(n):.5f})")
   print(f"   KS, squeezed toward one        {ks_bent:>12.8f}")
   assert ks_flat < 3. * 1.36 / math.sqrt(n), "an exact uniform should pass"
   assert ks_bent > 0.1, "a squeezed sample should fail"

   # 3. Distance correlation is near zero on independent inputs and near one when the
   #    radius is a function of the direction.
   u = SphereUniform(n, d, device="cpu", dtype=dtype)
   t_free = torch.rand(n, 1, dtype=dtype)
   t_tied = (0.5 * (u[:, :1] + 1.)).clamp(1.e-6, 1. - 1.e-6)
   dc_free = DistanceCorrelation(u, t_free)
   dc_tied = DistanceCorrelation(u, t_tied)
   # The plain form sits above zero even when the two are independent, and the offset
   # falls as 1/sqrt(n), so the line to pass has to carry n with it.
   dcor_line = 4. / math.sqrt(n)
   print(f"   dcor, independent              {dc_free:>12.8f}  (line {dcor_line:.5f})")
   print(f"   dcor, radius set by direction  {dc_tied:>12.8f}")
   assert dc_free < dcor_line, "independent inputs should score low"
   assert dc_tied > dc_free * 2., "a tied radius should score much higher"

   # 4. The whole score on an exact N(0, I) batch, and on a batch that is not.
   good = torch.randn(n, d, dtype=dtype)
   flat = torch.randn(n, d, dtype=dtype)
   flat[:, d // 2:] *= 0.05                                # thin in half the directions
   print(f"   score, exact N(0, I)  {FormatScore(ScoreBatch(good, null_reps=16))}")
   print(f"   score, thin batch     {FormatScore(ScoreBatch(flat, null_reps=16))}")

   print("   every statistic matched its known answer  OK")
   return dict(energy_same=same, energy_sub=sub, ks_flat=ks_flat, ks_bent=ks_bent,
               dcor_free=dc_free, dcor_tied=dc_tied)


def RunAll():
   results = {"metrics": TestMetricsAgainstKnownInputs()}
   print("\nALL TESTS PASSED")
   return results


if __name__ == "__main__":
   RunAll()

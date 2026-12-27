"""A Rose-type hexapole corrector to third order.

Conventions, as in the package: a hexapole of integrated strength K [m^-2] kicks a ray at
w = x + iy by d(omega) = -K conj(w)^2 (``Multipole`` with m = 3), and a thick one has the
strength k(z) = dK/dz [m^-3] along its length L. The ideal column:

- the beam is parallel at the first hexapole H1 (the source is at infinity);
- H1 centre to H2 centre is a telescope with M = -I, so the Larmor rotations cancel;
- the beam is parallel again at H2, and the objective maps the slope there to the probe: h is the
  beam height at the hexapoles per unit slope at the probe (h = f for a thin objective).

Then, to third order:

- H1 alone gives |A2| = K h^3, independent of L;
- an equal second hexapole, K2 = K1, cancels A2 at the probe, in position and slope;
- the pair adds dC30 = -(2/3) K^2 L h^4 for hard edges, or -2 h^4 iint k(s) k(t) |s - t| for a
  profile k(z);
- so K = sqrt(3 C30 / (2 L h^4)) cancels the C30 of the round lenses.

The K^2 L scaling, the equal pair and the -I telescope are Rose's. The prefactors are derived in
this convention, and ``examples/other-examples/hexapole_rose_theory.py`` reproduces them with
traced field hexapoles: the strength that cancels C30 to within 0.17 %, and every other quantity
to within 0.6 %. The remainder comes from the smooth edges of the traced hexapoles.
"""

import math

import numpy as np


def hexapole_a2(K: float, h: float) -> float:
    """|A2| [m] at the probe from a single hexapole of integrated strength ``K`` [m^-2] at beam
    height ``h`` [m]: K h^3."""
    return K * h**3


def rose_dc30(K: float, length: float, h: float) -> float:
    """The C30 [m] that a pair of equal hard-edged hexapoles of strength ``K`` [m^-2] and length
    ``length`` [m] adds at beam height ``h`` [m]: -(2/3) K^2 L h^4."""
    return -(2.0 / 3.0) * K**2 * length * h**4


def rose_dc30_profile(z: np.ndarray, k: np.ndarray, h: float) -> float:
    """The C30 [m] that a pair of equal hexapoles with the profile ``k`` [m^-3] sampled at ``z``
    [m] adds at beam height ``h`` [m]:

        -2 h^4 iint k(s) k(t) |s - t| ds dt = -4 h^4 int F (K - F) dz,

    with F(z) the integral of k up to z and K its total. For a hard edge, k = K / L over L, this
    is :func:`rose_dc30`."""
    z, k = np.asarray(z, dtype=float), np.asarray(k, dtype=float)
    F = np.concatenate([[0.0], np.cumsum(0.5 * (k[1:] + k[:-1]) * np.diff(z))])
    return float(-4 * h**4 * np.trapezoid(F * (F[-1] - F), z))


def rose_strength(c30: float, length: float, h: float) -> float:
    """The strength K [m^-2] of a pair of equal hard-edged hexapoles of length ``length`` [m]
    that cancels a round-lens ``c30`` > 0 [m] at beam height ``h`` [m]:
    K = sqrt(3 C30 / (2 L h^4))."""
    if c30 <= 0:
        raise ValueError(f"a hexapole pair only adds negative C30; c30 must be > 0, got {c30}")
    return math.sqrt(3 * c30 / (2 * length * h**4))

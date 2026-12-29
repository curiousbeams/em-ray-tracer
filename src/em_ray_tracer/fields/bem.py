"""Round electrodes solved with ring-charge boundary elements.

A round (axisymmetric) lens is a set of electrodes, each a surface of revolution, so each is one
curve, its outline, in the (r, z) half-plane. ``RoundBEM`` splits every outline into straight
panels. Panel j is a band of the surface with a uniform surface charge sigma_j, and a ring of
radius a and width ds on it holds the charge sigma_j 2 pi a ds. A ring of charge q gives

    phi(r, z) = q / (4 pi eps0) * (2/pi) K(m) / d+,
    d+^2 = (r + a)^2 + (z - z')^2,   m = 4 a r / d+^2,

with K the complete elliptic integral of the first kind. Requiring every panel's midpoint to be
at its electrode's voltage gives one dense linear system for the sigma_j. It is solved once per
electrode, with 1 V on that electrode and 0 V on the others, so one solve serves every set of
voltages: the potential is linear in them.

On the axis m = 0 and K = pi/2, and the potential is a sum over rings,

    phi(0, z) = sum_i w_i / R_i,   R_i = sqrt(a_i^2 + (z - z_i)^2),   w_i = q_i / (4 pi eps0),

which is the form of ``fields.rings``: ``rings()`` returns it as ``Rings`` with one weight column
per electrode, and a ``RingAxialField`` built from them takes the voltages as its ``scale``.
Each panel's integral is a Gauss-Legendre sum over rings; the axial sum uses 2 rings per panel
by default, which for panels much shorter than their distance to the axis is as accurate as the
8 of the solve.

Magnetic lenses of ideal (unsaturated) iron work the same way. Where there is no current,
B = -mu0 grad(psi) with psi a magnetic scalar potential that satisfies Laplace's equation, and
ideal iron pole pieces are surfaces of constant psi, which differ by the ampere-turns NI between
them. Solved for psi, ``rings(derivative=1)`` gives psi'(z), and a ``RingAxialField`` with
``scale = -mu0 * psi_e`` (the pole potentials psi_e, in A) gives the axial field B(z).

``dipole_rings`` gives, to first order, the field of moving some electrodes sideways, which has
a dipole (m = 1) harmonic, for a ``RingMultipoleField``. Moving an electrode by dx carries its
charge along, which changes the potential by -dx d(phi_e)/dx, phi_e being the potential of that
charge alone; on the axis this is a dipole of strength dx phi_e''/2. The other electrodes now
see the moved charge, and the moved one sees the others from a new place, so a correction charge
that varies as cos(theta') around the axis restores every electrode's voltage. It comes from a
second collocation problem, with the kernel of a band whose charge varies as cos(theta'), and on
the axis its potential goes as r cos(theta) / R^3. Moving every electrode at once shifts the
whole lens: the corrections then cancel, and the dipole is dx phi''/2.

Limits:

* Vacuum, and ideal conductors or ideal iron: no dielectrics, no saturation, no space charge.
* Each straight panel carries one constant charge density, so the accuracy is set by the panels:
  refine ``n`` until the result you need stops changing. The charge piles up at edges and
  corners, which ``grade`` resolves.
* A thin electrode is a sheet with one charge for both of its sides. Give a thick one as a closed
  outline.
* The potential is zero at infinity, so give every grounded electrode, such as an enclosing
  tube, explicitly.
* em-ray-tracer's field lenses taper the profile to zero at both ends of the field, so a lens
  whose two ends are at different potentials (an immersion lens) cannot be traced as one field.
* The geometry is not learnable: the solve is numpy, outside the autograd graph. The voltages
  are, through the field's ``scale``.

The elliptic integrals come from the arithmetic-geometric mean, so this needs numpy only.
``examples/use-showcase/bem_einzel_lens.py`` solves an einzel lens and traces it.
"""

from collections.abc import Sequence

import numpy as np

from em_ray_tracer.fields.rings import Rings

EPS0 = 8.8541878128e-12  # vacuum permittivity [F/m]

_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(8)  # an even rule: no node at the midpoint
# K(m) = (pi/2) sum _C[n] m^n and E(m) = (pi/2) sum _C[n] m^n / (1 - 2n), _C[n] = (binom(2n, n) / 4^n)^2
_C = [
    (np.prod(np.arange(n + 1, 2 * n + 1, dtype=float)) / np.prod(np.arange(1, n + 1)) / 4**n) ** 2
    for n in range(16)
]
# ((1 - m/2) K(m) - E(m)) / m = sum_n _G_SERIES[n - 1] m^(n - 1)
_G_SERIES = [np.pi / 2 * (_C[n] * 2 * n / (2 * n - 1) - _C[n - 1] / 2) for n in range(1, 16)]
_M_MAX = 1 - 1e-16  # K diverges at m = 1, on the charge itself
_SMALL = 0.05  # below this m, the series replace closed forms that cancel
_ROWS = 2**22  # kernel entries evaluated at once, to bound the memory of a large solve


def ellipke(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The complete elliptic integrals K(m) and E(m) of parameter m in [0, 1), from the
    arithmetic-geometric mean: K = pi / (2 AGM(1, sqrt(1 - m))), and E = K (1 - sum_n 2^(n-1)
    c_n^2) with c_0^2 = m and c_(n+1) = (a_n - b_n) / 2."""
    m = np.asarray(m, dtype=float)
    a, b = np.ones_like(m), np.sqrt(1 - m)
    total, weight = m / 2, 1.0
    for _ in range(64):
        c = (a - b) / 2
        a, b = (a + b) / 2, np.sqrt(a * b)
        total = total + weight * c**2
        weight *= 2
        if np.all(np.abs(c) <= 1e-15 * a):  # the rest changes nothing in float64
            break
    k = np.pi / (2 * a)
    return k, k * (1 - total)


def _kernel(r, z, a, zs):
    """Potential at (r, z) of a band of unit surface charge per unit width, at radius a and
    position zs: a K(m) / (pi eps0 d+)."""
    d_plus = np.sqrt((r + a) ** 2 + (z - zs) ** 2)
    m = np.clip(4 * a * r / d_plus**2, 0.0, _M_MAX)
    return a * ellipke(m)[0] / (np.pi * EPS0 * d_plus)


def _kernel1(r, z, a, zs):
    """Amplitude of the cos(theta) potential at (r, z) of a band whose charge per unit width
    varies as cos(theta'):

        a / (4 pi eps0) * int cos(psi) dpsi / distance = 2 a g(m) / (pi eps0 d+),
        g(m) = ((1 - m/2) K(m) - E(m)) / m,

    with g from its power series where m is small and the closed form cancels."""
    d_plus = np.sqrt((r + a) ** 2 + (z - zs) ** 2)
    m = np.clip(4 * a * r / d_plus**2, 0.0, _M_MAX)
    small = m < _SMALL
    mb = np.where(small, 0.5, m)
    k, e = ellipke(mb)
    g = ((1 - mb / 2) * k - e) / mb
    ms = np.where(small, m, 0.0)
    series = sum(c * ms ** (n - 1) for n, c in enumerate(_G_SERIES, start=1))
    return 2 * a * np.where(small, series, g) / (np.pi * EPS0 * d_plus)


def _kernel_dr(r, z, a, zs):
    """d/dr of ``_kernel``: the radial derivative of a band's potential, zero on the axis."""
    d2 = (r + a) ** 2 + (z - zs) ** 2
    d_plus = np.sqrt(d2)
    m = np.clip(4 * a * r / d2, 0.0, _M_MAX)
    small = m < _SMALL
    mb = np.where(small, 0.5, m)
    kb, eb = ellipke(mb)
    dk = (eb - (1 - mb) * kb) / (2 * mb * (1 - mb))  # dK/dm
    ms = np.where(small, m, 0.0)
    dk = np.where(small, np.pi / 2 * sum(n * _C[n] * ms ** (n - 1) for n in range(1, 16)), dk)
    dm_dr = 4 * a / d2 * (1 - 2 * r * (r + a) / d2)
    k = ellipke(m)[0]
    return a / (np.pi * EPS0) * (dk * dm_dr / d_plus - k * (r + a) / d_plus**3)


def _assemble(kernel, r_c, z_c, a, zs, w):
    """sum_q kernel(r_c[i], z_c[i], a[j, q], zs[j, q]) w[j, q]: (rows, panels), a block of
    collocation points at a time."""
    out = np.empty((len(r_c), a.shape[0]))
    step = max(1, _ROWS // a.size)
    for start in range(0, len(r_c), step):
        rows = slice(start, start + step)
        k = kernel(r_c[rows, None, None], z_c[rows, None, None], a[None], zs[None])
        out[rows] = np.einsum("ijq,jq->ij", k, w)
    return out


class RoundBEM:
    """Round electrodes as sheets of surface charge, solved by collocation; see the module
    docstring for the method and its limits.

    ::

        bem = RoundBEM()
        bem.electrode([(R, -9e-3), (R, -3e-3)])  # 0: a tube
        bem.electrode([(R, -2e-3), (R, 2e-3)])  # 1
        bem.electrode([(R, 3e-3), (R, 9e-3)])  # 2
        bem.solve()
        field = RingAxialField(bem.rings(), "electrostatic", half_extent=8e-3, scale=[0, -5e3, 0])
        lens = RoundFieldLens(field, z=0.0)

    Electrodes are numbered 0, 1, ... in the order they are added, which is the order of their
    weight columns in ``rings`` and of their voltages in ``scale`` and ``potential``.
    """

    def __init__(self) -> None:
        self._starts: list[np.ndarray] = []
        self._ends: list[np.ndarray] = []
        self._ids: list[int] = []
        self._count = 0
        self.sigma: np.ndarray | None = None
        self._dipole = None

    @property
    def electrodes(self) -> int:
        """The number of electrodes."""
        return self._count

    @property
    def panels(self) -> int:
        """The number of panels on all electrodes together."""
        return len(self._ids)

    def electrode(self, outline: Sequence, n: int = 40, grade: float = 0.5) -> int:
        """Add an electrode along ``outline`` [(r0, z0), (r1, z1), ...] [m] in the (r, z)
        half-plane: an open curve for a thin sheet, or a closed one (last point equal to the
        first) for a solid electrode. Every segment is split into ``n`` panels. ``grade`` in
        [0, 1] packs them towards both ends of the segment, where the charge piles up: 0 gives
        equal panels and 1 cosine spacing. Returns the electrode's index."""
        points = np.asarray(outline, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
            raise ValueError(
                f"outline is a list of at least two (r, z) points, got {points.shape}"
            )
        if np.any(points[:, 0] < 0):
            raise ValueError("outline radii must be >= 0")
        if int(n) < 1 or not 0.0 <= grade <= 1.0:
            raise ValueError(f"n must be >= 1 and grade in [0, 1], got {n}, {grade}")
        steps = np.diff(points, axis=0)
        if np.any(np.hypot(*steps.T) == 0):
            raise ValueError("outline has a segment of zero length")
        if np.any((points[:-1, 0] == 0) & (points[1:, 0] == 0)):
            raise ValueError("outline has a segment on the axis, which carries no charge")
        t = np.linspace(0.0, 1.0, int(n) + 1)
        t = (1 - grade) * t + grade * (1 - np.cos(np.pi * t)) / 2
        index = self._count
        for p, q in zip(points[:-1], points[1:]):
            nodes = p + np.outer(t, q - p)
            self._starts.extend(nodes[:-1])
            self._ends.extend(nodes[1:])
            self._ids.extend([index] * int(n))
        self._count += 1
        self.sigma, self._dipole = None, None
        return index

    def _rings_of(self, points: int):
        """Ring radii, positions and widths (each panel's width times its Gauss weights) of a
        ``points``-point rule on every panel: (panels, points) each."""
        x, wq = (_GAUSS_X, _GAUSS_W) if points == 8 else np.polynomial.legendre.leggauss(points)
        p0, p1 = np.array(self._starts), np.array(self._ends)
        length = np.linalg.norm(p1 - p0, axis=1)
        pts = p0[:, None, :] + ((x + 1) / 2)[None, :, None] * (p1 - p0)[:, None, :]
        return pts[..., 0], pts[..., 1], length[:, None] * wq[None, :] / 2, length

    def _midpoints(self):
        mid = (np.array(self._starts) + np.array(self._ends)) / 2
        return mid[:, 0], mid[:, 1]

    def solve(self) -> np.ndarray:
        """Solve for the surface charge of every panel with each electrode at 1 V and the
        others at 0 V: ``sigma``, shape (panels, electrodes) [C/m^2 per V]."""
        if not self._count:
            raise ValueError("no electrode was added")
        a, zs, w, length = self._rings_of(8)
        r_c, z_c = self._midpoints()
        G = _assemble(_kernel, r_c, z_c, a, zs, w)
        # Self terms: K(m) ~ ln(4 d+ / d-) near the midpoint, with d- = |s| on a straight panel.
        # Integrate the smooth remainder K + ln|s| by quadrature and the log analytically.
        d_plus = np.sqrt((r_c[:, None] + a) ** 2 + (z_c[:, None] - zs) ** 2)
        s = np.abs(_GAUSS_X)[None, :] * length[:, None] / 2
        m = np.clip(4 * a * r_c[:, None] / d_plus**2, 0.0, _M_MAX)
        c = a / (np.pi * EPS0 * d_plus)
        smooth = np.sum(w * c * (ellipke(m)[0] + np.log(s)), axis=1)
        c_mid = 1 / (2 * np.pi * EPS0)  # a / d+ = 1/2 at the midpoint itself
        log_part = np.sum(w * (c - c_mid) * np.log(s), axis=1) + c_mid * length * (
            np.log(length / 2) - 1
        )
        diagonal = np.arange(self.panels)
        G[diagonal, diagonal] = smooth - log_part
        self._self_terms = G[diagonal, diagonal].copy()
        unit = (np.array(self._ids)[:, None] == np.arange(self._count)).astype(float)
        self.sigma = np.linalg.solve(G, unit)
        self._dipole = None
        return self.sigma

    def _solved(self) -> np.ndarray:
        if self.sigma is None:
            raise RuntimeError("call solve() first, after adding the electrodes")
        return self.sigma

    @staticmethod
    def _columns(weight: np.ndarray, electrodes) -> np.ndarray:
        return weight if electrodes is None else weight[:, np.atleast_1d(electrodes)]

    def rings(self, points: int = 2, derivative: int = 0, electrodes=None) -> Rings:
        """The axial potential as ``Rings``, one weight column per electrode at 1 V, for a
        ``RingAxialField`` (or harmonic 0 of a ``RingMultipoleField``) whose ``scale`` holds
        the voltages. ``points`` is the number of rings per panel. ``derivative=1`` gives
        d phi / dz, the axial field of a magnetic lens solved for psi up to the factor -mu0.
        ``electrodes`` keeps the columns of those electrodes only, so that learning ``scale``
        frees only their voltages (default: all)."""
        sigma = self._solved()
        a, zs, w, _ = self._rings_of(points)
        weight = sigma[:, None, :] * (w * a / (2 * EPS0))[..., None]  # (panel, ring, electrode)
        weight = self._columns(weight.reshape(-1, self._count), electrodes)
        return Rings(a.ravel(), zs.ravel(), weight, derivative=derivative)

    def _dipole_system(self):
        """Collocation matrix of the cos(theta) problem, and the radial derivatives of every
        panel's potential at every midpoint: built once per solve."""
        if self._dipole is None:
            a, zs, w, _ = self._rings_of(8)
            r_c, z_c = self._midpoints()
            G1 = _assemble(_kernel1, r_c, z_c, a, zs, w)
            # Near its own midpoint the cos(theta) kernel has the log singularity of the round
            # one, and the difference is smooth: reuse the round self term and add it.
            diagonal = np.arange(self.panels)
            k1 = _kernel1(r_c[:, None], z_c[:, None], a, zs)
            k0 = _kernel(r_c[:, None], z_c[:, None], a, zs)
            G1[diagonal, diagonal] = self._self_terms + np.sum(w * (k1 - k0), axis=1)
            dr = _assemble(_kernel_dr, r_c, z_c, a, zs, w)
            self._dipole = (G1, dr)
        return self._dipole

    def dipole_rings(
        self, moved, shift: float = 1.0, points: int = 2, electrodes=None
    ) -> list[Rings]:
        """The dipole a_1(z), to first order, of the electrodes ``moved`` (indices) shifted by
        ``shift`` [m] along x, for harmonic 1 of a ``RingMultipoleField`` whose ``scale``
        holds the voltages, like that of ``rings``: half the second derivative of the moved
        charge's axial potential, and the correction charges, whose potential goes as R^-3.
        For a shift along y, give the result as the skew part, ``(None, rings)``."""
        sigma = self._solved()
        G1, dr = self._dipole_system()
        ids = np.array(self._ids)
        chosen = np.atleast_1d(moved)
        if np.any((chosen < 0) | (chosen >= self._count)):
            raise ValueError(f"moved electrodes must be in 0 .. {self._count - 1}, got {moved}")
        on = np.isin(ids, chosen)
        # radial derivatives at every panel of the potential of the moved and of the fixed
        # charges (only their values on the other group are used, where they are smooth)
        from_moved = dr[:, on] @ sigma[on]
        from_fixed = dr[:, ~on] @ sigma[~on]
        sigma1 = np.linalg.solve(G1, np.where(on[:, None], -from_fixed, from_moved))
        a, zs, w, _ = self._rings_of(points)
        rigid = (
            np.where(on[:, None, None], sigma[:, None, :], 0.0) * (w * a / (2 * EPS0))[..., None]
        )
        correction = sigma1[:, None, :] * (w * a**2 / (4 * EPS0))[..., None]
        rigid = self._columns(rigid.reshape(-1, self._count), electrodes)
        correction = self._columns(correction.reshape(-1, self._count), electrodes)
        a, zs = a.ravel(), zs.ravel()
        return [
            Rings(a, zs, shift * rigid / 2, derivative=2),
            Rings(a, zs, shift * correction, power=3),
        ]

    def potential(self, r, z, voltages) -> np.ndarray:
        """The exact potential phi(r, z) [V] of the solved charges at any points, with the
        electrodes at ``voltages`` (one per electrode), for maps and equipotentials. On the axis
        it is the sum that ``rings`` returns, from which the field lenses expand it."""
        sigma = self._solved()
        voltages = np.asarray(voltages, dtype=float).reshape(-1)
        if voltages.size != self._count:
            raise ValueError(
                f"give one voltage per electrode ({self._count}), got {voltages.size}"
            )
        r, z = np.broadcast_arrays(np.asarray(r, float), np.asarray(z, float))
        a, zs, w, _ = self._rings_of(8)
        q = ((sigma @ voltages)[:, None] * w).ravel()
        a, zs = a.ravel(), zs.ravel()
        flat_r, flat_z, out = r.ravel(), z.ravel(), np.empty(r.size)
        step = max(1, _ROWS // a.size)
        for k in range(0, r.size, step):
            rows = slice(k, k + step)
            out[rows] = _kernel(flat_r[rows, None], flat_z[rows, None], a, zs) @ q
        return out.reshape(r.shape)

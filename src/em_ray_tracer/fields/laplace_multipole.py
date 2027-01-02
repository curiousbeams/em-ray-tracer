"""Off-axis expansion of a multipole field from its axial harmonics.

Each harmonic m of the scalar potential is set by two axial strengths, a normal a_m(z) (the
cos(m theta) part) and a skew b_m(z) (sin(m theta): the same pattern rotated by 90/m degrees):

    V = sum_m sum_k c(m, k) r^(m + 2k) [a_m^(2k)(z) cos(m theta) + b_m^(2k)(z) sin(m theta)],
    c(m, k) = (-1/4)^k m! / (k! (k + m)!).

Near the axis a_m is the coefficient of r^m cos(m theta); the k >= 1 terms are the corrections
Laplace's equation requires where the strength changes along z. m = 0 is the round part (a_0 is
the axial potential) and has no skew. Texts that write the series with (r/2)^(m + 2k) /
(k! (k + m)!) use c_m = 2^m m! a_m.

Signs: ``evaluate`` returns the physical electric field, E = -grad V (V the electrostatic
potential), and B = +grad V for the magnetic kind, which defines the sign of the magnetic scalar
potential here (texts that write B = -mu0 grad Phi_m have V = -mu0 Phi_m). The force on an
electron rotates the magnetic pattern by 90/m degrees against the electrostatic one: a magnetic
cos(m theta) potential kicks like an electrostatic sin(m theta) one.

Truncation: order N keeps the transverse field to r^N, the longitudinal field to r^L (L =
``longitudinal_order``, default N) and the potential to r^(N + 1), which the transverse field
needs. The longitudinal field enters the ray equation multiplied by a slope, so with L = N every
term of the ray equation through order N is present and none beyond, for both field kinds and
the same way as ``LaplaceExpansion``. Pass L = N + 1 to make the field exactly the gradient of
the truncated potential.

Implementation notes
--------------------
Per harmonic and component (a or b) there are three series in u = r^2: ``P`` (the potential),
``Q`` (its u-derivative, for the transverse gradient 2 (x, y) dP/du) and ``Pz`` (its
z-derivative, the longitudinal field). r^m cos(m theta) and r^m sin(m theta) are the real and
imaginary parts of (x + i y)^m, built by recurrence (no atan2, no complex dtype). As in
``LaplaceExpansion``, a one-off plan gathers the needed derivatives into one coefficient tensor,
``multipole.derivative`` is called once per distinct (m, n), and one fused Horner pass evaluates
every series.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from math import factorial
from typing import NamedTuple

import torch

from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.fields.base import Field3D, MultipoleField
from em_ray_tracer.utilities.utils import as_tensor


def _c(m, k):  # reduces to _c_axial(k) at m = 0
    return (-0.25) ** k * factorial(m) / (factorial(k) * factorial(k + m))


class _Plan(NamedTuple):
    names: tuple  # (kind, m, series) per row of the fused Horner result
    K: int
    calls: tuple  # distinct (m, n): one multipole.derivative call each
    at: dict  # (m, n) -> [(kind, comp), ...] in the order they enter V
    idx: torch.Tensor
    cmat: torch.Tensor


class MultipoleExpansion(Field3D):
    """The 3D field of ``multipole`` expanded to ``order`` (transverse) and
    ``longitudinal_order`` (defaults to ``order``); the module docstring gives the truncation.
    ``evaluate`` also returns the potential when it is given a ``voltage``.
    """

    # field kind -> series it needs
    _KIND_SERIES = {
        "magnetic": ("Bz", "Bt"),
        "electrostatic": ("phiz", "phit", "phi"),
    }

    # name -> (derivative order of term k, constant of term k, source component)
    _SERIES = {  # name -> (component, derivative order of term k, constant of term k)
        "Pa": (0, lambda m, k: 2 * k, lambda m, k: _c(m, k)),
        "Pb": (1, lambda m, k: 2 * k, lambda m, k: _c(m, k)),
        "Qa": (0, lambda m, k: 2 * k + 2, lambda m, k: (k + 1) * _c(m, k + 1)),
        "Qb": (1, lambda m, k: 2 * k + 2, lambda m, k: (k + 1) * _c(m, k + 1)),
        "Pza": (0, lambda m, k: 2 * k + 1, lambda m, k: _c(m, k)),
        "Pzb": (1, lambda m, k: 2 * k + 1, lambda m, k: _c(m, k)),
    }

    def __init__(
        self, multipole: MultipoleField, order: int = 3, longitudinal_order: int | None = None
    ):
        super().__init__()
        self.multipole: MultipoleField = multipole
        self.radial_order = order
        self.longitudinal_order = order if longitudinal_order is None else longitudinal_order
        self.z_grid = None
        self.coeff_grid = None
        self.misses = 0
        self._precalc = False
        self._plan_cache = None

    # ------------------------------------------------------------------ plan

    def _count(self, m: int, name: str) -> int:
        """The number of terms k kept of the series ``name`` of harmonic m."""
        N, L = self.radial_order, self.longitudinal_order
        if name.startswith("Pz"):
            return max(0, (L - m) // 2 + 1)  # force order m+2k <= L
        if name[0] == "P":
            return max(0, (N + 1 - m) // 2 + 1)  # potential order m+2k <= N+1
        return max(0, (N + 1 - m) // 2)  # Q_k is P_{k+1}'s u-derivative

    def _build_plan(self) -> _Plan:
        count = self._count

        names = tuple(
            (kd, m, nm)
            for kd in self._present_kinds()
            for m in self.multipole.harmonics
            for nm in self._SERIES
            if count(m, nm) > 0 and not (m == 0 and nm.endswith("b"))  # s_0 = 0: no skew at m=0
        )
        S = len(names)
        K = max((count(m, nm) for _, m, nm in names), default=1)

        used = {
            (m, order_of(m, k), kd, comp)
            for kd, m, nm in names
            for comp, order_of, _ in [self._SERIES[nm]]
            for k in range(count(m, nm))
        }
        calls = tuple(sorted({(m, n) for m, n, _, _ in used}, key=lambda t: (t[1], t[0])))
        at = {c: sorted({(kd, comp) for m, n, kd, comp in used if (m, n) == c}) for c in calls}
        sources = [(m, n, kd, comp) for (m, n) in calls for kd, comp in at[(m, n)]]
        pos = {key: i for i, key in enumerate(sources)}

        idx = torch.full((K, S), len(sources), dtype=torch.long)  # pad -> zero entry
        cmat = torch.zeros(K, S, dtype=get_default_dtype())
        for s, (kd, m, nm) in enumerate(names):
            comp, order_of, c = self._SERIES[nm]
            for k in range(count(m, nm)):
                idx[k, s] = pos[(m, order_of(m, k), kd, comp)]
                cmat[k, s] = c(m, k)
        return _Plan(names, K, calls, at, idx, cmat)

    def _plan(self):
        key = (self.radial_order, self.longitudinal_order, tuple(self.multipole.harmonics))
        if self._plan_cache is None or self._plan_cache[0] != key:
            self._plan_cache = (key, self._build_plan())
            self._precalc = False
        return self._plan_cache[1]

    def _present_kinds(self):
        kinds = tuple(k for k in ("magnetic", "electrostatic") if k in self.multipole.fieldkind)
        if not kinds:
            raise ValueError("multipole.fieldkind has neither 'magnetic' nor 'electrostatic'")
        return kinds

    # ---------------------------------------------------------- coefficients
    def _coefficients(self, z: torch.Tensor) -> torch.Tensor:
        """Coefficient tensor at z: (K, S, 1) for 0-d z, (G, K, S, 1) for z of shape (G,)."""
        p = self._plan()
        vals = []
        for m, n in p.calls:
            d = self.multipole.derivative(m, n, z)  # {kind: (a, b)}
            vals.extend(d[kd][comp] for kd, comp in p.at[(m, n)])
        vals.append(torch.zeros_like(z))
        V = torch.stack(vals)  # (M+1, *z.shape)
        extra = (1,) * (V.dim() - 1)
        cm = p.cmat.to(dtype=V.dtype, device=V.device)
        coef = V[p.idx.to(V.device)] * cm.reshape(*cm.shape, *extra)  # (K, S, *z.shape)
        if coef.dim() > 2:
            coef = coef.movedim(2, 0)  # (G, K, S)
        return coef.unsqueeze(-1)

    def _grid_index(self, z):
        """The half-step index of z, or None off the grid and for a table of any other z
        (``tabulate``). Reading z is a host sync, so the integrator passes the index it already
        knows instead (``evaluate(k=...)``)."""
        if self.z_step is None:
            return None
        raw = (float(z) - self.z0) / self.z_step
        i = round(raw)
        if abs(raw - i) > self._index_tol or not (0 <= i < self._G):  # < not <=
            return None
        return i

    def _coeffs(self, z, k: int | None = None):
        """K tensors of shape (S, 1) holding the Horner coefficients at z, which is row
        ``k`` of the table if that is given."""
        if self._precalc:
            i = k if k is not None and 0 <= k < self._G else self._grid_index(z)
            if i is not None:
                return self._grid_a[i]
            self.misses += 1
        zv = as_tensor(z, dtype=get_default_dtype()).reshape(1)
        return self._coefficients(zv)[0].unbind(0)

    def tabulate(self, z: torch.Tensor) -> None:
        """Tabulate the coefficients at the values ``z`` [m] (1-D, any spacing), in the axial
        field's own coordinate; ``evaluate(..., k=row)`` then reads them at ``z[row]``.

        The table keeps its graph to the field's parameters and to ``z``. It replaces the one
        before it. Without ``k``, ``evaluate`` computes the coefficients at its own z.
        """
        z = as_tensor(z, dtype=get_default_dtype())
        coef = self._coefficients(z)  # (G, K, S, 1), part of the graph
        # a view, because the module would register a Parameter as one of its own
        self.z_grid, self.coeff_grid = z.view_as(z), coef
        # Python-side split once: no select/unbind autograd ops in the hot path
        # (a select on the big tensor costs an O(G) zero-fill in backward per call).
        # (K, S, 1) per grid point, for a compiled step: copied so that a row's strides do not
        # depend on the number of grid points, which would compile the step again for each
        self.coeff_rows = coef.contiguous().unbind(0)
        self._grid_a = tuple(row.unbind(0) for row in self.coeff_rows)
        self._G = len(z)
        self.z_step = None  # no even spacing to look z up by; ``pre_calc`` sets it
        self.misses = 0
        self._precalc = True

    def pre_calc(self, z0: torch.Tensor | float, z1: torch.Tensor | float, n_steps: int):
        """Tabulate the coefficients on the RK4 half-step grid z0 + k h/2, k = 0 .. 2 n_steps,
        with h = (z1 - z0) / n_steps, in the axial field's own coordinate.

        The grid is built from the endpoint tensors, so the table keeps its graph to them: a
        plane that ends a span inside a field moves the grid, and its gradient sees that.
        """
        z0 = as_tensor(z0, dtype=get_default_dtype())
        z1 = torch.as_tensor(z1, dtype=z0.dtype, device=z0.device)
        half = (z1 - z0) / (2 * n_steps)
        z_space = z0 + half * torch.arange(2 * n_steps + 1, dtype=z0.dtype, device=z0.device)

        self.tabulate(z_space)
        # what ``_grid_index`` needs to find a z on this grid
        self.z0, self.z_step = float(z0.detach()), float(half.detach())
        # a z recomputed in float32 lands ~1e-4 of a half-step off the grid point
        self._index_tol = max(1e-8, 1e5 * torch.finfo(z_space.dtype).eps)

    # ------------------------------------------------------ truncation error
    def first_omitted(self, r: torch.Tensor, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """An estimate of the error of the field at the distances ``r`` [m] from the axis, at
        ``z`` [m] (same shape), in the direction around the axis where it is largest. One entry
        per field kind, in T for "magnetic" and in V/m for "electrostatic".

        It is the size of the first term left out of the transverse field, for each harmonic m

            (m + 2q) |c(m, q)| r^(m + 2q - 1) |S_m^(2q)(z)|,    |S_m| = sqrt(a_m^2 + b_m^2),

        with q the first k for which m + 2k > N + 1. The error of one harmonic has this size
        where cos(m theta - atan2(b_m, a_m)) is +-1, and m / (m + 2q) of it halfway between.
        The sum over the harmonics is an upper bound: they need not be largest in one direction.

        The longitudinal field left out counts for m = 0 only, as in
        ``LaplaceExpansion.first_omitted``. That of a higher harmonic is of a lower order in r
        than the transverse one if N - m is odd, but it acts on a ray only times its slope. An
        octupole at order 3 lacks all of it: for a_4 = 1 / (1 + (z/w)^2) that is 1% of the field
        at r = 0.06 w, where the force on rays with slopes up to 0.1 is off by 0.1%.
        """
        size: dict[str, torch.Tensor] = {}
        for m in self.multipole.harmonics:
            k = self._count(m, "Pa")
            factor = (m + 2 * k) * abs(_c(m, k)) * r ** (m + 2 * k - 1)
            for kind, (a, b) in self.multipole.derivative(m, 2 * k, z).items():
                size[kind] = size.get(kind, 0) + factor * torch.hypot(a, b)
        if 0 in self.multipole.harmonics:
            k = self._count(0, "Pza")
            for kind, (a, _) in self.multipole.derivative(0, 2 * k + 1, z).items():
                size[kind] = torch.hypot(size[kind], _c(0, k) * r ** (2 * k) * a)
        return size

    # ------------------------------------------------------- fused evaluation
    @staticmethod
    def _horner(a, u):
        """All series at once. a: K tensors (S, 1), u: (n,) -> (S, n), row s = sum_k a[k][s] u^k."""
        K = len(a)
        if K == 1:
            return a[0].expand(-1, u.shape[0])
        acc = torch.addcmul(a[-2], a[-1], u)
        for k in range(K - 3, -1, -1):
            acc = torch.addcmul(a[k], acc, u)
        return acc

    def evaluate(self, x, y, z, *, voltage=None, k=None):
        names, harmonics, kinds = (
            self._plan().names,
            self.multipole.harmonics,
            self._present_kinds(),
        )
        return self._fields(names, harmonics, kinds, self._coeffs(z, k), x, y, voltage)

    def pure_fields(self) -> tuple[tuple, Callable]:
        """A key, and ``fields(a, x, y, voltage)``: ``evaluate`` from the coefficients ``a`` of
        one grid point (a row of ``coeff_rows``), with nothing else read from the expansion, so
        that ``torch.compile`` can fuse it into a step. Equal keys give equal functions."""
        static = (self._plan().names, tuple(self.multipole.harmonics), self._present_kinds())
        return ("multipole", *static), partial(MultipoleExpansion._fields, *static)

    @staticmethod
    def _fields(names: tuple, harmonics, kinds: tuple, a, x, y, voltage=None):
        """E, B and, given a voltage, the potential at (x, y), from coefficients ``a``: K
        tensors (S, 1), or one (K, S, 1), whose rows are the series ``names``."""
        u = torch.addcmul(x * x, y, y)
        s = dict(zip(names, MultipoleExpansion._horner(a, u).unbind(0)))
        zero = torch.zeros_like(x)

        # cos/sin of m*theta times r^m, as real polynomials: no atan2, no complex dtype
        cm, sm = [torch.ones_like(x)], [zero]
        for _ in range(max(harmonics)):
            c0, s0 = cm[-1], sm[-1]
            cm.append(c0 * x - s0 * y)
            sm.append(s0 * x + c0 * y)

        def grad(kind):
            def g(m, nm):
                return s.get((kind, m, nm), zero)

            V = Vx = Vy = Vz = zero
            for m in harmonics:
                Pa, Pb = g(m, "Pa"), g(m, "Pb")
                Q = cm[m] * g(m, "Qa") + sm[m] * g(m, "Qb")
                V = V + cm[m] * Pa + sm[m] * Pb
                Vx = Vx + 2 * x * Q
                Vy = Vy + 2 * y * Q
                if m > 0:
                    Vx = Vx + m * (cm[m - 1] * Pa + sm[m - 1] * Pb)
                    Vy = Vy + m * (cm[m - 1] * Pb - sm[m - 1] * Pa)
                Vz = Vz + cm[m] * g(m, "Pza") + sm[m] * g(m, "Pzb")
            return V, torch.stack((Vx, Vy, Vz), dim=-1)

        none = torch.zeros(len(x), 3, dtype=x.dtype, device=x.device)
        phi_e, grad_e = grad("electrostatic") if "electrostatic" in kinds else (zero, none)
        _, B = grad("magnetic") if "magnetic" in kinds else (zero, none)
        E = -grad_e  # the physical field: E = -grad(phi)
        if voltage is None:
            return E, B, None
        return E, B, phi_e + voltage

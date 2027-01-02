"""Off-axis expansion of an axisymmetric field from its axial profile.

Laplace's equation fixes the off-axis field term by term from the axial profile F(z):

    F_z = sum_{n=0..N}  (-1)^n / (2^(2n) (n!)^2)       r^(2n)   F^(2n)(z)
    F_x = sum_{n=1..N}  (-1)^n / (2^(2n-1) (n-1)! n!)  x r^(2n-2) F^(2n-1)(z)
    F_y = the same with y in place of x

For a magnetic lens F is the axial B_z and (F_x, F_y, F_z) is B. For an electrostatic lens the
same series with F = phi give the potential phi(r, z) (the F_z line) and its gradient;
``evaluate`` returns the physical field E = -grad(phi).

Truncating at N leaves exactly one unpaired term in the divergence,
(-1)^N / (2^(2N) (N!)^2) r^(2N) F^(2N+1)(z); asserting that identity is a good test.

Order 1 is the paraxial field. The exact kinematics of the ray equation already add third-order
terms on top of it (for a strong Glaser lens most of C30, see
examples/other-examples/spherical_aberration.py);
order 3 adds the field's own third-order terms, which make C30 exact. Order N keeps the
transverse field to r^N, the longitudinal field to r^L (L = ``longitudinal_order``, default N,
so r^(N - 1) for odd N) and the potential to r^(N + 1), which the transverse field needs. The
longitudinal field enters the ray equation multiplied by a slope, so with L = N every term of
the ray equation through order N is present and none beyond, for both field kinds. For odd N
the truncated field is then divergence-free; pass L = N + 1 instead to make it exactly the
gradient of the truncated potential. The two choices differ only at order N + 2. Reference
implementation: ``laplaceExpansion`` in the em-widgets kit (kit/nonparaxial.js).

Implementation notes
--------------------
``axial.derivative(n, z)`` returns a dict ``{"magnetic": ..., "electrostatic": ...}``; there is no
field-kind attribute any more. Which of the two fields exist is read once from that dict (keys that
are present and not None). All the series (Bz, Bt, phiz, phit, phi) are polynomials in u = r^2
with coefficients ``const_k * d^(m_k)/dz^(m_k)`` of the axial profile, so they are evaluated together:

  * a one-off *plan* lists the distinct (kind, derivative order) pairs that are needed and a
    gather-index / constant matrix that turns those derivatives into a coefficient tensor
    ``(K, S, 1)`` (K = max number of terms, S = number of series; short series are zero padded);
  * ``axial.derivative`` is called once per distinct order (not once per series and term);
  * one fused Horner pass (K-1 ``addcmul`` calls) evaluates all S series at once.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from math import factorial
from typing import NamedTuple

import torch

from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.fields.base import AxialField, Field3D
from em_ray_tracer.utilities.utils import as_tensor, device_of


def _c_axial(k: int) -> float:
    return (-0.25) ** k / factorial(k) ** 2


def _c_trans(k: int) -> float:  # includes the -1/2 prefactor
    return -0.5 * (-0.25) ** k / (factorial(k) * factorial(k + 1))


class _Plan(NamedTuple):
    names: tuple  # series evaluated, in row order of the fused Horner result
    K: int  # max number of terms over those series (rows of the coefficient tensor)
    orders: tuple  # distinct derivative orders -> one axial.derivative call each
    kinds_at: dict  # order -> kinds ("magnetic"/"electrostatic") read from that call
    idx: torch.Tensor  # (K, S) long: which derivative value feeds coefficient (k, s)
    cmat: torch.Tensor  # (K, S): constant of coefficient (k, s), 0 for padding


class RefitError(NamedTuple):
    """``LaplaceExpansion.refit_error`` for one field kind, in T or V/m. The error is the sum of
    the first two, (2, points) each: the longitudinal and the transverse field."""

    spline: torch.Tensor  # from the terms that are kept: the profile of the trace is not exact
    omitted: torch.Tensor  # the first terms left out
    uncertainty: torch.Tensor  # of the error, the largest over the points
    refits: list  # the other splines through the samples
    best: torch.Tensor  # which of them the error is measured from

    def settings(self) -> dict:
        """The ``B_kwargs`` that give the trace that spline (a host read)."""
        return self.refits[int(self.best)].settings


class LaplaceExpansion(Field3D):
    """The 3D field of ``axial`` expanded to ``order`` (transverse) and
    ``longitudinal_order`` (defaults to ``order``); the module docstring gives the truncation.
    ``evaluate`` also returns the potential when it is given a ``voltage``.
    """

    # field kind -> series it needs
    _KIND_SERIES = {
        "magnetic": ("Bz", "Bt"),
        "electrostatic": ("phiz", "phit", "phi"),
    }

    # series -> (axial kind it is built from, derivative order of term k, constant of term k)
    _SERIES = {
        "Bz": ("magnetic", lambda k: 2 * k, _c_axial),
        "Bt": ("magnetic", lambda k: 2 * k + 1, _c_trans),
        "phiz": ("electrostatic", lambda k: 2 * k + 1, _c_axial),
        "phit": ("electrostatic", lambda k: 2 * k + 2, _c_trans),
        "phi": ("electrostatic", lambda k: 2 * k, _c_axial),
    }

    def __init__(self, axial: AxialField, order: int = 3, longitudinal_order: int | None = None):
        super().__init__()
        self.axial: AxialField = axial
        self.order = order
        self.longitudinal_order = order if longitudinal_order is None else longitudinal_order
        self.z_grid = None
        self.coeff_grid = None
        self.misses = 0
        self._precalc = False
        self._plan_cache = None

    # ------------------------------------------------------------------ plan
    def _present_kinds(self) -> tuple:
        """Which of the two fields the axial profile provides: its ``kinds`` (a ``FieldSpan``)
        or ``fieldkind`` (an ``AxialAnalytical``) if it has them, else one probe call at z = 0,
        order 0. A span in lab z need not contain z = 0, so it must not be probed there."""
        present = getattr(self.axial, "kinds", None) or getattr(self.axial, "fieldkind", None)
        if present is None:
            at = torch.zeros(1, dtype=get_default_dtype(), device=device_of(self.axial))
            probe = self.axial.derivative(0, at)
            present = tuple(k for k, v in probe.items() if v is not None)
        kinds = tuple(k for k in self._KIND_SERIES if k in present)
        if not kinds:
            raise ValueError("axial.derivative returned neither 'magnetic' nor 'electrostatic'")
        return kinds

    def _counts(self) -> dict[str, int]:
        """The number of terms kept of each series."""
        N, L = self.order, self.longitudinal_order
        return {
            "Bz": L // 2 + 1,
            "Bt": max(0, (N - 1) // 2 + 1),
            "phiz": L // 2 + 1,
            "phit": max(0, (N + 1) // 2),
            "phi": (N + 1) // 2 + 1,
        }

    def _build_plan(self) -> _Plan:
        counts = self._counts()
        names = tuple(nm for kd in self._present_kinds() for nm in self._KIND_SERIES[kd])
        S, K = len(names), max(counts[nm] for nm in names)

        used = {
            (self._SERIES[nm][0], self._SERIES[nm][1](k))
            for nm in names
            for k in range(counts[nm])
        }
        sources = sorted(used, key=lambda t: (t[1], t[0]))  # (kind, order), by order
        pos = {key: i for i, key in enumerate(sources)}

        idx = torch.full((K, S), len(sources), dtype=torch.long)  # len(sources) -> the zero pad
        cmat = torch.zeros(K, S, dtype=get_default_dtype())
        for s, nm in enumerate(names):
            skind, order_of, c = self._SERIES[nm]
            for k in range(counts[nm]):
                idx[k, s] = pos[(skind, order_of(k))]
                cmat[k, s] = c(k)

        orders = tuple(sorted({n for _, n in sources}))
        kinds_at = {n: [kd for kd, m in sources if m == n] for n in orders}
        return _Plan(names, K, orders, kinds_at, idx, cmat)

    def _plan(self) -> _Plan:
        key = (self.order, self.longitudinal_order)
        if self._plan_cache is None or self._plan_cache[0] != key:
            self._plan_cache = (key, self._build_plan())
            self._precalc = False  # the table belongs to the old plan: build it again
        return self._plan_cache[1]

    # ---------------------------------------------------------- coefficients
    def _coefficients(self, z: torch.Tensor) -> torch.Tensor:
        """Coefficient tensor at z: (K, S, 1) for 0-d z, (G, K, S, 1) for z of shape (G,)."""
        p = self._plan()
        vals = []
        for n in p.orders:  # one derivative call per distinct order
            d = self.axial.derivative(n, z)
            vals.extend(d[kd] for kd in p.kinds_at[n])
        vals.append(torch.zeros_like(vals[0]))  # padding entry (constant is 0 there)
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
        ``z`` [m] (same shape): the size of the first term left out of its longitudinal and of
        its transverse series, taken together. One entry per field kind, in T for "magnetic" and
        in V/m for "electrostatic".

        For order N the two terms go as r^(N + 1) and r^(N + 2). Both count, because each has
        zeros in z where the other has none. Where the terms left out have one sign the estimate
        is too low, as at the centre of a Glaser lens, and where they cancel too high. Within the
        convergence radius it is mostly within a factor of 2 of an error of 1%
        (``tests/test_field_error.py``); near that radius and beyond it only says that the error
        is large.
        """
        omitted = self.omitted_field(r, z)
        return {kind: torch.linalg.vector_norm(f, dim=0) for kind, f in omitted.items()}

    def omitted_field(
        self, r: torch.Tensor, z: torch.Tensor, derivatives: Callable | None = None
    ) -> dict[str, torch.Tensor]:
        """The two terms of ``first_omitted`` with their signs, (2, points) per field kind: the
        longitudinal and the transverse field. ``derivatives`` takes the place of the method of
        that name of the profile, to try another spline through the same samples."""
        terms = self._terms(r, omitted=True)
        derivatives = derivatives or self.axial.derivatives
        return self._sum(terms, derivatives(self._orders(terms), z))

    def refit_error(
        self, lens, r: torch.Tensor, z: torch.Tensor, field=None
    ) -> dict[str, "RefitError"]:
        """An estimate of the error of the field of ``lens``, whose profile is sampled, at the
        distances ``r`` [m] from its axis, at ``z`` [m] (same shape), per field kind. ``field``
        takes the place of the lens's own, to try another spline through the same samples.

        The field B that the trace used, from its own spline, is compared with fields R_k from
        other splines through the same samples (``SampledAxialField.refits``, k = 0, 1, ... from
        coarse to fine). R_k has one term more in its longitudinal and in its transverse series:

            U_k = max |R_(k + 1) - R_k|  over the points (r, z),
            error = R_k - B,  uncertainty = U_k,  for the k with the smallest U_k.

        A spline that is too coarse changes with more coefficients because it misses the profile,
        one that is too fine because it follows the noise, so U_k is smallest in between. This
        needs no noise level, and the noise need not be random: it may be the kinks of a mesh.
        For an exact profile R_k - B would be the first terms left out (``first_omitted``). An
        error that all samples share, such as that of a coarse mesh, does not show.
        """
        kept, omitted = self._terms(r, omitted=False), self._terms(r, omitted=True)
        orders = self._orders(kept + omitted)
        traced = self._sum(kept, lens.axial_derivatives(orders, z, field=field))
        series, refits = [], lens.field.refits(orders[-1])
        for refit in refits:
            derivatives = lens.axial_derivatives(orders, z, field=refit)
            series.append((self._sum(kept, derivatives), self._sum(omitted, derivatives)))
        errors = {}
        for kind, used in traced.items():
            if len(series) < 2:  # nothing to compare
                nothing = torch.zeros_like(used)
                unknown = used.new_tensor(torch.inf)
                errors[kind] = RefitError(nothing, nothing, unknown, refits, z.new_zeros(()))
                continue
            first, last = (torch.stack([s[i][kind] for s in series]) for i in (0, 1))
            change = torch.linalg.vector_norm((first + last).diff(dim=0), dim=1).amax(1)
            k = change.argmin()
            errors[kind] = RefitError(first[k] - used, last[k], change[k], refits, k)
        return errors

    def _terms(self, r: torch.Tensor, omitted: bool) -> list[tuple[str, int, int, torch.Tensor]]:
        """The terms of the field at the distances ``r`` from the axis, as ``(kind, row, n,
        factor)``: ``factor`` times the n-th derivative of the profile of that kind, in the
        longitudinal field (``row`` 0) or the transverse one (1). Either the terms that are kept,
        or the first one left out of each series."""
        counts, terms = self._counts(), []
        for kind in self._present_kinds():
            # the longitudinal field, and the transverse one, which is x or y times its series
            for row, name in enumerate(self._KIND_SERIES[kind][:2]):
                _, order_of, constant = self._SERIES[name]
                ks = (counts[name],) if omitted else range(counts[name])
                terms += [(kind, row, order_of(k), constant(k) * r ** (2 * k + row)) for k in ks]
        return terms

    @staticmethod
    def _orders(terms) -> list[int]:
        return sorted({n for _, _, n, _ in terms})

    @staticmethod
    def _sum(terms, derivatives: dict[int, dict]) -> dict[str, torch.Tensor]:
        """``{kind: (2, points)}``, the longitudinal and the transverse field of ``terms``."""
        rows: dict[str, list] = {}
        for kind, row, n, factor in terms:
            parts = rows.setdefault(kind, [0.0, 0.0])
            parts[row] = parts[row] + factor * derivatives[n][kind]
        return {kind: torch.stack(parts) for kind, parts in rows.items()}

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

    def evaluate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        *,
        voltage: float | None = None,
        k: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        return self._fields(self._plan().names, self._coeffs(z, k), x, y, voltage)

    def pure_fields(self) -> tuple[tuple, Callable]:
        """A key, and ``fields(a, x, y, voltage)``: ``evaluate`` from the coefficients ``a`` of
        one grid point (a row of ``coeff_rows``), with nothing else read from the expansion, so
        that ``torch.compile`` can fuse it into a step. Equal keys give equal functions."""
        names = self._plan().names
        return ("laplace", names), partial(LaplaceExpansion._fields, names)

    @staticmethod
    def _fields(names: tuple, a, x, y, voltage=None):
        """E, B and, given a voltage, the potential at (x, y), from coefficients ``a``: K
        tensors (S, 1), or one (K, S, 1), whose rows are the series ``names``."""
        u = torch.addcmul(x * x, y, y)
        s = dict(zip(names, LaplaceExpansion._horner(a, u).unbind(0)))
        n = len(x)
        if "phiz" in s:  # the series are grad(phi); the physical field is E = -grad(phi)
            E = -torch.stack((x * s["phit"], y * s["phit"], s["phiz"]), dim=-1)
        else:
            E = x.new_zeros(n, 3)
        if "Bz" in s:
            B = torch.stack((x * s["Bt"], y * s["Bt"], s["Bz"]), dim=-1)
        else:
            B = x.new_zeros(n, 3)
        if voltage is None:
            return (E, B, None)
        # no electrostatic part: the potential is just the constant voltage
        phi = s["phi"] + voltage if "phi" in s else x.new_zeros(n) + voltage
        return (E, B, phi)

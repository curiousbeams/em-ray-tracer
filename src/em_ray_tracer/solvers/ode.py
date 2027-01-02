"""ODE ray tracing through field components.

Gaps are exact drifts, thin elements act as they do under the transfer-matrix solver, and fields
are integrated with the chosen integrator, RK4 or Dormand-Prince 5(4) in equal steps, or
Dormand-Prince in steps that follow its error estimate:

- round fields arrive as ``FieldSpan`` segments (``cross``), superposed where they overlap, and
  work with both the paraxial and the non-paraxial equations;
- multipole and 3D components arrive as ``FieldPiece`` segments (``cross``), one field each,
  in pieces where thin components sit inside them, with the non-paraxial equations only.

Maps and image searches made internally (``span_transfer_map``, ``field_transfer_map``,
``OpticalSystem.gaussian_image``) use RK4 with a step from ``map_integrator``, so that small
lenses are resolved as well as large ones.

A system of thin elements traces identically under either solver.
"""

import copy
import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from functools import partial
from itertools import pairwise
from typing import NamedTuple, Self

import torch
from torch.utils.checkpoint import checkpoint

from em_ray_tracer.components.base import ComponentBase
from em_ray_tracer.components.field_lenses import FieldComponent, MultipoleFieldLens
from em_ray_tracer.constants import ETA, get_default_dtype, lorentz_factor, relativistic_potential
from em_ray_tracer.fields.laplace_axial import LaplaceExpansion
from em_ray_tracer.fields.laplace_multipole import MultipoleExpansion
from em_ray_tracer.rays import DELTA, STATE_DIM, XP, YP, Rays, X, Y
from em_ray_tracer.solvers import compiled
from em_ray_tracer.solvers.base import SolverBase
from em_ray_tracer.solvers.compiled import in_frame, reach_ratio
from em_ray_tracer.solvers.integrators import (
    DOPRI45_NODES,
    RHS,
    dopri45_error,
    dopri45_step,
    rk4_step,
    step_factor,
)
from em_ray_tracer.solvers.params import IntegratorParams, IntegratorParamsType
from em_ray_tracer.system import FieldPiece, FieldSpan
from em_ray_tracer.transfer_map import TransferMap
from em_ray_tracer.utilities.utils import as_tensor, device_of, warn


def state_derivative(xp, xpp, yp, ypp) -> torch.Tensor:
    """d/dz [x, x', y, y', delta] from its components; delta is constant."""
    return torch.stack([xp, xpp, yp, ypp, torch.zeros_like(xp)], dim=-1)


class Kernel(NamedTuple):
    """The bound equations as a pure function, for ``torch.compile`` (``solvers.compiled``).

    ``rhs(z, state, row, voltage)`` is d state / dz in the field's own frame, from ``row``,
    the tabulated coefficients at z, and reads nothing else, so that equal ``key`` give equal
    functions. ``rows`` holds the table, one entry per point of the half-step grid, and
    ``voltage`` is the beam voltage the equations were bound to.
    """

    key: tuple
    rhs: Callable
    rows: tuple
    voltage: float


class _HalfStepTable:
    """Rows of z-dependent coefficients on the RK4 half-step grid z_start + k h/2, k = 0 .. 2n."""

    def __init__(self, z_start: float, step: float, n_steps: int, values: torch.Tensor):
        self.z_start, self.step, self.n_steps = z_start, step, n_steps
        self.values = values  # (2n + 1, K), used for batched lookups
        self.rows = values.unbind(0)

    def index(self, z) -> torch.Tensor:
        """Half-step grid index of z (long tensor, same shape as z; 0-d for a scalar).

        Checking z against the grid reads it back from the device (a host sync), so the
        integrator passes the index it already knows instead (``rows``).
        """
        z = torch.as_tensor(z, dtype=self.values.dtype, device=self.values.device).detach()
        k = (z - self.z_start) / (self.step / 2)
        k_round = torch.round(k)
        tol = max(1e-6, 1e5 * torch.finfo(z.dtype).eps)  # float32 grids land ~1e-4 off
        bad = ((k - k_round).abs() > tol) | (k_round < 0) | (k_round > 2 * self.n_steps)
        if bad.any():
            z_bad = z[bad].flatten()[0]  # first offending value, for the message
            raise ValueError(f"z = {float(z_bad):.6g} m is not on the half-step grid")
        return k_round.long()

    def at(self, z) -> torch.Tensor:
        """Rows at z: shape (K,) for scalar z, (*z.shape, K) for batched z."""
        idx = self.index(z)
        if idx.ndim == 0:
            return self.rows[int(idx)]
        return self.values[idx]  # advanced indexing; differentiable


class EquationsOfMotion(ABC):
    """Right-hand side of the ray equation in the z-domain, on the state [x, x', y, y', delta].

    ``bind`` fixes the field span (one or more superposed field components) and the beam
    voltage, and sets ``f(z, state) -> d state / dz`` (with d delta / dz = 0), in the lab
    frame, with ``z`` absolute. Evaluate axial-field derivatives once per ``z`` (a scalar) and
    broadcast them over the rays.
    """

    @abstractmethod
    def bind(self, field_component: FieldSpan, voltage: float): ...

    def __call__(self, z: torch.Tensor, state: torch.Tensor, index: int | None = None):
        """d state / dz at z. ``index``, if given, is z's row in the table that ``pre_calc`` or
        ``tabulate`` made, which is then read without reading z (see ``rk4_step`` and
        ``dopri45_step``)."""
        return self.f(z, state, index)

    @abstractmethod
    def tabulate(self, z: torch.Tensor) -> None:
        """Tabulate the coefficients of the bound equations at the absolute positions ``z`` [m]
        (1-D, any spacing): evaluating with ``index=row`` then reads them at ``z[row]``. The
        table keeps its graph to the fields and to ``z``, and replaces the one before it."""

    def misalign(self, shift: torch.Tensor, tilt: torch.Tensor, pivot: torch.Tensor) -> None:
        """Evaluate the bound equations in the frame of a field shifted by ``shift`` and tilted
        by ``tilt`` (slopes) about ``pivot``, after ``bind``.

        The frame is the one ``ComponentBase.transfer_map`` uses: x_l = x - s_x - t_x (z -
        pivot), x_l' = x' - t_x, at the same z. Then d x / dz = x_l' + t_x and d x' / dz =
        x_l'', so the field is integrated where it is, not where the axis is. For a shift this
        is exact. For a tilt it is the small-angle form: exact for the paraxial equations,
        and for the non-paraxial ones correct to first order in the tilt (it neglects the
        tilt's change of the axial coordinate, of order t x).
        """
        f_local = self.f

        def f(z: torch.Tensor, state: torch.Tensor, index: int | None = None) -> torch.Tensor:
            return in_frame(lambda local: f_local(z, local, index), z, state, shift, tilt, pivot)

        self.f = f

    def kernel(self) -> Kernel | None:
        """The equations as a ``Kernel`` after ``pre_calc``, or None where they are not
        tabulated (they then step as they are)."""
        return None


class ParaxialEquations(EquationsOfMotion):
    """The linearized ray equation.

    In the frame rotating with the Larmor angle (Hawkes & Kasper), with gamma the Lorentz
    factor and phi_hat the relativistic potential (``constants``):

        r'' + (gamma phi' / 2 phi_hat) r' + ((gamma phi'' + eta^2 B^2) / 4 phi_hat) r = 0

    Implement it in the lab frame instead, so the Larmor rotation appears as x-y coupling and
    the output is directly comparable with the transfer-matrix solver. With s = eta/sqrt(phi_hat):

        x'' = -(gamma phi'/2 phi_hat) x' - (gamma phi''/4 phi_hat) x - s (B y' + B' y / 2)
        y'' = -(gamma phi'/2 phi_hat) y' - (gamma phi''/4 phi_hat) y + s (B x' + B' x / 2)

    The magnetic signs follow ``equationsOfMotion`` in the em-widgets kit (kit/nonparaxial.js).
    Substituting x + iy = w exp(i theta), with theta' = s B / 2, recovers the rotating-frame
    equation above. Checked against the Glaser closed form (tests/test_closed_forms.py) and, for
    electrostatic lenses and the sense of the rotation, in tests/test_paraxial.py.

    A ray with energy deviation delta (the state's last column, ``(E - E0) / E0``) sees the
    potential phi + delta V everywhere, V the beam voltage: this is what gives field lenses
    their chromatic aberration. With ``chromatic`` set (the solver sets it when the bundle has
    any delta), the coefficients are evaluated per ray; otherwise they come from the table.
    """

    chromatic: bool = False

    def __init__(self):
        self.f: RHS | None = None
        self.span: FieldSpan | None = None
        self.voltage = None
        self.rows: Sequence[torch.Tensor] | None = None  # the table, one entry per z
        self.table: _HalfStepTable | None = None  # to look z up, if the table is ``pre_calc``'s

    def coefficients(self, z: torch.Tensor) -> torch.Tensor:
        """The axial field at z, (phi, phi', phi'', B, B'), and the coefficients of the
        equations for delta = 0, (S, S', D, L), stacked on a last axis of 9. phi is the beam
        potential (voltage plus the electrostatic profile).

        Deliberately not under torch.no_grad(): the graph back to the field values is kept.
        Works for a 0-d z (on-the-fly) and for a whole grid (table build).
        """
        span: FieldSpan = self.field_component
        zero = torch.zeros_like(z)
        b = db = dphi = d2phi = zero
        phi = self.voltage + zero
        d0 = span.axial_derivative(0, z)
        d1 = span.axial_derivative(1, z)
        for key in d0.keys():
            match key:
                case "electrostatic":
                    phi = phi + d0["electrostatic"]
                    dphi = d1["electrostatic"]
                    d2phi = span.axial_derivative(2, z)["electrostatic"]
                case "magnetic":
                    b = d0["magnetic"]
                    db = d1["magnetic"]
                case _:
                    raise Warning("Unknown field present : ", key)
        S, dS, D, L = self._derived(phi, dphi, d2phi, b, db)
        return torch.stack([phi, dphi, d2phi, b, db, S, dS, D, L], dim=-1)

    @staticmethod
    def _derived(phi, dphi, d2phi, b, db):
        """(S, S', D, L) from the potential and field: S, S' magnetic, D, L electrostatic."""
        gamma, phi_hat = lorentz_factor(phi), relativistic_potential(phi)
        s = ETA / phi_hat.sqrt()
        return s * b, s * db, gamma * dphi / (2 * phi_hat), gamma * d2phi / (4 * phi_hat)

    def _row(self, z, index: int | None = None) -> torch.Tensor:
        if self.rows is not None and index is not None:
            return self.rows[index]
        if self.table is not None:
            return self.table.at(z)
        return self.coefficients(as_tensor(z, dtype=get_default_dtype()))  # on the fly

    def bind(self, field_component: FieldSpan, voltage: float):
        self.field_component, self.voltage = field_component, voltage
        self.rows = self.table = None

        def f(z: torch.Tensor, state: torch.Tensor, index: int | None = None) -> torch.Tensor:
            return self._derivative(state, self._row(z, index), voltage, self.chromatic)

        self.f = f

    @staticmethod
    def _derivative(state, row, voltage, chromatic: bool) -> torch.Tensor:
        """d state / dz from the coefficient row (``coefficients``) at z."""
        phi, dphi, d2phi, b, db, S, dS, D, L = row.unbind(-1)
        x, xp, y, yp = state[..., X], state[..., XP], state[..., Y], state[..., YP]
        if chromatic:  # each ray's own potential
            S, dS, D, L = ParaxialEquations._derived(
                phi + state[..., DELTA] * voltage, dphi, d2phi, b, db
            )
        return state_derivative(
            xp,
            -D * xp - L * x - (S * yp + dS * y / 2),
            yp,
            -D * yp - L * y + (S * xp + dS * x / 2),
        )

    def kernel(self) -> Kernel | None:
        if self.table is None:
            return None
        chromatic = bool(self.chromatic)

        def rhs(z, state, row, voltage):
            return ParaxialEquations._derivative(state, row, voltage, chromatic)

        return Kernel(("paraxial", chromatic), rhs, self.table.rows, self.voltage)

    def tabulate(self, z: torch.Tensor) -> None:
        self.rows, self.table = self.coefficients(z).unbind(0), None

    def pre_calc(self, n_steps: int) -> None:
        """Tabulate the coefficients on z_start + k*step/2, k = 0 .. 2*n_steps, for fixed-step RK4."""
        z_start = self.field_component.z0
        z_end = self.field_component.z1
        step = (z_end - z_start) / n_steps
        k = torch.arange(2 * n_steps + 1, dtype=step.dtype, device=step.device)
        grid = z_start + (step / 2) * k
        self.table = _HalfStepTable(z_start, step, n_steps, self.coefficients(grid))
        self.rows = self.table.rows


class _LensHarmonics:
    """A ``MultipoleFieldLens`` seen as a ``MultipoleField`` in lab z, tapered at its ends: the
    interface ``MultipoleExpansion`` reads (``FieldSpan`` plays the same part for round fields)."""

    def __init__(self, lens: MultipoleFieldLens):
        self.lens = lens
        self.harmonics = lens.field.harmonics
        self.fieldkind = lens.field.fieldkind

    def derivative(self, m: int, n: int, z: torch.Tensor) -> dict:
        return self.lens.axial_derivative(m, n, z)


class NonParaxialEquations(EquationsOfMotion):
    """The coupled 3D ray equations, with the off-axis field to ``expansion_order``: from
    ``LaplaceExpansion`` for round fields, ``MultipoleExpansion`` for multipole lenses, or the
    3D map itself.

    For 3D fields, the non-paraxial equations of motion are in a true untruncated form.
    The order specified only determines the order of the off-axis field expansion in case of a
    round or multipole field lens. As in :class:`ParaxialEquations`, a ray with energy
    deviation delta sees the potential phi + delta V.

    ``field_tolerance`` is the estimated error of the off-axis field of a round or multipole lens
    above which a trace warns, or None, the default, for no estimate (``ODESolver.nonparaxial``).
    """

    def __init__(self, expansion_order: int = 3, field_tolerance: float | None = None):
        if not isinstance(expansion_order, int) or (expansion_order <= 0):
            raise ValueError(
                f"The expansion order must be an integer and greater then 0, it is now {expansion_order, type(expansion_order)}"
            )
        if field_tolerance is not None and not field_tolerance > 0:
            raise ValueError(f"field_tolerance must be positive or None, got {field_tolerance!r}")
        self.expansion_order = expansion_order
        self.field_tolerance = field_tolerance
        self.f: RHS | None = None

    def bind(self, field_component: FieldSpan | FieldPiece | FieldComponent, voltage: float):
        # the expansion of the summed profiles, in lab z; it lives here, not on a component
        self.field_component, self.voltage = field_component, voltage
        target = (
            field_component.component
            if isinstance(field_component, FieldPiece)
            else field_component
        )
        match target.is_field:
            case "axial":
                self.field = LaplaceExpansion(target, order=self.expansion_order)
            case "3D":
                self.field = target
            case "multipole":
                self.field = MultipoleExpansion(_LensHarmonics(target), order=self.expansion_order)
            case _:
                raise TypeError(
                    f"type of field component is unknown, got {field_component.is_field}"
                )

        def f(z: torch.Tensor, state: torch.Tensor, index: int | None = None) -> torch.Tensor:
            E, B, p = self.field.evaluate(
                state[..., X], state[..., Y], z, voltage=voltage, k=index
            )
            return self._derivative(state, E, B, p, voltage)

        self.f = f

    @staticmethod
    def _derivative(state, E, B, p, voltage) -> torch.Tensor:
        """d state / dz from the fields E, B and the potential p at the rays."""
        xp, yp = state[..., XP], state[..., YP]

        w = torch.sqrt(1 + xp**2 + yp**2)

        e_x = E[..., 0]
        e_y = E[..., 1]
        e_z = E[..., 2]

        b_x = B[..., 0]
        b_y = B[..., 1]
        b_z = B[..., 2]

        p = p + state[..., DELTA] * voltage  # a ray's energy deviation shifts its potential
        gamma = lorentz_factor(p)
        phi_hat = relativistic_potential(p)
        s = ETA / torch.sqrt(phi_hat)

        # E is the physical field; the electron's charge is -e, hence the minus sign
        dxpdz = -(w**2) * (gamma / (2 * phi_hat)) * (e_x - xp * e_z) + s * w * (
            b_y * (1 + xp**2) - b_z * yp - xp * yp * b_x
        )
        dypdz = -(w**2) * (gamma / (2 * phi_hat)) * (e_y - yp * e_z) - s * w * (
            b_x * (1 + yp**2) - b_z * xp - xp * yp * b_y
        )

        return state_derivative(xp, dxpdz, yp, dypdz)

    def kernel(self) -> Kernel | None:
        """After ``pre_calc``, for a round or multipole expansion; a 3D map is interpolated as
        it is, so it has no table."""
        field = getattr(self, "field", None)
        if not getattr(field, "_precalc", False) or not hasattr(field, "pure_fields"):
            return None
        key, fields = field.pure_fields()

        def rhs(z, state, row, voltage):
            E, B, p = fields(row, state[..., X], state[..., Y], voltage)
            return NonParaxialEquations._derivative(state, E, B, p, voltage)

        return Kernel(
            ("nonparaxial", self.expansion_order, *key), rhs, field.coeff_rows, self.voltage
        )

    def tabulate(self, z: torch.Tensor) -> None:
        if hasattr(self.field, "tabulate"):  # a 3D map is interpolated as it is
            self.field.tabulate(z)

    def pre_calc(self, n_steps: int):
        """Tabulate the expansion's coefficients on the RK4 half-step grid of the bound span or
        component (a 3D map is interpolated as it is, so it has nothing to tabulate)."""
        fc = self.field_component
        if not hasattr(self.field, "pre_calc"):
            return
        if isinstance(fc, (FieldSpan, FieldPiece)):
            self.field.pre_calc(fc.z0, fc.z1, n_steps=n_steps)
        else:
            self.field.pre_calc(fc.z_start, fc.z_end, n_steps=n_steps)


def _inside(z: torch.Tensor, r: torch.Tensor, n: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """``z`` and ``r`` at the ends of the steps, and at ``n`` points evenly inside each step, with
    ``r`` interpolated between its ends. The field can peak inside a long step, where neither end
    sees it, while the rays move little over one step: adaptive steps in float32 grow to a third of
    a lens."""
    if len(z) < 2:
        return z, r
    t = torch.arange(1, n + 1, dtype=z.dtype, device=z.device) / (n + 1)
    z_in = z[:-1, None] + (z[1:] - z[:-1])[:, None] * t
    r_in = r[:-1, None] + (r[1:] - r[:-1])[:, None] * t.to(r.dtype)
    return torch.cat([z, z_in.flatten()]), torch.cat([r, r_in.flatten()])


class _Reach:
    """How far the rays get from the axis of a field, tracked over a crossing without reading
    anything back until ``warn``. That compares the distance with the radius within which the
    off-axis expansion converges, where the field knows it (``Field.convergence_radius``), and
    estimates the error of the expansion (``_ExpansionError``, ``_MultipoleError``).

    ``record`` takes the z where each step ends, so the steps need not be equal or known in
    advance. The radius and the error at all of them are computed at once, in ``warn``."""

    def __init__(
        self,
        fields,
        frame,
        radius: Callable | None,
        error: "_ExpansionError | _MultipoleError | None",
        alive: torch.Tensor,
    ):
        self.fields, self.frame, self.alive = fields, frame, alive
        self.radius, self.error = radius, error
        self.z: list[torch.Tensor] = []  # where each step ends
        self.farthest: list[torch.Tensor] = []  # the largest distance from the axis there
        self.warned = False

    @classmethod
    def of(cls, f: "EquationsOfMotion", z0: torch.Tensor, rays: Rays) -> "_Reach | None":
        """For the non-paraxial equations of an expanded field whose radius is known (asked at
        ``z0``) or whose error can be estimated, else None: a 3D map is not expanded, and the
        paraxial equations are linear in r."""
        if not isinstance(f, NonParaxialEquations) or not hasattr(f.field, "pre_calc"):
            return None
        fields = f.field_component
        target = fields.component if isinstance(fields, FieldPiece) else fields
        radius = getattr(target, "convergence_radius", None) or getattr(
            fields, "convergence_radius", None
        )
        if radius is not None:
            with torch.no_grad():
                if radius(z0.detach().reshape(1)) is None:
                    radius = None
        error = _ExpansionError.of(f) or _MultipoleError.of(f)
        if radius is None and error is None:
            return None
        reach = cls(fields, getattr(f, "frame", None), radius, error, rays.alive)
        reach.record(z0, rays.state)  # the start too, so that the first step has two ends
        return reach

    @torch.no_grad()
    def record(self, z: torch.Tensor, state: torch.Tensor) -> None:
        """A step that ends at ``z`` [m] with the rays in ``state``."""
        self.add(z, reach_ratio(z, state, self.frame, 1.0, self.alive))

    def add(self, z: torch.Tensor, farthest: torch.Tensor) -> None:
        """A step that ends at ``z`` [m] with the live rays up to ``farthest`` [m] from the
        axis, as a compiled step returns it (``reach_ratio`` with a radius of 1)."""
        if not self.warned:  # else a checkpointed segment, repeated in backward
            self.z.append(z.detach())
            self.farthest.append(farthest)

    def warn(self) -> None:
        """After the last step of the crossing: warn if a ray went beyond the radius, or else if
        the expansion is less accurate at the rays than it should be."""
        self.warned = True
        message = None
        with torch.no_grad():
            z, farthest = _inside(torch.stack(self.z), torch.stack(self.farthest))
            if self.radius is not None:
                message = self._beyond_radius(farthest, z)
            if message is None and self.error is not None:  # beyond the radius it means nothing
                message = self.error.message(farthest, z)
        if message is not None:
            warn(message)

    def _beyond_radius(self, r: torch.Tensor, z: torch.Tensor) -> str | None:
        radius = self.radius(z).expand_as(r)
        ratio = r / radius
        ratio = torch.where(ratio.isfinite(), ratio, torch.zeros_like(ratio))
        i = ratio.argmax()
        # the one host read
        worst, r_worst, z_worst, within = torch.stack(
            [v[i].to(ratio) for v in (ratio, r, z, radius)]
        ).tolist()
        if worst <= 1:
            return None
        return _table(
            f"Rays at {worst:.2g} times the convergence radius of the off-axis field",
            _lenses(_components(self.fields)),
            ("Worst ray", _place(r_worst, z_worst)),
            ("Cause", f"the expansion only converges within r = {1e3 * within:.3g} mm there"),
            (
                "Try",
                f"{_CLOSER}, or a 3D field (a higher expansion_order makes the error larger)",
            ),
        )


# --- the text of the warnings about the off-axis field ---
_CLOSER = "rays closer to the axis"
_BETTER_SAMPLES = f"closer or more precise samples, or {_CLOSER}"
_HIGHER = "a higher expansion_order (if the series converges there)"


def _table(title: str, *rows: tuple[str, str]) -> str:
    """The title and a line for each (label, text)."""
    return "\n".join([title, *(f"  {label + ':':<11}{text}" for label, text in rows)])


def _percent(fraction: float, digits: int = 2) -> str:
    return f"{float(f'{100 * fraction:.{digits}g}'):g}%"


def _above_100(fraction: float) -> bool:
    """Whether it is more than 100%, when rounded. The warnings don't say how much more: the series
    gives no usable field there, and a large number reads as if the whole trace were wrong."""
    return float(f"{fraction:.2g}") > 1


def _estimate(error: float, uncertainty: float = 0.0) -> str:
    if _above_100(error):
        return f"more than {_percent(min(error - uncertainty, 1.0))}"
    margin = f" ± {_percent(uncertainty, 1)}" if uncertainty > 0.1 * error else ""
    return f"about {_percent(error)}{margin}"


def _off_by(estimate: str, tolerance: float) -> str:
    return f"Off-axis field error of {estimate} (field_tolerance = {100 * tolerance:g}%)"


def _place(r: float, z: float) -> str:
    """Of ``r`` and ``z`` in m, in mm. Adding 0 makes 0 of -0."""
    return f"r = {1e3 * r:.3g} mm, z = {round(1e3 * z, 4) + 0.0:.4g} mm"


def _names(components: Sequence[FieldComponent]) -> str:
    # a lens has no name until it is part of a system
    return ", ".join(getattr(c, "name", None) or type(c).__name__ for c in components)


def _lenses(components: Sequence[FieldComponent]) -> tuple[str, str]:
    return "Lens" if len(components) == 1 else "Lenses", _names(components)


def _taper(tapered: Sequence[FieldComponent]) -> str:
    return f"; {_names(tapered)} is tapered to zero there" if tapered else ""


def _stops(order: int, tapered: Sequence[FieldComponent] = (), without: str = "") -> str:
    """The cause of the terms left out, of a field that is largest off where ``tapered`` are."""
    return f"the expansion stops at order {order}{without}{_taper(tapered)}"


def _instead(order: str = _HIGHER, tapered: Sequence[FieldComponent] = ()) -> str:
    """What to do about the terms left out."""
    extent = "a larger extent, " if tapered else ""
    return f"{extent}{_CLOSER}, {order}, or a 3D field"


def _not_converging(
    order: int,
    tolerance: float,
    lenses: Sequence[FieldComponent],
    place: str,
    tapered: Sequence[FieldComponent],
) -> str:
    """Instead of an estimated error, where the first terms left out are larger than the last ones
    kept. The estimate is the size of the former, and says nothing about the error if the terms
    after them are larger still."""
    extent = "a larger extent, " if tapered else ""
    return _table(
        f"Off-axis field not converging at order {order} (field_tolerance = {100 * tolerance:g}%)",
        _lenses(lenses),
        ("Worst ray", place),
        (
            "Cause",
            f"the first terms left out are larger than the last ones kept{_taper(tapered)}",
        ),
        (
            "Try",
            f"{extent}{_CLOSER}, or a 3D field (a higher expansion_order need not help)",
        ),
    )


class _ExpansionError:
    """The estimated error of the off-axis field of ``lenses``, summed, as a fraction of the
    largest field on their axis (``ODESolver.nonparaxial``).

    For an exact profile it is that of the expansion, from the first terms left out. For a
    sampled one (with ``refits``) it includes that of the spline, and is itself uncertain
    (``LaplaceExpansion.refit_error``)."""

    def __init__(
        self, lenses: tuple[FieldComponent, ...], span: FieldSpan, order: int, tol: float
    ):
        self.lenses, self.order, self.tolerance = lenses, order, tol
        self.sampled = tuple(lens for lens in lenses if hasattr(lens.field, "refits"))
        self.exact = tuple(lens for lens in lenses if lens not in self.sampled)
        self.ends = span.z0, span.z1

    def _expansion(self, *lenses: FieldComponent) -> LaplaceExpansion:
        return LaplaceExpansion(FieldSpan(*self.ends, lenses), order=self.order)

    @classmethod
    def of(cls, f: "NonParaxialEquations") -> "_ExpansionError | None":
        """For the round fields bound to ``f`` that take part (``Field.estimates_error``), or
        None."""
        span = f.field_component
        if f.field_tolerance is None or not isinstance(span, FieldSpan):
            return None
        if float((span.z1 - span.z0).detach()) < 1e-12:  # touching breakpoints: nothing to cross
            return None
        lenses = tuple(c for c in span.components if c.field.estimates_error)
        return cls(lenses, span, f.expansion_order, f.field_tolerance) if lenses else None

    def message(self, r: torch.Tensor, z: torch.Tensor) -> str | None:
        """What to warn about rays up to ``r`` [m] from the axis at ``z`` [m], if anything: an
        estimated error above the tolerance, or that the terms grow where it is (``_grows``). Or
        instead, if its uncertainty is above the tolerance, that the samples can't tell, unless
        the error less its uncertainty is above it too. At one z the estimate grows with r, so the
        ray farthest from the axis has the largest."""
        found = self._worst(r, z)
        kind = max(found, key=lambda kind: found[kind][0] - found[kind][1])
        if found[kind][0] - found[kind][1] <= self.tolerance:
            uncertainty = max(f[1] for f in found.values())
            if uncertainty > self.tolerance:
                return self._undecided(uncertainty)
            kind = max(found, key=lambda kind: found[kind][0])
            if found[kind][0] <= self.tolerance:
                return None
        error, uncertainty, by_spline, omitted, r_worst, z_worst = found[kind]
        # not if the error is that of the spline alone, or the samples can't tell these terms
        known = omitted > max(self.tolerance, uncertainty)
        if known and self._grows(kind, r, z, r_worst, z_worst):
            place, tapered = _place(r_worst, z_worst), self._tapered(z_worst)
            return _not_converging(self.order, self.tolerance, self.lenses, place, tapered)
        if by_spline:
            of = f" of {_names(self.sampled)}" if self.exact else ""
            advice = [("Cause", f"mostly the spline through the samples{of}")]
            advice += self._other_spline(kind, error - uncertainty, r, z)
        else:
            tapered = self._tapered(z_worst)
            advice = [("Cause", _stops(self.order, tapered)), ("Try", _instead(tapered=tapered))]
        return _table(
            _off_by(_estimate(error, uncertainty), self.tolerance),
            _lenses(self.lenses),
            ("Worst ray", _place(r_worst, z_worst)),
            *advice,
        )

    def _worst(self, r: torch.Tensor, z: torch.Tensor, instead={}) -> dict[str, list[float]]:
        """Per field kind the largest error, its uncertainty, whether the spline has a larger part
        in it than the terms left out, the part of those, and its r and z. ``instead`` has other
        fields for some of the sampled lenses."""
        peaks: dict[str, torch.Tensor] = {}
        for lens in self.lenses:  # over the whole lens: the rays may cross only its weak tail
            for kind, peak in lens.peak_field().items():
                peaks[kind] = torch.maximum(peak, peaks.get(kind, peak))
        # the errors of the lenses add with their signs, as their fields do
        nothing = torch.zeros_like(r).expand(2, -1)
        spline, omitted = dict.fromkeys(peaks, nothing), dict.fromkeys(peaks, nothing)
        uncertainty = dict.fromkeys(peaks, r.new_zeros(()))
        if self.exact:
            omitted |= self._expansion(*self.exact).omitted_field(r, z)
        for lens in self.sampled:
            parts = self._expansion(lens).refit_error(lens, r, z, field=instead.get(lens))
            for kind, part in parts.items():
                spline[kind] = spline[kind] + part.spline
                omitted[kind] = omitted[kind] + part.omitted
                uncertainty[kind] = uncertainty[kind] + part.uncertainty
        found = []
        for kind, peak in peaks.items():
            size = torch.linalg.vector_norm(spline[kind] + omitted[kind], dim=0) / peak
            # a lens without a field has no error either: 0 / 0
            size = torch.where(size.isfinite(), size, torch.zeros_like(size))
            unsure = torch.where(peak > 0, uncertainty[kind] / peak, 0.0)
            i = size.argmax()
            left_out = omitted[kind][:, i].norm()
            by_spline = spline[kind][:, i].norm() > left_out
            values = (size[i], unsure, by_spline, left_out / peak, r[i], z[i])
            found.append(torch.stack([v.to(size) for v in values]))
        return dict(zip(peaks, torch.stack(found).tolist()))  # the one host read

    def _grows(self, kind: str, r: torch.Tensor, z: torch.Tensor, *worst: float) -> bool:
        """Whether the first terms left out at the ``worst`` r and z are larger than the last ones
        kept, which are the first ones left out two orders lower. For a sampled lens both are
        from the spline that the estimate relies on."""
        profiles = {lens: lens.axial_derivatives for lens in self.lenses}
        for lens in self.sampled:
            part = self._expansion(lens).refit_error(lens, r, z).get(kind)
            if part is not None:
                refit = part.refits[int(part.best)]
                profiles[lens] = partial(lens.axial_derivatives, field=refit)
        at = [z.new_tensor([value]) for value in worst]
        sizes = []
        for order in (self.order, self.order - 2):
            terms = torch.zeros(2, 1).to(z)
            for lens, derivatives in profiles.items():
                expansion = LaplaceExpansion(FieldSpan(*self.ends, (lens,)), order=order)
                terms = terms + expansion.omitted_field(*at, derivatives).get(kind, 0.0)
            sizes.append(float(torch.linalg.vector_norm(terms)))
        left_out, kept = sizes
        return left_out > kept

    def _tapered(self, z: float) -> list[FieldComponent]:
        return [lens for lens in self.lenses if lens.in_taper(z)]

    def _other_spline(
        self, kind: str, error: float, r: torch.Tensor, z: torch.Tensor
    ) -> list[tuple[str, str]]:
        """What to do about the spline, for an error of ``kind`` of at least ``error``.

        The spline that the estimate relies on is recommended if the largest error it may leave is
        below that. Its true error was then lower too in 478 of 480 sets of samples of known
        fields. Without that condition it was higher in 33 of 575: where splines through the same
        samples differ this much, the one that changes least need not be the best."""
        better = {}
        for lens in self.sampled:
            part = self._expansion(lens).refit_error(lens, r, z).get(kind)
            if part is not None:
                better[lens] = lens.field.with_spline(**part.settings())
        try:
            found = self._worst(r, z, better)
        except ValueError:  # its equations can be singular in float32
            left = uncertainty = by_spline = z_worst = math.inf
        else:
            worst = max(found.values(), key=lambda f: f[0] + f[1])
            left, uncertainty, by_spline, *_, z_worst = worst
        if left + uncertainty >= error:
            return [("Try", f"{_BETTER_SAMPLES} (no other spline is clearly better)")]
        rows = []
        for lens, field in better.items():
            of = f" for {_names([lens])}" if len(self.lenses) > 1 else ""
            rows.append(("Try", f"B_kwargs={field.B_kwargs}{of}"))
        then = f"an error of {_estimate(left, uncertainty)}"
        if _above_100(left + uncertainty):
            then = "an error that can still be above 100%"
        if uncertainty > self.tolerance >= left - uncertainty:
            return [*rows, ("Then", then), ("Also try", _BETTER_SAMPLES)]
        if left > self.tolerance and not by_spline:
            tapered = self._tapered(z_worst)
            then += f", as {_stops(self.order, tapered)}"
            return [*rows, ("Then", then), ("Also try", _instead(tapered=tapered))]
        return [*rows, ("Then", then)]

    def _undecided(self, uncertainty: float) -> str:
        title = f"Off-axis field error unknown (field_tolerance = {100 * self.tolerance:g}%)"
        if math.isinf(uncertainty):
            return _table(
                title,
                _lenses(self.sampled),
                ("Cause", "too few samples to estimate it"),
                ("Try", "more samples"),
            )
        differ = "more than 100%" if _above_100(uncertainty) else _percent(uncertainty)
        return _table(
            title,
            _lenses(self.sampled),
            ("Cause", f"other splines through the samples differ by {differ} at the rays"),
            ("Try", f"{_BETTER_SAMPLES} (other B_kwargs do not help)"),
        )


class _MultipoleError:
    """The estimated error of the off-axis expansion of a multipole lens, as a fraction of the
    largest field of the lens at the same distance from its axis (``ODESolver.nonparaxial``)."""

    def __init__(self, lens: MultipoleFieldLens, expansion: MultipoleExpansion, tol: float):
        self.lens, self.expansion, self.tolerance = lens, expansion, tol

    @classmethod
    def of(cls, f: "NonParaxialEquations") -> "_MultipoleError | None":
        """For the multipole lens bound to ``f``, if its field takes part
        (``Field.estimates_error``), or None."""
        piece = f.field_component
        if f.field_tolerance is None or not isinstance(piece, FieldPiece):
            return None
        lens = piece.component
        if lens.is_field != "multipole" or not lens.field.estimates_error:
            return None
        if float((piece.z1 - piece.z0).detach()) < 1e-12:  # as for ``_ExpansionError``
            return None
        return cls(lens, f.field, f.field_tolerance)

    def _errors(self, order: int, r: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """The first terms left out at ``order``, over the largest field at ``r``: a row per field
        kind."""
        peaks = self.lens.peak_field(r)
        omitted = MultipoleExpansion(self.expansion.multipole, order=order).first_omitted(r, z)
        error = torch.stack([size / peaks[kind] for kind, size in omitted.items()])
        # on the axis there may be no field, and no error either: 0 / 0
        return torch.where(error.isfinite(), error, torch.zeros_like(error))

    def message(self, r: torch.Tensor, z: torch.Tensor) -> str | None:
        """What to warn about rays up to ``r`` [m] from the axis at ``z`` [m], if anything. At one
        z the largest error around the axis grows with r, so no ray has a larger one than the ray
        farthest from the axis can have."""
        order = self.expansion.radial_order
        error = self._errors(order, r, z)
        i = error.amax(0).argmax()
        *errors, r_worst, z_worst = torch.stack([v[i].to(error) for v in (*error, r, z)]).tolist()
        worst = max(errors)
        if worst <= self.tolerance:
            return None
        tapered = [self.lens] if self.lens.in_taper(z[i]) else []
        # The last terms kept are the first ones left out two orders lower. Both are evaluated at
        # one point, so that a harmonic without any term kept gives the same number twice.
        at, kind = (r[i].reshape(1), z[i].reshape(1)), errors.index(worst)
        left_out, kept = (self._errors(n, *at)[kind] for n in (order, order - 2))
        if left_out > kept:
            place = _place(r_worst, z_worst)
            return _not_converging(order, self.tolerance, [self.lens], place, tapered)
        without, higher = "", _HIGHER
        missing = [m for m in self.lens.field.harmonics if m > order + 1]
        if missing:
            noun = "harmonic" if len(missing) == 1 else "harmonics"
            without = f", without {noun} {', '.join(map(str, missing))}"
            higher = f"an expansion_order of at least {missing[-1] - 1}"
        return _table(
            _off_by(_estimate(worst), self.tolerance),
            _lenses([self.lens]),
            ("Worst ray", _place(r_worst, z_worst)),
            ("Cause", _stops(order, tapered, without)),
            ("Try", _instead(higher, tapered)),
        )


def _has_delta(rays: Rays) -> bool:
    """Whether any ray has an energy deviation (one host read per span, like the step count)."""
    delta = rays.state[..., DELTA]
    return delta.requires_grad or bool((delta != 0).any())


def _field_frame(fields) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """``(shift, tilt, pivot)`` of the frame the fields of a span (or one multipole or 3D
    component) are integrated in, or ``None`` if they are aligned.

    One misaligned component gives its own frame. Superposed components share one frame only
    when they are shifted alike and not tilted; anything else would need each field expanded
    in its own frame, which the summed expansion of a ``FieldSpan`` cannot do. A learned shift
    must then be one tensor that they share: the frame is built from the first component's,
    so shifts learned apart would give the first all of the gradient.
    """
    if isinstance(fields, FieldSpan):
        components = fields.components
    elif isinstance(fields, FieldPiece):
        components = (fields.component,)
    else:
        components = (fields,)
    if not any(c.is_misaligned for c in components):
        return None
    first = components[0]
    if len(components) == 1:
        return first.shift, first.tilt, first.z
    if all(
        not bool(torch.any(c.tilt != 0))
        and not c.tilt.requires_grad
        and bool(torch.equal(c.shift.detach(), first.shift.detach()))
        and (c.shift is first.shift or not (c.shift.requires_grad or first.shift.requires_grad))
        for c in components
    ):
        return first.shift, torch.zeros_like(first.tilt), first.z
    raise NotImplementedError(
        "Overlapping field components must share one misalignment (equal shifts, no tilt, and "
        "a learned shift only as one tensor they share): "
        f"{[c.name for c in components]}"
    )


class _EqualSteps:
    """``n`` equal steps from ``z0`` to ``z1``, all positions with their graph to both ends.

    ``_take_steps`` and the integrators ask only for the number of steps and for the ``start``,
    ``length`` and ``end`` [m] of step i, so steps of unequal length fit in the same loop."""

    def __init__(self, z0: torch.Tensor, z1: torch.Tensor, n: int):
        self.z0, self.z1, self.n = z0, z1, n
        self.h = (z1 - z0) / n

    def __len__(self) -> int:
        return self.n

    def start(self, i: int) -> torch.Tensor:
        return self.z0 + i * self.h

    def starts(self) -> tuple[torch.Tensor, ...]:
        """Every ``start`` at once, for a loop in which one operation per step would count."""
        i = torch.arange(self.n, dtype=self.h.dtype, device=self.h.device)
        return (self.z0 + self.h * i).unbind(0)

    def length(self, i: int) -> torch.Tensor:
        return self.h

    def end(self, i: int) -> torch.Tensor:
        """The last step ends exactly on z1, not a rounding past it."""
        return self.z1 if i + 1 == self.n else self.start(i + 1)

    def stages(self, nodes: Sequence[float]) -> torch.Tensor:
        """The z of every stage in order, 1-D, for stages at ``nodes`` (from 0 to 1) in units of
        a step. The end of a step is the start of the next, so each step has
        ``len(nodes) - 1`` rows, and ``z1`` is the last row."""
        kw = {"dtype": self.h.dtype, "device": self.h.device}
        i = torch.arange(self.n, **kw).unsqueeze(-1)
        within = self.z0 + self.h * (i + torch.tensor(nodes[:-1], **kw)).flatten()
        return torch.cat([within, self.z1.reshape(1)])


class _FoundSteps:
    """Steps of any length from ``z0`` to ``z1``, added one by one as ``_find_steps`` finds them,
    and the rays it gives up on the way. ``_take_steps`` reads them like ``_EqualSteps``.

    The steps are kept as fractions of the span, plain numbers: their choice has no gradient,
    while every position, z0 + s (z1 - z0), keeps its graph to both ends."""

    def __init__(self, z0: torch.Tensor, z1: torch.Tensor):
        self.z0, self.z1 = z0, z1
        self.edges = [0.0]  # step i runs from edges[i] to edges[i + 1]
        self.lost: dict[int, torch.Tensor] = {}  # step -> which rays are lost from its start on
        self.given_up: list[tuple[float, int]] = []  # z [m] and the number of rays, to warn of

    def __len__(self) -> int:
        return len(self.edges) - 1

    def add(self, step: float) -> float:
        """Add a step of at most ``step``, a fraction of the span, and return its length. The
        last one ends exactly on 1. What is left before it is divided in two if it is less than
        two steps, so that no tiny step remains."""
        start = self.edges[-1]
        left = 1.0 - start
        if step * (1 + 1e-10) >= left:  # stretched by no more than the rounding of the sum
            self.edges.append(1.0)
        else:
            self.edges.append(start + (left / 2 if 2 * step > left else step))
        return self.edges[-1] - start

    def drop(self) -> None:
        """Remove the last step."""
        self.edges.pop()

    def start(self, i: int) -> torch.Tensor:
        s = self.edges[i]
        return self.z0 * (1 - s) + self.z1 * s  # exactly z0 at 0 and z1 at 1

    def length(self, i: int) -> torch.Tensor:
        return (self.edges[i + 1] - self.edges[i]) * (self.z1 - self.z0)

    def end(self, i: int) -> torch.Tensor:
        return self.start(i + 1)

    def stages(self, nodes: Sequence[float], first: int = 0) -> torch.Tensor:
        """As ``_EqualSteps.stages``, from step ``first`` on."""
        s = [a + c * (b - a) for a, b in pairwise(self.edges[first:]) for c in nodes[:-1]]
        # float64 on the CPU, whatever the default device: MPS has no float64
        s = torch.tensor([*s, self.edges[-1]], dtype=torch.float64, device="cpu")
        dtype = torch.promote_types(self.z0.dtype, self.z1.dtype)
        before, after = (w.to(dtype=dtype, device=self.z0.device) for w in (1 - s, s))
        return self.z0 * before + self.z1 * after

    def lose(self, rays: torch.Tensor) -> None:
        """Give up ``rays`` (a mask) from the start of the next step on."""
        i = len(self)
        self.lost[i] = self.lost[i] | rays if i in self.lost else rays

    def stand_in(self, i: int, state: torch.Tensor) -> torch.Tensor:
        """``state`` at the start of step i, with zeros for the rays lost there. They stay in the
        bundle, but not as NaN: backward would multiply it by their zero gradient, and the NaN
        that gives would spoil the gradient of everything the rays share, such as the field."""
        return torch.where(self.lost[i].unsqueeze(-1), 0.0, state)

    def hide(self, state: torch.Tensor, snapshots: list[Rays] | None) -> torch.Tensor:
        """The final ``state`` with NaN for the lost rays, and the same, in place, for the
        snapshots of these steps, the last of the list, each from where the ray was lost."""
        if not self.lost:
            return state
        gone, before = None, 0 if snapshots is None else len(snapshots) - len(self)
        for i in range(len(self)):
            if i in self.lost:
                gone = self.lost[i] if gone is None else gone | self.lost[i]
            if gone is not None and snapshots is not None:
                s = snapshots[before + i]
                snapshots[before + i] = s.replace(
                    state=torch.where(gone.unsqueeze(-1), math.nan, s.state)
                )
        return torch.where(gone.unsqueeze(-1), math.nan, state)

    def warn(self) -> None:
        """One warning for all the rays that were given up, if any were."""
        if not self.given_up:
            return
        n = sum(count for _, count in self.given_up)
        first, last = self.given_up[0][0], self.given_up[-1][0]
        where = f"at z = {first:.6g} m" + ("" if first == last else f" and up to {last:.6g} m")
        warn(
            f"{n} ray{'s' if n > 1 else ''} given up {where}, and NaN from there on: even the "
            "shortest step had a large error, as happens where a ray diverges or turns back. The "
            "other rays are not affected. Far from the axis the off-axis expansion of a field "
            "can diverge: keep the rays closer to it, or stop them with an aperture."
        )


#: One step: (step number, state, k1) -> (the state at its end, k1 of the next step). k1 is None
#: where a segment starts, and always for an integrator that does not reuse its last stage.
_Advance = Callable[
    [int, torch.Tensor, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor | None]
]


def _compiled_advance(
    f: EquationsOfMotion,
    kernel: Kernel,
    steps: _EqualSteps,
    rays: Rays,
    reach: _Reach | None,
    eager: _Advance,
) -> _Advance:
    """RK4 steps that are one compiled kernel each (``solvers.compiled``), the tracking of
    ``reach`` included. From the first step that fails to compile on, they are ``eager``."""
    frame, like = getattr(f, "frame", None), {"dtype": rays.state.dtype, "device": steps.h.device}
    # everything a compiled step reads, made once
    z, voltage = (*steps.starts(), steps.z1), torch.as_tensor(kernel.voltage, **like)
    track = None
    if reach is not None:  # a radius of 1 and nothing before it: the distance itself, in m
        track = (torch.ones((), **like), reach.alive, torch.zeros((), **like))

    def advance(i, state, k1):
        nonlocal kernel
        if kernel is not None:
            step, key = compiled.compiled_step(
                kernel.key, kernel.rhs, frame is not None, track is not None, state
            )
            if step is not None:
                rows = kernel.rows[2 * i : 2 * i + 3]
                try:
                    state, farthest = step(z[i], state, steps.h, rows, voltage, frame, track)
                except Exception as error:  # compiling failed: this step, and on, eager
                    if not compiled.is_compile_error(error):
                        raise
                    compiled.give_up(key, error)
                else:
                    if reach is not None:
                        reach.add(z[i + 1], farthest)
                    return state, None
            kernel = None
        state, k1 = eager(i, state, k1)
        if reach is not None:
            reach.record(z[i + 1], state)
        return state, k1

    return advance


def _take_steps(
    advance: _Advance,
    steps: _EqualSteps | _FoundSteps,
    rays: Rays,
    snapshots: list[Rays] | None,
    ckpt: bool | int,
    reach: _Reach | None,
) -> torch.Tensor:
    """The state of ``rays`` after all ``steps``, each taken by ``advance``, appending one
    snapshot per step if asked. Nothing here reads a value back from the device.

    With ``ckpt`` and gradients enabled, the steps are taken in segments of which only the first
    state is kept (``IntegratorParams.RK4``)."""
    n, keep = len(steps), snapshots is not None

    def segment(i0: int, i1: int, state: torch.Tensor) -> list[torch.Tensor]:
        """Steps i0 .. i1 - 1: every state if snapshots are wanted, else only the last
        (holding them all would cost one state per step, gradient or not)."""
        out, k1 = [], None  # k1 is not handed from one segment to the next: only the state is
        for i in range(i0, i1):
            state, k1 = advance(i, state, k1)
            if reach is not None:
                with torch.no_grad():
                    reach.record(steps.end(i), state)
            if keep:
                out.append(state)
        return out if keep else [state]

    every = n if not ckpt else max(1, math.isqrt(n - 1) + 1 if ckpt is True else int(ckpt))
    segmented = every < n and torch.is_grad_enabled()
    state = rays.state
    for i0 in range(0, n, every if segmented else n):
        i1 = min(n, i0 + (every if segmented else n))
        if segmented:  # keep only the segment's input; recompute its steps in backward
            stacked = checkpoint(
                lambda s, a=i0, b=i1: torch.stack(segment(a, b, s)), state, use_reentrant=False
            )
            out = list(stacked.unbind(0))
        else:
            out = segment(i0, i1, state)
        if snapshots is not None:
            snapshots.extend(
                rays.replace(state=s, z=steps.end(i)) for i, s in enumerate(out, start=i0)
            )
        state = out[-1]
    return state


def _dopri45_advance(
    f: EquationsOfMotion, steps: _EqualSteps | _FoundSteps, tabulated: bool = True
) -> _Advance:
    """Dormand-Prince over ``steps``, all known, with one table for all their stages."""
    if tabulated:
        f.tabulate(steps.stages(DOPRI45_NODES))
    rows = len(DOPRI45_NODES) - 1  # per step

    def advance(i, state, k1):
        row = rows * i if tabulated else None
        state, k = dopri45_step(f, steps.start(i), state, steps.length(i), k1, row)
        return state, k[-1]  # the other stages are not needed again

    return advance


#: The shortest adaptive step, as a fraction of the span. Rays that come through a smooth field
#: need far longer ones: 8e-7 of the span for a Glaser lens of 1 mm and 1 T in a field of 4 m, at
#: rtol = 1e-13 and 10 kV.
SMALLEST_STEP = 1e-8

#: The tolerances (rtol, atol) of the shortest step. It is taken even if it misses those of the
#: user, because at a jump in the field, such as a hard edge, the error falls only as the length
#: of the step, so that no step may be short enough. A ray that misses these as well is given up.
#: Where a ray diverges or turns back its slope grows without bound, and in the last steps it
#: changes by a large part of itself, so its error passes both. At a hard edge the error is the
#: slope gained in the shortest step or less: some 1e-6 in float32, in a dipole of 0.1 T.
LAST_TOLERANCES = (1e-3, 1e-3)

#: How many of the shortest steps in a row may miss the tolerances of the user. A jump takes one
#: or two. The last bit of the way to a singularity takes up to some hundreds, and so does the
#: first bit into a field that starts from zero, for a ray on the axis and ``atol = 0``. A ray
#: that needs more is given up as well, or the span could take 1 / SMALLEST_STEP of them.
MAX_SHORTEST_STEPS = 1000


def _components(fields: FieldSpan | FieldPiece) -> Sequence[FieldComponent]:
    """The field components that ``fields`` is made of."""
    return fields.components if isinstance(fields, FieldSpan) else [fields.component]


def _sizes(state: torch.Tensor) -> torch.Tensor:
    """The distance from the axis [m] and the slope of each ray, (..., N, 2)."""
    return torch.hypot(state[..., X:Y], state[..., Y:DELTA])  # (x, x') with (y, y')


def _error_ratio(
    error: torch.Tensor, reached: torch.Tensor, rtol: float, atol: float
) -> torch.Tensor:
    """The error of each ray in a step over the error it is allowed, for its position or its
    slope, whichever is larger: (..., N). ``error`` has the shape of the state, and ``reached`` is
    the largest ``_sizes`` of each ray so far. Infinite for a ray that is not finite."""
    error = _sizes(error)
    ratio = torch.where(error == 0, 0.0, error / (atol + rtol * reached))  # also 0/0
    finite = (ratio.isfinite() & reached.isfinite()).all(-1)
    return torch.where(finite, ratio.amax(-1), math.inf)


def _find_steps(
    f: EquationsOfMotion,
    steps: _FoundSteps,
    rays: Rays,
    params: IntegratorParams.DormandPrince45,
    longest: float,
    snapshots: list[Rays] | None,
    reach: _Reach | None,
) -> torch.Tensor:
    """The state of ``rays`` after Dormand-Prince steps that keep to the tolerances of
    ``params``, none longer than ``longest`` [m], appending one snapshot per step if asked. The
    steps are added to ``steps``, with the rays that are given up.

    All rays share a step. Its error counts for the rays that are alive, finite and not given
    up. The largest one, relative to what its ray is allowed, decides whether the step is
    accepted and how long the next one is (``step_factor``). The shortest step is taken anyway,
    unless the error is large even for ``LAST_TOLERANCES``: a ray with such an error is given up
    at the start of that step, and the others go on from there with a step of ``params.dz``.

    With gradients enabled the accepted steps are in the graph, and nothing keeps a rejected
    one. The device is read once per step tried, and again when a ray is given up or a stopped
    one diverges.
    """
    state, k1 = rays.state, None  # k1 is None where the last stage of a step can't be reused
    with torch.no_grad():
        finite = state.isfinite().all(-1)
        counts = rays.alive & finite
        largest = _sizes(state)  # that each ray has reached in this span
        z0, z1, all_finite = torch.stack([steps.z0, steps.z1, finite.all().to(state)]).tolist()
    if not all_finite:
        steps.lose(~finite)
        state = steps.stand_in(0, state)

    # A system may be coarser than the rays that cross it: a field is evaluated at a z of the
    # dtype of its component's own z.
    positions = [c.z for c in _components(f.field_component)]
    eps = max(torch.finfo(t.dtype).eps for t in (state, steps.z0, steps.z1, *positions))
    rtol, atol = max(100 * eps, params.rtol), max(0.0, params.atol)
    # step lengths are fractions of the span from here on; a span without length is one step
    length = abs(z1 - z0)
    smallest = max(SMALLEST_STEP * length, 10 * eps * max(abs(z0), abs(z1)))
    smallest, longest, first = (
        h / length if length > 0 else 1.0 for h in (smallest, longest, params.dz)
    )
    longest = max(smallest, longest)
    step = first = min(longest, max(smallest, first))
    missed = 0  # how many of the shortest steps in a row missed the tolerances

    while steps.edges[-1] < 1:
        i = len(steps)
        if k1 is None:
            k1 = f(steps.start(i), state)
        step = steps.add(step)
        f.tabulate(steps.stages(DOPRI45_NODES, first=i))
        end, stages = dopri45_step(f, steps.start(i), state, steps.length(i), k1, index=0)
        with torch.no_grad():
            reached = torch.maximum(largest, _sizes(end))
            error = dopri45_error(stages, steps.length(i))
            ratio = _error_ratio(error, reached, rtol, atol)
            diverged = ratio.isinf() & ~counts
            worst = torch.where(counts, ratio, 0.0).flatten()
            worst = worst.max() if len(worst) else worst.sum()  # 0 for an empty bundle
            worst, any_diverged = torch.stack([worst, diverged.any().to(worst)]).tolist()
            # that was the one host read of a step

        taken, accepted, replaced = step, worst <= 1, None
        step = min(longest, max(smallest, taken * step_factor(worst)))
        if accepted:
            missed = 0
        elif step > 0.95 * taken:  # step_factor asks for 0.9 or less: no shorter step is left
            missed += 1
            if missed <= MAX_SHORTEST_STEPS:
                with torch.no_grad():
                    ratio = _error_ratio(error, reached, *LAST_TOLERANCES)
            lost = counts & (ratio > 1)
            n = int(lost.sum())
            accepted = n == 0
            if n > 0:
                counts, replaced = counts & ~lost, lost
                if reach is not None:
                    reach.alive = counts
                steps.given_up.append((z0 + steps.edges[i] * (z1 - z0), n))
                step, missed = first, 0

        if accepted and any_diverged:
            # Rays that don't count must stay finite in the graph as well: take the step again
            # without them. Where even a stand-in gets no finite field, nothing helps.
            if i in steps.lost:
                diverged = diverged & ~steps.lost[i]
            if bool(diverged.any()):
                accepted, replaced, step = False, diverged, taken

        if accepted:
            state, k1, largest = end, stages[-1], reached
            if reach is not None:
                reach.record(steps.end(i), state)
            if snapshots is not None:
                snapshots.append(rays.replace(state=state, z=steps.end(i)))
        else:
            steps.drop()
        del end, stages  # with them goes the graph of a rejected step
        if replaced is not None:
            steps.lose(replaced)
            state, k1 = steps.stand_in(i, state), None
            largest = torch.where(replaced.unsqueeze(-1), 0.0, largest)
    return state


class ODESolver(SolverBase):
    """Integrate the ray equation through field components with a chosen integrator:
    ``IntegratorParams.RK4`` (the default), in equal steps over each field span, or
    ``IntegratorParams.DormandPrince45``, in equal or adaptive steps.

    Any other choice, or an adaptive step that is not positive, raises here, when the solver is
    built, rather than once a ray meets a field.
    """

    def __init__(self, equations: EquationsOfMotion, integrator: IntegratorParamsType):
        match integrator:
            case IntegratorParams.DormandPrince45(dz=dz, dz_max=dz_max) if integrator.adaptive:
                for name, value in (("dz", dz), ("dz_max", dz_max)):
                    if value is not None and not value > 0:
                        raise ValueError(f"{name} must be positive, got {value!r}")
            case IntegratorParams.RK4() | IntegratorParams.DormandPrince45():
                pass
            case _:
                raise NotImplementedError(
                    f"ODESolver cannot integrate with {integrator!r}. Use "
                    "IntegratorParams.RK4(dz=...) or IntegratorParams.DormandPrince45(dz=...), "
                    'or {"name": "rk4", "dz": ...} or {"name": "dopri45", "dz": ...} in a config.'
                )
        self.equations = equations
        self.integrator = integrator

    @classmethod
    def paraxial(cls, integrator: IntegratorParamsType | None = None) -> Self:
        return cls(ParaxialEquations(), integrator or IntegratorParams.RK4())

    @classmethod
    def nonparaxial(
        cls,
        expansion_order: int = 3,
        integrator: IntegratorParamsType | None = None,
        field_tolerance: float | None = None,
    ) -> Self:
        """The non-paraxial equations, with the off-axis field expanded to ``expansion_order``.

        With a ``field_tolerance``, such as 0.01 for 1%, the solver estimates the error of the
        expansion after each crossing of round lenses, at the ray farthest from the axis
        (``LaplaceExpansion.first_omitted``). It warns if that is above ``field_tolerance``, a
        fraction of the largest field on the axis of the lens. It is the error of the field, not
        of where the rays land. Glaser, Schiske, ring, analytical and sampled axial fields take
        part. For sampled ones the error includes that of the spline through the samples
        (``LaplaceExpansion.refit_error``), and the solver also warns if the samples can't tell
        whether it is above ``field_tolerance``.

        Multipole lenses take part as well, analytical and ring ones. Their field may vanish on
        the axis, so their error is a fraction of the largest field of the lens at the same
        distance from the axis as the ray. It is that of the transverse field, in the direction
        around the axis where it is largest (``MultipoleExpansion.first_omitted``).

        If the first terms left out are larger than the last ones kept, they say nothing about the
        error, so the warning says that instead of a percentage.

        The estimate leaves the rays and their gradients as they are, but takes time, so it is
        off by default (None). The warning about rays beyond a known convergence radius
        (``Field.convergence_radius``) does not depend on it.
        """
        equations = NonParaxialEquations(expansion_order, field_tolerance)
        return cls(equations, integrator or IntegratorParams.RK4())

    def propagate(
        self, component: ComponentBase, rays: Rays, snapshots: list[Rays] | None = None
    ) -> tuple[Rays, TransferMap | None, list[Rays] | None]:
        if component.is_field == "axial":  # on its own, outside a schedule
            return self.cross(FieldSpan.of(component), rays, snapshots=snapshots)
        if component.is_field in ("multipole", "3D"):  # always on their own
            return self.integrate_field(component, rays, snapshots=snapshots)
        current = component.apply(rays)
        if snapshots is not None:
            snapshots.append(current)
        return current, component.transfer_map(voltage=rays.voltage), snapshots

    def cross(
        self,
        span: FieldSpan | FieldPiece,
        rays: Rays,
        snapshots: list[Rays] | None = None,
        aligned: bool = False,
    ) -> tuple[Rays, None, list[Rays] | None]:
        """Integrate through the superposed fields of ``span``, from ``span.z0`` to ``span.z1``,
        each where its ``shift`` and ``tilt`` put it (``aligned=True`` ignores them). A
        ``FieldPiece`` of a multipole or 3D field needs the non-paraxial equations."""
        if rays.voltage is None:
            raise ValueError("Field components need the beam energy: set Rays(voltage=...)")
        if isinstance(span, FieldPiece) and isinstance(self.equations, ParaxialEquations):
            raise ValueError(
                f"{type(span.component).__name__} needs the non-paraxial equations: "
                "use ODESolver.nonparaxial"
            )
        f = self._bound(span, rays.voltage, aligned, _has_delta(rays))
        adaptive = getattr(self.integrator, "adaptive", False)
        integrate = self._integrate_adaptively if adaptive else self._integrate
        state = integrate(f, span.z0, span.z1, rays, snapshots)
        return rays.replace(state=state, z=span.z1), None, snapshots

    def integrate_field(
        self,
        lens: FieldComponent,
        rays: Rays,
        snapshots: list[Rays] | None = None,
        aligned: bool = False,
    ) -> tuple[Rays, None, list[Rays] | None]:
        """Integrate through one multipole or 3D field component over its whole extent, where
        its ``shift`` and ``tilt`` put it (``aligned=True`` ignores them)."""
        piece = FieldPiece(lens.z_start, lens.z_end, lens)
        return self.cross(piece, rays, snapshots=snapshots, aligned=aligned)

    def _bound(
        self, fields, voltage: float, aligned: bool = False, chromatic: bool | None = None
    ) -> EquationsOfMotion:
        """A copy of the equations bound to ``fields``, in the fields' own frame if they are
        misaligned. Each span gets its own, so a checkpointed segment recomputed during
        backward still sees its span's tables, not those of the span the trace bound last."""
        f = copy.copy(self.equations)
        f.bind(fields, voltage)
        if chromatic is not None:
            f.chromatic = chromatic
        frame = None if aligned else _field_frame(fields)
        if frame is not None:
            f.misalign(*frame)
        f.frame = frame
        return f

    def _integrate(
        self,
        f: EquationsOfMotion,
        z0: torch.Tensor,
        z1: torch.Tensor,
        rays: Rays,
        snapshots: list[Rays] | None,
    ) -> torch.Tensor:
        """The final state of the bound equations ``f`` from ``z0`` to ``z1`` in equal steps,
        appending one snapshot per step if asked. The step loop reads nothing back from the
        device: the table row of each stage is known here and passed on, so a GPU never waits on
        the host."""
        length = float((z1 - z0).detach())  # the one host read, for the step count
        steps = _EqualSteps(z0, z1, max(1, math.ceil(length / self.integrator.dz)))
        tabulated = length > 0  # a zero-length span (touching breakpoints): on the fly
        reach = tracked = _Reach.of(f, z0, rays)
        match self.integrator:
            case IntegratorParams.RK4(compile=fuse):
                if tabulated:
                    f.pre_calc(n_steps=len(steps))

                def advance(i, state, k1):
                    row = 2 * i if tabulated else None
                    return rk4_step(f, steps.start(i), state, steps.length(i), row), None

                kernel = f.kernel() if fuse and tabulated else None
                if kernel is not None:
                    advance = _compiled_advance(f, kernel, steps, rays, reach, advance)
                    tracked = None  # a compiled step tracks the reach itself

            case IntegratorParams.DormandPrince45():
                advance = _dopri45_advance(f, steps, tabulated)

            case _:
                raise NotImplementedError(f"{type(self.integrator).__name__} integration")

        state = _take_steps(advance, steps, rays, snapshots, self.integrator.checkpoint, tracked)
        if reach is not None:
            reach.warn()
        return state

    def _integrate_adaptively(
        self,
        f: EquationsOfMotion,
        z0: torch.Tensor,
        z1: torch.Tensor,
        rays: Rays,
        snapshots: list[Rays] | None,
    ) -> torch.Tensor:
        """As ``_integrate``, in steps that follow the error estimate (``_find_steps``).

        With ``checkpoint`` and gradients enabled, the steps are found without a graph first, and
        the trace is repeated on them in checkpointed segments, from one table."""
        params, longest = self.integrator, self.integrator.dz_max
        if longest is None:  # short enough to see every field, also from a piece of it
            components = _components(f.field_component)
            longest = min(float((c.z_end - c.z_start).detach()) for c in components) / 50

        steps, reach = _FoundSteps(z0, z1), _Reach.of(f, z0, rays)
        if params.checkpoint and torch.is_grad_enabled():
            with torch.no_grad():
                _find_steps(f, steps, rays, params, longest, None, reach)
            take = _dopri45_advance(f, steps)

            def advance(i, state, k1):
                if i in steps.lost:
                    state, k1 = steps.stand_in(i, state), None
                return take(i, state, k1)

            # the search has recorded the reach already
            state = _take_steps(advance, steps, rays, snapshots, params.checkpoint, reach=None)
        else:
            state = _find_steps(f, steps, rays, params, longest, snapshots, reach)
        if reach is not None:
            reach.warn()
        steps.warn()
        return steps.hide(state, snapshots)

    def integrate(
        self, component: ComponentBase, rays: Rays, snapshots: list[Rays] | None = None
    ) -> tuple[Rays, None, list[Rays] | None]:
        """Integrate through one field component on its own, over its whole extent."""
        return self.cross(FieldSpan.of(component), rays, snapshots=snapshots)

    def __repr__(self) -> str:
        return f"ODESolver({type(self.equations).__name__}, {self.integrator})"


#: Ray height and slope of the principal rays that sample a field component's map at order > 1,
#: when no ``r_interest`` is given. Unit rays (1 m, 1 rad) leave any real field and blow up.
DEFAULT_R_INTEREST = 1e-6

MAP_MIN_STEPS = 1000
"""The fewest RK4 steps an internal map or image search takes across a field."""


def map_integrator(extent: float) -> IntegratorParams.RK4:
    """The integrator for maps and image searches made internally across a field of length
    ``extent`` [m]: the default RK4 step, or a finer one so that at least
    :data:`MAP_MIN_STEPS` steps cover the field. Without it, a field a millimeter long would be
    crossed in ten steps of the default 0.1 mm."""
    default = IntegratorParams.RK4().dz
    if extent <= 0:
        return IntegratorParams.RK4(dz=default)
    return IntegratorParams.RK4(dz=min(default, extent / MAP_MIN_STEPS))


R_INTEREST_EXTENT = 10e-3
"""Fields shorter than this [m] get principal rays smaller than :data:`DEFAULT_R_INTEREST`."""


def default_r_interest(extent: float) -> float:
    """The height and slope of the principal rays that linearize a nonlinear field of length
    ``extent`` [m]: :data:`DEFAULT_R_INTEREST`, or less for fields shorter than
    :data:`R_INTEREST_EXTENT`, in proportion. A fixed height would sample the aberrations of a
    small lens, where it is a larger fraction of the bore, and spoil its linear map."""
    if extent <= 0:
        return DEFAULT_R_INTEREST
    return DEFAULT_R_INTEREST * min(1.0, extent / R_INTEREST_EXTENT)


def _principal_scale(order: int, r_interest: float | None, extent: float) -> float:
    if r_interest is not None:
        return r_interest
    return 1.0 if order == 1 else default_r_interest(extent)


def _map_from_principal(out_rays: torch.Tensor, scale: float) -> TransferMap:
    """The first-order map whose columns are the traced principal rays, each divided by the
    size it started with (its position, slope or energy deviation, all ``scale``)."""
    return TransferMap.from_affine((out_rays / scale).mT, out_rays.new_zeros(STATE_DIM))


def span_transfer_map(
    span: FieldSpan,
    order: int = 1,
    voltage: float | None = None,
    r_interest: float | None = None,
    aligned: bool = False,
) -> TransferMap:
    """The first-order map across ``span``, from its principal rays traced through the
    superposed fields.

    Order 1 traces them with the paraxial equations, higher orders with the non-paraxial ones
    (all with RK4); the map itself is linear either way, so at order > 1 it is the linear part
    of the non-paraxial trace, sampled with principal rays of height and slope ``r_interest``
    (default :func:`default_r_interest` at order > 1, unit rays at order 1, where the
    equations are linear). ``aligned`` traces in the components' own frame, ignoring their
    misalignment (``ComponentBase.transfer_map`` adds it back).
    """
    z0 = as_tensor(span.z0)
    # the step and the principal rays follow the shortest field in the span, the same for
    # every piece of it
    extent = min(float((c.z_end - c.z_start).detach()) for c in span.components)
    scale = _principal_scale(order, r_interest, extent)
    principal = Rays.principal(z=float(z0), voltage=voltage, r_interest=scale, device=z0.device)
    principal.state[4, 4] = scale  # the energy ray too, so the map is a linearization in delta
    integrator = map_integrator(extent)
    if order == 1:
        solver = ODESolver.paraxial(integrator)
    else:
        solver = ODESolver.nonparaxial(order, integrator, field_tolerance=None)
    out_rays = solver.cross(span, principal, aligned=aligned)[0].state
    return _map_from_principal(out_rays, scale)


def field_transfer_map(
    fc: FieldComponent,
    order: int = 1,
    voltage: float | None = None,
    r_interest: float | None = None,
    z0: torch.Tensor | float | None = None,
    z1: torch.Tensor | float | None = None,
) -> TransferMap:
    """The first-order map across a multipole or 3D field component from its principal rays,
    traced with the non-paraxial equations to ``order`` (RK4) in the component's own frame,
    from ``z0`` to ``z1`` (default: its whole extent). ``r_interest`` is the height and slope
    of the principal rays (default :func:`default_r_interest`): the field is nonlinear, so the
    map is its linearization at that scale.
    """
    kw = {"device": device_of(fc)}
    z0 = as_tensor(fc.z_start if z0 is None else z0, **kw)
    z1 = as_tensor(fc.z_end if z1 is None else z1, **kw)
    extent = float((fc.z_end - fc.z_start).detach())
    scale = default_r_interest(extent) if r_interest is None else r_interest
    principal = Rays.principal(z=float(z0), voltage=voltage, r_interest=scale, device=z0.device)
    principal.state[4, 4] = scale
    integrator = map_integrator(extent)
    solver = ODESolver.nonparaxial(order, integrator, field_tolerance=None)
    out_rays = solver.cross(FieldPiece(z0, z1, fc), principal, aligned=True)[0].state
    return _map_from_principal(out_rays, scale)

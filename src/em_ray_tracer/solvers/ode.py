"""ODE ray tracing through field components.

Gaps are exact drifts, thin elements act as they do under the transfer-matrix solver, and fields
are integrated with the chosen integrator (fixed-step RK4):

- round fields arrive as ``FieldSpan`` segments (``cross``), superposed where they overlap, and
  work with both the paraxial and the non-paraxial equations;
- multipole and 3D components are integrated on their own over their extent
  (``integrate_field``), with the non-paraxial equations only.

A system of thin elements traces identically under either solver.
"""

import copy
import math
from abc import ABC, abstractmethod
from typing import Self

import torch
from torch.utils.checkpoint import checkpoint

from em_ray_tracer.components.base import ComponentBase
from em_ray_tracer.components.field_lenses import FieldComponent, MultipoleFieldLens
from em_ray_tracer.constants import ETA, get_default_dtype, lorentz_factor, relativistic_potential
from em_ray_tracer.fields.laplace_axial import LaplaceExpansion
from em_ray_tracer.fields.laplace_multipole import MultipoleExpansion
from em_ray_tracer.rays import STATE_DIM, XP, YP, Rays, X, Y
from em_ray_tracer.solvers.base import SolverBase
from em_ray_tracer.solvers.integrators import RHS, rk4_step
from em_ray_tracer.solvers.params import IntegratorParams, IntegratorParamsType
from em_ray_tracer.system import FieldSpan
from em_ray_tracer.transfer_map import TransferMap
from em_ray_tracer.utilities.utils import as_tensor, device_of


def state_derivative(xp, xpp, yp, ypp) -> torch.Tensor:
    """d/dz [x, x', y, y', delta] from its components; delta is constant."""
    return torch.stack([xp, xpp, yp, ypp, torch.zeros_like(xp)], dim=-1)


class _HalfStepTable:
    """(S, S', D, L) on the RK4 half-step grid z_start + k h/2, k = 0 .. 2n."""

    def __init__(self, z_start: float, step: float, n_steps: int, values: torch.Tensor):
        self.z_start, self.step, self.n_steps = z_start, step, n_steps
        self.values = values  # (2n + 1, 4), used for batched lookups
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
        """Rows (S, S', D, L) at z: shape (4,) for scalar z, (*z.shape, 4) for batched z."""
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
        """d state / dz at z. ``index``, if given, is z's place on the half-step grid that
        ``pre_calc`` tabulated, so the tables are read without reading z (see ``rk4_step``)."""
        return self.f(z, state, index)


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
    equation above. Checked against the Glaser closed form (tests/test_stubs.py) and, for
    electrostatic lenses and the sense of the rotation, in tests/test_paraxial.py.
    """

    def __init__(self):
        self.f: RHS | None = None
        self.span: FieldSpan | None = None
        self.voltage = None
        self.table: _HalfStepTable | None = None

    def coefficients(self, z: torch.Tensor) -> torch.Tensor:
        """(S, S', D, L) at z, stacked on a last axis of 4. S and S' include the field amplitude.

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

        gamma, phi_hat = lorentz_factor(phi), relativistic_potential(phi)
        s = ETA / phi_hat.sqrt()
        return torch.stack(
            [s * b, s * db, gamma * dphi / (2 * phi_hat), gamma * d2phi / (4 * phi_hat)], dim=-1
        )

    def _row(self, z, index: int | None = None) -> torch.Tensor:
        if self.table is not None:
            return self.table.rows[index] if index is not None else self.table.at(z)
        return self.coefficients(as_tensor(z, dtype=get_default_dtype()))  # on the fly

    def bind(self, field_component: FieldSpan, voltage: float):
        self.field_component, self.voltage, self.table = field_component, voltage, None

        def f(z: torch.Tensor, state: torch.Tensor, index: int | None = None) -> torch.Tensor:
            S, dS, D, L = self._row(z, index).unbind(-1)
            x, xp, y, yp = state[..., X], state[..., XP], state[..., Y], state[..., YP]
            return state_derivative(
                xp,
                -D * xp - L * x - (S * yp + dS * y / 2),
                yp,
                -D * yp - L * y + (S * xp + dS * x / 2),
            )

        self.f = f

    def pre_calc(self, n_steps: int) -> None:
        """Tabulate the coefficients on z_start + k*step/2, k = 0 .. 2*n_steps, for fixed-step RK4."""
        z_start = self.field_component.z0
        z_end = self.field_component.z1
        step = (z_end - z_start) / n_steps
        k = torch.arange(2 * n_steps + 1, dtype=step.dtype, device=step.device)
        grid = z_start + (step / 2) * k
        self.table = _HalfStepTable(z_start, step, n_steps, self.coefficients(grid))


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

    Port ``equationsOfMotion`` from the em-widgets kit (kit/nonparaxial.js). That version
    leaves out the kinematic factor w = sqrt(1 + x'^2 + y'^2), which contributes third-order
    terms of its own. Decide explicitly whether to keep it: truncating the field and
    linearizing the kinematics are separate approximations.
    """

    def __init__(self, expansion_order: int = 3):
        if not isinstance(expansion_order, int) or (expansion_order <= 0):
            raise ValueError(
                f"The expansion order must be an integer and greater then 0, it is now {expansion_order, type(expansion_order)}"
            )
        self.expansion_order = expansion_order
        self.f: RHS | None = None

    def bind(self, field_component: FieldSpan | FieldComponent, voltage: float):
        # the expansion of the summed profiles, in lab z; it lives here, not on a component
        self.field_component = field_component
        match field_component.is_field:
            case "axial":
                self.field = LaplaceExpansion(field_component, order=self.expansion_order)
            case "3D":
                self.field = field_component
            case "multipole":
                self.field = MultipoleExpansion(
                    _LensHarmonics(field_component), order=self.expansion_order
                )
            case _:
                raise TypeError(
                    f"type of field component is unknown, got {field_component.is_field}"
                )

        def f(z: torch.Tensor, state: torch.Tensor, index: int | None = None) -> torch.Tensor:
            x, xp, y, yp = state[..., X], state[..., XP], state[..., Y], state[..., YP]

            w = torch.sqrt(1 + xp**2 + yp**2)

            E, B, p = self.field.evaluate(x, y, z, voltage=voltage, k=index)

            e_x = E[..., 0]
            e_y = E[..., 1]
            e_z = E[..., 2]

            b_x = B[..., 0]
            b_y = B[..., 1]
            b_z = B[..., 2]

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

        self.f = f

    def pre_calc(self, n_steps: int):
        """Tabulate the expansion's coefficients on the RK4 half-step grid of the bound span or
        component (a 3D map is interpolated as it is, so it has nothing to tabulate)."""
        fc = self.field_component
        if not hasattr(self.field, "pre_calc"):
            return
        if isinstance(fc, FieldSpan):
            self.field.pre_calc(fc.z0, fc.z1, n_steps=n_steps)
        else:
            self.field.pre_calc(fc.z_start, fc.z_end, n_steps=n_steps)


class ODESolver(SolverBase):
    """Integrate the ray equation through field components with a chosen integrator."""

    def __init__(self, equations: EquationsOfMotion, integrator: IntegratorParamsType):
        self.equations = equations
        self.integrator = integrator

    @classmethod
    def paraxial(cls, integrator: IntegratorParamsType | None = None) -> Self:
        return cls(ParaxialEquations(), integrator or IntegratorParams.RK4())

    @classmethod
    def nonparaxial(
        cls, expansion_order: int = 3, integrator: IntegratorParamsType | None = None
    ) -> Self:
        return cls(NonParaxialEquations(expansion_order), integrator or IntegratorParams.RK4())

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
        self, span: FieldSpan, rays: Rays, snapshots: list[Rays] | None = None
    ) -> tuple[Rays, None, list[Rays] | None]:
        """Integrate through the superposed fields of ``span``, from ``span.z0`` to ``span.z1``."""
        if rays.voltage is None:
            raise ValueError("Field components need the beam energy: set Rays(voltage=...)")
        f = self._bound(span, rays.voltage)
        state = self._integrate(f, span.z0, span.z1, rays, snapshots)
        return rays.replace(state=state, z=span.z1), None, snapshots

    def integrate_field(
        self, lens: FieldComponent, rays: Rays, snapshots: list[Rays] | None = None
    ) -> tuple[Rays, None, list[Rays] | None]:
        """Integrate through one multipole or 3D field component over its whole extent."""
        if rays.voltage is None:
            raise ValueError("Field components need the beam energy: set Rays(voltage=...)")
        if isinstance(self.equations, ParaxialEquations):
            raise ValueError(
                f"{type(lens).__name__} needs the non-paraxial equations: use ODESolver.nonparaxial"
            )
        f = self._bound(lens, rays.voltage)
        state = self._integrate(f, lens.z_start, lens.z_end, rays, snapshots)
        return rays.replace(state=state, z=lens.z_end), None, snapshots

    def _bound(self, fields, voltage: float) -> EquationsOfMotion:
        """A copy of the equations bound to ``fields``. Each span gets its own, so a
        checkpointed segment recomputed during backward still sees its span's tables, not
        those of the span the trace bound last."""
        f = copy.copy(self.equations)
        f.bind(fields, voltage)
        return f

    def _integrate(
        self,
        f: EquationsOfMotion,
        z0: torch.Tensor,
        z1: torch.Tensor,
        rays: Rays,
        snapshots: list[Rays] | None,
    ) -> torch.Tensor:
        """The final state of the bound equations ``f`` from ``z0`` to ``z1``, appending one
        snapshot per step if asked. The step loop reads nothing back from the device: the
        half-step index of each stage is known here and passed on, so a GPU never waits on
        the host."""
        match self.integrator:
            case IntegratorParams.RK4(dz=dz, checkpoint=ckpt):
                length = float((z1 - z0).detach())  # the one host read, for the step count
                n = max(1, math.ceil(length / dz))
                h = (z1 - z0) / n
                tabulated = length > 0  # a zero-length span (touching breakpoints): on the fly
                if tabulated:
                    f.pre_calc(n_steps=n)
            case _:
                raise NotImplementedError(f"{type(self.integrator).__name__} integration")

        keep = snapshots is not None

        def steps(i0: int, i1: int, state: torch.Tensor) -> list[torch.Tensor]:
            """Steps i0 .. i1 - 1: every state if snapshots are wanted, else only the last
            (holding them all would cost one state per step, gradient or not)."""
            out = []
            for i in range(i0, i1):
                state = rk4_step(f, z0 + i * h, state, h, 2 * i if tabulated else None)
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
                    lambda s, a=i0, b=i1: torch.stack(steps(a, b, s)), state, use_reentrant=False
                )
                out = list(stacked.unbind(0))
            else:
                out = steps(i0, i1, state)
            if snapshots is not None:  # the last step ends exactly on z1, not a rounding past it
                snapshots.extend(
                    rays.replace(state=s, z=z1 if i0 + j + 1 == n else z0 + (i0 + j + 1) * h)
                    for j, s in enumerate(out)
                )
            state = out[-1]
        return state

    def integrate(
        self, component: ComponentBase, rays: Rays, snapshots: list[Rays] | None = None
    ) -> tuple[Rays, None, list[Rays] | None]:
        """Integrate through one field component on its own, over its whole extent."""
        return self.cross(FieldSpan.of(component), rays, snapshots=snapshots)

    def __repr__(self) -> str:
        return f"ODESolver({type(self.equations).__name__}, {self.integrator})"


def span_transfer_map(
    span: FieldSpan, order: int = 1, voltage: float | None = None, r_interest: float | None = None
) -> TransferMap:
    """The map across ``span`` from its principal rays, traced through the superposed fields.

    Order 1 traces them with the paraxial equations, higher orders with the non-paraxial ones
    (all with RK4). ``r_interest`` scales the principal rays to a ray height of interest.
    """
    z0 = as_tensor(span.z0)
    principal = Rays.principal(
        z=float(z0), voltage=voltage, r_interest=r_interest, device=z0.device
    )
    scale = 1 if r_interest is None else r_interest
    if order == 1:
        solver = ODESolver.paraxial()
    else:
        solver = ODESolver.nonparaxial(expansion_order=order)
    out_rays = solver.cross(span, principal)[0].state
    out_states = torch.cat([out_rays[:4, :] / scale, out_rays[4, :].unsqueeze(dim=0)])
    return TransferMap.from_affine(out_states.mT, out_states.new_zeros(STATE_DIM))


def field_transfer_map(
    fc: FieldComponent,
    order: int = 1,
    voltage: float | None = None,
    r_interest: float | None = None,
) -> TransferMap:
    """The map across a multipole or 3D field component from its principal rays, traced with
    the non-paraxial equations to ``order`` (RK4). ``r_interest`` scales the principal rays to a
    ray height of interest.
    """
    z0 = as_tensor(fc.z_start, device=device_of(fc))
    principal = Rays.principal(
        z=float(z0), voltage=voltage, r_interest=r_interest, device=z0.device
    )
    scale = 1 if r_interest is None else r_interest
    solver = ODESolver.nonparaxial(expansion_order=order)
    out_rays = solver.integrate_field(fc, principal)[0].state
    out_states = torch.cat([out_rays[:4, :] / scale, out_rays[4, :].unsqueeze(dim=0)])
    return TransferMap.from_affine(out_states.mT, out_states.new_zeros(STATE_DIM))

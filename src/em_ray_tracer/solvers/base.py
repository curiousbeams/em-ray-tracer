"""Solver interface and the trace result it returns."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal, Self

import torch

from em_ray_tracer.components.base import ComponentBase
from em_ray_tracer.components.thin import Plane
from em_ray_tracer.rays import Rays, X, Y
from em_ray_tracer.solvers.params import SolverParams, SolverParamsType
from em_ray_tracer.transfer_map import TransferMap, drift_map

if TYPE_CHECKING:
    from em_ray_tracer.system import FieldSpan, OpticalSystem


def _unbiased_weigthed_var(x: torch.Tensor, weights: torch.Tensor):
    """at dim -1, correction factor is 1 to make it unbiased"""
    w_sum = weights.sum(dim=-1)
    mean = (weights * x).sum(dim=-1) / w_sum
    squared_mean = (weights * x.pow(2)).sum(dim=-1) / w_sum
    var_bias = squared_mean - mean.pow(2)

    # unbiase the biased variance
    correction = w_sum.pow(2) / (w_sum.pow(2) - weights.pow(2).sum(dim=-1))
    var_unbias = var_bias * correction
    return var_unbias


def _weight_hold(v, zq, z_sample):  # previous value, for weights
    i = (torch.searchsorted(z_sample, zq.contiguous(), right=True) - 1).clamp(0, len(z_sample) - 1)
    return v[i]


@dataclass
class Trajectory:
    """Snapshots of the bundle along z: ``z`` (K,), ``state`` (K, ..., N, 5),
    ``alive`` (K, ..., N).

    With the transfer-matrix solver the snapshots are at segment boundaries and rays are
    straight lines between them, so linear interpolation is exact. ODE solvers record every
    step.
    """

    z: torch.Tensor
    state: torch.Tensor
    alive: torch.Tensor
    weight: torch.Tensor
    _least_rms: dict = field(default_factory=dict, repr=False)  # cache, per domain

    @classmethod
    def from_snapshots(cls, snapshots: list[Rays]) -> Self:
        return cls(
            z=torch.stack([r.z for r in snapshots]),
            state=torch.stack([r.state for r in snapshots]),
            alive=torch.stack([r.alive for r in snapshots]),
            weight=torch.stack([r.weight for r in snapshots]),
        )

    def least_rms(self, domain: tuple[float | None, float | None] | None = None):
        """The plane of least RMS spot size within ``domain`` = (z_min, z_max), and that RMS
        radius. None, for the domain or either end, means the trajectory's own end.

        Rays are weighted by ``weight * alive``, and positions between snapshots are
        interpolated linearly. This is the minimum-RMS plane, not the disc of least confusion
        (for a uniformly filled aperture they sit at 2/3 and 3/4 of the C30 defocus). The z of
        the minimum comes from a grid search, so it carries no gradient; the radius does.
        """
        lo = self.z[0] if domain is None or domain[0] is None else domain[0]
        hi = self.z[-1] if domain is None or domain[1] is None else domain[1]
        key = (float(lo), float(hi))
        if key not in self._least_rms:
            self._least_rms[key] = self._least_rms_in(lo, hi)
        return self._least_rms[key]

    def _least_rms_in(self, lo, hi):
        from em_ray_tracer.interpolation import linear_interpolate

        x, y, z = self.state[..., X], self.state[..., Y], self.z
        W = self.weight * self.alive.to(self.weight.dtype)

        dz_set = z[1:] - z[:-1]
        asc = torch.cat([torch.tensor([True], device=dz_set.device), (dz_set > 0)])
        dz = torch.min(dz_set[dz_set > 0])  # a float32 span end can step back by an ulp
        x, y, z, W = x[asc], y[asc], z[asc], W[asc]

        # the samples inside the domain and one neighbour on each side, where there is one
        keep = (z > lo) & (z < hi)
        inner = torch.argwhere(keep)
        keep[max(int(inner[0]) - 1, 0)] = True
        keep[min(int(inner[-1]) + 1, len(keep) - 1)] = True
        x, y, z, W = x[keep], y[keep], z[keep], W[keep]

        def r2_at(zq):
            w = _weight_hold(W, zq, z)
            return _unbiased_weigthed_var(
                linear_interpolate(x, zq, z), w
            ) + _unbiased_weigthed_var(linear_interpolate(y, zq, z), w)

        n_points = max(3, int(((hi - lo) / dz + 1).clip(max=1000)))
        z_grid = torch.linspace(lo, hi, n_points, dtype=z.dtype, device=z.device)
        r2 = r2_at(z_grid)
        i = int(torch.argmin(r2))
        for _ in range(10):  # refine on the bracket around the minimum, clamped at the ends
            a, b = z_grid[max(i - 1, 0)], z_grid[min(i + 1, len(z_grid) - 1)]
            if float(b - a) <= 1e-12 * max(1.0, abs(float(z_grid[i]))):
                break
            z_grid = torch.linspace(a, b, n_points, dtype=z.dtype, device=z.device)
            r2 = r2_at(z_grid)
            i = int(torch.argmin(r2))
        return z_grid[i], torch.sqrt(r2[i])


@dataclass
class Trace:
    """Result of tracing a bundle through a system.

    Attributes
    ----------
    initial, final : Rays
        The bundle at the start and at the end of the span.
    planes : dict[str, Rays]
        The bundle at every ``Plane`` component, keyed by name.
    transfer_map : TransferMap | None
        The composed first-order map over the span, or ``None`` if some element has no map
        (a biprism, or a field lens under an ODE solver).
    trajectory : Trajectory | None
        Snapshots along z, when traced with ``record=True``.
    """

    initial: Rays
    final: Rays
    planes: dict[str, Rays]
    transfer_map: TransferMap | None = None
    trajectory: Trajectory | None = None

    def __getitem__(self, plane: str) -> Rays:
        return self.planes[plane]

    def transmission(self, plane: str | None = None) -> torch.Tensor:
        """Fraction of the input weight that reaches ``plane`` (default: the end) alive.

        With rays that sample the beam uniformly (``Rays.from_disk``), this is the probe
        current as a fraction of the source current. It is differentiable through soft-edged
        apertures.
        """
        out = self.final if plane is None else self.planes[plane]
        total = (self.initial.weight * self.initial.alive).sum(-1)
        return (out.weight * out.alive).sum(-1) / total


class SolverBase(ABC):
    """Propagates a ray bundle through an ``OpticalSystem``.

    The loop over the system's segments lives here. Gaps are drifts for every solver, which is
    exact at every order in slope coordinates. Subclasses decide only how to cross an element,
    in :meth:`propagate`.
    """

    @classmethod
    def from_params(cls, params: "SolverParamsType | dict | SolverBase") -> "SolverBase":
        """Build a solver from its config (see ``SolverParams``)."""
        from em_ray_tracer.solvers.ode import ODESolver
        from em_ray_tracer.solvers.transfer_matrix import TransferMatrixSolver

        if isinstance(params, SolverBase):
            return params
        if isinstance(params, dict):
            params = SolverParams.parse_dict(params)
        match params:
            case SolverParams.TransferMatrix(order=order):
                return TransferMatrixSolver(order=order)
            case SolverParams.Paraxial(integrator=integrator):
                return ODESolver.paraxial(integrator=integrator)
            case SolverParams.NonParaxial(
                expansion_order=order, integrator=integrator, field_tolerance=tolerance
            ):
                return ODESolver.nonparaxial(order, integrator, field_tolerance=tolerance)
            case SolverParams.Lorentz():
                raise NotImplementedError(
                    "The time-domain Lorentz solver is not implemented yet. To trace through "
                    "fields, including 3D field maps, use SolverParams.NonParaxial()."
                )
            case _:
                raise TypeError(f"Unknown solver params {params!r}")

    @abstractmethod
    def propagate(
        self, component: ComponentBase, rays: Rays, snapshots: list[Rays] | None = None
    ) -> tuple[Rays, TransferMap | None, list[Rays] | None]:
        """Cross ``component``; return the rays at its exit and its map (``None`` if it has
        none)."""

    @abstractmethod
    def cross(
        self, span: "FieldSpan", rays: Rays, snapshots: list[Rays] | None = None
    ) -> tuple[Rays, TransferMap | None, list[Rays] | None]:
        """Cross ``span``, the superposed round fields of one or more field components or a
        piece of one multipole or 3D field (``FieldPiece``); return the rays at ``span.z1`` and
        the span's map (``None`` if the solver makes none)."""

    def trace(
        self,
        system: "OpticalSystem",
        rays: Rays,
        *,
        z_end: torch.Tensor | float | None = None,
        record: bool | Literal["light"] = False,
    ) -> Trace:
        """Trace ``rays`` from ``rays.z`` to ``z_end`` (default: the last component).
        Use record = "light" if you only want the edges of elements tracked"""
        from em_ray_tracer.system import Element, FieldPiece, FieldSpan, Gap

        current = rays
        snapshots = [rays] if record else []
        planes: dict[str, Rays] = {}
        total: TransferMap | None = TransferMap.identity(rays.state.dtype, rays.state.device)

        for seg in system.segments(rays.z, z_end):
            match seg:
                case Gap(z0, z1):
                    m = drift_map(z1 - z0)
                    current = current.replace(state=m.apply(current.state), z=z1)
                    if record:
                        snapshots.append(current)
                case Element(component):
                    if record is True:
                        current, m, snapshots = self.propagate(
                            component, current, snapshots=snapshots
                        )
                    elif record == "light":
                        current, m, _ = self.propagate(component, current)
                        snapshots.append(current)
                    else:
                        current, m, _ = self.propagate(component, current)
                    if isinstance(component, Plane):
                        planes[component.name] = current
                case FieldSpan() | FieldPiece():
                    if record is True:
                        current, m, snapshots = self.cross(seg, current, snapshots=snapshots)
                    elif record == "light":
                        current, m, _ = self.cross(seg, current)
                        snapshots.append(current)
                    else:
                        current, m, _ = self.cross(seg, current)
            if total is not None and m is not None and not (m.higher or total.higher):
                total = m @ total
            else:
                total = None

        return Trace(
            initial=rays,
            final=current,
            planes=planes,
            transfer_map=total,
            trajectory=Trajectory.from_snapshots(snapshots) if record else None,
        )

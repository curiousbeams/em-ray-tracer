"""The top-level class tying a system, a solver and a ray bundle together.

Build it from its parts with ``from_models``, then ``trace``, ``fit_aberrations`` or
``optimize``.
"""

import math
import warnings
from collections.abc import Sequence
from typing import Literal, Self

import torch

from em_ray_tracer.aberrations.basis import AberrationBasis
from em_ray_tracer.aberrations.coefficients import AberrationCoefficients
from em_ray_tracer.aberrations.rotation import (
    fit_rotation,
    from_one_point,
    rotation_mismatch,
    with_inversion,
)
from em_ray_tracer.optimize.objectives import Evaluation, Objective
from em_ray_tracer.optimize.params import (
    OptimizerParams,
    OptimizerParamsType,
    SchedulerParamsType,
)
from em_ray_tracer.rays import Rays
from em_ray_tracer.solvers.base import SolverBase, Trace
from em_ray_tracer.solvers.params import SolverParams, SolverParamsType
from em_ray_tracer.system import OpticalSystem


class RayTracer:
    """A system, a solver, and the input ray bundle.

    Swapping the solver is a one-argument change:
    ``RayTracer.from_models(system, rays, solver=SolverParams.Paraxial())``.
    """

    def __init__(
        self,
        *,
        system: OpticalSystem,
        rays: Rays,
        solver: SolverBase,
        z_end: float | None = None,
        verbose: bool = True,
    ):
        self.system = system
        self.rays = rays
        self.solver = solver
        self.z_end = z_end
        self.verbose = verbose
        self.losses: list[float] = []
        self.lrs: list[float] = []

    @classmethod
    def from_models(
        cls,
        system: OpticalSystem,
        rays: Rays,
        solver: SolverBase | SolverParamsType | dict | None = None,
        z_end: float | None = None,
        verbose: bool = True,
    ) -> Self:
        """``solver`` defaults to the first-order transfer-matrix solver."""
        solver = SolverBase.from_params(solver or SolverParams.TransferMatrix())
        return cls(system=system, rays=rays, solver=solver, z_end=z_end, verbose=verbose)

    # region --- forward ---

    def trace(self, record: bool | Literal["light"] = False) -> Trace:
        return self.solver.trace(self.system, self.rays, z_end=self.z_end, record=record)

    def gaussian_image(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Paraxial ``(z_image, magnification)`` of the plane the rays start from."""
        return self.system.gaussian_image(self.rays.z, voltage=self.rays.voltage)

    def fit_aberrations(
        self,
        basis: AberrationBasis | None = None,
        plane: str | None = None,
        trace: Trace | None = None,
        rotation: torch.Tensor | Literal["larmor", "standard"] = "standard",
        reference: tuple[complex, complex] | None = None,
    ) -> AberrationCoefficients:
        """Fit ``basis`` (default: axial to third order) to the rays at ``plane``.

        The image rotation is removed first: "standard" fits it from the rays, "larmor" takes
        the paraxial Larmor angle of the fields between the rays' start and the plane
        (``OpticalSystem.larmor_angle``; zero when no magnetic field acts), and a tensor is
        used as given. Both named modes add the pi of a real inverted image, read from the
        paraxial slope map, so an uncorrected round lens fits a positive C30 and a negative
        C30 means a corrected system.

        ``reference`` is the ``(w, omega)`` the expansion is made about; by default the mean
        input position and slope of the rays. Off-axial fits of a round system want the axis,
        ``(0, 0)``: about any other point, the same aberrations re-expand into terms that look
        like those of a misaligned system.

        For rays from one point, "standard" reads the rotation from the phase of how the
        positions at the plane follow the input slopes. Near the focus that phase is the leading
        aberration's, which is right for the real C30 of an uncorrected round lens, but a skew
        term (a hard-edged magnetic field around the plane) or another leading aberration can
        turn it by any angle. With a magnetic field in the system, a warning says when the angle
        is more than 3 degrees from the Larmor angle; pass ``rotation="larmor"`` (or an angle).
        """
        trace = trace or self.trace()
        rays_out = trace.final if plane is None else trace.planes[plane]
        if isinstance(rotation, str) and rotation == "larmor":
            rotation = self._larmor_rotation(trace, rays_out)
        elif isinstance(rotation, str) and rotation == "standard":
            self._check_standard_rotation(trace, rays_out, plane)
        return AberrationCoefficients.from_trace(
            trace, basis or AberrationBasis.axial(), plane, reference=reference, rotation=rotation
        )

    def _larmor_rotation(self, trace: Trace, rays_out: Rays) -> torch.Tensor:
        """The Larmor angle of the fields between the rays' start and ``rays_out``, with the pi
        of a real inverted image."""
        if self.system.has_magnetic_field(trace.initial.z, rays_out.z):
            theta = self.system.larmor_angle(
                trace.initial.z, rays_out.z, voltage=trace.initial.voltage
            )
        else:  # electrostatic or field-free: the Larmor angle is exactly zero
            theta = torch.zeros((), dtype=rays_out.state.dtype, device=rays_out.state.device)
        return with_inversion(theta, trace.initial, rays_out)

    def _check_standard_rotation(self, trace: Trace, rays_out: Rays, plane: str | None) -> None:
        """Warn when "standard" fits a rotation far from the Larmor angle (``fit_aberrations``)."""
        rays_in = trace.initial
        if not from_one_point(rays_in, rays_out):
            return
        if not self.system.has_magnetic_field(rays_in.z, rays_out.z):
            return  # nothing to compare with: thin elements may turn the image by any angle
        weight = rays_out.weight * (rays_in.alive & rays_out.alive)
        fitted = fit_rotation(rays_in.w, rays_in.slope, rays_out.w, weight=weight)
        with torch.no_grad():
            larmor = self._larmor_rotation(trace, rays_out)
        mismatch = rotation_mismatch(fitted, larmor)
        if mismatch > math.radians(3):
            where = "the end of the trace" if plane is None else f"plane {plane!r}"
            warnings.warn(
                f"fit_aberrations: rotation='standard' fits an image rotation "
                f"{math.degrees(mismatch):.1f} degrees from the Larmor angle at {where}. For rays "
                "from one point it reads the rotation from how the positions follow the slopes, "
                "which a skew term (a hard-edged magnetic field around the plane) or a leading "
                "aberration other than an uncorrected C30 can turn, and the coefficients turn "
                "with it. Pass rotation='larmor', or the angle if other elements also turn the "
                "image.",
                stacklevel=2,
            )

    # endregion --- forward ---

    # region --- optimization ---

    def loss(self, objectives: Sequence[Objective], trace: Trace | None = None) -> torch.Tensor:
        """Summed objectives. The rays are traced only if some objective needs them (or
        ``trace`` is given), and shared quantities are computed once; see ``Evaluation``."""
        evaluation = Evaluation(self, trace)
        return sum(objective(evaluation) for objective in objectives)

    def optimize(
        self,
        objectives: Objective | Sequence[Objective],
        num_iters: int,
        optimizer_params: OptimizerParamsType | dict | None = None,
        scheduler_params: SchedulerParamsType | dict | None = None,
        reset: bool = False,
    ) -> Self:
        """Minimize the summed ``objectives`` over the system's learnable parameters.

        Mark parameters first, e.g. ``system["C2"].learn("power")``. The optimizer defaults
        to LBFGS, which suits the few smooth parameters of lens design. Calling again
        continues with the same optimizer state unless new params or ``reset`` are passed.

        LBFGS's first step is about ``lr`` long in each parameter's own units, so the default
        ``lr=1`` suits parameters of order one, such as lens powers in 1/m. For a parameter of
        micrometres, pass ``OptimizerParams.LBFGS(lr=...)`` of about a tenth of its size. A step
        that makes the loss or a parameter non-finite is undone, and raises
        ``FloatingPointError``.
        """
        if isinstance(objectives, Objective):
            objectives = [objectives]
        if not self.system.learnable:
            raise ValueError("Nothing to optimize: mark parameters with component.learn(...)")

        if reset or optimizer_params is not None or not self.system.has_optimizer():
            self.system.set_optimizer(optimizer_params or OptimizerParams.LBFGS())
            self.system.set_scheduler(scheduler_params, num_iter=num_iters)
        elif scheduler_params is not None:
            self.system.set_scheduler(scheduler_params, num_iter=num_iters)

        def closure() -> torch.Tensor:
            self.system.zero_optimizer_grad()
            loss = self.loss(objectives)
            loss.backward()
            return loss

        report_every = max(1, num_iters // 10)
        learnable = self.system.learnable
        for i in range(num_iters):
            before = {name: p.detach().clone() for name, p in learnable.items()}
            loss = float(self.system.step_optimizer(closure).detach())
            if not math.isfinite(loss) or not all(p.isfinite().all() for p in learnable.values()):
                self._undo_step(before, i)
            self.system.step_scheduler(loss)
            self.losses.append(loss)
            self.lrs.append(self.system.get_current_lr())
            if self.verbose and (i % report_every == 0 or i == num_iters - 1):
                print(f"iter {i:4d}  loss {loss:.4e}  lr {self.lrs[-1]:.2e}")
        return self

    def _undo_step(self, before: dict[str, torch.Tensor], step: int) -> None:
        """Put the parameters back where a step that made them, or the loss, non-finite started,
        reset the optimizer, and say why that happens."""
        learnable = self.system.learnable
        with torch.no_grad():
            for name, value in before.items():
                learnable[name].copy_(value)
        self.system.set_optimizer()  # its history holds the non-finite step
        sizes = {name: float(value.abs().max()) for name, value in before.items()}
        listed = ", ".join(f"{name} = {size:.3g}" for name, size in sizes.items())
        spec = next(iter(self.system.optimizer_params.values()))
        lr = max(g["lr"] for g in self.system.optimizer.param_groups)
        if isinstance(spec, OptimizerParams.LBFGS):
            smallest = min((size for size in sizes.values() if size > 0), default=None)
            example = f", e.g. lr={0.1 * smallest:.0e}" if smallest else ""
            advice = (
                f"LBFGS's first step is about lr = {lr:g} long in each parameter's own units. "
                "Pass OptimizerParams.LBFGS(lr=...) of about a tenth of the parameters' size"
                f"{example}, or learn them in units of their size."
            )
        else:
            advice = f"Lower the learning rate (lr = {lr:g})."
        raise FloatingPointError(
            f"optimize: step {step} made the loss or a parameter non-finite, and the parameters "
            f"are back where it started ({listed}). {advice}"
        )

    # endregion --- optimization ---

    def __repr__(self) -> str:
        return (
            f"RayTracer(solver={self.solver!r}, rays={self.rays.num_rays}, "
            f"system={self.system.names})"
        )

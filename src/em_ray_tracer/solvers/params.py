"""Solver and integrator configs as dataclasses, in the style of ``OptimizerParams``.

>>> SolverParams.TransferMatrix(order=1)
>>> SolverParams.Paraxial(integrator=IntegratorParams.RK4(dz=1e-5))
>>> SolverParams.parse_dict({"name": "nonparaxial", "expansion_order": 3,
...                          "integrator": {"name": "rk4", "dz": 1e-5}})

``SolverBase.from_params`` turns any of these into a solver.
"""

from dataclasses import dataclass, field
from typing import ClassVar

from em_ray_tracer.optimize.params import _parse


class IntegratorParams:
    """Numerical integrators for the ODE solvers.

    ``ODESolver`` integrates with RK4 (the default) or DormandPrince45, which both suit the
    z-domain ray equations. The others are placeholders: they can be written down as a config,
    but building a solver with one raises ``NotImplementedError``.

    Which one to use with ``ODESolver``:

    - An error of a few 1e-6 m or more is fine: ``RK4()``, the default. Dormand-Prince with equal
      steps takes about as long there or longer, and with adaptive steps mostly longer.
    - An optimization with round lenses, or another long series of traces with the same number of
      rays and steps: ``RK4(compile=True)``. Its gradients were the fastest in a round lens, but
      it compiles first, for about 20 s with gradients, which pays off after some 100 of them.
    - Smaller errors in fewer traces, or in a 3D map, whose steps do not compile:
      ``DormandPrince45()``, with equal steps. At errors of 1e-8 and 1e-10 m its gradients took
      less time and memory than those of RK4 without ``compile`` in every field compared.
    - A field much narrower than its extent, or an accuracy to reach without checking ``dz``:
      ``DormandPrince45(adaptive=True)``. For a 1 mm lens in an 80 mm field its gradients took 5
      to 8 times less time than with equal steps, and at 1e-10 m less than compiled RK4 too. In an
      optimization, keep ``rtol`` at 1e-6 or below: the gradient leaves out how the steps change.

    With equal steps, check ``dz`` by halving it. All this was measured with non-paraxial traces
    of 10 to 200 rays through a round lens, a narrow one and a 3D map, on one CPU thread. A GPU
    may differ. ``integrator_efficiency.py`` and ``integrator_memory.py`` in
    ``examples/other-examples`` measure it at the smaller errors.

    VelocityVerlet is second-order and symplectic only when the force does not depend on
    velocity. The magnetic force does, and so does the damping term (phi'/2phi) r' of the
    electrostatic z-domain equation, so Verlet is not recommended for either. For time-domain
    Lorentz tracing through field maps use Boris, the standard energy-conserving pusher for
    magnetic fields.
    """

    @dataclass
    class RK4:
        """Classical fixed-step Runge-Kutta, step ``dz`` [m]. Suits errors of a few 1e-6 m and
        more and, with ``compile``, a long optimization with round lenses; ``IntegratorParams``
        compares it with DormandPrince45.

        ``checkpoint`` bounds the memory of a backward pass. Without it every step keeps its
        intermediates until backward, which for 1e5 rays over a few hundred steps runs to tens
        of GB. With it only the state every ``checkpoint`` steps is kept (``True``: about the
        square root of the step count) and the steps between are recomputed during backward,
        for 1.4 to 1.7 times the time. It has no effect without gradients.

        ``compile`` fuses each step through a round or multipole field lens, and each paraxial
        step, into one kernel with ``torch.compile`` (``solvers.compiled``). That pays off for
        many traces, as in an optimization: the first trace of each kind of field compiles
        for a few seconds, and later ones step several times faster for up to a few thousand
        rays. 3D maps, and fields too short for a step, step as they do without it.
        """

        dz: float = 1e-4
        checkpoint: bool | int = False
        compile: bool = False
        _name: ClassVar[str] = "rk4"

    @dataclass
    class DormandPrince45:
        """Dormand-Prince 5(4): fifth-order Runge-Kutta steps with an error estimate. The steps
        are equal, or with ``adaptive`` they follow the estimate. Suits errors below 1e-6 m: equal
        steps for 3D maps and shorter series of traces, adaptive ones for a field much narrower
        than its extent; ``IntegratorParams`` compares it with RK4.

        A step evaluates the ray equation 6 times, against 4 for RK4, but the error of a trace
        falls as dz^5 instead of dz^4 (``test_equal_steps_converge_at_fifth_order``), so a high
        accuracy takes fewer, longer steps.

        Equal steps are the better choice for an optimization. They depend only on the length of
        each field span, so with the planes and lenses in place the result is a smooth function of
        the lens strengths. Adaptive steps move, appear and disappear as any parameter changes,
        and the result jumps with them by about the tolerance. All rays share them. Rays that an
        aperture stopped (``Rays.alive``) don't count, so their own error can be larger. A ray
        whose error is large even in the shortest step, because it diverges, becomes NaN there,
        with a warning, and the others go on.

        - ``dz`` [m]: the longest equal step. A field span is divided into the fewest equal steps
          that are no longer than this. With ``adaptive``, the first step tried in each span.
        - ``adaptive``: whether the error estimate sets the steps. If not, ``rtol``, ``atol`` and
          ``dz_max`` have no effect.
        - ``rtol`` (dimensionless): the error allowed in one adaptive step, as a fraction of the
          largest distance from the axis, and for slopes of the largest slope, that the ray has
          reached in the span. A value below 100 times the machine epsilon is raised to that,
          for the coarsest dtype among those of the rays and the fields.
        - ``atol`` [m for positions, dimensionless for slopes]: the error allowed on top of that,
          which matters for rays that stay close to the axis.
        - ``dz_max`` [m]: the longest adaptive step, so that no step jumps over a narrow field.
          None: 1/50 of the shortest field in the span.
        - ``checkpoint``: the number of steps between the states kept for a backward pass, as for
          ``RK4``.
        """

        dz: float = 1e-4
        adaptive: bool = False
        rtol: float = 1e-10
        atol: float = 1e-14
        dz_max: float | None = None
        checkpoint: bool | int = False
        _name: ClassVar[str] = "dopri45"

    @dataclass
    class VelocityVerlet:
        """Fixed-step velocity Verlet; see the class docstring for when it is appropriate."""

        dz: float = 1e-5
        _name: ClassVar[str] = "velocity_verlet"

    @dataclass
    class Boris:
        """Time-domain Boris pusher for the full Lorentz force, step ``dt`` [s]."""

        dt: float = 1e-14
        _name: ClassVar[str] = "boris"

    @classmethod
    def parse_dict(cls, d: dict) -> "IntegratorParamsType":
        return _parse(cls, d)


IntegratorParamsType = (
    IntegratorParams.RK4
    | IntegratorParams.DormandPrince45
    | IntegratorParams.VelocityVerlet
    | IntegratorParams.Boris
)


def _integrator(value) -> IntegratorParamsType:
    return IntegratorParams.parse_dict(value) if isinstance(value, dict) else value


class SolverParams:
    """How rays are propagated through the system: the choice of model and its accuracy."""

    @dataclass
    class TransferMatrix:
        """Polynomial transfer maps of the given ``order`` (1 = linear, paraxial)."""

        order: int = 1
        _name: ClassVar[str] = "transfer_matrix"

    @dataclass
    class Paraxial:
        """Integrate the linearized (paraxial) ray equation through field components."""

        integrator: IntegratorParamsType = field(default_factory=IntegratorParams.RK4)
        _name: ClassVar[str] = "paraxial"

        def __post_init__(self):
            self.integrator = _integrator(self.integrator)

    @dataclass
    class NonParaxial:
        """Integrate the coupled 3D ray equations with the off-axis field expanded to
        ``expansion_order`` (3 is where spherical aberration appears).

        ``field_tolerance`` is the estimated error of the off-axis field above which a trace
        warns, as a fraction of the largest field on the axis of a round lens, or of the largest
        one at the distance of the ray for a multipole lens (``ODESolver.nonparaxial``). By
        default (None) there is no estimate.
        """

        expansion_order: int = 3
        integrator: IntegratorParamsType = field(default_factory=IntegratorParams.RK4)
        field_tolerance: float | None = None
        _name: ClassVar[str] = "nonparaxial"

        def __post_init__(self):
            self.integrator = _integrator(self.integrator)

    @dataclass
    class Lorentz:
        """Time-domain Lorentz-force tracing through full 3D fields (e.g. FEM maps). Not
        implemented yet: building this solver raises ``NotImplementedError``."""

        integrator: IntegratorParamsType = field(default_factory=IntegratorParams.Boris)
        _name: ClassVar[str] = "lorentz"

        def __post_init__(self):
            self.integrator = _integrator(self.integrator)

    @classmethod
    def parse_dict(cls, d: dict) -> "SolverParamsType":
        return _parse(cls, d)


SolverParamsType = (
    SolverParams.TransferMatrix
    | SolverParams.Paraxial
    | SolverParams.NonParaxial
    | SolverParams.Lorentz
)

"""Physics-agnostic integrator steps on batched tensors.

Each step advances ``y`` (any shape, e.g. (..., N, 5)) by one step ``h`` of the independent
variable. Every ray in the bundle is advanced by one tensor operation, and the right-hand side
can evaluate the axial field once per z and broadcast it over rays, which is the torch
counterpart of the em-widgets kit's ``memoiseDerivatives``.
"""

import math
from collections.abc import Callable, Sequence

import torch

RHS = Callable[..., torch.Tensor]  # f(z, y) or f(z, y, index)

# The nodes of an integrator are the distinct z of a step's stages, in order and in units of h from
# its start. The end of a step is the start of the next, so a table for all stages of n steps has
# len(nodes) - 1 rows for each, and one more for the end of the last.
RK4_NODES = (0, 1 / 2, 1)

# The Dormand-Prince 5(4) pair (Dormand & Prince 1980; Hairer, Norsett & Wanner, table II.5.2).
# The last two stages share z + h.
DOPRI45_NODES = (0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1)
# Stages 2 to 7: the node each one sits at, and its weights on the stages before it. The weights
# of stage 7 are those of the fifth-order result, so that stage is f at the end of the step.
_DOPRI45_STAGES = (
    (1, (1 / 5,)),
    (2, (3 / 40, 9 / 40)),
    (3, (44 / 45, -56 / 15, 32 / 9)),
    (4, (19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729)),
    (5, (9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656)),
    (5, (35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84)),
)
# Fifth-order weights minus the embedded fourth-order ones.
_DOPRI45_ERROR = (71 / 57600, 0, -71 / 16695, 71 / 1920, -17253 / 339200, 22 / 525, -1 / 40)


def rk4_step(
    f: RHS, z: torch.Tensor, y: torch.Tensor, h: torch.Tensor, index: int | None = None
) -> torch.Tensor:
    """One classical fourth-order Runge-Kutta step of dy/dz = f(z, y).

    ``index``, if given, is z's row in a table with two rows per step, at z + h times the first
    two ``RK4_NODES``, so that the row after them, z + h, is the first of the next step. The stages
    read rows ``index`` + 0, 1, 1, 2, passed to ``f`` as a third argument so that it can read its
    table without reading z back from the device.
    """
    if index is None:
        k1 = f(z, y)
        k2 = f(z + h / 2, y + (h / 2) * k1)
        k3 = f(z + h / 2, y + (h / 2) * k2)
        k4 = f(z + h, y + h * k3)
    else:
        k1 = f(z, y, index)
        k2 = f(z + h / 2, y + (h / 2) * k1, index + 1)
        k3 = f(z + h / 2, y + (h / 2) * k2, index + 1)
        k4 = f(z + h, y + h * k3, index + 2)
    return y + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def velocity_verlet_step(
    accel: RHS, z: torch.Tensor, pos: torch.Tensor, vel: torch.Tensor, h: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """One velocity-Verlet step of pos'' = accel(z, pos).

    Second-order and symplectic only because ``accel`` does not depend on ``vel``. Ray
    equations with magnetic fields or electrostatic damping do depend on it, so they lose both
    properties; see ``IntegratorParams``.
    """
    a0 = accel(z, pos)
    pos_next = pos + h * vel + (h * h / 2) * a0
    a1 = accel(z + h, pos_next)
    return pos_next, vel + (h / 2) * (a0 + a1)


def _weighted_sum(weights: Sequence[float], stages: Sequence[torch.Tensor]) -> torch.Tensor:
    """Sum of weights times stages, without the zero weights. The first weight is never zero."""
    total = weights[0] * stages[0]
    for weight, k in zip(weights[1:], stages[1:], strict=True):
        if weight != 0:
            total = torch.add(total, k, alpha=weight)  # one operation, and one node in the graph
    return total


def dopri45_step(
    f: RHS,
    z: torch.Tensor,
    y: torch.Tensor,
    h: torch.Tensor | float,
    k1: torch.Tensor | None = None,
    index: int | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """One Dormand-Prince 5(4) step of dy/dz = f(z, y).

    Returns y at z + h, fifth-order accurate and in the units of y, and the seven stages k1 to
    k7, in units of y per z. k7 is f(z + h, y_next): pass it as ``k1`` of the next step, which
    then takes six evaluations instead of seven. ``dopri45_error`` turns the stages into an error
    estimate. The order is checked in ``test_dopri45_is_fifth_order``.

    ``index``, if given, is z's row in a table with five rows per step, at z + h times the first
    five ``DOPRI45_NODES``, so that the row after them, z + h, is the first of the next step. The
    stages read rows ``index`` + 0, 1, 2, 3, 4, 5, 5, passed to ``f`` as a third argument.
    """
    if k1 is None:
        k1 = f(z, y) if index is None else f(z, y, index)
    stages = [k1]
    for node, weights in _DOPRI45_STAGES:
        y_stage = y + h * _weighted_sum(weights, stages)
        z_stage = z + DOPRI45_NODES[node] * h
        if index is None:
            stages.append(f(z_stage, y_stage))
        else:
            stages.append(f(z_stage, y_stage, index + node))
    return y_stage, tuple(stages)  # stage 7 is evaluated at the result itself


def dopri45_error(stages: Sequence[torch.Tensor], h: torch.Tensor | float) -> torch.Tensor:
    """Error estimate of a ``dopri45_step``: its fifth-order result minus the embedded
    fourth-order one, in the shape and units of y.

    It falls as h^5 (``test_dopri45_error_estimate_is_fifth_order_in_the_step``). It is the error
    of the fourth-order result, so for small steps it overestimates that of the step's result.
    """
    return h * _weighted_sum(_DOPRI45_ERROR, stages)


def step_factor(ratio: float) -> float:
    """Factor from this step to the next one, given ``ratio``, the estimated error over the
    allowed error.

    The estimate falls as h^5, so ratio^(-1/5) would bring it to the allowed error exactly; 0.9
    leaves a margin. The factor stays within [0.2, 5], and is 0.2 when the ratio is not finite.
    """
    if not math.isfinite(ratio):
        return 0.2
    if ratio == 0:
        return 5.0
    return min(5.0, max(0.2, 0.9 * ratio ** (-1 / 5)))


def boris_push(position, velocity, E, B, dt, charge_over_mass):
    """Time-domain Boris push for the Lorentz force (energy-conserving for pure B)."""
    raise NotImplementedError("boris_push")

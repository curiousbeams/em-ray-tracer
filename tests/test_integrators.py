"""The generic integrator steps converge at their stated order."""

import math

import pytest
import torch

from em_ray_tracer.solvers.integrators import (
    DOPRI45_NODES,
    dopri45_error,
    dopri45_step,
    rk4_step,
    step_factor,
    velocity_verlet_step,
)

pytestmark = pytest.mark.float64  # float32 rounding hides the error ratios at these steps


def harmonic(_, y: torch.Tensor) -> torch.Tensor:
    """x'' = -x as a first-order system in (x, x')."""
    return torch.stack([y[1], -y[0]])


def pendulum(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A driven pendulum: nonlinear, and dependent on z, so every stage matters."""
    return torch.stack([y[1], -torch.sin(y[0]) + torch.cos(3 * z)])


def harmonic_error(steps: int, method: str) -> float:
    """Integrate x'' = -x over [0, 1] from (1, 0); return |x(1) - cos(1)|.

    Not over a whole period: there, symmetric phase errors cancel and inflate the order.
    """
    h = torch.tensor(1.0 / steps, dtype=torch.float64)
    z = torch.tensor(0.0, dtype=torch.float64)
    if method == "rk4":
        y = torch.tensor([1.0, 0.0], dtype=torch.float64)
        for i in range(steps):
            y = rk4_step(harmonic, z + i * h, y, h)
        return abs(float(y[0]) - math.cos(1.0))
    if method == "dopri45":
        y, k1 = torch.tensor([1.0, 0.0], dtype=torch.float64), None
        for i in range(steps):
            y, stages = dopri45_step(harmonic, z + i * h, y, h, k1)
            k1 = stages[-1]
        return abs(float(y[0]) - math.cos(1.0))
    pos, vel = torch.tensor(1.0, dtype=torch.float64), torch.tensor(0.0, dtype=torch.float64)
    for i in range(steps):
        pos, vel = velocity_verlet_step(lambda _, p: -p, z + i * h, pos, vel, h)
    return abs(float(pos) - math.cos(1.0))


def test_rk4_is_fourth_order():
    ratio = harmonic_error(20, "rk4") / harmonic_error(40, "rk4")
    assert 14 < ratio < 18


def test_velocity_verlet_is_second_order():
    ratio = harmonic_error(20, "verlet") / harmonic_error(40, "verlet")
    assert 3.5 < ratio < 4.5


def test_dopri45_is_fifth_order():
    # 2^5 = 32 in the limit of small steps; the next order still adds a little at h = 1/10.
    ratio = harmonic_error(10, "dopri45") / harmonic_error(20, "dopri45")
    assert 28 < ratio < 38


def test_dopri45_error_estimate_is_fifth_order_in_the_step():
    # The estimate is the local error of the embedded fourth-order result, so it falls as h^5.
    y = torch.tensor([1.0, 0.5], dtype=torch.float64)
    z = torch.tensor(0.2, dtype=torch.float64)

    def estimate(h: float) -> float:
        _, stages = dopri45_step(pendulum, z, y, h)
        error = dopri45_error(stages, h)
        assert error.shape == y.shape
        return float(torch.linalg.vector_norm(error))

    # 2^5 = 32 with a few percent from the next order at h = 1/50.
    assert 30 < estimate(0.02) / estimate(0.01) < 34


def dopri45_tableau() -> tuple[torch.Tensor, ...]:
    """(A, b, b_embedded, c), read off the step itself.

    The right-hand side returns the unit vector e_i at its i-th call. With y = 0 and h = 1, the
    state it is called with then holds row i of A, the result holds the weights b, and the error
    estimate holds b minus the embedded weights.
    """
    units = torch.eye(7, dtype=torch.float64)
    nodes, rows = [], []

    def f(z, y):
        nodes.append(z)
        rows.append(y)
        return units[len(rows) - 1]

    zero, one = torch.zeros((), dtype=torch.float64), torch.ones((), dtype=torch.float64)
    b, stages = dopri45_step(f, zero, torch.zeros(7, dtype=torch.float64), one)
    return torch.stack(rows), b, b - dopri45_error(stages, one), torch.stack(nodes)


def test_dopri45_tableau_meets_the_order_conditions():
    """The Butcher conditions (Hairer, Norsett & Wanner, section II.2): all 17 up to order five
    for the result, the 8 up to order four for the embedded one."""
    A, b, b_embedded, c = dopri45_tableau()
    one = torch.ones_like(c)
    up_to_four = [
        (one, 1),
        (c, 1 / 2),
        (c**2, 1 / 3),
        (A @ c, 1 / 6),
        (c**3, 1 / 4),
        (c * (A @ c), 1 / 8),
        (A @ c**2, 1 / 12),
        (A @ A @ c, 1 / 24),
    ]
    five = [
        (c**4, 1 / 5),
        (c**2 * (A @ c), 1 / 10),
        ((A @ c) ** 2, 1 / 20),
        (c * (A @ c**2), 1 / 15),
        (A @ c**3, 1 / 20),
        (c * (A @ A @ c), 1 / 30),
        (A @ (c * (A @ c)), 1 / 40),
        (A @ A @ c**2, 1 / 60),
        (A @ A @ A @ c, 1 / 120),
    ]
    # Rounding only: sums of up to seven terms with coefficients up to 12.
    tol = dict(rtol=0, atol=1e-14)
    torch.testing.assert_close(A @ one, c, **tol)
    for vector, value in up_to_four + five:
        torch.testing.assert_close(b @ vector, torch.full_like(b[0], value), **tol)
    for vector, value in up_to_four:
        torch.testing.assert_close(b_embedded @ vector, torch.full_like(b[0], value), **tol)
    # Any multiple of the error weights meets these conditions, so pin the published ones: their
    # scale and sign are what a tolerance is measured against.
    published = [5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200, 187 / 2100, 1 / 40]
    torch.testing.assert_close(b_embedded, torch.tensor(published, dtype=torch.float64), **tol)


def test_dopri45_last_stage_is_the_first_of_the_next_step():
    z, h = torch.tensor(0.2, dtype=torch.float64), torch.tensor(0.1, dtype=torch.float64)
    y = torch.tensor([1.0, 0.5], dtype=torch.float64)
    calls = []

    def f(z, y):
        calls.append(z)
        return pendulum(z, y)

    y1, stages = dopri45_step(f, z, y, h)
    assert len(stages) == len(calls) == 7
    # The same operations on the same numbers, so equal to the last bit.
    assert torch.equal(stages[-1], pendulum(z + h, y1))

    y2, stages2 = dopri45_step(f, z + h, y1, h)
    calls.clear()
    y2_reused, stages2_reused = dopri45_step(f, z + h, y1, h, stages[-1])
    assert len(calls) == 6
    assert torch.equal(y2_reused, y2)
    assert all(torch.equal(a, b) for a, b in zip(stages2_reused, stages2, strict=True))


def test_dopri45_reads_five_table_rows_per_step():
    z, h = torch.tensor(0.2, dtype=torch.float64), torch.tensor(0.1, dtype=torch.float64)
    y = torch.tensor([1.0, 0.5], dtype=torch.float64)
    calls = []

    def f(z, y, index):
        calls.append((z, index))
        return pendulum(z, y)

    y1, stages = dopri45_step(f, z, y, h, index=10)
    assert [index for _, index in calls] == [10, 11, 12, 13, 14, 15, 15]
    # Row index + r of the table belongs to z + h * DOPRI45_NODES[r].
    for z_stage, index in calls:
        torch.testing.assert_close(z_stage, z + h * DOPRI45_NODES[index - 10])
    assert torch.equal(y1, dopri45_step(pendulum, z, y, h)[0])

    calls.clear()
    dopri45_step(f, z + h, y1, h, stages[-1], index=15)
    assert [index for _, index in calls] == [16, 17, 18, 19, 20, 20]


def test_dopri45_gradients_match_finite_differences():
    z, h = torch.tensor(0.2, dtype=torch.float64), torch.tensor(0.1, dtype=torch.float64)
    y = torch.tensor([1.0, 0.5], dtype=torch.float64)
    inputs = tuple(t.requires_grad_() for t in (z, y, h))
    assert torch.autograd.gradcheck(lambda z, y, h: dopri45_step(pendulum, z, y, h)[0], inputs)


def test_step_factor_stays_within_its_limits():
    assert step_factor(1.0) == pytest.approx(0.9)
    assert step_factor(1 / 32) == pytest.approx(1.8)  # a fifth-order error: 32^(1/5) = 2
    assert step_factor(32.0) == pytest.approx(0.45)
    assert step_factor(0.0) == step_factor(1e-300) == 5
    assert step_factor(1e300) == step_factor(math.inf) == step_factor(math.nan) == 0.2

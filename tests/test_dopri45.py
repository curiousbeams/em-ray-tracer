"""Dormand-Prince 5(4) in whole traces: its order with equal steps, and with adaptive steps the
accuracy, the placement of the steps and the gradients.

Each kind of field has its own table of coefficients, or none (a 3D map), so the order and the
tolerance are checked on all of them. The traces start and stop inside the field: a recorded
trajectory then holds the start and one snapshot per step.
"""

import cmath
import functools
import math
import warnings

import pytest
import torch

from em_ray_tracer import (
    FieldLens,
    IntegratorParams,
    MultipoleFieldLens,
    ODESolver,
    OpticalSystem,
    Plane,
    Rays,
    RoundFieldLens,
)
from em_ray_tracer.constants import (
    ETA,
    get_default_dtype,
    relativistic_potential,
    set_default_dtype,
)
from em_ray_tracer.solvers.ode import EquationsOfMotion
from em_ray_tracer.theory import glaser_larmor_angle, glaser_paraxial_ray

pytestmark = pytest.mark.float64  # errors down to 1e-12 m

VOLTAGE = 1e4
S = ETA / math.sqrt(relativistic_potential(VOLTAGE))  # curvature per tesla [1/(T m)]
B0, A = 0.05, 4e-3  # the Glaser lens
BZ = 0.05  # the uniform 3D map
Z0, Z1 = -3 * A, 2 * A  # not symmetric about the lens, where errors could cancel
STATE = [
    [1e-3, 0, 0, 0],
    [0, 1e-2, 5e-4, 0],
    [5e-4, -1e-2, 5e-4, 2e-2],
    [-3e-4, 5e-3, 1e-3, -1e-2],
]
# so far outside the convergence radius of the lens that it blows up in about 1 mm; NaN with RK4
FAR = [5e-2, 0.0, 0.0, 0.0]


def dopri45(**settings):
    return IntegratorParams.DormandPrince45(**settings)


def trace(solver, lens, state=STATE, z0=Z0, z1=Z1, record=False, alive=None):
    rays = Rays.from_state(torch.tensor(state, dtype=get_default_dtype()), z=z0, voltage=VOLTAGE)
    if alive is not None:
        rays = rays.replace(alive=torch.tensor(alive))
    return solver.trace(OpticalSystem.from_components(lens), rays, z_end=z1, record=record)


# --- one lens for each kind of field, and where its rays should land ---


def glaser(**misalignment):
    return RoundFieldLens.glaser(B0=B0, a=A, z=0.0, extent=30, **misalignment)


def quadrupole():
    strength = lambda z: 3.0 / (1 + (z / A) ** 2)  # noqa: E731
    return MultipoleFieldLens.from_axial_analytical(
        {2: strength}, "magnetic", z=0.0, half_extent=30 * A
    )


def uniform_map():
    B = torch.zeros(5, 5, 5, 3, dtype=get_default_dtype())
    B[..., 2] = BZ
    return FieldLens.from_3D_samples(
        None, B, (-1e-2, -1e-2, -0.1), (5e-3, 5e-3, 5e-2), z=0.0, B_kwargs={"order": 3}
    )


LENSES = {
    "paraxial": glaser,
    # tilted, because only the frame of a tilted lens reads z itself and not the tables
    "round": lambda: glaser(shift=(1e-4, 0.0), tilt=(5e-3, -2e-3)),
    "electrostatic": lambda: RoundFieldLens.schiske(k=0.6, a=A, voltage=VOLTAGE, z=0.0, extent=30),
    "multipole": quadrupole,
    "3D": uniform_map,
}


def solver_for(case, integrator):
    if case == "paraxial":
        return ODESolver.paraxial(integrator)
    return ODESolver.nonparaxial(3, integrator)


def glaser_landing(x, xp, y, yp):
    """The closed form, turned back from the Larmor frame (as in test_closed_forms)."""
    w, wp = complex(x, y), complex(xp, yp)
    rate = S * B0 / (1 + (Z0 / A) ** 2) / 2
    ray = glaser_paraxial_ray(B0, A, VOLTAGE, z0=Z0, r0=w, rp0=wp - 1j * rate * w)
    return ray(Z1) * cmath.exp(1j * glaser_larmor_angle(B0, A, VOLTAGE, Z0, Z1))


def helix_landing(x, xp, y, yp):
    """The exact helix in a uniform field along z."""
    w, wp = complex(x, y), complex(xp, yp)
    k = S * BZ * math.sqrt(1 + abs(wp) ** 2)
    return w + wp * (cmath.exp(1j * k * (Z1 - Z0)) - 1) / (1j * k)


@functools.cache
def landing(case):
    """x + iy of the rays at Z1: exact where a closed form exists, else from RK4 with steps
    fine enough that its error is below 3% of the smallest one measured against it."""
    exact = {"paraxial": glaser_landing, "3D": helix_landing}.get(case)
    if exact is None:
        rk4 = IntegratorParams.RK4(dz=(Z1 - Z0) / 479.5)
        return trace(solver_for(case, rk4), LENSES[case]()).final.w
    return torch.tensor([exact(*ray) for ray in STATE], dtype=torch.complex128)


def error(case, **settings):
    """The distance of the rays from where they should land, relative to their height."""
    w = trace(solver_for(case, dopri45(**settings)), LENSES[case]()).final.w
    return float((w - landing(case)).norm() / landing(case).norm())


# --- equal steps ---


@pytest.mark.parametrize("case", LENSES)
def test_equal_steps_converge_at_fifth_order(case):
    """One wrong coefficient or stage position leaves a method that converges, but slower."""
    # half a step short of n steps, so that rounding can't add one
    coarse, fine = (error(case, dz=(Z1 - Z0) / (n - 0.5)) for n in (20, 40))
    # 5.0 to 5.5 at these steps (the next order still shows); RK4 gives 3.7 to 4.0
    assert 4.5 < math.log2(coarse / fine) < 5.7


def test_equal_steps_divide_the_field_and_are_at_most_dz():
    solver = ODESolver.paraxial(dopri45(dz=3e-3))
    z = trace(solver, glaser(), record=True).trajectory.z
    expected = torch.linspace(Z0, Z1, 8, dtype=z.dtype)  # 20 mm in 7 steps of 2.86 mm
    torch.testing.assert_close(z, expected, rtol=0, atol=1e-15)


# --- adaptive steps ---


@pytest.mark.parametrize("case", LENSES)
def test_adaptive_error_follows_the_tolerance(case):
    """rtol bounds the error of one step, relative to the largest height and slope that the ray
    has reached. Over the few tens of steps here the errors partly cancel, and the rays land
    within about rtol of their height."""
    # a dz_max above any step taken here, so that only the tolerance sets the steps, and a first
    # step that is far too long: accepted, it alone would put the rays off by more than this
    settings = {"adaptive": True, "dz": 2 * A, "dz_max": 2 * A}
    loose, tight = (error(case, rtol=rtol, **settings) for rtol in (1e-6, 1e-8))
    assert loose < 1e-5
    assert tight < 1e-7
    assert tight < loose / 10  # a hundred times smaller, if the tolerance sets the steps


def test_adaptive_steps_are_small_in_the_lens_and_large_in_its_tails():
    a = 1e-3
    lens = RoundFieldLens.glaser(B0=0.1, a=a, z=0.0, extent=60)
    solver = ODESolver.paraxial(dopri45(adaptive=True, rtol=1e-8))
    z = trace(solver, lens, z0=-30 * a, z1=30 * a, record=True).trajectory.z
    steps, middle = z.diff(), (z[1:] + z[:-1]).abs() / 2
    in_lens = steps[middle < 2 * a]
    in_tails = steps[(middle > 10 * a) & (middle < 25 * a)]  # without the first and last steps
    assert in_tails.min() > 2 * in_lens.max()  # about 1 a against 0.2 a


@pytest.mark.parametrize("dz_max, limit", [(None, 40 * A / 50), (A / 4, A / 4)], ids=str)
def test_adaptive_steps_grow_up_to_their_limit(dz_max, limit):
    """By default 1/50 of the field, which is 40 a long here and crossed whole. In the tails this
    loose tolerance alone would allow longer steps."""
    lens = RoundFieldLens.glaser(B0=B0, a=A, z=0.0, extent=20)
    solver = ODESolver.paraxial(dopri45(adaptive=True, rtol=1e-4, dz_max=dz_max))
    z = trace(solver, lens, z0=-20 * A, z1=20 * A, record=True).trajectory.z
    assert limit / 2 < float(z.diff().max()) <= limit * (1 + 1e-9)


def test_adaptive_steps_do_not_skip_a_narrow_field():
    """A field much narrower than its extent can fall between the stages of one long step, and
    then the error estimate sees nothing: only a limit on the step catches it."""
    width, half = 1e-3, 40e-3
    lens = RoundFieldLens.from_axial_analytical(
        lambda z: 0.1 * torch.exp(-(((z + 7e-3) / width) ** 2)),
        "magnetic",
        z=0.0,
        half_extent=half,
    )

    def final(integrator):
        return trace(ODESolver.paraxial(integrator), lens, z0=-half, z1=half).final.w

    rk4 = final(IntegratorParams.RK4(dz=width / 10))  # within 1e-5 of the rays' height
    limited, unlimited = (
        final(dopri45(adaptive=True, rtol=1e-8, **limit)) for limit in ({}, {"dz_max": 2 * half})
    )
    height = float(rk4.abs().max())
    torch.testing.assert_close(limited, rk4, rtol=0, atol=1e-4 * height)
    # without the limit the lens is skipped; else its place here would prove nothing
    assert float((unlimited - rk4).abs().max()) > 0.1 * height


def test_the_tolerance_is_relative_to_each_ray():
    """A paraxial trace is linear in the rays: a ray a thousand times closer to the axis has a
    thousand times smaller error, and needs the same steps, also beside rays farther out."""
    solver = ODESolver.paraxial(dopri45(adaptive=True, rtol=1e-8, atol=0.0))
    closer = [[factor * x for x in ray] for factor, ray in zip((1e-3, 1e-2, 1, 1e-1), STATE)]
    z, z_closer = (
        trace(solver, glaser(), state=state, record=True).trajectory.z for state in (STATE, closer)
    )
    torch.testing.assert_close(z_closer, z, rtol=0, atol=1e-9)  # steps of about 5e-4 m


@pytest.mark.parametrize(
    "others, alive",
    [(99 * [[0.0, 0.0, 0.0, 0.0]], True), ([FAR], False)],
    ids=["on_the_axis", "stopped"],
)
def test_the_ray_with_the_largest_error_sets_the_step(others, alive):
    """Other rays leave its steps as they are. Rays on the axis go straight, without any error,
    but an average over the rays would let 99 of them hide the error of the one off the axis. A
    stopped ray doesn't count, not even one that diverges."""
    solver = ODESolver.nonparaxial(3, dopri45(adaptive=True, rtol=1e-8))
    ray = STATE[2:3]
    alone = trace(solver, glaser(), state=ray, record=True).trajectory.z
    flags = len(others) * [alive] + [True]
    together = trace(solver, glaser(), state=others + ray, alive=flags, record=True).trajectory.z
    torch.testing.assert_close(together, alone, rtol=0, atol=1e-9)  # steps of about 1e-3 m


def test_a_ray_that_diverges_is_given_up_and_the_others_go_on():
    """No step is short enough for a ray that blows up, and the rays share their steps: kept in
    the bundle, it would hold up all the others where it diverges."""
    solver = ODESolver.nonparaxial(3, dopri45(adaptive=True, rtol=1e-8))
    alone = trace(solver, glaser(), state=STATE[2:3]).final
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        final = trace(solver, glaser(), state=[STATE[2], FAR]).final
    assert final.x.isnan().tolist() == [False, True]
    # other steps, so another error, but both are within about rtol
    torch.testing.assert_close(final.w[:1], alone.w, rtol=1e-7, atol=0)
    # the ray also leaves the convergence radius, which has a warning of its own
    assert sum("1 ray given up at z = " in str(w.message) for w in found) == 1


@pytest.fixture
def float32():
    old = get_default_dtype()
    set_default_dtype(torch.float32)
    yield
    set_default_dtype(old)


def test_adaptive_steps_are_not_wasted_on_rounding_in_float32(float32):
    """The default rtol, 1e-10, is below the rounding of float32. Taken as it is, it would cost
    more than a thousand steps here. Raised to 100 times the rounding, 1.2e-5, it costs 14."""
    result = trace(ODESolver.paraxial(dopri45(adaptive=True)), glaser(), record=True)
    assert len(result.trajectory.z) < 50
    w = result.final.w
    assert w.dtype == torch.complex64
    exact = landing("paraxial")
    torch.testing.assert_close(
        w.to(exact.dtype), exact, rtol=0, atol=1e-4 * float(exact.abs().max())
    )


# --- gradients ---


@pytest.mark.parametrize(
    "settings",
    [
        {"dz": 4e-4},
        {"adaptive": True, "rtol": 1e-8},
        {"adaptive": True, "rtol": 1e-8, "checkpoint": True},
    ],
    ids=["equal", "adaptive", "adaptive_checkpointed"],
)
@pytest.mark.parametrize("build", [ODESolver.paraxial, ODESolver.nonparaxial])
def test_gradients_match_those_of_rk4(build, settings):
    """For the strength and the position of a lens, and for a plane inside it. The last two move
    the ends of the integration, which steps stored as plain numbers would not follow."""

    def gradients(integrator):
        lens = RoundFieldLens.glaser(B0=B0, a=A, z=0.0).learn("z")
        lens.field.B0.requires_grad_(True)
        plane = Plane(z=3e-3, name="inside").learn("z")
        system = OpticalSystem.from_components(lens, plane)
        state = torch.tensor(STATE[2:3], dtype=get_default_dtype())
        rays = Rays.from_state(state, z=-0.05, voltage=VOLTAGE)  # before the field
        x = build(integrator=integrator).trace(system, rays).planes["inside"].x
        return torch.stack(torch.autograd.grad(x.sum(), [lens.field.B0, lens.z, plane.z]))

    expected = gradients(IntegratorParams.RK4(dz=2e-4))  # to 1e-7
    torch.testing.assert_close(gradients(dopri45(**settings)), expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize("checkpoint", [False, True])
def test_adaptive_steps_are_constants_in_the_gradient_of_the_rays(checkpoint):
    """On given steps a paraxial trace is linear in the rays, so x = grad(x) . ray to rounding.
    A gradient through the choice of the steps, or through a rejected step, would add to it. And
    nothing in this system is learnable: the rays alone must be enough to get a gradient."""
    ray = torch.tensor(STATE[2:3], dtype=get_default_dtype(), requires_grad=True)
    rays = Rays.from_state(ray, z=Z0, voltage=VOLTAGE)
    solver = ODESolver.paraxial(dopri45(adaptive=True, rtol=1e-8, checkpoint=checkpoint))
    x = solver.trace(OpticalSystem.from_components(glaser()), rays, z_end=Z1).final.x.sum()
    (grad,) = torch.autograd.grad(x, ray)
    torch.testing.assert_close((grad * ray).sum(), x, rtol=1e-10, atol=0)


@pytest.mark.parametrize("checkpoint", [False, True])
def test_gradients_leave_the_adaptive_steps_and_rays_as_they_are(checkpoint):
    """With ``checkpoint`` the steps are found first and the trace is repeated on them, so a step
    lost or changed in between would show here."""
    solver = ODESolver.nonparaxial(3, dopri45(adaptive=True, rtol=1e-8, checkpoint=checkpoint))
    lens = glaser()
    with torch.no_grad():
        without = trace(solver, lens, record=True).trajectory
    lens.field.B0.requires_grad_(True)
    with_gradients = trace(solver, lens, record=True).trajectory
    assert with_gradients.state.requires_grad and not without.state.requires_grad
    z, state = with_gradients.z.detach(), with_gradients.state.detach()
    torch.testing.assert_close(z, without.z, rtol=0, atol=1e-15)
    torch.testing.assert_close(state, without.state, rtol=1e-10, atol=1e-18)


def test_equations_that_only_take_rk4_steps_need_no_tabulate():
    """Equations from outside the package still build without it; only Dormand-Prince asks."""

    class OnlyBound(EquationsOfMotion):
        def bind(self, field_component, voltage): ...

    with pytest.raises(NotImplementedError, match="DormandPrince45 needs"):
        OnlyBound().tabulate(torch.zeros(3, dtype=get_default_dtype()))

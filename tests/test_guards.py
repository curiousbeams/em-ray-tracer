"""Guards: rays beyond the convergence radius of the off-axis expansion, rays that no adaptive
step is short enough for, an image rotation fitted far from the Larmor angle, and an optimizer
step to non-finite values."""

import math
import warnings

import pytest
import torch

from em_ray_tracer import (
    AberrationBasis,
    Aperture,
    ODESolver,
    OpticalSystem,
    OptimizerParams,
    Plane,
    Rays,
    RayTracer,
    RoundFieldLens,
    ThinLens,
    Transmission,
)
from em_ray_tracer.constants import ETA, get_default_dtype, relativistic_potential
from em_ray_tracer.solvers.params import IntegratorParams

A = 1e-3


def caught(action) -> list[str]:
    with warnings.catch_warnings(record=True) as found, torch.no_grad():
        warnings.simplefilter("always")
        action()
    return [str(w.message) for w in found]


def trace_ray(height, shift=(0.0, 0.0), paraxial=False, method=IntegratorParams.RK4):
    lens = RoundFieldLens.glaser(B0=0.05, a=A, z=0.0, shift=shift)
    system = OpticalSystem.from_components(lens, Plane(z=10 * A, name="end"))
    state = torch.zeros(1, 5)
    state[0, 0] = height
    rays = Rays.from_state(state, z=-10 * A, voltage=1e4)
    integrator = method(dz=A / 20)
    solver = ODESolver.paraxial(integrator) if paraxial else ODESolver.nonparaxial(3, integrator)
    return lambda: RayTracer.from_models(system, rays, solver=solver).trace()


METHODS = pytest.mark.parametrize(
    "method",
    [IntegratorParams.RK4, IntegratorParams.DormandPrince45],
    ids=lambda method: method._name,
)


@METHODS
def test_rays_beyond_the_convergence_radius_warn(method):
    """A Glaser lens's series converges within |z - ia|, a at its centre."""
    (message,) = caught(trace_ray(1.5 * A, method=method))
    assert "1.5 times the radius" in message and "RoundFieldLens" in message
    assert caught(trace_ray(0.5 * A, method=method)) == []
    assert caught(trace_ray(1.5 * A, paraxial=True, method=method)) == []  # linear in r: no series


@METHODS
def test_the_radius_is_measured_from_the_field_s_own_axis(method):
    assert len(caught(trace_ray(0.0, shift=(1.2 * A, 0.0), method=method))) == 1
    assert caught(trace_ray(1.2 * A, shift=(1.2 * A, 0.0), method=method)) == []


def test_radii_of_the_analytic_fields():
    for lens in (
        RoundFieldLens.glaser(B0=0.05, a=A, z=2 * A),
        RoundFieldLens.schiske(k=0.5, a=A, voltage=1e3, z=2 * A),
    ):
        z = torch.tensor([2 * A, 5 * A], dtype=get_default_dtype())
        expected = torch.tensor([A, math.hypot(3 * A, A)], dtype=get_default_dtype())
        assert torch.allclose(lens.convergence_radius(z), expected)


# --- adaptive steps: rays that are given up, and a loop that always ends ---

WIDE = 4e-3  # the half-width of a lens that diverging rays enter far outside its radius
PASSES = 0.1 * WIDE  # the height of a ray that comes through
DIVERGES, DIVERGES_LATER = 12.5 * WIDE, 6 * WIDE  # and of rays that no step is short enough for


def wide_lens(**settings):
    return RoundFieldLens.glaser(B0=0.05, a=WIDE, z=0.0, **settings)


def parallel(heights, z, alive=None):
    state = torch.zeros(len(heights), 5, dtype=get_default_dtype())
    state[:, 0] = torch.tensor(heights)
    rays = Rays.from_state(state, z=z, voltage=1e4)
    return rays if alive is None else rays.replace(alive=torch.tensor(alive))


def adaptive_trace(heights, *components, z=(-3 * WIDE, 2 * WIDE), alive=None, **settings):
    """A recorded trace of parallel rays, by default through ``wide_lens``."""
    system = OpticalSystem.from_components(*(components or [wide_lens()]))
    integrator = IntegratorParams.DormandPrince45(adaptive=True, **{"rtol": 1e-8, **settings})
    solver = ODESolver.nonparaxial(3, integrator)
    return solver.trace(system, parallel(heights, z[0], alive), z_end=z[1], record=True)


def given_up(messages):
    return [m for m in messages if "given up" in m]


@pytest.mark.float64
def test_one_warning_covers_all_rays_given_up_in_a_field():
    """Only those that count: not one that an aperture stopped, nor one that was lost before."""
    heights = [PASSES, DIVERGES, DIVERGES_LATER, DIVERGES, math.nan]
    traces = []
    messages = caught(
        lambda: traces.append(adaptive_trace(heights, alive=[True, True, True, False, True]))
    )
    (message,) = given_up(messages)
    assert "2 rays" in message
    gone = traces[0].trajectory.state.isnan().any(-1)
    assert gone[-1].tolist() == [False, True, True, True, True]
    assert gone[0].tolist() == [False, False, False, False, True]
    assert bool((gone[1:] | ~gone[:-1]).all())  # once given up, NaN from there on
    # the last z where each of the two is known are the ones that the message names
    z = [traces[0].trajectory.z[~gone[:, ray]][-1] for ray in (1, 2)]
    assert z[0] < z[1]
    assert f"z = {float(z[0]):.6g} m" in message and f"{float(z[1]):.6g} m" in message
    after = traces[0].trajectory.z[traces[0].trajectory.z >= z[1]]
    assert float(after[1] - after[0]) == pytest.approx(1e-4)  # dz, not the last tiny step


@pytest.mark.float64
@pytest.mark.parametrize("checkpoint", [False, True, 5])
@pytest.mark.parametrize(
    "other, alive", [(DIVERGES, True), (DIVERGES, False), (math.nan, True)], ids=str
)
def test_a_lost_ray_leaves_the_gradient_of_the_others(other, alive, checkpoint):
    """Its NaN must not get into the backward pass, where zero times NaN would spoil the gradient
    of every parameter that the rays share: here the field strength, and the z of a plane inside
    the field. The part of the field behind the plane is entered with the ray lost already."""

    def gradients(heights, alive):
        lens, plane = wide_lens(), Plane(z=WIDE, name="inside").learn("z")
        lens.field.B0.requires_grad_(True)
        settings = {"rtol": 1e-6, "checkpoint": checkpoint}
        trace = adaptive_trace(heights, lens, plane, alive=alive, **settings)
        x = trace["inside"].x[0] + trace.final.x[0]
        return torch.stack(torch.autograd.grad(x, [lens.field.B0, plane.z]))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        beside, alone = gradients([PASSES, other], [True, alive]), gradients([PASSES], [True])
    # other steps, so another error, but both are within about rtol = 1e-6
    torch.testing.assert_close(beside, alone, rtol=1e-4, atol=0)


@pytest.mark.float64
def test_a_checkpointed_trace_gives_up_the_same_rays_at_the_same_steps():
    """It finds the steps first and repeats the trace on them, with NaN in the same places."""
    results = []
    for checkpoint in (False, 5):
        lens = wide_lens()
        lens.field.B0.requires_grad_(True)
        with warnings.catch_warnings(record=True) as found:
            warnings.simplefilter("always")
            trace = adaptive_trace(
                [PASSES, DIVERGES, DIVERGES_LATER], lens, rtol=1e-5, checkpoint=checkpoint
            )
        (grad,) = torch.autograd.grad(trace.final.x[0], lens.field.B0)
        messages = [str(w.message) for w in found]
        results.append((trace.trajectory.z, trace.trajectory.state, grad, messages))
    (z, state, grad, messages), (z_again, state_again, grad_again, messages_again) = results
    assert messages == messages_again and len(given_up(messages)) == 1
    # to rounding: each segment evaluates its own first stage; near a singularity that rounding
    # grows, so the rays that diverge are compared by where they end only
    torch.testing.assert_close(z_again, z, rtol=0, atol=1e-15)
    torch.testing.assert_close(state_again[:, 0], state[:, 0], rtol=1e-10, atol=1e-16)
    assert torch.equal(state_again.isnan(), state.isnan())
    torch.testing.assert_close(grad_again, grad, rtol=1e-10, atol=0)


TINY = 1e-14  # m; about ten times the smallest step at |z| = 1 m


@pytest.mark.float64
@pytest.mark.parametrize(
    "settings",
    [
        {"heights": [math.nan, math.inf]},
        {"alive": [False, False]},
        {"heights": [0.0, 0.0], "atol": 0.0},  # no error, and none allowed
        {"rtol": 0.0, "atol": 0.0},
        {"dz": 1e-30},
        {"dz": 1.0},
        {"dz": math.inf, "dz_max": math.inf},
        {"offset": 1.0, "z": (1.0, 1.0 + 40 * TINY), "dz_max": 1e-30},
        {"offset": 1.0, "z": (1.0, 1.0 + TINY / 10), "dz": 1e-30},
    ],
    ids=str,
)
def test_the_adaptive_loop_ends_without_giving_up_a_ray(settings):
    """For rays that don't count, and for steps below the smallest one that z can resolve or
    above the longest one."""
    settings = {"heights": [PASSES, -PASSES], **settings}
    heights = settings.pop("heights")
    lens = RoundFieldLens.glaser(B0=0.05, a=WIDE, z=settings.pop("offset", 0.0))
    traces = []
    messages = caught(lambda: traces.append(adaptive_trace(heights, lens, **settings)))
    assert given_up(messages) == []
    (trace,) = traces
    assert trace.final.z == settings.get("z", (None, 2 * WIDE))[1]
    assert len(trace.trajectory.z) < 1000
    lost = [not math.isfinite(h) for h in heights]
    assert trace.final.x.isnan().tolist() == lost


@pytest.mark.float64
def test_a_tiny_dz_still_gets_past_a_ray_that_is_given_up():
    """The loop starts again with ``dz`` there. Taken as it is, this one would be lost in the
    rounding of z, and the loop would not move."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trace = adaptive_trace([PASSES, DIVERGES], dz=1e-30)
    assert trace.final.x.isnan().tolist() == [False, True]


def test_a_field_without_a_value_gives_up_every_ray_there():
    """Not even the finite values that stand in for lost rays get through it."""
    lens = RoundFieldLens.from_axial_analytical(
        lambda z: 0.05 * torch.exp(-((z / WIDE) ** 2)) * torch.where(z > 0, math.nan, 1.0),
        "magnetic",
        z=0.0,
        half_extent=3 * WIDE,
    )
    traces = []
    (message,) = caught(lambda: traces.append(adaptive_trace([PASSES, 0.0], lens)))
    assert "2 rays" in message
    assert bool(traces[0].final.x.isnan().all())


@pytest.mark.float64
@pytest.mark.parametrize("steps", [0.3, 1, 1 + 1e-13, 1.2, 3, 3 + 1e-13, 3.001, 3.999])
def test_adaptive_steps_end_on_the_end_without_a_tiny_one_before_it(steps):
    """For a span of ``steps`` times the longest step, which this loose tolerance always asks
    for. A last step much shorter than the others would cost as much as a full one."""
    dz_max, z0 = 1e-4, 0.3 * WIDE
    z1 = z0 + steps * dz_max
    trace = adaptive_trace([PASSES], z=(z0, z1), dz=1.0, dz_max=dz_max, rtol=1e-2)
    z = trace.trajectory.z
    taken = z.diff()
    assert z[-1] == torch.tensor(z1, dtype=z.dtype)
    assert len(taken) == max(1, math.ceil(steps - 1e-12))
    assert float(taken.max()) <= dz_max * (1 + 1e-9)
    assert float(taken.min()) > 0.499 * min(1, steps) * dz_max


def test_the_longest_step_follows_the_whole_extent_of_the_shortest_field():
    """Also in a span that is a piece of it. A field may be as narrow in a piece as elsewhere,
    but a piece alone says nothing about that."""
    lens, wider = wide_lens(extent=10), wide_lens(extent=20)
    z1 = 2 * WIDE  # 1/10 of the shorter field, so 5 of its fiftieths
    trace = adaptive_trace([PASSES], lens, wider, z=(0.0, z1), dz=1.0, rtol=1e-2, atol=1.0)
    steps = trace.trajectory.z.diff()
    torch.testing.assert_close(steps, torch.full_like(steps, z1 / 5), rtol=1e-4, atol=0)
    assert len(steps) == 5


def in_field_probe(taper):
    """A parallel beam focused by a Glaser lens; the probe lies inside its field. A hard cut at
    40a puts a skew term into the rays, which turns the "standard" rotation."""
    v, a = 200e3, 1e-3
    b0 = math.sqrt(4 * float(relativistic_potential(v)) * 0.08) / (ETA * a)
    f, z_focus = 8.4529e-3, 8.3916e-3  # the collimator, and the focus behind the lens centre
    zc = f + 5e-3 + 40 * a
    system = OpticalSystem.from_components(
        ThinLens.from_focal_length(f, z=f),
        RoundFieldLens.glaser(B0=b0, a=a, z=zc, extent=40.0, taper=taper),
        Plane(z=zc + z_focus, name="probe"),
    )
    rays = Rays.from_cone(semiangle=4e-3, n_azimuthal=8, n_shells=3, z=0.0, voltage=v)
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=a / 25))
    return RayTracer.from_models(system, rays, solver=solver)


def test_a_standard_rotation_far_from_the_larmor_angle_warns():
    tracer = in_field_probe(taper=0.0)
    trace = tracer.trace()
    fits = {}

    def fit(rotation):
        fits[rotation] = tracer.fit_aberrations(
            AberrationBasis.axial(5), plane="probe", rotation=rotation, trace=trace
        )

    (message,) = caught(lambda: fit("standard"))
    assert "degrees from the Larmor angle at plane 'probe'" in message
    assert caught(lambda: fit("larmor")) == []
    # the warning is right: the Larmor frame gives the C30 of the smooth lens (~165 mm)
    assert float(fits["larmor"]["C30"]) > 10 * float(fits["standard"]["C30"])
    tapered = in_field_probe(taper=0.4)
    assert caught(lambda: tapered.fit_aberrations(plane="probe")) == []


def stopping_aperture():
    disk = Rays.from_disk(semiangle=2e-3, num_rays=1000, z=-32e-3, voltage=200e3)
    aperture = Aperture(radius=10e-6, z=-25e-3, edge_width=2e-6, name="aperture")
    aperture.learn("radius")
    system = OpticalSystem.from_components(aperture, Plane(z=-24e-3, name="after"))
    return aperture, RayTracer.from_models(system, disk)


QUARTER = Transmission(target=0.25, plane="after", at_least=False)


def test_an_optimizer_step_to_nan_is_undone_and_explained():
    """LBFGS's first step is lr = 1 long in metres, a hundred thousand aperture radii here."""
    aperture, tracer = stopping_aperture()
    start = aperture.radius.detach().clone()
    with pytest.raises(FloatingPointError, match=r"aperture.radius = 1e-05.*lr=1e-06"):
        tracer.optimize(QUARTER, num_iters=5)
    assert torch.equal(aperture.radius.detach(), start)  # back where the failed step began


@pytest.mark.float64
def test_the_suggested_learning_rate_converges():
    aperture, tracer = stopping_aperture()
    tracer.optimize(QUARTER, num_iters=10, optimizer_params=OptimizerParams.LBFGS(lr=1e-6))
    # a quarter of the current: a hard edge at 7 um, this soft edge at sqrt(7^2 - 1^2) um
    assert float(aperture.radius.detach()) == pytest.approx(math.sqrt(48) * 1e-6, rel=1e-3)

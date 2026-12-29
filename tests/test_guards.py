"""Guards: rays beyond the convergence radius of the off-axis expansion, an image rotation
fitted far from the Larmor angle, and an optimizer step to non-finite values."""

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

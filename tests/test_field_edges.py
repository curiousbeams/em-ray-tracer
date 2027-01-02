"""Field components end smoothly, and the Larmor angle is the integral of their summed field."""

import math

import pytest
import torch

from em_ray_tracer import (
    FieldLens,
    MultipoleFieldLens,
    ODESolver,
    OpticalSystem,
    Plane,
    Rays,
    RoundFieldLens,
)
from em_ray_tracer.constants import ETA, get_default_dtype, relativistic_potential
from em_ray_tracer.fields.taper import SMOOTHNESS, smoothstep
from em_ray_tracer.solvers.params import IntegratorParams

pytestmark = pytest.mark.float64  # closed-form windows, autograd derivatives to rel 1e-8

VOLTAGE = 1e4
GLASER = dict(B0=0.05, a=4e-3)
RK4 = IntegratorParams.RK4(dz=10e-6)


# --- the window ---


def test_window_is_a_smooth_step():
    t = torch.tensor([-0.5, 0.0, 0.5, 1.0, 1.5], dtype=get_default_dtype())
    torch.testing.assert_close(
        smoothstep(0, t), torch.tensor([0, 0, 0.5, 1, 1], dtype=get_default_dtype())
    )
    ends = torch.tensor([0.0, 1.0], dtype=get_default_dtype())
    for m in range(1, SMOOTHNESS + 1):
        assert smoothstep(m, ends).abs().max() == 0, m


def test_window_derivatives_match_autograd_everywhere():
    # includes t = 1/2, where the two halves of S meet
    t = torch.linspace(0.0, 1.0, 41, dtype=get_default_dtype(), requires_grad=True)
    expected = smoothstep(0, t)
    for m in range(1, 9):
        (expected,) = torch.autograd.grad(expected.sum(), t, create_graph=True)
        scale = float(expected.detach().abs().max())
        torch.testing.assert_close(smoothstep(m, t), expected, rtol=1e-9, atol=1e-9 * scale)


@pytest.mark.parametrize("n", range(1, 8))
def test_tapered_derivatives_match_autograd(n):
    lens = RoundFieldLens.glaser(**GLASER, z=0.01)
    z = torch.linspace(
        0.01 + 0.02, 0.01 + 0.0399, 23, dtype=get_default_dtype(), requires_grad=True
    )
    expected = lens.axial_derivative(0, z)["magnetic"]
    for _ in range(n):
        (expected,) = torch.autograd.grad(expected.sum(), z, create_graph=True)
    got = lens.axial_derivative(n, z)["magnetic"]
    scale = float(expected.detach().abs().max())
    torch.testing.assert_close(got, expected, rtol=1e-8, atol=1e-8 * scale)


def test_profile_is_untouched_in_the_core_and_zero_at_the_extent():
    lens = RoundFieldLens.glaser(**GLASER, z=0.0)
    core = (1 - lens.taper) * lens.field.half_extent
    z = torch.linspace(-core, core, 101, dtype=get_default_dtype())
    torch.testing.assert_close(
        lens.axial_derivative(0, z)["magnetic"],
        lens.field.derivative(0, z)["magnetic"],
        rtol=0,
        atol=0,
    )
    ends = torch.tensor([lens.z_start, lens.z_end], dtype=get_default_dtype())
    assert lens.axial_derivative(0, ends)["magnetic"].abs().max() == 0


@pytest.mark.parametrize("n", [0, 1, 2])
def test_a_hard_cut_has_no_field_outside_its_extent(n):
    """With taper=0 the profile stops at the extent; it does not continue beyond it."""
    lens = RoundFieldLens.glaser(**GLASER, z=0.0, taper=0.0)
    half = float(lens.field.half_extent)
    z = torch.tensor([-1.5 * half, -half, 0.3 * half, half, 1.5 * half], dtype=get_default_dtype())
    got = lens.axial_derivative(n, z)["magnetic"]
    raw = lens.field.derivative(n, z)["magnetic"]
    torch.testing.assert_close(got[1:4], raw[1:4], rtol=0, atol=0)
    assert got[0] == 0 and got[4] == 0


def uniform_quadrupole(k2, half, z):
    """Hard-edged, with x'' = -k2 x and y'' = k2 y for paraxial rays of ``VOLTAGE``."""
    strength = -k2 * math.sqrt(relativistic_potential(VOLTAGE)) / (2 * ETA)
    return MultipoleFieldLens.from_axial_analytical(
        {2: (lambda z: 0.0 * z, lambda z: strength + 0.0 * z)},
        "magnetic",
        z=z,
        half_extent=half,
        taper=0.0,
    )


def uniform_round(half, z):
    return RoundFieldLens.from_axial_analytical(
        lambda z: 0.05 + 0.0 * z, "magnetic", z=z, half_extent=half, taper=0.0
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_a_hard_cut_has_its_field_at_both_ends_wherever_the_lens_is(dtype):
    """Seen from the lens, its own ``z_start`` and ``z_end`` can round to outside the extent."""
    for z in torch.linspace(0.0, 0.5, 51).tolist():
        for half in (0.02, 0.04):
            lens = uniform_round(half, z).to(dtype)
            ends = torch.stack([lens.z_start, lens.z_end])
            assert bool((lens.axial_derivative(0, ends)["magnetic"] != 0).all()), (z, half)
            lens = uniform_quadrupole(400.0, half, z).to(dtype)
            skew = lens.axial_derivative(2, 0, ends)["magnetic"][1]
            assert bool((skew != 0).all()), (z, half)


@pytest.mark.parametrize("z, half", [(0.1, 0.04), (0.25, 0.04), (0.1, 0.02)])
@pytest.mark.parametrize("integrator", [IntegratorParams.RK4, IntegratorParams.DormandPrince45])
def test_rays_through_a_hard_edged_quadrupole_match_the_closed_form(integrator, z, half):
    """At these positions the end, the start and both ends of the field, seen from the lens, round
    to outside it. Without field there, the first or last step would put the slopes off by 0.2%
    or more."""
    k, height, length = 10.0, 1e-6, 2 * half  # so low that the paraxial solution holds
    lens = uniform_quadrupole(k**2, half, z)
    rays = Rays.from_state([[height, 0.0, height, 0.0]], z=z - 2 * half, voltage=VOLTAGE)
    solver = ODESolver.nonparaxial(1, integrator(dz=length / 39.5))  # 40 steps
    with torch.no_grad():
        out = solver.trace(OpticalSystem.from_components(lens), rays, z_end=lens.z_end).final
    cos, sin = math.cos(k * length), math.sin(k * length)
    cosh, sinh = math.cosh(k * length), math.sinh(k * length)
    want = torch.tensor([cos, -k * sin, cosh, k * sinh], dtype=get_default_dtype())
    torch.testing.assert_close(out.state[0, :4] / height, want, rtol=1e-6, atol=0)


# --- why: a cut-off field gives rays a spurious rotation ---


@pytest.mark.parametrize("order", [None, 3])
@pytest.mark.parametrize("taper, meridional", [(0.4, True), (0.0, False)])
def test_rays_from_the_axis_leave_a_lens_without_angular_momentum(taper, meridional, order):
    """A ray from a point on the axis has no angular momentum about it, so once it is back in
    field-free space, x y' - y x' = 0. A field cut off at 1% of its peak breaks that."""
    lens = RoundFieldLens.glaser(**GLASER, z=0.0, taper=taper)
    system = OpticalSystem.from_components(lens, Plane(z=0.06, name="out"))
    rays = Rays.from_state(
        torch.tensor([[0, 1e-3, 0, 0]], dtype=get_default_dtype()), z=-0.06, voltage=VOLTAGE
    )
    solver = ODESolver.paraxial(RK4) if order is None else ODESolver.nonparaxial(order, RK4)
    with torch.no_grad():
        out = solver.trace(system, rays).planes["out"]
    skew = float(
        (out.x * out.yp - out.y * out.xp).abs()
        / (torch.hypot(out.x, out.y) * torch.hypot(out.xp, out.yp))
    )
    if meridional:
        assert skew < 1e-10
    else:
        assert skew > 1e-3


# --- the Larmor angle ---


def test_larmor_angle_matches_the_closed_form():
    lens = RoundFieldLens.glaser(**GLASER, z=0.0, taper=0.0)
    s = ETA / math.sqrt(relativistic_potential(VOLTAGE))
    a, b0 = GLASER["a"], GLASER["B0"]
    expected = s * b0 * a / 2 * (math.atan(10) - math.atan(-10))
    theta = OpticalSystem.from_components(lens).larmor_angle(lens.z_start, lens.z_end, VOLTAGE)
    assert float(theta) == pytest.approx(expected, rel=1e-12)


def test_larmor_angle_ignores_thin_elements_and_is_not_wrapped():
    """Thin elements inside and between fields split the spans but add no rotation; a strong
    lens turns the image past pi, and the angle keeps it."""
    lenses = [RoundFieldLens.glaser(B0=0.4, a=4e-3, z=z) for z in (0.0, 0.05)]
    bare = OpticalSystem.from_components(*lenses)
    planes = [Plane(z=z, name=f"P{i}") for i, z in enumerate((-0.01, 0.0, 0.02, 0.025, 0.051))]
    busy = OpticalSystem.from_components(*lenses, *planes)
    theta = bare.larmor_angle(-0.04, 0.09, VOLTAGE)
    assert float(theta) > math.pi
    # equal up to the quadrature error of splitting the spans differently
    torch.testing.assert_close(busy.larmor_angle(-0.04, 0.09, VOLTAGE), theta, rtol=1e-9, atol=0)


def glaser_map(z=0.0):
    """A Glaser lens sampled near its axis from its own order-7 expansion, as a 3D map."""
    from em_ray_tracer.fields.laplace_axial import LaplaceExpansion
    from em_ray_tracer.system import FieldSpan

    lens = RoundFieldLens.glaser(**GLASER, z=z, extent=40)
    a, dtype = GLASER["a"], get_default_dtype()
    axes = [torch.linspace(-a / 2, a / 2, 9, dtype=dtype)] * 2
    axes.append(torch.linspace(-20 * a, 20 * a, 321, dtype=dtype))
    x, y = (c.flatten() for c in torch.meshgrid(*axes[:2], indexing="ij"))
    expansion = LaplaceExpansion(FieldSpan.of(lens), order=7)
    with torch.no_grad():  # one z at a time, as the expansion takes them
        B = torch.stack([expansion.evaluate(x, y, zi + z)[1] for zi in axes[2]], dim=1)
    origin = tuple(float(c[0]) for c in axes)
    spacing = tuple(float(c[1] - c[0]) for c in axes)
    return lens, FieldLens.from_3D_samples(None, B.reshape(9, 9, -1, 3), origin, spacing, z=z)


def test_larmor_angle_of_a_3d_map_is_that_of_its_field_and_turns_a_traced_ray():
    lens, mapped = glaser_map()
    system = OpticalSystem.from_components(mapped, Plane(z=0.09, name="out"))
    z0, z1 = float(mapped.z_start), float(mapped.z_end)
    assert system.has_magnetic_field(z0, z1)
    theta = system.larmor_angle(z0, z1, VOLTAGE)
    exact = OpticalSystem.from_components(lens).larmor_angle(z0, z1, VOLTAGE)
    torch.testing.assert_close(theta, exact, rtol=1e-6, atol=0)  # the spline through samples
    ray = Rays.from_state(
        torch.tensor([[0, 1e-6, 0, 0]], dtype=get_default_dtype()), z=z0, voltage=VOLTAGE
    )
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=2e-4))
    out = solver.trace(system, ray, z_end=z1).final
    # a ray from the axis stays in a plane that turns by the Larmor angle, also inside a field
    # (where the slope does not point along it), modulo the crossings
    azimuth = math.atan2(float(out.y[0]), float(out.x[0]))
    difference = (azimuth - float(theta) + math.pi / 2) % math.pi - math.pi / 2
    assert abs(difference) < 1e-6


def test_larmor_angle_of_a_multipole_lens_is_that_of_its_round_part():
    b0, a = GLASER["B0"], GLASER["a"]
    potential = lambda z: b0 * a * torch.atan(z / a)  # noqa: E731, B = +grad: B_z = b0 / (1 + z²/a²)
    multipole = MultipoleFieldLens.from_axial_analytical(
        {0: potential}, "magnetic", z=0.0, half_extent=10 * a
    )
    round_ = RoundFieldLens.glaser(**GLASER, z=0.0, extent=10)
    z0, z1 = float(round_.z_start), float(round_.z_end)
    as_multipole = OpticalSystem.from_components(multipole)
    assert as_multipole.has_magnetic_field(z0, z1)
    torch.testing.assert_close(
        as_multipole.larmor_angle(z0, z1, VOLTAGE),
        OpticalSystem.from_components(round_).larmor_angle(z0, z1, VOLTAGE),
        rtol=1e-12,
        atol=0,
    )


def test_larmor_angle_is_the_image_rotation_of_a_traced_ray():
    lenses = [RoundFieldLens.glaser(B0=0.4, a=4e-3, z=z) for z in (0.0, 0.05)]
    system = OpticalSystem.from_components(*lenses, Plane(z=0.09, name="out"))
    ray = Rays.from_state(
        torch.tensor([[0, 1e-5, 0, 0]], dtype=get_default_dtype()), z=-0.04, voltage=VOLTAGE
    )
    out = ODESolver.paraxial(RK4).trace(system, ray).planes["out"]
    # zero angular momentum: the slope's azimuth is the Larmor angle, modulo the crossings (pi)
    azimuth = math.atan2(float(out.yp[0]), float(out.xp[0]))
    theta = float(system.larmor_angle(-0.04, 0.09, VOLTAGE))
    difference = (azimuth - theta + math.pi / 2) % math.pi - math.pi / 2
    assert abs(difference) < 1e-8

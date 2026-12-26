"""Small fixes: sampled fields, field-lens maps, image planes inside fields, chief-ray cones,
the Larmor rotation of electrostatic systems, fit uncertainties, and the version."""

import math
import warnings

import pytest
import torch

import em_ray_tracer
from em_ray_tracer import (
    AberrationBasis,
    MultipoleFieldLens,
    ODESolver,
    OpticalSystem,
    Plane,
    Rays,
    RayTracer,
    RoundFieldLens,
)
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.solvers.params import IntegratorParams

MM, V = 1e-3, 10e3


def test_version():
    assert isinstance(em_ray_tracer.__version__, str) and em_ray_tracer.__version__


def test_all_negative_profile_passes_the_grounded_check():
    z = torch.linspace(-0.02, 0.02, 401, dtype=get_default_dtype())
    profile = -100.0 * torch.exp(-((z / 3e-3) ** 2))
    RoundFieldLens.from_axial_samples(z, profile, kind_set="electrostatic", z=0.05)
    with pytest.raises(ValueError, match="go to 0"):
        RoundFieldLens.from_axial_samples(z, profile - 10.0, kind_set="electrostatic", z=0.05)


def test_from_axial_samples_passes_spline_options_on():
    z = torch.linspace(-0.02, 0.02, 401, dtype=get_default_dtype())
    profile = 0.05 * torch.exp(-((z / 3e-3) ** 2))
    lens = RoundFieldLens.from_axial_samples(
        z, profile, kind_set="magnetic", z=0.05, B_kwargs={"window_size": 20, "lam": 1e-3}
    )
    assert lens.field.B_kwargs == {"window_size": 20, "lam": 1e-3}


def test_higher_order_map_of_a_multipole_field_lens_is_finite_by_default():
    a2 = lambda z: 2e-2 * torch.exp(-((z / 3e-3) ** 2))  # noqa: E731
    lens = MultipoleFieldLens.from_axial_analytical({2: a2}, "magnetic", z=0.05, half_extent=15e-3)
    m = lens.transfer_map(order=3, voltage=V)
    assert torch.isfinite(m.matrix).all()
    first = lens.transfer_map(order=1, voltage=V, r_interest=1e-6)
    torch.testing.assert_close(m.linear, first.linear, rtol=1e-4, atol=1e-9)


@pytest.mark.float64
@pytest.mark.parametrize("B0", [0.12, 0.2])
def test_gaussian_image_inside_the_field(B0):
    """A strong lens images the object inside its own field: the plane where the traced axial
    ray crosses the axis, not the asymptotes' crossing."""
    lens = RoundFieldLens.glaser(B0=B0, a=4 * MM, z=50 * MM)
    system = OpticalSystem.from_components(lens)
    z_image, M = system.gaussian_image(0.0, voltage=V)
    assert float(z_image) < float(lens.z_end)
    end = OpticalSystem.from_components(
        RoundFieldLens.glaser(B0=B0, a=4 * MM, z=50 * MM), Plane(z=float(z_image), name="image")
    )
    rays = Rays.from_state(
        torch.tensor([[0.0, 1e-3, 0, 0], [1e-6, 0, 0, 0]], dtype=get_default_dtype()), voltage=V
    )
    with torch.no_grad():
        out = ODESolver.paraxial(IntegratorParams.RK4(dz=1e-6)).trace(end, rays).planes["image"]
    assert abs(complex(out.w[0])) < 1e-3 * 1e-6  # the axial ray crosses here
    assert abs(complex(out.w[1]) / 1e-6 - complex(M)) < 1e-6


def test_gaussian_image_inside_the_field_is_differentiable():
    lens = RoundFieldLens.glaser(B0=0.12, a=4 * MM, z=50 * MM)
    lens.field.B0.requires_grad_(True) if isinstance(lens.field.B0, torch.Tensor) else None
    params = [p for p in lens.parameters() if p.requires_grad]
    if not params:
        pytest.skip("the Glaser field has no learnable parameter here")
    z_image, _ = OpticalSystem.from_components(lens).gaussian_image(0.0, voltage=V)
    (grad,) = torch.autograd.grad(z_image, params[:1])
    assert torch.isfinite(grad).all() and float(grad.abs().sum()) > 0


def test_object_point_cones_aimed_at_a_stop():
    points = torch.tensor([[1e-5, 0.0], [0.0, -2e-5]], dtype=get_default_dtype())
    rays = Rays.from_object_points(points, 1e-3, n_azimuthal=8, n_shells=2, z=0.01, stop_z=0.06)
    chief = rays.slope.reshape(2, -1).mean(-1)
    torch.testing.assert_close(chief, torch.complex(-points[:, 0], -points[:, 1]) / 0.05)


@pytest.mark.float64
def test_larmor_rotation_of_an_electrostatic_system_is_zero_and_silent():
    lens = RoundFieldLens.schiske(k=0.8, a=5 * MM, voltage=V, z=50 * MM)
    z_image, _ = OpticalSystem.from_components(lens).gaussian_image(0.0, voltage=V)
    system = OpticalSystem.from_components(
        RoundFieldLens.schiske(k=0.8, a=5 * MM, voltage=V, z=50 * MM),
        Plane(z=float(z_image), name="image"),
    )
    rays = Rays.from_object_points(
        torch.tensor([[0.0, 0.0], [2e-5, 0.0], [0.0, 2e-5]], dtype=get_default_dtype()),
        1e-3,
        voltage=V,
    )
    tracer = RayTracer.from_models(system, rays, solver=ODESolver.nonparaxial(3))
    trace = tracer.trace()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        larmor = tracer.fit_aberrations(AberrationBasis.round_lens(3), "image", trace, "larmor")
    standard = tracer.fit_aberrations(AberrationBasis.round_lens(3), "image", trace, "standard")
    assert abs(float(larmor.rotation) - math.pi) < 1e-12  # the inverted real image
    torch.testing.assert_close(larmor["C30"], standard["C30"], rtol=1e-6, atol=0)


@pytest.mark.float64
def test_uncertainties_flag_resolved_terms_and_survive_rescaling():
    """Fitted to third order, fifth-order spherical aberration leaks into C30 and C10, which
    then look significant; with C50 in the basis the leak, and the spurious C10, go away."""
    lens = RoundFieldLens.glaser(B0=0.05, a=4 * MM, z=50 * MM)
    z_image, M = OpticalSystem.from_components(lens).gaussian_image(0.0, voltage=V)
    system = OpticalSystem.from_components(
        RoundFieldLens.glaser(B0=0.05, a=4 * MM, z=50 * MM), Plane(z=float(z_image), name="image")
    )
    tracer = RayTracer.from_models(
        system, Rays.from_cone(5e-3, 16, 4, voltage=V), solver=ODESolver.nonparaxial(5)
    )
    trace = tracer.trace()
    third = tracer.fit_aberrations(AberrationBasis.axial(3), "image", trace, "larmor")
    fifth = tracer.fit_aberrations(AberrationBasis.axial(5), "image", trace, "larmor")
    assert {"C10", "C30"} <= set(third.significant())
    assert {"C30", "C50"} <= set(fifth.significant()) and "C10" not in fifth.significant()
    assert "C12" not in third.significant() and "C23" not in fifth.significant()
    assert float(fifth.residual_rms) < float(third.residual_rms)
    image_side = third.rescaled(slope_scale=1 / abs(complex(M)))
    ratio = image_side.uncertainty["C30"] / third.uncertainty["C30"]
    torch.testing.assert_close(ratio, image_side["C30"] / third["C30"])


@pytest.mark.float64
def test_fit_about_the_axis_keeps_a_round_lens_round():
    """Fitted about the mean of an off-centre set of object points, a round lens shows
    non-round terms; about the axis, every term the symmetry forbids is unresolved."""
    lens = RoundFieldLens.glaser(B0=0.05, a=4 * MM, z=50 * MM)
    z_image, _ = OpticalSystem.from_components(lens).gaussian_image(0.0, voltage=V)
    system = OpticalSystem.from_components(
        RoundFieldLens.glaser(B0=0.05, a=4 * MM, z=50 * MM), Plane(z=float(z_image), name="image")
    )
    k = torch.arange(25, dtype=get_default_dtype())
    radius, angle = 50e-6 * torch.sqrt((k + 0.5) / 25), k * math.pi * (3 - math.sqrt(5))
    points = torch.stack([radius * torch.cos(angle), radius * torch.sin(angle)], dim=-1)
    rays = Rays.from_object_points(points, 1e-3, n_azimuthal=16, n_shells=3, voltage=V)
    tracer = RayTracer.from_models(
        system, rays, solver=ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=1e-5))
    )
    trace = tracer.trace()
    basis = AberrationBasis.full(3)
    about_mean = tracer.fit_aberrations(basis, "image", trace, "larmor")
    about_axis = tracer.fit_aberrations(basis, "image", trace, "larmor", reference=(0j, 0j))
    allowed = {"o01w00", "o01w10", "o11w00", "o22w00", "o12w10", "o02w20", "o11w11", "o01w21"}
    assert set(about_mean.significant()) - allowed  # spurious terms about the mean
    assert set(about_axis.significant()) <= allowed


# --- maps of small lenses take enough steps --------------------------------------------------


@pytest.mark.float64
def test_gaussian_image_scales_with_the_lens():
    """Scaling a magnetic lens by s with B0 / s scales every ray by s, and so its image. The maps
    behind gaussian_image used to take the default 0.1 mm step, which crosses a lens a fraction
    of a millimeter long in a handful of steps."""

    def image(s):
        lens = RoundFieldLens.glaser(B0=0.05 / s, a=4 * MM * s, z=0.0)
        z, m = OpticalSystem.from_components(lens).gaussian_image(-50 * MM * s, voltage=V)
        return float(z) / s, complex(m)

    (z_big, m_big), (z_small, m_small) = image(1.0), image(1e-2)
    assert z_small == pytest.approx(z_big, rel=1e-9)
    assert m_small == pytest.approx(m_big, rel=1e-9)


@pytest.mark.float64
def test_multipole_lens_map_scales_with_the_lens():
    def focal_length(s):
        lens = MultipoleFieldLens.from_axial_analytical(
            {0: lambda z: _einzel(z / s)}, "electrostatic", z=0.0, half_extent=20 * MM * s
        )
        return float(abs(OpticalSystem.from_components(lens).focal_length(voltage=V))) / s

    # below 1 cm the principal rays shrink with the field, so the small lenses agree exactly;
    # their maps sample the third-order terms at 1e-4 of the field length, which moves the focus
    # by parts in 10^6 (it was 10^-3 at s = 0.01 with 1 um rays)
    assert focal_length(1e-2) == pytest.approx(focal_length(1e-1), rel=1e-9)
    assert focal_length(1e-2) == pytest.approx(focal_length(1.0), rel=1e-5)


# --- planes and apertures inside multipole and 3D fields -------------------------------------


def _einzel(z):
    return -5e3 * torch.exp(-((z / (4 * MM)) ** 2))


def _quadrupole(z):
    return 2e6 * torch.exp(-((z / (3 * MM)) ** 2))  # V/m^2


def _rays():
    state = torch.tensor([[1e-3, 0, 0, 0], [0, 2e-3, 5e-4, 0]], dtype=get_default_dtype())
    return Rays.from_state(state, z=0.0, voltage=V)


def test_plane_inside_a_multipole_lens():
    """A plane in the middle of a MultipoleFieldLens splits it into two pieces. The rays at the
    plane and at the end are those of the same profile as a RoundFieldLens, which could always
    be split."""
    from em_ray_tracer.system import Element, FieldPiece

    kw = dict(z=50 * MM, half_extent=20 * MM)
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=2e-5))

    def trace(lens):
        system = OpticalSystem.from_components(
            lens, Plane(z=50 * MM, name="mid"), Plane(z=100 * MM, name="out")
        )
        with torch.no_grad():
            t = solver.trace(system, _rays())
        return system, t.planes["mid"].state, t.planes["out"].state

    system, *multi = trace(
        MultipoleFieldLens.from_axial_analytical({0: _einzel}, "electrostatic", **kw)
    )
    _, *round_ = trace(RoundFieldLens.from_axial_analytical(_einzel, "electrostatic", **kw))
    for m, r in zip(multi, round_):
        torch.testing.assert_close(m, r, rtol=1e-12, atol=1e-15)
    kinds = [
        type(s) for s in system.segments(0.0) if getattr(s, "z0", 0) is not getattr(s, "z1", 1)
    ]
    assert FieldPiece in kinds and Element in kinds
    # a span may also start inside it
    assert isinstance(system.segments(40 * MM)[0], FieldPiece)


@pytest.mark.float64
@pytest.mark.parametrize("solver", ["ode", "transfer_matrix"])
def test_a_misaligned_multipole_lens_crossed_in_pieces_is_crossed_whole(solver):
    from em_ray_tracer import TransferMatrixSolver

    lens = MultipoleFieldLens.from_axial_analytical(
        {0: _einzel, 2: _quadrupole},
        "electrostatic",
        z=50 * MM,
        half_extent=20 * MM,
        shift=(1e-4, -5e-5),
        tilt=(2e-3, 1e-3),
    )
    if solver == "ode":
        solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=1e-5))
    else:
        # each piece is linearized on its own, which composes to the whole only as the
        # principal rays shrink: the mismatch goes as r_interest^2
        solver = TransferMatrixSolver(r_interest=4e-8)
    rays = Rays.from_state(_rays().state * 1e-3, z=0.0, voltage=V)  # small: the maps are linear

    def final(*planes):
        system = OpticalSystem.from_components(lens, *planes, Plane(z=100 * MM, name="out"))
        with torch.no_grad():
            return solver.trace(system, rays).planes["out"].state

    whole = final()
    pieces = final(Plane(z=45 * MM, name="a"), Plane(z=58 * MM, name="b"))
    torch.testing.assert_close(pieces, whole, rtol=1e-8, atol=1e-14)


def test_a_multipole_lens_cannot_overlap_another_field():
    multi = MultipoleFieldLens.from_axial_analytical(
        {0: _einzel}, "electrostatic", z=50 * MM, half_extent=20 * MM
    )
    for other in (
        RoundFieldLens.glaser(B0=0.05, a=4 * MM, z=60 * MM),
        MultipoleFieldLens.from_axial_analytical(
            {2: _quadrupole}, "magnetic", z=75 * MM, half_extent=10 * MM
        ),
    ):
        with pytest.raises(ValueError, match="can't be superposed"):
            OpticalSystem.from_components(multi, other).segments(0.0)

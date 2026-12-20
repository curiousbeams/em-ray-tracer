"""Aberration basis and differentiable fit."""

import math

import pytest
import torch

from em_ray_tracer import (
    AberrationBasis,
    AberrationCoefficients,
    AberrationTarget,
    Deflector,
    OpticalSystem,
    Plane,
    Quadrupole,
    Rays,
    RayTracer,
    ThinLens,
)
from em_ray_tracer.components.field_lenses import RoundFieldLens
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.solvers.base import SolverBase, SolverParams

pytestmark = pytest.mark.float64  # exact round trips at rel 1e-8 to 1e-12

CONE = dict(semiangle=1e-2, n_azimuthal=16, n_shells=8)


def randn2(gen: torch.Generator) -> torch.Tensor:
    """Two normal draws from a CPU generator, so every device sees the same numbers."""
    draw = torch.randn(2, generator=gen, dtype=get_default_dtype(), device="cpu")
    return draw.to(torch.get_default_device())


def fit_at(system, rays, basis=None, plane="detector"):
    return RayTracer.from_models(system, rays).fit_aberrations(
        basis, plane=plane, rotation="standard"
    )


def test_defocus_fits_as_C10():
    dz = 0.37
    system = OpticalSystem.from_components(Plane(z=dz, name="detector"))
    coefs = fit_at(system, Rays.from_cone(**CONE))
    assert coefs["C10"].item() == pytest.approx(dz, rel=1e-12)
    for name, value in coefs.values.items():
        if name != "C10":
            assert value.abs().item() < 5e-12 , name
    assert coefs.residual_rms.item() < 1e-15


def angle_diff(a, b, period):
    return (a - b + period / 2) % period - period / 2


def test_quadrupole_fits_as_C12():
    # source at 0, quadrupole P at L, detector at L + D: w = (L + D) omega - P L D conj(omega)
    P, L, D = 0.2, 0.5, 1.5
    system = OpticalSystem.from_components(
        Quadrupole(power=P, z=L), Plane(z=L + D, name="detector")
    )
    coefs = fit_at(system, Rays.from_cone(**CONE))
    assert coefs["C10"].item() == pytest.approx(L + D, rel=1e-12)
    assert coefs.magnitude("C12").item() == pytest.approx(P * L * D, rel=1e-12)
    assert abs(angle_diff(coefs.angle("C12").item(), math.pi / 2, math.pi)) < 1e-12
    polar = coefs.to_polar()
    assert set(polar) >= {"C10", "C12", "phi12", "C21", "phi21", "C30", "C32", "phi34"}


def test_deflection_goes_to_shift_not_C10():
    alpha, dz = 3e-3, 0.4
    system = OpticalSystem.from_components(
        Deflector((alpha, 0.0), z=0.1), Plane(z=dz, name="detector")
    )
    coefs = fit_at(system, Rays.from_cone(**CONE))
    assert coefs["C10"].item() == pytest.approx(dz, rel=1e-12)
    assert coefs["shift"].item() == pytest.approx(complex(alpha * (dz - 0.1)), rel=1e-12)


def test_C10_is_differentiable_in_the_plane_position():
    detector = Plane(z=0.37, name="detector").learn("z")
    system = OpticalSystem.from_components(ThinLens(power=1.0, z=0.2), detector)
    fit_at(system, Rays.from_cone(**CONE))["C10"].backward()
    # a further drift dz adds dz * M[x', x'] = dz * (1 - 0.2 P) to C10
    assert detector.z.grad.item() == pytest.approx(0.8, rel=1e-10)


def test_optimize_detector_onto_the_focus():
    # object at 0, f = 1 at z = 2: the image is at 4
    detector = Plane(z=3.5, name="detector").learn("z")
    system = OpticalSystem.from_components(ThinLens.from_focal_length(1.0, z=2.0), detector)
    tracer = RayTracer.from_models(system, Rays.from_cone(**CONE), verbose=False)
    tracer.optimize(AberrationTarget("C10", 0.0, plane="detector"), num_iters=5)
    assert detector.z.item() == pytest.approx(4.0, abs=1e-9)


def test_round_lens_fit_at_the_gaussian_image():
    system = OpticalSystem.from_components(ThinLens.from_focal_length(2.0, z=3.0))
    points = torch.tensor([[0.0, 0.0], [1e-4, 0.0], [0.0, 2e-4], [-1e-4, -1e-4]])
    rays = Rays.from_object_points(points, **CONE)
    z_image, magnification = system.gaussian_image(0.0)
    system.add(Plane(z=z_image.item(), name="detector"))
    basis = AberrationBasis.round_lens(order=3)
    coefs = fit_at(system, rays, basis)
    # the image is inverted: the pi sits in the removed rotation, the fitted term is |M|
    full = coefs["magnification"] * torch.exp(1j * coefs.rotation)
    assert full.item() == pytest.approx(magnification.item(), rel=1e-10)

    # Coefficients carry units (m / m^3 for distortion), so compare each term's contribution
    # to the ray positions, not its raw value, against the 1e-4 m field of view.
    omega = rays.slope - rays.slope.mean()
    w = rays.w - rays.w.mean()
    for name in ["C10", "C30", "coma", "field_astigmatism", "field_curvature", "distortion"]:
        term = basis[name]
        size = max(col.abs().max() for col in term.columns(omega, w))
        assert (coefs[name].abs() * size).item() < 1e-15, name


@pytest.mark.parametrize("seed", [0, 1])
def test_synthetic_axial_coefficients_roundtrip(seed):
    """The basis and fit recover arbitrary third-order coefficients exactly."""
    gen = torch.Generator().manual_seed(seed)
    basis = AberrationBasis.axial(order=3)
    rays = Rays.from_cone(**CONE)
    omega = rays.slope
    truth = {}
    w_out = torch.zeros_like(omega)
    for term in basis:
        re, im = randn2(gen)
        value = re if term.is_real else torch.complex(re, im)
        truth[term.name] = value
        cols = term.columns(omega, torch.zeros_like(omega))
        w_out = w_out + re * cols[0] + (im * cols[1] if not term.is_real else 0)
    coefs = AberrationCoefficients.fit(basis, omega, torch.zeros_like(omega), w_out, rotation=0)
    for name, value in truth.items():
        torch.testing.assert_close(coefs[name], value, rtol=1e-8, atol=1e-10)


def test_polar_convention():
    # chi = 1/4 C30 |omega|^4 -> dw = C30 |omega|^2 omega
    # chi = 1/2 C12 alpha^2 cos(2 (phi - phi12)) -> dw = C12 e^{2i phi12} conj(omega)
    C30, C12, phi12 = 1.2, 0.03, 0.4
    omega = Rays.from_cone(**CONE).slope
    w_out = (
        C30 * omega.abs() ** 2 * omega
        + C12 * complex(math.cos(2 * phi12), math.sin(2 * phi12)) * omega.conj()
    )
    coefs = AberrationCoefficients.fit(
        AberrationBasis.axial(3), omega, torch.zeros_like(omega), w_out
    )
    polar = coefs.to_polar()
    assert polar["C30"] == pytest.approx(C30, rel=1e-8)
    assert polar["C12"] == pytest.approx(C12, rel=1e-8)
    assert polar["phi12"] == pytest.approx(phi12, rel=1e-8)


@pytest.mark.parametrize("inverted", [False, True])
def test_inverted_image_keeps_the_sign_of_c30(inverted):
    """At a real inverted image the slopes map as omega_out = e^{i theta} D omega with D < 0.
    The fit removes that pi with the rotation, so a lens with positive Cs (referred to the
    image-side slopes D omega) fits C30 = Cs |D|^3 > 0 either way."""
    theta, cs = 0.7, 2.0
    D = (-1.0 if inverted else 1.0) / 0.5
    rot = complex(math.cos(theta), math.sin(theta))
    rays = Rays.from_cone(**CONE)
    omega = rays.slope
    omega_out = rot * D * omega
    w_out = rot * cs * omega_out.abs() ** 2 * (D * omega)  # Cs |omega_i|^2 omega_i, rotated
    state = torch.stack([w_out.real, omega_out.real, w_out.imag, omega_out.imag], dim=-1)
    coefs = AberrationCoefficients.from_rays(
        AberrationBasis.axial(3), rays, Rays.from_state(state)
    )
    assert coefs["C30"].item() == pytest.approx(cs * abs(D) ** 3, rel=1e-8)
    expected = theta + (math.pi if inverted else 0.0)
    assert abs(angle_diff(coefs.rotation.item(), expected, 2 * math.pi)) < 1e-10


def field_points(r: float, n: int) -> torch.Tensor:
    """The axis and two rings of ``n`` points (radii r/2 and r), closed under negation and
    conjugation so the bundle is centred and mirror symmetric."""
    rings = [
        (rad * math.cos(2 * math.pi * k / n + off), rad * math.sin(2 * math.pi * k / n + off))
        for rad, off in ((r / 2, 0.0), (r, math.pi / n))
        for k in range(n)
    ]
    return torch.tensor([(0.0, 0.0), *rings], dtype=torch.float64)


def synthetic_field_rays(basis, isotropic, inverted, theta=0.7, seed=0, n=4):
    """Rays at a plane built from known coefficients of ``basis``, each term contributing about
    1 um, then rotated by ``theta`` and inverted if asked. The output slopes follow a paraxial
    map with angular magnification 2 (-2 when inverted). Returns (rays_in, rays_out, truth)."""
    gen = torch.Generator().manual_seed(seed)
    rays = Rays.from_object_points(field_points(1e-4, n), **CONE)
    omega, w = rays.slope, rays.w
    truth, dw = {}, torch.zeros_like(omega)
    for term in basis:
        cols = term.columns(omega, w)
        size = float(max(col.abs().max() for col in cols))
        re, im = (randn2(gen) * 1e-6 / size).unbind()
        if term.name == "magnification":
            re = re.abs()  # an upright image; the inversion is applied below
        if isotropic or term.is_real:
            im = torch.zeros_like(im)
        truth[term.name] = re if term.is_real else torch.complex(re, im)
        dw = dw + re * cols[0] + (im * cols[1] if not term.is_real else 0)
    rot = complex(math.cos(theta), math.sin(theta)) * (-1.0 if inverted else 1.0)
    w_out, omega_out = rot * dw, rot * (2.0 * omega + 0.3 * w)
    state = torch.stack([w_out.real, omega_out.real, w_out.imag, omega_out.imag], dim=-1)
    return rays, Rays.from_state(state), truth


@pytest.mark.parametrize("inverted", [False, True])
@pytest.mark.parametrize("basis", ["round_lens", "full"])
def test_field_coefficients_roundtrip_with_explicit_rotation(basis, inverted):
    """Off-axis terms, isotropic and anisotropic, come back exactly once the full rotation
    (inversion included) is removed."""
    basis = getattr(AberrationBasis, basis)(order=3)
    rays_in, rays_out, truth = synthetic_field_rays(basis, isotropic=False, inverted=inverted, n=8)
    rotation = torch.tensor(0.7 + (math.pi if inverted else 0.0), dtype=torch.float64)
    coefs = AberrationCoefficients.from_rays(basis, rays_in, rays_out, rotation=rotation)
    for name, value in truth.items():
        torch.testing.assert_close(coefs[name], value, rtol=1e-8, atol=1e-6 * 1e-8)


@pytest.mark.parametrize("inverted", [False, True])
def test_field_coefficients_roundtrip_with_fitted_rotation(inverted):
    """With rotation="standard" the fit finds the rotation from the rays (modulo pi) and the
    inversion from their slopes, so isotropic field terms come back with their own signs."""
    basis = AberrationBasis.round_lens(order=3)
    rays_in, rays_out, truth = synthetic_field_rays(basis, isotropic=True, inverted=inverted)
    coefs = AberrationCoefficients.from_rays(basis, rays_in, rays_out)
    expected = 0.7 + (math.pi if inverted else 0.0)
    assert abs(angle_diff(coefs.rotation.item(), expected, 2 * math.pi)) < 1e-10
    for name, value in truth.items():
        torch.testing.assert_close(coefs[name], value, rtol=1e-8, atol=1e-6 * 1e-8)


def test_rescaled_refers_to_image_side_slopes():
    omega = Rays.from_cone(**CONE).slope
    w_out = 2.0 * omega.abs() ** 2 * omega
    coefs = AberrationCoefficients.fit(
        AberrationBasis.axial(3), omega, torch.zeros_like(omega), w_out
    )
    # with omega' = m omega, dw = (2 / m^3) |omega'|^2 omega'
    assert coefs.rescaled(slope_scale=2.0)["C30"].item() == pytest.approx(0.25, rel=1e-8)


def test_meridional_fan_cannot_see_y_astigmatism():
    system = OpticalSystem.from_components(Plane(z=1.0, name="detector"))
    with pytest.raises(ValueError, match="C12"):
        fit_at(system, Rays.from_fan(1e-2, 11), AberrationBasis.axial(order=1))


def test_full_basis_has_no_conjugate_duplicates():
    basis = AberrationBasis.full(order=3)
    keys = {t.powers for t in basis}
    for a, b, c, d in keys:
        if (b, a, d, c) != (a, b, c, d):
            assert (b, a, d, c) not in keys


def test_aberation_glaser_third():
    GLASER = {"B0": 1, "a": 1e-3, "z": 10e-3}
    glaser = RoundFieldLens.glaser(**GLASER)
    system = OpticalSystem.from_components(glaser)

    solver_3th = SolverBase.from_params(params=SolverParams.NonParaxial(expansion_order=3))
    solver_5th = SolverBase.from_params(params=SolverParams.NonParaxial(expansion_order=5))
    solver_7th = SolverBase.from_params(params=SolverParams.NonParaxial(expansion_order=7))
    rays = Rays.from_cone(**CONE, voltage=1e4)

    coeff_3th = RayTracer.from_models(system=system, rays=rays, solver=solver_3th).fit_aberrations(
        basis=AberrationBasis.axial(order=7)
    )
    coeff_5th = RayTracer.from_models(system=system, rays=rays, solver=solver_5th).fit_aberrations(
        basis=AberrationBasis.axial(order=7)
    )
    coeff_7th = RayTracer.from_models(system=system, rays=rays, solver=solver_7th).fit_aberrations(
        basis=AberrationBasis.axial(order=7)
    )

    torch.testing.assert_close(coeff_5th["C30"], coeff_3th["C30"], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(coeff_7th["C30"], coeff_3th["C30"], rtol=1e-5, atol=1e-5)
    # 5th leaks alpha^2 and 7 leakes alpha^4 from 3th order if not allowed in fitting basis

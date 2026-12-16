"""Off-axis (field) aberrations of a round magnetic lens, fitted with the round_lens basis.

A Glaser lens images a small field of object points onto a real, inverted image (M = -1.64).
Two checks of the fit, with the rotation taken from the Larmor angle and the inversion from
the rays (``rotation="larmor"``):

- the third-order coefficients, isotropic and anisotropic, against the fourth-order eikonal of
  ``tests/test_utilities/glaser_reference.py``, chi = -|M| S4;
- reversing the field, which mirrors the lens and conjugates every coefficient.
"""

import math

import pytest
import torch

from em_ray_tracer import (
    AberrationBasis,
    AberrationCoefficients,
    ODESolver,
    OpticalSystem,
    Plane,
    Rays,
    RayTracer,
    RoundFieldLens,
)
from em_ray_tracer.solvers.params import IntegratorParams
from tests.test_utilities.glaser_reference import round_lens_deviation, round_lens_eikonal

pytestmark = pytest.mark.float64  # the reference eikonal integrates at rtol 1e-12

VOLTAGE = 1e4
B0, A, ZC = 0.05, 4e-3, 0.05  # object plane at z = 0, real image at about 132 mm
BASIS = AberrationBasis.round_lens(order=3)
THIRD = ("C30", "coma", "field_astigmatism", "field_curvature", "distortion")


def bundle(scale: float) -> Rays:
    """Cones from the axis and two rings of object points (radii 25 and 50 um at scale 1),
    closed under negation and conjugation, so the bundle is centred and mirror symmetric."""
    r = 5e-5 * scale
    s = r / math.sqrt(2)
    points = [(0, 0), (r / 2, 0), (0, r / 2), (-r / 2, 0), (0, -r / 2)]
    points += [(s, s), (-s, s), (-s, -s), (s, -s)]
    return Rays.from_object_points(
        torch.tensor(points, dtype=torch.float64),
        semiangle=1e-3 * scale,
        n_azimuthal=16,
        n_shells=3,
        voltage=VOLTAGE,
    )


def fit_traced(b0: float, z_img: float, scale: float) -> AberrationCoefficients:
    system = OpticalSystem.from_components(
        RoundFieldLens.glaser(B0=b0, a=A, z=ZC), Plane(z=z_img, name="image")
    )
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=1e-5))
    tracer = RayTracer.from_models(system, bundle(scale), solver=solver, verbose=False)
    with torch.no_grad():
        return tracer.fit_aberrations(BASIS, plane="image", rotation="larmor")


@pytest.fixture(scope="module")
def eikonal() -> dict:
    """The eikonal of the same tapered profile the package traces."""
    lens = RoundFieldLens.glaser(B0=B0, a=A, z=ZC)

    def profile(n):
        def f(z):
            with torch.no_grad():
                return float(lens.axial_derivative(n, z)["magnetic"])

        return f

    return round_lens_eikonal(profile(0), profile(2), VOLTAGE, 0.0, 1.0)


@pytest.fixture(scope="module")
def traced(eikonal) -> dict[float, AberrationCoefficients]:
    return {scale: fit_traced(B0, eikonal["z_img"], scale) for scale in (1.0, 0.5)}


def test_the_image_is_real_and_inverted(eikonal):
    assert eikonal["M"] < -1  # so the fit has to remove the inversion


def test_third_order_field_aberrations_match_the_eikonal(eikonal, traced):
    """The fits at two scales differ by the fifth-order terms leaking into the third-order
    basis, which go as the square of the scale; Richardson extrapolation removes them."""
    rays = bundle(1.0)
    w, omega = rays.w.cpu().numpy(), rays.slope.cpu().numpy()
    w_out = abs(eikonal["M"]) * w + round_lens_deviation(eikonal, w, omega)
    theory = AberrationCoefficients.fit(
        BASIS, rays.slope, rays.w, torch.as_tensor(w_out), rotation=0.0
    )
    assert abs(theory["coma"].imag) > 0.02 * abs(theory["coma"])  # anisotropic parts matter
    assert abs(theory["distortion"].imag) > 0.02 * abs(theory["distortion"])
    for name in THIRD:
        extrapolated = (4 * traced[0.5][name] - traced[1.0][name]) / 3
        torch.testing.assert_close(extrapolated, theory[name], rtol=1e-7, atol=0, msg=name)


def test_reversing_the_field_conjugates_the_coefficients(eikonal, traced):
    """B0 -> -B0 is the mirror image y -> -y of the lens. With a mirror-symmetric bundle the
    fit returns the conjugate of every coefficient: the isotropic parts stay and the
    anisotropic ones change sign."""
    plus = traced[1.0]
    minus = fit_traced(-B0, eikonal["z_img"], 1.0)
    for name in ("magnification", *THIRD):
        torch.testing.assert_close(minus[name], plus[name].conj(), rtol=1e-9, atol=0, msg=name)

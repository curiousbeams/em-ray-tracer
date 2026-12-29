"""Cs and Cc of electrostatic, magnetic and mixed round lenses: the relativistic aberration
integrals of ``em_ray_tracer.theory`` against a direct change of the potential, against each other
along a traced ray, and against the tracer's fitted C30 and chromatic defocus."""

import math

import numpy as np
import pytest
import torch

from em_ray_tracer import (
    AberrationBasis,
    ODESolver,
    OpticalSystem,
    Plane,
    Rays,
    RayTracer,
    RoundFieldLens,
)
from em_ray_tracer.constants import ETA, REST_ENERGY_EV, relativistic_potential
from em_ray_tracer.solvers.params import IntegratorParams
from em_ray_tracer.theory import (
    GlaserProfile,
    SchiskeProfile,
    aberration_integrals,
    round_lens_integrals,
)

pytestmark = pytest.mark.float64

A, Z_OBJ = 1e-3, -20e-3
EPS = 1 / (2 * REST_ENERGY_EV)

# beam voltage and lenses; in "mixed" the object sits inside the electrostatic field (6.7a of 20a)
LENSES = {
    "electrostatic": (
        1e5,
        lambda: [RoundFieldLens.schiske(k=0.9, a=A, voltage=1e5, z=0.0, extent=20.0)],
    ),
    "mixed": (
        3e4,
        lambda: [
            RoundFieldLens.glaser(B0=0.5, a=A, z=0.0, extent=20.0),
            RoundFieldLens.schiske(k=0.7, a=1.5 * A, voltage=3e4, z=0.0, extent=20.0),
        ],
    ),
}


def profiles(lenses) -> dict:
    """The tapered profiles that the tracer integrates, as the theory's field and potential."""
    out = {"field": None, "potential": None}
    for lens in lenses:
        (kind,) = lens.field.derivative(0, torch.zeros(1))

        def profile(n, z, lens=lens, kind=kind):
            with torch.no_grad():
                at = torch.as_tensor(z, dtype=torch.float64)
                return lens.axial_derivative(n, at)[kind]

        out["field" if kind == "magnetic" else "potential"] = profile
    return out


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_schiske_profile_derivatives_match_finite_differences(n):
    profile, z, h = SchiskeProfile(0.8, 2 * A, 1e4, zc=3 * A), 3.7 * A, 1e-7
    central = (profile(n - 1, z + h) - profile(n - 1, z - h)) / (2 * h)
    assert float(profile(n, z)) == pytest.approx(float(central), rel=1e-6)
    lens = RoundFieldLens.schiske(
        k=0.8, a=2 * A, voltage=1e4, z=3 * A
    )  # untapered near its centre
    traced = lens.axial_derivative(n, torch.tensor([z], dtype=torch.float64))["electrostatic"]
    assert float(profile(n, z)) == pytest.approx(float(traced[0]), rel=1e-12)


def test_cc_is_the_change_of_the_image_with_the_potential():
    """Independently of the tracer: shift the kinetic potential everywhere by +-D, solve the
    paraxial equation with scipy, and compare the axial ray at the image with -M Cc d."""
    from scipy.integrate import solve_ivp

    voltage = 3e4
    field = GlaserProfile(0.5, A)
    potential = SchiskeProfile(0.7, 1.5 * A, voltage)  # not cut: the object is inside it
    theory = round_lens_integrals(voltage, Z_OBJ, 0.4, field=field, potential=potential)

    def at_image(shift):
        def rhs(z, y):
            phi = voltage + shift + float(potential(0, z))
            hat, gamma = phi * (1 + EPS * phi), 1 + 2 * EPS * phi
            k = (gamma * float(potential(2, z)) + ETA**2 * float(field(0, z)) ** 2) / (4 * hat)
            return [y[1], -gamma * float(potential(1, z)) / (2 * hat) * y[1] - k * y[0]]

        sol = solve_ivp(
            rhs, (Z_OBJ, theory["z_img"]), [0.0, 1.0], method="DOP853", rtol=1e-12, atol=1e-20
        )
        return sol.y[0, -1]

    shift = 3.0  # V
    phi_o = voltage + float(potential(0, Z_OBJ))
    d = (1 + 2 * EPS * phi_o) * shift / relativistic_potential(phi_o)
    cc = -(at_image(shift) - at_image(-shift)) / 2 / (theory["M"] * d)
    assert cc == pytest.approx(theory["Cc_object"], rel=1e-7)
    assert theory["kappa"] == pytest.approx(d / shift * voltage, rel=1e-12)


def test_integrals_along_a_traced_ray_match_the_ode():
    voltage, make = LENSES["mixed"]
    lenses = make()
    reference = round_lens_integrals(voltage, Z_OBJ, 0.4, **profiles(lenses))
    end = Plane(z=2 * reference["z_img"], name="end")  # past the image: the crossing is found
    system = OpticalSystem.from_components(*lenses, end)
    rays = Rays.from_state(torch.tensor([[0.0, 1e-3, 0.0, 0.0, 0.0]]), z=Z_OBJ, voltage=voltage)
    solver = ODESolver.paraxial(IntegratorParams.RK4(dz=A / 100))
    with torch.no_grad():
        trajectory = (
            RayTracer.from_models(system, rays, solver=solver).trace(record=True).trajectory
        )
    # x + iy in the laboratory: the field rotates the ray
    state = trajectory.state[:, 0].cpu().numpy()
    w, wp = state[:, 0] + 1j * state[:, 2], state[:, 1] + 1j * state[:, 3]
    traced = aberration_integrals(trajectory.z.cpu().numpy(), w, wp, voltage, **profiles(lenses))
    for key in ("Cs_object", "Cc_object", "Cs_image", "Cc_image", "M", "z_img", "kappa"):
        assert traced[key] == pytest.approx(reference[key], rel=1e-7), key


@pytest.mark.parametrize("case", list(LENSES))
def test_fitted_c30_and_chromatic_defocus_match_the_integrals(case):
    """The fit refers C30 to the object-side slope at the image, so C30 = |M| Cs, and the
    chromatic defocus per energy deviation is -|M| kappa Cc."""
    voltage, make = LENSES[case]
    lenses = make()
    theory = round_lens_integrals(voltage, Z_OBJ, 0.4, **profiles(lenses))
    system = OpticalSystem.from_components(*lenses, Plane(z=theory["z_img"], name="image"))
    cone = Rays.from_cone(1e-4, 16, 3, voltage=voltage, z=Z_OBJ)
    state = cone.state.repeat(3, 1)
    state[:, 4] = torch.tensor([-1e-5, 0.0, 1e-5]).repeat_interleave(cone.num_rays)
    solver = ODESolver.nonparaxial(5, IntegratorParams.RK4(dz=A / 50))
    tracer = RayTracer.from_models(
        system, Rays.from_state(state, z=Z_OBJ, voltage=voltage), solver=solver
    )
    with torch.no_grad():
        fit = tracer.fit_aberrations(
            AberrationBasis.axial(5, chromatic=1), plane="image", rotation="larmor"
        )
    m = abs(theory["M"])
    assert float(fit["C30"]) == pytest.approx(m * theory["Cs_object"], rel=1e-6)
    expected = -m * theory["kappa"] * theory["Cc_object"]
    assert float(fit["C10_d1"]) == pytest.approx(expected, rel=1e-6)


def test_aberration_integrals_need_a_ray_from_the_axis_to_an_image():
    field = GlaserProfile(0.5, A)
    z = np.linspace(-10 * A, 10 * A, 201)
    with pytest.raises(ValueError, match="start on the axis"):
        aberration_integrals(z, 1e-6 + 0 * z, 0 * z + 1.0, 1e4, field=field)
    with pytest.raises(ValueError, match="does not cross the axis"):
        aberration_integrals(z, z + 10 * A, 0 * z + 1.0, 1e4, field=field)
    with pytest.raises(ValueError, match="field, the electrostatic potential"):
        aberration_integrals(z, z, z, 1e4)
    assert math.isfinite(
        round_lens_integrals(1e4, Z_OBJ, 1.0, field=GlaserProfile(1.0, A))["Cc_object"]
    )

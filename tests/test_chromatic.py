"""Energy deviation in the ray equations, chromatic fit terms, and thin-lens Cs and Cc."""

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
    ThinLens,
    TransferMatrixSolver,
)
from em_ray_tracer.constants import get_default_cdtype, get_default_dtype
from em_ray_tracer.solvers.params import IntegratorParams

MM, V = 1e-3, 10e3
GLASER = lambda: RoundFieldLens.glaser(B0=0.05, a=4 * MM, z=50 * MM)  # noqa: E731
SCHISKE = lambda: RoundFieldLens.schiske(k=0.8, a=5 * MM, voltage=V, z=50 * MM)  # noqa: E731


@pytest.mark.float64
@pytest.mark.parametrize("lens", [GLASER, SCHISKE], ids=["magnetic", "electrostatic"])
@pytest.mark.parametrize("paraxial", [True, False], ids=["paraxial", "nonparaxial"])
def test_delta_traces_like_the_beam_voltage_scaled_by_one_plus_delta(lens, paraxial):
    integrator = IntegratorParams.RK4(dz=1e-4)  # same steps in all three traces: exact at any dz
    solver = ODESolver.paraxial(integrator) if paraxial else ODESolver.nonparaxial(3, integrator)
    system = OpticalSystem.from_components(lens(), Plane(z=0.13, name="image"))
    delta = 1e-3
    state = torch.tensor([[1e-5, 1e-3, -2e-5, 5e-4, delta]], dtype=get_default_dtype())
    plain = state.clone()
    plain[0, 4] = 0.0

    def land(st, voltage):
        rays = Rays.from_state(st, voltage=voltage)
        return RayTracer.from_models(system, rays, solver=solver).trace().planes["image"].state

    with torch.no_grad():
        chromatic, scaled, reference = land(state, V), land(plain, V * (1 + delta)), land(plain, V)
    torch.testing.assert_close(chromatic[:, :4], scaled[:, :4], rtol=0, atol=1e-15)
    assert (chromatic[:, :4] - reference[:, :4]).abs().max() > 1e-7


@pytest.mark.float64
def test_chromatic_defocus_fit_matches_the_change_of_focus_with_voltage():
    z_image, _ = OpticalSystem.from_components(GLASER()).gaussian_image(0.0, voltage=V)
    system = OpticalSystem.from_components(GLASER(), Plane(z=float(z_image), name="image"))
    # the fit and the change of focus with voltage share the discretization, so dz can be coarse
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=1e-4))
    cone = Rays.from_cone(1e-3, 16, 3, voltage=V)
    state = cone.state.repeat(3, 1)
    state[:, 4] = torch.tensor([-1e-4, 0.0, 1e-4]).repeat_interleave(cone.num_rays)
    tracer = RayTracer.from_models(system, Rays.from_state(state, voltage=V), solver=solver)
    with torch.no_grad():
        fit = tracer.fit_aberrations(
            AberrationBasis.axial(3, chromatic=1), plane="image", rotation="larmor"
        )
    defocus = []
    for d in (-1e-4, 1e-4):
        rays = Rays.from_cone(1e-3, 16, 3, voltage=V * (1 + d))
        with torch.no_grad():
            c = RayTracer.from_models(system, rays, solver=solver).fit_aberrations(
                AberrationBasis.axial(3), plane="image", rotation="larmor"
            )
        defocus.append(float(c["C10"]))
    slope = (defocus[1] - defocus[0]) / 2e-4
    assert float(fit["C10_d1"]) < 0  # a faster electron focuses past the plane
    assert abs(float(fit["C10_d1"]) - slope) < 1e-6 * abs(slope)
    assert "C10_d1" in fit.significant() and "C12" not in fit.significant()
    assert "C10_d1" in fit.to_polar()


def test_chromatic_basis_needs_the_energies():
    basis = AberrationBasis.round_lens(3, chromatic=2)
    assert "C10_d1" in basis.names and "C10_d2" in basis.names
    assert basis["C30_d1"].order == 4 and basis["distortion"].order == 3
    omega = torch.zeros(3, dtype=get_default_cdtype())
    with pytest.raises(ValueError, match="delta"):
        basis.design_matrix(omega, omega)


@pytest.mark.float64  # C30 to 1e-6 of itself
@pytest.mark.parametrize("magnification", [-1.0, -2.0])
@pytest.mark.parametrize("ode", [False, True], ids=["transfer-matrix", "ode"])
def test_thin_lens_cs_gives_the_textbook_c30(magnification, ode):
    f, cs, M = 10e-3, 1e-3, magnification
    u, v = f * (1 - 1 / M), f * (1 - M)
    system = OpticalSystem.from_components(
        ThinLens.from_focal_length(f, z=u, cs=cs), Plane(z=u + v, name="image")
    )
    solver = ODESolver.nonparaxial(3) if ode else TransferMatrixSolver(order=3)
    rays = Rays.from_cone(5e-3, 16, 4, voltage=V)
    c = RayTracer.from_models(system, rays, solver=solver).fit_aberrations(
        AberrationBasis.axial(3), plane="image"
    )
    expected = cs * (1 + abs(M)) ** 4 / abs(M) ** 3
    assert abs(float(c["C30"]) - expected) < 1e-6 * expected


def test_thin_lens_cc_moves_the_focus_downstream():
    f, cc, delta = 10e-3, 2e-3, 1e-4
    system = OpticalSystem.from_components(
        ThinLens.from_focal_length(f, z=0.0, cc=cc), Plane(z=f, name="bfp")
    )
    state = torch.tensor([[1e-6, 0, 0, 0, delta]], dtype=get_default_dtype())
    out = RayTracer.from_models(system, Rays.from_state(state, voltage=1e3)).trace()
    x, xp = out.planes["bfp"].state[0, :2]
    assert abs(float(-x / xp) / delta - cc) < 1e-3 * cc


@pytest.mark.float64  # map and action agree to 1e-12
def test_thin_lens_map_agrees_with_its_action():
    lens = ThinLens(80.0, z=0.0, rotation=0.3, cs=2e-3, cc=1e-3)
    state = torch.tensor(
        [[1e-4, 2e-3, -3e-4, 1e-3, 2e-4], [-2e-4, 0, 1e-4, -1e-3, -1e-4]],
        dtype=get_default_dtype(),
    )
    rays = Rays.from_state(state)
    by_map = lens.transfer_map(order=3).apply(state)
    torch.testing.assert_close(by_map, lens.apply(rays).state, rtol=1e-12, atol=1e-18)
    assert lens.transfer_map(order=1).order == 1

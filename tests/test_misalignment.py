"""Shifted and tilted components trace alike under every solver."""

import pytest
import torch

from em_ray_tracer import (
    MultipoleFieldLens,
    ODESolver,
    OpticalSystem,
    Plane,
    Rays,
    RayTracer,
    RoundFieldLens,
    TransferMatrixSolver,
)
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.solvers.params import IntegratorParams

MM, V = 1e-3, 10e3
STATE = [[0.0, 0, 0, 0], [0, 1e-6, 0, 0], [1e-6, 0, 0, 0], [0, 0, 2e-6, -1e-6]]


def _land(solver, z_plane=0.13221, **misalignment):
    lens = RoundFieldLens.glaser(B0=0.05, a=4 * MM, z=50 * MM, **misalignment)
    system = OpticalSystem.from_components(lens, Plane(z=z_plane, name="image"))
    rays = Rays.from_state(torch.tensor(STATE, dtype=get_default_dtype()), voltage=V)
    with torch.no_grad():
        return RayTracer.from_models(system, rays, solver=solver).trace().planes["image"].w


@pytest.mark.float64
@pytest.mark.parametrize(
    "misalignment",
    [
        {"shift": (10e-6, 0.0)},
        {"tilt": (1e-3, 0.0)},
        {"shift": (10e-6, -5e-6), "tilt": (1e-3, 2e-3)},
    ],
)
def test_ode_solvers_see_a_misaligned_field_lens(misalignment):
    """The paraxial ODE agrees with the conjugated transfer map; the non-paraxial one differs
    only by the aberrations of rays that pass the lens off its axis."""
    reference = _land(TransferMatrixSolver(), **misalignment)
    aligned = _land(TransferMatrixSolver())
    paraxial = _land(ODESolver.paraxial(IntegratorParams.RK4(dz=2e-5)), **misalignment)
    nonparaxial = _land(ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=2e-5)), **misalignment)
    assert (reference - aligned).abs().max() > 1e-6  # the misalignment matters
    torch.testing.assert_close(paraxial, reference, rtol=0, atol=1e-12)
    torch.testing.assert_close(nonparaxial, reference, rtol=0, atol=1e-8)


@pytest.mark.float64  # the image to 1e-6 of the shift
def test_shifted_lens_moves_the_image_of_the_axis_by_one_minus_m():
    """A lens shifted by s images the axial object point at (1 - M) s (complex M)."""
    shift = 10e-6
    system = OpticalSystem.from_components(RoundFieldLens.glaser(B0=0.05, a=4 * MM, z=50 * MM))
    z_image, M = system.gaussian_image(0.0, voltage=V)
    solver = ODESolver.paraxial(IntegratorParams.RK4(dz=1e-5))
    landed = _land(solver, z_plane=float(z_image), shift=(shift, 0.0))[0]
    torch.testing.assert_close(landed, (1 - M) * shift, rtol=1e-6, atol=0)


def test_shifted_multipole_field_lens_matches_shifted_rays():
    """A quadrupole field shifted by s acts on a ray at w as the aligned one on w - s."""
    a2 = lambda z: 2e-2 * torch.exp(-((z / 3e-3) ** 2))  # noqa: E731
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=2e-5))

    def land(state, **kw):
        lens = MultipoleFieldLens.from_axial_analytical(
            {2: a2}, "magnetic", z=0.05, half_extent=15e-3, **kw
        )
        system = OpticalSystem.from_components(lens, Plane(z=0.1, name="out"))
        rays = Rays.from_state(torch.tensor(state, dtype=get_default_dtype()), voltage=V)
        with torch.no_grad():
            return solver.trace(system, rays).planes["out"].state

    shifted = land([[1e-4, 0, 0, 0]], shift=(3e-5, 0.0))
    moved = land([[1e-4 - 3e-5, 0, 0, 0]])
    # ten roundings of a 1e-4 m position, and 1e-15 in float64
    atol = max(1e-15, 1e-3 * torch.finfo(get_default_dtype()).eps)
    torch.testing.assert_close(shifted[:, 0] - 3e-5, moved[:, 0], rtol=0, atol=atol)
    torch.testing.assert_close(shifted[:, 1], moved[:, 1], rtol=0, atol=atol)


def test_thin_multipole_kicks_about_its_own_axis():
    from em_ray_tracer import Multipole

    rays = Rays.from_state(torch.tensor([[2e-6, 0.0, 0, 0]], dtype=get_default_dtype()))
    shifted = Multipole(3, 1e3, z=0.0, shift=(1e-6, 0.0)).apply(rays)
    aligned = Multipole(3, 1e3, z=0.0).apply(
        rays.replace(
            state=rays.state - torch.tensor([[1e-6, 0, 0, 0, 0]], dtype=get_default_dtype())
        )
    )
    torch.testing.assert_close(shifted.xp, aligned.xp)


def test_overlapping_lenses_learn_one_shared_shift_but_not_two():
    """The shared frame comes from the first lens's shift: two shifts learned apart would give
    it the gradient of both, so they are refused, and one shared tensor gets that of both."""
    a = RoundFieldLens.glaser(B0=0.05, a=2 * MM, z=40 * MM, shift=(1e-5, 0.0)).learn("shift")
    b = RoundFieldLens.glaser(B0=0.05, a=2 * MM, z=45 * MM, shift=(1e-5, 0.0)).learn("shift")
    rays = Rays.from_state(torch.zeros(1, 5, dtype=get_default_dtype()), voltage=V)

    def end_x():
        system = OpticalSystem.from_components(a, b, Plane(z=0.1, name="out"))
        return ODESolver.paraxial().trace(system, rays).planes["out"].x.sum()

    with pytest.raises(NotImplementedError, match="one tensor they share"):
        end_x()
    b.shift = a.shift
    end_x().backward()
    # both lenses moved together, by central differences: x is linear in the shift of an on-axis
    # ray, so a long step is exact and keeps rounding small (float32 still differs by ~40 eps)
    with torch.no_grad():
        step = 5e-6
        a.shift[0] += step
        ahead = end_x()
        a.shift[0] -= 2 * step
        behind = end_x()
        a.shift[0] += step
    rtol = 500 * torch.finfo(get_default_dtype()).eps
    torch.testing.assert_close(a.shift.grad[0], (ahead - behind) / (2 * step), rtol=rtol, atol=0.0)


def test_overlapping_lenses_with_different_misalignments_are_refused():
    a = RoundFieldLens.glaser(B0=0.05, a=4 * MM, z=50 * MM, shift=(1e-5, 0.0))
    b = RoundFieldLens.glaser(B0=0.05, a=4 * MM, z=60 * MM)
    system = OpticalSystem.from_components(a, b, Plane(z=0.2, name="out"))
    rays = Rays.from_state(torch.zeros(1, 5, dtype=get_default_dtype()), voltage=V)
    with pytest.raises(NotImplementedError, match="share one misalignment"):
        ODESolver.paraxial().trace(system, rays)

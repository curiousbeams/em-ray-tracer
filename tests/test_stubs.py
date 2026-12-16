"""The tests the student's field and ODE work has to pass.

Each one is marked xfail(strict=True, raises=NotImplementedError). They fail now because
the stubs raise. Once a stub is implemented, a passing test turns into an XPASS, which
strict mode reports as a failure: that is the cue to delete the marker. The expected values
come from the em-widgets kit tests (test/paraxial.test.js, test/nonparaxial.test.js), made
relativistic.
"""

import math

import pytest
import torch

from em_ray_tracer.components.field_lenses import RoundFieldLens
from em_ray_tracer.components.thin import Multipole, Plane, Quadrupole
from em_ray_tracer.constants import ETA, get_default_dtype, relativistic_potential
from em_ray_tracer.fields import GlaserField, LaplaceExpansion
from em_ray_tracer.rays import Rays
from em_ray_tracer.solvers.ode import ODESolver
from em_ray_tracer.solvers.transfer_matrix import TransferMatrixSolver
from em_ray_tracer.system import OpticalSystem

pytestmark = pytest.mark.float64  # closed-form rays and finite differences

stub = pytest.mark.xfail(raises=NotImplementedError, strict=True, reason="stub")

GLASER = dict(B0=0.01, a=0.0075)
VOLTAGE = 1000.0


def glaser_exact(B0, a, voltage, z0, r0, rp0):
    """Closed-form paraxial ray through a Glaser field: with z = a cot(theta) and
    r = u / sin(theta), u'' + omega^2 u = 0, omega^2 = 1 + eta^2 B0^2 a^2 / (4 phi_hat)."""
    K = ETA**2 * B0**2 / (4 * relativistic_potential(voltage))
    omega = math.sqrt(1 + K * a * a)
    t0 = math.atan2(a, z0)
    u0 = r0 * math.sin(t0)
    du0 = -a * rp0 / math.sin(t0) + r0 * math.cos(t0)

    def r(z):
        t = math.atan2(a, z)
        u = u0 * math.cos(omega * (t - t0)) + du0 / omega * math.sin(omega * (t - t0))
        return u / math.sin(t)

    return r


def test_glaser_derivatives_match_finite_differences():
    field = GlaserField(**GLASER)
    z = torch.linspace(-0.05, 0.05, 101, dtype=torch.float64)
    h = 1e-6
    fd = (field.derivative(0, z + h)["magnetic"] - field.derivative(0, z - h)["magnetic"]) / (
        2 * h
    )
    torch.testing.assert_close(field.derivative(1, z)["magnetic"], fd, rtol=1e-6, atol=1e-9)


def test_paraxial_glaser_matches_closed_form():
    # The lens is displaced, to check that its position is honoured. Start and compare at the
    # ends of the untapered core: the closed form is the pure Glaser field, the tracer's tapers
    # to zero beyond the core. Rays may start inside the field.
    z_offset = 1.0
    lens = RoundFieldLens.glaser(**GLASER, z=z_offset)
    core = (1 - lens.taper) * lens.field.half_extent  # the profile is pure Glaser within it
    z0, z1 = z_offset - core, z_offset + core
    system = OpticalSystem.from_components(lens, Plane(z=z1, name="out"))
    state = [[1e-3, 0, 0, 0], [0, 1e-3, 0, 0], [1e-3, -1e-3, 5e-3, 1e-3]]
    rays = Rays.from_state(torch.tensor(state, dtype=get_default_dtype()), z=z0, voltage=VOLTAGE)
    out = ODESolver.paraxial().trace(system, rays).planes["out"]
    # The closed form works in the frame rotating at theta' = s B / 2. The field's tail is not
    # zero at z0, so a lab-frame slope w' is w' - i theta' w in that frame; complex r0 and rp0
    # carry it, and |w| is the same in both frames.
    s = ETA / math.sqrt(relativistic_potential(VOLTAGE))
    rate = s * GLASER["B0"] / (1 + ((z0 - z_offset) / GLASER["a"]) ** 2) / 2
    for i, (x0, xp0, y0, yp0) in enumerate(state):
        w0, wp0 = complex(x0, y0), complex(xp0, yp0)
        exact = glaser_exact(
            **GLASER, voltage=VOLTAGE, z0=z0 - z_offset, r0=w0, rp0=wp0 - 1j * rate * w0
        )
        r = torch.hypot(out.x[i], out.y[i]).item()
        assert r == pytest.approx(abs(exact(z1 - z_offset)), rel=1e-8)


def test_weak_glaser_lens_approaches_thin_lens_power():
    # 1/f -> eta^2 B0^2 pi a / (8 phi_hat) as B0 -> 0
    a, B0 = 0.0075, 1e-3
    lens = RoundFieldLens.glaser(B0=B0, a=a, z=0.0)
    system = OpticalSystem.from_components(lens)
    expected = ETA**2 * B0**2 * math.pi * a / (8 * relativistic_potential(VOLTAGE))
    focal = system.focal_length(voltage=VOLTAGE)
    assert 1 / focal.abs().item() == pytest.approx(expected, rel=0.02)


def test_thick_lens_matrix_matches_ode_trace():
    lens = RoundFieldLens.glaser(**GLASER, z=0.0)
    system = OpticalSystem.from_components(lens, Plane(z=0.1, name="out"))
    rays = Rays.from_cone(1e-1, z=float(lens.z_start), voltage=VOLTAGE)
    tm = TransferMatrixSolver(order=3, r_interest=1e-9).trace(system, rays).final.state
    ode = ODESolver.paraxial().trace(system, rays).final.state

    torch.testing.assert_close(tm, ode, rtol=1e-8, atol=1e-12)


def test_laplace_expansion_divergence_identity():
    field = GlaserField(**GLASER)
    expansion = LaplaceExpansion(field, order=5, longitudinal_order=7)
    x = torch.tensor([1e-3], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([5e-4], dtype=torch.float64, requires_grad=True)
    z = torch.tensor([2e-3], dtype=torch.float64, requires_grad=True)
    _, B, _ = expansion.evaluate(x, y, z)
    div = sum(
        torch.autograd.grad(B[..., i].sum(), v, create_graph=True)[0]
        for i, v in enumerate((x, y, z))
    )
    r2 = x**2 + y**2
    expected = -1 / (2**6 * 36) * r2**3 * field.derivative(7, z)["magnetic"]
    torch.testing.assert_close(div, expected, rtol=1e-6, atol=0)


def test_quadrupole_matches_multipole_4():
    p = 1
    ori = 1
    z0 = 1
    rays = Rays.from_cone(semiangle=1e-3)

    quad = Quadrupole(power=p, z=z0, orientation=ori)
    multi = Multipole(order=2, power=p, z=z0, orientation=ori)
    torch.testing.assert_close(quad.apply(rays=rays), multi.apply(rays=rays))

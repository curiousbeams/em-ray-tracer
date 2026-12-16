"""``Trajectory.least_rms``: the plane of least RMS spot size along a recorded trace."""

import pytest
import torch

from em_ray_tracer import ODESolver, OpticalSystem, Plane, Rays, RoundFieldLens
from em_ray_tracer.solvers.params import IntegratorParams

VOLTAGE = 1e4


@pytest.fixture(scope="module")
def trajectory():
    """A cone from a point at z = 0, focused by a Glaser lens near z = 0.036 m."""
    lens = RoundFieldLens.glaser(B0=0.4, a=4e-3, z=0.03)
    system = OpticalSystem.from_components(lens, Plane(z=0.1, name="out"))
    rays = Rays.from_cone(semiangle=1e-3, n_azimuthal=8, n_shells=2, voltage=VOLTAGE)
    solver = ODESolver.paraxial(IntegratorParams.RK4(dz=1e-4))
    with torch.no_grad():
        return solver.trace(system, rays, record=True).trajectory


def test_default_domain_is_the_whole_trajectory(trajectory):
    z, r = trajectory.least_rms()
    z_all, r_all = trajectory.least_rms(domain=(None, None))
    assert float(z) == float(z_all) == pytest.approx(0.0)  # the point source itself
    assert float(r) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.float64
def test_minimum_at_the_edge_of_the_domain(trajectory):
    """The rays diverge from the source, so the smallest spot in (1 mm, 10 mm) is at 1 mm."""
    z, _ = trajectory.least_rms(domain=(0.001, 0.01))
    assert float(z) == pytest.approx(0.001, abs=1e-12)


@pytest.mark.float64
def test_focus_inside_the_domain(trajectory):
    z, r = trajectory.least_rms(domain=(0.01, None))
    assert 0.03 < float(z) < 0.05
    assert float(r) < 1e-9  # a paraxial trace focuses to a point


def test_results_are_cached_per_domain(trajectory):
    focus = trajectory.least_rms(domain=(0.01, None))
    edge = trajectory.least_rms(domain=(0.001, 0.01))
    assert trajectory.least_rms(domain=(0.01, None)) is focus
    assert float(edge[0]) != float(focus[0])

"""Ray-by-ray comparison with TEMGYM Advanced in systems without a common axis.

* Two overlapping, misaligned current loops (``coil_pair.py``), as a 3D map.
* A shifted round lens and a multipole on another axis (``misaligned_lenses.py``), where each
  tracer expands the off-axis field itself, also with the round lens tilted.

The rays in ``*_temgym_advanced.csv`` come from ``temgym_advanced_rays.py``, all in this folder;
docs/comparison-temgym-advanced.md shows that both tracers have converged (``convergence.py``).
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from em_ray_tracer import (
    FieldLens,
    IntegratorParams,
    MultipoleFieldLens,
    ODESolver,
    OpticalSystem,
    Rays,
    RoundFieldLens,
)
from tests.temgym_advanced import coil_pair
from tests.temgym_advanced import misaligned_lenses as lenses

HERE = Path(__file__).parent


def trace_coils(step, dz):
    """Final x, x', y, y' of every ray: map spacing ``step`` [m], RK4 step ``dz`` [m]."""
    field, origin, spacing = coil_pair.sample(step)
    lens = FieldLens.from_3D_samples(None, torch.tensor(field), origin, spacing, z=0.0)
    start = np.pad(coil_pair.rays(), ((0, 0), (0, 1)))
    rays = Rays.from_state(torch.tensor(start), z=coil_pair.Z_START, voltage=coil_pair.VOLTAGE)
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=dz))
    with torch.no_grad():
        out = solver.trace(OpticalSystem.from_components(lens), rays, z_end=coil_pair.Z_END)
    return out.final.state[:, :4].cpu().numpy()


@pytest.mark.float64
def test_rays_through_misaligned_coils_match_temgym_advanced():
    ours, theirs = (
        trace_coils(5e-4, 2e-4),
        np.loadtxt(HERE / "coil_pair_temgym_advanced.csv", delimiter=","),
    )
    np.testing.assert_allclose(ours[:, [0, 2]], theirs[:, [0, 2]], rtol=0, atol=5e-10)  # m
    np.testing.assert_allclose(ours[:, [1, 3]], theirs[:, [1, 3]], rtol=0, atol=2e-8)


def bell(strength):
    return lambda z: strength * torch.exp(-((z / lenses.WIDTH) ** 2))


def trace_lenses(order, dz, tilt=(0.0, 0.0)):
    """Final x, x', y, y' of every ray: expansion ``order``, RK4 step ``dz`` [m]."""
    # the profiles vanish at the ends by themselves, so no taper
    common = dict(fieldkind="magnetic", half_extent=lenses.EXTENT * lenses.WIDTH, taper=0.0)
    first, second = lenses.ROUND, lenses.MULTIPOLE
    system = OpticalSystem.from_components(
        RoundFieldLens.from_axial_analytical(
            bell(first["B0"]), z=first["z"], shift=first["shift"], tilt=tilt, **common
        ),
        MultipoleFieldLens.from_axial_analytical(
            {m: bell(a) for m, a in second["a"].items()},
            z=second["z"],
            shift=second["shift"],
            **common,
        ),
    )
    start = np.pad(lenses.rays(), ((0, 0), (0, 1)))
    rays = Rays.from_state(torch.tensor(start), z=lenses.Z_START, voltage=lenses.VOLTAGE)
    solver = ODESolver.nonparaxial(order, IntegratorParams.RK4(dz=dz))
    with torch.no_grad():
        return solver.trace(system, rays, z_end=lenses.Z_END).final.state[:, :4].cpu().numpy()


@pytest.mark.float64
def test_rays_through_misaligned_lenses_match_temgym_advanced():
    ours = trace_lenses(7, 2e-4)
    theirs = np.loadtxt(HERE / "misaligned_lenses_temgym_advanced.csv", delimiter=",")
    np.testing.assert_allclose(ours[:, [0, 2]], theirs[:, [0, 2]], rtol=0, atol=2e-9)  # m
    np.testing.assert_allclose(ours[:, [1, 3]], theirs[:, [1, 3]], rtol=0, atol=2e-8)


@pytest.mark.float64
def test_tilted_lens_matches_temgym_advanced_to_the_small_angle_error():
    ours = trace_lenses(7, 2e-4, lenses.TILT)
    theirs = np.loadtxt(HERE / "tilted_lens_temgym_advanced.csv", delimiter=",")
    # the tilt moves the rays by 0.6 mm; its small-angle frame is off by at most 0.26 um
    np.testing.assert_allclose(ours[:, [0, 2]], theirs[:, [0, 2]], rtol=0, atol=3e-7)  # m
    # in that same sheared frame, TEMGYM Advanced agrees as closely as without the tilt
    sheared = np.loadtxt(HERE / "sheared_lens_temgym_advanced.csv", delimiter=",")
    np.testing.assert_allclose(ours[:, [0, 2]], sheared[:, [0, 2]], rtol=0, atol=2e-9)  # m
    np.testing.assert_allclose(ours[:, [1, 3]], sheared[:, [1, 3]], rtol=0, atol=2e-8)

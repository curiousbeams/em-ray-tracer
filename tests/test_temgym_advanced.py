"""Ray-by-ray comparison with TEMGYM Advanced in a field that has no axis and no theory.

The field is two overlapping, misaligned current loops (``test_utilities/coil_pair.py``). The rays
in ``coil_pair_temgym_advanced.csv`` come from examples/other-examples/temgym_advanced_rays.py;
docs/comparison-temgym-advanced.md shows that both tracers have converged.
"""

from pathlib import Path

import numpy as np
import pytest
import torch

from em_ray_tracer import ODESolver, OpticalSystem, Rays
from em_ray_tracer.components.field_lenses import FieldLens
from em_ray_tracer.solvers.params import IntegratorParams
from tests.test_utilities import coil_pair

CSV = Path(__file__).parent / "test_utilities" / "coil_pair_temgym_advanced.csv"


def trace(step, dz):
    """Final x, x', y, y' of every ray: map spacing ``step`` [m], RK4 step ``dz`` [m]."""
    field, origin, spacing = coil_pair.sample(step)
    lens = FieldLens.from_3D_samples(None, torch.tensor(field), origin, spacing, z=0.0)
    start = np.pad(coil_pair.rays(), ((0, 0), (0, 1)))
    rays = Rays.from_state(torch.tensor(start), z=coil_pair.Z_START, voltage=coil_pair.VOLTAGE)
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=dz))
    with torch.no_grad():
        out = solver.trace(OpticalSystem.from_components(lens), rays, z_end=coil_pair.Z_END)
    return out.final.state[:, :4].numpy()


@pytest.mark.float64
def test_rays_through_misaligned_coils_match_temgym_advanced():
    ours, theirs = trace(5e-4, 2e-4), np.loadtxt(CSV, delimiter=",")
    np.testing.assert_allclose(ours[:, [0, 2]], theirs[:, [0, 2]], rtol=0, atol=5e-10)  # m
    np.testing.assert_allclose(ours[:, [1, 3]], theirs[:, [1, 3]], rtol=0, atol=2e-8)

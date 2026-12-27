"""Trace the coil pair of tests/test_utilities/coil_pair.py with TEMGYM Advanced.

Writes the rays that tests/test_temgym_advanced.py and docs/comparison-temgym-advanced.md
compare with em-ray-tracer. It does not import em_ray_tracer.

TEMGYM Advanced (Landers et al., Ultramicroscopy 250 (2023) 113738, GPL-3.0) is a set of
scripts, not a package, so its functions are imported from a clone; nothing of it is copied here:

git clone https://github.com/AMCLab/TEMGYMAdvanced.git
uv run --no-project --with numpy,scipy,sympy,numba,tqdm,daceypy \
    python examples/other-examples/temgym_advanced_rays.py TEMGYMAdvanced output.csv

Two of its tracers are used, each with its field argument set to the coil pair:
* ``complete_model``, its full magnetic ray equation, with its adaptive Dormand-Prince
  integrator ``odedopri``. It works in a frame rotating with the axial field it is given; that
  field is set to zero here, which leaves the laboratory frame.
* ``euler_dz_simultaneous_rays``, its parallel ray tracer: first order, fixed step.
Both get the relativistic potential.
"""

import ast
import math
import sys
from pathlib import Path

import numpy as np
import tqdm
from numba import njit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "test_utilities"))
import coil_pair  # noqa: E402

source = Path(sys.argv[1]).resolve() / "Lens Aberrations & Parallelisation"
sys.path.insert(0, str(source))
tqdm.tqdm = lambda x, **_: x  # no progress bars
from odedopri import odedopri  # noqa: E402
from particle_tracing_cpu import euler_dz_simultaneous_rays  # noqa: E402

# The script that holds the ray equation runs on import, so take only that function.
script = source / "compare_differential_algebra_and_aberration_integral_magnetic.py"
wanted = [
    node
    for node in ast.parse(script.read_text()).body
    if isinstance(node, ast.FunctionDef) and node.name == "complete_model"
]
exec(compile(ast.Module(wanted, []), str(script), "exec"), globals())

E, M, C = 1.602176634e-19, 9.1093837015e-31, 299_792_458.0
ETA = math.sqrt(E / (2 * M))
PHI_HAT = coil_pair.VOLTAGE * (1 + E * coil_pair.VOLTAGE / (2 * M * C**2))
Z0, Z1 = coil_pair.Z_START, coil_pair.Z_END

field = njit(coil_pair.field)


def adaptive(tol):
    """Final x, x', y, y' of every ray."""

    def zero(z):
        return 0.0

    args = (ETA, PHI_HAT, field, zero, zero, 1.0)
    out = []
    for ray in coil_pair.rays():
        z, state = odedopri(complete_model, Z0, ray, Z1, tol, 1e-3, 1e-15, 10**6, args)  # noqa: F821
        assert abs(z - Z1) < 1e-14
        out.append(state)
    return np.array(out)


def euler(steps):
    rays = coil_pair.rays()
    r, v = np.zeros((steps + 1, len(rays), 3)), np.zeros((steps + 1, len(rays), 3))
    r[0, :, 0], v[0, :, 0], r[0, :, 1], v[0, :, 1] = rays.T
    kappa = -ETA / math.sqrt(PHI_HAT)
    dz = (Z1 - Z0) / steps
    r, v = euler_dz_simultaneous_rays(r, v, Z0, kappa, dz, 0.0, field, 1.0, steps, 1)
    return np.stack([r[-1, :, 0], v[-1, :, 0], r[-1, :, 1], v[-1, :, 1]], -1)


def distance(a, b):
    """Largest distance [m] between two sets of final positions."""
    return np.hypot(a[:, 0] - b[:, 0], a[:, 2] - b[:, 2]).max()


if __name__ == "__main__":
    best = adaptive(1e-12)
    for tol in (1e-6, 1e-8, 1e-10):
        print(f"odedopri, tolerance {tol:.0e}: {distance(adaptive(tol), best):.1e} m from 1e-12")
    for steps in (5_000, 10_000, 20_000, 40_000):
        print(f"Euler, {steps} steps: {distance(euler(steps), best):.1e} m from odedopri at 1e-12")
    header = "x [m],x',y [m],y' at z = 30 mm: TEMGYM Advanced 7977e7b, odedopri, tolerance 1e-12"
    np.savetxt(sys.argv[2], best, delimiter=",", fmt="%.16e", header=header)

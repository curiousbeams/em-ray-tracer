"""Trace the two systems of docs/comparison-temgym-advanced.md with TEMGYM Advanced.

* the coil pair of ``coil_pair.py``, a field given to both tracers;
* the misaligned lenses of ``misaligned_lenses.py``, whose off-axis field each tracer expands
  itself from the axial profiles.

Writes the rays that ``test_temgym_advanced.py`` compares with em-ray-tracer, all in this folder.
It does not import em_ray_tracer.

TEMGYM Advanced (Landers et al., Ultramicroscopy 250 (2023) 113738, GPL-3.0) is a set of
scripts, not a package, so its functions are imported from a clone; nothing of it is copied here:

git clone https://github.com/AMCLab/TEMGYMAdvanced.git
uv run --no-project --with numpy,scipy,sympy,numba,tqdm,daceypy \
    python tests/temgym_advanced/temgym_advanced_rays.py TEMGYMAdvanced coils

The last argument is ``coils`` or ``lenses`` (each writes its CSVs next to the system's module
and prints the convergence), ``time`` (time and work against accuracy, for the coils) or
``fixed`` (the same integrator with equal steps, for the coils).

Two of its tracers are used:
* ``complete_model``, its full magnetic ray equation, with its adaptive Dormand-Prince
  integrator ``odedopri``. It works in a frame rotating with the axial field it is given; that
  field is set to zero here, which leaves the laboratory frame.
* ``euler_dz_simultaneous_rays``, its parallel ray tracer: first order, fixed step (coils only).
Both get the relativistic potential. The lenses use its expansion of a round lens,
``RoundLensFieldCart``, and of a harmonic of the scalar potential, ``MagPotentialCart``.
"""

import ast
import math
import sys
import time
from pathlib import Path

import coil_pair
import misaligned_lenses as lenses
import numba
import numpy as np
import sympy as sp
import tqdm
from numba import njit

source = Path(sys.argv[1]).resolve() / "Lens Aberrations & Parallelisation"
sys.path.insert(0, str(source))
tqdm.tqdm = lambda x, **_: x  # no progress bars
from Laplace import AnalyticalLaplace  # noqa: E402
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


def adaptive(tol, hmax=1e-3, model=complete_model):  # noqa: F821
    """Final x, x', y, y' of every ray."""

    def zero(z):
        return 0.0

    args = (ETA, PHI_HAT, field, zero, zero, 1.0)
    out = []
    for ray in coil_pair.rays():
        z, state = odedopri(model, Z0, ray, Z1, tol, hmax, 1e-15, 10**6, args)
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


def fixed(best):
    """Dormand-Prince with equal steps: a tolerance so loose that every step is accepted, and a
    step limit, so that each step is as long as the limit allows."""
    adaptive(1e-4)  # compiles the field
    print("steps, evaluations per ray, error [m]")
    for steps in (40, 80, 160, 320):
        end = adaptive(1e30, (Z1 - Z0) / steps * (1 + 1e-12))
        print(f"{steps}, {7 * steps}, {distance(end, best):.1e}", flush=True)


def timing(best):
    """Time, evaluations and steps of the adaptive integrator against accuracy, on one thread.
    The step may be as long as the whole path, so that the tolerance alone decides it."""
    adaptive(1e-4)  # compiles the field
    print(
        "tolerance, evaluations per ray, steps accepted, rejected, smallest and largest accepted"
    )
    print("step [mm], median time for 48 rays [s], error [m]")
    for tol in (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8, 1e-10):
        starts = []

        def counted(z, *rest):
            starts.append(z)
            return complete_model(z, *rest)  # noqa: F821

        end = adaptive(tol, Z1 - Z0, counted)
        n = len(coil_pair.rays())
        # seven evaluations per attempted step, the first at its start; a rejected step repeats it
        z = np.array(starts[::7])
        accepted = np.diff(np.append(z, Z0))
        accepted[accepted < 0] = Z1 - z[accepted < 0]  # the last step of each ray
        accepted = accepted[accepted > 0]
        runs = []
        for _ in range(3):
            t = time.perf_counter()
            adaptive(tol, Z1 - Z0)
            runs.append(time.perf_counter() - t)
        print(
            f"{tol:.0e}, {len(starts) / n:.0f}, {len(accepted) / n:.1f}, "
            f"{(len(z) - len(accepted)) / n:.1f}, {accepted.min() * 1e3:.3f}, "
            f"{accepted.max() * 1e3:.2f}, {np.median(runs):.3f}, {distance(end, best):.1e}",
            flush=True,
        )
    x, y, z = coil_pair.rays()[0, 0], coil_pair.rays()[0, 2], 0.0
    t = time.perf_counter()
    for _ in range(100_000):
        field(x, y, z)
    print(f"the field alone, called from Python: {(time.perf_counter() - t) * 10:.1f} µs a call")
    for steps in (5_000, 40_000):
        euler(steps)
        t = time.perf_counter()
        end = euler(steps)
        took = time.perf_counter() - t
        print(
            f"Euler, {steps} steps, {numba.get_num_threads()} threads: {took:.3f} s, "
            f"{distance(end, best):.1e} m"
        )


def distance(a, b):
    """Largest distance [m] between two sets of final positions."""
    return np.hypot(a[:, 0] - b[:, 0], a[:, 2] - b[:, 2]).max()


def rotation(tilt):
    """The rotation that turns the z axis to the direction of slopes ``tilt``."""
    nx, ny, nz = np.array([*tilt, 1.0]) / math.sqrt(1 + tilt[0] ** 2 + tilt[1] ** 2)
    k = np.array([[0, 0, nx], [0, 0, ny], [-nx, -ny, 0]])
    return np.eye(3) + k + k @ k / (1 + nz)


def local_fields(order):
    """B(x, y, z) of the round lens and of the multipole, each about its own centre and axis,
    with ``order`` correction terms."""
    laplace = AnalyticalLaplace(order)
    bell = laplace.UnipotentialField(lenses.WIDTH)
    round_local = njit(laplace.RoundLensFieldCart(lenses.ROUND["B0"] * bell)[1])

    x, y, z = laplace.x, laplace.y, laplace.z
    series = laplace.u_cart.subs([[laplace.i, 0], [laplace.j, order]]).doit()
    potential = 0
    for m, strength in lenses.MULTIPOLE["a"].items():
        harmonic = series.subs(laplace.m, m).doit()
        potential += harmonic.subs(sp.Function("U")(z, m), strength * bell).doit()
    grad = [potential.diff(q) for q in (x, y, z)]
    return round_local, njit(sp.lambdify((x, y, z), grad, "math", cse=True))


def lens_field(order, tilt=(0.0, 0.0)):
    """B(x, y, z) of the round lens and the multipole, with ``order`` correction terms each.
    ``tilt`` is that of the round lens, as an exact rotation about its centre."""
    round_local, multipole_local = local_fields(order)
    rot = rotation(tilt)
    (rx, ry), rz = lenses.ROUND["shift"], lenses.ROUND["z"]
    (mx, my), mz = lenses.MULTIPOLE["shift"], lenses.MULTIPOLE["z"]

    @njit
    def total(x, y, z):
        p = (x - rx, y - ry, z - rz)
        local = [rot[0, i] * p[0] + rot[1, i] * p[1] + rot[2, i] * p[2] for i in range(3)]
        b = round_local(local[0], local[1], local[2])
        c = multipole_local(x - mx, y - my, z - mz)
        return (
            rot[0, 0] * b[0] + rot[0, 1] * b[1] + rot[0, 2] * b[2] + c[0],
            rot[1, 0] * b[0] + rot[1, 1] * b[1] + rot[1, 2] * b[2] + c[1],
            rot[2, 0] * b[0] + rot[2, 1] * b[1] + rot[2, 2] * b[2] + c[2],
        )

    return total


def adaptive_lenses(order, tol=1e-9, tilt=(0.0, 0.0)):
    def zero(z):
        return 0.0

    args = (ETA, PHI_HAT, lens_field(order, tilt), zero, zero, 1.0)
    z0, z1 = lenses.Z_START, lenses.Z_END
    out = []
    for ray in lenses.rays():
        z, state = odedopri(complete_model, z0, ray, z1, tol, 1e-3, 1e-15, 10**6, args)  # noqa: F821
        assert abs(z - z1) < 1e-13
        out.append(state)
    return np.array(out)


def sheared_lenses(order, tol=1e-9, tilt=lenses.TILT):
    """As ``adaptive_lenses``, with the round lens tilted as em-ray-tracer tilts it
    (``EquationsOfMotion.misalign``): in the sheared frame x - s - t (z - z0), x' - t, where its
    field is that of the untilted lens. Each element is traced on its own side of the gap
    between them, where both profiles are below 1e-20 of their peak."""

    def zero(z):
        return 0.0

    round_local, multipole_local = local_fields(order)
    (sx, sy), z0 = lenses.ROUND["shift"], lenses.ROUND["z"]
    (mx, my), mz = lenses.MULTIPOLE["shift"], lenses.MULTIPOLE["z"]
    tx, ty = tilt

    @njit
    def first(x, y, z):  # the round lens, in its own sheared frame
        return round_local(x, y, z - z0)

    @njit
    def second(x, y, z):  # the multipole, shifted, in the laboratory
        return multipole_local(x - mx, y - my, z - mz)

    gap = (z0 + mz) / 2
    out = []
    for x, xp, y, yp in lenses.rays():
        z, rel = lenses.Z_START, lenses.Z_START - z0
        local = np.array([x - sx - tx * rel, xp - tx, y - sy - ty * rel, yp - ty])
        args = (ETA, PHI_HAT, first, zero, zero, 1.0)
        z, (x, xp, y, yp) = odedopri(complete_model, z, local, gap, tol, 1e-3, 1e-15, 10**6, args)  # noqa: F821
        rel = z - z0
        lab = np.array([x + sx + tx * rel, xp + tx, y + sy + ty * rel, yp + ty])
        args = (ETA, PHI_HAT, second, zero, zero, 1.0)
        z, state = odedopri(complete_model, z, lab, lenses.Z_END, tol, 1e-3, 1e-15, 10**6, args)  # noqa: F821
        assert abs(z - lenses.Z_END) < 1e-13
        out.append(state)
    return np.array(out)


def save(module, name, rays, note):
    header = f"x [m],x',y [m],y' at the end plane: TEMGYM Advanced 7977e7b, odedopri, {note}"
    path = Path(module.__file__).with_name(name)
    np.savetxt(path, rays, delimiter=",", fmt="%.16e", header=header)


def main_coils():
    best = adaptive(1e-12)
    for tol in (1e-6, 1e-8, 1e-10):
        print(f"odedopri, tolerance {tol:.0e}: {distance(adaptive(tol), best):.1e} m from 1e-12")
    for steps in (5_000, 10_000, 20_000, 40_000):
        print(f"Euler, {steps} steps: {distance(euler(steps), best):.1e} m from odedopri at 1e-12")
    save(coil_pair, "coil_pair_temgym_advanced.csv", best, "tolerance 1e-12")


def main_lenses():
    best = adaptive_lenses(4)
    for order in (1, 2, 3):
        end = adaptive_lenses(order)
        print(f"expansion order {order}: {distance(end, best):.1e} m from order 4")
    print(f"tolerance 1e-7: {distance(adaptive_lenses(4, 1e-7), best):.1e} m from 1e-9")
    save(lenses, "misaligned_lenses_temgym_advanced.csv", best, "order 4, tolerance 1e-9")
    tilted = adaptive_lenses(4, tilt=lenses.TILT)
    print(f"the tilt moves the rays by up to {distance(tilted, best):.1e} m")
    save(lenses, "tilted_lens_temgym_advanced.csv", tilted, "order 4, tolerance 1e-9, tilted")
    for part, name, much in ((2, "half", "half"), (4, "quarter", "a quarter")):
        tilt = tuple(t / part for t in lenses.TILT)
        note = f"order 4, tolerance 1e-9, tilted {much} as much"
        save(
            lenses, f"tilted_lens_{name}_temgym_advanced.csv", adaptive_lenses(4, tilt=tilt), note
        )
    sheared = sheared_lenses(4)
    print(f"em-ray-tracer's sheared frame against the rotation: {distance(sheared, tilted):.1e} m")
    note = "order 4, tolerance 1e-9, tilted in em-ray-tracer's sheared frame"
    save(lenses, "sheared_lens_temgym_advanced.csv", sheared, note)


if __name__ == "__main__":
    match sys.argv[2]:
        case "coils":
            main_coils()
        case "lenses":
            main_lenses()
        case "time":
            timing(adaptive(1e-12))
        case "fixed":
            fixed(adaptive(1e-12))

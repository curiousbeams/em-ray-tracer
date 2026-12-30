"""em-ray-tracer's side of docs/comparison-temgym-advanced.md: how far its rays are from its own
finest run and from TEMGYM Advanced's, for every system. TEMGYM Advanced's side, and the CSVs
read here, come from ``temgym_advanced_rays.py``. Float64 on the CPU, no gradients, about half a
minute.

uv run python -m tests.temgym_advanced.convergence
"""

import numpy as np
import torch

from tests.temgym_advanced import misaligned_lenses as lenses
from tests.temgym_advanced.test_temgym_advanced import HERE, trace_coils, trace_lenses


def theirs(name):
    return np.loadtxt(HERE / f"{name}_temgym_advanced.csv", delimiter=",")


def positions(a, b):
    """Largest distance [m] between final positions."""
    return np.hypot(a[:, 0] - b[:, 0], a[:, 2] - b[:, 2]).max()


def slopes(a, b):
    """Largest difference between final slopes, in x or y."""
    return np.abs(a[:, [1, 3]] - b[:, [1, 3]]).max()


def table(title, header, runs, finest, reference):
    print(f"\n{title}\n{header}, from own finest [m], from TEMGYM Advanced [m]")
    for label, run in runs:
        own = "-" if run is finest else f"{positions(run, finest):.1e}"
        print(f"{label}, {own}, {positions(run, reference):.1e}", flush=True)


def main():
    coils = theirs("coil_pair")
    finest = trace_coils(2.5e-4, 5e-5)
    runs = [(f"{g * 1e3:g} mm, {s * 1e3:g} mm", trace_coils(g, s)) for g, s in (
        (7.5e-4, 1e-4), (5e-4, 1e-4), (3.75e-4, 1e-4), (2.5e-4, 4e-4), (2.5e-4, 2e-4),
        (2.5e-4, 1e-4),
    )]  # fmt: skip
    table(
        "Two misaligned coils", "grid, step", [*runs, ("0.25 mm, 0.05 mm", finest)], finest, coils
    )

    aligned = theirs("misaligned_lenses")
    best = trace_lenses(9, 5e-5)
    runs = [(f"{n}, 0.05 mm", trace_lenses(n, 5e-5)) for n in (3, 5, 7)]
    runs += [(f"9, {s * 1e3:g} mm", trace_lenses(9, s)) for s in (4e-4, 2e-4, 1e-4)]
    table("A shifted round lens and a multipole", "order, step", [*runs, ("9, 0.05 mm", best)],
          best, aligned)  # fmt: skip

    print("\nThe round lens tilted, order 9, step 0.05 mm: from TEMGYM Advanced [m]")
    tilted = {}
    for part, name in ((1, "tilted_lens"), (2, "tilted_lens_half"), (4, "tilted_lens_quarter")):
        tilt = tuple(t / part for t in lenses.TILT)
        tilted[part] = trace_lenses(9, 5e-5, tilt)
        print(f"tilt {tilt[0] * 1e3:g}, {tilt[1] * 1e3:g} mrad, rotated exactly: "
              f"{positions(tilted[part], theirs(name)):.1e}")  # fmt: skip
    sheared = theirs("sheared_lens")
    print(f"the same frame as em-ray-tracer's, sheared: {positions(tilted[1], sheared):.1e}")
    print(f"the tilt moves em-ray-tracer's rays by {positions(tilted[1], best):.1e}")

    print("\nLargest differences from TEMGYM Advanced: positions [m], slopes")
    for name, ours, ref in (
        ("coils, 3D map", finest, coils),
        ("shifted lenses", best, aligned),
        ("round lens tilted", tilted[1], theirs("tilted_lens")),
        ("round lens tilted, sheared in both", tilted[1], sheared),
    ):
        print(f"{name}: {positions(ours, ref):.1e}, {slopes(ours, ref):.1e}")


if __name__ == "__main__":
    with torch.no_grad():
        main()

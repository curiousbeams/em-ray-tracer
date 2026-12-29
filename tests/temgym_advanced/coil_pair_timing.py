"""Time and accuracy of em-ray-tracer on the coil pair of docs/comparison-temgym-advanced.md.

The counterpart for TEMGYM Advanced is ``temgym_advanced_rays.py ... time``. Errors are the largest
distance from TEMGYM Advanced's rays at a tolerance of 1e-12. Two ways to get the field: from the
3D map (0.25 mm grid, degree-7 spline), and straight from the Biot-Savart sum, as TEMGYM Advanced
does. Times are the median of three traces (one for the longest), in float64 on the CPU, without
gradients.

uv run python tests/temgym_advanced/coil_pair_timing.py
"""

import time
from pathlib import Path

import coil_pair
import numpy as np
import torch

from em_ray_tracer import FieldLens, IntegratorParams, ODESolver, OpticalSystem, Rays
from em_ray_tracer.fields import Field3D

CSV = Path(coil_pair.__file__).with_name("coil_pair_temgym_advanced.csv")


class DirectField(Field3D):
    """The Biot-Savart sum itself, evaluated at every ray."""

    z_range = (coil_pair.Z_START, coil_pair.Z_END)

    def __init__(self):
        super().__init__()
        self.p = torch.tensor(np.stack([coil_pair.PX, coil_pair.PY, coil_pair.PZ]))
        self.l = torch.tensor(np.stack([coil_pair.LX, coil_pair.LY, coil_pair.LZ]))

    def evaluate(self, x, y, z, *, voltage=0.0):
        x, y, z = torch.broadcast_tensors(x, y, z)
        dx, dy, dz = x[..., None] - self.p[0], y[..., None] - self.p[1], z[..., None] - self.p[2]
        r2 = dx * dx + dy * dy + dz * dz
        w = 1 / (r2 * r2.sqrt())
        lx, ly, lz = self.l
        b = [(ly * dz - lz * dy) * w, (lz * dx - lx * dz) * w, (lx * dy - ly * dx) * w]
        b = torch.stack([c.sum(-1) for c in b], -1)
        return torch.zeros_like(b), b, torch.zeros_like(x) + voltage


def trace(lens, steps, copies=1):
    start = np.pad(np.tile(coil_pair.rays(), (copies, 1)), ((0, 0), (0, 1)))
    rays = Rays.from_state(torch.tensor(start), z=coil_pair.Z_START, voltage=coil_pair.VOLTAGE)
    dz = (coil_pair.Z_END - coil_pair.Z_START) / steps
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=dz * (1 + 1e-12)))
    system = OpticalSystem.from_components(lens)
    t = time.perf_counter()
    out = solver.trace(system, rays, z_end=coil_pair.Z_END).final.state[:, :4]
    return time.perf_counter() - t, out.numpy()


def main():
    reference = np.loadtxt(CSV, delimiter=",")
    values, origin, spacing = coil_pair.sample(2.5e-4)
    mapped = FieldLens.from_3D_samples(None, torch.tensor(values), origin, spacing, z=0.0)
    t = time.perf_counter()
    mapped.field.setup()
    print(f"spline fit: {time.perf_counter() - t:.2f} s, once per map")
    lenses = {"map": mapped, "direct": FieldLens(DirectField(), z=0.0)}
    print("field, threads, rays, steps, evaluations per ray, median time [s], error [m]")
    cases = [(1, 1, steps) for steps in (70, 140, 350, 700, 1400)] + [(4, 1, 350), (1, 20, 70)]
    for name, lens in lenses.items():
        trace(lens, 5)  # warm-up
        for threads, copies, steps in cases:
            torch.set_num_threads(threads)
            runs = [trace(lens, steps, copies) for _ in range(3 if steps * copies <= 350 else 1)]
            end = runs[0][1][:48]
            error = np.hypot(end[:, 0] - reference[:, 0], end[:, 2] - reference[:, 2]).max()
            took = np.median([r[0] for r in runs])
            print(
                f"{name}, {threads}, {48 * copies}, {steps}, {4 * steps}, {took:.3f}, {error:.1e}",
                flush=True,
            )
    torch.set_num_threads(1)
    for order in (5, 3):  # a cheaper spline through the same samples
        lens = FieldLens.from_3D_samples(
            None, torch.tensor(values), origin, spacing, z=0.0, B_kwargs={"order": order}
        )
        trace(lens, 5)
        runs = [trace(lens, 350) for _ in range(3)]
        end = runs[0][1]
        error = np.hypot(end[:, 0] - reference[:, 0], end[:, 2] - reference[:, 2]).max()
        took = np.median([r[0] for r in runs])
        print(f"map, spline order {order}, 1, 48, 350, 1400, {took:.3f}, {error:.1e}", flush=True)


if __name__ == "__main__":
    with torch.no_grad():
        main()

"""Visualize the sampled axial profiles and the field lens built from them.

Rows, for the magnetic (left) and electrostatic (right) profile:
  1. the samples written to the file (every STRIDE-th point) and the spline field built from them
  2. residual: spline minus the sampled value, at the sample positions
  3. relative error of the spline's derivatives (orders 1..4) against the analytic lens

The derivatives matter: LaplaceExpansion of order N needs axial derivatives up to N + 1.

The file z is mapped to lab z from the field lens's own extent (z_start .. z_end), and the
evaluation stays MARGIN inside it. The mapping and range are printed. Run from the repo root:
    uv run python examples/other-examples/plot_sampled.py [output.png]
"""

import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from em_ray_tracer.components import RoundFieldLens

VOLT = 1e4
GLASER = dict(B0=1, a=4e-3)
SCHISKE = dict(k=0.7, a=4e-3, voltage=VOLT)
DELIMITER = ","
Z_LENS = 60e-3
N_SAMPLES = 10**4
MARGIN = 1e-3  # stay this far inside the sampled range [m]
STRIDE = 250  # plot every STRIDE-th sample so the markers stay readable
NOISE = 0.0  # relative noise on the samples, e.g. 1e-3 (then set lam > 0 below)
B_KWARGS = {"window_size": 14, "order": 7, "lam": 0, "interpolate": True}
DERIVATIVE_ORDERS = (1, 2, 3, 4)


def main(output=None):
    torch.manual_seed(0)
    lens_B = RoundFieldLens.glaser(**GLASER, z=0)
    lens_E = RoundFieldLens.schiske(**SCHISKE, z=0)
    z_file = torch.linspace(-60e-3, 60e-3, N_SAMPLES)

    with torch.no_grad():
        B = lens_B.axial_derivative(0, z_file)["magnetic"]
        Phi = lens_E.axial_derivative(0, z_file)["electrostatic"]
        if NOISE:
            B = B + B.max() * torch.rand_like(B) * NOISE
            Phi = Phi + Phi.max() * torch.rand_like(Phi) * NOISE

        path = Path(tempfile.mkdtemp()) / "combined_field_lens_sampled.csv"
        np.savetxt(path, torch.stack([z_file, B, Phi], dim=-1).numpy(), delimiter=DELIMITER)

        fieldlens = RoundFieldLens.from_file_with_axial_samples(
            str(path),
            kind_set=("magnetic", "electrostatic"),
            z=Z_LENS,
            name="Field lens 1",
            delimiter=DELIMITER,
            grounded_check=False,
            B_kwargs=B_KWARGS,
        )

        # Map file z to lab z from the lens's own extent, and stay inside it (a spline only
        # exists over the sampled range, so evaluating outside it raises).
        z0_lab, z1_lab = float(fieldlens.z_start), float(fieldlens.z_end)
        if z1_lab - z0_lab > 1e-12:
            offset = z0_lab - float(z_file[0])
        else:  # extent not reported: assume the file z is relative to the centre
            offset = Z_LENS
        lo = float(z_file[0]) + MARGIN
        hi = (
            min(float(z_file[-1]), z1_lab - offset) - MARGIN
            if z1_lab > z0_lab
            else float(z_file[-1]) - MARGIN
        )
        print(
            f"lens extent (lab): [{z0_lab:.6g}, {z1_lab:.6g}] m, file->lab offset {offset:.6g} m"
        )
        print(f"evaluating file z in [{lo:.6g}, {hi:.6g}] m")

        keep = (z_file >= lo) & (z_file <= hi)
        z_file, B, Phi = z_file[keep], B[keep], Phi[keep]
        z_dense = torch.linspace(lo, hi, 4000)
        dense = fieldlens.axial_derivative(0, offset + z_dense)
        at_samples = fieldlens.axial_derivative(0, offset + z_file)

        derivs = {}  # order -> {kind: (spline, analytic)}
        for n in DERIVATIVE_ORDERS:
            spline = fieldlens.axial_derivative(n, offset + z_dense)
            derivs[n] = {
                "magnetic": (spline["magnetic"], lens_B.axial_derivative(n, z_dense)["magnetic"]),
                "electrostatic": (
                    spline["electrostatic"],
                    lens_E.axial_derivative(n, z_dense)["electrostatic"],
                ),
            }

    panels = {
        "magnetic": dict(samples=B, label=r"$B_z$ [T]", title="Magnetic (Glaser)", scale=1.0),
        "electrostatic": dict(
            samples=Phi, label=r"$\Phi$ [kV]", title="Electrostatic (Schiske)", scale=1e-3
        ),
    }

    fig, axes = plt.subplots(3, 2, figsize=(13, 10), sharex=True)
    zmm, zsm = z_dense.numpy() * 1e3, z_file.numpy() * 1e3
    for col, (kind, p) in enumerate(panels.items()):
        s = p["scale"]

        ax = axes[0, col]
        ax.plot(zmm, dense[kind].numpy() * s, color="C0", lw=1.5, label="field lens (spline)")
        ax.plot(
            zsm[::STRIDE],
            p["samples"].numpy()[::STRIDE] * s,
            "o",
            ms=3.5,
            mfc="none",
            color="C3",
            label=f"samples (every {STRIDE}th of {N_SAMPLES})",
        )
        ax.set_title(p["title"])
        ax.set_ylabel(p["label"])
        ax.legend(fontsize=8)

        ax = axes[1, col]
        resid = (at_samples[kind] - p["samples"]).numpy() * s
        ax.plot(zsm, resid, color="C2", lw=0.8)
        ax.set_ylabel(f"spline − sample, {p['label']}")

        ax = axes[2, col]
        for n in DERIVATIVE_ORDERS:
            spline, exact = derivs[n][kind]
            err = (spline - exact).abs() / exact.abs().max()
            ax.semilogy(zmm, err.numpy() + 1e-18, lw=1, label=f"order {n}")
        ax.set_ylabel("derivative error / max |exact|")
        ax.set_xlabel("z relative to lens centre [mm]")
        ax.legend(fontsize=8, ncol=2)

    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    fig.suptitle(
        f"Samples and spline field (window {B_KWARGS['window_size']}, order {B_KWARGS['order']}, "
        f"lam {B_KWARGS['lam']}, noise {NOISE:g})"
    )
    fig.tight_layout()

    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

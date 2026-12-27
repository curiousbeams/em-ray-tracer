"""Why field components end with a smooth taper.

A Glaser field cut off at +-10a is still 1% of its peak there. A step in B needs a radial field
of zero width to go with it, which the ray equations never see, so a cut field breaks the
conservation of canonical angular momentum,

    l = (x y' - y x') - (eta B / 2 sqrt(phi_hat)) (x^2 + y^2)    (paraxial),

which is zero for every ray from a point on the axis. The package therefore multiplies each
profile by a C^9 window over the outer 40% of its extent (``taper=0.4``).

Top left: the axial field of the same Glaser lens (B0 = 0.05 T, a = 4 mm), cut off (taper=0)
and tapered. Bottom left: l along a meridional ray from the axis (1 mrad): the cut field kicks
it at both edges, by -(eta B_edge / 2 sqrt(phi_hat)) r^2, and the two kicks do not cancel
because the ray is farther out at the exit; the tapered field keeps it at zero. Right: the
consequence at the Gaussian image, traced with the paraxial equations so that no aberration
hides it. With the cut field the rays from an axial point are skew and miss the axis, by an
amount proportional to their angle (0.67 um at 1 mrad); with the tapered field they meet to
within a picometre.

Run (about 5 s): uv run python examples/other-examples/field_edges.py [output.png]
"""

import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from em_ray_tracer import ODESolver, OpticalSystem, Plane, Rays, RayTracer, RoundFieldLens
from em_ray_tracer.constants import ETA, relativistic_potential
from em_ray_tracer.solvers.params import IntegratorParams

VOLTAGE = 1e4
S = ETA / math.sqrt(relativistic_potential(VOLTAGE))
B0, A, ZC = 0.05, 4e-3, 0.05
ALPHA = 1e-3
SOLVER = ODESolver.paraxial(IntegratorParams.RK4(dz=1e-5))
INK, INK_2, SURFACE, RAY, FIELD = "#121720", "#4a5464", "#ffffff", "#2264bd", "#b9531f"
CASES = (("tapered (taper=0.4)", 0.4, RAY), ("cut off (taper=0)", 0.0, FIELD))


def lens(taper: float) -> RoundFieldLens:
    return RoundFieldLens.glaser(B0=B0, a=A, z=ZC, taper=taper)


def field(taper: float, z: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return lens(taper).axial_derivative(0, torch.as_tensor(z))["magnetic"].numpy()


def angular_momentum(taper: float):
    """l along one meridional ray from the axis, through the lens and on to 0.2 m."""
    system = OpticalSystem.from_components(lens(taper), Plane(z=0.2, name="end"))
    ray = Rays.from_state(
        torch.tensor([[0.0, ALPHA, 0.0, 0.0]], dtype=torch.float64), voltage=VOLTAGE
    )
    with torch.no_grad():
        t = SOLVER.trace(system, ray, record=True).trajectory
    z_rec = t.z.numpy()
    rec = t.state[:, 0, :4].numpy()
    # field-free gaps are recorded only at their ends: carry each recorded state forward as a
    # straight line (exact there) onto a dense grid, so the jumps at the edges stay jumps
    z = np.union1d(np.linspace(0.0, 0.2, 4001), z_rec)
    k = np.clip(np.searchsorted(z_rec, z, side="right") - 1, 0, len(z_rec) - 1)
    dz = z - z_rec[k]
    x, xp = rec[k, 0] + rec[k, 1] * dz, rec[k, 1]
    y, yp = rec[k, 2] + rec[k, 3] * dz, rec[k, 3]
    ell = (x * yp - y * xp) - 0.5 * S * field(taper, z) * (x * x + y * y)
    return z, ell


def image_spot(taper: float) -> np.ndarray:
    """Positions [nm] of a cone of rays from an axial point at its paraxial Gaussian image."""
    system = OpticalSystem.from_components(lens(taper))
    rays = Rays.from_cone(semiangle=ALPHA, n_azimuthal=36, n_shells=4, voltage=VOLTAGE)
    tracer = RayTracer.from_models(system, rays, solver=SOLVER, verbose=False)
    z_img, _ = tracer.gaussian_image()
    system.add(Plane(z=float(z_img), name="image"))
    with torch.no_grad():
        return tracer.trace().planes["image"].w.numpy() * 1e9


def main(output=None):
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": INK_2,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
        }
    )
    fig = plt.figure(figsize=(11.5, 5.2), facecolor=SURFACE)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], hspace=0.12, wspace=0.28)
    ax_b = fig.add_subplot(grid[0, 0], facecolor=SURFACE)
    ax_l = fig.add_subplot(grid[1, 0], sharex=ax_b, facecolor=SURFACE)
    ax_s = fig.add_subplot(grid[:, 1], facecolor=SURFACE)

    z = np.linspace(0.0, 0.1, 4001)
    for label, taper, colour in CASES:
        b = np.abs(field(taper, z)) / B0
        ax_b.plot(z * 1e3, np.where(b > 0, b, np.nan), color=colour, lw=1.4, label=label)
        zz, ell = angular_momentum(taper)
        ax_l.plot(zz * 1e3, ell * 1e12, color=colour, lw=1.4)
        spot = image_spot(taper)
        r = np.abs(spot).max()
        print(
            f"{label}: |l| after the lens {abs(ell[-1]):.2e} m rad, "
            f"largest miss at the Gaussian image {r:.3g} nm"
        )
        ax_s.scatter(
            spot.real,
            spot.imag,
            s=6,
            color=colour,
            lw=0,
            label=f"{label}: {r:.2g} nm" if r > 1e-3 else f"{label}: below 1 pm",
        )
    ax_b.set_yscale("log")
    ax_b.set_ylim(1e-4, 2)
    ax_b.set_ylabel("|B| / B0")
    ax_b.legend(frameon=False, fontsize=8, loc="upper right")
    ax_b.tick_params(labelbottom=False)
    ax_b.set_title("Glaser lens, extent ±10a: cut off against tapered", fontsize=10)
    ax_l.axhline(0, color=INK_2, lw=0.6)
    ax_l.set_xlabel("z [mm]")
    ax_l.set_ylabel("ℓ [nm·mrad]")
    ax_s.set_aspect("equal")
    ax_s.set_xlabel("x [nm]")
    ax_s.set_ylabel("y [nm]")
    ax_s.set_title(
        "Rays from an axial point at the Gaussian image\n(paraxial equations, 1 mrad)", fontsize=10
    )
    ax_s.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    for a in (ax_b, ax_l, ax_s):
        for side in ("top", "right"):
            a.spines[side].set_visible(False)

    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight", facecolor=SURFACE)
        print(f"saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

"""Spherical aberration of a magnetic lens: the fitted C30 against the aberration integral.

A Glaser lens (a = 1 mm, 10 kV) images a point 60 mm upstream of its centre, a probe-forming
geometry: the image is strongly reduced and lies inside the field at every strength shown, so
the plane that records it sits inside the lens. The strength is k^2 = eta^2 B0^2 a^2 /
(4 phi_hat).

Left: the image-side Cs (the probe's), in units of a, against k^2. The line is the aberration
integral, -4 times the integral of the fourth-order Lagrangian over the paraxial ray, for the
same tapered profile (``tests/test_utilities/glaser_reference.py``). The dots are fits to rays
traced with the non-paraxial equations at expansion order 3; the fit gives C30 per object-side
slope, and ``rescaled(slope_scale=1/|M|)`` refers it to the image side. Below: their relative
difference.

Right: at k^2 = 1, the fitted C30 by expansion order. At order 1 the field is linear in r, and
the third-order terms come from the exact kinematics of the ray equation alone; here they are
already 97% of C30. From order 3 on the field's own third-order terms are in and the
coefficient stops changing.

Run (about 20 s): uv run python examples/other-examples/spherical_aberration.py [output.png]
"""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from em_ray_tracer import (
    AberrationBasis,
    ODESolver,
    OpticalSystem,
    Plane,
    Rays,
    RayTracer,
    RoundFieldLens,
)
from em_ray_tracer.constants import ETA, relativistic_potential
from em_ray_tracer.solvers.params import IntegratorParams

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the reference lives with the tests
from tests.test_utilities.glaser_reference import round_lens_eikonal  # noqa: E402

VOLTAGE = 1e4
A, ZC = 1e-3, 60e-3
SEMIANGLE = 5e-4
INK, INK_2, SURFACE, RAY, FIELD = "#121720", "#4a5464", "#ffffff", "#2264bd", "#b9531f"


def b0_for(k2: float) -> float:
    return math.sqrt(4 * relativistic_potential(VOLTAGE) * k2) / (ETA * A)


def lens(k2: float) -> RoundFieldLens:
    return RoundFieldLens.glaser(B0=b0_for(k2), a=A, z=ZC)


def theory(k2: float) -> dict:
    """C30 from the aberration integral, with the Gaussian image and magnification."""
    glaser = lens(k2)

    def profile(n):
        def f(z):
            with torch.no_grad():
                return float(glaser.axial_derivative(n, z)["magnetic"])

        return f

    eik = round_lens_eikonal(profile(0), profile(2), VOLTAGE, 0.0, 10.0)
    return {"C30": -4 * abs(eik["M"]) * eik["S"]["bb"], "z_img": eik["z_img"], "M": eik["M"]}


def traced(k2: float, z_img: float, order: int = 3, image_side_scale: float = 1.0) -> float:
    """Fitted C30 at the plane ``z_img``; ``image_side_scale`` = |angular magnification|
    refers it to the image-side slopes (1: per object-side slope)."""
    system = OpticalSystem.from_components(lens(k2), Plane(z=z_img, name="image"))
    rays = Rays.from_cone(semiangle=SEMIANGLE, n_azimuthal=16, n_shells=4, voltage=VOLTAGE)
    solver = ODESolver.nonparaxial(order, IntegratorParams.RK4(dz=1e-5))
    tracer = RayTracer.from_models(system, rays, solver=solver, verbose=False)
    with torch.no_grad():
        c = tracer.fit_aberrations(
            AberrationBasis.axial(order=5), plane="image", rotation="larmor"
        )
    return float(c.rescaled(slope_scale=image_side_scale)["C30"])


def image_side(ref: dict) -> float:
    """C30 per object-side slope times |M|^3: Cs referred to the image-side slopes (the angular
    magnification is 1/|M| at constant energy)."""
    return ref["C30"] * abs(ref["M"]) ** 3


def main(output=None):
    k2_line = np.geomspace(0.15, 2.4, 14)
    line = [image_side(theory(k2)) / A for k2 in k2_line]
    k2_dots = [0.2, 0.5, 1.0, 1.5, 2.2]
    refs = [theory(k2) for k2 in k2_dots]
    dots = [
        traced(k2, ref["z_img"], image_side_scale=1 / abs(ref["M"])) / A
        for k2, ref in zip(k2_dots, refs)
    ]
    for k2, ref, c in zip(k2_dots, refs, dots):
        cs = image_side(ref) / A
        print(
            f"k^2 = {k2:4.2f}: image at {ref['z_img'] * 1e3:6.2f} mm, M = {ref['M']:+.4f}, "
            f"image-side Cs/a: integral {cs:.6f}, traced {c:.6f}, rel diff {(c - cs) / cs:+.1e}"
        )
    ref1 = theory(1.0)
    orders = [1, 3, 5, 7]
    by_order = [traced(1.0, ref1["z_img"], order) for order in orders]
    for order, c in zip(orders, by_order):
        print(
            f"k^2 = 1, expansion order {order}: C30 = {c:.6e} m ({c / ref1['C30']:.6f} of the integral)"
        )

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
    fig = plt.figure(figsize=(11, 5.2), facecolor=SURFACE)
    grid = fig.add_gridspec(
        2, 2, width_ratios=[1.5, 1], height_ratios=[3, 1], hspace=0.08, wspace=0.3
    )
    ax = fig.add_subplot(grid[0, 0], facecolor=SURFACE)
    ax.plot(k2_line, line, color=RAY, lw=1.6, label="aberration integral")
    ax.plot(k2_dots, dots, "o", color=INK, ms=5, label="traced and fitted (order 3)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylabel("image-side Cs / a")
    ax.tick_params(which="both", labelbottom=False)
    ax.legend(frameon=False)
    ax.set_title("Glaser lens, object 60a upstream: probe Cs against lens strength", fontsize=10)
    res = fig.add_subplot(grid[1, 0], sharex=ax, facecolor=SURFACE)
    res.axhline(0, color=INK_2, lw=0.6)
    rel = [(c - image_side(r) / A) / (image_side(r) / A) * 1e7 for c, r in zip(dots, refs)]
    res.plot(k2_dots, rel, "o", color=INK, ms=4)
    res.set_xlabel("k² = η²B0²a² / 4φ̂")
    res.set_ylabel("rel. diff. ×1e7")
    res.set_xticks([0.2, 0.5, 1, 2], labels=["0.2", "0.5", "1", "2"])
    res.xaxis.set_minor_formatter(plt.NullFormatter())

    bar = fig.add_subplot(grid[:, 1], facecolor=SURFACE)
    ratios = [c / ref1["C30"] for c in by_order]
    bar.bar([str(o) for o in orders], ratios, color=[FIELD] + [RAY] * 3, alpha=0.75, width=0.6)
    bar.axhline(1.0, color=INK, lw=0.8, ls="--")
    for x, r in zip(range(len(orders)), ratios):
        bar.text(x, r - 0.07, f"{r:.4f}", ha="center", fontsize=8.5, color=SURFACE)
    bar.set_xlabel("expansion order")
    bar.set_ylabel("fitted C30 / integral")
    bar.set_title("k² = 1: by expansion order", fontsize=10)
    for a in (ax, res, bar):
        for side in ("top", "right"):
            a.spines[side].set_visible(False)

    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight", facecolor=SURFACE)
        print(f"saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

"""Plot the soft aperture edge: a smoothstep in r^2 across the band radius +- edge_width / 2.

Run: uv run python examples/plot_softedge_aperture.py [output.png]
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

RADIUS = 2.0  # aperture radius [mm]
EDGE_WIDTH = 1.0  # soft band width [mm]; 0 gives a hard edge


def transmission(r2, radius, edge_width):
    """Same maths as Aperture.transmission, on a numpy array of squared radii."""
    if edge_width == 0:
        return (r2 <= radius**2).astype(float)
    outer2 = (radius + edge_width / 2) ** 2
    band = 2 * radius * edge_width  # outer^2 - inner^2
    t = np.clip((outer2 - r2) / band, 0, 1)
    return t * t * (3 - 2 * t)


def main(output=None):
    inner, outer = RADIUS - EDGE_WIDTH / 2, RADIUS + EDGE_WIDTH / 2
    r = np.linspace(0, RADIUS * 1.6, 1000)
    r2 = r**2

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), gridspec_kw={"width_ratios": [1.3, 1.3, 1]})

    # 1: transmission against r, for several edge widths
    ax = axes[0]
    for w in (0, 0.25, 0.5, 1.0, 2.0):
        ax.plot(
            r,
            transmission(r2, RADIUS, w),
            lw=2 if w == EDGE_WIDTH else 1,
            label=f"edge_width = {w:g}",
        )
    ax.axvline(RADIUS, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("r [mm]")
    ax.set_ylabel("transmission")
    ax.set_title(f"Transmission vs r (radius = {RADIUS:g} mm)")
    ax.legend(fontsize=8)

    # 2: the chosen width, with the band and the linear variable t
    ax = axes[1]
    outer2 = outer**2
    band = 2 * RADIUS * EDGE_WIDTH
    t = np.clip((outer2 - r2) / band, 0, 1)
    ax.plot(r, transmission(r2, RADIUS, EDGE_WIDTH), color="C0", lw=2, label="t²(3 − 2t)")
    ax.plot(r, t, color="C1", ls="--", lw=1, label="t = (outer² − r²) / band")
    ax.axvspan(inner, outer, color="C0", alpha=0.12, label="soft band")
    ax.axvline(inner, color="grey", ls=":", lw=0.8)
    ax.axvline(outer, color="grey", ls=":", lw=0.8)
    ax.set_xlabel("r [mm]")
    ax.set_title(f"Band {inner:g} to {outer:g} mm")
    ax.legend(fontsize=8, loc="upper right")

    # 3: the aperture seen face on
    ax = axes[2]
    lim = outer * 1.3
    g = np.linspace(-lim, lim, 500)
    xx, yy = np.meshgrid(g, g)
    img = transmission(xx**2 + yy**2, RADIUS, EDGE_WIDTH)
    im = ax.imshow(img, extent=(-lim, lim, -lim, lim), origin="lower", cmap="gray", vmin=0, vmax=1)
    for rr in (inner, outer):
        ax.add_patch(plt.Circle((0, 0), rr, fill=False, color="C3", ls=":", lw=0.8))
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_title("Weight in the aperture plane")
    fig.colorbar(im, ax=ax, fraction=0.046, label="transmission")

    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

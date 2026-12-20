"""Schematic figures of the least-RMS grid search (synthetic rays, arbitrary units).

Run: uv run python examples/least_rms_figures.py [output_dir]
(writes fig1_sampling, fig2_refinement and fig3_spots as .pdf and .png there; shows them
otherwise)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else None

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# synthetic bundle with spherical aberration: outer rays cross the axis earlier
h = np.linspace(-1, 1, 11)
f = 10 * (1 - 0.18 * h**2)
z = np.linspace(0, 13, 14)  # recorded snapshots
x = h[:, None] * (1 - z[None, :] / f[:, None])  # (rays, snapshots)
lo, hi = 6.4, 11.6
N = 9  # grid points; small so they are visible (the code uses up to 1000)


def interp(zq):
    return np.array([np.interp(zq, z, xi) for xi in x])


def rms(zq):
    return interp(np.atleast_1d(zq)).std(axis=0, ddof=1)


def save(fig, name):
    if OUT is None:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


# 1: domain selection and interpolation
inside = np.where((z > lo) & (z < hi))[0]
kept = np.arange(max(inside[0] - 1, 0), min(inside[-1] + 1, len(z) - 1) + 1)
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(z, x.T, color="0.7", lw=0.8)
ax.axvspan(lo, hi, color="C0", alpha=0.08, label="search domain")
ax.plot(
    np.tile(z, (len(h), 1)).ravel(), x.ravel(), ".", color="0.6", ms=4, label="discarded samples"
)
ax.plot(
    np.tile(z[kept], (len(h), 1)).ravel(),
    x[:, kept].ravel(),
    ".",
    color="C0",
    ms=6,
    label="kept samples (incl. one neighbour per side)",
)
zq = 8.55
ax.axvline(zq, color="C3", ls="--", lw=1)
ax.plot(
    np.full(len(h), zq), interp(zq), "x", color="C3", ms=5, label="interpolated at a query plane"
)
ax.set(xlabel="z", ylabel="x", ylim=(-1.1, 1.1))
ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
save(fig, "fig1_sampling")

# 2: successive grid refinement
fig, axes = plt.subplots(1, 3, figsize=(10, 3), constrained_layout=True)
a, b = lo, hi
for it, ax in enumerate(axes):
    grid = np.linspace(a, b, N)
    r = rms(grid)
    i = int(np.argmin(r))
    na, nb = grid[max(i - 1, 0)], grid[min(i + 1, N - 1)]
    fine = np.linspace(a, b, 600)
    ax.plot(fine, rms(fine), color="0.5", lw=1)
    ax.plot(grid, r, "o", color="C0", ms=4, label="grid points")
    ax.plot(grid[i], r[i], "o", color="C3", ms=7, label="minimum")
    ax.axvspan(na, nb, color="C1", alpha=0.18, label="next interval")
    ax.set_title("initial grid" if it == 0 else f"refinement {it}")
    ax.set_xlabel("z")
    a, b = na, nb
axes[0].set_ylabel("RMS radius")
axes[0].legend(fontsize=8, frameon=False)
save(fig, "fig2_refinement")

# 3: spot cross-sections around the minimum
fine = np.linspace(lo, hi, 20001)
zbest = fine[np.argmin(rms(fine))]
planes = [zbest - 1.2, zbest, zbest + 1.2]
fig, axes = plt.subplots(
    1, 4, figsize=(10, 2.8), constrained_layout=True, gridspec_kw={"width_ratios": [2.2, 1, 1, 1]}
)
axes[0].plot(fine, rms(fine), color="k", lw=1)
axes[0].set(xlabel="z", ylabel="RMS radius")
theta = np.linspace(0, 2 * np.pi, 48, endpoint=False)
lim = 1.1 * max(np.abs(interp(p)).max() for p in planes)
for k, (p, ax) in enumerate(zip(planes, axes[1:])):
    axes[0].plot(p, rms(p), "o", color=f"C{k}")
    radii = interp(p)[h > 0]  # rotate the meridional rays into a full spot
    ax.plot(
        np.outer(radii, np.cos(theta)).ravel(),
        np.outer(radii, np.sin(theta)).ravel(),
        ".",
        color=f"C{k}",
        ms=2,
    )
    ax.add_patch(plt.Circle((0, 0), np.sqrt(np.mean(radii**2)), fill=False, ls="--", color="k"))
    ax.set(
        aspect="equal",
        xlim=(-lim, lim),
        ylim=(-lim, lim),
        xticks=[],
        yticks=[],
        title=["before", "least RMS", "after"][k],
    )
save(fig, "fig3_spots")

if OUT is None:
    plt.show()

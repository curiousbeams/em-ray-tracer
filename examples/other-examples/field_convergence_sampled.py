"""When the field of a round lens built from samples is not accurate enough, and what is said.

``field_convergence.py`` does this for profiles that are known exactly. Here the profile F(z) on
the axis (B for a magnetic lens, phi' for an electrostatic one) comes from samples: B, or the
potential phi, at a number of z. A spline through them gives the derivatives for the series in r,
so the field at a distance r [m] from the axis has two errors: that of the spline, which the
higher derivatives make much larger than the samples look, and the terms left out of the series.

With a ``field_tolerance``, here 1%, the trace estimates both from other splines through the same
samples, coarse to fine. With B the field that it used, R_k the series from spline k with one term
more, and P the largest |F| on the axis, all in T or V/m, and the maxima taken over the points
where the rays pass,

    U_k = max |R_(k + 1) - R_k| / P,    U = the smallest U_k,    E = max |R_k - B| / P for that k.

E is the estimated error and U how much that estimate depends on the spline. Then

  terms     : E > field_tolerance, mostly from the terms left out;
  spline    : E > field_tolerance, mostly from the spline. The warning recommends B_kwargs for the
              spline behind R_k, if the estimate with it is clearly lower;
  unsettled : instead of those if U > field_tolerance, unless E - U is above it too. Splines that
              fit the samples equally well give fields that differ by more than the tolerance, so
              the samples do not tell whether the field is accurate. It may be. No other spline
              in the trace changes that;
  too few   : there are not enough samples for two splines to compare.

Farther from the axis than in these cases a trace can also warn that the terms grow
(``field_convergence.py``).

This script traces a parallel ray through lenses made from samples of known profiles, and stops
with an error if a trace gives another warning than expected. The table also gives the largest
true error along the ray, from the profile itself. The last case is an error that the check
misses, because all samples share it, so all splines through them do. A probe of length H, which
measures the mean of F over H, is off by about H^2 F'' / 24. A mesh that is too coarse does the
same.

Top: three sets of samples that all look good. Bottom: the estimated error E with its margin U,
and the true error, against r. The markers are traces of one ray, by the warning that each gave.
Close to the axis all three sets are good enough. Farther out the first is limited by the series,
the third by the spline, and the second, which differs from the first by noise of 0.02%, no longer
tells.

Run (about 20 s): uv run python examples/other-examples/field_convergence_sampled.py [output.png]
"""

import sys

import matplotlib.pyplot as plt
import torch
from field_convergence import (
    COLOUR,
    HALF_EXTENT,
    INK,
    INK_2,
    SURFACE,
    TOLERANCE,
    A,
    bell,
    gaussian,
    peak,
    ring_slope,
    trace,
    true_error,
)

from em_ray_tracer import RoundFieldLens
from em_ray_tracer.fields.laplace_axial import LaplaceExpansion
from em_ray_tracer.system import FieldSpan

KINDS = {  # what each warning says
    "spline": "the spline through the samples",
    "terms": "the expansion stops",
    "unsettled": "other splines through the samples differ",
    "too few": "too few samples",
}
STYLE = {  # kind: colour, marker, name
    "none": (COLOUR["none"], "o", "no warning"),
    "terms": (COLOUR["error"], "^", "warning: terms left out"),
    "spline": (COLOUR["error"], "s", "warning: spline"),
    "unsettled": ("#0f8f83", "D", "warning: samples do not settle it"),
}


# ------------------------------------------------------------------------------- lenses
def grid(spacing: float) -> torch.Tensor:
    """z [m] of samples ``spacing`` [a] apart."""
    n = round(HALF_EXTENT / (spacing * A))
    return torch.arange(-n, n + 1, dtype=torch.float64) * spacing * A


def samples(profile, spacing, noise=0.0):
    """z [m] and the profile there, with random noise of ``noise`` times its peak (rms)."""
    z = grid(spacing)
    random = torch.randn(len(z), dtype=z.dtype, generator=torch.Generator().manual_seed(0))
    return z, profile(z) + noise * peak(profile) * random


def lens_from(z, values, kind="magnetic", **spline):
    """spline are the settings of the spline. The bell and the potential of the ring are not
    quite zero at the ends of the lens, which would be refused without grounded_check."""
    return RoundFieldLens.from_axial_samples(
        z, values, kind_set=kind, z=0.0, grounded_check=False, B_kwargs=spline
    )


def sampled(profile, spacing, noise=0.0, **spline):
    return lens_from(*samples(profile, spacing, noise), **spline)


def long_probe(length):
    """The bell, measured every 0.05 a by a probe that is ``length`` [a] long."""
    z = grid(0.05)
    along = torch.linspace(-0.5, 0.5, 1001, dtype=z.dtype) * length * A
    return lens_from(z, bell(z[:, None] + along).mean(1))


def rounded_ring(decimals):
    """The charged ring, from its potential every 0.05 a, rounded to so many decimals [V]."""
    z = grid(0.05)
    potential = 100 * A / torch.hypot(z, torch.full_like(z, A))
    return lens_from(z, potential.round(decimals=decimals), "electrostatic")


# (what, lens, its true profile, height of the ray [a], settings of the solver, expected warning)
CASES = (
    ("Bell every 0.05 a, close to the axis", lambda: sampled(bell, 0.05), bell, 0.2, {}, "none"),
    ("  the same, far from the axis", lambda: sampled(bell, 0.05), bell, 0.5, {}, "terms"),
    ("  with 0.02% noise, close", lambda: sampled(bell, 0.05, 2e-4), bell, 0.2, {}, "none"),
    ("  with 0.02% noise, far", lambda: sampled(bell, 0.05, 2e-4), bell, 0.5, {}, "unsettled"),
    ("  the same, check off", lambda: sampled(bell, 0.05, 2e-4), bell, 0.5, {"field_tolerance": None}, "none"),
    ("Bell every 0.1 a", lambda: sampled(bell, 0.1), bell, 0.1, {}, "spline"),
    ("  the same, as recommended", lambda: sampled(bell, 0.1, order=7, n_spans=73), bell, 0.1, {}, "none"),
    ("Bell every 2.5 a", lambda: sampled(bell, 2.5, window_size=6), bell, 0.1, {}, "too few"),
    ("Gaussian, 0.1% noise, close", lambda: sampled(gaussian, 0.02, 1e-3), gaussian, 0.2, {}, "none"),
    ("  the same, far from the axis", lambda: sampled(gaussian, 0.02, 1e-3), gaussian, 0.5, {}, "spline"),
    ("  the same, as recommended", lambda: sampled(gaussian, 0.02, 1e-3, order=7, n_spans=20), gaussian, 0.5, {}, "none"),
    ("Ring of 100 V, rounded to 1 mV", lambda: rounded_ring(3), ring_slope, 0.2, {}, "none"),
    ("  rounded to 10 mV", lambda: rounded_ring(2), ring_slope, 0.2, {}, "unsettled"),
    ("Bell every 0.02 a, 0.1% noise", lambda: sampled(bell, 0.02, 1e-3), bell, 0.5, {}, "terms"),
    ("Missed: bell, probe of 0.6 a", lambda: long_probe(0.6), bell, 0.2, {}, "none"),
)  # fmt: skip

# the sets of samples in the figure: title, profile, spacing [a], noise
SETS = (
    ("Bell, every 0.05 a", bell, 0.05, 0.0),
    ("Bell, every 0.05 a, 0.02% noise", bell, 0.05, 2e-4),
    ("Gaussian, every 0.02 a, 0.1% noise", gaussian, 0.02, 1e-3),
)


def run_cases() -> list[str]:
    """Trace all cases and print a table. Returns the cases whose warning was not the expected."""
    wrong, examples = [], {}
    print(f"{'samples':<37} {'r/a':>5} {'true error':>11}  {'expected':<10} {'warning':<10}")
    for what, make, profile, height, settings, expected in CASES:
        lens = make()
        kind, message, z, r = trace(lens, height, settings, KINDS)
        near = z.abs() < 3 * A  # farther out the field and its error are small
        error = 100 * true_error(lens.field, profile, 3, r[near], z[near]).max()
        flag = "" if kind == expected else "  <-- not as expected"
        print(f"{what:<37} {height:5.2f} {error:>10.2g}%  {expected:<10} {kind:<10}{flag}")
        if kind != expected:
            wrong.append(what.strip())
        if message:
            examples.setdefault(kind, message)
    for kind, message in examples.items():
        print(f"\n{kind}, for example:\n{message}")
    return wrong


def estimate(lens, profile, r) -> tuple[float, float, float]:
    """E, U and the true error at the distance ``r`` [m], each the largest over z."""
    z = torch.linspace(-2.5 * A, 2.5 * A, 31, dtype=torch.float64)
    r = torch.full_like(z, r)
    with torch.no_grad():
        found = LaplaceExpansion(FieldSpan.of(lens), order=3).refit_error(lens, r, z)["magnetic"]
    error = torch.linalg.vector_norm(found.spline + found.omitted, dim=0).max()
    true = true_error(lens.field, profile, 3, r, z).max()
    return float(error) / peak(profile), float(found.uncertainty) / peak(profile), float(true)


def plot_set(top, bottom, title, profile, spacing, noise) -> None:
    """The samples, and the error of the field that a trace gets from them against r."""
    z, values = samples(profile, spacing, noise)
    fine = torch.linspace(-2.5 * A, 2.5 * A, 400, dtype=torch.float64)
    top.plot(fine / A, profile(fine) / peak(profile), color=INK_2, lw=1)
    top.plot(z / A, values / peak(profile), ".", color=COLOUR["none"], ms=4)
    top.set_xlim(-2.5, 2.5)
    top.set_xlabel("z / a")
    top.set_title(title, fontsize=10)

    lens = lens_from(z, values)
    r = torch.linspace(0.02, 0.62, 25, dtype=torch.float64)
    error, margin, true = 100 * torch.tensor([estimate(lens, profile, float(x) * A) for x in r]).T
    bottom.fill_between(r, error - margin, error + margin, color="#d5dbe3", lw=0)
    bottom.plot(r, error, color=INK, lw=1.6)
    bottom.plot(r, true, color=INK, lw=1.4, ls=":")
    bottom.axhline(100 * TOLERANCE, color=INK_2, lw=1, ls="--")
    for height in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        colour, marker, _ = STYLE[trace(lens, height, {}, KINDS)[0]]
        at = 100 * estimate(lens, profile, height * A)[0]
        bottom.plot(height, at, marker, color=colour, ms=8, mec=SURFACE, mew=1.2, zorder=3)
    bottom.set_xlim(0, 0.63)
    bottom.set_ylim(0, 5)
    bottom.set_xlabel("distance from the axis r / a")


def plot():
    fig, axes = plt.subplots(
        2, 3, figsize=(11, 6.4), sharey="row", height_ratios=(1, 1.6), facecolor=SURFACE
    )
    for column, chosen in zip(axes.T, SETS, strict=True):
        plot_set(*column, *chosen)
    axes[0, 0].set_ylabel("B / largest B")
    axes[1, 0].set_ylabel("error of the field / largest B [%]")
    axes[1, 0].text(0.01, 100 * TOLERANCE + 0.08, "field_tolerance", color=INK, fontsize=8)
    for ax in axes.flat:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    key = axes[1, 0]
    lines = [
        key.plot([], [], color=INK, lw=1.6, label="estimated error E")[0],
        key.fill_between([], [], color="#d5dbe3", lw=0, label="E - U to E + U"),
        key.plot([], [], color=INK, lw=1.4, ls=":", label="true error")[0],
    ]
    lines += [
        key.plot([], [], marker, color=colour, ms=8, mec=SURFACE, mew=1.2, label=name)[0]
        for colour, marker, name in STYLE.values()
    ]
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.legend(handles=lines, frameon=False, fontsize=8.5, ncol=4, loc="lower center")
    return fig


def main(output=None):
    wrong = run_cases()
    if wrong:
        sys.exit(f"\nNot the expected warning: {', '.join(wrong)}")
    print(f"\nAll {len(CASES)} traces gave the expected warning, or none.")

    colours = dict.fromkeys(("text.color", "axes.labelcolor"), INK)
    colours |= dict.fromkeys(("axes.edgecolor", "xtick.color", "ytick.color"), INK_2)
    plt.rcParams.update({"font.size": 9, **colours})
    fig = plot()
    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight", facecolor=SURFACE)
        print(f"saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

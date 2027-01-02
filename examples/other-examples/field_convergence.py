"""When the off-axis field of a round lens is not accurate enough, and which warning says so.

The non-paraxial equations take the field at a distance r from the axis from a series in r, built
from the z-derivatives of the profile F(z) on the axis (B for a magnetic lens, phi' for an
electrostatic one) and cut off at ``expansion_order``. A trace gives one of three warnings, of
which the first two need a ``field_tolerance``. It is off by default, and 1% here:

  error  : the estimated error of the cut-off series at the worst ray, over the largest |F| on
           the axis, is above ``field_tolerance``;
  grows  : instead of that, if the first terms left out are larger than the last ones kept. They
           are the estimate, which then says nothing about the error;
  radius : rays go beyond the distance to the nearest singularity of F, where the series
           diverges. Only for fields that know that distance, such as a Glaser lens, for which it
           is sqrt(a^2 + z^2), with a the half-width and z measured from the lens centre.

This script traces a parallel ray through a number of lenses, some of which should warn and some
of which should not, and stops with an error if a trace gives another warning than expected. The
table also gives the largest true error along the ray. That comes from the exact field
(Laplace's integral, which uses no derivative and no series),

    F_z(r, z) = mean over t of F(z + i r cos t),
    F_r(r, z) = mean over t of i cos t F(z + i r cos t),    0 < t < pi,

and holds for r smaller than the distance to the nearest singularity.

Left: rays through a Glaser lens at order 3, coloured by the warning that the trace of that ray
alone gives. The ones that cross the line of 1% estimated error warn; the line of 1% true error
lies close to it. Right: the estimated and the true error at the centre of the lens, for four
expansion orders. A higher order moves the 1% point outwards, but never beyond r = a.

Run (about 15 s): uv run python examples/other-examples/field_convergence.py [output.png]
"""

import math
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch

from em_ray_tracer import ODESolver, OpticalSystem, Plane, Rays, RayTracer, RoundFieldLens
from em_ray_tracer.fields.laplace_axial import LaplaceExpansion
from em_ray_tracer.fields.rings import RingAxialField, Rings
from em_ray_tracer.solvers.params import IntegratorParams

VOLTAGE = 1e4  # V
B0, A = 0.05, 1e-3  # peak field [T] and half-width [m]
HALF_EXTENT = 10 * A  # m, of the lenses, all centred at z = 0
TOLERANCE = 0.01  # the field_tolerance of the traces, unless a case has its own
STEPS = IntegratorParams.RK4(dz=A / 20)
COS = torch.cos((torch.arange(400, dtype=torch.float64) + 0.5) * math.pi / 400)
INK, INK_2, SURFACE = "#121720", "#4a5464", "#ffffff"
COLOUR = {"none": "#2264bd", "error": "#d98a00", "radius": "#b3261e"}
LABEL = {
    "none": "no warning",
    "error": "field error warning",
    "grows": "warning that the terms grow",
    "radius": "radius warning",
}
KINDS = {  # what they say
    "radius": "convergence radius",
    "error": "field error of about",
    "grows": "not converging",
}


# ------------------------------------------------------- profiles F(z), also for complex z
def bell(z):
    return B0 / (1 + (z / A) ** 2)


def gaussian(z):
    return B0 * torch.exp(-((z / A) ** 2) / 2)


def flat_top(z):
    """Constant for |z| < a, with edges of width 0.3 a."""
    return B0 / 2 * (torch.tanh((z + A) / (0.3 * A)) - torch.tanh((z - A) / (0.3 * A)))


def ring_slope(z):
    """phi' of a charged ring of radius a, whose potential at its centre is 100 V."""
    return -100 * A * z * (A**2 + z**2) ** -1.5


# ------------------------------------------------------------------------------- lenses
def glaser(**kwargs):
    return RoundFieldLens.glaser(B0=B0, a=A, z=0.0, **kwargs)


def analytical(profile, half_extent=HALF_EXTENT):
    return RoundFieldLens.from_axial_analytical(
        profile, "magnetic", z=0.0, half_extent=half_extent
    )


def ring():
    rings = Rings([A], [0.0], [1.0])
    return RoundFieldLens(
        RingAxialField(rings, "electrostatic", HALF_EXTENT, scale=100 * A), z=0.0
    )


# (what, lens, its profile, height of the ray [a], settings of the solver, expected warning)
# The settings are those of ODESolver.nonparaxial; None stands for the paraxial equations. The
# profile is None where the true error is not computed.
CASES = (
    ("Glaser, close to the axis", glaser, bell, 0.2, {}, "none"),
    ("Glaser, far from the axis", glaser, bell, 0.5, {}, "error"),
    ("  the same at order 5", glaser, bell, 0.5, {"expansion_order": 5}, "none"),
    ("  the same, tolerance 5%", glaser, bell, 0.5, {"field_tolerance": 0.05}, "none"),
    ("  the same, check off", glaser, bell, 0.5, {"field_tolerance": None}, "none"),
    ("  the same, paraxial (no series)", glaser, None, 0.5, None, "none"),
    ("  the same, lens moved to the ray", lambda: glaser(shift=(0.5 * A, 0.0)), None, 0.5, {}, "none"),
    ("Glaser, beyond the radius", glaser, None, 1.5, {}, "radius"),
    ("  the same, check off", glaser, None, 1.5, {"field_tolerance": None}, "radius"),
    ("Function: Gaussian", lambda: analytical(gaussian), gaussian, 0.4, {}, "none"),
    ("Function: flat top, steep edges", lambda: analytical(flat_top), flat_top, 0.4, {}, "error"),
    ("Function: bell, extent 10 a", lambda: analytical(bell), bell, 0.3, {}, "none"),
    ("  the same, beyond its radius", lambda: analytical(bell), None, 1.5, {}, "grows"),
    ("Function: bell cut off at 3 a", lambda: analytical(bell, 3 * A), None, 0.35, {}, "error"),
    ("Charged ring, close to the axis", ring, ring_slope, 0.15, {}, "none"),
    ("Charged ring, far from the axis", ring, ring_slope, 0.7, {}, "error"),
)  # fmt: skip


def trace(lens, height, settings, kinds=KINDS):
    """Trace one ray parallel to the axis, at ``height`` [a]. Returns the kind of warning, which
    is the first of ``kinds`` whose text is in it, the warning, and the z [m] and r [m] of the ray
    at every step."""
    system = OpticalSystem.from_components(lens, Plane(z=HALF_EXTENT, name="end"))
    state = torch.tensor([[height * A, 0.0, 0.0, 0.0]], dtype=torch.float64)
    rays = Rays.from_state(state, z=-HALF_EXTENT, voltage=VOLTAGE)
    if settings is None:
        solver = ODESolver.paraxial(STEPS)
    else:
        defaults = {"integrator": STEPS, "field_tolerance": TOLERANCE}
        solver = ODESolver.nonparaxial(**defaults | settings)
    tracer = RayTracer.from_models(system, rays, solver=solver, verbose=False)
    with warnings.catch_warnings(record=True) as found, torch.no_grad():
        warnings.simplefilter("always")
        path = tracer.trace(record=True).trajectory
    messages = [str(w.message) for w in found]
    found_kinds = [kind for kind, text in kinds.items() if text in "".join(messages)]
    if len(messages) > 1 or (messages and not found_kinds):
        raise RuntimeError(f"unexpected warnings: {messages}")
    kind = found_kinds[0] if found_kinds else "none"
    r = torch.hypot(path.state[:, 0, 0], path.state[:, 0, 2])
    return kind, "".join(messages), path.z, r


def peak(profile) -> float:
    z = torch.linspace(-HALF_EXTENT, HALF_EXTENT, 4001, dtype=torch.float64)
    return float(profile(z).abs().max())


def true_error(field, profile, order, r, z) -> np.ndarray:
    """The error of the cut-off series at the points (r, z), over the peak of the profile."""
    expansion = LaplaceExpansion(field, order=order)
    errors = []
    with torch.no_grad():
        for ri, zi in zip(r, z, strict=True):
            values = profile(zi + 1j * ri * COS)
            exact = torch.stack([(1j * COS * values).mean().real, values.mean().real])
            e, b, _ = expansion.evaluate(ri.reshape(1), torch.zeros_like(ri).reshape(1), zi)
            series = -e if profile is ring_slope else b  # E = -grad(phi)
            errors.append(torch.linalg.vector_norm(series[0, [0, 2]] - exact))
    return torch.stack(errors).numpy() / peak(profile)


def run_cases() -> list[str]:
    """Trace all cases and print a table. Returns the cases whose warning was not the expected."""
    wrong, examples = [], {}
    print(f"{'case':<35} {'r/a':>5} {'true error':>11}  {'expected':<9} {'warning':<9}")
    for what, make, profile, height, settings, expected in CASES:
        lens = make()
        kind, message, z, r = trace(lens, height, settings)
        error = "-"
        if profile is not None:
            near = z.abs() < 3 * A  # farther out the field and its error are small
            order = settings.get("expansion_order", 3)
            error = f"{100 * true_error(lens.field, profile, order, r[near], z[near]).max():.2g}%"
        flag = "" if kind == expected else "  <-- not as expected"
        print(f"{what:<35} {height:5.2f} {error:>11}  {expected:<9} {kind:<9}{flag}")
        if kind != expected:
            wrong.append(what.strip())
        if message:
            examples.setdefault(kind, message)
    for kind, message in examples.items():
        print(f"\nThe {LABEL[kind]}, for example:\n{message}")
    return wrong


def plot_rays(ax) -> None:
    """Rays through the Glaser lens at order 3, and where its field is off by 1%."""
    z = torch.linspace(-2.5 * A, 2.5 * A, 81, dtype=torch.float64)
    r = torch.linspace(0.01 * A, 1.6 * A, 90, dtype=torch.float64)
    rr, zz = (m.reshape(-1) for m in torch.meshgrid(r, z, indexing="ij"))
    field = glaser().field
    with torch.no_grad():
        estimate = LaplaceExpansion(field, order=3).first_omitted(rr, zz)["magnetic"] / B0
    radius = torch.hypot(z, torch.tensor(A, dtype=torch.float64))
    inside = rr < 0.98 * torch.hypot(zz, torch.tensor(A, dtype=torch.float64))
    true = np.full(rr.shape, np.nan)
    true[inside.numpy()] = true_error(field, bell, 3, rr[inside], zz[inside])
    shape = (len(r), len(z))
    estimate = np.where(inside.numpy(), estimate.numpy(), np.nan)
    grid = (z.numpy() / A, r.numpy() / A)
    ax.contour(*grid, estimate.reshape(shape), [TOLERANCE], colors=INK, linewidths=1.6)
    ax.contour(
        *grid, true.reshape(shape), [TOLERANCE], colors=INK, linewidths=1.2, linestyles="dotted"
    )
    ax.plot([], [], color=INK, lw=1.6, label="1% estimated error")
    ax.plot([], [], color=INK, lw=1.2, ls=":", label="1% true error")
    ax.plot(z / A, radius / A, color=INK_2, lw=1.2, ls="--", label="convergence radius")

    seen = set()
    for height in (0.1, 0.2, 0.3, 0.5, 0.65, 0.8, 1.2, 1.4):
        kind, _, z_ray, r_ray = trace(glaser(), height, {})
        label = None if kind in seen else LABEL[kind]
        seen.add(kind)
        ax.plot(z_ray / A, r_ray / A, color=COLOUR[kind], lw=1.4, label=label)
    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(0, 1.6)
    ax.set_xlabel("z / a")
    ax.set_ylabel("distance from the axis r / a")
    ax.set_title("Rays through a Glaser lens, order 3", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.13))


def plot_orders(ax) -> None:
    """The error at the centre of the Glaser lens against r."""
    r = torch.linspace(0.05, 0.98, 120, dtype=torch.float64) * A
    z = torch.zeros_like(r)
    field = glaser().field
    for order, colour in zip((1, 3, 5, 7), ("#9db9dd", "#5f90cc", "#2264bd", "#123a72")):
        with torch.no_grad():
            estimate = LaplaceExpansion(field, order=order).first_omitted(r, z)["magnetic"] / B0
        ax.plot(r / A, estimate, color=colour, lw=1.6, label=f"order {order}")
        ax.plot(r / A, true_error(field, bell, order, r, z), color=colour, lw=1.2, ls=":")
    ax.axhline(TOLERANCE, color=COLOUR["error"], lw=1)
    ax.text(0.98, 0.6 * TOLERANCE, "field_tolerance", color=INK, fontsize=8, ha="right")
    ax.plot([], [], color=INK_2, lw=1.6, label="estimated")
    ax.plot([], [], color=INK_2, lw=1.2, ls=":", label="true")
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_ylim(1e-6, 3)
    ax.set_xlabel("distance from the axis r / a")
    ax.set_ylabel("error of the field / B0")
    ax.set_title("At the centre of the lens", fontsize=10)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13))


def main(output=None):
    wrong = run_cases()
    if wrong:
        sys.exit(f"\nNot the expected warning: {', '.join(wrong)}")
    print(f"\nAll {len(CASES)} traces gave the expected warning, or none.")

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
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), facecolor=SURFACE)
    plot_rays(axes[0])
    plot_orders(axes[1])
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight", facecolor=SURFACE)
        print(f"saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

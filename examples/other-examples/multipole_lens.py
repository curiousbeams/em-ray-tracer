"""Multipole field lenses against the thin kicks they reduce to.

A magnetic multipole of harmonic m with potential a_m(z) r^m cos(m theta) kicks a ray, to first
order in its strength, like a thin ``Multipole(order=m, power=K)`` with

    K = m i (eta / sqrt(phi_hat)) * integral a_m dz.

The factor i is the magnetic force turning the potential's pattern by 90/m degrees.

Left: a quadrupole field (a_2 Gaussian, 3 mm wide, thin focal length 0.2 m). Rays parallel to
the axis, offset along the two diagonals, projected on their own diagonal: the lens focuses
along u = (x + y)/sqrt(2) and defocuses along v = (x - y)/sqrt(2). Solid: the field lens traced
through its expansion; dashed: the thin kick at the lens centre.

Right: a hexapole field acting on a parallel beam (rings of radius up to 0.5 mm), seen at a
plane 0.15 m behind it: each ring turns into a three-fold figure. Dots: the field lens; lines:
the thin hexapole. They part where the deflection inside the lens itself starts to matter.

Run (about 10 s): uv run python examples/other-examples/multipole_lens.py [output.png]
"""

import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from em_ray_tracer import (
    Multipole,
    MultipoleFieldLens,
    ODESolver,
    OpticalSystem,
    Plane,
    Rays,
)
from em_ray_tracer.constants import ETA, get_default_dtype, relativistic_potential
from em_ray_tracer.solvers.params import IntegratorParams

VOLTAGE = 1e4
S = ETA / math.sqrt(relativistic_potential(VOLTAGE))
ZC, WIDTH, HALF = 0.05, 3e-3, 15e-3
Z_OUT = 0.2
SOLVER = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=2e-5))
INK, INK_2, SURFACE, RAY, FIELD = "#121720", "#4a5464", "#ffffff", "#2264bd", "#b9531f"


def gaussian(peak):
    return lambda z: peak * torch.exp(-((z / WIDTH) ** 2))


def thin_power(m: int, peak: float) -> complex:
    """K = m i s integral a_m dz, with integral of the Gaussian = peak * WIDTH * sqrt(pi)."""
    return m * 1j * S * peak * WIDTH * math.sqrt(math.pi)


def trace(component, rays, record=False):
    system = OpticalSystem.from_components(component, Plane(z=Z_OUT, name="out"))
    with torch.no_grad():
        return SOLVER.trace(system, rays, record=record)


def parallel_rays(points) -> Rays:
    state = torch.zeros(len(points), 4, dtype=get_default_dtype())
    state[:, 0] = torch.tensor([p.real for p in points], dtype=get_default_dtype())
    state[:, 2] = torch.tensor([p.imag for p in points], dtype=get_default_dtype())
    return Rays.from_state(state, z=0.0, voltage=VOLTAGE)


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
    fig = plt.figure(figsize=(11.5, 6.4), facecolor=SURFACE)
    outer = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.28)
    lgrid = outer[0].subgridspec(2, 1, height_ratios=[3, 1.1], hspace=0.08)
    left = fig.add_subplot(lgrid[0])
    prof = fig.add_subplot(lgrid[1], sharex=left)  # field profile + thin quad position
    right = fig.add_subplot(outer[1])

    # --- quadrupole: thin focal length 0.2 m
    g2 = 1 / 0.2 / (2 * S * WIDTH * math.sqrt(math.pi))
    profile = gaussian(g2)
    quad = MultipoleFieldLens.from_axial_analytical(
        {2: profile}, "magnetic", z=ZC, half_extent=HALF
    )
    thin_quad = Multipole(2, thin_power(2, g2), z=ZC)
    u, v = complex(1, 1) / math.sqrt(2), complex(1, -1) / math.sqrt(2)
    offsets = [h * 1e-3 for h in (0.25, 0.5, 0.75)]
    rays = parallel_rays([h * d for d in (u, v) for h in offsets])
    field_t = trace(quad, rays, record=True).trajectory
    thin_t = trace(thin_quad, rays, record=True).trajectory
    left.axvspan((ZC - HALF) * 1e3, (ZC + HALF) * 1e3, color=FIELD, alpha=0.08, lw=0)
    for traj, style in ((field_t, "-"), (thin_t, "--")):
        z = traj.z.numpy() * 1e3
        w = (traj.state[..., 0] + 1j * traj.state[..., 2]).numpy()
        for k in range(len(offsets) * 2):
            direction = u if k < len(offsets) else v
            proj = (w[:, k] * np.conj(direction)).real * 1e3
            left.plot(z, proj, style, color=RAY if k < len(offsets) else FIELD, lw=1.1)
    left.plot([], [], "-", color=RAY, label="offset along u: focused")
    left.plot([], [], "-", color=FIELD, label="offset along v: defocused")
    left.plot([], [], "-", color=INK_2, label="field lens")
    left.plot([], [], "--", color=INK_2, label="thin Multipole(2, 2i s ∫a₂)")
    left.legend(frameon=False, fontsize=8, loc="upper left")
    left.set_ylabel("offset along its own diagonal [mm]")
    left.set_title("Magnetic quadrupole field: focusing along the 45° diagonal", fontsize=10)
    left.tick_params(labelbottom=False)
    end_f, end_t = field_t.state[-1], thin_t.state[-1]
    gap = float((end_f[:, [0, 2]] - end_t[:, [0, 2]]).abs().max())
    print(
        f"quadrupole: largest field-lens vs thin-kick difference at z = {Z_OUT} m: "
        f"{gap * 1e6:.2f} um (rays up to {max(offsets) * 1e3} mm off axis)"
    )

    # --- separate panel: a_2(z) of the field lens and the position of the thin quadrupole
    z_lab = torch.linspace(0.0, Z_OUT, 2000, dtype=get_default_dtype())
    with torch.no_grad():  # the lens's own profile: zero outside +-HALF, tapered towards it
        a2 = quad.axial_derivative(2, 0, z_lab)["magnetic"][0]
    prof.axvspan((ZC - HALF) * 1e3, (ZC + HALF) * 1e3, color=FIELD, alpha=0.08, lw=0)
    prof.fill_between(z_lab.numpy() * 1e3, a2.numpy(), color=FIELD, alpha=0.25, lw=0)
    prof.plot(z_lab.numpy() * 1e3, a2.numpy(), color=FIELD, lw=1.3, label="field lens a₂(z)")
    prof.axvline(ZC * 1e3, color=INK, ls="--", lw=1.0)
    prof.plot(
        [ZC * 1e3],
        [g2 * 1.12],
        "v",
        color=INK,
        ms=6,
        clip_on=False,
        label=f"thin quadrupole, z = {ZC * 1e3:.0f} mm",
    )
    prof.set_ylim(0, g2 * 1.3)
    prof.set_xlim(0, Z_OUT * 1e3)
    prof.set_xlabel("z [mm]")
    prof.set_ylabel("a₂(z)")
    prof.legend(frameon=False, fontsize=8, loc="upper right")

    # --- hexapole: a parallel beam turned into three-fold figures
    g3 = 2.0e2
    hexa = MultipoleFieldLens.from_axial_analytical(
        {3: gaussian(g3)}, "magnetic", z=ZC, half_extent=HALF
    )
    thin_hexa = Multipole(3, thin_power(3, g3), z=ZC)
    radii = [r * 1e-3 for r in (0.2, 0.35, 0.5)]
    angles = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    points = [r * complex(math.cos(a), math.sin(a)) for r in radii for a in angles]
    beam = parallel_rays(points)
    at_f = trace(hexa, beam).planes["out"].w.numpy() * 1e3
    at_t = trace(thin_hexa, beam).planes["out"].w.numpy() * 1e3
    for k in range(len(radii)):
        sl = slice(k * len(angles), (k + 1) * len(angles))
        ring_t = np.append(at_t[sl], at_t[sl][:1])
        right.plot(ring_t.real, ring_t.imag, "-", color=INK_2, lw=0.9)
        right.plot(at_f[sl].real, at_f[sl].imag, "o", color=RAY, ms=2.2)
        circle = np.append(np.array(points[sl]), points[sl][0]) * 1e3
        right.plot(circle.real, circle.imag, ":", color=INK_2, lw=0.7)
    right.set_aspect("equal")
    right.set_xlabel("x [mm]")
    right.set_ylabel("y [mm]")
    right.set_title(
        f"Hexapole field: parallel beam at z = {Z_OUT * 1e3:.0f} mm\n"
        "dots: field lens, lines: thin Multipole(3, 3i s ∫a₃), dotted: beam",
        fontsize=10,
    )
    gap3 = np.abs(at_f - at_t).max()
    print(
        f"hexapole: largest field-lens vs thin-kick difference: {gap3 * 1e3:.2f} um "
        f"(figures {np.abs(at_f).max():.3f} mm across)"
    )
    for ax in (left, prof, right):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)

    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight", facecolor=SURFACE)
        print(f"saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

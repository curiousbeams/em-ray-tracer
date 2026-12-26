"""Image rotation in a pair of opposed magnetic lenses, shown in 3D with matplotlib.

A ring of rays, with one marked spoke, travels through two identical Glaser lenses whose
fields are equal but opposite (+B0 then -B0). The first lens rotates the bundle about the
optic axis (the Larmor rotation), the second rotates it back, so the net rotation is zero.
Both lenses focus (focusing goes as B^2, independent of the sign), only the rotation flips.

Orange reference lines in the entrance, mid and exit planes make the rotation readable:
the middle one is turned by the first lens' Larmor angle, the exit one is back at the start.
The paraxial angle, theta = integral of eta B / (2 sqrt(phi_hat)) dz, is printed next to the
angle the traced spoke actually turns through.

Run:  uv run python examples/use-showcase/glaser_3D_example.py [figure.png]
(with a filename the figure is saved instead of shown)

Note: transverse sizes are ~1 mm while the column is ~200 mm long, so z is compressed with
``Z_STRETCH`` to make the rotation visible. The geometry is otherwise exact.
"""

import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from em_ray_tracer.components.field_lenses import RoundFieldLens
from em_ray_tracer.components.thin import Plane
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.rays import Rays
from em_ray_tracer.solvers import IntegratorParams, ODESolver
from em_ray_tracer.system import OpticalSystem
from em_ray_tracer.tracer import RayTracer
from em_ray_tracer.visualization import plot_rays_3d

MM = 1e-3
VOLTAGE = 5e4
B0 = 0.09  # peak axial field magnitude [T]; the second lens has -B0
A = 4 * MM  # Glaser half-width
LENS_Z = (50 * MM, 150 * MM)  # lens centres; each field extends +-10a, so they just touch
Z_MID = 100 * MM  # observation plane between the lenses
Z_END = 200 * MM
RING_RADIUS = 0.8 * MM
N_RING = 24
SPOKE_RADII = np.linspace(0.15, 0.8, 5) * MM  # the marked spoke, along +x
DZ = 2e-4
Z_STRETCH = 0.03  # display compression of z (see module docstring)

RING_COLOR, SPOKE_COLOR = "#2a78d6", "#eb6834"
LENS_COLORS = ("#3b8f5a", "#b5446e")  # +B and -B


def make_rays(points_xy: np.ndarray) -> Rays:
    """Parallel rays (zero slope) starting at the given transverse points [m]."""
    n = len(points_xy)
    state = torch.zeros(n, 4, dtype=get_default_dtype())  # columns: x, x', y, y'
    state[:, 0] = torch.as_tensor(points_xy[:, 0], dtype=get_default_dtype())
    state[:, 2] = torch.as_tensor(points_xy[:, 1], dtype=get_default_dtype())
    return Rays.from_state(state, voltage=VOLTAGE)


def trace(system: OpticalSystem, rays: Rays):
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=DZ))
    return RayTracer.from_models(system, rays, solver=solver, z_end=Z_END, verbose=False).trace(
        record=True
    )


def xy(rays: Rays) -> np.ndarray:
    return np.column_stack([rays.x.detach().numpy(), rays.y.detach().numpy()])


def wrap(angle: float) -> float:
    """Wrap to (-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def spoke_angle(points: np.ndarray, theta: float) -> tuple[float, bool]:
    """Direction of the traced spoke, and whether the image is inverted relative to a pure
    rotation by ``theta`` (a ray that crossed the axis ends up at theta + pi)."""
    measured = math.atan2(points[:, 1].sum(), points[:, 0].sum())
    inverted = abs(wrap(measured - theta)) > math.pi / 2
    return wrap(measured - (math.pi if inverted else 0.0)), inverted


def main(screenshot: str | None = None):
    lenses = [
        RoundFieldLens.glaser(B0=sign * B0, a=A, z=zc, name=f"L{i + 1}")
        for i, (sign, zc) in enumerate(zip((+1.0, -1.0), LENS_Z))
    ]
    system = OpticalSystem.from_components(
        *lenses, Plane(z=Z_MID, name="mid"), Plane(z=Z_END, name="exit")
    )

    # --- the bundles: a ring, and a spoke along +x as the orientation marker ---
    phi = np.linspace(0, 2 * np.pi, N_RING, endpoint=False)
    ring = np.column_stack([RING_RADIUS * np.cos(phi), RING_RADIUS * np.sin(phi)])
    spoke = np.column_stack([SPOKE_RADII, np.zeros_like(SPOKE_RADII)])

    with torch.no_grad():
        ring_trace = trace(system, make_rays(ring))
        spoke_trace = trace(system, make_rays(spoke))

    # --- rotation: paraxial prediction vs. the traced spoke ---
    z0 = float(spoke_trace.initial.z)
    stations = (("mid", Z_MID), ("exit", Z_END))
    thetas = {}
    for name, z in stations:
        with torch.no_grad():
            thetas[name] = float(system.larmor_angle(z0, z, voltage=VOLTAGE))
        angle, inverted = spoke_angle(xy(spoke_trace.planes[name]), thetas[name])
        print(
            f"{name:5s} (z = {z / MM:5.1f} mm): Larmor angle {math.degrees(thetas[name]):+8.2f} deg"
            f" | traced spoke {math.degrees(angle):+8.2f} deg"
            f"{' (image inverted, removed)' if inverted else ''}"
        )

    # --- scene ---
    fig = plt.figure(figsize=(6, 8))
    ax = fig.add_subplot(projection="3d")
    plot_rays_3d(ring_trace, ax=ax, color=RING_COLOR, lw=0.8, alpha=0.8)
    plot_rays_3d(spoke_trace, ax=ax, color=SPOKE_COLOR, lw=2.0)

    # optic axis
    ax.plot([0, 0], [0, 0], [z0, Z_END], color="#52514e", lw=0.8, alpha=0.6)

    # reference spokes, ring end points and outlines in the entrance, mid and exit planes
    planes = (
        (z0, spoke_trace.initial, ring_trace.initial),
        (Z_MID, spoke_trace.planes["mid"], ring_trace.planes["mid"]),
        (Z_END, spoke_trace.planes["exit"], ring_trace.planes["exit"]),
    )
    t = np.linspace(0, 2 * np.pi, 97)
    for z, spoke_rays, ring_rays in planes:
        tip = xy(spoke_rays)[-1]  # the outermost spoke ray
        ax.plot([0, tip[0]], [0, tip[1]], [z, z], color=SPOKE_COLOR, lw=3)
        p = xy(ring_rays)
        ax.scatter(p[:, 0], p[:, 1], np.full(len(p), z), color=RING_COLOR, s=12, depthshade=False)
        circle = RING_RADIUS * np.cos(t), RING_RADIUS * np.sin(t), np.full_like(t, z)
        ax.plot(*circle, color="#52514e", lw=0.6, alpha=0.5)

    # true transverse proportions, z compressed by Z_STRETCH
    spans = [np.ptp(lim) for lim in (ax.get_xlim3d(), ax.get_ylim3d(), ax.get_zlim3d())]
    ax.set_box_aspect((spans[0], spans[1], spans[2] * Z_STRETCH), zoom=1.2)
    ax.view_init(elev=25, azim=-40)
    ticks = (-RING_RADIUS, 0.0, RING_RADIUS)
    ax.set_xticks(ticks, [f"{v / MM:g}" for v in ticks])
    ax.set_yticks(ticks, [f"{v / MM:g}" for v in ticks])
    zticks = np.arange(0.0, Z_END + 1e-9, 50 * MM)
    ax.set_zticks(zticks, [f"{v / MM:g}" for v in zticks])
    ax.set_xlabel("x [mm]")
    ax.set_ylabel("y [mm]")
    ax.set_zlabel("z [mm]", labelpad=8)
    ax.set_title(
        f"Two opposed Glaser lenses (+{B0} T / -{B0} T), a = {A / MM:g} mm, "
        f"{VOLTAGE / 1e3:g} kV\n"
        f"Larmor rotation: {math.degrees(thetas['mid']):+.1f} deg after lens 1, "
        f"{math.degrees(thetas['exit']):+.1f} deg net  (z stretched x{Z_STRETCH:g})",
        fontsize=10,
    )

    if screenshot:
        fig.savefig(screenshot, dpi=150, bbox_inches="tight")
        print(f"saved {screenshot}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

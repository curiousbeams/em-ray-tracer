"""Tilted, off-axis current loop as a FieldLens built from a sampled 3D grid, with static figures.

The field is that of a single circular current loop (radius LOOP_R) whose centre is shifted
off the z axis and whose normal is tilted away from z. Computed by Biot-Savart, so it is an
exact vacuum field (div B = curl B = 0) away from the wire, and it has no rotational symmetry
about z:

  * on the z axis there are Bx and By components (a dipole part), and Bz(z) is not the
    profile of a round lens centred on the axis;
  * |B| on a circle around the axis varies with azimuth, with a mix of orders (dipole,
    quadrupole, ...) whose z-profiles are all different, so it is not one multipole times one
    profile, and not a round Glaser/Schiske lens either.

(Any vacuum field can in principle be expanded in multipoles with z-dependent coefficients,
but it takes many of them with specific, correlated profiles. That is what a sampled 3D map
avoids.)

Produces two PNGs:

  loop_field_slices.png    Three orthogonal mid-plane slices (xy, xz, yz) of the sampled map.
                           Colour = |B|, arrows = in-plane components, circles with a dot/cross
                           = out-of-plane component. Traced rays are overlaid as projections.
                           A fourth panel shows the on-axis profile of every B component.
  loop_accuracy.png        Traced trajectories against a reference, position and slope error
                           along z, and RK4 convergence in dz.

Reference: there is no closed form, so the reference integrates the same z-domain ray equation
(E = 0) with RK4 at a small step, evaluating Biot-Savart directly at every ray position. It
shares the ray equation with the package, so it tests the 3D field representation (grid,
spline, FieldLens, off-axis evaluation) and the integrator, not the equation itself. The
error in the convergence panel therefore stops falling at the interpolation error of the grid.

Conventions: state = [x, x', y, y'], lens-local z = lab z - lens.z,
E in V/m, B in T, map origin relative to the lens centre.

Trajectory sampling: the solver is asked for the end state of the lens only, so the path is
sampled by tracing through lenses built from the first k z-slices of the same map (same
origin, same z) for increasing k.

Run: uv run python examples/other-examples/3D_field.py [--outdir figures]
"""

import argparse
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # static figures only, no windows
import matplotlib.pyplot as plt
import numpy as np
import torch

from em_ray_tracer import ODESolver, Rays
from em_ray_tracer.components.field_lenses import FieldLens
from em_ray_tracer.constants import ETA, get_default_dtype, relativistic_potential
from em_ray_tracer.solvers.params import IntegratorParams

# --------------------------------------------------------------------------- setup
VOLTAGE = 1e4  # V, beam voltage
Z0 = 0.05  # m, lab position of the lens centre
HALF = (15e-3, 15e-3, 6e-2)  # m, half-extent of the box per axis
SHAPE = (41, 41, 101)  # grid points per axis (different per axis so swapped axes would show)
# initial (x', y') of the rays, all starting on axis, at different azimuths
SLOPES = ((0.05, 0.0), (0.0, 0.05), (-0.035, -0.035))
MIN_PTS = 8  # the order-7 spline needs at least 8 points along z
DZ_TRAJ = 1e-4  # m, RK4 step for the trajectory sampling
DZ_SWEEP = (4e-3, 2e-3, 1e-3, 5e-4, 2.5e-4)  # m, step sizes for the convergence panel
DZ_REF = 1e-4  # m, RK4 step of the reference integration
RAY_COLOURS = ("#d95f02", "#7570b3", "#1b9e77")

# the current loop, in lens-local coordinates
MU0 = 4e-7 * math.pi
LOOP_R = 8e-3  # m, loop radius (the wire stays > 8 mm from every grid point)
LOOP_B0 = 0.02  # T, field at the loop centre of the untilted loop: B0 = mu0 I / 2R
LOOP_CENTER = np.array([1.0e-3, -0.8e-3, 0.0])  # m, shifted off the z axis
LOOP_TILT = math.radians(20.0)  # angle between the loop normal and z
LOOP_AZIMUTH = math.radians(0.0)  # direction of that tilt in the xy plane
N_SEG = 720  # straight segments approximating the loop
LOOP_I = 2 * LOOP_R * LOOP_B0 / MU0  # A

S_BEAM = ETA / math.sqrt(relativistic_potential(VOLTAGE))  # eta / sqrt(phi_hat)


# --------------------------------------------------------------------------- the field
def _loop_geometry():
    n = np.array(
        [
            math.sin(LOOP_TILT) * math.cos(LOOP_AZIMUTH),
            math.sin(LOOP_TILT) * math.sin(LOOP_AZIMUTH),
            math.cos(LOOP_TILT),
        ]
    )
    e1 = np.cross([0.0, 1.0, 0.0], n)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)  # e1 x e2 = n: current runs counter-clockwise about n
    phi = (np.arange(N_SEG) + 0.5) * 2 * math.pi / N_SEG  # segment midpoints
    c, s = np.cos(phi)[:, None], np.sin(phi)[:, None]
    pts = LOOP_CENTER + LOOP_R * (c * e1 + s * e2)
    dl = LOOP_R * (2 * math.pi / N_SEG) * (-s * e1 + c * e2)
    return pts, dl


_PTS, _DL = _loop_geometry()


def b_exact(p, chunk=1000):
    """Biot-Savart field [T] of the loop at points p (M, 3), lens-local coordinates [m]."""
    p = np.atleast_2d(p)
    out = np.empty_like(p, dtype=float)
    for i in range(0, len(p), chunk):
        d = p[i : i + chunk, None, :] - _PTS[None]  # (m, N, 3) from segment to point
        r3 = np.linalg.norm(d, axis=-1) ** 3
        out[i : i + chunk] = (np.cross(_DL[None], d) / r3[..., None]).sum(axis=1)
    return MU0 * LOOP_I / (4 * math.pi) * out


def make_map():
    axes = [torch.linspace(-h, h, n, dtype=get_default_dtype()) for h, n in zip(HALF, SHAPE)]
    origin = tuple(float(a[0]) for a in axes)
    spacing = tuple(float(a[1] - a[0]) for a in axes)
    grid = np.meshgrid(*[a.numpy() for a in axes], indexing="ij")
    pts = np.stack(grid, axis=-1).reshape(-1, 3)
    B = torch.from_numpy(b_exact(pts).reshape(*SHAPE, 3)).to(get_default_dtype())
    E = torch.zeros(*SHAPE, 3, dtype=get_default_dtype())
    return E, B, origin, spacing


def symmetry_report():
    """Numbers that show the field is not rotationally symmetric about z."""
    on_axis = b_exact(np.array([[0.0, 0.0, 0.0]]))[0]
    print(
        f"on axis at z = 0: Bx = {on_axis[0] * 1e3:+.3f} mT, By = {on_axis[1] * 1e3:+.3f} mT, "
        f"Bz = {on_axis[2] * 1e3:+.3f} mT  (a rotationally symmetric field has Bx = By = 0)"
    )
    r = 3e-3
    phi = np.linspace(0, 2 * math.pi, 73)[:-1]
    ring = np.stack([r * np.cos(phi), r * np.sin(phi), np.zeros_like(phi)], axis=-1)
    mag = np.linalg.norm(b_exact(ring), axis=-1)
    print(
        f"|B| on a r = {r * 1e3:.0f} mm ring at z = 0: {mag.min() * 1e3:.3f} .. "
        f"{mag.max() * 1e3:.3f} mT, azimuthal variation {(mag.max() - mag.min()) / mag.mean():.1%}"
    )


# --------------------------------------------------------------------------- tracing
def make_lens(E, B, origin, spacing, nz_used=None):
    """FieldLens from the (optionally z-truncated) map, clamped outside the grid."""
    if nz_used is not None:
        E, B = E[:, :, :nz_used], B[:, :, :nz_used]
    print("make lens")
    return FieldLens.from_3D_samples(
        E, B, origin, spacing, z=Z0, B_kwargs={"extrapolate": "clamp", "interpolate": True}
    )


def solver(dz):
    return ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=dz))


def initial_state():
    return torch.tensor([[0.0, sx, 0.0, sy] for sx, sy in SLOPES], dtype=get_default_dtype())


def trace(lens, dz):
    rays = Rays.from_state(initial_state(), z=float(lens.z_start), voltage=VOLTAGE)
    with torch.no_grad():
        out, _, _ = solver(dz).propagate(lens, rays)
    return out


def final_arrays(out):
    return np.stack([out.x.numpy(), out.xp.numpy(), out.y.numpy(), out.yp.numpy()], axis=-1)


def _rhs(z, state):
    """d/dz of [x, x', y, y'] for E = 0, Biot-Savart evaluated at the ray positions."""
    x, xp, y, yp = state.T
    p = np.stack([x, y, np.full_like(x, z)], axis=-1)
    bx, by, bz = b_exact(p).T
    w = np.sqrt(1 + xp**2 + yp**2)
    dxp = S_BEAM * w * (by * (1 + xp**2) - bz * yp - xp * yp * bx)
    dyp = -S_BEAM * w * (bx * (1 + yp**2) - bz * xp - xp * yp * by)
    return np.stack([xp, dxp, yp, dyp], axis=-1)


def reference_path(z_nodes, dz=DZ_REF):
    """States (len(z_nodes), n_rays, 4) at the lens-local z_nodes, by RK4 of the ray equation
    with directly evaluated Biot-Savart fields. z_nodes[0] is the start."""
    state = initial_state().numpy().copy()
    out = [state.copy()]
    for z_a, z_b in zip(z_nodes[:-1], z_nodes[1:]):
        n = max(1, math.ceil((z_b - z_a) / dz - 1e-9))
        h = (z_b - z_a) / n
        z = z_a
        for _ in range(n):
            k1 = _rhs(z, state)
            k2 = _rhs(z + h / 2, state + h / 2 * k1)
            k3 = _rhs(z + h / 2, state + h / 2 * k2)
            k4 = _rhs(z + h, state + h * k3)
            state = state + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            z += h
        out.append(state.copy())
    return np.stack(out)


def sample_trajectory(E, B, origin, spacing, z_start_local):
    """States (n_z, n_rays, 4) at the lens-local z positions zs, by tracing growing sub-lenses."""
    nz = SHAPE[2]
    ks = sorted(set(range(MIN_PTS, nz + 1, 2)) | {nz})
    zs, states = [z_start_local], [initial_state().numpy()]
    for k in ks:
        lens_k = make_lens(E, B, origin, spacing, nz_used=k)
        states.append(final_arrays(trace(lens_k, DZ_TRAJ)))
        zs.append(float(lens_k.z_end) - Z0)
    return np.array(zs), np.stack(states)


# --------------------------------------------------------------------------- figure 1
# arrow sizing (inches): length = MIN + (MAX - MIN) * (|B_inplane| / max)^GAMMA
ARROW_MAX = 0.20  # longest arrow
ARROW_MIN = 0.07  # shortest drawn arrow, long enough to keep a full head
ARROW_GAMMA = 0.4  # < 1 compresses strong fields; 1 would be linear
ARROW_MIN_FRAC = 0.000002  # no arrow where the in-plane field is below this fraction of the max
ARROW_SHAFT = 0.010  # shaft width in inches; head sizes below are multiples of it


def _arrow_vectors(comp_h, comp_v):
    """In-plane components rescaled to arrow lengths (inches) that grow only as |B|^gamma,
    so field-heavy regions get relatively shorter arrows. Direction is unchanged."""
    mag = np.hypot(comp_h, comp_v)
    ref = mag.max()
    length = ARROW_MIN + (ARROW_MAX - ARROW_MIN) * (mag / ref) ** ARROW_GAMMA
    scale = np.divide(length, mag, out=np.zeros_like(mag), where=mag > 0)
    u, w = comp_h * scale, comp_v * scale
    hidden = mag < ARROW_MIN_FRAC * ref
    return np.ma.masked_where(hidden, u), np.ma.masked_where(hidden, w)


def _bmag(B):
    return np.sqrt((B**2).sum(-1))


def _out_of_plane_markers(ax, H, V, comp, thresh):
    """Circle with dot (towards viewer) or cross (away) where the out-of-plane part is large."""
    sel = np.abs(comp) > thresh
    if not sel.any():
        return
    pos, neg = sel & (comp > 0), sel & (comp < 0)
    for mask, marker in ((pos, "."), (neg, "x")):
        ax.scatter(H[mask], V[mask], s=95, facecolors="none", edgecolors="0.25", linewidths=0.8)
        ax.scatter(H[mask], V[mask], s=18, c="0.25", marker=marker, linewidths=0.8)


def _slice_panel(ax, field_B, plane, axes_mm, idx, rays_mm, vmax, stride):
    """plane in {'xy', 'xz', 'yz'}: draw |B| and the in-plane arrows of the slice through idx."""
    x, y, z = axes_mm
    if plane == "xy":
        sub = field_B[:, :, idx[2], :]  # (nx, ny, 3)
        mag, (h, v) = _bmag(sub).T, (x, y)  # rows = y, cols = x
        comp_h, comp_v, comp_out = sub[..., 0].T, sub[..., 1].T, sub[..., 2].T
        labels = ("x [mm]", "y [mm]")
        title = f"xy slice at z = {z[idx[2]]:.1f} mm"
        ray_h, ray_v = rays_mm["x"], rays_mm["y"]
    elif plane == "xz":
        sub = field_B[:, idx[1], :, :]  # (nx, nz, 3); rows = x, cols = z
        mag, (h, v) = _bmag(sub), (z, x)
        comp_h, comp_v, comp_out = sub[..., 2], sub[..., 0], sub[..., 1]
        labels = ("z [mm]", "x [mm]")
        title = f"xz slice at y = {y[idx[1]]:.1f} mm"
        ray_h, ray_v = rays_mm["z"], rays_mm["x"]
    else:
        sub = field_B[idx[0], :, :, :]  # (ny, nz, 3); rows = y, cols = z
        mag, (h, v) = _bmag(sub), (z, y)
        comp_h, comp_v, comp_out = sub[..., 2], sub[..., 1], sub[..., 0]
        labels = ("z [mm]", "y [mm]")
        title = f"yz slice at x = {x[idx[0]]:.1f} mm"
        ray_h, ray_v = rays_mm["z"], rays_mm["y"]

    im = ax.imshow(
        mag,
        origin="lower",
        extent=[h[0], h[-1], v[0], v[-1]],
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=vmax,
    )

    H, V = np.meshgrid(h, v)
    sl = (slice(None, None, stride[1]), slice(None, None, stride[0]))  # rows (v), cols (h)
    in_plane = np.hypot(comp_h, comp_v)
    if in_plane.max() > 0.05 * vmax:  # arrows only if there is an in-plane field to show
        u_arrow, v_arrow = _arrow_vectors(comp_h, comp_v)
        ax.quiver(
            H[sl],
            V[sl],
            u_arrow[sl],
            v_arrow[sl],
            color="0.15",
            angles="uv",
            scale_units="inches",
            scale=1.0,
            units="inches",  # shaft width in inches, so heads don't depend on the axes size
            width=ARROW_SHAFT,
            headwidth=3.5,
            headlength=4.5,
            headaxislength=4.0,
            minshaft=1,
            minlength=0,  # never collapse a short arrow into a hexagon
            pivot="mid",
        )

    _out_of_plane_markers(ax, H[sl], V[sl], comp_out[sl], 0.5 * vmax)
    for i, c in enumerate(RAY_COLOURS):
        ax.plot(ray_h[:, i], ray_v[:, i], color=c, lw=1.6, label=f"ray {i + 1}")
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_title(title, fontsize=10)
    return im


def figure_slices(E, B, origin, spacing, zs, traj, path, dpi):
    B_np = B.numpy()
    axes_mm = [(origin[i] + spacing[i] * np.arange(SHAPE[i])) * 1e3 for i in range(3)]
    idx = tuple(n // 2 for n in SHAPE)
    vmax = 1.1 * float(_bmag(B_np).max())
    rays_mm = {
        "z": np.repeat((zs * 1e3)[:, None], len(SLOPES), axis=1),
        "x": traj[..., 0] * 1e3,
        "y": traj[..., 2] * 1e3,
    }

    fig, ax = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    im = _slice_panel(ax[0, 0], B_np, "xz", axes_mm, idx, rays_mm, vmax, (3, 2))
    _slice_panel(ax[0, 1], B_np, "yz", axes_mm, idx, rays_mm, vmax, (3, 2))
    _slice_panel(ax[1, 0], B_np, "xy", axes_mm, idx, rays_mm, vmax, (2, 2))
    ax[1, 0].set_aspect("equal")
    ax[0, 0].legend(loc="upper right", fontsize=8, ncol=3)
    cb = fig.colorbar(im, ax=ax[:2, :2], shrink=0.6, pad=0.01)
    cb.set_label("|B| [T]")

    # on-axis profile of every field component along z
    ix, iy = idx[0], idx[1]
    z_mm = axes_mm[2]
    for j, (name, ls) in enumerate((("Bx", "-"), ("By", "--"), ("Bz", "-"))):
        ax[1, 1].plot(
            z_mm, B_np[ix, iy, :, j] * 1e3, ls, label=f"{name} on z axis", lw=2 - 0.5 * (j < 2)
        )
    ax[1, 1].set_xlabel("z [mm]")
    ax[1, 1].set_ylabel("B [mT]")
    ax[1, 1].set_title("field on the z axis (Bx, By would vanish if round)", fontsize=10)
    ax[1, 1].legend(fontsize=8)
    ax[1, 1].grid(alpha=0.3)

    fig.suptitle(
        f"Sampled 3D map {SHAPE[0]}x{SHAPE[1]}x{SHAPE[2]}: current loop R = {LOOP_R * 1e3:.0f} mm, "
        f"shifted ({LOOP_CENTER[0] * 1e3:.1f}, {LOOP_CENTER[1] * 1e3:.1f}) mm, "
        f"tilted {math.degrees(LOOP_TILT):.0f} deg; mid-plane slices with ray projections",
        fontsize=11,
    )
    if path is not None:
        fig.savefig(path, dpi=dpi)
        plt.close(fig)


# --------------------------------------------------------------------------- figure 2
def figure_accuracy(E, B, origin, spacing, zs, traj, path, dpi):
    z_start_local = zs[0]
    z_fine = np.linspace(zs[0], zs[-1], 301)
    exact_fine = reference_path(z_fine)  # (301, n_rays, 4)
    exact = reference_path(zs)  # (n_z, n_rays, 4)

    pos_err = np.hypot(traj[..., 0] - exact[..., 0], traj[..., 2] - exact[..., 2])
    slope_err = np.hypot(traj[..., 1] - exact[..., 1], traj[..., 3] - exact[..., 3])

    # RK4 convergence at the full lens length, against the reference at the lens exit
    lens = make_lens(E, B, origin, spacing)
    ref = exact[-1]  # (n_rays, 4); zs[-1] is the lens exit
    err_pos, err_slope = [], []
    for dz in DZ_SWEEP:
        fin = final_arrays(trace(lens, dz))
        err_pos.append(np.hypot(fin[:, 0] - ref[:, 0], fin[:, 2] - ref[:, 2]).max())
        err_slope.append(np.hypot(fin[:, 1] - ref[:, 1], fin[:, 3] - ref[:, 3]).max())

    labels = [f"slope ({sx:+.3f}, {sy:+.3f})" for sx, sy in SLOPES]
    fig, ax = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)

    a = ax[0, 0]
    zf = z_fine * 1e3
    for i, c in enumerate(RAY_COLOURS):
        a.plot(zf, exact_fine[:, i, 0] * 1e3, color=c, lw=1.2, label=labels[i])
        a.plot(zf, exact_fine[:, i, 2] * 1e3, color=c, lw=1.2, ls="--")
        a.plot(zs * 1e3, traj[:, i, 0] * 1e3, "o", color=c, ms=3.5, mfc="none")
        a.plot(zs * 1e3, traj[:, i, 2] * 1e3, "s", color=c, ms=3.5, mfc="none")
    a.set_xlabel("z [mm]")
    a.set_ylabel("x, y [mm]")
    a.set_title("traced (markers: o = x, s = y) vs reference (solid = x, dashed = y)", fontsize=10)
    a.legend(fontsize=8)
    a.grid(alpha=0.3)

    a = ax[0, 1]
    for i, c in enumerate(RAY_COLOURS):
        a.semilogy(
            zs[1:] * 1e3, np.maximum(pos_err[1:, i], 1e-18) * 1e6, color=c, label=f"ray {i + 1}"
        )
    a.set_xlabel("z [mm]")
    a.set_ylabel("position error [um]")
    a.set_title(f"|r_traced - r_ref|, RK4 dz = {DZ_TRAJ * 1e3:.2f} mm", fontsize=10)
    a.legend(fontsize=8)
    a.grid(alpha=0.3, which="both")

    a = ax[1, 0]
    for i, c in enumerate(RAY_COLOURS):
        a.semilogy(
            zs[1:] * 1e3, np.maximum(slope_err[1:, i], 1e-18), color=c, label=f"ray {i + 1}"
        )
    a.set_xlabel("z [mm]")
    a.set_ylabel("slope error")
    a.set_title("|slope_traced - slope_ref| along z", fontsize=10)
    a.legend(fontsize=8)
    a.grid(alpha=0.3, which="both")

    a = ax[1, 1]
    dzs = np.array(DZ_SWEEP)
    a.loglog(dzs * 1e3, err_pos, "o-", label="final position error [m]")
    a.loglog(dzs * 1e3, err_slope, "s-", label="final slope error")
    a.loglog(dzs * 1e3, err_pos[0] * (dzs / dzs[0]) ** 4, "k:", label="dz$^4$ reference")
    a.set_xlabel("RK4 step dz [mm]")
    a.set_ylabel("error at lens exit")
    a.set_title("convergence with step size (floor = grid interpolation error)", fontsize=10)
    a.legend(fontsize=8)
    a.grid(alpha=0.3, which="both")

    fig.suptitle(
        f"Tilted off-axis current loop, {VOLTAGE / 1e3:.0f} kV, path of "
        f"{(zs[-1] - z_start_local) * 1e3:.0f} mm; reference = RK4 dz = {DZ_REF * 1e3:.1f} mm "
        "with direct Biot-Savart",
        fontsize=11,
    )
    if path is not None:
        fig.savefig(path, dpi=dpi)
        plt.close(fig)

    print(f"{'dz [mm]':>10} {'position err [m]':>18} {'slope err':>12}")
    for dz, ep, es in zip(DZ_SWEEP, err_pos, err_slope):
        print(f"{dz * 1e3:10.3f} {ep:18.3e} {es:12.3e}")
    print(f"max position error along path (dz={DZ_TRAJ * 1e3:.2f} mm): {pos_err.max():.3e} m")


# --------------------------------------------------------------------------- main
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default=None, help="write the figures here (default: show)")
    parser.add_argument("--dpi", type=int, default=160)
    args = parser.parse_args()
    out = Path(args.outdir) if args.outdir else None
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)

    print(f"loop current {LOOP_I:.0f} A-turns, peak |B| at centre {LOOP_B0 * 1e3:.0f} mT")
    symmetry_report()

    E, B, origin, spacing = make_map()
    lens = make_lens(E, B, origin, spacing)
    z_start_local = float(lens.z_start) - Z0
    zs, traj = sample_trajectory(E, B, origin, spacing, z_start_local)

    figure_slices(E, B, origin, spacing, zs, traj, out and out / "loop_field_slices.png", args.dpi)
    figure_accuracy(E, B, origin, spacing, zs, traj, out and out / "loop_accuracy.png", args.dpi)
    if out is None:
        plt.show()
    else:
        print(f"wrote figures to {out.resolve()}")


if __name__ == "__main__":
    main()

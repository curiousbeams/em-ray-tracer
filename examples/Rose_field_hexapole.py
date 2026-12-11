"""Hybrid hexapole corrector with finite-length hexapole *fields* (MultipoleFieldLens).

Probe-forming column at 200 kV, z down:
  point source (z = 0) -> collimator C -> hexapole H1 -> transfer doublet TL1, TL2 (TL2
  reversed, so their Larmor rotations cancel) -> hexapole H2 -> objective OL -> probe.

Same corrector as ``hexapole_corrector.py``, but each hexapole is one ``MultipoleFieldLens``
(a magnetic m = 3 harmonic with a flat-top axial strength, smoothly tapered at both ends)
instead of ``n`` thin kicks. A ``MultipoleFieldLens`` cannot overlap other components, and the
Glaser lenses extend to +-10a, so the column is spaced out until every extent is free of the
others (see LENSES, H1_Z, H2_Z below). The optics are the same as before: the transfer lens
strength is solved so that H1's centre is imaged onto H2 (now with 65 mm instead of 40 mm
between each hexapole and its transfer lens, so the lenses are weaker).

Hexapole strength. The thin-kick convention is d(omega) = -K conj(w)^2 (omega = x' + i y',
w = x + i y). A magnetic hexapole with scalar potential
    phi_b = a3 r^3 cos(3 theta) + b3 r^3 sin(3 theta) = Re[(a3 - i b3) w^3]
(B = +grad phi_b) gives, for an electron, d(omega)/dz = -i (e/p) (Bx + i By)
= -3 i sqrt(Q) conj(c) conj(w)^2 with c = a3 - i b3 and sqrt(Q) = e/p. Integrating over the
(equivalent hard-edge) length L, the field that reproduces a thin kick K is
    conj(c) = -i K / (3 sqrt(Q) L).
So K keeps its meaning as the *integrated* strength, and the thin, 20 mm and 40 mm columns can
share the same K. (Only the sign / orientation of this map could differ from the package's
internal convention; the design below solves orientation and scale from fits, so it is
insensitive to that.)

The A2 cancellation is solved as a real-linear 2x2 problem in (Re K2, Im K2), and the common
scale is then set so that C30 vanishes for the 40 mm hexapoles.

Run: uv run python examples/hexapole_corrector_field.py [output.png]
"""

import cmath
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from em_ray_tracer import AberrationBasis, OpticalSystem, Plane, Rays, RayTracer, RoundFieldLens
from em_ray_tracer.aberrations.coefficients import AberrationCoefficients
from em_ray_tracer.components.field_lenses import MultipoleFieldLens
from em_ray_tracer.components.thin import Multipole
from em_ray_tracer.constants import DTYPE, ETA, relativistic_potential
from em_ray_tracer.rays import X
from em_ray_tracer.solvers.ode import ODESolver
from em_ray_tracer.solvers.params import IntegratorParams
from em_ray_tracer.visualization import plot_rays

MM = 1e-3
VOLTAGE = 200e3
Q = ETA**2 / relativistic_potential(VOLTAGE)  # (e/p)^2: r'' = -(Q B^2 / 4) r in the Larmor frame
DZ = 20e-6
SOURCE_ANGLE = 3e-3  # source semi-angle [rad]
ORDER_HEXAPOLE = 3

# name: (centre, half-width a) [m]. Glaser extent is +-10a, so these are the occupied ranges:
#   C 5..65, TL1 115..195, TL2 195..275, OL 325..385  (mm)
# leaving 65..115 for H1 and 275..325 for H2 (50 mm windows).
LENSES = {
    "C":   (35 * MM, 3 * MM),
    "TL1": (155 * MM, 4 * MM),
    "TL2": (285 * MM, 4 * MM),   # was 235: separation 2f = 130 mm
    "OL":  (410 * MM, 3 * MM),   # was 355: pushed back to clear H2's window
}
CROSSOVER = 220 * MM             # midpoint of TL1/TL2 = TL1's back focal plane (was 195)
H1_Z, H2_Z = 90 * MM, 350 * MM   # 65 mm either side of the doublet (H2 was 300)
OL_TARGET = 412.5 * MM           # OL centre + 2.5 mm, as before
Z_END = 425 * MM                 # was 365
OL_START = LENSES["OL"][0] - 10 * LENSES["OL"][1]  # Glaser extent is +-10a: 325 mm
PROBE_DOMAIN = (OL_START, Z_END)
LENGTH = 40 * MM  # hexapole length (equivalent hard-edge length)
TAPER = 0.2  # fraction of the half extent over which the hexapole strength is tapered to zero

INK, INK_2, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"
RAY = "#2a78d6"
HEXAPOLE = "#eb6834"


# region --- design: paraxial radial equation on the summed field ---


def unit_profiles(z):
    """Each lens's tapered axial B per tesla of B0 at z (TL2's sign included)."""
    out = {}
    for name, (zc, a) in LENSES.items():
        sign = -1.0 if name == "TL2" else 1.0
        lens = RoundFieldLens.glaser(B0=sign, a=a, z=zc)
        with torch.no_grad():
            out[name] = lens.axial_derivative(0, z)["magnetic"]
    return out


def radial(B0, z0, z1, r0, rp0, n=12000):
    """RK4 of r'' = -(Q B^2 / 4) r from z0 to z1, batched over any tensor entry of B0. The
    profiles are tabulated once on the half-step grid."""
    h = (z1 - z0) / n
    grid = z0 + (h / 2) * torch.arange(2 * n + 1, dtype=DTYPE)
    unit = unit_profiles(grid)
    b = sum(B0[name] * unit[name].unsqueeze(-1) for name in LENSES)  # (2n + 1, batch)
    accel = -(Q * b * b / 4)
    batch = next((v for v in B0.values() if torch.is_tensor(v)), torch.zeros(1, dtype=DTYPE))
    r = torch.full_like(batch, r0)
    rp = torch.full_like(batch, rp0)
    for i in range(n):
        a0, a1, a2 = accel[2 * i], accel[2 * i + 1], accel[2 * i + 2]
        k1r, k1v = rp, a0 * r
        k2r, k2v = rp + h / 2 * k1v, a1 * (r + h / 2 * k1r)
        k3r, k3v = rp + h / 2 * k2v, a1 * (r + h / 2 * k2r)
        k4r, k4v = rp + h * k3v, a2 * (r + h * k3r)
        r = r + h / 6 * (k1r + 2 * k2r + 2 * k3r + k4r)
        rp = rp + h / 6 * (k1v + 2 * k2v + 2 * k3v + k4v)
    return r, rp


def first_root(f, lo, hi, rounds=4, batch=40):
    """The first sign change of f over [lo, hi], refined by batched grids (f takes a tensor)."""
    for _ in range(rounds):
        grid = torch.linspace(lo, hi, batch, dtype=DTYPE)
        v = f(grid)
        k = int(torch.nonzero(torch.sign(v) != torch.sign(v[0]))[0])
        lo, hi = float(grid[k - 1]), float(grid[k])
    return (lo + hi) / 2


def design(iterations=3):
    # Transfer doublet: H1 sits d = 65 mm before TL1, so the telescopic imaging of H1 onto H2
    # needs f ~ 65 mm, i.e. B0 ~ 0.17 T (it was 0.21 T for d = 40 mm).
    B0 = {"C": 0.26, "TL1": 0.17, "TL2": 0.17, "OL": 1.056}
    for _ in range(iterations):
        B0["C"] = first_root(
            lambda g: radial({**B0, "C": g}, 0.0, H1_Z, 0.0, 1.0)[1], 0.18, 0.35
        )
        tl = first_root(
            lambda g: radial({**B0, "TL1": g, "TL2": g}, H1_Z, H2_Z, 0.0, 1.0)[0], 0.1, 0.3
        )
        B0["TL1"] = B0["TL2"] = tl
        B0["OL"] = first_root(lambda g: radial({**B0, "OL": g}, 0.0, OL_TARGET, 0.0, 1.0)[0], 0.9, 1.2)
    return B0


# endregion --- design ---


def lenses(B0):
    out = []
    for name, (zc, a) in LENSES.items():
        sign = -1.0 if name == "TL2" else 1.0
        out.append(RoundFieldLens.glaser(B0=sign * B0[name], a=a, z=zc, name=name))
    return out


def hexapole_field(K, centre, length, name):
    """One magnetic hexapole MultipoleFieldLens whose integrated strength equals the thin kick K.

    The axial strength is a constant over the core, and the lens's own taper (smoothstep over the
    outer TAPER fraction of the half extent) takes it to zero at the ends. The equivalent
    hard-edge length of that window is half * (2 - TAPER), which we set to ``length``.
    """
    half = length / (2 - TAPER)
    conj_c = -1j * complex(K) / (3 * math.sqrt(Q) * length)  # conj(a3 - i b3)
    c = conj_c.conjugate()
    a3, b3 = c.real, -c.imag  # phi_b = a3 r^3 cos(3t) + b3 r^3 sin(3t)

    # `+ 0.0 * z` ties the constant to z so that z-derivatives (all zero) are well defined.
    def normal(z):
        return a3 + 0.0 * z

    def skew(z):
        return b3 + 0.0 * z

    return MultipoleFieldLens.from_axial_analytical(
        {ORDER_HEXAPOLE: (normal, skew)},
        fieldkind="magnetic",
        z=centre,
        half_extent=half,
        taper=TAPER,
        name=name,
    )


def hexapole(K, centre, length, label):
    """A thin kick for length 0, otherwise a finite-length hexapole field."""
    if K == 0:
        return []
    if length <= 0:
        return [Multipole(ORDER_HEXAPOLE, K, z=centre, name=label)]
    return [hexapole_field(K, centre, length, label)]


def column(B0, K1=0, K2=0, length=LENGTH, probe_z=None):
    planes = [Plane(z=CROSSOVER, name="crossover")]
    if probe_z is not None:
        planes.append(Plane(z=probe_z, name="probe"))
    return OpticalSystem.from_components(
        *lenses(B0),
        *hexapole(K1, H1_Z, length, "H1"),
        *hexapole(K2, H2_Z, length, "H2"),
        *planes,
    )


PARAXIAL = ODESolver.paraxial(IntegratorParams.RK4(dz=DZ))
SOLVER = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=DZ))
BASIS = AberrationBasis.axial(order=5)
FIT_RAYS = Rays.from_cone(semiangle=SOURCE_ANGLE, n_azimuthal=24, n_shells=6, voltage=VOLTAGE)

FOCUS_RAYS = Rays.from_disk(semiangle=SOURCE_ANGLE, num_rays=300, voltage=VOLTAGE)

def refine_k2(B0, ref, length, probe_z, K1, K2, steps=3):
    """Newton iteration on A2 = 0 at the real strength and probe plane."""
    def a2(k):
        system = column(B0, K1, k, length, probe_z)
        return complex(fit(system, ref, probe_z)["probe"]["C23"])

    for _ in range(steps):
        h = 1e-3 * abs(K2)
        f0, fr, fi = a2(K2), a2(K2 + h), a2(K2 + 1j * h)
        J = np.array([[(fr - f0).real, (fi - f0).real],
                      [(fr - f0).imag, (fi - f0).imag]]) / h
        dx, dy = np.linalg.solve(J, [-f0.real, -f0.imag])
        K2 += complex(dx, dy)
    return K2

def find_probe(system):
    """z of least RMS spot size between the start of OL and the end of the system."""
    with torch.no_grad():
        trace = RayTracer.from_models(
            system, FOCUS_RAYS, solver=SOLVER, z_end=Z_END, verbose=False
        ).trace(record=True)
    z, _ = trace.trajectory.least_rms(PROBE_DOMAIN)
    z = float(z)
    if min(z - PROBE_DOMAIN[0], PROBE_DOMAIN[1] - z) < DZ:
        raise RuntimeError(f"least-RMS plane at the domain edge: z = {z / MM:.3f} mm")
    return z

def references(B0, probe_z):
    """Image rotation and slope scale at each plane, from one paraxial ray: arg and modulus of
    omega_plane / omega_source. The rotation is the full angle (inversion included), so a
    positive Cs fits as a positive C30."""
    one = Rays.from_state(torch.tensor([[0, 1e-5, 0, 0]], dtype=DTYPE), voltage=VOLTAGE)
    with torch.no_grad():
        trace = PARAXIAL.trace(column(B0, probe_z=probe_z), one, z_end=Z_END)
    out = {}
    for plane in ("crossover", "probe"):
        at = trace.planes[plane]
        omega = complex(float(at.xp[0]), float(at.yp[0])) / 1e-5
        spot = float(torch.hypot(at.x, at.y)[0]) / 1e-5
        out[plane] = (cmath.phase(omega), abs(omega), spot)
    return out


def fit(system, ref, probe_z, rays=FIT_RAYS):
    """Coefficients at the crossover and the probe, referred to the slopes there."""
    with torch.no_grad():
        trace = RayTracer.from_models(
            system, rays, solver=SOLVER, z_end=probe_z, verbose=False
        ).trace()
    out = {}
    for plane in ("crossover", "probe"):
        rotation, scale, _ = ref[plane]
        c = AberrationCoefficients.from_rays(
            BASIS, trace.initial, trace.planes[plane], rotation=torch.tensor(rotation, dtype=DTYPE)
        )
        out[plane] = c.rescaled(slope_scale=scale)
    return out


def solve_corrector(B0, ref, length, probe_z):
    unit = 1e3

    def a2(K1, K2):
        system = column(B0, K1, K2, length, probe_z)
        return complex(fit(system, ref, probe_z)["probe"]["C23"])

    a1, ar, ai = a2(unit, 0), a2(0, unit), a2(0, 1j * unit)
    mat = np.array([[ar.real, ai.real], [ar.imag, ai.imag]])
    x, y = np.linalg.solve(mat, np.array([-a1.real, -a1.imag]))
    return complex(x, y)


def main(output=None):
    B0 = design()
    print("lens B0 [T]:", {k: round(v, 5) for k, v in B0.items()})
    z0 = find_probe(column(B0))
    ref = references(B0, z0)
    for plane, (rot, scale, spot) in ref.items():
        print(
            f"{plane:9s}: rotation {rot:+.4f} rad, slope scale {scale:.4f}, "
            f"paraxial spot / source slope {spot:.1e} m (0 at an exact image)"
        )
    round_only = fit(column(B0, probe_z=z0), ref, z0)
    c0 = float(round_only["probe"]["C30"])
    k2 = {LENGTH: solve_corrector(B0, ref, LENGTH, z0)}
    t1 = 1e4
    system1 = column(B0, t1, t1 * k2[LENGTH], LENGTH, z0)
    c1 = float(fit(system1, ref, z0)["probe"]["C30"])
    t_star = t1 * math.sqrt(c0 / (c0 - c1))
    print(
        f"probe C30: round lenses {c0 / MM:+.4f} mm; with K = {t1:.0e}: {c1 / MM:+.4f} mm "
        f"-> K* = {t_star:.4g} m^-2, H2/H1 = {abs(k2[LENGTH]):.4f} at "
        f"{math.degrees(cmath.phase(k2[LENGTH])) / 3:+.2f} deg"
    )

    configs = [
        ("No corrector", dict()),
        ("H1 only, 40 mm", dict(K1=t_star, length=LENGTH)),
        ("H1 + H2, thin", dict(length=0.0)),
        ("H1 + H2, 20 mm", dict(length=20 * MM)),
        ("H1 + H2, 40 mm", dict(length=LENGTH)),
    ]
    rows = []
    for title, spec in configs:
        if "K1" not in spec and title != "No corrector":
            key = spec["length"]
            if key not in k2:
                k2[key] = solve_corrector(B0, ref, key, z0)
            spec = dict(spec, K1=t_star, K2=t_star * k2[key])
        probe_z = find_probe(column(B0, **spec))
        ref_i = references(B0, probe_z)
        if spec.get("K2"):
            spec["K2"] = refine_k2(B0, ref_i, spec["length"], probe_z,
                                   spec["K1"], spec["K2"])
            probe_z = find_probe(column(B0, **spec))
            ref_i = references(B0, probe_z)
        system = column(B0, **spec, probe_z=probe_z)
        coeffs = fit(system, ref_i, probe_z)
        rows.append((title, spec, system, coeffs, probe_z))
        print(f"{title:16s} probe at z = {probe_z / MM:.4f} mm")
        p, x = coeffs["probe"], coeffs["crossover"]
        print(
            f"{title:16s} crossover |A2| {abs(complex(x['C23'])):.3g} m | probe "
            f"C30 {float(p['C30']) / MM:+.4f} mm, |A2| {abs(complex(p['C23'])) * 1e9:8.2f} nm, "
            f"C50 {float(p['C50']) / MM:+8.1f} mm, resid {float(p.residual_rms):.1e} m"
        )
    figure(B0, rows, output)


# region --- figure ---


def fmt_length(value: float) -> str:
    """A length in the unit that keeps 1-3 digits before the point; fit noise below 1 pm is 0."""
    if abs(value) < 1e-12:
        return "0"
    for unit, scale in (("m", 1.0), ("mm", 1e-3), ("µm", 1e-6), ("nm", 1e-9), ("pm", 1e-12)):
        if abs(value) >= scale or unit == "pm":
            return f"{value / scale:.3g} {unit}"


def figure(B0, rows, output):
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": INK_2,
            "axes.labelcolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "text.color": INK,
        }
    )
    n = len(rows)
    fig = plt.figure(figsize=(3.0 * (n + 1), 14.5), facecolor=SURFACE)
    # hspace leaves room for the ray panels' x tick labels and label plus the 3-line spot titles
    outer = fig.add_gridspec(2, 1, height_ratios=[3.2, 1], hspace=0.34)
    widths = [0.8] + [1] * n
    top = outer[0].subgridspec(1, n + 1, width_ratios=widths, wspace=0.12)
    bottom = outer[1].subgridspec(1, n + 1, width_ratios=widths, wspace=0.7)
    # opaque label boxes keep text legible where it crosses lines and rays
    label_box = dict(facecolor=SURFACE, edgecolor="none", alpha=0.85, pad=1.5)

    # fields column: summed round-lens B(z) and the hexapole positions
    axf = fig.add_subplot(top[0], facecolor=SURFACE)
    z, _, b = column(B0).fields(0.0, Z_END)
    axf.plot(b.numpy() / float(b.abs().max()), z.numpy() * 1e3, color=INK, lw=1.2)
    axf.axvline(0, color=INK_2, lw=0.5)
    for centre, label in ((H1_Z, "H1"), (H2_Z, "H2")):
        axf.add_patch(
            Rectangle(
                (-1, (centre - LENGTH / 2) * 1e3),
                2,
                LENGTH * 1e3,
                color=HEXAPOLE,
                alpha=0.18,
                lw=0,
            )
        )
        axf.text(
            -0.95,
            centre * 1e3,
            label,
            color=HEXAPOLE,
            va="center",
            fontsize=9,
            fontweight="bold",
            bbox=label_box,
        )
    for name, (zc, _) in LENSES.items():
        axf.text(
            -0.55,
            zc * 1e3,
            name,
            ha="center",
            va="center",
            fontsize=8.5,
            color=INK_2,
            bbox=label_box,
        )
    axf.set_xlim(-1, 1.05)
    axf.set_ylim(Z_END * 1e3, 0)
    axf.set_xlabel("B / max |B|")
    axf.set_ylabel("z [mm]")
    axf.set_title("Axial field\n(round lenses)", fontsize=10)

    # ray columns
    plot_rays_in = Rays.from_cone(
        semiangle=SOURCE_ANGLE, n_azimuthal=12, n_shells=3, voltage=VOLTAGE
    )
    traces = []
    for _, _, system, _, _ in rows:    
        with torch.no_grad():
            traces.append(
                RayTracer.from_models(
                    system, plot_rays_in, solver=SOLVER, z_end=Z_END, verbose=False
                ).trace(record=True)
            )
    reach = float(traces[0].trajectory.state[..., X].abs().max()) * 1e3 * 1.35
    for i, ((title, spec, _, coeffs, probe_z), trace) in enumerate(zip(rows, traces), start=1):
        ax = fig.add_subplot(top[i], sharey=axf, facecolor=SURFACE)
        for zc, _ in LENSES.values():
            ax.axhline(zc * 1e3, color=INK_2, lw=0.5, ls=":", alpha=0.6)
        plot_rays(
            trace,
            system=None,
            ax=ax,
            color=RAY,
            linewidth=0.6,
            off_axis_scale="mm",
            on_axis_scale="mm",
            invert_orientation=True,
        )
        ax.set_ylabel("")
        length = spec.get("length", LENGTH)
        for centre, key in ((H1_Z, "K1"), (H2_Z, "K2")):
            if spec.get(key):
                h = max(length, 0.8 * MM) * 1e3
                ax.add_patch(
                    Rectangle(
                        (-reach, centre * 1e3 - h / 2),
                        2 * reach,
                        h,
                        color=HEXAPOLE,
                        alpha=0.18,
                        lw=0,
                    )
                )
        for zz in (CROSSOVER, probe_z):   
            ax.axhline(zz * 1e3, color=INK_2, ls="--", lw=0.7)
        ax.set_xlim(-reach, reach)
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelleft=False)
        a2x = abs(complex(coeffs["crossover"]["C23"]))
        ax.text(
            0.03,
            CROSSOVER * 1e3 - 1.5,
            f"crossover\n|A2| {fmt_length(a2x)}",
            transform=ax.get_yaxis_transform(),
            fontsize=7.5,
            color=INK_2,
            va="bottom",
            bbox=label_box,
            zorder=5,
        )

    # spot diagrams at the probe
    spot_rays = Rays.from_disk(semiangle=SOURCE_ANGLE, num_rays=900, voltage=VOLTAGE)
    shells = (spot_rays.slope.abs() / SOURCE_ANGLE).numpy()
    cmap = plt.get_cmap("Blues")
    for i, (_, _, system, coeffs, probe_z) in enumerate(rows, start=1):
        with torch.no_grad():
            at = (
                RayTracer.from_models(system, spot_rays, solver=SOLVER, z_end=probe_z, verbose=False)
                .trace()
                .planes["probe"]
            )
        x, y = at.x.numpy() * 1e9, at.y.numpy() * 1e9
        x, y = x - x.mean(), y - y.mean()
        rms = float(np.sqrt((x**2 + y**2).mean()))
        ax = fig.add_subplot(bottom[i], facecolor=SURFACE)
        ax.scatter(x, y, s=2.5, c=cmap(0.35 + 0.65 * shells), lw=0)
        lim = max(np.abs(x).max(), np.abs(y).max()) * 1.15
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.set_xlabel("x [nm]")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
        if i == 1:
            ax.set_ylabel("y [nm]")
        p = coeffs["probe"]
        ax.set_title(
            f"C30 {fmt_length(float(p['C30']))}\n|A2| {fmt_length(abs(complex(p['C23'])))}"
            f"\nRMS spot {rms:.3g} nm",
            fontsize=8.5,
        )
    axn = fig.add_subplot(bottom[0])
    axn.axis("off")
    axn.text(
        0,
        0.95,
        "Probe spot\n(x–y, probe plane;\ncolour = aperture\nangle)\n\n"
        "C30, A2 fitted at\nthe probe, per\nprobe semi-angle",
        va="top",
        fontsize=8,
        color=INK_2,
    )

    if output:
        fig.savefig(output, dpi=170, bbox_inches="tight", facecolor=SURFACE)
        print(f"saved {output}")
    else:
        plt.show()


# endregion --- figure ---

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
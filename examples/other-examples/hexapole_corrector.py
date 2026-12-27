"""Hexapole corrector: Glaser round lenses and two hexapoles, as fields and as thin slices.

Probe-forming column at 200 kV, z down:
  point source (z = 0) -> collimator C -> hexapole H1 -> transfer doublet TL1, TL2 (TL2
  reversed, so their Larmor rotations cancel) -> hexapole H2 -> objective OL -> probe.

C makes the beam parallel at H1, the doublet images H1's centre onto H2's, and OL images the
source onto the probe. The probe is that Gaussian image, and every coefficient is fitted there.
A ``MultipoleFieldLens`` cannot overlap another component and a Glaser lens reaches +-10a, so
the lenses are spaced until every extent is clear of the others.

Each hexapole is modelled two ways, with the same axial profile and the same integrated
strength K:
  * field: one ``MultipoleFieldLens``, a magnetic m = 3 harmonic that is flat over its core
    and taken to zero by the lens's smoothstep over the outer ``TAPER`` of its half extent;
  * slices: ``SLICES`` thin ``Multipole(3)`` kicks at the midpoints of equal steps across the
    same extent, each d(omega) = -K_i conj(w)^2 with K_i following the profile and sum K_i = K.
The strengths are solved on the field model: H2's complex K cancels the three-fold astigmatism
A2 at the probe, and the common scale then cancels C30 for 40 mm hexapoles. Both models are
traced with those strengths, and they agree. The slices converge on the field as 1/n^2
(``--slices`` prints it): C30 is 73 um at 16 slices, 0.4 um at 64 and 0.1 um at 128, and the
extrapolated limit matches the field to a fraction of a nanometre. The field's fringe (its
axial component and the longitudinal terms) does not reach C30: for a hexapole it enters at
fourth order.

Hexapole strength. The thin-kick convention is d(omega) = -K conj(w)^2 (omega = x' + i y',
w = x + i y). A magnetic hexapole with scalar potential
    phi_b = a3 r^3 cos(3 theta) + b3 r^3 sin(3 theta) = Re[(a3 - i b3) w^3]
(B = +grad phi_b) gives the same kick when, over the equivalent hard-edge length L,
    conj(a3 - i b3) = -i K / (3 sqrt(Q) L),   sqrt(Q) = e / p,
so K keeps its meaning as the integrated strength for every length.

The figure has five columns (no corrector, H1 alone, and H1 + H2 as thin kicks, 20 mm and
40 mm): the summed axial field, the rays of the field model, and the probe spot of each model,
titled with the total C30 and the hexapoles' own share of it. A2 cancels for any hexapole
length, but the negative C30 that cancels the round lenses' Cs comes only from the hexapoles'
finite length: the thin pair leaves C30 where it was. Beyond K* the column is overcorrected and
its total C30 is negative (``hexapole_rose_theory.py`` sweeps K up to 1.5 K*).

Run (about 1 min): uv run python examples/other-examples/hexapole_corrector.py [output.png] [--slices]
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
from em_ray_tracer.constants import ETA, get_default_dtype, relativistic_potential
from em_ray_tracer.rays import X
from em_ray_tracer.solvers.ode import ODESolver
from em_ray_tracer.solvers.params import IntegratorParams
from em_ray_tracer.visualization import plot_rays

MM = 1e-3
VOLTAGE = 200e3
Q = ETA**2 / relativistic_potential(VOLTAGE)  # (e/p)^2: r'' = -(Q B^2 / 4) r in the Larmor frame
DZ = 100e-6
SOURCE_ANGLE = 3e-3  # source semi-angle [rad]
ORDER_HEXAPOLE = 3

# name: (centre, half-width a) [m]. A Glaser lens reaches +-10a: C 5..65, TL1 115..195,
# TL2 245..325 and OL 380..440 mm, which leaves H1 (68..112 mm) and H2 (328..372 mm) clear.
LENSES = {
    "C": (35 * MM, 3 * MM),
    "TL1": (155 * MM, 4 * MM),
    "TL2": (285 * MM, 4 * MM),
    "OL": (410 * MM, 3 * MM),
}
CROSSOVER = 220 * MM  # midpoint of TL1 and TL2, TL1's back focal plane
H1_Z, H2_Z = 90 * MM, 350 * MM  # 65 mm either side of the doublet
OL_TARGET = 412.5 * MM  # the source's image: the probe
Z_END = 420 * MM  # traced span: 0 to here
OL_START = LENSES["OL"][0] - 10 * LENSES["OL"][1]
PROBE_DOMAIN = (OL_START, Z_END)  # where find_probe looks for the least-RMS plane
LENGTH = 40 * MM  # hexapole length (equivalent hard-edge length)
TAPER = 0.2  # fraction of the half extent over which the hexapole strength is tapered to zero
SLICES = 64  # thin kicks per hexapole in the sliced model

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
    grid = z0 + (h / 2) * torch.arange(2 * n + 1, dtype=get_default_dtype())
    unit = unit_profiles(grid)
    b = sum(B0[name] * unit[name].unsqueeze(-1) for name in LENSES)  # (2n + 1, batch)
    accel = -(Q * b * b / 4)
    batch = next(
        (v for v in B0.values() if torch.is_tensor(v)), torch.zeros(1, dtype=get_default_dtype())
    )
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
        grid = torch.linspace(lo, hi, batch, dtype=get_default_dtype())
        v = f(grid)
        k = int(torch.nonzero(torch.sign(v) != torch.sign(v[0]))[0])
        lo, hi = float(grid[k - 1]), float(grid[k])
    return (lo + hi) / 2


def design(iterations=3):
    """Lens strengths: C collimates the beam at H1, the doublet images H1's centre onto H2's,
    and OL images the source onto OL_TARGET."""
    B0 = {"C": 0.26, "TL1": 0.17, "TL2": 0.17, "OL": 1.056}
    for _ in range(iterations):
        B0["C"] = first_root(lambda g: radial({**B0, "C": g}, 0.0, H1_Z, 0.0, 1.0)[1], 0.18, 0.35)
        tl = first_root(
            lambda g: radial({**B0, "TL1": g, "TL2": g}, H1_Z, H2_Z, 0.0, 1.0)[0], 0.1, 0.3
        )
        B0["TL1"] = B0["TL2"] = tl
        B0["OL"] = first_root(
            lambda g: radial({**B0, "OL": g}, 0.0, OL_TARGET, 0.0, 1.0)[0], 0.9, 1.2
        )
    return B0


# endregion --- design ---
# region --- column ---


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


def hexapole_slices(K, centre, length, name, n=SLICES):
    """The hexapole of ``hexapole_field`` as n thin kicks at the midpoints of n equal steps
    across its extent, weighted by its tapered profile so that they add up to K."""
    field = hexapole_field(K, centre, length, name)
    edges = torch.linspace(
        float(field.z_start), float(field.z_end), n + 1, dtype=get_default_dtype()
    )
    mids = 0.5 * (edges[1:] + edges[:-1])
    with torch.no_grad():
        a, b = field.axial_derivative(ORDER_HEXAPOLE, 0, mids)["magnetic"]
    weight = torch.complex(a, b).abs()  # the normal and skew parts share the window
    weight = weight / weight.sum()
    return [
        Multipole(ORDER_HEXAPOLE, K * float(w), z=float(z), name=f"{name}_{i}")
        for i, (w, z) in enumerate(zip(weight, mids))
    ]


def hexapole(K, centre, length, label, kind="field", slices=SLICES):
    """A single thin kick for length 0, otherwise a hexapole of the given length modelled as
    a field (``kind="field"``) or as thin slices (``kind="slices"``)."""
    if K == 0:
        return []
    if length <= 0:
        return [Multipole(ORDER_HEXAPOLE, K, z=centre, name=label)]
    if kind == "slices":
        return hexapole_slices(K, centre, length, label, slices)
    return [hexapole_field(K, centre, length, label)]


def column(B0, K1=0, K2=0, length=LENGTH, probe_z=None, kind="field", slices=SLICES):
    planes = [Plane(z=CROSSOVER, name="crossover")]
    if probe_z is not None:
        planes.append(Plane(z=probe_z, name="probe"))
    return OpticalSystem.from_components(
        *lenses(B0),
        *hexapole(K1, H1_Z, length, "H1", kind, slices),
        *hexapole(K2, H2_Z, length, "H2", kind, slices),
        *planes,
    )


# endregion --- column ---
# region --- fits ---

PARAXIAL = ODESolver.paraxial(IntegratorParams.RK4(dz=DZ))
SOLVER = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=DZ))
BASIS = AberrationBasis.axial(order=5)
FIT_RAYS = Rays.from_cone(semiangle=SOURCE_ANGLE, n_azimuthal=24, n_shells=6, voltage=VOLTAGE)
FOCUS_RAYS = Rays.from_disk(semiangle=SOURCE_ANGLE, num_rays=300, voltage=VOLTAGE)


def references(B0, probe_z):
    """Image rotation and slope scale at each plane, from one paraxial ray: arg and modulus of
    omega_plane / omega_source. The rotation is the full angle (inversion included), so a
    positive Cs fits as a positive C30."""
    one = Rays.from_state(
        torch.tensor([[0, 1e-5, 0, 0]], dtype=get_default_dtype()), voltage=VOLTAGE
    )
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
            BASIS,
            trace.initial,
            trace.planes[plane],
            rotation=torch.tensor(rotation, dtype=get_default_dtype()),
        )
        out[plane] = c.rescaled(slope_scale=scale)
    return out


def solve_corrector(B0, ref, length, probe_z, kind="field"):
    """H2's complex strength per unit H1 strength that cancels A2 at the probe, from the
    real-linear response of A2 to (Re K2, Im K2) at a small strength."""
    unit = 1e3

    def a2(K1, K2):
        system = column(B0, K1, K2, length, probe_z, kind)
        return complex(fit(system, ref, probe_z)["probe"]["C23"])

    a1, ar, ai = a2(unit, 0), a2(0, unit), a2(0, 1j * unit)
    mat = np.array([[ar.real, ai.real], [ar.imag, ai.imag]])
    x, y = np.linalg.solve(mat, np.array([-a1.real, -a1.imag]))
    return complex(x, y)


def refine_k2(B0, ref, length, probe_z, K1, K2, steps=2, kind="field"):
    """Newton iteration on A2 = 0 at the full strength."""

    def a2(k):
        system = column(B0, K1, k, length, probe_z, kind)
        return complex(fit(system, ref, probe_z)["probe"]["C23"])

    for _ in range(steps):
        h = 1e-3 * abs(K2)
        f0, fr, fi = a2(K2), a2(K2 + h), a2(K2 + 1j * h)
        J = np.array([[(fr - f0).real, (fi - f0).real], [(fr - f0).imag, (fi - f0).imag]]) / h
        dx, dy = np.linalg.solve(J, [-f0.real, -f0.imag])
        K2 += complex(dx, dy)
    return K2


def find_probe(system):
    """z of the least-RMS spot between the start of OL and the end of the traced span."""
    with torch.no_grad():
        trace = RayTracer.from_models(
            system, FOCUS_RAYS, solver=SOLVER, z_end=Z_END, verbose=False
        ).trace(record=True)
    z, _ = trace.trajectory.least_rms(PROBE_DOMAIN)
    z = float(z)
    if min(z - PROBE_DOMAIN[0], PROBE_DOMAIN[1] - z) < DZ:
        raise RuntimeError(f"least-RMS plane at the domain edge: z = {z / MM:.3f} mm")
    return z


def corrector_strengths(B0, ref, c0):
    """K1 = t and K2 for each hexapole length: H2 cancels A2, and t cancels C30 for the 40 mm
    pair. C30 = c0 + alpha t^2 at a fixed H2/H1 ratio, so t follows from one fit at a trial
    strength, then once more after K2 is refined there."""
    ratio = solve_corrector(B0, ref, LENGTH, OL_TARGET)

    def c30(t, r):
        system = column(B0, t, t * r, LENGTH, OL_TARGET)
        return float(fit(system, ref, OL_TARGET)["probe"]["C30"])

    t = 1e4
    for _ in range(2):
        t = t * math.sqrt(c0 / (c0 - c30(t, ratio)))
        ratio = refine_k2(B0, ref, LENGTH, OL_TARGET, t, t * ratio) / t
    strengths = {LENGTH: (t, t * ratio)}
    for length in (0.0, 20 * MM):
        r = solve_corrector(B0, ref, length, OL_TARGET)
        strengths[length] = (t, refine_k2(B0, ref, length, OL_TARGET, t, t * r))
    return strengths


# endregion --- fits ---


def slice_convergence(B0, ref, K1, K2):
    """C30, |A2| and C50 of the corrected 40 mm column for the field and for 16-128 slices."""
    print("\n40 mm pair at the design strengths, by model:")
    models = [("field", "field", SLICES)] + [
        (f"{n} slices", "slices", n) for n in (16, 32, 64, 128)
    ]
    for label, kind, n in models:
        p = fit(column(B0, K1, K2, LENGTH, OL_TARGET, kind, n), ref, OL_TARGET)["probe"]
        print(
            f"  {label:10s} C30 {float(p['C30']) * 1e6:+10.4f} um   |A2| "
            f"{abs(complex(p['C23'])) * 1e9:8.4f} nm   C50 {float(p['C50']) / MM:+8.3f} mm"
        )


def main(output=None, convergence=False):
    B0 = design()
    print("lens B0 [T]:", {k: round(v, 5) for k, v in B0.items()})
    ref = references(B0, OL_TARGET)
    for plane, (rot, scale, spot) in ref.items():
        print(
            f"{plane:9s}: rotation {rot:+.4f} rad, slope scale {scale:.4f}, "
            f"paraxial spot / source slope {spot:.1e} m (0 at an exact image)"
        )
    c0 = float(fit(column(B0, probe_z=OL_TARGET), ref, OL_TARGET)["probe"]["C30"])
    strengths = corrector_strengths(B0, ref, c0)
    K1, K2 = strengths[LENGTH]
    print(
        f"probe C30 of the round lenses {c0 / MM:+.4f} mm -> K* = {K1:.5g} m^-2, "
        f"H2/H1 = {abs(K2 / K1):.5f} at {math.degrees(cmath.phase(K2 / K1)) / 3:+.3f} deg"
    )
    if convergence:
        slice_convergence(B0, ref, K1, K2)

    configs = [
        ("No corrector", dict()),
        ("H1 only, 40 mm", dict(K1=K1)),
        ("H1 + H2, thin", dict(length=0.0)),
        ("H1 + H2, 20 mm", dict(length=20 * MM)),
        ("H1 + H2, 40 mm", dict(length=LENGTH)),
    ]
    rows = []
    print(f"\n{'':16s} {'model':7s} {'C30':>12s} {'|A2|':>10s} {'C50':>10s}")
    for title, spec in configs:
        if "length" in spec:
            spec = dict(spec, K1=strengths[spec["length"]][0], K2=strengths[spec["length"]][1])
        models = {}
        for kind in ("field", "slices"):
            system = column(B0, **spec, probe_z=OL_TARGET, kind=kind)
            p = fit(system, ref, OL_TARGET)["probe"]
            models[kind] = (system, p)
            print(
                f"{title:16s} {kind:7s} {float(p['C30']) / MM:+9.5f} mm "
                f"{abs(complex(p['C23'])) * 1e9:7.2f} nm {float(p['C50']) / MM:+7.1f} mm"
            )
        rows.append((title, spec, models))
    figure(B0, rows, c0, output)


# region --- figure ---


def fmt_length(value: float) -> str:
    """A length in the unit that keeps 1-3 digits before the point; fit noise below 1 pm is 0."""
    if abs(value) < 1e-12:
        return "0"
    for unit, scale in (("m", 1.0), ("mm", 1e-3), ("µm", 1e-6), ("nm", 1e-9), ("pm", 1e-12)):
        if abs(value) >= scale or unit == "pm":
            return f"{value / scale:.3g} {unit}"


def spot(system):
    """x, y [nm] of a filled cone at the probe, about the centroid, and the RMS radius."""
    rays = Rays.from_disk(semiangle=SOURCE_ANGLE, num_rays=900, voltage=VOLTAGE)
    with torch.no_grad():
        at = (
            RayTracer.from_models(system, rays, solver=SOLVER, z_end=OL_TARGET, verbose=False)
            .trace()
            .planes["probe"]
        )
    x, y = at.x.numpy() * 1e9, at.y.numpy() * 1e9
    x, y = x - x.mean(), y - y.mean()
    shells = (rays.slope.abs() / SOURCE_ANGLE).numpy()
    return x, y, shells, float(np.sqrt((x**2 + y**2).mean()))


def figure(B0, rows, c0, output):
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
    fig = plt.figure(figsize=(3.0 * (n + 1), 16.5), facecolor=SURFACE)
    outer = fig.add_gridspec(3, 1, height_ratios=[3.2, 1, 1], hspace=0.22)
    widths = [0.8] + [1] * n
    top = outer[0].subgridspec(1, n + 1, width_ratios=widths, wspace=0.12)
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

    # ray columns, field model
    plot_rays_in = Rays.from_cone(
        semiangle=SOURCE_ANGLE, n_azimuthal=12, n_shells=3, voltage=VOLTAGE
    )
    traces = []
    for _, _, models in rows:
        with torch.no_grad():
            traces.append(
                RayTracer.from_models(
                    models["field"][0], plot_rays_in, solver=SOLVER, z_end=Z_END, verbose=False
                ).trace(record=True)
            )
    reach = float(traces[0].trajectory.state[..., X].abs().max()) * 1e3 * 1.35
    for i, ((title, spec, models), trace) in enumerate(zip(rows, traces), start=1):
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
        for zz in (CROSSOVER, OL_TARGET):
            ax.axhline(zz * 1e3, color=INK_2, ls="--", lw=0.7)
        ax.set_xlim(-reach, reach)
        ax.set_title(title, fontsize=10)
        ax.tick_params(labelleft=False)

    # spot diagrams at the probe: one row per hexapole model, a shared scale per column
    cmap = plt.get_cmap("Blues")
    spots = [{kind: spot(models[kind][0]) for kind in models} for _, _, models in rows]
    captions = {
        "field": "Probe spot,\nfield hexapoles\n(x–y at the probe;\ncolour = aperture\nangle)",
        "slices": f"Probe spot,\n{SLICES} thin slices\nper hexapole\n(same profile and\nstrengths)",
    }
    for r, kind in enumerate(("field", "slices"), start=1):
        grid = outer[r].subgridspec(1, n + 1, width_ratios=widths, wspace=0.7)
        for i, ((_, spec, models), sp) in enumerate(zip(rows, spots), start=1):
            x, y, shells, rms = sp[kind]
            lim = max(max(np.abs(s[0]).max(), np.abs(s[1]).max()) for s in sp.values()) * 1.15
            ax = fig.add_subplot(grid[i], facecolor=SURFACE)
            ax.scatter(x, y, s=2.5, c=cmap(0.35 + 0.65 * shells), lw=0)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")
            ax.set_xlabel("x [nm]")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            if i == 1:
                ax.set_ylabel("y [nm]")
            p = models[kind][1]
            c30 = float(p["C30"])
            own = f" (hexapoles {fmt_length(c30 - c0)})" if spec.get("K1") else ""
            ax.set_title(
                f"C30 {fmt_length(c30)}{own}\n|A2| {fmt_length(abs(complex(p['C23'])))}"
                f"\nRMS spot {rms:.3g} nm",
                fontsize=8.5,
            )
        axn = fig.add_subplot(grid[0])
        axn.axis("off")
        axn.text(0, 0.95, captions[kind], va="top", fontsize=8, color=INK_2)

    if output:
        fig.savefig(output, dpi=170, bbox_inches="tight", facecolor=SURFACE)
        print(f"saved {output}")
    else:
        plt.show()


# endregion --- figure ---

if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--slices"]
    main(args[0] if args else None, convergence="--slices" in sys.argv)

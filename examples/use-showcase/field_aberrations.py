"""Off-axis (field) aberrations of a magnetic lens, against third-order theory.

A Glaser lens (B0 = 0.05 T, a = 4 mm, 10 kV) images a small field of object points at z = 0
onto a real, inverted, rotated image near 132 mm (M = -1.64, Larmor angle 49 deg). The
round_lens basis is fitted there with the image rotation and inversion removed
(``rotation="larmor"``).

Left: the spot of each object point along x, with its Gaussian image point subtracted so only
the aberrations remain, in the image frame. Right: the five third-order coefficients, their
isotropic (real) and anisotropic (imaginary) parts divided by the size of the theory value.
Bars: the fourth-order eikonal, chi = -|M| S4 (``tests/test_utilities/glaser_reference.py``).
Dots: the traced fit, extrapolated over two field and aperture scales to remove the fifth-order
terms that leak into a third-order basis. Crosses: the same lens with the field reversed, a
mirror image, which conjugates every coefficient: the isotropic parts stay, the anisotropic
ones flip.

Run (about 15 s): uv run python examples/use-showcase/field_aberrations.py [output.png]
"""

import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from em_ray_tracer import (
    AberrationBasis,
    AberrationCoefficients,
    ODESolver,
    OpticalSystem,
    Plane,
    Rays,
    RayTracer,
    RoundFieldLens,
)
from em_ray_tracer.solvers.params import IntegratorParams

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # the reference lives with the tests
from tests.test_utilities.glaser_reference import (  # noqa: E402
    round_lens_deviation,
    round_lens_eikonal,
)

VOLTAGE = 1e4
B0, A, ZC = 0.05, 4e-3, 0.05
BASIS = AberrationBasis.round_lens(order=3)
THIRD = ("C30", "coma", "field_astigmatism", "field_curvature", "distortion")
LABELS = {
    "C30": "spherical",
    "coma": "coma",
    "field_astigmatism": "astigmatism",
    "field_curvature": "field curv.",
    "distortion": "distortion",
}
SOLVER = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=1e-5))

INK, INK_2, SURFACE, RAY, FIELD = "#121720", "#4a5464", "#ffffff", "#2264bd", "#b9531f"


def lens(b0: float) -> RoundFieldLens:
    return RoundFieldLens.glaser(B0=b0, a=A, z=ZC)


def eikonal() -> dict:
    """Third-order theory for the same tapered profile the package traces."""
    glaser = lens(B0)

    def profile(n):
        def f(z):
            with torch.no_grad():
                return float(glaser.axial_derivative(n, z)["magnetic"])

        return f

    return round_lens_eikonal(profile(0), profile(2), VOLTAGE, 0.0, 1.0)


def symmetric_bundle(scale: float) -> Rays:
    """Cones from the axis and two rings of object points (25 and 50 um at scale 1), closed
    under negation and conjugation, so the bundle is centred and mirror symmetric."""
    r = 5e-5 * scale
    s = r / math.sqrt(2)
    points = [(0, 0), (r / 2, 0), (0, r / 2), (-r / 2, 0), (0, -r / 2)]
    points += [(s, s), (-s, s), (-s, -s), (s, -s)]
    return Rays.from_object_points(
        torch.tensor(points, dtype=torch.float64), 1e-3 * scale, 16, 3, voltage=VOLTAGE
    )


def trace(b0: float, z_img: float, rays: Rays):
    system = OpticalSystem.from_components(lens(b0), Plane(z=z_img, name="image"))
    tracer = RayTracer.from_models(system, rays, solver=SOLVER, verbose=False)
    with torch.no_grad():
        return system, tracer, tracer.trace()


def fit(b0: float, z_img: float, scale: float) -> AberrationCoefficients:
    _, tracer, result = trace(b0, z_img, symmetric_bundle(scale))
    return tracer.fit_aberrations(BASIS, plane="image", trace=result, rotation="larmor")


def theory_coefficients(eik: dict) -> AberrationCoefficients:
    """The eikonal's deviations projected onto the basis (exact: they lie in its span)."""
    rays = symmetric_bundle(1.0)
    w, omega = rays.w.numpy(), rays.slope.numpy()
    w_out = abs(eik["M"]) * w + round_lens_deviation(eik, w, omega)
    return AberrationCoefficients.fit(
        BASIS, rays.slope, rays.w, torch.as_tensor(w_out), rotation=0.0
    )


def spots(eik: dict, field_x_um=(0, 50, 100, 150, 200)) -> list[np.ndarray]:
    """Aberration-only spots (traced minus Gaussian image point), image frame, in nm."""
    points = torch.tensor([[x * 1e-6, 0.0] for x in field_x_um], dtype=torch.float64)
    rays = Rays.from_object_points(points, 1e-3, n_azimuthal=36, n_shells=6, voltage=VOLTAGE)
    system, _, result = trace(B0, eik["z_img"], rays)
    theta = float(system.larmor_angle(0.0, eik["z_img"], voltage=VOLTAGE))
    gaussian = eik["M"] * complex(math.cos(theta), math.sin(theta)) * rays.w.numpy()
    at = result.planes["image"].w.numpy()
    frame = complex(math.cos(theta), -math.sin(theta)) * np.sign(
        eik["M"]
    )  # remove rotation, inversion
    dw = (at - gaussian) * frame * 1e9
    aperture = rays.slope.abs().numpy() / 1e-3
    n = len(field_x_um)
    return list(zip(np.split(dw, n), np.split(aperture, n), field_x_um))


def figure(eik, theory, extrapolated, reversed_field, spot_data, output):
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
    fig = plt.figure(figsize=(11, 7.6), facecolor=SURFACE)
    outer = fig.add_gridspec(2, 1, height_ratios=[0.75, 1.25], hspace=0.38, top=0.88)

    # spots along the field, each about its centroid (the centroid shift is mostly distortion)
    top = outer[0].subgridspec(1, len(spot_data), wspace=0.45)
    cmap = plt.get_cmap("Blues")
    for k, (dw, aperture, x) in enumerate(spot_data):
        centre = dw.mean()
        d = dw - centre
        lim = max(np.abs(d.real).max(), np.abs(d.imag).max()) * 1.15
        ax = fig.add_subplot(top[k], facecolor=SURFACE)
        ax.scatter(d.real, d.imag, s=3, c=cmap(0.3 + 0.7 * aperture), lw=0)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7.5)
        ax.set_title(f"object x = {x} µm", fontsize=9)
        ax.set_xlabel("nm", fontsize=8.5)
        ax.text(
            0.5,
            -0.3,
            f"centroid ({centre.real:+.0f}, {centre.imag:+.0f}) nm",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=8,
            color=INK_2,
        )
    fig.text(
        0.125,
        0.96,
        f"Spot of each object point at the Gaussian image "
        f"(z = {eik['z_img'] * 1e3:.1f} mm, M = {eik['M']:.2f}), image frame, about its "
        "centroid; colour: aperture angle.\nOn the axis only spherical aberration "
        "remains; off the axis coma, astigmatism and field curvature grow.",
        fontsize=9.5,
        color=INK,
    )

    # coefficients: theory bars, traced dots, reversed-field crosses
    ax = fig.add_subplot(outer[1], facecolor=SURFACE)
    rows, labels = [], []
    for name in THIRD:
        parts = [("iso", "real")] + ([("aniso", "imag")] if torch.is_complex(theory[name]) else [])
        for tag, part in parts:
            rows.append((name, part))
            labels.append(f"{LABELS[name]} ({tag})")
    y = np.arange(len(rows))[::-1]
    for yy, (name, part) in zip(y, rows):
        scale = float(abs(theory[name]))
        t = (
            float(getattr(theory[name], part)) / scale
            if part == "imag"
            else float(theory[name].real) / scale
        )
        e = (
            float(getattr(extrapolated[name], part) if part == "imag" else extrapolated[name].real)
            / scale
        )
        r = (
            float(
                getattr(reversed_field[name], part)
                if part == "imag"
                else reversed_field[name].real
            )
            / scale
        )
        ax.barh(yy, t, color=RAY if part == "real" else FIELD, alpha=0.35, height=0.6)
        ax.plot(e, yy, "o", color=INK, ms=4)
        ax.plot(r, yy, "x", color=FIELD, ms=7, mew=1.6)
    ax.axvline(0, color=INK_2, lw=0.6)
    ax.set_yticks(y, labels)
    ax.set_xlabel("part of the coefficient / |theory value|")
    worst = max(float(abs(extrapolated[n] - theory[n]) / abs(theory[n])) for n in THIRD)
    ax.set_title(
        f"Third-order coefficients: eikonal (bars), traced (dots, worst {worst:.0e}),\n"
        "field reversed (crosses)",
        fontsize=10,
    )
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight", facecolor=SURFACE)
        print(f"saved {output}")
    else:
        plt.show()


def main(output=None):
    eik = eikonal()
    print(f"Gaussian image at {eik['z_img'] * 1e3:.2f} mm, M = {eik['M']:.4f}")
    theory = theory_coefficients(eik)
    fits = {scale: fit(B0, eik["z_img"], scale) for scale in (1.0, 0.5)}
    extrapolated = {n: (4 * fits[0.5][n] - fits[1.0][n]) / 3 for n in THIRD}
    reversed_field = fit(-B0, eik["z_img"], 1.0)
    for n in THIRD:
        t, e = complex(theory[n]), complex(extrapolated[n])
        print(
            f"{n:18s} theory {t:+.6e}  traced {e:+.6e}  rel diff {abs(e - t) / abs(t):.1e}  "
            f"reversed field {complex(reversed_field[n]):+.6e}"
        )
    figure(eik, theory, extrapolated, reversed_field, spots(eik), output)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

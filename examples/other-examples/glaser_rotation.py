"""Image rotation of a Glaser bell lens at the probe (Gaussian image) plane.

Compares
  1. theory : Larmor integral of the bell field, plus pi for the inversion of a real image
  2. larmor : fit_aberrations(..., rotation="larmor").rotation
  3. direct : fit_aberrations(..., rotation="standard").rotation

Run: uv run python examples/other-examples/glaser_rotation.py [output.png]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from em_ray_tracer.aberrations.basis import AberrationBasis
from em_ray_tracer.components.field_lenses import RoundFieldLens
from em_ray_tracer.rays import Rays
from em_ray_tracer.solvers.base import SolverBase
from em_ray_tracer.solvers.params import IntegratorParams, SolverParams
from em_ray_tracer.system import OpticalSystem
from em_ray_tracer.tracer import RayTracer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tests.test_utilities.glaser_reference import GlaserLens, glaser_c30  # noqa: E402

# ----------------------------------------------------------------------------- CONFIG
FACTOR_A = 60
A = 1e-3  # m, half width of the bell
ZC = FACTOR_A * A  # m, lens centre
VOLTAGE = 1e4  # V
Z_OBJECT = ZC - FACTOR_A * A  # m, must match the Rays.from_cone origin
HALF_RANGE = FACTOR_A * A  # m, field extent on each side of the centre
CONE = dict(semiangle=1e-3, n_azimuthal=16, n_shells=4)
EXPANSION_ORDER = 5  # field expansion order of the non-paraxial solver
BASIS_ORDER = 7  # order of the axial aberration basis
B0_NOMINAL = 1.0  # T
B0_SWEEP = np.linspace(0.4, 1.6, 13)  # T
# ----------------------------------------------------------------------------------------

E = 1.602176634e-19  # C
M_E = 9.1093837015e-31  # kg
C = 299792458.0  # m/s


def image_plane(B0: float) -> tuple[float, float]:
    """Probe position z_img and magnification M from the reference solution."""
    lens = GlaserLens(B0, A, ZC, ZC - HALF_RANGE, ZC + HALF_RANGE)
    ref = glaser_c30(lens, VOLTAGE, Z_OBJECT)
    return float(ref["z_img"]), float(ref["M"])


def theory_rotation(B0: float, z_probe: float, M: float) -> float:
    """theta = e / (2 p) * integral of B dz (+ pi if the image is inverted)."""
    p = np.sqrt(2 * M_E * E * VOLTAGE * (1 + E * VOLTAGE / (2 * M_E * C**2)))
    z0 = max(Z_OBJECT, ZC - HALF_RANGE)
    z1 = min(z_probe, ZC + HALF_RANGE)
    integral_B = B0 * A * (np.arctan((z1 - ZC) / A) - np.arctan((z0 - ZC) / A))
    theta = E / (2 * p) * integral_B
    return float(theta + (np.pi if M < 0 else 0.0))


def fitted_rotation(B0: float, z_probe: float, rotation: str) -> float:
    glaser = RoundFieldLens.glaser(B0=B0, a=A, z=ZC, extent=FACTOR_A)
    glaser.z_end_rel_cut = z_probe - ZC  # stop the trace at the probe plane
    system = OpticalSystem.from_components(glaser)
    solver = SolverBase.from_params(
        params=SolverParams.Paraxial(integrator=IntegratorParams.RK4(dz=1e-5))
    )
    rays = Rays.from_cone(**CONE, voltage=VOLTAGE)
    model = RayTracer.from_models(system=system, rays=rays, solver=solver)
    fit = model.fit_aberrations(basis=AberrationBasis.axial(order=BASIS_ORDER), rotation=rotation)
    return float(fit.rotation)


def nearest_branch(angle: float, reference: float) -> float:
    """Shift angle by multiples of 2 pi to the branch closest to reference."""
    return angle + 2 * np.pi * np.round((reference - angle) / (2 * np.pi))


def evaluate(B0: float) -> dict:
    z_probe, M = image_plane(B0)
    theory = theory_rotation(B0, z_probe, M)
    return dict(
        B0=B0,
        z_probe=z_probe,
        theory=theory,
        larmor=nearest_branch(fitted_rotation(B0, z_probe, "larmor"), theory),
        direct=nearest_branch(fitted_rotation(B0, z_probe, "standard"), theory),
    )


def print_row(r: dict) -> None:
    print(
        f"{r['B0']:6.2f} {(r['z_probe'] - ZC) / A:12.4f} {r['theory']:11.6f} "
        f"{r['larmor']:11.6f} {r['direct']:11.6f} "
        f"{1e3 * (r['larmor'] - r['theory']):13.4f} {1e3 * (r['direct'] - r['theory']):13.4f}"
    )


def main(output=None) -> None:
    header = (
        f"{'B0 [T]':>6} {'(z-zc)/a':>12} {'theory':>11} {'larmor':>11} {'direct':>11} "
        f"{'larmor [mrad]':>13} {'direct [mrad]':>13}"
    )
    print("Rotation in rad, last two columns are the difference with theory\n")
    print("Nominal lens")
    print(header)
    nominal = evaluate(B0_NOMINAL)
    print_row(nominal)

    print("\nSweep")
    print(header)
    results = []
    for B0 in B0_SWEEP:
        results.append(evaluate(float(B0)))
        print_row(results[-1])

    B = np.array([r["B0"] for r in results])
    theory = np.array([r["theory"] for r in results])
    larmor = np.array([r["larmor"] for r in results])
    direct = np.array([r["direct"] for r in results])

    fig, (ax, ax_err) = plt.subplots(2, 1, figsize=(7, 7), sharex=True, height_ratios=(2, 1))
    ax.plot(B, theory, "k-", label="theory")
    ax.plot(B, larmor, "o", mfc="none", ms=9, label="Larmor")
    ax.plot(B, direct, "x", ms=7, label="direct fit")
    ax.axvline(B0_NOMINAL, color="0.7", ls=":", label="nominal $B_0$")
    ax.set_ylabel("image rotation at probe [rad]")
    ax.set_title("Glaser lens rotation at the Gaussian image plane")
    ax.legend()

    ax_err.axhline(0, color="k", lw=0.8)
    ax_err.plot(B, 1e3 * (larmor - theory), "o-", mfc="none", label="Larmor - theory")
    ax_err.plot(B, 1e3 * (direct - theory), "x-", label="direct - theory")
    ax_err.axvline(B0_NOMINAL, color="0.7", ls=":")
    ax_err.set_xlabel("$B_0$ [T]")
    ax_err.set_ylabel("difference [mrad]")
    ax_err.legend()

    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=200)
        print(f"saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

"""Hexapole corrector (40 mm MultipoleFieldLens) versus the ideal Rose-type theory.

Every case evaluated here (no corrector, H1 alone, the pair at each strength) finds its own
least-RMS plane, rebuilds the paraxial references at that plane, fits the coefficients there and
takes the beam height h from the paraxial trace to that plane. Nothing is tuned to the theory.

Theory (ideal, in the package's own convention: em_ray_tracer.theory.hexapole)
------------------------------------------------------------------------------
Hexapole: omega' = -k(s) conj(w)^2, hard edge k = K / L over L = 40 mm (K = integrated strength,
the same K as the thin kick d(omega) = -K conj(w)^2). Ideal column:
  * the beam is parallel at H1 (the collimator puts the source at infinity),
  * H1 centre -> H2 centre is a -1 telescopic map, M = -I (Larmor rotations cancel),
  * the beam is parallel again at H2, so the objective maps position to zero at the probe and
    only the slope error matters: M12 = h, the beam height at the hexapole per unit image slope
    (h = f_OL for a thin objective).
To third order:
  (1) K2 = +K1 (ratio 1, orientation 0) cancels A2 at the probe, in position and in slope;
  (2) H1 alone:           |A2| = K h^3, independent of L;
  (3) the pair:           dC30 = -(2/3) K^2 L h^4        (general profile: -2 h^4 iint k k |s-t|);
  (4) hence the K that cancels the round-lens C30 = c0:  K* = sqrt(3 c0 / (2 L h^4)).
The K^2 L scaling, the equal-strength pair and the -1 telescopic system are Rose's; the numerical
prefactors are derived in the package's convention, not quoted from a paper, and this example
checks them against traced field hexapoles.

Deviations deliberately NOT built into the theory (reported, for the discussion)
-------------------------------------------------------------------------------
  - taper of the hexapole profile (the theory is hard edge with L_eq = 40 mm);
  - non-ideal doublet (printed: M11, M12, M21 of H1 -> H2);
  - finite fit basis / rays and the RK4 / order-3 field expansion.

Run (about 2 min): uv run python examples/other-examples/hexapole_rose_theory.py [output.png]
"""

import cmath
import math
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from hexapole_corrector import (
    H1_Z,
    H2_Z,
    LENGTH,
    MM,
    PARAXIAL,
    TAPER,
    VOLTAGE,
    Z_END,
    column,
    design,
    find_probe,
    fit,
    lenses,
    references,
    refine_k2,
    solve_corrector,
)

from em_ray_tracer import OpticalSystem, Plane, Rays
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.theory import hexapole_a2, rose_dc30, rose_dc30_profile, rose_strength

FACTORS = (0.5, 1.0, 1.5)  # K sweep, in units of the design strength K*


# region --- theory ---


def taper_factor(length, taper, n=200_001):
    """dC30(actual profile) / dC30(hard edge) at equal integrated K and equal L_eq.
    Assumes a smoothstep taper over the outer ``taper`` fraction of the half extent. Not applied
    to the theory: it is printed as the expected size of the profile deviation."""
    half = length / (2 - taper)
    x = np.linspace(-half, half, n)
    u = np.clip((half - np.abs(x)) / (taper * half), 0, 1)
    k = u * u * (3 - 2 * u) / length  # integrated strength 1 over the equivalent length
    return rose_dc30_profile(x, k, 1.0) / rose_dc30(1.0, length, 1.0)


def geometry(B0, probe_z, eps=1e-5):
    """Paraxial complex (lab-frame) maps source -> H1, H2, probe from two rays, and from them the
    maps H1 -> H2 and H2 -> probe plus the beam height h per unit image slope."""
    planes = [Plane(z=H1_Z, name="h1"), Plane(z=H2_Z, name="h2"), Plane(z=probe_z, name="probe")]
    system = OpticalSystem.from_components(*lenses(B0), *planes)
    state = torch.tensor(
        [[0, eps, 0, 0], [eps, 0, 0, 0]], dtype=get_default_dtype()
    )  # (w, omega) = (0, eps), (eps, 0)
    rays = Rays.from_state(state, voltage=VOLTAGE)
    with torch.no_grad():
        trace = PARAXIAL.trace(system, rays, z_end=Z_END)
    inv_in = np.linalg.inv(np.array([[0, eps], [eps, 0]], dtype=complex))

    def tmap(name):
        at = trace.planes[name]
        w = torch.complex(at.x, at.y).detach().numpy()
        om = torch.complex(at.xp, at.yp).detach().numpy()
        return np.array([[w[0], w[1]], [om[0], om[1]]]) @ inv_in

    m1, m2, mp = tmap("h1"), tmap("h2"), tmap("probe")
    t12 = m2 @ np.linalg.inv(m1)  # H1 centre -> H2 centre (ideal: -exp(i theta) I)
    t2p = mp @ np.linalg.inv(m2)  # H2 centre -> probe (ideal: A = 0, |B| = h)
    rho, sigma = m1[0, 1], mp[1, 1]  # w at H1, omega at probe, per source slope
    return dict(t12=t12, t2p=t2p, h=abs(rho) / abs(sigma))


# endregion --- theory ---


def evaluate(B0, K1, K2):
    """One case at its own least-RMS plane: find the plane, rebuild the references there, fit
    there, and take h from the paraxial trace to that plane."""
    pz = find_probe(column(B0, K1, K2, LENGTH))
    ref = references(B0, pz)
    p = fit(column(B0, K1, K2, LENGTH, pz), ref, pz)["probe"]
    return dict(pz=pz, p=p, geo=geometry(B0, pz))


def dev(sim, theory):
    return 100.0 * (sim / theory - 1.0)


def main(output=None):
    # --- design strength, found as in hexapole_corrector.py but at the least-RMS plane ---
    B0 = design()
    z0 = find_probe(column(B0))
    ref0 = references(B0, z0)
    c0_z0 = float(fit(column(B0, probe_z=z0), ref0, z0)["probe"]["C30"])
    ratio0 = solve_corrector(B0, ref0, LENGTH, z0)
    t1 = 1e4
    c1 = float(fit(column(B0, t1, t1 * ratio0, LENGTH, z0), ref0, z0)["probe"]["C30"])
    K1 = t1 * math.sqrt(c0_z0 / (c0_z0 - c1))  # design strength from the K^2 extrapolation
    K2 = K1 * ratio0
    pz = find_probe(column(B0, K1, K2, LENGTH))
    K2 = refine_k2(B0, references(B0, pz), LENGTH, pz, K1, K2)
    print(f"K1 = {K1:.4g} m^-2, K2/K1 = {K2 / K1:.5f}  (K2 refined at the plane of the K1 pair)")

    # --- every case at its own least-RMS plane ---
    base = evaluate(B0, 0, 0)
    c0 = float(base["p"]["C30"])
    only = evaluate(B0, K1, 0)
    pairs = {f: evaluate(B0, f * K1, f * K2) for f in FACTORS}

    # --- geometry the theory needs, from the design-strength pair's own plane ---
    geo = pairs[1.0]["geo"]
    h, t12, t2p = geo["h"], geo["t12"], geo["t2p"]
    c_tel = abs(t12[1, 0])
    print("\nColumn geometry (paraxial, lab frame, at the design-strength pair's plane)")
    print(
        f"  h = |w_H / omega_probe|            = {h / MM:.4f} mm   (= f_OL for a thin objective)"
    )
    print(f"  |H1->H2 M11|                       = {abs(t12[0, 0]):.5f}   (ideal 1, i.e. M = -I)")
    print(f"  |H1->H2 M12| / h                   = {abs(t12[0, 1]) / h:.2e}   (ideal 0)")
    print(f"  |H1->H2 M21| = c                   = {c_tel:.4g} 1/m   (ideal 0)")
    print(f"  net rotation H1->H2 (mod pi)       = {cmath.phase(-t12[0, 0]):+.2e} rad (ideal 0)")
    print(
        f"  |H2->probe A| L / (2 |B|)          = {abs(t2p[0, 0]) * LENGTH / (2 * abs(t2p[0, 1])):.2e}"
    )
    print(f"  |H2->probe B| / h                  = {abs(t2p[0, 1]) / h:.5f}   (ideal 1)")
    print(
        f"  profile factor on dC30 (taper)     = {taper_factor(LENGTH, TAPER):.5f}   (NOT applied)"
    )

    # --- per-case table: each row at its own plane and its own h ---
    print("\ncase               probe z [mm]   h [mm]     C30 [mm]    |A2| [nm]")
    cases = [("no corrector", 0.0, base), ("H1 only (1.00)", K1, only)]
    cases += [(f"pair {f:.2f} K*", f * K1, pairs[f]) for f in FACTORS]
    for name, _, r in cases:
        print(
            f"{name:16s} {r['pz'] / MM:12.4f} {r['geo']['h'] / MM:8.4f} "
            f"{float(r['p']['C30']) / MM:+11.5f} {abs(complex(r['p']['C23'])) * 1e9:12.4g}"
        )

    # --- compare: alpha per point uses that point's own plane and h ---
    ks = np.array([f * K1 for f in FACTORS])
    dc30 = np.array([float(pairs[f]["p"]["C30"]) - c0 for f in FACTORS])
    alpha_pt_th = np.array([rose_dc30(1.0, LENGTH, pairs[f]["geo"]["h"]) for f in FACTORS])
    alpha_pt_sim = dc30 / ks**2
    print("\nper-strength alpha = dC30/K^2 [m^3]")
    for f, th, sim in zip(FACTORS, alpha_pt_th, alpha_pt_sim):
        print(f"  {f:.2f} K*: theory {th:.5g}  simulation {sim:.5g}  dev {dev(sim, th):+.3f} %")
    alpha_sim = float(np.sum(ks**2 * dc30) / np.sum(ks**4))
    scatter = float(np.max(np.abs(dc30 / (alpha_sim * ks**2) - 1)))

    alpha_th = float(alpha_pt_th[FACTORS.index(1.0)])
    a2_h1 = abs(complex(only["p"]["C23"]))
    a2_th = hexapole_a2(K1, only["geo"]["h"])
    kstar_th = rose_strength(c0, LENGTH, geo["h"])
    kstar_sim = math.sqrt(-c0 / alpha_sim)
    kappa = a2_h1 / a2_th

    rows = [
        ("|K2/K1| for A2 = 0", 1.0, abs(K2 / K1), "ratio"),
        ("|A2|, H1 alone [nm]", a2_th * 1e9, a2_h1 * 1e9, "x"),
        ("alpha = dC30/K^2 [m^3]", alpha_th, alpha_sim, "x"),
        ("K* cancelling C30 [m^-2]", kstar_th, kstar_sim, "x"),
    ]
    print(f"\nround-lens C30 (at its own plane) c0 = {c0 / MM:+.5f} mm")
    print(f"{'quantity':28s} {'theory':>13s} {'simulation':>13s} {'dev [%]':>9s}")
    for name, th, sim, _ in rows:
        print(f"{name:28s} {th:13.5g} {sim:13.5g} {dev(sim, th):+9.3f}")
    print(f"orientation of K2/K1: {math.degrees(cmath.phase(K2 / K1)):+.4f} deg (theory 0)")
    print(f"K^2-law scatter of the sweep (max |dC30/(alpha K^2) - 1|): {scatter:.2e}")
    print(
        f"effective kick scale from A2: {kappa:.5f}; K^2 law then predicts alpha x {kappa**2:.5f}, "
        f"observed x {alpha_sim / alpha_th:.5f}"
    )
    print(
        f"max residual |A2| with the pair: "
        f"{max(abs(complex(pairs[f]['p']['C23'])) for f in FACTORS) * 1e9:.3g} nm "
        f"(H1 alone: {a2_h1 * 1e9:.3g} nm)"
    )

    figure(c0, alpha_th, ks, dc30, kstar_th, kstar_sim, rows, output)


def figure(c0, alpha_th, ks, dc30, kstar_th, kstar_sim, rows, output):
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11, 4.2), gridspec_kw=dict(width_ratios=[1.3, 1])
    )
    kk = np.linspace(0, 1.15 * max(kstar_th, kstar_sim, ks.max()), 200)
    ax1.plot(kk, (c0 + alpha_th * kk**2) / MM, color="#2a78d6", label="ideal theory")
    ax1.plot(ks, (c0 + dc30) / MM, "o", color="#eb6834", label="simulation (40 mm field)")
    ax1.axhline(0, color="#52514e", lw=0.6)
    ax1.axvline(kstar_th, color="#2a78d6", ls=":", lw=0.8)
    ax1.axvline(kstar_sim, color="#eb6834", ls=":", lw=0.8)
    ax1.set_xlabel("K1 = K2 [m$^{-2}$]")
    ax1.set_ylabel("probe C30 [mm]")
    ax1.set_title("C30 with the hexapole pair")
    ax1.legend(frameon=False)

    labels = [r[0] for r in rows]
    devs = [dev(r[2], r[1]) for r in rows]
    ax2.barh(labels, devs, color="#eb6834")
    ax2.axvline(0, color="#52514e", lw=0.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("(simulation / theory - 1) [%]")
    ax2.set_title("Deviation from ideal theory")
    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=170, bbox_inches="tight")
        print(f"saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

"""Plot the axial profiles of Glaser's magnetic lens and Schiske's electrostatic lens.

Glaser:   B_z(z) = B0 / (1 + (z/a)^2)
Schiske:  Phi(z) = Phi0 * (1 - k^2 / (1 + (z/a)^2))

Run: uv run python examples/plot_glaser_schiske_error.py [output.png]
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

MM = 1e-3


def glaser(z, B0, a):
    return B0 / (1 + (z / a) ** 2)


def schiske(z, Phi0, k, a):
    return Phi0 * (1 - k**2 / (1 + (z / a) ** 2))


def main(output=None):
    z = np.linspace(-20, 20, 1000) * MM  # [m]
    zmm = z / MM

    B0, a = 0.1, 4 * MM  # reference Glaser lens [T, m]
    Phi0, k = 10e3, 0.7  # reference Schiske lens [V]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False)

    # Glaser: vary a
    ax = axes[0, 0]
    for aa in (2, 4, 8):
        ax.plot(zmm, glaser(z, B0, aa * MM), label=f"a = {aa} mm")
    ax.set_title(r"Glaser: $B_z(z) = B_0/(1+(z/a)^2)$, $B_0$ = 0.1 T")
    ax.set_ylabel(r"$B_z$ [T]")
    ax.legend()

    # Glaser: vary B0
    ax = axes[0, 1]
    for b in (0.05, 0.1, 0.2):
        ax.plot(zmm, glaser(z, b, a), label=f"$B_0$ = {b} T")
    ax.axvline(a / MM, color="grey", ls=":", lw=0.8)
    ax.axvline(-a / MM, color="grey", ls=":", lw=0.8)
    ax.set_title("Glaser: varying $B_0$, a = 4 mm (dotted: z = ±a, half maximum)")
    ax.legend()

    # Schiske: vary k
    ax = axes[1, 0]
    for kk in (0.3, 0.7, 0.95):
        ax.plot(zmm, schiske(z, Phi0, kk, a) / 1e3, label=f"k = {kk}")
    ax.set_title(r"Schiske: $\Phi(z)=\Phi_0(1-k^2/(1+(z/a)^2))$, $\Phi_0$ = 10 kV, a = 4 mm")
    ax.set_xlabel("z [mm]")
    ax.set_ylabel(r"$\Phi$ [kV]")
    ax.legend()

    # Schiske: vary a
    ax = axes[1, 1]
    for aa in (2, 4, 8):
        ax.plot(zmm, schiske(z, Phi0, k, aa * MM) / 1e3, label=f"a = {aa} mm")
    ax.set_title("Schiske: varying a, k = 0.7")
    ax.set_xlabel("z [mm]")
    ax.legend()

    for ax in axes.ravel():
        ax.grid(alpha=0.3)
    fig.tight_layout()

    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

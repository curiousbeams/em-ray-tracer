"""Plot the analytic axial potential and its field

    Phi(z) = Phi0 [ exp(K atan(Q (z + w/2))) - exp(K atan(Q (z - w/2))) ]
    E_z(z) = -dPhi/dz   (by autograd)

Run: uv run python examples/analytic_plot.py [output.png]   (use .pdf or .svg for vector output)
"""

import sys

import matplotlib.pyplot as plt
import torch

PHI0 = 1e3  # [V]
Q = 1e3  # [1/m]
K = 1.0
WIDTH = 10e-3  # [m]
SIGN = -1.0  # E_z = -dPhi/dz; set to +1.0 to plot the plain derivative

C_PHI = "#1f4e9c"
C_E = "#c8501e"


def analytic(z):
    return PHI0 * (
        torch.exp(K * torch.arctan(Q * (z + WIDTH / 2)))
        - torch.exp(K * torch.arctan(Q * (z - WIDTH / 2)))
    )


def main(output=None):
    z_t = torch.linspace(-30e-3, 30e-3, 4001, dtype=torch.float64, requires_grad=True)
    phi_t = analytic(z_t)
    (dphi_dz,) = torch.autograd.grad(
        phi_t.sum(), z_t
    )  # pointwise derivative (z_i only affects phi_i)
    z = z_t.detach().numpy()
    phi = phi_t.detach().numpy()
    ez = SIGN * dphi_dz.numpy()  # [V/m]

    peak = phi.max()
    z_peak = z[phi.argmax()]
    above = z[phi >= peak / 2]
    fwhm = above.max() - above.min()

    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "mathtext.fontset": "cm",
        }
    )
    fig, ax = plt.subplots(figsize=(6.4, 3.8))

    ax.plot(z * 1e3, phi / 1e3, color=C_PHI, lw=2)
    ax.fill_between(z * 1e3, phi / 1e3, color=C_PHI, alpha=0.08)

    # second y-axis: E_z in MV/m (= kV/mm)
    ax2 = ax.twinx()
    ax2.spines["right"].set_visible(True)
    ax2.plot(z * 1e3, ez / 1e6, color=C_E, lw=1.6, ls="--")
    ax2.set_ylabel(r"$E_z(z)$ [MV/m]", color=C_E)
    ax2.tick_params(axis="y", colors=C_E)
    ax2.spines["right"].set_color(C_E)

    # nominal gap edges z = ±w/2
    for s in (-1, 1):
        ax.axvline(
            s * WIDTH / 2 * 1e3,
            color="0.6",
            ls=":",
            lw=1,
            label=r"$z=\pm w/2$" if s == 1 else None,
        )

    ax.set_xlabel(r"$z$ [mm]")
    ax.set_ylabel(r"$\Phi(z)$ [kV]", color=C_PHI)
    ax.tick_params(axis="y", colors=C_PHI)
    ax.spines["left"].set_color(C_PHI)
    ax.set_xlim(z.min() * 1e3, z.max() * 1e3)
    ax.set_ylim(0, peak / 1e3 * 1.1)
    ax.set_title(
        rf"$\Phi_0={PHI0 / 1e3:g}$ kV, $K={K:g}$, $Q={Q:g}$ m$^{{-1}}$, $w={WIDTH * 1e3:g}$ mm",
        fontsize=10,
    )
    fig.tight_layout()

    print(f"peak {peak / 1e3:.2f} kV at z = {z_peak * 1e3:.2f} mm, FWHM {fwhm * 1e3:.2f} mm")
    print(f"E_z range {ez.min() / 1e6:.2f} to {ez.max() / 1e6:.2f} MV/m")
    if output:
        fig.savefig(output, dpi=300, bbox_inches="tight")
        print(f"saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

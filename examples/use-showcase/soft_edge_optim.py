"""Smooth analytic round lens + soft-edged aperture; optimize transmission via the lens shape.

Axial profile: B(z) = B0 / (1 + (z/a)^2)^p. Changing p reshapes the width and tails of the
bell non-linearly, so it is not a pure scaling in field value or z. p is learnable.

Run: uv run python examples/use-showcase/soft_edge_optim.py [output.png]
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from em_ray_tracer import OpticalSystem, OptimizerParams, Rays, RayTracer, Transmission
from em_ray_tracer.components import RoundFieldLens
from em_ray_tracer.components.thin import Aperture, Plane
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.solvers.ode import ODESolver
from em_ray_tracer.solvers.params import IntegratorParams
from em_ray_tracer.visualization import plot_rays

VOLTAGE = 1e4
B0, A = 0.1, 3e-3  # peak field [T], profile width [m]
Z_LENS, Z_APERTURE, Z_DET = 50e-3, 150e-3, 200e-3
TARGET = 0.3
N_ITERS = 20

p0 = torch.as_tensor(0, dtype=get_default_dtype())


def profile(z: torch.Tensor, shape_p=p0) -> torch.Tensor:
    # main bell: exponent set by p (width and tail weight change non-linearly)
    core = (1 + (z / A) ** 2) ** (-shape_p)

    # shoulder from asymmetric pole pieces: broader bell whose offset and
    # exponent both follow p, so the profile skews as p grows
    z_s = 0.8 * A * shape_p
    shoulder = (1 + ((z - z_s) / (2 * A)) ** 2) ** (-(1 + shape_p))

    # weak reversed-field lobe downstream, as from return flux (fixed shape)
    lobe = torch.exp(-(((z - 3.5 * A) / (1.2 * A)) ** 2))

    return B0 * (core + 0.35 * shoulder - 0.08 * lobe)


lens = RoundFieldLens.from_axial_analytical(
    axial=profile, fieldkind="magnetic", half_extent=8 * A, z=Z_LENS, name="lens"
)
lens.learn("field.params.shape_p")

beam_r0 = 0.4e-3
aperture = Aperture(radius=beam_r0, edge_width=0.1 * beam_r0, z=Z_APERTURE, name="aperture")
detector = Plane(z=Z_DET, name="detector")
system = OpticalSystem.from_components(lens, aperture, detector)

rays = Rays.from_disk(semiangle=5e-3, num_rays=4000, voltage=VOLTAGE)
# Few rays, only for drawing trajectories
plot_bundle = Rays.from_disk(semiangle=5e-3, num_rays=4000, voltage=VOLTAGE)

# ODE solver records every step, so the rays plot smoothly
solver = ODESolver.paraxial(IntegratorParams.RK4(dz=1e-4))
tracer = RayTracer.from_models(system, rays, solver=solver, z_end=Z_DET, verbose=False)


def transmission() -> float:
    with torch.no_grad():
        return float(tracer.trace().transmission("detector"))


def record_trajectories():
    with torch.no_grad():
        return RayTracer.from_models(
            system, plot_bundle, solver=solver, z_end=Z_DET, verbose=False
        ).trace(record=True)


def axial_field(z):
    with torch.no_grad():
        return lens.axial_derivative(0, z)["magnetic"].numpy()


z_axis = torch.linspace(Z_LENS - 8 * A, Z_LENS + 8 * A, 600, dtype=get_default_dtype())

# --- before ---
p_hist, t_hist = [p0.item()], [transmission()]
trace_before = record_trajectories()
field_before, p_before = axial_field(z_axis), p0.item()
print(f"initial: p = {p_hist[0]:.4f}, transmission = {t_hist[0]:.4f}")

# --- optimize one iteration at a time so p and transmission can be recorded.
# Calling optimize again continues with the same optimizer state. ---
for i in range(N_ITERS):
    tracer.optimize(
        Transmission(TARGET, plane="detector", at_least=False),
        num_iters=1,
        optimizer_params=OptimizerParams.LBFGS() if i == 0 else None,
    )
    p_hist.append(lens.field.params.shape_p.item())
    t_hist.append(transmission())
    print(f"iter {i + 1:3d}  loss {tracer.losses[-1]:.3e}  p {p_hist[-1]:.4f}  T {t_hist[-1]:.4f}")

# --- after ---
trace_after = record_trajectories()
field_after = axial_field(z_axis)
print(
    f"final:   p = {lens.field.params.shape_p.item():.4f}, transmission = {t_hist[-1]:.4f} (target {TARGET})"
)

# --- figure ---
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True)

# rays before / after
for ax, trace, title in (
    (axes[0, 0], trace_before, f"Rays before (p = {p_before:.3f})"),
    (axes[0, 1], trace_after, f"Rays after (p = {lens.field.params.shape_p.item():.3f})"),
):
    plot_rays(
        trace,
        system=None,
        ax=ax,
        color="tab:blue",
        linewidth=0.7,
        off_axis_scale="mm",
        on_axis_scale="mm",
        invert_orientation=True,
    )
    ax.axhline(Z_LENS * 1e3, color="gray", ls=":", lw=0.8)
    ax.axhline(Z_APERTURE * 1e3, color="tab:red", ls="--", lw=0.8)
    ax.axhline(Z_DET * 1e3, color="k", ls="--", lw=0.8)
    ax.set_title(title)

# field profile before / after
ax = axes[0, 2]
zmm = (z_axis.numpy() - Z_LENS) * 1e3
ax.plot(zmm, field_before * 1e3, label=f"before, p = {p_before:.3f}")
ax.plot(zmm, field_after * 1e3, label=f"after, p = {lens.field.params.shape_p.item():.3f}")
ax.set_xlabel("z - z_lens [mm]")
ax.set_ylabel("B [mT]")
ax.set_title("Axial field profile")
ax.legend()

# convergence: loss
it = np.arange(1, len(tracer.losses) + 1)
ax = axes[1, 0]
ax.semilogy(it, np.maximum(tracer.losses, 1e-16), "o-")
ax.set_xlabel("iteration")
ax.set_ylabel("loss")
ax.set_title("Loss convergence")
ax.grid(alpha=0.3)

# convergence: transmission vs target
ax = axes[1, 1]
ax.plot(np.arange(len(t_hist)), t_hist, "o-", label="transmission")
ax.axhline(TARGET, color="tab:red", ls="--", label=f"target {TARGET}")
ax.set_xlabel("iteration")
ax.set_ylabel("transmission")
ax.set_title("Transmission")
ax.legend()
ax.grid(alpha=0.3)

# convergence: shape parameter
ax = axes[1, 2]
ax.plot(np.arange(len(p_hist)), p_hist, "o-", color="tab:green")
ax.set_xlabel("iteration")
ax.set_ylabel("shape parameter p")
ax.set_title("Learned parameter")
ax.grid(alpha=0.3)

if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], dpi=150)
    print(f"saved {sys.argv[1]}")
else:
    plt.show()

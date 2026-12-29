"""An einzel lens solved with ring-charge boundary elements, traced with ring-sum fields.

Three coaxial tubes of radius R = 2 mm: a 4 mm middle tube between two 20 mm outer ones, with
1 mm gaps. A short boundary-element solve (numpy only) puts a surface charge on each tube, as
rings. On the axis the potential of the rings is a sum, phi(0, z) = sum_i c_i / R_i, whose
derivatives ``fields.rings`` evaluates in closed form at every order.

1. Solve once per electrode at 1 V, so one set of rings serves every set of voltages: the
   field's ``scale`` holds one voltage per electrode.
2. Trace: the focal length, and C30 fitted at the image of a point 200 mm before the lens,
   referred to the image side (``rescaled``). It is close to the thin-lens estimate
   (1 + |M|)^4 Cs, with Cs = 5.6 m for an object at infinity: a weak einzel lens has a large Cs.
3. Learn: the middle voltage that gives a 30 mm focal length, with LBFGS on the focal length,
   which em-ray-tracer differentiates with respect to the voltage (``field.scale``).
4. Shift: the lens moved 1 µm sideways adds a dipole harmonic, a_1 = dx phi''/2, here a
   ``RingMultipoleField``; the image moves as it does for the lens shifted by em-ray-tracer.

Handing the same sum to ``RoundFieldLens.from_axial_analytical`` gives the same numbers, but its
derivatives nest autograd over every ring at every z of the trace, which takes gigabytes.

Left: the axial potential of each electrode at 1 V. Right: rays from the object point through
the lens at the learned voltage.

Run (about 20 s): uv run python examples/use-showcase/bem_einzel_lens.py [output.png]
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

from em_ray_tracer import (
    AberrationBasis,
    FocalLength,
    ODESolver,
    OpticalSystem,
    OptimizerParams,
    Plane,
    Rays,
    RayTracer,
)
from em_ray_tracer.components import MultipoleFieldLens, RoundFieldLens
from em_ray_tracer.fields import RingAxialField, RingMultipoleField, Rings
from em_ray_tracer.solvers.params import IntegratorParams

torch.set_default_dtype(torch.float64)

EPS0 = 8.8541878128e-12
R, MIDDLE, GAP, OUTER = 2e-3, 4e-3, 1e-3, 20e-3
TUBES = [  # (z start, z end, panels): entrance, middle, exit
    (-MIDDLE / 2 - GAP - OUTER, -MIDDLE / 2 - GAP, 100),
    (-MIDDLE / 2, MIDDLE / 2, 60),
    (MIDDLE / 2 + GAP, MIDDLE / 2 + GAP + OUTER, 100),
]
HALF = 20e-3  # the field's extent: +-10 R, inside the outer tubes
BEAM = 10e3  # beam voltage [V]
V_MIDDLE = -5e3
Z_OBJECT = -200e-3
DZ = 0.05e-3
GAUSS_X, GAUSS_W = np.polynomial.legendre.leggauss(8)


def ellipk(m):
    """The complete elliptic integral K(m), from the arithmetic-geometric mean."""
    a, b = np.ones_like(m), np.sqrt(1 - m)
    for _ in range(12):
        a, b = (a + b) / 2, np.sqrt(a * b)
    return np.pi / (2 * a)


def solve():
    """Surface charges for each electrode at 1 V and the others at 0 V.

    Each tube is a thin sheet split into panels, finer towards its ends, where the charge
    piles up. Panel j carries a uniform surface charge sigma_j; a ring of it of length ds holds
    sigma_j 2 pi R ds and gives the potential sigma_j R ds K(m) / (pi eps0 d) at a distance d
    from its far side, with m = 4 R r / d^2. Requiring 1 V or 0 V at every panel's midpoint
    gives a dense linear system with one right-hand side per electrode. A panel's own potential
    at its midpoint is that of a short band, sigma L / (2 pi eps0) (ln(16 R / L) + 1).

    Returns the rings of the axial sum: radius, z, and weight per electrode."""
    edges = [
        z0 + (z1 - z0) * (1 - np.cos(np.pi * np.arange(n + 1) / n)) / 2 for z0, z1, n in TUBES
    ]
    lo = np.concatenate([e[:-1] for e in edges])
    hi = np.concatenate([e[1:] for e in edges])
    electrode = np.concatenate([np.full(n, k) for k, (_, _, n) in enumerate(TUBES)])
    mid, length = (lo + hi) / 2, hi - lo
    z_ring = mid[:, None] + GAUSS_X * length[:, None] / 2  # (panel, node)
    ds = GAUSS_W * length[:, None] / 2

    d2 = (2 * R) ** 2 + (mid[:, None, None] - z_ring[None]) ** 2  # collocation point, panel, node
    G = (
        R * ds * ellipk(np.clip(4 * R * R / d2, 0, 1 - 1e-16)) / (np.pi * EPS0 * np.sqrt(d2))
    ).sum(-1)
    G[np.diag_indices_from(G)] = length / (2 * np.pi * EPS0) * (np.log(16 * R / length) + 1)
    unit = (electrode[:, None] == np.arange(len(TUBES))).astype(float)  # (panel, electrode)
    sigma = np.linalg.solve(G, unit)

    # on the axis a ring of charge q gives q / (4 pi eps0 R_i): weight sigma R ds / (2 eps0)
    weight = sigma[:, None, :] * (R * ds / (2 * EPS0))[..., None]  # (panel, node, electrode)
    radius = np.full(z_ring.size, R)
    return radius, z_ring.ravel(), weight.reshape(-1, len(TUBES))


def trace_cone(lens, z_image, solver):
    system = OpticalSystem.from_components(lens, Plane(z=z_image, name="image"))
    rays = Rays.from_cone(semiangle=0.4e-3, n_azimuthal=8, n_shells=3, z=Z_OBJECT, voltage=BEAM)
    return RayTracer.from_models(system, rays, solver=solver, verbose=False)


def main(output=None):
    radius, z_ring, weight = solve()
    rings = Rings(radius, z_ring, weight)  # three sums, one per electrode
    print(f"{len(z_ring)} rings on {len(TUBES)} electrodes")

    # 1-2. one voltage per electrode
    field = RingAxialField(rings, "electrostatic", HALF, scale=[0.0, V_MIDDLE, 0.0])
    lens = RoundFieldLens(field, z=0.0, name="einzel")
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=DZ))
    with torch.no_grad():
        f = OpticalSystem.from_components(lens).focal_length(voltage=BEAM).abs()
        z_image, m = OpticalSystem.from_components(lens).gaussian_image(Z_OBJECT, voltage=BEAM)
        c = trace_cone(lens, float(z_image), solver).fit_aberrations(AberrationBasis.axial(3))
    M = float(m.real)  # an electrostatic lens doesn't rotate the image
    c30 = float(c.rescaled(slope_scale=1 / abs(M))["C30"])  # image-side angles
    print(
        f"middle tube at {V_MIDDLE / 1e3:.0f} kV, {BEAM / 1e3:.0f} kV beam: f = {float(f) * 1e3:.3f} mm; "
        f"object at {Z_OBJECT * 1e3:.0f} mm images at {float(z_image) * 1e3:.2f} mm, "
        f"M = {M:.4f}, C30 = {c30:.2f} m"
    )

    # 3. learn the middle voltage for f = 30 mm: the middle electrode's sum alone, times its
    #    voltage, which is the parameter "field.scale"
    middle = RoundFieldLens(
        RingAxialField(Rings(radius, z_ring, weight[:, 1]), "electrostatic", HALF, scale=V_MIDDLE),
        z=0.0,
        name="einzel",
    ).learn("field.scale")
    system = OpticalSystem.from_components(middle)
    rays = Rays.from_cone(semiangle=1e-3, z=-HALF, voltage=BEAM)
    tracer = RayTracer.from_models(system, rays, solver=solver, verbose=False)
    tracer.optimize(FocalLength(30e-3), num_iters=10, optimizer_params=OptimizerParams.LBFGS())
    with torch.no_grad():
        f = system.focal_length(voltage=BEAM).abs()
    v_learned = float(middle.field.scale.detach())
    print(f"learned middle voltage {v_learned:.2f} V: f = {float(f) * 1e3:.6f} mm (target 30 mm)")

    # 4. the lens moved by dx along x: to first order a dipole harmonic a_1 = dx phi''/2, which
    #    is half the second derivative of the same rings
    dx = 1e-6
    shifted = MultipoleFieldLens(
        RingMultipoleField(
            {0: rings, 1: Rings(radius, z_ring, weight * dx / 2, derivative=2)},
            "electrostatic",
            HALF,
            scale=[0.0, V_MIDDLE, 0.0],
        ),
        z=0.0,
    )
    moved = RoundFieldLens(field, z=0.0, shift=(dx, 0.0))
    for name, model in (("dipole harmonic", shifted), ("shifted lens", moved)):
        with torch.no_grad():
            fit = trace_cone(model, float(z_image), solver).fit_aberrations(
                AberrationBasis.axial(3)
            )
        image = complex(fit["shift"]).real
        print(f"lens moved {dx * 1e6:.0f} µm, {name}: image moves {image * 1e6:+.5f} µm")

    figure(rings, middle, v_learned, output)


def figure(rings, middle, v_learned, output):
    z = torch.linspace(-HALF, HALF, 801)
    with torch.no_grad():
        unit = rings.derivative(0, z).numpy()  # (z, electrode) at 1 V each
        z_image, _ = OpticalSystem.from_components(middle).gaussian_image(Z_OBJECT, voltage=BEAM)
        z_end = float(z_image) + 20e-3
        system = OpticalSystem.from_components(middle, Plane(z=z_end, name="end"))
        rays = Rays.from_cone(
            semiangle=0.12e-3, n_azimuthal=2, n_shells=4, z=Z_OBJECT, voltage=BEAM
        )
        solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=DZ))
        trajectory = (
            RayTracer.from_models(system, rays, solver=solver, verbose=False)
            .trace(record=True)
            .trajectory
        )

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, name in enumerate(("entrance", "middle", "exit")):
        left.plot(z.numpy() * 1e3, unit[:, k], label=f"{name} tube at 1 V")
    left.plot(z.numpy() * 1e3, unit.sum(1), "k--", lw=0.8, label="all at 1 V")
    for z0, z1, _ in TUBES:
        left.axvspan(max(z0, -HALF) * 1e3, min(z1, HALF) * 1e3, color="0.9", lw=0)
    left.set(xlabel="z (mm)", ylabel="axial potential (V)", title="unit solutions")
    left.legend(fontsize=8)

    zt = trajectory.z.numpy() * 1e3
    right.plot(zt, trajectory.state[:, :, 0].numpy() * 1e6, color="C0", lw=0.7)
    for z0, z1, _ in TUBES:
        right.axvspan(z0 * 1e3, z1 * 1e3, color="0.9", lw=0)
    right.axvline(float(z_image) * 1e3, color="0.5", ls="--", lw=0.8)
    right.set(
        xlabel="z (mm)",
        ylabel="x (µm)",
        title=f"middle tube at {v_learned:.0f} V, f = 30 mm",
        xlim=(-HALF * 1e3 - 10, z_end * 1e3),
    )
    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight")
        print(f"saved {output}")
    else:
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

"""An einzel lens solved with ring-charge boundary elements, traced with ring-sum fields.

Three coaxial tubes of radius R = 2 mm: a 4 mm middle tube between two 20 mm outer ones, with
1 mm gaps. ``fields.RoundBEM`` puts a surface charge on each tube, as rings. On the axis the
potential of the rings is a sum, phi(0, z) = sum_i c_i / R_i, whose derivatives ``fields.rings``
evaluates in closed form at every order.

1. Solve once per electrode at 1 V, so one set of rings serves every set of voltages: the
   field's ``scale`` holds one voltage per electrode.
2. Trace: the focal length, and C30 fitted at the image of a point 200 mm before the lens,
   referred to the image side (``rescaled``). It is close to the thin-lens estimate
   (1 + |M|)^4 Cs, with Cs = 5.6 m for an object at infinity: a weak einzel lens has a large Cs.
3. Learn: the middle voltage that gives a 30 mm focal length, with LBFGS on the focal length,
   which em-ray-tracer differentiates with respect to the voltage (``field.scale``).
4. Shift: the lens moved 1 µm sideways adds a dipole harmonic, a_1 = dx phi''/2, here a
   ``RingMultipoleField`` from ``RoundBEM.dipole_rings``; the image moves as it does for the lens
   shifted by em-ray-tracer. Moving the middle tube alone, which em-ray-tracer's own shift
   cannot do, moves the image by a different amount.

Handing the same sum to ``RoundFieldLens.from_axial_analytical`` gives the same numbers, but its
derivatives nest autograd over every ring at every z of the trace, which takes gigabytes.

Left: the axial potential of each electrode at 1 V. Right: rays from the object point through
the lens at the learned voltage.

Run (about 20 s): uv run python examples/use-showcase/bem_einzel_lens.py [output.png]
"""

import sys

import matplotlib.pyplot as plt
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
from em_ray_tracer.fields import RingAxialField, RingMultipoleField, RoundBEM
from em_ray_tracer.solvers.params import IntegratorParams

torch.set_default_dtype(torch.float64)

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


def solve():
    """The three tubes as thin sheets, cut into panels that are finer towards their ends,
    where the charge piles up (cosine spacing), and solved once per electrode at 1 V."""
    bem = RoundBEM()
    for z0, z1, n in TUBES:
        bem.electrode([(R, z0), (R, z1)], n=n, grade=1.0)
    bem.solve()
    return bem


def trace_cone(lens, z_image, solver):
    system = OpticalSystem.from_components(lens, Plane(z=z_image, name="image"))
    rays = Rays.from_cone(semiangle=0.4e-3, n_azimuthal=8, n_shells=3, z=Z_OBJECT, voltage=BEAM)
    return RayTracer.from_models(system, rays, solver=solver, verbose=False)


def main(output=None):
    bem = solve()
    rings = bem.rings()  # three sums, one per electrode, two rings per panel
    print(f"{bem.panels} panels, {rings.radius.numel()} rings on {bem.electrodes} electrodes")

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
        RingAxialField(bem.rings(electrodes=[1]), "electrostatic", HALF, scale=V_MIDDLE),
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

    # 4. the lens moved by dx along x: to first order a dipole harmonic a_1 = dx phi''/2; with
    #    every electrode moved the corrections cancel, with one alone they don't
    dx = 1e-6

    def dipole(electrodes):
        harmonics = {0: rings, 1: bem.dipole_rings(electrodes, shift=dx)}
        field = RingMultipoleField(harmonics, "electrostatic", HALF, scale=[0.0, V_MIDDLE, 0.0])
        return MultipoleFieldLens(field, z=0.0)

    models = (
        ("dipole harmonic", dipole([0, 1, 2])),
        ("shifted lens", RoundFieldLens(field, z=0.0, shift=(dx, 0.0))),
        ("middle tube alone", dipole([1])),
    )
    for name, model in models:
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

"""
Trajectory through FEM export of counterpole lens.

Input dataset is currently incorrect
"""

import torch
import math
import matplotlib.pyplot as plt

from em_ray_tracer.components.field_lenses import FieldLens
from em_ray_tracer.solvers import SolverParams, IntegratorParams
from em_ray_tracer import Aperture, OpticalSystem, Plane, Rays, RayTracer, SpotSize, ThinLens
from em_ray_tracer.visualization import Standardplots
from viz_counter import plot_field_3d

from em_ray_tracer.fields.sampled import FieldMap3D

_orig_evaluate = FieldMap3D.evaluate
_reported = [False]

def _debug_evaluate(self, x, y, z, **kw):
    eps = 1e-9
    lims = [(float(g[0]) + eps, float(g[-1]) - eps) for g in self.grid]
    for name, v, (lo, hi) in zip("xyz", (x, y, z), lims):
        if not _reported[0] and ((v < lo).any() or (v > hi).any()):
            _reported[0] = True
            bad = v[(v < lo) | (v > hi)].flatten()[0]
            print(f"first violation: axis {name} = {float(bad):.4g}, "
                  f"allowed [{lo:.4g}, {hi:.4g}], at z = {float(z.flatten()[0]):.5g}")
    x = x.clamp(*lims[0]); y = y.clamp(*lims[1]); z = z.clamp(*lims[2])
    return _orig_evaluate(self, x, y, z, **kw)

FieldMap3D.evaluate = _debug_evaluate

counterpole=FieldLens.from_csv(path="examples/other-examples/B_grid_I4A_N500_AT2000(in).csv",centerxy=(210e-3,214e-3),z=0,B_kwargs={"extrapolate":"error"})

f = counterpole.field
i = int(f.grid[0].abs().argmin()); j = int(f.grid[1].abs().argmin())   # node nearest the axis
z_raw = f.grid[2].numpy() * 1e3
bz_raw = f.B[i, j, :, 2].numpy()

zs = torch.linspace(float(f.grid[2][0]) + 1e-9, float(f.grid[2][-1]) - 1e-9, 2000, dtype=torch.float64)
zero = torch.zeros_like(zs)
with torch.no_grad():
    _, B, _ = f.evaluate(zero + float(f.grid[0][i]), zero + float(f.grid[1][j]), zs)

plt.plot(zs.numpy() * 1e3, B[:, 2].numpy(), label="spline Bz")
plt.plot(z_raw, bz_raw, "ko", ms=3, label="raw nodes")
plt.xlabel("z [mm]"); plt.ylabel("Bz [T]"); plt.legend(); plt.show()
print("grid spacing [mm]:", [float(s) * 1e3 for s in f.spacing])

system = OpticalSystem.from_components(counterpole)
rays = Rays.from_parallel(radius=1e-3, num_rays=10, voltage=1e4,z=counterpole.z_start)
solver=SolverParams.NonParaxial(expansion_order=1, integrator=IntegratorParams.RK4(dz=1e-5))
tracer = RayTracer.from_models(system, rays,solver=solver, verbose=False)

# plane of least confusion: a plane whose z is learned to minimize the RMS spot of the rays
# that reach it, starting from the detector
"""system.add(Plane(z=2.0, name="POLC").learn("z"))
tracer.optimize(SpotSize(plane="POLC"), num_iters=5)
system["POLC"].freeze()"""

trace = tracer.trace(record=True)
#z_image, magnification = tracer.gaussian_image()
print(system)
"""print(f"image of the source at z = {z_image.item():.4f} m, M = {magnification.item():.4g}")
print(f"plane of least confusion at z = {system['POLC'].z.item():.4f} m")
print(f"{int(trace.final.alive.sum())} of {rays.num_rays} rays reach the detector")"""

plot_field_3d(counterpole, trace)
plt.show()   # add: import matplotlib.pyplot as plt

Standardplots.single(trace, system, title="Counterpole setup")
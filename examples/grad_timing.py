import torch
from time import perf_counter

from em_ray_tracer.components import Aperture, Plane, RoundFieldLens
from em_ray_tracer.rays import Rays
from em_ray_tracer.system import OpticalSystem
from em_ray_tracer.tracer import RayTracer
from em_ray_tracer.solvers import SolverParams, IntegratorParams, SolverBase
from em_ray_tracer.visualization import Standardplots


def analytic(z: torch.Tensor):
    phi0 = 8e3
    Q = 1e3
    K = 1
    width = 10e-3
    phi = phi0 * (
        torch.exp(K * torch.arctan(Q * (z + width / 2)))
        - torch.exp(K * torch.arctan(Q * (z - width / 2)))
    )
    return phi


lens = RoundFieldLens.from_axial_analytical(
    axial=analytic, fieldkind="electrostatic", half_extent=50e-3, z=50e-3
)
lens.learn("z")
detector = Plane(z=100e-3, name="detector")
rays = Rays.from_disk(semiangle=4e-3, num_rays=256, voltage=1e4)
aperture = Aperture(5e-5, z=50e-3, edge_width=1e-5)
system = OpticalSystem.from_components(lens, detector, aperture).train(True)


tracer=RayTracer.from_models(system=system,rays=rays, solver=SolverParams.NonParaxial(expansion_order=5,integrator=IntegratorParams.RK4(dz=1e-4)))
per_out=tracer.trace()
per_loss=torch.sum(per_out.final.state)

with torch.no_grad():
    t0=perf_counter()
    outt=tracer.trace()
    losss=torch.sum(outt.final.state)
    t1=perf_counter()
    print("no_grad:",t1-t0)


t0=perf_counter()
out=tracer.trace()
loss=torch.sum(out.final.state)
t1=perf_counter()
print("with_grad:",t1-t0)

t0=perf_counter()
loss.backward()
t1=perf_counter()
print("backward:",t1-t0)
print(lens.z.grad)




"""Standardplots.multi_order(
    system=system,
    rays=rays,
    highest_order=5,
    show_fields=True,
    POLC_domain=(0.04, None),
    step_size=1e-3,
)
"""
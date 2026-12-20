import matplotlib.pyplot as plt

from em_ray_tracer.components.field_lenses import RoundFieldLens
from em_ray_tracer.solvers import SolverParams
from em_ray_tracer.system import OpticalSystem
from em_ray_tracer.tracer import Rays, RayTracer

glaser = RoundFieldLens.glaser(B0=0.2, a=4e-3, z=40e-3)
system = OpticalSystem.from_components(glaser)
rays = Rays.from_parallel(radius=1e-3, num_rays=100, z=-1e-2, voltage=5e4)
tracer = RayTracer.from_models(
    system=system,
    rays=rays,
    solver=SolverParams.NonParaxial(expansion_order=3),
    z_end=100e-3,
)

records = (True, "light", "light")
formats = ("r-", "r-", "r.")
fig, axes = plt.subplots(1, len(records), figsize=(16, 4.5), sharex=True, sharey=True)

for ax, record, fmt in zip(axes, records, formats):
    trace = tracer.trace(record=record)
    z = trace.trajectory.z
    state = trace.trajectory.state

    lines = ax.plot(z * 1e3, state[..., 0] * 1e3, fmt, linewidth=0.7)
    lines[0].set_label("Rays")  # one legend entry for all rays
    ax.axvline(40, color="k", linestyle="--", linewidth=1, label="Lens centre")

    ax.set_title(f"record={record!r}")
    ax.set_xlabel("z [mm]")
    ax.legend()
    ax.grid(alpha=0.3)

axes[0].set_ylabel("x [mm]")
fig.suptitle("Glaser lens, non-paraxial (order 3)")
fig.tight_layout()
plt.show()

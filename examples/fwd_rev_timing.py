import torch

from em_ray_tracer.components import RoundFieldLens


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


fieldlens = RoundFieldLens.from_axial_analytical(
    axial=analytic, fieldkind="electrostatic", half_extent=50e-3, z=50e-3
)
z = 50e-3
for _ in range(1000):
    fieldlens.axial_derivative(1, z)
fieldlens.field.timing_stats()  # prints the table, returns a nested dict
fieldlens.field.timing_stats()[1]["fwd"]["mean"]  # just the mean for order 1, fwd

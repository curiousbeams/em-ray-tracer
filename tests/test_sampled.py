""" """

import numpy
import pytest
import torch

from em_ray_tracer.components.field_lenses import RoundFieldLens
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.fields.sampled import SampledAxialField

# --- General setup ---

GLASER = dict(B0=0.1, a=4e-3)
SCHISKE = dict(k=0.5, a=4e-3, voltage=1e4)
VOLTAGE = 1e4
delimiter = ","
z0 = 0

# --- create sample field ---
lens_B = RoundFieldLens.glaser(**GLASER, z=0)
lens_E = RoundFieldLens.schiske(**SCHISKE, z=0)
z_space = torch.linspace(lens_B.z_start, lens_B.z_end, 10**4)

# the fields' own profiles: the lenses built from the samples taper them, as lens_B and lens_E do
B_sampled = lens_B.field.derivative(0, z_space - lens_B.z)["magnetic"]
E_sampled = lens_E.field.derivative(0, z_space - lens_E.z)["electrostatic"]

# --- end ---


def test_sampled_axial_from_file(tmp_path):
    path = tmp_path / "glaser_schiske.csv"
    numpy.savetxt(
        path,
        torch.stack([z_space, B_sampled, E_sampled], dim=-1).cpu(),
        delimiter=delimiter,
    )

    # extract sample field:
    axial = SampledAxialField.from_file(
        str(path),
        ("magnetic", "electrostatic"),
        delimiter=delimiter,
        grounded_check=False,
    )
    # check match
    torch.testing.assert_close([lens_E.z_start, lens_E.z_end], [lens_B.z_start, lens_B.z_end])
    torch.testing.assert_close(axial.values[0], B_sampled)
    torch.testing.assert_close(axial.z_samples, z_space.to(dtype=get_default_dtype()))


@pytest.mark.float64
def test_sampled_derivatives():
    n: int = 1
    z_test = torch.linspace(lens_B.z_start, lens_B.z_end, 300)
    axial = RoundFieldLens.from_axial_samples(
        z_samples=z_space - z0,
        values=[E_sampled, B_sampled],
        kind_set=("electrostatic", "magnetic"),
        z=z0,
        grounded_check=False,
    )
    # the spline against the analytic profiles, before the lenses' tapers
    B_dsample = axial.field.derivative(n, z_test - z0)["magnetic"]
    E_dsample = axial.field.derivative(n, z_test - z0)["electrostatic"]

    torch.testing.assert_close(
        B_dsample, lens_B.field.derivative(n, z_test - lens_B.z)["magnetic"]
    )
    torch.testing.assert_close(
        E_dsample, lens_E.field.derivative(n, z_test - lens_E.z)["electrostatic"]
    )


def test_sampled_lens_away_from_the_origin_traces_nonparaxially():
    """The expansion reads the span's field kinds; it must not probe the field at z = 0, which
    lies outside these samples (with the default extrapolate="error" that used to raise)."""
    from em_ray_tracer import ODESolver, OpticalSystem, Plane, Rays
    from em_ray_tracer.solvers.params import IntegratorParams

    zs = torch.linspace(-0.2, 0.2, 2001, dtype=get_default_dtype())  # +-50a
    b = lens_B.field.derivative(0, zs)["magnetic"].detach()
    sampled = RoundFieldLens.from_axial_samples(
        z_samples=zs, values=b.unsqueeze(0), kind_set=("magnetic",), z=0.3
    )
    analytic = RoundFieldLens.glaser(**GLASER, z=0.3, extent=50)
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=2e-4))
    rays = Rays.from_parallel(1e-3, 3, z=0.05, voltage=VOLTAGE)
    finals = []
    for lens in (sampled, analytic):
        system = OpticalSystem.from_components(lens, Plane(z=0.6, name="out"))
        with torch.no_grad():
            finals.append(solver.trace(system, rays).final.state)
    rtol = 1e-6 if get_default_dtype() == torch.float64 else 1e-5
    torch.testing.assert_close(finals[0], finals[1], rtol=rtol, atol=1e-12)

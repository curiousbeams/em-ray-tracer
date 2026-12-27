"""Systems with field lenses survive to_config -> JSON -> from_config and trace the same rays."""

import json

import pytest
import torch

from em_ray_tracer import ODESolver, OpticalSystem, Plane, Rays, ThinLens
from em_ray_tracer.components import FieldLens, MultipoleFieldLens, RoundFieldLens
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.fields import AxialField
from em_ray_tracer.solvers.params import IntegratorParams

Z = 0.05
VOLTAGE = 1e4


# --- profiles a config can refer to by name: functions at the top level of a module ---


def bell(z, B0=0.02, a=4e-3):
    return B0 / (1 + (z / a) ** 2)


def ten_widths(a, **_):
    return 10 * a


def bell_and_dip(z):
    return torch.stack(
        [0.02 * torch.exp(-((z / 5e-3) ** 2)), -300 * torch.exp(-((z / 4e-3) ** 2))]
    )


def quadrupole(z):
    return 0.5 * torch.exp(-((z / 5e-3) ** 2))


def skew_quadrupole(z):
    return 0.2 * torch.exp(-((z / 4e-3) ** 2))


def hexapole(z):
    return 200 * torch.exp(-((z / 5e-3) ** 2))


# --- lenses, one per way of giving a field ---


def sampled(kinds=("magnetic", "electrostatic"), shift=0.0, **kwargs):
    zs = torch.linspace(-0.03, 0.03, 301, dtype=get_default_dtype())
    profiles = {"magnetic": bell(zs), "electrostatic": -300 * torch.exp(-((zs / 6e-3) ** 2))}
    return RoundFieldLens.from_axial_samples(
        zs + shift,
        torch.stack([profiles[k] for k in kinds]),
        kind_set=kinds,
        z=Z - shift,
        grounded_check=False,  # the bell is 2% of its peak at the ends
        **kwargs,
    )


def field_map(E=True, B=True, graded=False):
    dtype = get_default_dtype()
    xy = torch.linspace(-4e-3, 4e-3, 9, dtype=dtype)
    zs = torch.linspace(-1, 1, 21, dtype=dtype)
    zs = 0.02 * (zs + 0.3 * zs**3) / 1.3 if graded else 0.02 * zs
    x, y, z = torch.meshgrid(xy, xy, zs, indexing="ij")
    envelope = torch.exp(-((z / 6e-3) ** 2))
    zero = torch.zeros_like(x)
    data = [torch.stack([gx * x * envelope, gy * y * envelope, zero], -1) for gx, gy in SLOPES]
    spacing = (1e-3, 1e-3, torch.diff(zs) if graded else 2e-3)
    return FieldLens.from_3D_samples(
        data[0] if E else None,
        data[1] if B else None,
        origin=(-4e-3, -4e-3, -0.02),
        spacing=spacing,
        z=Z,
        B_kwargs={"order": 5},
        shift=(1e-4, 0.0),
    )


SLOPES = ((1e6, -1e6), (0.5, 0.5))  # of E [V/m^2] and B [T/m]


def multipole():
    return MultipoleFieldLens.from_axial_analytical(
        {2: (quadrupole, skew_quadrupole), 3: hexapole}, "magnetic", z=Z, half_extent=0.015
    )


def cut():
    lens = RoundFieldLens.glaser(0.02, 4e-3, z=Z, extent=8)
    lens.z_start, lens.z_end = 0.035, 0.06
    return lens


LENSES = {
    "glaser": lambda: RoundFieldLens.glaser(0.02, 4e-3, z=Z, extent=7, taper=0.3),
    "schiske": lambda: RoundFieldLens.schiske(0.4, 4e-3, VOLTAGE, z=Z),
    "misaligned": lambda: RoundFieldLens.glaser(
        0.02, 4e-3, z=Z, shift=(1e-4, 0.0), tilt=(0.0, 1e-3)
    ),
    "cut": cut,
    "analytic": lambda: RoundFieldLens.from_axial_analytical(
        bell, "magnetic", z=Z, half_extent=ten_widths, params={"a": 3e-3}
    ),
    "analytic, two kinds": lambda: RoundFieldLens.from_axial_analytical(
        bell_and_dip, ("magnetic", "electrostatic"), z=Z, half_extent=0.02
    ),
    "sampled": lambda: sampled(kinds=("magnetic",)),
    "sampled, two kinds": sampled,
    "sampled, off centre": lambda: sampled(shift=0.1),
    "sampled, smoothed": lambda: sampled(B_kwargs={"window_size": 20, "lam": 1e-3}),
    "multipole": multipole,
    "3D": field_map,
    "3D, E only": lambda: field_map(B=False),
    "3D, B only": lambda: field_map(E=False),
    "3D, graded": lambda: field_map(graded=True),
}


def system_with(lens):
    return OpticalSystem.from_components(
        ThinLens(power=2.0, z=0.005, name="C1"), lens, Plane(z=0.12, name="out")
    )


def reload(system):
    return OpticalSystem.from_config(json.loads(json.dumps(system.to_config())))


def trace(system):
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=1e-3))
    rays = Rays.from_state([[1e-4, 0.0, 0.0, 1e-3], [0.0, 2e-3, -2e-4, 0.0]], voltage=VOLTAGE)
    with torch.no_grad():
        return solver.trace(system, rays).planes["out"].state


@pytest.mark.parametrize("make", LENSES.values(), ids=LENSES)
def test_reloaded_system_traces_the_same_rays(make):
    system = system_with(make())
    before = trace(system)
    without = trace(OpticalSystem.from_components(system[0], system[2]))
    assert (before - without).abs().max() > 1e-6  # the lens acts on these rays
    rebuilt = reload(system)
    assert rebuilt.names == system.names
    # the config holds every number in full: the same trace, not a close one
    torch.testing.assert_close(trace(rebuilt), before, rtol=0.0, atol=0.0)


def test_config_holds_the_current_parameters():
    lens = LENSES["analytic"]()
    with torch.no_grad():
        lens.field.params["B0"].fill_(0.03)
        lens.z.fill_(0.06)
    system = system_with(lens)
    torch.testing.assert_close(trace(reload(system)), trace(system), rtol=0.0, atol=0.0)


def _local(z):
    def profile(z):
        return bell(z)

    return profile


@pytest.mark.parametrize("profile", [lambda z: bell(z), _local(0)], ids=["lambda", "local"])
@pytest.mark.parametrize("kind", ["axial", "multipole"])
def test_a_function_without_an_importable_name_is_refused(kind, profile):
    if kind == "axial":
        lens = RoundFieldLens.from_axial_analytical(profile, "magnetic", z=Z, half_extent=0.02)
    else:
        lens = MultipoleFieldLens.from_axial_analytical(
            {2: profile}, "magnetic", z=Z, half_extent=0.02
        )
    with pytest.raises(ValueError, match="top level of a module"):
        lens.config()


@pytest.mark.parametrize("name", ["no_such_module:bell", f"{__name__}:no_such_function", "bell"])
def test_a_function_that_cannot_be_found_is_named(name):
    config = system_with(LENSES["analytic"]()).to_config()
    config["components"][1]["field"]["axial"] = name
    with pytest.raises(ValueError, match=name):
        OpticalSystem.from_config(config)


class _NoConfig(AxialField):
    z_range = (-0.01, 0.01)

    def derivative(self, n, z):
        return {"magnetic": torch.zeros_like(z)}


def test_unsupported_fields_are_named():
    with pytest.raises(NotImplementedError, match="_NoConfig"):
        RoundFieldLens(_NoConfig(), z=Z).config()
    config = LENSES["glaser"]().config()
    config["field"]["type"] = "Nope"
    with pytest.raises(ValueError, match="Unknown field type 'Nope'"):
        OpticalSystem.from_config({"components": [config]})

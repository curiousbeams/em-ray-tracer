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


# --- samples that are not centred on their own z = 0 ---

HALF = 0.04
SHIFTS = [0.01, HALF, -HALF, 0.1, -0.1]  # inside, starting at 0, ending at 0, wholly off 0
KINDS = ("magnetic", "electrostatic")


def off_centre_lens(shift, z=0.1, lo=-HALF, hi=HALF, n=2001, kinds=KINDS, **kwargs):
    """The same field at the same place, with its samples' own z = 0 moved by ``shift``."""
    zs = torch.linspace(lo, hi, n, dtype=get_default_dtype())
    profiles = {
        "magnetic": lens_B.field.derivative(0, zs)["magnetic"].detach(),
        "electrostatic": 500 * torch.exp(-((zs / 6e-3) ** 2)),
    }
    return RoundFieldLens.from_axial_samples(
        zs + shift,
        torch.stack([profiles[k] for k in kinds]),
        kind_set=kinds,
        z=z - shift,
        grounded_check=False,
        **kwargs,
    )


def trace_through(*lenses, order=None, z_out=0.25):
    from em_ray_tracer import ODESolver, OpticalSystem, Plane, Rays
    from em_ray_tracer.solvers.params import IntegratorParams

    # dz does not divide the 80 mm extent, so roundoff in the ends can't change the step count
    rk4 = IntegratorParams.RK4(dz=4.9e-4)
    solver = ODESolver.paraxial(rk4) if order is None else ODESolver.nonparaxial(order, rk4)
    rays = Rays.from_state([[1e-4, 0.0, 0.0, 1e-3]], z=0.0, voltage=VOLTAGE)
    system = OpticalSystem.from_components(*lenses, Plane(z=z_out, name="out"))
    with torch.no_grad():
        return solver.trace(system, rays).planes["out"].state


@pytest.mark.float64
@pytest.mark.parametrize("order", [None, 3])
@pytest.mark.parametrize("shift", SHIFTS)
def test_rays_do_not_depend_on_where_the_samples_put_z_0(shift, order):
    lens = off_centre_lens(shift)
    assert float(lens.z_start) == pytest.approx(0.1 - HALF, abs=1e-12)
    assert float(lens.z_end) == pytest.approx(0.1 + HALF, abs=1e-12)
    expected = trace_through(off_centre_lens(0.0), order=order)
    torch.testing.assert_close(trace_through(lens, order=order), expected, rtol=1e-11, atol=1e-15)


@pytest.mark.float64
def test_off_centre_samples_superpose_with_another_lens():
    other = dict(B0=0.02, a=4e-3, z=0.13)
    got = trace_through(off_centre_lens(0.1), RoundFieldLens.glaser(**other))
    expected = trace_through(off_centre_lens(0.0), RoundFieldLens.glaser(**other))
    torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-15)


@pytest.mark.float64
def test_a_long_tail_on_one_side_leaves_the_lens_alone():
    """The taper is measured from the field, not from the middle of its samples, so a tail on
    one side does not bring the other side's taper into the lens."""
    lens = off_centre_lens(0.03, lo=-HALF, hi=0.12, n=4001, kinds=("magnetic",))
    ends = torch.stack([lens.z_start, lens.z_end])
    torch.testing.assert_close(
        ends, torch.tensor([0.06, 0.22], dtype=get_default_dtype()), rtol=0, atol=1e-12
    )
    assert lens.axial_derivative(0, ends)["magnetic"].abs().max() == 0
    near = torch.linspace(0.1 - 0.02, 0.1 + 0.06, 201, dtype=get_default_dtype())
    torch.testing.assert_close(
        lens.axial_derivative(0, near)["magnetic"],
        lens_B.field.derivative(0, near - 0.1)["magnetic"],
        rtol=1e-6,
        atol=1e-9,
    )


def test_hard_cut_follows_off_centre_samples():
    lens = off_centre_lens(0.1, taper=0.0, B_kwargs={"extrapolate": "clamp"})
    z = torch.tensor([0.05, 0.061, 0.139, 0.15], dtype=get_default_dtype())
    got = lens.axial_derivative(0, z)["magnetic"]
    assert got[0] == 0 and got[3] == 0
    assert got[1] > 0 and got[2] > 0


@pytest.mark.float64
@pytest.mark.parametrize("side", [(0.0605, 0.07), (0.14, 0.215)], ids=["lower", "upper"])
def test_off_centre_taper_derivatives_match_autograd(side):
    lens = off_centre_lens(0.1, hi=0.12, n=4001, kinds=("magnetic",))
    z = torch.linspace(*side, 23, dtype=get_default_dtype(), requires_grad=True)
    expected = lens.axial_derivative(0, z)["magnetic"]
    for n in (1, 2, 3):
        (expected,) = torch.autograd.grad(expected.sum(), z, create_graph=True)
        scale = float(expected.detach().abs().max())
        got = lens.axial_derivative(n, z)["magnetic"]
        torch.testing.assert_close(got, expected, rtol=1e-7, atol=1e-7 * scale)


# --- the splines that judge the one of the trace ---


@pytest.mark.float64
def test_refits_get_closer_to_the_derivatives_of_the_profile():
    zs = torch.linspace(-0.04, 0.04, 801, dtype=get_default_dtype())  # 0.025 a apart
    profiles = [
        lens_B.field.derivative(0, zs)["magnetic"].detach(),
        500 * torch.exp(-((zs / 6e-3) ** 2)),
    ]
    field = SampledAxialField(zs, profiles, KINDS, grounded_check=False)
    refits = field.refits(5)
    sizes = [refit.size for refit in refits]
    assert all(1.5 < b / a < 2.4 for a, b in zip(sizes, sizes[1:])), sizes
    z = torch.linspace(-0.02, 0.02, 101, dtype=get_default_dtype())
    exact = lens_B.field.derivative(5, z)["magnetic"]
    errors = [(r.derivatives((0, 5), z)[5]["magnetic"] - exact).abs().max() for r in refits]
    assert errors[0] > 0.5 * exact.abs().max()  # too coarse to see the lens
    assert min(errors) < 1e-3 * exact.abs().max()
    # both kinds come from one fit
    phi = refits[-1].derivatives((0,), z)[0]["electrostatic"]
    torch.testing.assert_close(phi, 500 * torch.exp(-((z / 6e-3) ** 2)))


def test_refits_are_kept_until_the_field_moves():
    field = off_centre_lens(0.0).field
    refits = field.refits(5)
    assert field.refits(5) is refits
    field.to(torch.float32)
    z = torch.zeros(1, dtype=torch.float32)
    assert field.refits(5) is not refits
    assert field.refits(5)[0].derivatives((0,), z)[0]["magnetic"].dtype == torch.float32


@pytest.mark.float64
def test_the_settings_of_a_refit_give_the_field_its_spline():
    """What the field does outside its samples stays as it was."""
    zs = torch.linspace(-0.04, 0.04, 201, dtype=get_default_dtype())
    values = lens_B.field.derivative(0, zs)["magnetic"].detach()
    field = SampledAxialField(zs, values, "magnetic", False, window_size=20, extrapolate="clamp")
    refit = field.refits(5)[1]
    same = field.with_spline(**refit.settings)
    assert same.B_kwargs == {"extrapolate": "clamp"} | refit.settings
    z = torch.linspace(-0.03, 0.03, 50, dtype=get_default_dtype())
    for n, expected in refit.derivatives((0, 5), z).items():
        torch.testing.assert_close(same.derivative(n, z), expected)


def test_too_few_samples_give_too_few_refits():
    """At least two are needed to compare. Nine samples can hold one spline of degree 7."""
    zs = torch.linspace(-0.04, 0.04, 9, dtype=get_default_dtype())
    field = SampledAxialField(zs, torch.exp(-((zs / 0.01) ** 2)), "magnetic", window_size=6)
    assert len(field.refits(5)) < 2


@pytest.mark.float64
def test_uneven_samples_leave_out_the_refits_that_fail():
    """Each step 1.3 times the one before: at degree 12 the finest splines have no solution."""
    side = 1e-3 * 1.3 ** torch.arange(-20, 9, dtype=get_default_dtype())
    zs = torch.cat((-side.flip(0), torch.zeros(1, dtype=side.dtype), side))
    field = SampledAxialField(zs, torch.exp(-((zs / 2e-3) ** 2)), "magnetic")
    assert 0 < len(field.refits(10)) < len(field.refits(5))

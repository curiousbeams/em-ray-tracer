"""The estimated error of the off-axis expansion (``LaplaceExpansion.first_omitted``, and
``LaplaceExpansion.refit_error`` for sampled profiles), against the exact field.

The exact field at a distance r from the axis follows from the profile F(z) on it, for F analytic
within r of z in the complex plane (Laplace's integral):

    F_z(r, z) = mean over t of F(z + i r cos t),
    F_r(r, z) = mean over t of i cos t F(z + i r cos t),    0 < t < pi,

which uses no derivative and no series. F is B for a magnetic lens and phi' for an electrostatic
one, whose field is E = -grad(phi)."""

import ast
import math
import re

import pytest
import torch

from em_ray_tracer.components.field_lenses import RoundFieldLens
from em_ray_tracer.fields.analytic import AxialAnalytical, GlaserField, SchiskeField
from em_ray_tracer.fields.laplace_axial import LaplaceExpansion
from em_ray_tracer.fields.rings import RingAxialField, Rings
from em_ray_tracer.fields.sampled import SampledAxialField
from em_ray_tracer.solvers.ode import _ExpansionError
from em_ray_tracer.system import FieldSpan

pytestmark = pytest.mark.float64
A = 1e-3  # half-width of the profiles [m]
DOUBLE = {"dtype": torch.float64}


def gaussian(z, B0=0.1, s=A):
    return B0 * torch.exp(-((z / s) ** 2) / 2)


def flat_top(z, B0=0.1, width=A, edge=0.3 * A):
    return B0 / 2 * (torch.tanh((z + width) / edge) - torch.tanh((z - width) / edge))


def schiske_slope(z, k=0.5, v=1e3):
    return v * k**2 * 2 * z / A**2 / (1 + (z / A) ** 2) ** 2


# name -> (field, kind, F for complex z)
PROFILES = {
    "glaser": (GlaserField(0.1, A), "magnetic", lambda z: 0.1 / (1 + (z / A) ** 2)),
    "gaussian": (AxialAnalytical(gaussian, "magnetic", 0.01), "magnetic", gaussian),
    "flat top": (AxialAnalytical(flat_top, "magnetic", 0.01), "magnetic", flat_top),
    "schiske": (SchiskeField(0.5, A, 1e3), "electrostatic", schiske_slope),
    "ring": (
        RingAxialField(Rings([A], [0.0], [1.0]), "electrostatic", 0.02),
        "electrostatic",
        lambda z: -z * (A**2 + z**2) ** -1.5,
    ),
}


def errors(name, order, r, z):
    """The estimated and the true error of the field at ``r`` and ``z``, over its peak."""
    field, kind, _ = PROFILES[name]
    expansion = LaplaceExpansion(field, order=order)
    return expansion.first_omitted(r, z)[kind] / peak(name), true_error(expansion, name, r, z)


def peak(name):
    return PROFILES[name][2](torch.linspace(-5 * A, 5 * A, 2001, **DOUBLE)).abs().max()


def true_error(expansion, name, r, z):
    """Of the field of ``expansion``, over the peak of the exact one."""
    _, kind, profile = PROFILES[name]
    cos = torch.cos((torch.arange(2000, **DOUBLE) + 0.5) * math.pi / 2000)
    true = []
    for ri, zi in zip(r, z, strict=True):
        values = profile(zi + 1j * ri * cos)
        exact = torch.stack([(1j * cos * values).mean().real, values.mean().real])
        e, b, _ = expansion.evaluate(ri.reshape(1), torch.zeros(1, **DOUBLE), zi)
        kept = (b if kind == "magnetic" else -e)[0, [0, 2]]
        true.append(torch.linalg.vector_norm(kept - exact))
    return torch.stack(true) / peak(name)


@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("name", PROFILES)
def test_the_estimate_is_the_error_close_to_the_axis(name, order):
    """Where the first terms left out are all that matters: the next ones are smaller by about
    (r / A)^2 = 1/400, times a factor of up to some tens for the steep edges."""
    z = torch.tensor([-1.7, -0.4, 0.15, 0.8, 2.3], **DOUBLE) * A
    estimate, true = errors(name, order, torch.full_like(z, 0.05 * A), z)
    torch.testing.assert_close(estimate, true, rtol=0.1, atol=1e-13)


@pytest.mark.parametrize("name", PROFILES)
def test_an_error_of_one_percent_is_estimated_within_a_small_factor(name):
    """At order 3, at the distance from the axis where the true error is 1%."""
    z = torch.linspace(-2.5 * A, 2.5 * A, 41, **DOUBLE)
    # closer to the axis than any singularity: 0.47 A from the axis, at +-A, for the flat top
    singular = (
        torch.hypot(z.abs() - A, torch.tensor(0.15 * math.pi * A, **DOUBLE))
        if name == "flat top"
        else torch.hypot(z, torch.tensor(A, **DOUBLE))
    )
    lo, hi = torch.zeros_like(z), 0.98 * singular
    reached = errors(name, 3, hi, z)[1] > 0.01
    assert reached.sum() > 20
    for _ in range(25):
        middle = (lo + hi) / 2
        above = errors(name, 3, middle, z)[1] > 0.01
        lo, hi = torch.where(above, lo, middle), torch.where(above, middle, hi)
    estimate, true = errors(name, 3, lo, z)
    ratio = (estimate / true)[reached]
    assert ratio.min() > 0.65
    assert ratio.max() < (3.5 if name == "flat top" else 2.1)


def test_the_estimate_is_slightly_low_at_the_centre_of_a_glaser_lens():
    """There B_z = B0 / sqrt(1 - (r/a)^2), whose terms all have one sign."""
    r = 0.4 * A
    estimate, true = errors("glaser", 3, torch.tensor([r], **DOUBLE), torch.zeros(1, **DOUBLE))
    assert float(estimate) == pytest.approx(3 / 8 * 0.4**4)
    assert float(true) == pytest.approx(1 / math.sqrt(1 - 0.4**2) - 1 - 0.4**2 / 2)
    assert estimate < true


# --- sampled profiles ---


def on_a_mesh(size):
    """Samples of a field that is linear between the nodes of a mesh, ``size`` apart."""

    def sampled(profile, z):
        node = torch.floor(z / size)
        lower, upper = profile(node * size), profile((node + 1) * size)
        return lower + (upper - lower) * (z / size - node)

    return sampled


def noisy(level, seed=0):
    def sampled(profile, z):
        values = profile(z)
        gen = torch.Generator().manual_seed(seed)  # drawn on the CPU: the same noise on any device
        noise = torch.randn(len(z), generator=gen, dtype=torch.float64, device="cpu").to(values)
        return values + level * values.abs().max() * noise

    return sampled


def rounded(digits):
    def sampled(profile, z):
        return torch.tensor([float(f"{v:.{digits - 1}e}") for v in profile(z).tolist()], **DOUBLE)

    return sampled


# name -> (distance between the samples, how they come from the profile)
SAMPLES = {
    "fine": (0.02 * A, lambda profile, z: profile(z)),
    "coarse": (0.1 * A, lambda profile, z: profile(z)),
    "six digits": (0.005 * A, rounded(6)),
    "noisy": (0.02 * A, noisy(1e-4)),
    "noisier": (0.02 * A, noisy(1e-3)),
    "few and noisy": (0.05 * A, noisy(1e-3)),
    "mesh": (0.013 * A, on_a_mesh(0.1 * A)),
}


def sampled_lens(name, samples, B_kwargs={}):
    field, kind, _ = PROFILES[name]
    step, sample = SAMPLES[samples]
    zs = torch.arange(-round(8 * A / step), round(8 * A / step) + 1, **DOUBLE) * step
    values = sample(lambda z: field.derivative(0, z)[kind].detach(), zs)
    return RoundFieldLens(
        SampledAxialField(zs, values, kind, grounded_check=False, **B_kwargs), z=0.0, taper=0.0
    )


def sampled_errors(name, samples, order, r, B_kwargs={}):
    """The largest estimated error, its uncertainty and the largest true error over the lens, all
    over the peak of the field, for rays that stay at the distance ``r`` from the axis."""
    kind, lens = PROFILES[name][1], sampled_lens(name, samples, B_kwargs)
    expansion = LaplaceExpansion(FieldSpan.of(lens), order=order)
    z = torch.linspace(-2.5 * A, 2.5 * A, 51, **DOUBLE)
    r = torch.full_like(z, r)
    error = expansion.refit_error(lens, r, z)[kind]
    estimate = torch.linalg.vector_norm(error.spline + error.omitted, dim=0).max() / peak(name)
    true = true_error(expansion, name, r, z).max()
    return float(estimate), float(error.uncertainty / peak(name)), float(true)


@pytest.mark.parametrize("order", [3, 5])
@pytest.mark.parametrize("name", ["glaser", "schiske", "flat top"])
@pytest.mark.parametrize("samples", SAMPLES)
def test_the_error_of_a_sampled_field_is_known_to_its_uncertainty(samples, name, order):
    """Whether it comes from the terms left out, from a spline that is too coarse or from one
    that follows the noise. On a mesh the estimate may be too low, because the error that all
    samples share does not show: size^2 / 12 times the second derivative, on average 0.6% of the
    peak for the Schiske field. It must not be too high there because of the kinks."""
    lowest = 0.0 if samples == "mesh" else 0.6
    for r in [0.05 * A, 0.15 * A, 0.3 * A]:
        estimate, uncertainty, true = sampled_errors(name, samples, order, r)
        if uncertainty < 0.3 * estimate and 0.005 < true < 0.05:
            assert lowest < estimate / true < 1.2
        if estimate - uncertainty > 0.01:
            assert true > 0.01
        if true > 0.02:
            assert max(estimate, uncertainty) > 0.01  # warns, or says that it can't tell


@pytest.mark.parametrize("order", [3, 5])
@pytest.mark.parametrize("name", ["glaser", "schiske", "flat top"])
def test_a_recommended_spline_lowers_the_true_error(name, order):
    """To about what the warning says, but for the mesh, whose samples share an error. The true
    error can be somewhat above the estimate, by the terms after the first ones left out."""
    recommended = []
    for samples in SAMPLES:
        lens = sampled_lens(name, samples)
        check = _ExpansionError((lens,), FieldSpan.of(lens), order, 0.01)
        z = torch.linspace(-2.5 * A, 2.5 * A, 51, **DOUBLE)
        for r in [0.05 * A, 0.15 * A, 0.3 * A]:
            message = check.message(torch.full_like(z, r), z) or ""
            found = re.search(r"B_kwargs=(\{.*?\})", message)
            if found:
                recommended.append(samples)
                before = sampled_errors(name, samples, order, r)[2]
                better = ast.literal_eval(found[1])
                estimate, uncertainty, after = sampled_errors(name, samples, order, r, better)
                assert after < before
                if samples != "mesh":
                    assert after < 1.5 * (estimate + uncertainty)
    assert recommended.count("coarse") == 3  # at every distance


def test_an_exact_profile_leaves_only_the_omitted_terms():
    """With fine samples of a smooth profile the estimate is that of the profile itself, but for
    the small error of the trace's spline."""
    r = 0.3 * A
    estimate, uncertainty, _ = sampled_errors("glaser", "fine", 3, r)
    z = torch.linspace(-2.5 * A, 2.5 * A, 51, **DOUBLE)
    analytic, _ = errors("glaser", 3, torch.full_like(z, r), z)
    assert estimate == pytest.approx(float(analytic.max()), rel=0.03)
    assert uncertainty < 1e-3 * estimate


def test_the_estimate_does_not_come_from_the_spline_of_the_trace():
    """At order 5 the first terms left out need derivatives 6 and 7, which are zero for a spline
    of degree 5: judged by itself it would never have an error."""
    estimate, _, true = sampled_errors("glaser", "fine", 5, 0.6 * A)
    assert true > 0.01
    assert 0.7 < estimate / true < 1

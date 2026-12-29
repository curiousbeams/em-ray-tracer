"""The estimated error of the off-axis expansion (``LaplaceExpansion.first_omitted``), against
the exact field.

The exact field at a distance r from the axis follows from the profile F(z) on it, for F analytic
within r of z in the complex plane (Laplace's integral):

    F_z(r, z) = mean over t of F(z + i r cos t),
    F_r(r, z) = mean over t of i cos t F(z + i r cos t),    0 < t < pi,

which uses no derivative and no series. F is B for a magnetic lens and phi' for an electrostatic
one, whose field is E = -grad(phi)."""

import math

import pytest
import torch

from em_ray_tracer.fields.analytic import AxialAnalytical, GlaserField, SchiskeField
from em_ray_tracer.fields.laplace_axial import LaplaceExpansion
from em_ray_tracer.fields.rings import RingAxialField, Rings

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
    field, kind, profile = PROFILES[name]
    peak = profile(torch.linspace(-5 * A, 5 * A, 2001, **DOUBLE)).abs().max()
    expansion = LaplaceExpansion(field, order=order)
    cos = torch.cos((torch.arange(2000, **DOUBLE) + 0.5) * math.pi / 2000)
    true = []
    for ri, zi in zip(r, z, strict=True):
        values = profile(zi + 1j * ri * cos)
        exact = torch.stack([(1j * cos * values).mean().real, values.mean().real])
        e, b, _ = expansion.evaluate(ri.reshape(1), torch.zeros(1, **DOUBLE), zi)
        kept = (b if kind == "magnetic" else -e)[0, [0, 2]]
        true.append(torch.linalg.vector_norm(kept - exact))
    return expansion.first_omitted(r, z)[kind] / peak, torch.stack(true) / peak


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

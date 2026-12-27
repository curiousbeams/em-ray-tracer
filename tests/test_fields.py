"""Analytic axial fields: derivatives, parameter names, and persistence."""

import copy
import io

import pytest
import torch

from em_ray_tracer import RoundFieldLens
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.fields import AxialField, GlaserField, SchiskeField

B0, K, A, volt = 0.01, 0.6, 0.0075, 3000
Z = torch.linspace(-0.05, 0.05, 41, dtype=get_default_dtype())


def autograd_derivative(profile, n, z):
    """The n-th derivative of a scalar profile by nested autograd, at each point of z."""
    f = profile
    for _ in range(n):
        f = torch.func.grad(f)
    return torch.func.vmap(f)(z)


@pytest.mark.float64
@pytest.mark.parametrize("n", range(8))
@pytest.mark.parametrize(
    "field, profile",
    [
        (GlaserField(B0=B0, a=A), lambda z: B0 / (1 + (z / A) ** 2)),
        (SchiskeField(k=K, a=A, voltage=volt), lambda z: volt * (-(K**2) / (1 + (z / A) ** 2))),
    ],
    ids=["glaser", "schiske"],
)
def test_derivatives_match_autograd(field, profile, n):
    # up to the 7th derivative, which the 3rd-order Laplace expansion needs
    expected = autograd_derivative(profile, n, Z)
    scale = expected.abs().max().item()
    single_field = next(iter(field.derivative(n, Z).values()))
    torch.testing.assert_close(single_field.detach(), expected, rtol=1e-9, atol=1e-12 * scale)


def test_parameters_keep_their_documented_names():
    assert dict(GlaserField(B0=B0, a=A).named_parameters()).keys() == {"B0", "a"}
    assert dict(SchiskeField(k=K, a=A, voltage=volt).named_parameters()).keys() == {
        "k",
        "a",
        "voltage",
    }
    lens = RoundFieldLens.glaser(B0=B0, a=A, z=0.0).learn("field.B0")
    assert lens.field.B0.requires_grad


@pytest.mark.parametrize(
    "lens",
    [
        RoundFieldLens.glaser(B0=B0, a=A, z=0.0),
        RoundFieldLens.schiske(k=K, a=A, voltage=volt, z=0.0),
    ],
    ids=["glaser", "schiske"],
)
def test_field_lenses_copy_and_save_after_use(lens):
    before = next(iter(lens.axial_derivative(3, Z).values())).detach()
    buffer = io.BytesIO()
    torch.save(lens, buffer)
    buffer.seek(0)
    for clone in (copy.deepcopy(lens), torch.load(buffer, weights_only=False)):
        single_field_clone = next(iter(clone.axial_derivative(3, Z).values()))
        torch.testing.assert_close(single_field_clone.detach(), before)


def test_schiske_rejects_a_reflecting_strength():
    with pytest.raises(ValueError, match="reflected"):
        SchiskeField(k=1.0, a=A, voltage=volt)


# --- the range of a field ---


class _Flat(AxialField):
    def derivative(self, n, z):
        return {"magnetic": torch.ones_like(z) if n == 0 else torch.zeros_like(z)}


class _Symmetric(_Flat):
    half_extent = 0.02


class _OffCentre(_Flat):
    z_range = (0.01, 0.05)


def test_a_field_gives_its_range_or_if_symmetric_its_half_extent():
    for field, ends, centre in [
        (_Symmetric(), (-0.02, 0.02), 0.0),
        (_OffCentre(), (0.01, 0.05), 0.03),
    ]:
        assert field.z_range == ends
        assert field.z_centre == pytest.approx(centre)
        lens = RoundFieldLens(field, z=0.1)
        assert float(lens.z_start) == pytest.approx(0.1 + ends[0])
        assert float(lens.z_end) == pytest.approx(0.1 + ends[1])
        middle = lens.axial_derivative(0, 0.1 + centre)["magnetic"]
        assert float(middle) == 1.0
    with pytest.raises(NotImplementedError, match="z_range"):
        _Flat().z_range


def test_builtin_symmetric_fields_have_a_range():
    lens = RoundFieldLens.glaser(0.05, 4e-3, z=0.0)
    assert lens.field.z_range == pytest.approx((-0.04, 0.04))
    assert lens.field.half_extent == pytest.approx(0.04)


class _CentredOnItsEnd(_OffCentre):
    z_centre = 0.01


def test_a_taper_needs_the_centre_inside_the_range():
    lens = RoundFieldLens(_CentredOnItsEnd(), z=0.0)
    with pytest.raises(ValueError, match="centre"):
        lens.axial_derivative(0, 0.02)
    untapered = RoundFieldLens(_CentredOnItsEnd(), z=0.0, taper=0.0)
    assert float(untapered.axial_derivative(0, 0.02)["magnetic"]) == 1.0

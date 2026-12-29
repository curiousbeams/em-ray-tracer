"""Analytic axial fields: derivatives, parameter names, persistence, and the tables of their
off-axis expansion."""

import copy
import io

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from em_ray_tracer import RoundFieldLens
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.fields import AxialField, GlaserField, LaplaceExpansion, SchiskeField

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


# --- tables of the off-axis expansion ---

EXPANDED = {
    "glaser": lambda: GlaserField(B0=B0, a=A),
    "schiske": lambda: SchiskeField(k=K, a=A, voltage=volt),
}


def uneven_z():
    """Unevenly spaced z in no particular order, one of them twice."""
    return torch.tensor([-2.1, 0.3, 0.31, 1.7, -0.4, 0.3], dtype=get_default_dtype()) * A


def off_axis():
    x = torch.tensor([0.0, 0.1, -0.2], dtype=get_default_dtype()) * A
    y = torch.tensor([0.0, 0.05, 0.15], dtype=get_default_dtype()) * A
    return x, y


def flat_field(expansion, z, k=None):
    """E, B and the potential at the off-axis points in one tensor."""
    E, B, phi = expansion.evaluate(*off_axis(), z, voltage=1e4, k=k)
    return torch.cat([E.flatten(), B.flatten(), phi])


@pytest.mark.float64
@pytest.mark.parametrize("name", EXPANDED)
def test_table_rows_match_direct_evaluation(name):
    field, z = EXPANDED[name](), uneven_z()
    table, direct = LaplaceExpansion(field), LaplaceExpansion(field)
    table.tabulate(z)
    wrong_z = torch.full((), torch.nan, dtype=z.dtype)  # a row is found by its number alone
    for k in range(len(z)):
        # the same formulas, but a batch of z may round differently from a single one
        torch.testing.assert_close(
            flat_field(table, wrong_z, k), flat_field(direct, z[k]), rtol=1e-12, atol=1e-15
        )
    assert table.misses == 0


@pytest.mark.float64
@pytest.mark.parametrize("name, parameter", [("glaser", "B0"), ("schiske", "k")])
def test_gradients_flow_through_a_table(name, parameter):
    """To a parameter of the field and to the z values the table was built from."""

    def grads(tabulated):
        field, z = EXPANDED[name](), uneven_z().requires_grad_()
        strength = getattr(field, parameter).requires_grad_(True)
        expansion = LaplaceExpansion(field)
        if tabulated:
            expansion.tabulate(z)
            rows = [flat_field(expansion, z[k].detach(), k) for k in range(len(z))]
        else:
            rows = [flat_field(expansion, z_k) for z_k in z]
        return torch.autograd.grad(torch.stack(rows).square().sum(), (strength, z))

    for got, want in zip(grads(True), grads(False)):
        assert want.abs().min() > 0
        # the backward pass sums the same terms in another order
        torch.testing.assert_close(got, want, rtol=1e-10, atol=0)


@pytest.mark.parametrize("name", EXPANDED)
def test_pre_calc_tabulates_the_half_step_grid(name):
    """Bit for bit: a fixed-step RK4 trace depends on these rows."""
    field, n = EXPANDED[name](), 7
    z0, z1 = torch.tensor([-1.3 * A, 2.2 * A], dtype=get_default_dtype())
    grid = z0 + (z1 - z0) / (2 * n) * torch.arange(2 * n + 1, dtype=z0.dtype)
    stepped, listed = LaplaceExpansion(field), LaplaceExpansion(field)
    stepped.pre_calc(z0, z1, n)
    listed.tabulate(grid)
    assert torch.equal(stepped.z_grid, grid)
    assert torch.equal(stepped.coeff_grid, listed.coeff_grid)
    for k in range(2 * n + 1):
        assert torch.equal(flat_field(stepped, grid[k], k), flat_field(listed, grid[k], k))


@pytest.mark.parametrize("name", EXPANDED)
def test_only_the_half_step_grid_is_looked_up_by_z(name):
    field, n = EXPANDED[name](), 4
    table, direct = LaplaceExpansion(field), LaplaceExpansion(field)
    grid = torch.linspace(-A, A, 2 * n + 1, dtype=get_default_dtype())
    table.pre_calc(-A, A, n)
    table.tabulate(uneven_z())
    for z in (*grid, *uneven_z()):  # the grid of the earlier pre_calc must not be found
        assert torch.equal(flat_field(table, z), flat_field(direct, z))
    table.pre_calc(-A, A, n)
    for k, z in enumerate(grid):
        assert torch.equal(flat_field(table, z), flat_field(table, z, k))
    assert table.misses == 0


def test_a_table_at_a_parameter_can_be_replaced():
    """The positions may be a parameter being optimized; it must not become one of the field."""
    expansion = LaplaceExpansion(GlaserField(B0=B0, a=A))
    names = [name for name, _ in expansion.named_parameters()]
    z = torch.nn.Parameter(uneven_z())
    expansion.tabulate(z)
    assert [name for name, _ in expansion.named_parameters()] == names
    expansion.tabulate(uneven_z())
    expansion.pre_calc(-A, A, 2)


def test_a_changed_order_drops_the_table():
    field, z = GlaserField(B0=B0, a=A), uneven_z()
    table = LaplaceExpansion(field, order=3)
    table.tabulate(z)
    table.order = table.longitudinal_order = 5
    direct = LaplaceExpansion(field, order=5)
    assert torch.equal(flat_field(table, z[1], 1), flat_field(direct, z[1]))


class _HostReads(TorchDispatchMode):
    """Counts the values read back from the device: ``float()``, ``.item()``, ``bool()``."""

    count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += func is torch.ops.aten._local_scalar_dense.default
        return func(*args, **(kwargs or {}))


def test_tabulate_reads_nothing_back():
    """Adaptive steps build a table per tried step, and each read would wait for the device."""
    expansion, z = LaplaceExpansion(GlaserField(B0=B0, a=A)), uneven_z()
    with _HostReads() as reads:
        expansion.tabulate(z)
    assert reads.count == 0
    with _HostReads() as reads:  # the counter does see a read
        expansion.pre_calc(z[0], z[1], 2)
    assert reads.count > 0

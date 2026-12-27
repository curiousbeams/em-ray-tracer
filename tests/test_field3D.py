"""Tests for the 3D field setup: b_spline (3-D), FieldMap3D, FieldLens and 3D tracing.

Conventions these tests assume (change the test if you decide otherwise):
- E is the physical field in V/m, so E = -grad(Phi).
- Phi is the potential relative to the field-free surroundings (added to the beam voltage).
- The map's ``origin`` is relative to the lens centre; ``FieldLens.evaluate`` takes lab z.
- ``FieldLens.evaluate`` accepts the keywords x, y, z, n and returns (E, B, Phi).
- ``evaluate`` returns shapes (m, 3), (m, 3), (m,).
"""

import math

import numpy as np
import pytest
import torch

from em_ray_tracer import ODESolver, OpticalSystem, Plane, Rays, ThinLens
from em_ray_tracer.components.field_lenses import FieldLens, RoundFieldLens
from em_ray_tracer.constants import ETA, get_default_dtype, lorentz_factor, relativistic_potential
from em_ray_tracer.fields.sampled import FieldMap3D, efield_to_potential
from em_ray_tracer.interpolation import b_spline
from em_ray_tracer.solvers.params import IntegratorParams

SIGMA = 2e-3  # m, width of the Gaussian potential
V0 = 10.0  # V, its peak; small against VOLTAGE
VOLTAGE = 1e4  # V
HALF = 6 * SIGMA  # m, box half-width; the Gaussian is ~1e-8 of its peak there


# --------------------------------------------------------------------------- helpers
def make_axes(half, shape):
    return [torch.linspace(-h, h, n, dtype=get_default_dtype()) for h, n in zip(half, shape)]


def graded_axes(half, shape, stretch=1.5):
    """Axes that are finest at the centre: the steps grow about cosh(stretch) = 2.4 times."""
    return [
        h * torch.sinh(stretch * u) / math.sinh(stretch)
        for h, u in zip(half, make_axes((1.0,) * 3, shape))
    ]


def grid_args(axes):
    """Origin, and per axis its step, or all of them if they vary."""
    origin = tuple(float(a[0]) for a in axes)
    steps = [torch.diff(a) for a in axes]
    spacing = tuple(float(s[0]) if torch.allclose(s, s[0], rtol=1e-3) else s for s in steps)
    return origin, spacing


def gaussian(x, y, z, centre=(0.0, 0.0, 0.0)):
    """Potential V and field E = -grad V of a Gaussian bump."""
    d = torch.stack([x - centre[0], y - centre[1], z - centre[2]], dim=-1)
    V = V0 * torch.exp(-(d**2).sum(-1) / (2 * SIGMA**2))
    E = d / SIGMA**2 * V[..., None]  # grad V = -d / SIGMA^2 V
    return V, E


def uniform_map(Bz=0.0, half=(5e-3, 5e-3, 2e-2), shape=(13, 13, 13)):
    axes = make_axes(half, shape)
    origin, spacing = grid_args(axes)
    E = torch.zeros(*shape, 3, dtype=get_default_dtype())
    B = torch.zeros(*shape, 3, dtype=get_default_dtype())
    B[..., 2] = Bz
    return E, B, origin, spacing


def points(m=40, half=2 * SIGMA, seed=0):
    gen = torch.Generator().manual_seed(seed)  # drawn on the CPU: the same points on any device
    p = (2 * torch.rand(m, 3, generator=gen, dtype=get_default_dtype(), device="cpu") - 1) * half
    return p.to(torch.get_default_device()).unbind(-1)


# Off-centre bump and a different size per axis, so swapped axes show up.
CENTRE = (0.5 * SIGMA, -0.3 * SIGMA, 0.2 * SIGMA)
SHAPE = (49, 57, 61)


def make_gaussian_data(axes_of=make_axes):
    axes = axes_of((HALF,) * 3, SHAPE)
    V, E = gaussian(*torch.meshgrid(*axes, indexing="ij"), CENTRE)
    return E, V, *grid_args(axes)


@pytest.fixture(scope="module")
def gaussian_data():
    return make_gaussian_data()


@pytest.fixture(scope="module", params=[make_axes, graded_axes], ids=["uniform", "graded"])
def gaussian_map(request):
    E, _, origin, spacing = make_gaussian_data(request.param)
    return FieldMap3D(E, None, origin, spacing)


# --------------------------------------------------------------------------- b_spline 3-D
def poly(x, y, z):
    return torch.stack([x**2 * y + y * z**3, 1 + x - 2 * y + 3 * z * x], dim=-1)


@pytest.fixture(scope="module")
def poly_spline():
    axes = make_axes((1.0,) * 3, (13, 15, 17))
    return b_spline(axes, poly(*torch.meshgrid(*axes, indexing="ij")))


@pytest.mark.float64
@pytest.mark.parametrize(
    "n, expected",
    [
        (0, poly),
        ((1, 0, 0), lambda x, y, z: torch.stack([2 * x * y, 1 + 3 * z], -1)),
        ((0, 1, 0), lambda x, y, z: torch.stack([x**2 + z**3, -2 * torch.ones_like(x)], -1)),
        (
            (1, 0, 1),
            lambda x, y, z: torch.stack([torch.zeros_like(x), 3 * torch.ones_like(x)], -1),
        ),
    ],
    ids=["value", "dx", "dy", "dxdz"],
)
def test_spline_reproduces_polynomial_and_derivatives(poly_spline, n, expected):
    x, y, z = points(half=0.9)
    got = poly_spline(n, torch.stack([x, y, z], dim=-1))
    torch.testing.assert_close(got, expected(x, y, z), rtol=1e-8, atol=1e-8)


def test_spline_rejects_int_derivative_and_outside_points(poly_spline):
    with pytest.raises(ValueError):
        poly_spline(1, torch.zeros(3, dtype=get_default_dtype()))
    with pytest.raises(ValueError):
        poly_spline(0, torch.tensor([2.0, 0.0, 0.0], dtype=get_default_dtype()))


# --------------------------------------------------------------------------- efield_to_potential
K, A = 0.5, 5e-3  # Schiske einzel lens


def grounded_data(axes_of=make_axes):
    """Potential zero on every wall, field not zero there."""
    half = (5e-3, 5e-3, 3e-2)
    axes = axes_of(half, (41, 41, 121))
    k = [math.pi / (2 * h) for h in half]
    U = torch.meshgrid(*axes, indexing="ij")
    sx, sy, sz = (torch.sin(q * (u + h)) for q, u, h in zip(k, U, half))
    cx, cy, cz = (torch.cos(q * (u + h)) for q, u, h in zip(k, U, half))
    V = -2500 * sx * sy * sz
    E = 2500 * torch.stack([k[0] * cx * sy * sz, k[1] * sx * cy * sz, k[2] * sx * sy * cz], -1)
    return E, V, *grid_args(axes)


def schiske_axial(n, z):
    """n-th z-derivative of the Schiske potential on the axis."""
    w = torch.complex(z, torch.full_like(z, -A))
    scale = -(K**2) * VOLTAGE * A * (-1) ** n * math.factorial(n)
    return scale * (w ** (-(n + 1.0))).imag


def einzel_data(axes_of=make_axes):
    """Field map cropped around the beam: the electrodes' charge is outside the box."""
    axes = axes_of((2e-3, 2e-3, 5e-2), (17, 17, 101))
    X, Y, Z = torch.meshgrid(*axes, indexing="ij")
    r2 = X**2 + Y**2

    def c(j):
        return (-1) ** j / (4**j * math.factorial(j) ** 2)

    Ez = -sum(c(j) * r2**j * schiske_axial(2 * j + 1, Z) for j in range(8))
    Er_r = -sum(c(j) * 2 * j * r2 ** (j - 1) * schiske_axial(2 * j, Z) for j in range(1, 8))
    V = sum(c(j) * r2**j * schiske_axial(2 * j, Z) for j in range(8))
    return torch.stack([X * Er_r, Y * Er_r, Ez], -1), V, *grid_args(axes)


@pytest.mark.float64
@pytest.mark.parametrize("axes_of", [make_axes, graded_axes], ids=["uniform", "graded"])
@pytest.mark.parametrize("data", [make_gaussian_data, grounded_data, einzel_data])
def test_efield_to_potential_recovers_the_potential(data, axes_of):
    """A field that has died out at the walls, and two that have not. The offset is fixed by a
    zero mean over the entrance face."""
    E, V, _, spacing = data(axes_of)
    phi = efield_to_potential(E, spacing)
    expected = V - V[:, :, 0].mean()
    assert phi.shape == V.shape
    assert (phi - expected).abs().max() < 0.02 * expected.abs().max()


# --------------------------------------------------------------------------- FieldMap3D
@pytest.mark.parametrize("missing", ["E", "B"])
def test_missing_field_is_filled_with_zeros(missing):
    E, B, origin, spacing = uniform_map(Bz=0.1)
    kwargs = dict(E=E, B=B)
    kwargs[missing] = None
    field = FieldMap3D(**kwargs, origin=origin, spacing=spacing)
    filled = getattr(field, missing)
    assert filled.shape == E.shape
    assert filled.abs().max() == 0


def test_numpy_input_with_one_field_missing():
    _, B, origin, spacing = uniform_map(Bz=0.1)
    field = FieldMap3D(None, B.cpu().numpy(), origin, spacing)
    assert field.E.shape == field.B.shape


def test_no_fields_or_mismatched_shapes_raise():
    E, B, origin, spacing = uniform_map()
    with pytest.raises(ValueError):
        FieldMap3D(None, None, origin, spacing)
    with pytest.raises(ValueError):
        FieldMap3D(E, B[:-1], origin, spacing)


def test_from_npz(tmp_path):
    E, B, origin, spacing = uniform_map(Bz=0.1)
    path = tmp_path / "map.npz"
    np.savez(path, B=B.cpu().numpy(), origin=np.array(origin), spacing=np.array(spacing))
    field = FieldMap3D.from_npz(str(path))
    torch.testing.assert_close(field.B, B)
    assert field.E.abs().max() == 0


def test_from_npz_with_graded_coordinates(tmp_path):
    axes = [a.cpu().numpy() for a in graded_axes((5e-3, 6e-3, 2e-2), (9, 10, 11))]
    path = tmp_path / "map.npz"
    np.savez(path, B=np.ones((9, 10, 11, 3)), x=axes[0], y=axes[1], z=axes[2])
    field = FieldMap3D.from_npz(str(path))
    for got, want in zip(field.grid, axes):
        np.testing.assert_allclose(got.cpu().numpy(), want, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("bad", [torch.ones(5), torch.tensor([1.0] * 11 + [-1.0]), 0.0])
def test_bad_steps_raise(bad):
    E, B, origin, spacing = uniform_map()
    with pytest.raises(ValueError, match="steps"):
        FieldMap3D(E, B, origin, (*spacing[:2], bad))


@pytest.mark.float64
def test_from_csv_with_graded_axes(tmp_path):
    """The rows land on the right points when the steps vary, at the file's own z."""
    xs, ys = np.array([-1.0, -0.2, 0.0, 0.3, 1.0]), np.linspace(-1, 1, 5)  # mm
    zs = np.array([40.0, 43.0, 43.5, 44.0, 45.0, 48.0])

    def bz(X, Y, Z):  # mT
        return X + 10 * Y + 100 * Z

    path = tmp_path / "map.csv"
    write_csv(path, "x_mm,y_mm,z_mm,Bx_mT,By_mT,Bz_mT", xs, ys, zs, bz)
    field = FieldMap3D.from_csv(str(path))
    for got, want in zip(field.grid, (xs, ys, zs)):
        np.testing.assert_allclose(got.cpu().numpy(), want * 1e-3, rtol=0, atol=1e-11)
    expected = bz(*np.meshgrid(xs, ys, zs, indexing="ij")) * 1e-3  # T
    np.testing.assert_allclose(field.B[..., 2].cpu().numpy(), expected, rtol=1e-12, atol=1e-15)


def write_csv(path, header, xs, ys, zs, bz):
    """One shuffled row per grid point: x, y, z, Bx, By, Bz in the units the header names."""
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    zero = np.zeros(X.size)
    rows = np.stack([X.ravel(), Y.ravel(), Z.ravel(), zero, zero, bz(X, Y, Z).ravel()], -1)
    np.random.default_rng(0).shuffle(rows)
    np.savetxt(path, rows, delimiter=",", header=header, comments="")


@pytest.mark.float64
@pytest.mark.parametrize(
    "header, columns",
    [
        ("x_mm,y_mm,z_mm,Bx_mT,By_mT,Bz_mT", None),
        (
            "pos_x_mm,pos_y_mm,pos_z_mm,Bx_mT,By_mT,field_z_mT",
            {"x": "pos_x_mm", "y": "pos_y_mm", "z": "pos_z_mm", "bz": "field_z_mT"},
        ),
    ],
)
def test_from_csv_converts_units_and_centres_x_and_y(tmp_path, header, columns):
    """Rows in any order fill the grid; the unit suffixes apply to renamed columns too."""
    xs, ys, zs = np.linspace(9, 11, 5), np.linspace(-1, 1, 5), np.linspace(40, 48, 17)  # mm

    def bz(X, Y, Z):  # mT
        return 500 * np.exp(-(((Z - 44) / 2) ** 2)) * (1 + 0.1 * (X - 10))

    path = tmp_path / "map.csv"
    write_csv(path, header, xs, ys, zs, bz)
    field = FieldMap3D.from_csv(str(path), columns=columns, centerxy=(10e-3, 0.0))

    np.testing.assert_allclose(field.spacing, (0.5e-3, 0.5e-3, 0.5e-3), rtol=1e-9)
    np.testing.assert_allclose(field.origin, (-1e-3, -1e-3, 40e-3), rtol=1e-9, atol=1e-15)
    expected = bz(*np.meshgrid(xs, ys, zs, indexing="ij")) * 1e-3  # T
    np.testing.assert_allclose(field.B[..., 2].cpu().numpy(), expected, rtol=1e-12)
    assert field.B[..., :2].abs().max() == 0


def test_evaluate_shapes_and_values(gaussian_map):
    x, y, z = points()
    E, B, phi = gaussian_map.evaluate(x, y, z)
    assert E.shape == (len(x), 3)
    assert B.shape == (len(x), 3)
    assert phi.shape == (len(x),)
    _, E_exact = gaussian(x, y, z, CENTRE)
    scale = float(E_exact.abs().max())
    torch.testing.assert_close(E, E_exact, rtol=0, atol=2e-2 * scale)
    assert B.abs().max() == 0


def test_potential_values(gaussian_map):
    x, y, z = points()
    # the last point is far from the bump, where Phi must be zero
    far = torch.tensor([-0.9 * HALF], dtype=get_default_dtype())
    x, y, z = (torch.cat([c, far]) for c in (x, y, z))
    phi = gaussian_map.evaluate(x, y, z)[2]
    V, _ = gaussian(x, y, z, CENTRE)
    torch.testing.assert_close(phi - phi[-1], V - V[-1], rtol=0, atol=3e-2 * V0)


def test_potential_is_zero_in_field_free_region(gaussian_map):
    corner = torch.tensor([-0.9 * HALF], dtype=get_default_dtype())
    phi = gaussian_map.evaluate(corner, corner, corner)[2]
    assert float(phi.abs().max()) < 1e-2 * V0


@pytest.mark.parametrize("axis", [0, 1, 2], ids=["x", "y", "z"])
def test_gradient_of_phi_is_minus_E(gaussian_map, axis):
    x, y, z = points()
    n = tuple(int(i == axis) for i in range(3))
    E = gaussian_map.evaluate(x, y, z)[0]
    dphi = gaussian_map.evaluate(x, y, z, n=n)[2]
    scale = float(E.abs().max())
    torch.testing.assert_close(dphi, -E[:, axis], rtol=0, atol=3e-2 * scale)


# --------------------------------------------------------------------------- FieldLens
def test_is_field_values():
    assert FieldLens.is_field == "3D"
    assert RoundFieldLens.is_field == "axial"
    assert Plane.is_field is False
    assert ThinLens.is_field is False


def test_lens_extent_follows_the_grid():
    E, B, origin, spacing = uniform_map()
    lens = FieldLens.from_3D_samples(E, B, origin, spacing, z=0.05)
    assert float(lens.z_start) == pytest.approx(0.05 - 2e-2)
    assert float(lens.z_end) == pytest.approx(0.05 + 2e-2)


def test_B_kwargs_is_optional():
    E, B, origin, spacing = uniform_map()
    FieldLens.from_3D_samples(E, B, origin, spacing, z=0.0)


@pytest.mark.float64
def test_lens_evaluates_in_lab_z(gaussian_data):
    E, _, origin, spacing = gaussian_data
    lens = FieldLens.from_3D_samples(E, None, origin, spacing, z=0.05)
    x, y, z = points()
    got = lens.evaluate(x=x, y=y, z=z + 0.05)[0]
    expected = lens.field.evaluate(x, y, z)[0]
    torch.testing.assert_close(got, expected, rtol=1e-9, atol=1e-6)


# --------------------------------------------------------------------------- tracing
def solver(dz):
    return ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=dz))


def make_lens(data, z=0.05, **spline):
    E, B, origin, spacing = data
    return FieldLens.from_3D_samples(E, B, origin, spacing, z=z, B_kwargs={**spline})


def rays_at_start(lens, state):
    return Rays.from_state(
        torch.tensor(state, dtype=get_default_dtype()), z=float(lens.z_start), voltage=VOLTAGE
    )


STATE = [[1e-4, 0.0, 0.0, 0.0], [0.0, 0.05, 1e-4, 0.0]]


def test_paraxial_solver_is_refused():
    lens = make_lens(uniform_map())
    with pytest.raises(ValueError):
        ODESolver.paraxial().propagate(lens, rays_at_start(lens, STATE))


def test_default_extrapolation_survives_the_end_points():
    lens = make_lens(uniform_map())
    with torch.no_grad():
        solver(1e-3).propagate(lens, rays_at_start(lens, STATE))


def test_strict_extrapolation_survives_the_end_points():
    """With extrapolate="error" the integrator's end points, a few ulp outside the samples,
    still count as inside."""
    lens = make_lens(uniform_map(), extrapolate="error")
    with torch.no_grad():
        solver(1e-3).propagate(lens, rays_at_start(lens, STATE))
        with pytest.raises(ValueError, match="outside"):
            lens.field.evaluate(
                *(torch.zeros(1, dtype=get_default_dtype()),) * 2, lens.field.grid[2][-1:] + 1e-6
            )


def test_zero_field_gives_straight_lines():
    lens = make_lens(uniform_map(), extrapolate="clamp")
    rays = rays_at_start(lens, STATE)
    with torch.no_grad():
        out, _, _ = solver(1e-3).propagate(lens, rays)
    length = float(lens.z_end - lens.z_start)
    torch.testing.assert_close(out.x, rays.x + length * rays.xp)
    torch.testing.assert_close(out.y, rays.y + length * rays.yp)
    torch.testing.assert_close(out.xp, rays.xp)
    torch.testing.assert_close(out.yp, rays.yp)


@pytest.mark.float64
def test_uniform_Bz_gives_the_exact_helix():
    Bz, slope = 0.01, 0.05
    lens = make_lens(uniform_map(Bz=Bz), extrapolate="clamp")
    rays = rays_at_start(lens, [[0.0, slope, 0.0, 0.0]])
    with torch.no_grad():
        out, _, _ = solver(2e-4).propagate(lens, rays)
    length = float(lens.z_end - lens.z_start)
    # d(angle of the slope)/dz = (e / p) * Bz * sqrt(1 + slope^2)
    k = ETA / math.sqrt(relativistic_potential(VOLTAGE)) * Bz * math.sqrt(1 + slope**2)
    assert float(out.xp[0]) == pytest.approx(slope * math.cos(k * length), rel=1e-7)
    assert float(out.yp[0]) == pytest.approx(slope * math.sin(k * length), rel=1e-7)
    assert float(out.x[0]) == pytest.approx(slope * math.sin(k * length) / k, rel=1e-7)
    assert float(out.y[0]) == pytest.approx(slope * (1 - math.cos(k * length)) / k, rel=1e-7)


@pytest.fixture(scope="module")
def bump_lens():
    axes = make_axes((HALF,) * 3, (61, 61, 61))
    origin, spacing = grid_args(axes)
    _, E = gaussian(*torch.meshgrid(*axes, indexing="ij"))
    return make_lens((E, None, origin, spacing), extrapolate="clamp")


def test_weak_positive_potential_deflects_electrons_inwards(bump_lens):
    """Thin-lens impulse: x' = -(gamma / 2 phi_hat) V0 sqrt(2 pi) (x / sigma) exp(-x^2/2 sigma^2)"""
    x0 = 0.5 * SIGMA
    rays = rays_at_start(bump_lens, [[x0, 0.0, 0.0, 0.0]])
    with torch.no_grad():
        out, _, _ = solver(SIGMA / 10).propagate(bump_lens, rays)
    strength = float(lorentz_factor(VOLTAGE) / (2 * relativistic_potential(VOLTAGE)))
    expected = (
        -strength * V0 * math.sqrt(2 * math.pi) * x0 / SIGMA * math.exp(-(x0**2) / (2 * SIGMA**2))
    )
    assert float(out.xp[0]) == pytest.approx(expected, rel=3e-2)
    assert abs(float(out.yp[0])) < 1e-3 * abs(expected)


@pytest.mark.float64
@pytest.mark.parametrize("axes_of", [make_axes, graded_axes], ids=["uniform", "graded"])
def test_cropped_einzel_map_deflects_like_the_analytic_lens(axes_of):
    """A strong lens whose field is not zero at the walls of the map."""
    E, _, origin, spacing = einzel_data(axes_of)
    z_lens, z_out, slope = 0.06, 0.15, 1e-3

    def deflection(lens):
        system = OpticalSystem.from_components(lens, Plane(z=z_out, name="out"))
        state = torch.tensor([[0.0, slope, 0.0, 0.0]], dtype=get_default_dtype())
        rays = Rays.from_state(state, z=0.0, voltage=VOLTAGE)
        with torch.no_grad():
            return float(solver(1e-4).trace(system, rays).planes["out"].x[0]) - slope * z_out

    mapped = deflection(make_lens((E, None, origin, spacing), z=z_lens))
    analytic = deflection(RoundFieldLens.schiske(K, A, VOLTAGE, z=z_lens))
    assert mapped == pytest.approx(analytic, rel=0.03)


@pytest.mark.parametrize("start", [0.0, -0.5, -1.0], ids=["starts_at_0", "centred", "ends_at_0"])
def test_map_covers_its_own_z_range(start):
    """The lens spans the map's grid, also where the grid starts or ends at exactly 0, and the
    same field at the same place gives the same rays wherever its own z = 0 lies."""
    length, n = 0.03125, 33  # a power of 2, so that the end lands on exactly 0
    half = 5e-3
    x, y = (torch.linspace(-half, half, 11, dtype=get_default_dtype()) for _ in range(2))
    step = length / (n - 1)
    u = step * torch.arange(n, dtype=get_default_dtype()) - length / 2  # from the map's middle
    X, Y, U = torch.meshgrid(x, y, u, indexing="ij")
    a = 5e-3
    Bz = 0.05 * torch.exp(-((U / a) ** 2))
    B = torch.stack([X * U / a**2 * Bz, Y * U / a**2 * Bz, Bz], -1)

    def trace(start):
        spacing = (2 * half / 10, 2 * half / 10, step)
        lens = make_lens(
            (None, B, (-half, -half, start * length), spacing), z=0.05 - start * length
        )
        rays = Rays.from_state([[0.0, 1e-3, 0.0, 0.0]], z=0.0, voltage=VOLTAGE)
        system = OpticalSystem.from_components(lens, Plane(z=0.15, name="out"))
        with torch.no_grad():
            return lens, solver(5e-4).trace(system, rays).planes["out"].state

    lens, state = trace(start)
    assert float(lens.z_start) == pytest.approx(0.05, abs=1e-8)
    assert float(lens.z_end) == pytest.approx(0.05 + length, abs=1e-8)
    torch.testing.assert_close(state, trace(-0.5)[1], rtol=0.0, atol=1e-8)


def test_off_centre_map_keeps_its_range_when_moved_and_can_be_cut():
    B = torch.zeros(9, 9, 9, 3, dtype=get_default_dtype())
    lens = make_lens((None, B, (-4e-3, -4e-3, 0.02), (1e-3,) * 3), z=0.05)
    lens = lens.to(torch.float32)
    assert float(lens.z_start) == pytest.approx(0.07, abs=1e-7)
    assert float(lens.z_end) == pytest.approx(0.078, abs=1e-7)
    lens.z_end = 0.075
    assert float(lens.z_start) == pytest.approx(0.07, abs=1e-7)
    assert float(lens.z_end) == pytest.approx(0.075, abs=1e-7)


def test_field_can_be_cut_at_its_centre():
    lens = RoundFieldLens.glaser(0.05, 4e-3, z=0.05)
    lens.z_start_rel_cut = 0.0
    assert float(lens.z_start) == float(lens.z)


def test_system_trace_routes_3D_lens():
    lens = make_lens(uniform_map(Bz=0.01), extrapolate="clamp")
    system = OpticalSystem.from_components(lens, Plane(z=0.1, name="out"))
    rays = rays_at_start(lens, STATE)
    with torch.no_grad():
        direct, _, _ = solver(1e-3).propagate(lens, rays)
        out = solver(1e-3).trace(system, rays).planes["out"]
    drift = 0.1 - float(lens.z_end)
    torch.testing.assert_close(out.x, direct.x + drift * direct.xp)
    torch.testing.assert_close(out.y, direct.y + drift * direct.yp)

"""Ring-sum fields: closed-form derivatives, scales, harmonics, persistence, and tracing."""

import copy
import json
import warnings

import pytest
import torch

from em_ray_tracer import ODESolver, OpticalSystem, Plane, Rays, RayTracer
from em_ray_tracer.components import MultipoleFieldLens, RoundFieldLens
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.fields import Field, RingAxialField, RingMultipoleField, Rings
from em_ray_tracer.fields import rings as rings_module
from em_ray_tracer.solvers.params import IntegratorParams

N = 40
HALF = 0.03


def ring_set(seed=0, electrodes=None):
    g = torch.Generator(device=torch.get_default_device()).manual_seed(seed)
    dtype = get_default_dtype()
    radius = 1e-3 * (1 + torch.rand(N, generator=g, dtype=dtype))
    z = 1e-3 * 8 * (torch.rand(N, generator=g, dtype=dtype) - 0.5)
    shape = (N,) if electrodes is None else (N, electrodes)
    weight = torch.randn(shape, generator=g, dtype=dtype)
    return radius, z, weight


def direct(radius, z0, weight, power, n):
    """The sum as a function of a 0-d z, differentiated n times by nested autograd."""

    def f(z):
        return (weight * (radius**2 + (z - z0) ** 2) ** (-power / 2)).sum()

    for _ in range(n):
        f = torch.func.grad(f)
    return f


Z = torch.linspace(-0.012, 0.012, 37, dtype=get_default_dtype())


@pytest.mark.float64
@pytest.mark.parametrize("power", [1, 3, 5])
@pytest.mark.parametrize("offset", [0, 1, 2])
@pytest.mark.parametrize("n", range(9))
def test_derivatives_match_autograd(power, offset, n):
    radius, z0, weight = ring_set()
    expected = torch.func.vmap(direct(radius, z0, weight, power, n + offset))(Z)
    got = Rings(radius, z0, weight, power=power, derivative=offset).derivative(n, Z)[..., 0]
    torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-11 * expected.abs().max().item())


@pytest.mark.float64
def test_the_legendre_form_for_one_ring():
    # d^n/dz^n (1/R) = (-1)^n n! P_n(u/R) / R^(n+1), with P_4(x) = (35x^4 - 30x^2 + 3) / 8
    a, z0 = 2e-3, 1e-3
    u = Z - z0
    R = torch.sqrt(a**2 + u**2)
    x = u / R
    expected = 24 * (35 * x**4 - 30 * x**2 + 3) / 8 / R**5
    got = Rings([a], [z0], [1.0]).derivative(4, Z)[..., 0]
    torch.testing.assert_close(got, expected, rtol=1e-12, atol=0.0)


def test_blocks_of_z_give_the_same_sum(monkeypatch):
    radius, z0, weight = ring_set()
    rings = Rings(radius, z0, weight, power=3)
    whole = rings.derivative(5, Z)
    monkeypatch.setattr(rings_module, "CHUNK", 7 * N)  # seven z points per block
    torch.testing.assert_close(rings.derivative(5, Z), whole)


def test_shapes_follow_z():
    rings = Rings(*ring_set())
    assert rings.derivative(2, torch.tensor(0.0)).shape == (1,)
    assert rings.derivative(2, Z.reshape(1, -1)).shape == (1, len(Z), 1)
    field = RingAxialField(rings, "electrostatic", HALF)
    assert field.derivative(3, Z)["electrostatic"].shape == Z.shape


@pytest.mark.float64
def test_the_gradient_in_z_is_the_next_derivative():
    rings = Rings(*ring_set())
    z = Z.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(rings.derivative(3, z).sum(), z)
    torch.testing.assert_close(grad, rings.derivative(4, Z)[..., 0])


def test_scale_is_a_learnable_parameter_named_on_the_lens():
    lens = RoundFieldLens(
        RingAxialField(Rings(*ring_set()), "electrostatic", HALF, scale=-500.0), z=0.0
    )
    assert "field.scale" in dict(lens.named_parameters())
    lens.learn("field.scale")
    value = lens.field.derivative(2, Z)["electrostatic"].sum()
    (grad,) = torch.autograd.grad(value, lens.field.scale)
    # equal but for rounding, which a GPU sums in another order
    rtol = 100 * torch.finfo(value.dtype).eps
    torch.testing.assert_close(grad, value.detach() / -500.0, rtol=rtol, atol=0.0)


def test_one_scale_per_electrode_is_the_sum_of_the_parts():
    radius, z0, weight = ring_set(electrodes=3)
    volts = [100.0, -2000.0, 350.0]
    field = RingAxialField(Rings(radius, z0, weight), "electrostatic", HALF, scale=volts)
    parts = [
        v
        * RingAxialField(Rings(radius, z0, weight[:, i]), "electrostatic", HALF).derivative(3, Z)[
            "electrostatic"
        ]
        for i, v in enumerate(volts)
    ]
    # where the parts cancel, the rounding is that of the largest part, not of their sum
    atol = 100 * torch.finfo(weight.dtype).eps * max(float(p.abs().max()) for p in parts)
    torch.testing.assert_close(
        field.derivative(3, Z)["electrostatic"], sum(parts), rtol=0.0, atol=atol
    )
    with pytest.raises(ValueError, match="one per electrode"):
        RingAxialField(Rings(radius, z0, weight), "electrostatic", HALF, scale=[1.0, 2.0])


def test_bad_rings_are_refused():
    radius, z0, weight = ring_set()
    with pytest.raises(ValueError, match="one entry per ring"):
        Rings(radius, z0[:-1], weight)
    with pytest.raises(ValueError, match="power"):
        Rings(radius, z0, weight, power=0)
    with pytest.raises(ValueError, match="fieldkind"):
        RingAxialField(Rings(radius, z0, weight), "magnetostatic", HALF)


def test_multipole_harmonics_and_absent_parts():
    radius, z0, weight = ring_set()
    phi = Rings(radius, z0, weight)
    dipole = [
        Rings(radius, z0, weight / 2, derivative=2),
        Rings(radius, z0, 0.1 * weight, power=3),
    ]
    skew = Rings(radius, z0, -weight, power=5)
    field = RingMultipoleField(
        {0: phi, 1: dipole, 2: (None, skew)}, "electrostatic", HALF, scale=2.0
    )
    assert field.harmonics == (0, 1, 2)
    a, b = field.derivative(1, 3, Z)["electrostatic"]
    expected = 2 * sum(t.derivative(3, Z)[..., 0] for t in dipole)
    torch.testing.assert_close(a, expected)
    assert not b.any()
    a, b = field.derivative(2, 1, Z)["electrostatic"]
    assert not a.any()
    torch.testing.assert_close(b, 2 * skew.derivative(1, Z)[..., 0])
    a, b = field.derivative(4, 0, Z)["electrostatic"]  # not given at all
    assert not a.any() and not b.any()


@pytest.mark.parametrize("kind", ["axial", "multipole"])
def test_config_round_trip_and_copy(kind):
    radius, z0, weight = ring_set()
    if kind == "axial":
        field = RingAxialField(
            Rings(radius, z0, weight, derivative=1), "magnetic", HALF, scale=-1e-4
        )
    else:
        field = RingMultipoleField(
            {0: Rings(radius, z0, weight), 1: (Rings(radius, z0, weight, power=3), None)},
            "electrostatic",
            HALF,
            scale=300.0,
        )
    rebuilt = Field.from_config(json.loads(json.dumps(field.config())))
    for f in (rebuilt, copy.deepcopy(field)):
        if kind == "axial":
            torch.testing.assert_close(f.derivative(4, Z), field.derivative(4, Z))
        else:
            for m in (0, 1):
                torch.testing.assert_close(f.derivative(m, 4, Z), field.derivative(m, 4, Z))
    assert field.state_dict().keys() == {"scale"}  # the rings are geometry, kept in the config


def _trace(lens, order):
    system = OpticalSystem.from_components(lens, Plane(z=HALF, name="end"))
    state = torch.zeros(3, 5)
    state[:, 0] = torch.tensor([1e-5, 1e-4, 3e-4])
    rays = Rays.from_state(state, z=-HALF, voltage=5e3)
    solver = ODESolver.nonparaxial(order, IntegratorParams.RK4(dz=HALF / 300))
    with torch.no_grad():
        end = (
            RayTracer.from_models(system, rays, solver=solver, verbose=False).trace().planes["end"]
        )
    return torch.stack([end.x, end.xp])


@pytest.mark.float64
def test_a_ring_lens_traces_as_the_same_sum_through_autograd():
    radius, z0, weight = ring_set()
    weight = weight.abs()  # a positive (retarding) bump, well below the beam voltage
    peak = Rings(radius, z0, weight).derivative(0, torch.zeros(1))[0, 0]
    scale = 1500.0 / float(peak)

    def phi(z):
        return scale * (weight / torch.sqrt(radius**2 + (z - z0) ** 2)).sum()

    ring = RoundFieldLens(
        RingAxialField(Rings(radius, z0, weight), "electrostatic", HALF, scale=scale), z=0.0
    )
    autograd = RoundFieldLens.from_axial_analytical(phi, "electrostatic", z=0.0, half_extent=HALF)
    torch.testing.assert_close(_trace(ring, 3), _trace(autograd, 3), rtol=1e-10, atol=1e-14)

    multipole = MultipoleFieldLens(
        RingMultipoleField({0: Rings(radius, z0, weight)}, "electrostatic", HALF, scale=scale),
        z=0.0,
    )
    torch.testing.assert_close(_trace(multipole, 3), _trace(autograd, 3), rtol=1e-8, atol=1e-13)


def test_the_convergence_radius_is_the_distance_to_the_nearest_ring():
    radius, z0, weight = ring_set()
    weight[:5] = 0.0  # rings without charge are no singularity
    other = ring_set(seed=1)
    near = torch.hypot(Z[:, None] - z0[5:], radius[5:]).amin(-1)
    nearest = torch.minimum(near, torch.hypot(Z[:, None] - other[1], other[0]).amin(-1))
    axial = RingAxialField([Rings(radius, z0, weight), Rings(*other)], "electrostatic", HALF)
    torch.testing.assert_close(axial.convergence_radius(Z), nearest)
    multipole = RingMultipoleField(
        {1: Rings(radius, z0, weight, power=3), 2: (None, Rings(*other, power=5))},
        "magnetic",
        HALF,
    )
    torch.testing.assert_close(multipole.convergence_radius(Z), nearest)
    assert multipole.convergence_radius(Z[:3].reshape(3, 1)).shape == (3, 1)
    assert torch.isinf(Rings(radius, z0, 0 * weight).distance(Z)).all()


def _warnings_at(height, lens):
    """About the convergence radius only: ``test_guards.py`` tests the estimated error."""
    a = 1e-3
    state = torch.zeros(1, 5)
    state[0, 0] = height * a
    rays = Rays.from_state(state, z=-10 * a, voltage=1e4)
    system = OpticalSystem.from_components(lens, Plane(z=10 * a, name="end"))
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=a / 20), field_tolerance=None)
    with warnings.catch_warnings(record=True) as found, torch.no_grad():
        warnings.simplefilter("always")
        RayTracer.from_models(system, rays, solver=solver, verbose=False).trace()
    return [str(w.message) for w in found]


@pytest.mark.parametrize("kind", ["round", "multipole"])
def test_rays_beyond_the_nearest_ring_warn(kind):
    """One ring of radius a at z = 0, a 100 V bump on a 10 kV beam: the series converges for
    r < a there."""
    ring = Rings([1e-3], [0.0], [1.0])
    if kind == "round":
        lens = RoundFieldLens(RingAxialField(ring, "electrostatic", 0.02, scale=0.1), z=0.0)
    else:
        lens = MultipoleFieldLens(
            RingMultipoleField({0: ring}, "electrostatic", 0.02, scale=0.1), z=0.0
        )
    (message,) = _warnings_at(1.5, lens)
    assert type(lens).__name__ in message
    assert _warnings_at(0.5, lens) == []

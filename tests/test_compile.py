"""RK4(compile=True): compiled steps trace as the eager ones do, to rounding, with the same
gradients, snapshots and convergence warning, and the fields they do not cover step eagerly."""

import warnings

import pytest
import torch
import torch._inductor.config

from em_ray_tracer import IntegratorParams, ODESolver, OpticalSystem, Plane, Rays, RayTracer
from em_ray_tracer.components import FieldLens, MultipoleFieldLens, RoundFieldLens
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.fields import RingAxialField, Rings
from em_ray_tracer.solvers import compiled

# one compiler process per test worker, not one per core in each of them
torch._inductor.config.compile_threads = 1

V = 1e4
Z_OUT = 0.1


@pytest.fixture(autouse=True)
def no_fallback():
    """A step that falls back to eager fails the test."""
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="torch.compile failed")
        yield


def ring_lens():
    radius = torch.full((40,), 3e-3, dtype=get_default_dtype())
    z = torch.linspace(-6e-3, 6e-3, 40, dtype=get_default_dtype())
    weight = torch.where(z.abs() < 2e-3, 1.0, -0.4) * 1e-4  # -445 V at the centre
    field = RingAxialField(Rings(radius, z, weight), "electrostatic", 0.03, scale=-3000.0)
    return RoundFieldLens(field, z=0.05)


def quadrupole():
    a2 = lambda z: 2e-2 * torch.exp(-((z / 3e-3) ** 2))  # noqa: E731
    return MultipoleFieldLens.from_axial_analytical({2: a2}, "magnetic", z=0.05, half_extent=15e-3)


LENSES = {
    "glaser": lambda: [RoundFieldLens.glaser(0.5, 2e-3, z=0.05)],
    "schiske": lambda: [RoundFieldLens.schiske(0.6, 3e-3, V, z=0.05)],
    "mixed": lambda: [
        RoundFieldLens.glaser(0.3, 2e-3, z=0.05),
        RoundFieldLens.schiske(0.4, 3e-3, V, z=0.05),
    ],
    "rings": lambda: [ring_lens()],
    "misaligned": lambda: [
        RoundFieldLens.glaser(0.5, 2e-3, z=0.05, shift=(2e-5, -1e-5), tilt=(1e-3, 2e-3))
    ],
    "quadrupole": lambda: [quadrupole()],
}


def rays(n=16, delta=1e-4):
    """Rays off the axis and at a slope; every other one with an energy deviation."""
    state = torch.zeros(n, 5, dtype=get_default_dtype())
    state[:, 0] = torch.linspace(-1, 1, n) * 2e-4
    state[:, 3] = torch.linspace(1, -1, n) * 1e-3
    state[::2, 4] = delta
    return Rays.from_state(state, voltage=V)


def solver(kind, fuse, tolerance=None, **kw):
    rk4 = IntegratorParams.RK4(dz=2e-4, compile=fuse, **kw)
    if kind == "paraxial":
        return ODESolver.paraxial(rk4)
    return ODESolver.nonparaxial(3, rk4, field_tolerance=tolerance)


def tol(scale, digits=100):
    """``digits`` roundings of the default dtype, of a result of size ``scale``."""
    return dict(rtol=0.0, atol=digits * torch.finfo(get_default_dtype()).eps * float(scale))


def final(lenses, kind, fuse, bundle, **kw):
    system = OpticalSystem.from_components(*lenses, Plane(z=Z_OUT, name="out"))
    return solver(kind, fuse, **kw).trace(system, bundle).planes["out"].state


@pytest.mark.parametrize("kind", ["nonparaxial", "paraxial"])
@pytest.mark.parametrize("name", list(LENSES))
def test_compiled_steps_trace_as_eager(name, kind):
    if kind == "paraxial" and name == "quadrupole":
        pytest.skip("the paraxial equations are for round fields")
    with torch.no_grad():
        eager = final(LENSES[name](), kind, False, rays())
        fused = final(LENSES[name](), kind, True, rays())
    torch.testing.assert_close(fused, eager, **tol(eager.abs().max()))


def test_monochromatic_paraxial_steps_trace_as_eager():
    with torch.no_grad():
        eager = final(LENSES["glaser"](), "paraxial", False, rays(delta=0.0))
        fused = final(LENSES["glaser"](), "paraxial", True, rays(delta=0.0))
    torch.testing.assert_close(fused, eager, **tol(eager.abs().max()))


def gradient(name, param, fuse, **kw):
    (lens,) = LENSES[name]()
    lens.learn(param)
    out = final([lens], "nonparaxial", fuse, rays(), **kw)
    (out[:, 0] ** 2 + out[:, 2] ** 2).sum().backward()
    return dict(lens.named_parameters())[param].grad


@pytest.mark.parametrize(
    "name, param",
    [
        ("glaser", "field.B0"),
        ("rings", "field.scale"),
        ("misaligned", "shift"),
        ("misaligned", "tilt"),
    ],
)
def test_gradients_match_eager(name, param):
    eager, fused = gradient(name, param, False), gradient(name, param, True)
    torch.testing.assert_close(fused, eager, **tol(eager.abs().max(), digits=1000))


def test_checkpointed_backward_matches_eager():
    eager = gradient("glaser", "field.B0", False, checkpoint=True)
    fused = gradient("glaser", "field.B0", True, checkpoint=True)
    torch.testing.assert_close(fused, eager, **tol(eager.abs().max(), digits=1000))


def test_snapshots_match_eager():
    system = OpticalSystem.from_components(*LENSES["glaser"](), Plane(z=Z_OUT, name="out"))
    paths = []
    for fuse in (False, True):
        tracer = RayTracer.from_models(system, rays(), solver=solver("nonparaxial", fuse))
        with torch.no_grad():
            paths.append(tracer.trace(record=True).trajectory)
    eager, fused = paths
    torch.testing.assert_close(fused.z, eager.z, rtol=0.0, atol=0.0)
    torch.testing.assert_close(fused.state, eager.state, **tol(eager.state.abs().max()))


@pytest.mark.parametrize(
    "height, match",
    [(4e-3, "times the convergence radius"), (1.6e-3, "field error of about 1.5%")],
)
def test_the_convergence_warnings_still_fire(height, match):
    """Rays 4 mm off the axis of a lens of half-width 2 mm, beyond the radius of convergence, and
    1.6 mm off it, where the lens has focused them to within that radius and the error of the
    expansion is 1.5%."""
    far = Rays.from_state(
        torch.tensor([[height, 0.0, 0.0, 0.0, 0.0]], dtype=get_default_dtype()), voltage=V
    )
    with torch.no_grad(), pytest.warns(UserWarning, match=match):
        final(LENSES["glaser"](), "nonparaxial", True, far, tolerance=0.01)


def test_a_3d_map_steps_eagerly():
    """A sampled 3D field has no table to compile from: it steps as without ``compile``."""
    dtype = get_default_dtype()
    axes = [torch.linspace(-2e-3, 2e-3, 9, dtype=dtype)] * 2 + [
        torch.linspace(-6e-3, 6e-3, 25, dtype=dtype)
    ]
    x, y, z = torch.meshgrid(*axes, indexing="ij")
    bump = 0.2 * torch.exp(-((z / 2e-3) ** 2))
    B = torch.stack([-x * bump * z / 2e-3**2, -y * bump * z / 2e-3**2, bump], dim=-1)
    origin = tuple(float(a[0]) for a in axes)
    spacing = tuple(float(a[1] - a[0]) for a in axes)
    before = len(compiled._STEPS)
    with torch.no_grad():
        outs = [
            final(
                [FieldLens.from_3D_samples(None, B, origin, spacing, z=0.05)],
                "nonparaxial",
                fuse,
                rays(),
            )
            for fuse in (False, True)
        ]
    torch.testing.assert_close(outs[1], outs[0], rtol=0.0, atol=0.0)
    assert len(compiled._STEPS) == before


@pytest.mark.parametrize("name", ["glaser", "quadrupole"])
def test_a_new_number_of_steps_does_not_compile_again(name):
    """The rows of the coefficient table keep their strides whatever its length, so one
    compiled step serves every ``dz``; a recompile here would fall back, and fail the test."""
    import torch._dynamo

    system = OpticalSystem.from_components(*LENSES[name](), Plane(z=Z_OUT, name="out"))

    def trace(dz):
        nonparaxial = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=dz, compile=True))
        return nonparaxial.trace(system, rays()).planes["out"].state

    with torch.no_grad():
        trace(2e-4)
        with torch._dynamo.config.patch(error_on_recompile=True):
            for dz in (1.9e-4, 1.7e-4, 1.3e-4):
                trace(dz)


def test_batches_of_different_ray_counts_compile_apart():
    """A batch of bundles, (batch, rays, 5), is keyed by its ray count as well as its size."""
    system = OpticalSystem.from_components(*LENSES["glaser"](), Plane(z=Z_OUT, name="out"))
    compiled.reset()
    for n in (4, 6):
        state = torch.zeros(3, n, 5, dtype=get_default_dtype())
        state[..., 0] = 1e-4
        with torch.no_grad():
            solver("paraxial", True).trace(system, Rays.from_state(state, voltage=V))
    assert sorted(key[-1] for key in compiled._STEPS) == [(3, 4), (3, 6)]
    compiled.reset()


def test_compile_round_trips_through_a_config():
    params = IntegratorParams.parse_dict({"name": "rk4", "dz": 1e-4, "compile": True})
    assert params == IntegratorParams.RK4(dz=1e-4, compile=True)


@pytest.mark.parametrize("when", ["compiling", "wrapping"])
def test_a_failed_compile_warns_once_and_steps_eagerly(monkeypatch, when):
    """``compiling``: the first call fails, as without a C++ compiler. ``wrapping``:
    torch.compile itself refuses, as on a Python its dynamo does not support yet."""
    from torch._dynamo.exc import InternalTorchDynamoError

    def broken(fn, **kwargs):
        if when == "wrapping":
            raise RuntimeError("no compiler here")

        def call(*args):
            raise InternalTorchDynamoError("no compiler here")

        return call

    compiled.reset()
    monkeypatch.setattr(torch, "compile", broken)
    with torch.no_grad():
        eager = final(LENSES["glaser"](), "nonparaxial", False, rays())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            first = final(LENSES["glaser"](), "nonparaxial", True, rays())
            again = final(LENSES["glaser"](), "nonparaxial", True, rays())
    compiled.reset()
    messages = [str(w.message) for w in caught if "torch.compile failed" in str(w.message)]
    assert len(messages) == 1 and "no compiler here" in messages[0]
    torch.testing.assert_close(first, eager, rtol=0.0, atol=0.0)
    torch.testing.assert_close(again, eager, rtol=0.0, atol=0.0)

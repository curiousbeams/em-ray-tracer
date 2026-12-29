"""Devices, precision and memory: the dtype setting, moving a CPU-built system with ``.to``,
a step loop that never waits on the host, gradient checkpointing and chunked spline
evaluation. Run the suite with ``--device cuda`` or ``--device mps`` to exercise the moves."""

import math
import warnings

import pytest
import torch

from em_ray_tracer import (
    IntegratorParams,
    ODESolver,
    OpticalSystem,
    Plane,
    Rays,
    RayTracer,
    RoundFieldLens,
    get_default_dtype,
    interpolation,
    set_default_dtype,
)
from em_ray_tracer.aberrations.basis import AberrationBasis
from em_ray_tracer.components.field_lenses import FieldLens
from em_ray_tracer.interpolation import b_spline

VOLTAGE = 1e4
GLASER = dict(B0=1.0, a=1e-3, z=60e-3, extent=60)  # the C30 geometry
Z_IMG = 0.0602114  # its Gaussian image, from em_ray_tracer.theory.cs_integral


def glaser_system():
    lens = RoundFieldLens.glaser(**GLASER)
    return lens, OpticalSystem.from_components(lens, Plane(z=Z_IMG, name="img"))


def map3d_lens():
    """A Gaussian electrostatic bump sampled on a small grid (as in test_field3D)."""
    half, shape, sigma, v0 = 4e-3, (21, 21, 31), 1e-3, 500.0
    axes = [torch.linspace(-half, half, k, dtype=get_default_dtype()) for k in shape]
    d = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1)
    E = d / sigma**2 * (v0 * torch.exp(-(d**2).sum(-1) / (2 * sigma**2)))[..., None]
    origin = tuple(float(a[0]) for a in axes)
    spacing = tuple(float(a[1] - a[0]) for a in axes)
    return FieldLens.from_3D_samples(E, None, origin, spacing, z=0.05, B_kwargs={"order": 3})


def make_solver(name: str, params=None):
    """``ODESolver.paraxial`` or ``ODESolver.nonparaxial`` (order 3) with ``params``."""
    if name == "paraxial":
        return ODESolver.paraxial(params)
    return ODESolver.nonparaxial(3, params)


@pytest.fixture
def float32():
    old = get_default_dtype()
    set_default_dtype(torch.float32)
    yield
    set_default_dtype(old)


# --- the dtype setting ---


def test_default_dtype_reaches_parameters_and_rays(float32):
    lens, system = glaser_system()
    rays = Rays.from_disk(5e-3, 10, voltage=VOLTAGE)
    assert lens.field.B0.dtype == torch.float32
    assert rays.state.dtype == torch.float32
    out = ODESolver.paraxial().trace(system, rays)["img"]
    assert out.state.dtype == torch.float32


def test_default_dtype_rejects_other_types():
    with pytest.raises(ValueError, match="float32 or torch.float64"):
        set_default_dtype(torch.float16)


@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
def test_float32_traces_match_float64(float32, solver):
    """A float32 trace lands where the float64 one does, to the rounding of ~600 float32 steps."""
    if torch.get_default_device().type == "mps":
        pytest.skip("MPS has no float64")
    out32 = make_solver(solver).trace(
        glaser_system()[1], Rays.from_disk(10e-3, 50, voltage=VOLTAGE)
    )["img"]
    set_default_dtype(torch.float64)
    out64 = make_solver(solver).trace(
        glaser_system()[1], Rays.from_disk(10e-3, 50, voltage=VOLTAGE)
    )["img"]
    got, want = out32.state.double(), out64.state
    pos, slope = [0, 2], [1, 3]  # slopes carry ~6e-4 relative after ~600 float32 steps
    torch.testing.assert_close(got[:, pos], want[:, pos], rtol=0, atol=5e-9)
    torch.testing.assert_close(got[:, slope], want[:, slope], rtol=2e-3, atol=1e-7)


def test_order_7_fit_survives_flushed_subnormals(float32):
    """Apple GPUs flush float32 subnormals to zero. The order-7 columns of a 1 mrad fit hold
    ~1e-21, whose squares are subnormal; the fit must not depend on them. Emulated on the CPU
    with torch.set_flush_denormal where the CPU supports it."""
    if not torch.set_flush_denormal(True):
        pytest.skip("this CPU cannot flush denormals")
    try:
        lens = RoundFieldLens.glaser(**GLASER)
        lens.z_end_rel_cut = Z_IMG - GLASER["z"]
        tracer = RayTracer.from_models(
            system=OpticalSystem.from_components(lens),
            rays=Rays.from_cone(semiangle=1e-3, n_azimuthal=16, n_shells=4, voltage=VOLTAGE),
            solver=ODESolver.nonparaxial(3),
        )
        fit = tracer.fit_aberrations(basis=AberrationBasis.axial(order=7), rotation="larmor")
    finally:
        torch.set_flush_denormal(False)
    assert float(fit["C30"]) == pytest.approx(72.586, rel=2e-3)


# --- building on the CPU, then moving ---


MOVE_TOL32 = dict(rtol=1e-3, atol=1e-9)  # float32 RK4 rounds differently on each device


def _on_cpu(build):
    with torch.device("cpu"):
        return build()


@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial", "map3d"])
def test_cpu_built_system_moves_with_to(solver):
    """Build on the CPU, move with .to(device), and trace: the same result as on the CPU.
    Under --device cuda or mps this is the move; on the CPU it is a no-op."""
    device = torch.get_default_device()
    if solver == "map3d":
        lens = _on_cpu(map3d_lens)
        system = _on_cpu(lambda: OpticalSystem.from_components(lens))
        z0 = float(lens.z_start)
        rays = _on_cpu(
            lambda: Rays.from_disk(5e-3, 20, origin=(2e-4, -1e-4), z=z0, voltage=VOLTAGE)
        )
        solver = "nonparaxial"
    else:
        system = _on_cpu(lambda: glaser_system()[1])
        rays = _on_cpu(lambda: Rays.from_disk(10e-3, 20, voltage=VOLTAGE))
    with torch.no_grad():
        expected = (
            make_solver(solver, IntegratorParams.RK4(dz=2e-4)).trace(system, rays).final.state
        )
        system.to(device)
        moved = (
            make_solver(solver, IntegratorParams.RK4(dz=2e-4))
            .trace(system, rays.to(device))
            .final.state
        )
    assert moved.device.type == torch.device(device).type
    # float64 kernels agree across devices to rounding; float32 ones round differently
    tol = dict(rtol=1e-12, atol=1e-15) if get_default_dtype() == torch.float64 else MOVE_TOL32
    torch.testing.assert_close(moved.cpu(), expected, **tol)


# --- the step loop never waits on the host (CUDA only: its sync debug mode counts) ---


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
def test_step_loop_has_no_host_syncs(solver):
    """Host syncs per trace do not grow with the number of steps."""
    _, system = glaser_system()
    system.to("cuda")
    rays = Rays.from_disk(10e-3, 100, voltage=VOLTAGE, device="cuda")

    def syncs(dz):
        solver_ = make_solver(solver, IntegratorParams.RK4(dz=dz))
        solver_.trace(system, rays)  # warm: tables, plans
        torch.cuda.synchronize()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            torch.cuda.set_sync_debug_mode("warn")
            try:
                solver_.trace(system, rays)
            finally:
                torch.cuda.set_sync_debug_mode("default")
        return sum("synchroniz" in str(w.message) for w in caught)

    # ~300 against ~3000 steps, both fine enough for the lens: one sync per step would add
    # ~2700; the per-trace ones (segment order, step counts) may differ by one or two
    assert abs(syncs(2e-5) - syncs(2e-4)) <= 2


# --- memory: a trace's footprint, checkpointed backward and chunked spline evaluation ---


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
def test_trace_memory_does_not_grow_with_steps(solver):
    """Without gradients or snapshots a trace holds a few states, not one per step."""
    _, system = glaser_system()
    system.to("cuda")
    rays = Rays.from_disk(10e-3, 100_000, voltage=VOLTAGE, device="cuda")  # 4 MB a state

    def peak(dz):
        solver_ = make_solver(solver, IntegratorParams.RK4(dz=dz))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.no_grad():
            solver_.trace(system, rays)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    assert peak(2e-5) < 2 * peak(2e-4)  # ~3000 against ~300 steps


@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
@pytest.mark.parametrize("checkpoint", [True, 7])
def test_checkpointed_gradients_are_identical(solver, checkpoint):
    """Checkpointing recomputes the same operations, so the gradients agree bit for bit,
    including that of a plane inside the field, which moves the last span's grid."""

    def grads(ckpt):
        lens = RoundFieldLens.glaser(**GLASER)
        lens.field.B0.requires_grad_(True)
        plane = Plane(z=Z_IMG, name="img")
        plane.learn("z")
        system = OpticalSystem.from_components(lens, plane)
        params = IntegratorParams.RK4(dz=4e-4, checkpoint=ckpt)
        out = make_solver(solver, params).trace(
            system, Rays.from_disk(10e-3, 50, voltage=VOLTAGE)
        )["img"]
        (out.x**2 + out.y**2).mean().sqrt().backward()
        return lens.field.B0.grad, plane.z.grad

    for got, want in zip(grads(checkpoint), grads(False)):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_spline_chunks_match_one_block(monkeypatch):
    """A batch split into chunks gives what one block gives, to the last bit or two: GPU
    reductions may round differently with the batch size."""
    gen = torch.Generator().manual_seed(0)
    axes = [torch.linspace(0.0, 1.0, k, dtype=get_default_dtype()) for k in (9, 10, 11)]
    values = torch.rand(9, 10, 11, 4, generator=gen, dtype=get_default_dtype(), device="cpu")
    spline = b_spline(axes, field_values=values.to(axes[0].device), order=3, extrapolate="clamp")
    pts = torch.rand(1000, 3, generator=gen, dtype=get_default_dtype(), device="cpu")
    pts = pts.to(axes[0].device)
    whole = spline((0, 0, 0), pts)
    monkeypatch.setattr(interpolation, "_CHUNK_BYTES", 64 * 4 * pts.element_size() * 37)
    chunked = spline((0, 0, 0), pts)
    ulp = torch.finfo(whole.dtype).eps  # the values lie in [0, 1]
    torch.testing.assert_close(chunked, whole, rtol=4 * ulp, atol=4 * ulp)
    assert math.ceil(1000 / 37) > 1  # really split

"""Devices, precision and memory: the dtype setting, moving a CPU-built system with ``.to``,
a step loop that never waits on the host, gradient checkpointing and chunked spline
evaluation. Run the suite with ``--device cuda`` or ``--device mps`` to exercise the moves."""

import math
import warnings
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from em_ray_tracer import (
    IntegratorParams,
    MultipoleFieldLens,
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
from em_ray_tracer.solvers import EquationsOfMotion, NonParaxialEquations, ParaxialEquations
from em_ray_tracer.solvers.integrators import DOPRI45_NODES, RK4_NODES
from em_ray_tracer.system import FieldPiece, FieldSpan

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


METHODS = pytest.mark.parametrize(
    "method",
    [IntegratorParams.RK4, IntegratorParams.DormandPrince45],
    ids=lambda method: method._name,
)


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


# --- the step loop never waits on the host ---


class HostReads(TorchDispatchMode):
    """Counts the values read back from the device: ``float()``, ``bool()``, ``.item()``."""

    count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += func is torch.ops.aten._local_scalar_dense.default
        return func(*args, **(kwargs or {}))


@METHODS
@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
def test_step_loop_reads_nothing_back(solver, method):
    """On any device: a trace reads as many values with five times the steps."""
    _, system = glaser_system()
    rays = Rays.from_disk(1e-3, 5, voltage=VOLTAGE)

    def reads(dz):
        with HostReads() as host:
            make_solver(solver, method(dz=dz)).trace(system, rays)
        return host.count

    assert 0 < reads(1e-3) == reads(2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@METHODS
@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
def test_step_loop_has_no_host_syncs(solver, method):
    """Host syncs per trace do not grow with the number of steps. CUDA's sync debug mode counts
    every kind, also those that read no value."""
    _, system = glaser_system()
    system.to("cuda")
    rays = Rays.from_disk(10e-3, 100, voltage=VOLTAGE, device="cuda")

    def syncs(dz):
        solver_ = make_solver(solver, method(dz=dz))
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


# --- equal steps read every stage from one table per span ---


def counting(equations):
    """``equations`` with a count of their evaluations, and with the copies the solver makes of
    them, one for each span."""

    class Counting(equations):
        calls, copies = 0, []

        def __call__(self, *args, **kwargs):
            Counting.calls += 1
            return super().__call__(*args, **kwargs)

        def tabulate(self, z):
            Counting.copies.append((self, z))
            super().tabulate(z)

    return Counting


def quadrupole_lens():
    return MultipoleFieldLens.from_axial_analytical(
        {2: lambda z: 3.0 / (1 + (z / 1e-3) ** 2)}, "magnetic", z=60e-3, half_extent=10e-3
    )


@pytest.mark.parametrize("checkpoint", [False, 4])
@pytest.mark.parametrize(
    "method, nodes, calls, first",
    [
        (IntegratorParams.RK4, RK4_NODES, 4, 0),
        (IntegratorParams.DormandPrince45, DOPRI45_NODES, 6, 1),
    ],
    ids=["rk4", "dopri45"],
)
@pytest.mark.parametrize(
    "equations, lens",
    [
        (ParaxialEquations, lambda: RoundFieldLens.glaser(**GLASER)),
        (NonParaxialEquations, lambda: RoundFieldLens.glaser(**GLASER)),
        (NonParaxialEquations, quadrupole_lens),
    ],
    ids=["paraxial", "round", "multipole"],
)
def test_equal_steps_read_every_stage_from_one_table(
    equations, lens, method, nodes, calls, first, checkpoint
):
    """A stage without a row in the table would be evaluated on the fly: the same rays, slower.
    A step takes ``calls`` evaluations, and a segment ``first`` more at its start."""
    n, lens, eq = 10, lens(), counting(equations)
    lens.z.requires_grad_(True)  # a trace without gradients is not cut into segments
    z0, z1 = lens.z - 5e-3, lens.z + 4e-3
    params = method(dz=9e-3 / (n - 0.5), checkpoint=checkpoint)
    rays = Rays.from_disk(1e-3, 5, z=float(z0.detach()), voltage=VOLTAGE)
    axial = lens.is_field == "axial"
    span = FieldSpan(z0, z1, (lens,)) if axial else FieldPiece(z0, z1, lens)
    ODESolver(eq(), params).cross(span, rays)

    segments = math.ceil(n / checkpoint) if checkpoint else 1
    assert eq.calls == calls * n + first * segments
    ((bound, z),) = eq.copies  # one table
    h = (z1 - z0) / n
    within = [z0 + h * (i + c) for i in range(n) for c in nodes[:-1]]
    torch.testing.assert_close(z[:-1], torch.stack(within), rtol=1e-6, atol=0.0)
    assert z[0] == z0 and z[-1] == z1  # exactly: past a hard edge there is no field
    if equations is NonParaxialEquations:  # the paraxial table has no fallback to count
        assert bound.field.misses == 0


def test_equations_with_only_a_pre_calc_take_rk4_steps():
    """Equations from outside the package may make the table of RK4 themselves."""

    class Own(EquationsOfMotion):
        def bind(self, field_component, voltage):
            self.span, self.inner = field_component, ParaxialEquations()
            self.inner.bind(field_component, voltage)
            self.f = self.inner.f

        def pre_calc(self, n_steps):
            half = (self.span.z1 - self.span.z0) / (2 * n_steps)
            k = torch.arange(2 * n_steps + 1, dtype=half.dtype, device=half.device)
            self.inner.tabulate(self.span.z0 + half * k)

    lens = RoundFieldLens.glaser(**GLASER)
    rays = Rays.from_disk(1e-3, 5, z=float(lens.z_start), voltage=VOLTAGE)
    params = IntegratorParams.RK4(dz=2e-4)
    own, package = (
        ODESolver(eq, params).integrate(lens, rays)[0].state for eq in (Own(), ParaxialEquations())
    )
    atol = 100 * torch.finfo(own.dtype).eps * float(package.abs().max())  # the last z may round
    torch.testing.assert_close(own, package, rtol=0.0, atol=atol)
    with pytest.raises(NotImplementedError, match="Own does not define tabulate"):
        ODESolver(Own(), IntegratorParams.DormandPrince45()).integrate(lens, rays)


@pytest.mark.parametrize(
    "params",
    [
        IntegratorParams.RK4(),
        IntegratorParams.DormandPrince45(),
        IntegratorParams.DormandPrince45(adaptive=True),
    ],
    ids=["rk4", "equal", "adaptive"],
)
@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
def test_a_span_of_zero_length_leaves_the_rays_as_they_are(solver, params):
    lens = RoundFieldLens.glaser(**GLASER)
    rays = Rays.from_disk(1e-3, 5, z=GLASER["z"], voltage=VOLTAGE)
    out = make_solver(solver, params).cross(FieldSpan(lens.z, lens.z, (lens,)), rays)[0]
    assert torch.equal(out.state, rays.state)


# --- adaptive steps: what one tried step costs, and what a rejected one leaves behind ---

# towards the lens the steps have to shrink from the first one on: 10 of 54 are rejected
REJECTING = dict(adaptive=True, dz=2e-3, dz_max=2e-3, rtol=1e-6)


@pytest.mark.float64
@pytest.mark.parametrize("checkpoint", [False, 4])
def test_an_adaptive_step_takes_six_evaluations_from_a_table_of_its_own(checkpoint):
    """A rejected step included: its first stage is still that of the next one. With
    ``checkpoint`` the trace is repeated on the accepted steps, from one table for all."""
    eq, lens = counting(NonParaxialEquations), RoundFieldLens.glaser(**GLASER)
    lens.z.requires_grad_(True)
    params = IntegratorParams.DormandPrince45(checkpoint=checkpoint, **REJECTING)
    rays = Rays.from_disk(1e-3, 5, z=GLASER["z"] - 5e-3, voltage=VOLTAGE)
    span, snapshots = FieldSpan(lens.z - 5e-3, lens.z + 4e-3, (lens,)), []
    ODESolver(eq(), params).cross(span, rays, snapshots=snapshots)

    accepted, tables = len(snapshots), [z for _, z in eq.copies]
    if checkpoint:
        repeat = tables.pop()
        assert repeat.shape == (5 * accepted + 1,) and bool((repeat.diff() > 0).all())
        eq.calls -= 6 * accepted + math.ceil(accepted / checkpoint)
    tried = len(tables)
    assert tried > accepted + 5  # or this test sees too few rejected steps
    assert all(z.shape == (6,) for z in tables)
    assert eq.calls == 6 * tried + 1


def test_an_adaptive_step_reads_the_device_once(monkeypatch):
    """Apart from what a field profile reads for a table, which this uniform focusing has not."""

    class Uniform(ParaxialEquations):
        steps = 0

        def bind(self, field_component, voltage):
            super().bind(field_component, voltage)
            k2 = 1e6  # 1/m^2: a period of 6 mm
            self.f = lambda z, s, index=None: torch.stack(
                [s[..., 1], -k2 * s[..., 0], s[..., 3], -k2 * s[..., 2], 0 * s[..., 4]], dim=-1
            )

        def tabulate(self, z):
            Uniform.steps += 1

    reads, inside = [], []  # ``tolist`` copies a whole tensor at once, unseen by HostReads
    tolist = torch.Tensor.tolist

    def counted(t):
        if inside:  # a default device's TorchFunctionMode calls it again for the same read
            return tolist(t)
        inside.append(t)
        try:
            reads.append(t)
            return tolist(t)
        finally:
            inside.pop()

    monkeypatch.setattr(torch.Tensor, "tolist", counted)
    lens, counts = RoundFieldLens.glaser(**GLASER), []
    rays = Rays.from_disk(1e-3, 5, z=float(lens.z_start), voltage=VOLTAGE)
    for rtol in (1e-2, 1e-4):
        Uniform.steps = 0
        reads.clear()
        with HostReads() as host:
            params = IntegratorParams.DormandPrince45(adaptive=True, rtol=rtol)
            ODESolver(Uniform(), params).integrate(lens, rays)
        counts.append((Uniform.steps, host.count + len(reads)))
    (few, reads_few), (many, reads_many) = counts
    assert many > few + 20
    assert reads_many - reads_few == many - few


@pytest.mark.float64
def test_a_rejected_step_leaves_nothing_in_memory():
    """With gradients every accepted step stays in the graph, table and all. Kept as well, the
    rejected ones would add their share."""

    class Saved:  # a tensor kept for backward, gone when torch drops the graph that needs it
        def __init__(self, value):
            self.value = value.detach()  # its own graph would close a cycle and never go

    def trace(params):
        """The accepted steps, and the tensors that the graph keeps for them."""
        kept = weakref.WeakSet()

        def keep(value):
            kept.add(saved := Saved(value))
            return saved

        lens, snapshots = RoundFieldLens.glaser(**GLASER), []
        lens.field.B0.requires_grad_(True)
        rays = Rays.from_disk(1e-3, 5, z=GLASER["z"] - 5e-3, voltage=VOLTAGE)
        span = FieldSpan(lens.z - 5e-3, lens.z + 4e-3, (lens,))
        with torch.autograd.graph.saved_tensors_hooks(keep, lambda saved: saved.value):
            ODESolver.nonparaxial(3, params).cross(span, rays, snapshots=snapshots)
        return len(snapshots), len(kept)

    rejecting = trace(IntegratorParams.DormandPrince45(**REJECTING))
    # none of these is rejected, and two different numbers of them give the count per step
    short = {"adaptive": True, "rtol": 1e-2, "atol": 1.0, "dz": 1.0}
    (n, few), (m, many) = (
        trace(IntegratorParams.DormandPrince45(dz_max=dz_max, **short)) for dz_max in (3e-4, 1e-4)
    )
    per_step = (many - few) / (m - n)
    assert rejecting[1] == few + per_step * (rejecting[0] - n)


# --- memory: a trace's footprint, checkpointed backward and chunked spline evaluation ---


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@METHODS
@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
def test_trace_memory_does_not_grow_with_steps(solver, method):
    """Without gradients or snapshots a trace holds a few states, not one per step."""
    _, system = glaser_system()
    system.to("cuda")
    rays = Rays.from_disk(10e-3, 100_000, voltage=VOLTAGE, device="cuda")  # 4 MB a state

    def peak(dz):
        solver_ = make_solver(solver, method(dz=dz))
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        with torch.no_grad():
            solver_.trace(system, rays)
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    assert peak(2e-5) < 2 * peak(2e-4)  # ~3000 against ~300 steps


def spot_gradients(solver, integrator, **misalignment):
    """Of the RMS spot in a plane inside the field, to the field strength and to the z of the
    plane, which moves the last span's grid."""
    lens = RoundFieldLens.glaser(**GLASER, **misalignment)
    lens.field.B0.requires_grad_(True)
    plane = Plane(z=Z_IMG, name="img")
    plane.learn("z")
    system = OpticalSystem.from_components(lens, plane)
    out = make_solver(solver, integrator).trace(
        system, Rays.from_disk(10e-3, 50, voltage=VOLTAGE)
    )["img"]
    (out.x**2 + out.y**2).mean().sqrt().backward()
    return lens.field.B0.grad, plane.z.grad


@METHODS
@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
@pytest.mark.parametrize("checkpoint", [True, 7])
def test_checkpointed_gradients_are_identical(solver, checkpoint, method):
    """Checkpointing recomputes the same operations, so the gradients agree bit for bit. The
    first stage of a Dormand-Prince segment repeats the last one of the step before it, from the
    same row of the table."""
    got, want = (
        spot_gradients(solver, method(dz=4e-4, checkpoint=ckpt)) for ckpt in (checkpoint, False)
    )
    torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.float64
@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
@pytest.mark.parametrize("checkpoint", [True, 7])
def test_checkpointed_dopri45_gradients_agree_in_a_tilted_lens(solver, checkpoint):
    """Not bit for bit: the frame of a tilted lens reads z itself. A segment computes the z of
    its first stage from the start of the span, and the stage it repeats got the same z from the
    start of the step before, which rounds differently."""
    got, want = (
        spot_gradients(
            solver,
            IntegratorParams.DormandPrince45(dz=4e-4, checkpoint=ckpt),
            tilt=(5e-3, -2e-3),
        )
        for ckpt in (checkpoint, False)
    )
    torch.testing.assert_close(got, want, rtol=1e-12, atol=0)  # about 1e-14 here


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

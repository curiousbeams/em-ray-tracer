"""Compiled RK4 steps, the opt-in ``IntegratorParams.RK4(compile=True)``.

An eager RK4 step through a field lens is some sixty small tensor operations. Each costs a few
microseconds of dispatch on a CPU, and a kernel launch on a GPU, whatever the number of rays, so
for up to a few thousand rays the step takes the same time for one ray as for all of them.
``torch.compile`` fuses one step (the four stages, the field expansion, the frame of a misaligned
field and the convergence-radius check) into one kernel, built from the bound equations'
``Kernel``. Both paths evaluate the same pure functions (the field's ``pure_fields``, the
equations' ``_derivative``, ``in_frame`` and ``reach_ratio`` here), so they agree to rounding.

A compiled step is kept per kind of field (``Kernel.key``), dtype, device, gradient mode and
number of rays, for the life of the process. An optimization loop compiles it on its first trace
and reuses it after that. Each new number of rays compiles anew, since kernels for a symbolic
batch size are several times slower on a CPU. If compiling fails, for example without a C++
compiler or on a device the compiler does not support, the solver warns once and steps eagerly,
with the same result.
"""

import types
import warnings
from collections.abc import Callable

import torch

from em_ray_tracer.rays import X, Y
from em_ray_tracer.solvers.integrators import rk4_step


def in_frame(f_local: Callable, z, state, shift, tilt, pivot) -> torch.Tensor:
    """d state / dz in the lab from ``f_local(local_state)``, the derivative in the frame of a
    field shifted by ``shift`` and tilted by ``tilt`` (slopes) about ``pivot``: x_l = x - s_x -
    t_x (z - pivot), x_l' = x' - t_x (``EquationsOfMotion.misalign``)."""
    sx, sy = shift.unbind(-1)
    tx, ty = tilt.unbind(-1)
    rel = z - pivot
    x, xp, y, yp, delta = state.unbind(-1)
    local = torch.stack([x - sx - tx * rel, xp - tx, y - sy - ty * rel, yp - ty, delta], dim=-1)
    d = f_local(local)
    zero = tx * 0
    return d + torch.stack([tx, zero, ty, zero, zero])


def reach_ratio(z, state, frame, rho, alive) -> torch.Tensor:
    """The largest distance of the live rays from the field's axis at z, over ``rho``: 1 for the
    distance itself [m], as ``_Reach`` records it, to divide by the radius of convergence."""
    x, y = state[..., X].detach(), state[..., Y].detach()
    if frame is not None:  # from the field's own axis
        shift, tilt, pivot = (t.detach() for t in frame)
        rel = z.detach() - pivot
        x = x - shift[..., 0] - tilt[..., 0] * rel
        y = y - shift[..., 1] - tilt[..., 1] * rel
    # hypot(x, y) without overflow, in ops every compiler backend has (MPS lacks hypot); on the
    # axis it is 0/0, which is masked with the dead and non-finite rays
    big, small = torch.maximum(x.abs(), y.abs()), torch.minimum(x.abs(), y.abs())
    ratio = big * torch.sqrt(1 + (small / big) ** 2) / rho
    return torch.where(alive & ratio.isfinite(), ratio, torch.zeros_like(ratio)).max()


def _fused(rhs: Callable, framed: bool, tracked: bool) -> Callable:
    """One RK4 step from ``z``: the new state, and the largest reach so far if ``tracked``.
    ``rows`` are the table at z, z + h/2 and z + h."""

    def step(z, state, h, rows, voltage, frame, reach):
        if framed:
            shift, tilt, pivot = frame

            def f(zz, s, i):
                return in_frame(
                    lambda loc: rhs(zz, loc, rows[i], voltage), zz, s, shift, tilt, pivot
                )
        else:

            def f(zz, s, i):
                return rhs(zz, s, rows[i], voltage)

        new = rk4_step(f, z, state, h, 0)
        if not tracked:
            return new, None
        rho, alive, worst = reach
        return new, torch.maximum(worst, reach_ratio(z + h, new, frame, rho, alive))

    return step


def _own_code(fn: Callable, tag: int) -> Callable:
    """``fn`` with a code object of its own. torch.compile keeps what it compiled, and its limit
    of recompiles (8), on the code object: steps for different fields share ``step``'s code,
    so without this they would share that limit, and the ninth would fail to compile."""
    code = fn.__code__.replace(co_name=f"{fn.__code__.co_name}_{tag}")
    return types.FunctionType(code, fn.__globals__, code.co_name, fn.__defaults__, fn.__closure__)


_STEPS: dict[tuple, Callable | None] = {}  # None: compiling failed, step eagerly

# Elements a CPU loop must have per thread before it runs in parallel (inductor's default is
# 512). A step's loops are small and each parallel one wakes the threads, which on 12 threads
# of an M4 Pro cost about 1 ms a step: from about 1000 rays the steps took 6 times as long,
# more than eager ones with gradients. From 8192, parallel loops start at 16k rays and gain
# from 65k on.
MIN_CHUNK = 8192


def _cpu_options() -> dict:
    """Inductor settings for a step, where this version of torch has them."""
    from torch._inductor import config  # imported by torch.compile anyway

    return {"cpp.min_chunk_size": MIN_CHUNK} if hasattr(config.cpp, "min_chunk_size") else {}


def compiled_step(key: tuple, rhs: Callable, framed: bool, tracked: bool, state: torch.Tensor):
    """The compiled step for ``key``, the frame, the tracking, and the state's dtype, device,
    gradient mode and number of rays, compiled on its first call (or None if that failed), and
    the key it is kept under."""
    full = (
        key,
        framed,
        tracked,
        state.dtype,
        state.device.type,
        torch.is_grad_enabled(),
        state.shape[:-1],  # rays (and batches): a symbolic size makes much slower CPU kernels
    )
    if full not in _STEPS:
        step = _own_code(_fused(rhs, framed, tracked), len(_STEPS))
        try:
            _STEPS[full] = torch.compile(
                step, fullgraph=True, dynamic=False, options=_cpu_options()
            )
        except RuntimeError as error:  # torch.compile refuses at once, e.g. on a new Python
            give_up(full, error)
    return _STEPS[full], full


def is_compile_error(error: Exception) -> bool:
    """Whether ``error`` is torch.compile failing, and not the step itself, nor checkpoint's
    early stop of a recomputation, which reaches the step as an exception too."""
    from torch._dynamo import exc  # imported by torch.compile already; slow to import alone

    kinds = (
        getattr(exc, "TorchDynamoException", None),
        getattr(exc, "FailOnRecompileLimitHit", None),
    )
    return isinstance(error, tuple(k for k in kinds if k is not None))


def give_up(full: tuple, error: Exception) -> None:
    """Step ``full`` eagerly from now on, after compiling it failed with ``error``."""
    _STEPS[full] = None
    if type(error).__name__ == "FailOnRecompileLimitHit":
        cause = (
            "it compiled this step for too many different inputs (its limit of recompiles). "
            "Please report how the traces differed"
        )
    else:
        first = str(error).strip().splitlines()[0] if str(error).strip() else ""
        cause = (
            f"{type(error).__name__}: {first[:200]}. On a CPU torch.compile needs a C++ "
            "compiler, and on CUDA Triton"
        )
    warnings.warn(
        f"torch.compile failed ({cause}), so this field steps without compiling from now on, "
        "with the same result.",
        stacklevel=7,  # whoever called ``ODESolver.cross``, as for the solver's own warnings
    )


def reset() -> None:
    """Forget every compiled step, and the steps that failed to compile."""
    _STEPS.clear()

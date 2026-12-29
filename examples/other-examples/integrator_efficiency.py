"""RK4 against Dormand-Prince 5(4): the accuracy each reaches in a given time.

Three integrators: RK4 and Dormand-Prince with equal steps, both swept in ``dz``, and
Dormand-Prince with adaptive steps, swept in ``rtol``. In adaptive mode all rays share one step,
set by the ray with the largest error. RK4 is also shown with compiled steps,
``RK4(compile=True)``, which only the two lenses have: 3D maps and Dormand-Prince steps are not
compiled. Three fields, at 10 kV with the non-paraxial equations:

  round lens   a Glaser lens (a = 4 mm) whose field fills the path and varies on one scale,
               so equal steps suit it
  narrow lens  a Glaser lens (a = 1 mm) in a field just as long, 80 mm, like an objective
               exported over a whole column: the rays bend within a few mm, and equal steps
               that resolve those are wasted on the rest
  3D map       a tilted current loop sampled on a 0.5 mm grid. Its spline is interpolated at
               every ray for every evaluation, which costs far more than the arithmetic of the
               integrators

The error is the largest distance of a ray, at the end plane, from an RK4 trace with a step five
times finer than the finest one shown. That trace uses the same field expansion or spline, so
this is the error of the integration alone, and it is not biased towards Dormand-Prince. RK4's
error falls as dz^4, so the reference is about 600 times closer than RK4's last point; a curve
that levels off below that shows the reference, not the integrator.

Top: the time of one trace without gradients, on one thread (median of three, or a single trace if
it takes over a second). Bottom: how often the ray equation is evaluated, rejected steps included.
That count does not depend on the computer; where the two rows differ, the integrator's own work
or its access to the field matters. Compiled steps evaluate it as often as RK4 does, so they have
no curve of their own there. Adaptive steps are never longer than ``dz_max``, by default 1/50 of
the field, so loose tolerances give nearly the same trace.

The times leave out compiling, which is printed instead: a few seconds for the first trace, and
again for each new number of steps. PyTorch also keeps what it compiled on disk, so a later run
compiles faster. Here it starts with nothing on disk.

``integrator_memory.py`` compares the graphs that the same traces build for gradients. This script
builds none, and makes itself fail above ``MEMORY_LIMIT`` rather than fill the computer's memory.

Run (a minute or two): uv run python examples/other-examples/integrator_efficiency.py [output.png]
"""

import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
import torch

from em_ray_tracer import (
    FieldLens,
    IntegratorParams,
    ODESolver,
    OpticalSystem,
    Rays,
    RoundFieldLens,
)
from em_ray_tracer.solvers.ode import NonParaxialEquations

VOLTAGE = 1e4
SEMIANGLE = 5e-3
RTOL = (1e-4, 1e-6, 1e-8, 1e-10)
MEMORY_LIMIT = 1.5e9  # bytes, for each process
INK, INK_2, SURFACE = "#121720", "#4a5464", "#ffffff"


@dataclass
class Method:
    integrator: Callable[[float], IntegratorParams]  # from a step [m] or a tolerance
    knob: str  # what that number is
    colour: str
    marker: str


COMPILED = "RK4, compiled"
METHODS = {
    "RK4": Method(lambda dz: IntegratorParams.RK4(dz=dz), "dz", "#b9531f", "o"),
    COMPILED: Method(lambda dz: IntegratorParams.RK4(dz=dz, compile=True), "dz", "#8a2b4f", "D"),
    "Dormand-Prince, equal steps": Method(
        lambda dz: IntegratorParams.DormandPrince45(dz=dz), "dz", "#2264bd", "s"
    ),
    "Dormand-Prince, adaptive": Method(
        lambda rtol: IntegratorParams.DormandPrince45(adaptive=True, rtol=rtol),
        "rtol",
        "#1b9e77",
        "^",
    ),
}


class Scenario:
    """Rays from a point on the axis at z = 0 through one field, to the plane ``z_end``."""

    def __init__(
        self,
        lens,
        z_end: float,
        num_rays: int,
        dz: tuple[float, ...],
        learn: str,
        compiles: bool = True,
    ):
        self.lens, self.z_end = lens, z_end
        self.methods = [method for method in METHODS if compiles or method != COMPILED]
        self.dz = dz  # the equal steps to sweep [m], coarse to fine
        self.learn = learn  # the parameter integrator_memory.py takes gradients to
        self.system = OpticalSystem.from_components(lens)
        self.rays = Rays.from_disk(semiangle=SEMIANGLE, num_rays=num_rays, voltage=VOLTAGE)

    def settings(self, method: str) -> tuple[float, ...]:
        """The steps or tolerances to sweep ``method`` over, coarse to fine."""
        return self.dz if METHODS[method].knob == "dz" else RTOL


def loop_map(z: float) -> FieldLens:
    """A current loop (radius 8 mm, 60 mT at its centre), shifted by (0.2, -0.1) mm and tilted by
    40 mrad about x, as a 3D map at ``z``: its Biot-Savart sum over 128 elements."""
    radius, b_centre, tilt, step = 8e-3, 0.06, 0.04, 5e-4
    t = 2 * np.pi * np.arange(128) / 128
    c, s = np.cos(tilt), np.sin(tilt)
    points = radius * np.stack([np.cos(t), c * np.sin(t), s * np.sin(t)], -1) + (2e-4, -1e-4, 0)
    elements = radius * np.stack([-np.sin(t), c * np.cos(t), s * np.cos(t)], -1) * 2 * np.pi / 128
    x, along = step * np.arange(-8, 9), step * np.arange(-80, 81)
    grid = np.stack(np.meshgrid(x, x, along, indexing="ij"), -1)
    b = np.zeros_like(grid)
    for point, element in zip(points, elements):
        d = grid - point
        b += np.cross(element, d) / np.linalg.norm(d, axis=-1, keepdims=True) ** 3
    b *= 2 * radius * b_centre / (4 * np.pi)  # mu0 I = 2 R B(centre)
    return FieldLens.from_3D_samples(
        None, torch.as_tensor(b), (x[0], x[0], along[0]), (step, step, step), z=z, name="loop"
    )


# built when asked for, so that a process that needs one does not fit the spline of the map
SCENARIOS: dict[str, Callable[[], Scenario]] = {
    "round lens": lambda: Scenario(
        RoundFieldLens.glaser(B0=0.05, a=4e-3, z=50e-3),
        z_end=0.15,
        num_rays=200,
        dz=(1.6e-3, 8e-4, 4e-4, 2e-4, 1e-4),
        learn="field.B0",
    ),
    "narrow lens in a long field": lambda: Scenario(
        RoundFieldLens.glaser(B0=0.4, a=1e-3, z=60e-3, extent=40),
        z_end=0.12,
        num_rays=100,
        dz=(8e-4, 4e-4, 2e-4, 1e-4, 5e-5),
        learn="field.B0",
    ),
    "3D map": lambda: Scenario(
        loop_map(z=50e-3),
        z_end=0.1,
        num_rays=10,
        dz=(3.2e-3, 1.6e-3, 8e-4, 4e-4),
        learn="shift",  # a map has no strength to learn
        compiles=False,
    ),
}


def limit_memory() -> None:
    """Make this process, and each one it starts, fail to allocate more than ``MEMORY_LIMIT``.
    Only Linux enforces it."""
    try:
        import resource
    except ImportError:  # Windows
        return
    hard = resource.getrlimit(resource.RLIMIT_DATA)[1]
    resource.setrlimit(resource.RLIMIT_DATA, (int(MEMORY_LIMIT), hard))


class CountingEquations(NonParaxialEquations):
    """The non-paraxial equations, counting how often an integrator evaluates them."""

    def __init__(self, expansion_order: int = 3):
        super().__init__(expansion_order)
        self.calls = [0]  # a list, so that the copy the solver makes for each field shares it

    def __call__(self, *args, **kwargs):
        self.calls[0] += 1
        return super().__call__(*args, **kwargs)


def trace(scenario: Scenario, integrator) -> tuple[torch.Tensor, int, float]:
    """The rays' (x, y) at the end plane [m], the evaluations of the ray equation (0 if compiled,
    since a step is then one kernel), and the time [s] of one trace."""
    equations = CountingEquations()
    solver = ODESolver(equations, integrator)
    start = time.perf_counter()
    final = solver.trace(scenario.system, scenario.rays, z_end=scenario.z_end).final
    seconds = time.perf_counter() - start
    return torch.stack([final.x, final.y], dim=-1), equations.calls[0], seconds


def reference(scenario: Scenario) -> torch.Tensor:
    """The rays' (x, y) at the end plane [m], with RK4 at a fifth of the finest step."""
    with torch.no_grad():
        end = trace(scenario, IntegratorParams.RK4(dz=scenario.dz[-1] / 5))[0]
    if not end.isfinite().all():
        raise RuntimeError("a ray of the reference trace diverged")
    return end


def position_error(end: torch.Tensor, exact: torch.Tensor) -> float:
    """The accuracy of a trace as one number [m], from the (N, 2) positions of its rays at the
    end plane and those of the reference; nan if any ray diverged."""
    if not end.isfinite().all():
        return float("nan")  # whatever the measure below, a lost ray must show
    # TODO(human): the largest distance over the rays, or a measure that suits your use better
    return float((end.detach() - exact).norm(dim=-1).max())


@dataclass
class Run:
    setting: float
    error: float  # m
    evaluations: int
    seconds: float
    compiling: float  # s, on top of that in the first trace


@torch.no_grad()
def sweep(scenario: Scenario, method: str, exact: torch.Tensor) -> list[Run]:
    """One run without gradients per setting of ``method``, coarse to fine. The time is the median
    of three traces, or that of a single one if it takes over a second. Only the first of the
    three compiles, so the median leaves that out."""
    runs = []
    for setting in scenario.settings(method):
        integrator = METHODS[method].integrator(setting)
        end, evaluations, first = trace(scenario, integrator)
        seconds = first
        if first < 1 or method == COMPILED:
            seconds = np.median([first] + [trace(scenario, integrator)[2] for _ in range(2)])
        compiling = first - seconds if method == COMPILED else 0
        error = position_error(end, exact)
        runs.append(Run(setting, error, evaluations, float(seconds), compiling))
    return runs


def style() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.edgecolor": INK_2,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def curve(ax, method: str, runs: list[Run], value: str) -> None:
    """``value`` of the runs against their error, both on log axes, accurate to the right."""
    m = METHODS[method]
    ax.loglog(
        [r.error for r in runs],
        [getattr(r, value) for r in runs],
        color=m.colour,
        marker=m.marker,
        ms=5,
        lw=1.6,
        label=method,
    )


def figure(results: dict, output) -> None:
    style()
    fig, axes = plt.subplots(
        2, len(results), figsize=(12, 6.8), sharex="col", facecolor=SURFACE, squeeze=False
    )
    fig.subplots_adjust(hspace=0.1, wspace=0.28, top=0.86)
    for (name, by_method), (top, bottom) in zip(results.items(), axes.T):
        for method, runs in by_method.items():
            curve(top, method, runs, "seconds")
            if method != COMPILED:
                curve(bottom, method, runs, "evaluations")
        top.invert_xaxis()  # shared with the panel below
        top.set_title(name, fontsize=10)
        bottom.set_xlabel("largest position error [m]")
        for ax in (top, bottom):
            ax.grid(alpha=0.25, lw=0.6)
    axes[0, 0].set_ylabel("time of one trace [s]")
    axes[1, 0].set_ylabel("evaluations of the ray equation")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=len(labels), frameon=False)

    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight", facecolor=SURFACE)
        print(f"saved {output}")
    else:
        plt.show()


def measure() -> dict[str, dict[str, list[Run]]]:
    """Every method swept over every field, printed on the way."""
    results = {}
    for name, build in SCENARIOS.items():
        scenario = build()
        exact = reference(scenario)
        results[name] = {}
        print(f"\n{name}, {len(exact)} rays")
        for method in scenario.methods:
            results[name][method] = sweep(scenario, method, exact)
            for run in results[name][method]:
                lost = " (a ray diverged: not in the figure)" if np.isnan(run.error) else ""
                work = f"{run.evaluations:6d} evaluations"
                if method == COMPILED:
                    work = f"compiled in {run.compiling:.1f} s"
                print(
                    f"  {method:28s} {METHODS[method].knob:>4s} = {run.setting:.1e}: "
                    f"error {run.error:.1e} m, {work}, {run.seconds:.3f} s{lost}",
                    flush=True,
                )
    return results


def main(output=None):
    limit_memory()
    torch.set_num_threads(1)
    with TemporaryDirectory() as folder:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = folder  # without what earlier runs compiled
        results = measure()
    figure(results, output)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

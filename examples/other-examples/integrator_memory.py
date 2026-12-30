"""RK4 against Dormand-Prince 5(4): the graph and the memory that a gradient takes.

A backward pass needs the graph of the whole trace: a node for every tensor operation, and the
tensors those nodes saved. Dormand-Prince does more operations per step than RK4 but needs fewer
steps, so they are compared at the same accuracy, for the three fields and the rays of
``integrator_efficiency.py``. Each integrator gets the coarsest step or tolerance, on a fine
scale, that keeps the largest position error below each of the ``TARGETS``. The gradient is that
of the mean square radius of the spot at the end plane, to the strength of the lens or, for the 3D
map, to its shift. None of the integrators uses ``checkpoint``, which trades this memory for time.

A compiled RK4 step is one node of the graph, where an uncompiled one is hundreds. The results
agree to rounding, so compiled steps are run at the step found for RK4. Compiling is timed apart,
with nothing on disk from earlier runs: a process compiles once for each kind of field, number of
rays and number of steps.

An adaptive trace builds its graph as it finds its steps. The steps it rejects cost time, but they
are dropped from the graph and take no memory. No step is longer than ``dz_max``, by default 1/50
of the field. In the round lens and the 3D map that limit, not the tolerance, sets the steps at the
looser target, and the trace is more accurate than it had to be.

Top: the nodes of the graph, whose number does not depend on the rays.
Middle: how much the process grows over the forward and the backward pass. The dark part is the
tensors saved for backward, which grow in proportion to the rays. The light part is the rest,
mostly the nodes themselves at about 1 kB each: with few rays it is the larger one.
Bottom: the time of the trace with its graph (dark) and of the backward pass (light), on one
thread, the second time they run. The black line is the same trace without a graph.

Nodes, memory and time all grow in proportion to the steps in the graph. A graph that would take
more than ``LARGEST_GRAPH`` is not built: its bars are hatched, and scaled by the evaluations of
the ray equation from the gradient at the looser target.

Every gradient runs in a process of its own, one after the other, because a process reuses memory
that it freed before. Each fails above ``MEMORY_LIMIT`` rather than fill the computer's memory.
Compiling takes memory as well, which is left out: that is possible on Linux only.
Raise the number of rays or ``LARGEST_GRAPH`` with care.

Run (about four minutes): uv run python examples/other-examples/integrator_memory.py [output.png]
"""

import ctypes
import gc
import math
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import astuple, dataclass
from functools import cache
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import torch
from integrator_efficiency import (
    COMPILED,
    INK,
    METHODS,
    RTOL,
    SCENARIOS,
    SURFACE,
    Scenario,
    limit_memory,
    position_error,
    reference,
    style,
    trace,
)

TARGETS = (1e-8, 1e-10)  # m, loose to tight
LARGEST_GRAPH = 4.5e9  # bytes


@dataclass
class Cost:
    """What one gradient takes, next to the same trace without one."""

    nodes: int
    saved: int  # bytes of the tensors that the graph keeps for backward
    memory: int  # bytes by which the process grew
    plain: float  # s, the trace without a graph
    forward: float  # s, the trace with its graph
    backward: float  # s
    compiling: float  # s, on top of those in the first gradient

    def scaled(self, factor: float) -> "Cost":
        """The cost of a graph with ``factor`` times as many steps."""
        return Cost(*(factor * value for value in astuple(self)[:-1]), self.compiling)


@cache
@torch.no_grad()
def coarsest(
    scenario: Scenario, method: str, exact: torch.Tensor, target: float
) -> tuple[float, float, int]:
    """The coarsest setting of ``method`` whose error is below ``target``, that error [m], and the
    evaluations it takes. It is looked for in factors of 2 in the step, or 10 in the tolerance,
    and then between the last two of those, at quarters of that factor."""
    equal = METHODS[method].knob == "dz"
    start, factor = (4 * scenario.dz[0], 2**-0.25) if equal else (100 * RTOL[0], 10**-0.25)

    @cache
    def run(i: int) -> tuple[float, float, int]:
        setting = start * factor**i
        with warnings.catch_warnings():  # steps that are too coarse can throw rays far out
            warnings.simplefilter("ignore")
            end, evaluations, _ = trace(scenario, METHODS[method].integrator(setting))
        return setting, position_error(end, exact), evaluations

    for i in range(0, 48, 4):
        if run(i)[1] <= target:  # False if a ray diverged
            return next(run(j) for j in range(max(0, i - 3), i + 1) if run(j)[1] <= target)
    raise RuntimeError(f"{method} does not reach {target:.0e} m at {run(i)[0]:.1e}")


def loss(scenario: Scenario, integrator) -> torch.Tensor:
    """The mean square radius of the spot at the end plane [m^2], with its graph."""
    return trace(scenario, integrator)[0].square().sum(dim=-1).mean()


def graph_size(scenario: Scenario, integrator) -> tuple[int, int]:
    """The nodes of the loss's graph and the bytes of the tensors it saves for backward."""
    storages = {}

    def pack(tensor):
        # Count a storage once, however many nodes save it, and keep it so that its address is
        # not used again. The graph gets None instead of the tensor: a tensor that a hook hands
        # back refers to the graph it is in, which would then never be freed.
        storage = tensor.untyped_storage()
        storages[storage.data_ptr()] = storage

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda _: None):
        out = loss(scenario, integrator)
    nodes, stack = {}, [out.grad_fn]  # the nodes by number, in the order they were made
    while stack:
        node = stack.pop()
        if node._sequence_nr() not in nodes:
            nodes[node._sequence_nr()] = node
            stack.extend(child for child, _ in node.next_functions if child is not None)
    count = len(nodes)
    # Let go of them from the output back. A node that Python has seen frees its inputs by
    # recursion, which overflows the stack on a graph this deep unless they are still held.
    del node, out
    for number in sorted(nodes, reverse=True):
        del nodes[number]
    return count, sum(storage.nbytes() for storage in storages.values())


def peak_memory() -> int:
    """The most memory this process has held so far [bytes]."""
    status = Path("/proc/self/status")
    if status.exists():  # Linux, where getrusage also counts the process that started this one
        line = next(x for x in status.read_text().splitlines() if x.startswith("VmHWM"))
        return 1024 * int(line.split()[1])
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS


def forget_peak() -> None:
    """Give freed memory back, and let ``peak_memory`` start again from what is in use."""
    reset = Path("/proc/self/clear_refs")
    if reset.exists():  # Linux
        gc.collect()
        ctypes.CDLL(None).malloc_trim(0)
        reset.write_text("5")


def gradient(name: str, method: str, setting: float) -> Cost:
    """Trace one scenario without a graph, with one, and backward. Runs in its own process."""
    torch.set_num_threads(1)
    scenario, integrator = SCENARIOS[name](), METHODS[method].integrator(setting)
    plain = math.nan  # compiled steps would have to compile for it once more
    if method != COMPILED:
        with torch.no_grad():
            trace(scenario, integrator)  # fits the spline of a map and loads what torch needs
            plain = trace(scenario, integrator)[2]
    scenario.lens.learn(scenario.learn)

    def run() -> tuple[float, float]:
        start = time.perf_counter()
        out = loss(scenario, integrator)
        middle = time.perf_counter()
        out.backward()
        return middle - start, time.perf_counter() - middle

    before = peak_memory()
    with TemporaryDirectory() as folder:
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = folder  # without what earlier runs compiled
        first = run()
    if method == COMPILED:
        forget_peak()
        before = peak_memory()
    second = run()
    memory = peak_memory() - before
    compiling = sum(first) - sum(second) if method == COMPILED else 0.0
    # the graph is counted on one more, since the hooks take time and memory
    return Cost(*graph_size(scenario, integrator), memory, plain, *second, compiling)


def in_own_process(*args) -> Cost:
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(gradient, *args).result()


def bars(ax, y: float, colour: str, dark: float, total: float, form: str, built: bool) -> None:
    """One bar, labelled with its ``total`` in the format ``form``."""
    look = {"height": 0.7} if built else {"height": 0.7, "hatch": "////", "edgecolor": SURFACE}
    ax.barh(y, dark, color=colour, **look)
    if total > dark:  # an empty bar would keep the axis from leaving room for the label
        ax.barh(y, total - dark, left=dark, color=colour, alpha=0.35, **look)
    label = form.format(total) if built else "about " + form.format(float(f"{total:.2g}"))
    ax.text(total, y, f"  {label}", va="center", fontsize=8, color=INK)


def figure(costs: dict, output) -> None:
    """``costs[scenario][target][method]`` is a cost, and whether its graph was built."""
    style()
    fig, axes = plt.subplots(
        3, len(costs), figsize=(12, 12), sharey=True, facecolor=SURFACE, squeeze=False
    )
    fig.subplots_adjust(hspace=0.45, wspace=0.12, top=0.93)
    fig.suptitle("One gradient, at equal position error (hatched: scaled, not run)", fontsize=11)
    group = len(METHODS) + 1  # the bars of one target, with a gap above for its label
    rows = {(t, m): group * i + j for i, t in enumerate(TARGETS) for j, m in enumerate(METHODS)}
    for (name, by_target), (top, middle, bottom) in zip(costs.items(), axes.T):
        for (target, method), y in rows.items():
            if method not in by_target[target]:
                for ax in (top, middle, bottom):
                    where = {"transform": ax.get_yaxis_transform(), "va": "center"}
                    ax.text(0.02, y, "does not compile", fontsize=8, color=INK, **where)
                continue
            cost, built = by_target[target][method]
            colour, thousands = METHODS[method].colour, cost.nodes / 1e3
            bars(top, y, colour, thousands, thousands, "{:.3g}", built)
            grown = cost.memory / 1e6
            saved = min(cost.saved / 1e6, grown)
            bars(middle, y, colour, saved, grown, "{:.0f} MB", built)
            total = cost.forward + cost.backward
            once = f", after {cost.compiling:.0f} s to compile" if cost.compiling else ""
            bars(bottom, y, colour, cost.forward, total, "{:.2f} s" + once, built)
            bottom.plot([cost.plain] * 2, [y - 0.35, y + 0.35], color=INK, lw=1.4)
        top.set_title(name, fontsize=10)
        top.set_xlabel("nodes of the graph [thousands]")
        middle.set_xlabel("memory [MB]\ndark: saved tensors, light: the rest")
        bottom.set_xlabel("time [s]\ndark: trace, light: backward\nline: trace without a graph")
        for ax in (top, middle, bottom):
            ax.margins(x=0.45)  # room for the labels
            ax.locator_params(axis="x", nbins=5)
            for t, target in enumerate(TARGETS):
                where = (0.02, group * t - 0.75)
                ax.text(*where, f"error below {target:.0e} m", transform=ax.get_yaxis_transform())
    axes[0, 0].set_yticks(list(rows.values()), list(METHODS) * len(TARGETS))
    axes[0, 0].set_ylim(max(rows.values()) + 0.5, -1.1)

    if output:
        fig.savefig(output, dpi=150, bbox_inches="tight", facecolor=SURFACE)
        print(f"saved {output}")
    else:
        plt.show()


def main(output=None):
    limit_memory()
    torch.set_num_threads(1)
    costs = {}
    for name, build in SCENARIOS.items():
        scenario = build()
        exact = reference(scenario)
        costs[name] = {target: {} for target in TARGETS}
        print(f"\n{name}, {len(exact)} rays")
        for method in scenario.methods:
            cost, before = None, 0
            same = "RK4" if method == COMPILED else method
            for target in TARGETS:
                setting, error, evaluations = coarsest(scenario, same, exact, target)
                scaled = cost and cost.scaled(evaluations / before)
                built = scaled is None or not scaled.memory > LARGEST_GRAPH
                cost = in_own_process(name, method, setting) if built else scaled
                before = evaluations
                costs[name][target][method] = cost, built
                plain = f"trace {cost.plain:.2f} s"
                if method == COMPILED:
                    plain = f"compiled in {cost.compiling:.1f} s"
                print(
                    f"  below {target:.0e} m, {method:28s} {METHODS[method].knob:>4s} = "
                    f"{setting:.1e}: error {error:.1e} m, {evaluations:5d} evaluations, "
                    f"{cost.nodes:7.0f} nodes, {cost.memory / 1e6:4.0f} MB, of which "
                    f"{cost.saved / 1e6:4.0f} MB saved tensors "
                    f"({cost.saved / len(exact) / 1e3:.0f} MB per 1000 rays); "
                    f"{plain}, with graph {cost.forward:.2f} s, "
                    f"backward {cost.backward:.2f} s{'' if built else ' (scaled, not run)'}",
                    flush=True,
                )
    figure(costs, output)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

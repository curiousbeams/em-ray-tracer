"""RK4 against Dormand-Prince 5(4): the graph and the memory that a gradient takes.

A backward pass needs the graph of the whole trace: a node for every tensor operation, and the
tensors those nodes saved. Dormand-Prince does more operations per step than RK4 but needs fewer
steps, so the two are compared at the same accuracy, for the three fields and the rays of
``integrator_efficiency.py``. Each integrator gets the coarsest step or tolerance, on a fine
scale, that keeps the largest position error below ``TARGET``. The gradient is that of the mean
square radius of the spot at the end plane, to the strength of the lens or, for the 3D map, to
its shift. None of the integrators uses ``checkpoint``, which trades this memory for time.

An adaptive trace builds its graph as it finds its steps. The steps it rejects cost time, but they
are dropped from the graph and take no memory. No step is longer than ``dz_max``, by default 1/50
of the field, so in the round lens and the 3D map even a loose tolerance does better than
``TARGET``.

Top: the nodes of the graph, whose number does not depend on the rays.
Middle: how much the process grows over the forward and the backward pass. The dark part is the
tensors saved for backward, which grow in proportion to the rays. The light part is the rest,
mostly the nodes themselves at about 1 kB each: with few rays it is the larger one.
Bottom: the time of the trace with its graph (dark) and of the backward pass (light), on one
thread. The black line is the same trace without a graph.

Nodes and tensors both grow in proportion to the steps in the graph, so to other accuracies they
scale as the evaluations in ``integrator_efficiency.py``, apart from the rejected steps.

Every gradient runs in a process of its own, one after the other, because a process reuses memory
that it freed before. Each fails above ``MEMORY_LIMIT`` rather than fill the computer's memory.
Raise the number of rays or lower ``TARGET`` with care.

Run (a minute or two): uv run python examples/other-examples/integrator_memory.py [output.png]
"""

import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from integrator_efficiency import (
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

TARGET = 1e-8  # m


@dataclass
class Cost:
    """What one gradient takes, next to the same trace without one."""

    nodes: int
    saved: int  # bytes of the tensors that the graph keeps for backward
    memory: int  # bytes by which the process grew
    plain: float  # s, the trace without a graph
    forward: float  # s, the trace with its graph
    backward: float  # s


@torch.no_grad()
def coarsest(scenario: Scenario, method: str, exact: torch.Tensor) -> tuple[float, float]:
    """The first setting of ``method`` whose error is below ``TARGET``, and that error [m]: the
    step in factors of sqrt(2), or the tolerance in factors of sqrt(10)."""
    equal = METHODS[method].knob == "dz"
    start, factor = (4 * scenario.dz[0], 2**-0.5) if equal else (100 * RTOL[0], 10**-0.5)
    for i in range(20):
        setting = start * factor**i
        with warnings.catch_warnings():  # steps that are too coarse can throw rays far out
            warnings.simplefilter("ignore")
            end = trace(scenario, METHODS[method].integrator(setting))[0]
        error = position_error(end, exact)
        if error <= TARGET:  # False if a ray diverged
            return setting, error
    raise RuntimeError(f"{method} does not reach {TARGET:.0e} m at {setting:.1e}")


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


def gradient(name: str, method: str, setting: float) -> Cost:
    """Trace one scenario without a graph, with one, and backward. Runs in its own process."""
    torch.set_num_threads(1)
    scenario, integrator = SCENARIOS[name](), METHODS[method].integrator(setting)
    with torch.no_grad():
        trace(scenario, integrator)  # fits the spline of a map and loads what torch needs
        plain = trace(scenario, integrator)[2]
    scenario.lens.learn(scenario.learn)
    before = peak_memory()
    start = time.perf_counter()
    out = loss(scenario, integrator)
    middle = time.perf_counter()
    out.backward()
    end = time.perf_counter()
    memory = peak_memory() - before
    del out  # the graph is counted on a second one, since the hooks take time and memory
    return Cost(*graph_size(scenario, integrator), memory, plain, middle - start, end - middle)


def in_own_process(*args) -> Cost:
    with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as pool:
        return pool.submit(gradient, *args).result()


def bars(ax, y: int, colour: str, dark: float, total: float, label: str) -> None:
    ax.barh(y, dark, color=colour, height=0.62)
    if total > dark:  # an empty bar would keep the axis from leaving room for the label
        ax.barh(y, total - dark, left=dark, color=colour, alpha=0.35, height=0.62)
    ax.text(total, y, f"  {label}", va="center", fontsize=8.5, color=INK)


def figure(costs: dict[str, dict[str, Cost]], output) -> None:
    style()
    fig, axes = plt.subplots(
        3, len(costs), figsize=(12, 7.4), sharey=True, facecolor=SURFACE, squeeze=False
    )
    fig.subplots_adjust(hspace=0.62, wspace=0.12, top=0.9)
    fig.suptitle(f"One gradient, with a position error below {TARGET:.0e} m", fontsize=11)
    for (name, by_method), (top, middle, bottom) in zip(costs.items(), axes.T):
        for y, (method, cost) in enumerate(by_method.items()):
            colour = METHODS[method].colour
            bars(top, y, colour, cost.nodes, cost.nodes, f"{cost.nodes:,}")
            grown = cost.memory / 1e6
            bars(middle, y, colour, min(cost.saved / 1e6, grown), grown, f"{grown:.0f} MB")
            total = cost.forward + cost.backward
            bars(bottom, y, colour, cost.forward, total, f"{total:.2f} s")
            bottom.plot([cost.plain] * 2, [y - 0.31, y + 0.31], color=INK, lw=1.4)
        top.set_title(name, fontsize=10)
        top.set_xlabel("nodes of the graph")
        middle.set_xlabel("memory [MB]\ndark: saved tensors, light: the rest")
        bottom.set_xlabel("time [s]\ndark: trace, light: backward\nline: trace without a graph")
        for ax in (top, middle, bottom):
            ax.margins(x=0.28)  # room for the labels
            ax.locator_params(axis="x", nbins=5)
    axes[0, 0].set_yticks(range(len(METHODS)), [method.replace(", ", ",\n") for method in METHODS])
    axes[0, 0].set_ylim(len(METHODS) - 0.5, -0.5)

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
        costs[name] = {}
        print(f"\n{name}, {len(exact)} rays, error below {TARGET:.0e} m")
        for method in METHODS:
            setting, error = coarsest(scenario, method, exact)
            cost = costs[name][method] = in_own_process(name, method, setting)
            print(
                f"  {method:28s} {METHODS[method].knob:>4s} = {setting:.1e}: error {error:.1e} m, "
                f"{cost.nodes:7d} nodes, {cost.memory / 1e6:4.0f} MB, of which "
                f"{cost.saved / 1e6:4.0f} MB saved tensors "
                f"({cost.saved / len(exact) / 1e3:.0f} MB per 1000 rays); "
                f"trace {cost.plain:.2f} s, with graph {cost.forward:.2f} s, "
                f"backward {cost.backward:.2f} s",
                flush=True,
            )
    figure(costs, output)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)

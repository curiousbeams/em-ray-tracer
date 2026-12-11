"""Analytic axial fields: Glaser (magnetic) and Schiske (electrostatic).

Both profiles are a constant times f(z) = 1 / (a^2 + z^2), so every derivative the ray
equations need is a multiple of f^(n), which has an exact closed form. Split f into two simple
poles,

    f(z) = (1 / 2ia) [1 / (z - ia) - 1 / (z + ia)],

and differentiate each n times with d^n/dz^n (z - c)^-1 = (-1)^n n! (z - c)^-(n+1). The two
terms are complex conjugates, so f^(n)(z) = ((-1)^n n! / a) Im[(z - ia)^-(n+1)]. Writing
z - ia = rho exp(i psi):

    f^(n)(z) = (-1)^(n+1) n! sin((n+1) psi) / (a rho^(n+1)),
    rho = |z - ia|,  psi = arg(z - ia) = atan2(-a, z).

It is exact at every order and costs the same at every order, where finite differences at the
seventh derivative lose all their digits. The same formula is ``poleDerivative`` in the
em-widgets kit (kit/paraxial.js).

To cross-check it symbolically (sympy is not a dependency of the package):

    import sympy as sp
    z, a = sp.symbols("z a", positive=True)
    n = 7
    closed = (-1) ** (n + 1) * sp.factorial(n) * sp.sin((n + 1) * sp.atan2(-a, z)) / (
        a * sp.sqrt(z**2 + a**2) ** (n + 1)
    )
    error = closed - sp.diff(1 / (a**2 + z**2), z, n)
    points = (-2, sp.Rational(3, 10), 5)
    [sp.simplify(error.subs({z: zz, a: sp.Rational(3, 4)})) for zz in points]  # [0, 0, 0]

The tests check it against nested autograd instead (tests/test_fields.py).
"""

import inspect
import math
import statistics
import time
import warnings
from collections import defaultdict
from collections.abc import Callable
from typing import Literal

import torch
from torch import nn

from em_ray_tracer.fields.base import AxialField, MultipoleField
from em_ray_tracer.utilities.utils import as_parameter


def _timed(fn, z):
    """Run fn(z) and return (result, wall time in seconds), syncing CUDA if needed."""
    if z.is_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn(z)
    if z.is_cuda:
        torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def pole_derivative(n: int, z: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """The n-th derivative of 1 / (a^2 + z^2) at ``z`` (module docstring)."""
    z = torch.as_tensor(z, dtype=a.dtype, device=a.device)
    rho = torch.hypot(z, a)
    psi = torch.atan2(-a, z)
    return (-1) ** (n + 1) * math.factorial(n) * torch.sin((n + 1) * psi) / (a * rho ** (n + 1))


# region --- standard ---
class GlaserField(AxialField):
    """Glaser's bell-shaped field, B(z) = B0 / (1 + (z/a)^2).

    Not an exact coil geometry, but it reproduces a pole-piece lens well enough that
    analytical aberration theory is built on it, and its paraxial ray equation has a closed-form
    solution. With k^2 = eta^2 B0^2 a^2 / (4 phi_hat) and omega = sqrt(1 + k^2),
    substituting z = a cot(theta), r = u / sin(theta) gives u'' + omega^2 u = 0. Use this to
    test the paraxial solver.

    ``z`` is measured from the lens centre, the ``z`` of the component that holds the field.
    The field has no position of its own, so a learnable lens position can't disagree with it.

    Parameters
    ----------
    B0 : float
        Peak axial field [T].
    a : float
        Half-width at half-maximum [m].
    extent : float
        Integration half-span in units of ``a``; the field is 1% of its peak at 10a.
    """

    def __init__(self, B0: float, a: float, extent: float = 10.0):
        super().__init__()
        self.B0 = as_parameter(B0)
        self.a = as_parameter(a)
        self.extent = extent

    @property
    def half_extent(self) -> float:
        return float(self.extent * self.a)

    def derivative(self, n: int, z: torch.Tensor) -> dict:
        """The n-th derivative of B(z): B0 a^2 f^(n)(z)."""
        return {"magnetic": self.B0 * self.a**2 * pole_derivative(n, z, self.a)}


class SchiskeField(AxialField):
    """Schiske's model of an einzel lens, phi(z) = phi0 (1 - k^2 / (1 + (z/a)^2)).

    The electron decelerates through the middle electrode and re-accelerates, so there is no
    net change of energy. ``phi0`` is the beam's accelerating voltage, read from
    ``Rays.voltage`` at trace time; the field itself stores only the shape (k, a), and
    ``derivative`` returns the profile per volt of phi0.

    Parameters
    ----------
    k : float
        Strength, |k| < 1 (the potential dips to phi0 (1 - k^2)).
    a : float
        Half-width [m].
    extent : float
        Integration half-span in units of ``a``.
    """

    def __init__(self, k: float, a: float, voltage: float, extent: float = 10.0):
        super().__init__()
        if abs(k) >= 1:
            raise ValueError(
                f"|k| = {abs(k)} >= 1: the potential reaches zero on the axis and the electrons "
                "are reflected"
            )
        self.k = as_parameter(k)
        self.a = as_parameter(a)
        self.voltage = as_parameter(voltage)
        self.extent = extent

    @property
    def half_extent(self) -> float:
        return float(self.extent * self.a)

    def derivative(self, n: int, z: torch.Tensor) -> dict:
        """The n-th derivative of phi(z) / phi0: (n == 0) - k^2 a^2 f^(n)(z)."""
        dip = -(self.k**2) * self.a**2 * pole_derivative(n, z, self.a)
        return {"electrostatic": self.voltage * dip}


# endregion --- standard ---
# region --- arbitrary ---


class AxialAnalytical(AxialField):
    """On-axis profile given as a function of a single (0-d) z.

    ``axial`` maps a 0-d tensor z to a 0-d tensor (single field kind) or to a
    tensor of shape (K,) (one entry per name in ``fieldkind``, same order).
    It must be written with torch ops only (no .item(), no in-place ops).
    """

    def __init__(
        self,
        axial: Callable[..., torch.Tensor],
        fieldkind: Literal["electrostatic", "magnetic"] | tuple[str, ...],
        half_extent: float | Callable[..., float],
        params: dict[str, float] | None = None,
    ) -> None:
        super().__init__()
        self.axial = axial
        self.fieldkind = (fieldkind,) if isinstance(fieldkind, str) else tuple(fieldkind)
        self._half_extent = half_extent

        sig = inspect.signature(axial)
        names = list(sig.parameters)
        if not names:
            raise TypeError("axial must take z as its first argument")
        defaults = {
            n: p.default
            for n, p in list(sig.parameters.items())[1:]
            if p.default is not inspect.Parameter.empty
        }
        values = {**defaults, **(params or {})}

        has_var_kw = any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
        unknown = [n for n in values if n not in sig.parameters and not has_var_kw]
        if unknown:
            raise TypeError(f"axial has no keyword argument(s) {unknown}; has {names[1:]}")
        missing = [
            n
            for n, p in list(sig.parameters.items())[1:]
            if p.default is inspect.Parameter.empty
            and p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
            and n not in values
        ]
        if missing:
            raise TypeError(f"no value (or default) given for parameter(s) {missing}")
        for n in values:
            if hasattr(self, n) or not n.isidentifier():
                # ParameterDict keys live in their own namespace, but keep names sane
                pass

        self.params = nn.ParameterDict({n: as_parameter(v) for n, v in values.items()})

        # derivative chain over the *bound* function: parameters are read at call time, so
        # learn(), functional_call and load_state_dict all take effect without a rebuild
        self._dlist = [self._bound]
        self._dlist_rev = [self._bound]
        self.benchmark = False
        self.timings = {"fwd": defaultdict(list), "rev": defaultdict(list)}
        self._ncalls = 0

    def _bound(self, z: torch.Tensor) -> torch.Tensor:
        return self.axial(z, **{k: v for k, v in self.params.items()})

    def learn(self, *names: str):
        """Unfreeze parameters by their short name (``"B0"``), or full name (``"params.B0"``)."""
        return super().learn(*(n if n.startswith("params.") else f"params.{n}" for n in names))

    def _ensure_bench_state(self):
        # Better: move these three lines into __init__
        if not hasattr(self, "_dlist_rev"):
            self._dlist_rev = [self.dlist[0]]
            self.timings = {"fwd": defaultdict(list), "rev": defaultdict(list)}
            self._ncalls = 0

    def derivative(self, n: int, z: torch.Tensor) -> dict:
        """The n-th z-derivative of the axial profile at ``z`` (n = 0 is the profile)."""
        while len(self._dlist) <= n:
            self._dlist.append(torch.func.jacfwd(self._dlist[-1]))
        z_flat = z.reshape(-1)
        fwd = lambda x: torch.vmap(self._dlist[n])(x)

        if self.benchmark:
            while len(self._dlist_rev) <= n:
                self._dlist_rev.append(torch.func.jacrev(self._dlist_rev[-1]))
            rev = lambda x: torch.vmap(self._dlist_rev[n])(x)
            runners = {"fwd": fwd, "rev": rev}
            order = ("fwd", "rev") if self._ncalls % 2 == 0 else ("rev", "fwd")
            self._ncalls += 1
            results = {}
            for mode in order:
                results[mode], dt = _timed(runners[mode], z_flat)
                self.timings[mode][n].append(dt)
            if not torch.allclose(results["fwd"], results["rev"], rtol=1e-5, atol=1e-8):
                warnings.warn(
                    f"order {n}: fwd and rev results differ "
                    f"(max abs diff {(results['fwd'] - results['rev']).abs().max():.3e})"
                )
            out = results["fwd"]
        else:
            out = fwd(z_flat)

        val = out.reshape(*z.shape, -1)
        if val.shape[-1] != len(self.fieldkind):
            raise ValueError(
                f"axial returned {val.shape[-1]} component(s) but fieldkind has {len(self.fieldkind)}"
            )
        return {name: val[..., i] for i, name in enumerate(self.fieldkind)}

    def timing_stats(self, skip_first: int = 1, verbose: bool = True) -> dict:
        """Statistics of the recorded times per derivative order and mode.

        skip_first: discard this many initial calls per (order, mode); the first call
        includes vmap/tracing warm-up and would skew the mean.
        """
        self._ensure_bench_state()
        stats = {}
        for n in sorted(set(self.timings["fwd"]) | set(self.timings["rev"])):
            stats[n] = {}
            for mode in ("fwd", "rev"):
                t = self.timings[mode][n][skip_first:]
                if not t:
                    continue
                stats[n][mode] = {
                    "count": len(t),
                    "mean": statistics.fmean(t),
                    "std": statistics.stdev(t) if len(t) > 1 else float("nan"),
                    "median": statistics.median(t),
                    "min": min(t),
                    "max": max(t),
                }
            if "fwd" in stats[n] and "rev" in stats[n]:
                stats[n]["mean_ratio_rev_over_fwd"] = (
                    stats[n]["rev"]["mean"] / stats[n]["fwd"]["mean"]
                )

        if verbose:
            print(
                f"{'order':>5} {'mode':>4} {'n':>5} {'mean [ms]':>11} {'std [ms]':>10} "
                f"{'median [ms]':>12} {'min [ms]':>10} {'max [ms]':>10}"
            )
            for n, d in stats.items():
                for mode in ("fwd", "rev"):
                    if mode in d:
                        s = d[mode]
                        print(
                            f"{n:>5} {mode:>4} {s['count']:>5} {s['mean'] * 1e3:>11.4f} "
                            f"{s['std'] * 1e3:>10.4f} {s['median'] * 1e3:>12.4f} "
                            f"{s['min'] * 1e3:>10.4f} {s['max'] * 1e3:>10.4f}"
                        )
                if "mean_ratio_rev_over_fwd" in d:
                    print(f"{'':>5} rev/fwd mean ratio: {d['mean_ratio_rev_over_fwd']:.2f}x")
        return stats

    @property
    def half_extent(self) -> float:
        h = self._half_extent
        if callable(h):
            h = h(**{k: v.detach() for k, v in self.params.items()})
        return float(h)


class MultipoleAnalytical(MultipoleField):
    """Multipole strengths as functions of a single (0-d) z.

    ``multipole[m]`` is either one callable (normal component a_m only) or a pair of callable's
    ``(a_m, b_m)`` (normal, skew). Each callable maps a 0-d z to a 0-d tensor
    (single field kind) or a (K,) tensor, one entry per name in ``fieldkind``.
    Torch ops only (no .item(), no in-place ops).

    Each strength is that of the scalar potential: the coefficient of r^m cos(m theta) (a_m) or
    r^m sin(m theta) (b_m) near the axis, and for m = 0 the axial potential itself (phi_e, or
    phi_b with B_z = phi_b'). E = -grad(phi_e) and B = +grad(phi_b), as in ``MultipoleField``.
    """

    def __init__(
        self,
        multipole: dict[int, Callable[[torch.Tensor], torch.Tensor]],
        fieldkind: Literal["electrostatic"] | Literal["magnetic"] | tuple[str, ...],
        half_extent: float,
    ) -> None:
        super().__init__()
        self.fieldkind = (fieldkind,) if isinstance(fieldkind, str) else tuple(fieldkind)
        self._half_extent = half_extent
        # derivative chains per (m, component): index n holds the n-th z-derivative
        self.dlist = {}
        for m, prof in multipole.items():
            a, b = prof if isinstance(prof, (tuple, list)) else (prof, None)
            self.dlist[(m, 0)] = [a]
            if b is not None:
                self.dlist[(m, 1)] = [b]
        self._harmonics = tuple(sorted({m for m, _ in self.dlist}))

    def _deriv_fn(self, m: int, comp: int, n: int):
        chain = self.dlist[(m, comp)]
        while len(chain) <= n:  # was len(self.dlist): never grew
            chain.append(torch.func.jacfwd(chain[-1]))
        return chain[n]

    def derivative(self, m: int, n: int, z: torch.Tensor) -> dict:
        """{kind: (a, b)}: n-th z-derivative of harmonic m at z, shapes z.shape.
        b is zeros where no skew profile was given or m is absent."""
        out = {name: [torch.zeros_like(z), torch.zeros_like(z)] for name in self.fieldkind}
        for comp in (0, 1):
            if (m, comp) not in self.dlist:
                continue
            fn = self._deriv_fn(m, comp, n)
            val = torch.vmap(fn)(z.reshape(-1)).reshape(*z.shape, -1)
            if val.shape[-1] != len(self.fieldkind):
                raise ValueError(
                    f"profile m={m} returned {val.shape[-1]} component(s), "
                    f"fieldkind has {len(self.fieldkind)}"
                )
            for i, name in enumerate(self.fieldkind):
                out[name][comp] = val[..., i]
        return {name: tuple(v) for name, v in out.items()}

    @property
    def harmonics(self) -> tuple[int, ...]:
        return self._harmonics

    @property
    def half_extent(self) -> float:
        return self._half_extent

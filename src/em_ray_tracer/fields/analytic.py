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
from collections.abc import Callable
from typing import Any, Literal, Self

import torch
from torch import nn

from em_ray_tracer.fields.base import AxialField, MultipoleField
from em_ray_tracer.utilities.utils import (
    as_parameter,
    function_from_name,
    function_name,
    plain,
)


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

    config_fields = ("B0", "a", "extent")
    estimates_error = True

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

    def convergence_radius(self, z: torch.Tensor) -> torch.Tensor:
        """|z - ia|: the poles of 1 / (a^2 + z^2) are at z = +-ia."""
        a = self.a.detach()
        return torch.hypot(torch.as_tensor(z, dtype=a.dtype, device=a.device), a)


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

    config_fields = ("k", "a", "voltage", "extent")
    estimates_error = True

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

    def convergence_radius(self, z: torch.Tensor) -> torch.Tensor:
        """|z - ia|: the poles of 1 / (a^2 + z^2) are at z = +-ia."""
        a = self.a.detach()
        return torch.hypot(torch.as_tensor(z, dtype=a.dtype, device=a.device), a)


# endregion --- standard ---
# region --- arbitrary ---


class AxialAnalytical(AxialField):
    """On-axis profile given as a function of a single (0-d) z.

    ``axial`` maps a 0-d tensor z to a 0-d tensor (single field kind) or to a
    tensor of shape (K,) (one entry per name in ``fieldkind``, same order).
    It must be written with torch ops only (no .item(), no in-place ops).

    The keyword arguments of ``axial`` after z become parameters of the field, frozen like
    every other parameter: their defaults, overridden by ``params``. They are read at call time,
    so ``learn``, ``load_state_dict`` and ``torch.func.functional_call`` take effect without a
    rebuild. A lens that holds the field names them ``"field.params.<name>"``::

        def glaser(z, B0=0.1, a=4e-3):
            return B0 * (1 + (z / a) ** 2) ** -1  # faster than B0 / (...), see below

        lens = RoundFieldLens.from_axial_analytical(glaser, "magnetic", z=0.0, half_extent=0.04)
        lens.learn("field.params.B0")  # or lens.field.learn("B0")

    ``half_extent`` is a length [m] or a function of the parameters, called with all of them as
    keywords (e.g. ``lambda a, **_: 10 * a``).

    A config refers to ``axial`` (and a callable ``half_extent``) by name, ``"module:function"``,
    so only functions defined at the top level of a module can be saved. Loading the config
    imports that module: load only configs you trust.

    The derivatives nest autograd, which holds every intermediate of the profile at every z of a
    trace at once. For a profile that sums many terms, such as the axial potential of a
    ring-charge boundary-element solution, use ``fields.rings``, whose derivatives are closed-form.

    The error estimate of the non-paraxial solver (``field_tolerance`` of
    ``ODESolver.nonparaxial``, off by default) needs two more derivatives than the trace. Each
    takes up to four times as long as the one before it, so at a high expansion order the
    estimate can take longer than the trace.

    How ``axial`` is written matters for that. Write a parameter over a function of z as a
    product with a power, ``p0 * (...) ** -1``, not as the division ``p0 / (...)``: autograd's
    rule for a division makes each derivative take about four times as long as the one before
    it, against twice for the power, with the same values to rounding. For an electrostatic bell
    at order 5 the estimate then added 30% to the time of a trace instead of 206% (1000 rays, 400
    RK4 steps).
    """

    estimates_error = True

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

        signature = list(inspect.signature(axial).parameters.values())
        if not signature:
            raise TypeError("axial must take z as its first argument")
        keywords = signature[1:]
        values = {p.name: p.default for p in keywords if p.default is not p.empty}
        values.update(params or {})

        takes_any = any(p.kind is p.VAR_KEYWORD for p in keywords)
        unknown = [n for n in values if n not in {p.name for p in keywords} and not takes_any]
        if unknown:
            raise TypeError(
                f"axial has no keyword argument(s) {unknown}; has {[p.name for p in keywords]}"
            )
        missing = [
            p.name
            for p in keywords
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY) and p.name not in values
        ]
        if missing:
            raise TypeError(f"no value (or default) given for parameter(s) {missing}")

        self.params = nn.ParameterDict({n: as_parameter(v) for n, v in values.items()})
        # the derivative chain nests jacrev over the bound function, which reads the parameters
        # at call time
        self._dlist = [self._bound]

    def config(self) -> dict[str, Any]:
        h = self._half_extent
        return {
            "type": type(self).__name__,
            "axial": function_name(self.axial),
            "fieldkind": list(self.fieldkind),
            "half_extent": function_name(h) if callable(h) else plain(h),
            "params": {name: plain(value) for name, value in self.params.items()},
        }

    @classmethod
    def _from_config(cls, config: dict[str, Any]) -> Self:
        h = config["half_extent"]
        functions = {
            "axial": function_from_name(config["axial"]),
            "half_extent": function_from_name(h) if isinstance(h, str) else h,
        }
        return cls(**config | functions)

    def _bound(self, z: torch.Tensor) -> torch.Tensor:
        return self.axial(z, **dict(self.params.items()))

    def _parameter(self, name: str) -> nn.Parameter:
        key = name.removeprefix("params.")
        if key not in self.params:
            raise KeyError(f"no parameter {name!r}; has {list(self.params)}")
        return self.params[key]

    def learn(self, *names: str) -> Self:
        """Unfreeze parameters by name (``"B0"`` or ``"params.B0"``)."""
        for name in names:
            self._parameter(name).requires_grad_(True)
        return self

    def freeze(self, *names: str) -> Self:
        """Freeze the named parameters, or all of them if none are named."""
        for name in names or list(self.params):
            self._parameter(name).requires_grad_(False)
        return self

    def derivative(self, n: int, z: torch.Tensor) -> dict:
        """The n-th z-derivative of the axial profile at ``z`` (n = 0 is the profile)."""
        while len(self._dlist) <= n:
            self._dlist.append(torch.func.jacrev(self._dlist[-1]))
        val = torch.vmap(self._dlist[n])(z.reshape(-1)).reshape(*z.shape, -1)
        if val.shape[-1] != len(self.fieldkind):
            raise ValueError(
                f"axial returned {val.shape[-1]} component(s) but fieldkind has {len(self.fieldkind)}"
            )
        return {name: val[..., i] for i, name in enumerate(self.fieldkind)}

    @property
    def half_extent(self) -> float:
        """Half-width [m] beyond which the field is negligible; sets the integration span."""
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

    A config refers to the callables by name, as for :class:`AxialAnalytical`.
    """

    estimates_error = True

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

    def config(self) -> dict[str, Any]:
        profiles: dict[int, list[str]] = {}
        for m, comp in sorted(self.dlist):  # the normal one first
            profiles.setdefault(m, []).append(function_name(self.dlist[(m, comp)][0]))
        return {
            "type": type(self).__name__,
            "multipole": profiles,
            "fieldkind": list(self.fieldkind),
            "half_extent": plain(self._half_extent),
        }

    @classmethod
    def _from_config(cls, config: dict[str, Any]) -> Self:
        multipole = {}
        for m, names in config["multipole"].items():
            profiles = [function_from_name(name) for name in names]
            # JSON turns the harmonics into strings
            multipole[int(m)] = profiles[0] if len(profiles) == 1 else tuple(profiles)
        return cls(**config | {"multipole": multipole})

    def _deriv_fn(self, m: int, comp: int, n: int):
        chain = self.dlist[(m, comp)]
        while len(chain) <= n:  # was len(self.dlist): never grew
            chain.append(torch.func.jacrev(chain[-1]))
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

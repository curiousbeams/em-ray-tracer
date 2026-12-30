"""Fields of rings of charge, with closed-form derivatives at every order.

A boundary-element solution of a round lens puts its charge on rings: ring i, of radius a_i at
z_i. Near the axis, a ring whose charge varies around it as cos(m theta') adds to the potential
a harmonic r^m cos(m theta) whose strength is a multiple of R_i^-(2m+1), with
R_i = sqrt(a_i^2 + (z - z_i)^2). The axial potential of the solution (m = 0), its z-derivative
(the field B = -mu0 psi' of an ideal-iron lens solved for the scalar potential psi), and the
harmonics of an electrode moved off the axis are all sums of such terms and their
z-derivatives:

    f(z) = sum_i w_i d^k/dz^k R_i^-p.

Every derivative the ray equations need follows from one recursion. With u = z - z_i, the term
g = R^-p satisfies (a^2 + u^2) g' = -p u g; differentiating that n times gives

    R^2 g^(n+1) = -[(2n + p) u g^(n) + n (n + p - 1) g^(n-1)],

which is the recursion of the Gegenbauer polynomials: g^(n) = (-1)^n n! C_n^(p/2)(u/R) / R^(p+n),
and for p = 1 the Legendre form d^n/dz^n (1/R) = (-1)^n n! P_n(u/R) / R^(n+1). It is exact and
costs n passes over the rings, where autograd through the sum holds every intermediate of every
nested derivative at every z at once.

The off-axis expansion of such a sum converges within the distance to the nearest ring: R_i^-p
is singular at z = z_i +- i a_i, so at z the series in r converges for
r < min_i |z - z_i - i a_i|, which is a_i next to ring i (``convergence_radius``).

The sums are evaluated a block of z at a time (``CHUNK`` ring-points per block), so the memory
does not grow with the number of z points. A gradient with respect to z, as for a learnable lens
position, goes through the recursion, and then holds it for every z; a gradient with respect to
the scale (the excitation) holds only the sums.

``fields.bem.RoundBEM`` solves round electrodes for their rings, and
``examples/use-showcase/bem_einzel_lens.py`` traces an einzel lens with them.
"""

from collections.abc import Sequence
from typing import Any, Literal, Self

import torch
from torch import nn

from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.fields.base import AxialField, MultipoleField
from em_ray_tracer.utilities.utils import as_parameter, plain

#: Ring-points (z points times rings) evaluated at once: 2^21 float64 are 16 MB per array.
CHUNK = 2**21


class Rings(nn.Module):
    """A sum over rings, f(z) = sum_i w_i d^k/dz^k R_i^-p, R_i = sqrt(a_i^2 + (z - z_i)^2).

    Parameters
    ----------
    radius, z : array-like, shape (N,)
        The rings' radii a_i and positions z_i [m].
    weight : array-like, shape (N,) or (N, E)
        The weight w_i of each ring. With a second axis, E sums are kept apart, one per
        electrode, say, so a field can scale each by its own voltage (``RingAxialField``).
    power : int
        p: 1 for the axial potential of a ring (m = 0), 2m + 1 for harmonic m.
    derivative : int
        k: 1 for the field B = -mu0 psi' of a scalar potential psi, 2 for the dipole of a
        rigidly shifted charge (half its second derivative).
    """

    def __init__(self, radius, z, weight, *, power: int = 1, derivative: int = 0) -> None:
        super().__init__()
        dtype = get_default_dtype()
        radius = torch.as_tensor(radius, dtype=dtype).reshape(-1)
        z = torch.as_tensor(z, dtype=dtype).reshape(-1)
        weight = torch.as_tensor(weight, dtype=dtype)
        weight = weight.reshape(-1, 1) if weight.dim() <= 1 else weight
        if not radius.shape == z.shape == weight.shape[:1]:
            raise ValueError(
                f"radius {tuple(radius.shape)}, z {tuple(z.shape)} and weight "
                f"{tuple(weight.shape)} must have one entry per ring"
            )
        if power < 1 or derivative < 0:
            raise ValueError(f"power must be >= 1 and derivative >= 0, got {power}, {derivative}")
        # geometry, not parameters: in the config, but not in state_dict
        self.register_buffer("radius", radius, persistent=False)
        self.register_buffer("z", z, persistent=False)
        self.register_buffer("weight", weight, persistent=False)
        self.power = int(power)
        self.order = int(derivative)
        # lengths in units of the mean radius inside the recursion, so that R^-(p+n) stays near
        # 1 in float32 too; the factor is put back on the sum
        self._length = float(radius.abs().mean()) or 1.0

    @property
    def electrodes(self) -> int:
        """E, the number of sums kept apart (the weight's second axis, 1 if it has none)."""
        return self.weight.shape[1]

    def config(self) -> dict[str, Any]:
        return {
            "radius": plain(self.radius),
            "z": plain(self.z),
            "weight": plain(self.weight),
            "power": self.power,
            "derivative": self.order,
        }

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        return cls(**config)

    def derivative(self, n: int, z: torch.Tensor) -> torch.Tensor:
        """The n-th z-derivative of the sum at ``z``, per electrode: shape (*z.shape, E)."""
        flat = torch.as_tensor(z, dtype=self.radius.dtype, device=self.radius.device).reshape(-1)
        order, p, length = n + self.order, self.power, self._length
        a2, z0 = (self.radius / length) ** 2, self.z / length
        step = max(1, CHUNK // max(1, self.radius.numel()))
        blocks = []
        for at in (flat / length).split(step):
            u = at[:, None] - z0  # (block, N)
            inv = 1 / (a2 + u**2)  # R^-2
            previous, g = None, inv ** (p / 2)  # R^-p
            for j in range(order):
                ahead = (2 * j + p) * u * g
                if j:
                    ahead = ahead + j * (j + p - 1) * previous
                previous, g = g, -ahead * inv
            blocks.append(g @ self.weight)
        out = torch.cat(blocks) if blocks else flat.new_zeros(0, self.electrodes)
        out = out * length ** -(p + order)
        return out.reshape(*torch.as_tensor(z).shape, self.electrodes)

    def distance(self, z: torch.Tensor) -> torch.Tensor:
        """min_i |z - z_i - i a_i| over the rings with a weight, the distance from the point z on
        the axis to the nearest ring [m]; inf if no ring has a weight. Shape z.shape."""
        z = torch.as_tensor(z, dtype=self.radius.dtype, device=self.radius.device).detach()
        charged = self.weight.abs().amax(-1) > 0
        radius, z0 = self.radius[charged], self.z[charged]
        flat = z.reshape(-1)
        if not radius.numel():
            return torch.full_like(z, torch.inf)
        step = max(1, CHUNK // radius.numel())
        out = [torch.hypot(at[:, None] - z0, radius).amin(-1) for at in flat.split(step)]
        return (torch.cat(out) if out else flat).reshape(z.shape)


def _nearest(terms: "Sequence[Rings]", z: torch.Tensor) -> torch.Tensor:
    """The distance to the nearest ring of any of the terms."""
    return torch.stack([term.distance(z) for term in terms]).amin(0)


def _terms(rings: "Rings | Sequence[Rings]") -> nn.ModuleList:
    terms = nn.ModuleList([rings] if isinstance(rings, Rings) else list(rings))
    if not terms:
        raise ValueError("a profile needs at least one Rings term")
    if len({t.electrodes for t in terms}) > 1:
        raise ValueError("the terms of a profile must keep the same number of sums apart")
    return terms


def _profile(terms: nn.ModuleList, scale: torch.Tensor, n: int, z: torch.Tensor) -> torch.Tensor:
    """sum over terms of their n-th derivative, each sum times its scale."""
    total = sum(term.derivative(n, z) for term in terms)  # (*z.shape, E)
    return (total * scale).sum(-1)


class RingAxialField(AxialField):
    """The axial profile of a round lens as a sum over rings (``Rings``), times ``scale``.

    ``scale`` is a parameter, ``"field.scale"`` in the lens that holds the field, so the
    excitation can be learned like any other: one voltage for the whole sum, or one per electrode
    if the rings keep E sums apart (``Rings`` with a 2-D weight), shape (E,). The ring-charge
    solution of a lens with unit voltage gives

        RingAxialField(Rings(a, z, c), "electrostatic", half_extent=0.03, scale=V)

    for the potential phi(0, z) at voltage V, and an ideal-iron lens solved for the magnetic
    scalar potential per ampere-turn gives the field B(z) with
    ``Rings(a, z, c, derivative=1)`` and ``scale = -mu0 NI``.

    ``z`` is measured from the lens centre, as for the other analytic fields.
    """

    estimates_error = True

    def __init__(
        self,
        rings: Rings | Sequence[Rings],
        fieldkind: Literal["electrostatic", "magnetic"],
        half_extent: float,
        scale: float | Sequence[float] = 1.0,
    ) -> None:
        super().__init__()
        if fieldkind not in ("electrostatic", "magnetic"):
            raise ValueError(f"fieldkind is 'electrostatic' or 'magnetic', got {fieldkind!r}")
        self.rings = _terms(rings)
        self.kind = fieldkind
        self.fieldkind = (fieldkind,)
        self._half_extent = float(half_extent)
        self.scale = as_parameter(scale)
        if self.scale.dim() > 1 or self.scale.numel() not in (1, self.rings[0].electrodes):
            raise ValueError(
                f"scale is one number or one per electrode ({self.rings[0].electrodes}), "
                f"got shape {tuple(self.scale.shape)}"
            )

    @property
    def half_extent(self) -> float:
        return self._half_extent

    def derivative(self, n: int, z: torch.Tensor) -> dict:
        """The n-th z-derivative of the profile at ``z`` (n = 0 is the profile)."""
        return {self.kind: _profile(self.rings, self.scale, n, z)}

    def convergence_radius(self, z: torch.Tensor) -> torch.Tensor:
        """The distance to the nearest ring, min_i |z - z_i - i a_i|."""
        return _nearest(self.rings, z)

    def config(self) -> dict[str, Any]:
        return {
            "type": type(self).__name__,
            "rings": [term.config() for term in self.rings],
            "fieldkind": self.kind,
            "half_extent": self._half_extent,
            "scale": plain(self.scale),
        }

    @classmethod
    def _from_config(cls, config: dict[str, Any]) -> Self:
        rings = [Rings.from_config(term) for term in config["rings"]]
        return cls(**config | {"rings": rings})


class RingMultipoleField(MultipoleField):
    """Multipole strengths as sums over rings (``Rings``), all times one ``scale``.

    ``harmonics[m]`` is the normal strength a_m, given as ``Rings`` or a list of them, or a pair
    ``(a_m, b_m)`` of such, normal and skew, ``None`` for an absent one. The strengths are those of
    the scalar potential, as in ``MultipoleField``. For an electrode moved sideways, the dipole
    a_1 per unit shift is half the second derivative of the moved charge's axial potential
    (``Rings(..., derivative=2)`` with half its weights) plus the m = 1 correction charges
    (``Rings(..., power=3)``); scale its weights by the shift.

    ``scale`` is the parameter ``"field.scale"``, one number or one per electrode, as for
    ``RingAxialField``.
    """

    estimates_error = True

    def __init__(
        self,
        harmonics: dict[int, Any],
        fieldkind: Literal["electrostatic", "magnetic"],
        half_extent: float,
        scale: float | Sequence[float] = 1.0,
    ) -> None:
        super().__init__()
        if fieldkind not in ("electrostatic", "magnetic"):
            raise ValueError(f"fieldkind is 'electrostatic' or 'magnetic', got {fieldkind!r}")
        self.kind = fieldkind
        self.fieldkind = (fieldkind,)
        self._half_extent = float(half_extent)
        self.profiles = nn.ModuleDict()
        for m, given in harmonics.items():
            if isinstance(given, tuple) and len(given) != 2:
                raise ValueError(
                    f"harmonic {m}: a tuple is (normal, skew), got {len(given)} parts"
                )
            normal, skew = given if isinstance(given, tuple) else (given, None)
            for comp, part in ((0, normal), (1, skew)):
                if part is not None:
                    self.profiles[f"{int(m)}_{comp}"] = _terms(part)
        if not self.profiles:
            raise ValueError("no harmonic was given")
        if len({p[0].electrodes for p in self.profiles.values()}) > 1:
            raise ValueError("every harmonic must keep the same number of sums apart")
        self._harmonics = tuple(sorted({int(key.split("_")[0]) for key in self.profiles}))
        self.scale = as_parameter(scale)
        electrodes = next(iter(self.profiles.values()))[0].electrodes
        if self.scale.dim() > 1 or self.scale.numel() not in (1, electrodes):
            raise ValueError(
                f"scale is one number or one per electrode ({electrodes}), "
                f"got shape {tuple(self.scale.shape)}"
            )

    @property
    def half_extent(self) -> float:
        return self._half_extent

    @property
    def harmonics(self) -> tuple[int, ...]:
        return self._harmonics

    def derivative(self, m: int, n: int, z: torch.Tensor) -> dict:
        """{kind: (a, b)}: the n-th z-derivative of harmonic m at z, each shaped like z; zeros
        for a component that was not given."""
        z = torch.as_tensor(z, dtype=self.scale.dtype, device=self.scale.device)
        parts = []
        for comp in (0, 1):
            terms = self.profiles[f"{m}_{comp}"] if f"{m}_{comp}" in self.profiles else None
            parts.append(
                torch.zeros_like(z) if terms is None else _profile(terms, self.scale, n, z)
            )
        return {self.kind: tuple(parts)}

    def convergence_radius(self, z: torch.Tensor) -> torch.Tensor:
        """The distance to the nearest ring of any harmonic, min_i |z - z_i - i a_i|."""
        return _nearest([term for terms in self.profiles.values() for term in terms], z)

    def config(self) -> dict[str, Any]:
        harmonics: dict[int, list] = {}
        for m in self._harmonics:
            harmonics[m] = [
                [term.config() for term in self.profiles[f"{m}_{comp}"]]
                if f"{m}_{comp}" in self.profiles
                else None
                for comp in (0, 1)
            ]
        return {
            "type": type(self).__name__,
            "harmonics": harmonics,
            "fieldkind": self.kind,
            "half_extent": self._half_extent,
            "scale": plain(self.scale),
        }

    @classmethod
    def _from_config(cls, config: dict[str, Any]) -> Self:
        harmonics = {}
        for m, pair in config["harmonics"].items():  # JSON turns the harmonics into strings
            harmonics[int(m)] = tuple(
                None if part is None else [Rings.from_config(term) for term in part]
                for part in pair
            )
        return cls(**config | {"harmonics": harmonics})

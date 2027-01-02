"""Field interfaces: axial profiles of round lenses, and full 3D fields."""

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, ClassVar, Literal, Self

import torch
from torch import nn

from em_ray_tracer.utilities.utils import plain

"""It was decided to use specify the actual fields by FieldKind while
the type of field composition is defined by the ComponentFieldKind"""
FieldKind = Literal["magnetic", "electrostatic"]


class Field(nn.Module, ABC):
    """What every field has, whatever its kind: the range it covers along its own z, which sets
    the integration span and where a component's taper lies.

    A field defines ``z_range``. One that is symmetric about its own z = 0, as most analytic
    profiles are, can define ``half_extent`` instead, and its range is +-``half_extent``.

    To be saved with the lens that holds it, a field lists its constructor's arguments in
    ``config_fields``, or overrides :meth:`config` and :meth:`_from_config`."""

    #: Names of the constructor arguments that ``config()`` records; None if it can't be saved.
    config_fields: ClassVar[tuple[str, ...] | None] = None
    _registry: ClassVar[dict[str, type["Field"]]] = {}

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        Field._registry[cls.__name__] = cls

    def config(self) -> dict[str, Any]:
        """A plain-dict description that :meth:`from_config` can rebuild."""
        if self.config_fields is None:
            raise NotImplementedError(
                f"{type(self).__name__} can't be saved: it has no config_fields"
            )
        fields = {name: plain(getattr(self, name)) for name in self.config_fields}
        return {"type": type(self).__name__} | fields

    @staticmethod
    def from_config(config: dict[str, Any]) -> "Field":
        config = dict(config)
        kind = config.pop("type")
        if kind not in Field._registry:
            raise ValueError(f"Unknown field type {kind!r}")
        return Field._registry[kind]._from_config(config)

    @classmethod
    def _from_config(cls, config: dict[str, Any]) -> Self:
        """Build this class from its :meth:`config` without the ``type``: by default the
        constructor's arguments."""
        return cls(**config)

    @property
    def z_range(self) -> tuple[float, float]:
        """Where the field starts and ends [m], in its own z; negligible beyond."""
        half = self.half_extent
        return -half, half

    @property
    def z_centre(self) -> float:
        """The middle of the field [m], in its own z: the taper at each end is a fraction of the
        distance from here to that end. By default the middle of ``z_range``."""
        lo, hi = self.z_range
        return (lo + hi) / 2

    #: Whether the non-paraxial solver can estimate the error of the field's off-axis expansion at
    #: the rays (``LaplaceExpansion.first_omitted``), with ``field_tolerance`` set. That takes two
    #: z-derivatives more than the trace, so only profiles with trustworthy high derivatives say
    #: yes, or those with ``refits`` to judge theirs by, as ``SampledAxialField`` has.
    estimates_error: ClassVar[bool] = False

    def convergence_radius(self, z: torch.Tensor) -> torch.Tensor | None:
        """How far from the axis, at ``z`` in the field's own frame, the off-axis (Laplace)
        expansion of its axial profiles converges [m]: the distance from z to the profile's
        nearest singularity in the complex z plane. None where it is not known, which is the
        default; the solvers warn when rays go beyond a known one."""
        return None

    @property
    def half_extent(self) -> float:
        """Half-width [m] of a field that is symmetric about its own z = 0. Only a way to give
        ``z_range``: read that one, which every field has."""
        raise NotImplementedError(
            f"{type(self).__name__} must define z_range, or half_extent if it is symmetric "
            "about its own z = 0"
        )


class AxialField(Field):
    """The on-axis profile of a rotationally symmetric lens: B_z(0, 0, z) [T] for a magnetic
    lens, or the potential phi(0, 0, z) [V] for an electrostatic one.

    The paraxial ray equation needs the profile and its first two derivatives. The
    non-paraxial expansion of order N (see ``fields.laplace_axial``) needs derivatives
    up to N for magnetic and N+1 for electrostatic,
    which is why the interface is ``derivative(n, z)`` rather than the profile alone.
    Profile parameters (B0, a, ...) are ``nn.Parameter`` so they can be optimized.
    """

    @abstractmethod
    def derivative(self, n: int, z: torch.Tensor) -> dict:
        """The n-th z-derivative of the axial profile at ``z`` (n = 0 is the profile)."""

    def derivatives(self, orders: Iterable[int], z: torch.Tensor) -> dict[int, dict]:
        """``derivative`` for several n at once, ``{n: derivative(n, z)}``."""
        return {n: self.derivative(n, z) for n in orders}

    def forward(self, z: torch.Tensor) -> dict:
        return self.derivative(0, z)


class MultipoleField(Field):
    """A multipole field given by the axial strengths of its scalar-potential harmonics: per
    harmonic m a normal (cos(m theta)) and a skew (sin(m theta)) strength, for the electrostatic
    potential phi_e and/or the magnetic scalar potential phi_b.

    Signs: E = -grad(phi_e) is the physical field, and B = +grad(phi_b), which fixes the sign of
    phi_b (texts that write B = -mu0 grad(Phi_m) have phi_b = -mu0 Phi_m)."""

    @abstractmethod
    def derivative(self, m: int, n: int, z: torch.Tensor) -> dict:
        """The n-th z-derivative of the m-th angular profile at ``z`` (n = 0 is the profile).
        For n=0 it simply returns the on axis potential phi_e and phi_b in contrast to AxialField"""

    def forward(self, z: torch.Tensor) -> dict[int, dict]:
        """The strengths at ``z`` per harmonic, ``{m: derivative(m, 0, z)}``. They are not summed:
        each multiplies its own r^m, so they have different units."""
        return {m: self.derivative(m, 0, z) for m in self.harmonics}

    @property
    @abstractmethod
    def harmonics(self) -> tuple[int, ...]:
        """sorted tuple of ascending harmonics defined by the multipole component"""

    @property
    def highest_angular(self) -> int:
        """highest angular axial field defined by this multipole component"""
        return self.harmonics[-1]


class Field3D(Field):
    """A full static field: E(x, y, z) [V/m], B(x, y, z) [T] and the potential Phi(x, y, z) [V].
    E is the physical field, E = -grad(Phi) (static, so no dA/dt term)."""

    @abstractmethod
    def evaluate(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, *, voltage: float = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return ``(E, B, phi)``: E and B shaped ``(*x.shape, 3)``, phi (the beam potential,
        ``voltage`` included) shaped ``x.shape``."""

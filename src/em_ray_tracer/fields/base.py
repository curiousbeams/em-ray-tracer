"""Field interfaces: axial profiles of round lenses, and full 3D fields."""

from abc import ABC, abstractmethod
from typing import Literal

import torch
from torch import nn

"""It was decided to use specify the actual fields by FieldKind while
the type of field composition is defined by the ComponentFieldKind"""
FieldKind = Literal["magnetic", "electrostatic"]


class AxialField(nn.Module, ABC):
    """The on-axis profile of a rotationally symmetric lens: B_z(0, 0, z) [T] for a magnetic
    lens, or the potential phi(0, 0, z) [V] for an electrostatic one.

    The paraxial ray equation needs the profile and its first two derivatives. The
    non-paraxial expansion of order N (see ``fields.expansion``) needs derivatives up to
    2N + 1, which is why the interface is ``derivative(n, z)`` rather than the profile alone.
    Profile parameters (B0, a, ...) are ``nn.Parameter`` so they can be optimized.
    """

    @abstractmethod
    def derivative(self, n: int, z: torch.Tensor) -> dict:
        """The n-th z-derivative of the axial profile at ``z`` (n = 0 is the profile)."""

    def forward(self, z: torch.Tensor) -> dict:
        return self.derivative(0, z)

    @property
    @abstractmethod
    def half_extent(self) -> float:
        """Half-width [m] beyond which the field is negligible; sets the integration span."""

    @property
    def z_range(self) -> tuple[float, float]:
        """Where the field starts and ends [m], in its own z. Symmetric about z = 0 unless the
        field says otherwise, as sampled ones do."""
        return -self.half_extent, self.half_extent

    @property
    def z_centre(self) -> float:
        """The middle of the field itself [m], in its own z: the taper at each end is a fraction
        of the distance from here to that end."""
        return 0.0


class MultipoleField(nn.Module, ABC):
    """A multipole field given by the axial strengths of its scalar-potential harmonics: per
    harmonic m a normal (cos(m theta)) and a skew (sin(m theta)) strength, for the electrostatic
    potential phi_e and/or the magnetic scalar potential phi_b.

    Signs: E = -grad(phi_e) is the physical field, and B = +grad(phi_b), which fixes the sign of
    phi_b (texts that write B = -mu0 grad(Phi_m) have phi_b = -mu0 Phi_m)."""

    @abstractmethod
    def derivative(self, m: int, n: int, z: torch.Tensor) -> dict:
        """The n-th z-derivative of the m-th angular profile at ``z`` (n = 0 is the profile).
        For n=0 it is simply returns the on axis potential phi_e and phi_b in contrast to AxialField"""

    def forward(self, z: torch.Tensor) -> dict:
        return sum([self.derivative(0, m, z) for m in range(self.highest_angular + 1)])

    @property
    @abstractmethod
    def half_extent(self) -> float:
        """Half-width [m] beyond which the field is negligible; sets the integration span."""

    @property
    def z_range(self) -> tuple[float, float]:
        """Where the field starts and ends [m], in its own z. Symmetric about z = 0 unless the
        field says otherwise, as sampled ones do."""
        return -self.half_extent, self.half_extent

    @property
    def z_centre(self) -> float:
        """The middle of the field itself [m], in its own z: the taper at each end is a fraction
        of the distance from here to that end."""
        return 0.0

    @property
    @abstractmethod
    def harmonics(self) -> tuple[int, ...]:
        """sorted tuple of ascending harmonics defined by the multipole component"""

    @property
    def highest_angular(self) -> int:
        """highest angular axial field defined by this multipole component"""
        return self.harmonics[-1]


class Field3D(nn.Module, ABC):
    """A full static field: E(x, y, z) [V/m], B(x, y, z) [T] and the potential Phi(x, y, z) [V].
    E is the physical field, E = -grad(Phi) (static, so no dA/dt term)."""

    @abstractmethod
    def evaluate(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, *, voltage: float = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return ``(E, B, phi)``: E and B shaped ``(*x.shape, 3)``, phi (the beam potential,
        ``voltage`` included) shaped ``x.shape``."""

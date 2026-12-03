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


class MultipoleField(nn.Module, ABC):
    """Multipole field built upon the electrostatic and magnetic potentials. \n
    Note the sign and constants convention for the used definitions E_z=grad(phi_e), B_z=grad(phi_b)"""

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
    @abstractmethod
    def harmonics(self) -> tuple[int, ...]:
        """sorted tuple of ascending harmonics defined by the multipole component"""

    @property
    def highest_angular(self) -> int:
        """highest angular axial field defined by this multipole component"""
        return self.harmonics[-1]


class Field3D(nn.Module, ABC):
    """A full electromagnetic field, E(x, y, z) [V/m], B(x, y, z) [T] and Phi(x,y,z) [V]."""

    @abstractmethod
    def evaluate(
        self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, *, voltage: float = 0
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return ``(E, B, phi)``, each shaped ``(*x.shape, 3)``."""

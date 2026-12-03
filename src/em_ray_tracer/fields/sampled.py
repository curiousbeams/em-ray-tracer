"""Sampled fields from FEM simulations (COMSOL, FEMM, ...).

- ``SampledAxialField``: an on-axis profile B_z(z) or phi(z) exported from an axisymmetric FEM
  model, differentiated through a B-spline fit (not finite differences: the non-paraxial
  expansion needs derivatives up to order N + 1).
- ``FieldMap3D``: the physical E and B on a regular 3D grid, for elements without rotational
  symmetry, interpolated with a tensor-product B-spline (``interpolation.b_spline``) and traced
  by ``ODESolver`` with the non-paraxial equations.
"""

from typing import Self, Tuple

import numpy as np
import torch

from em_ray_tracer.constants import DTYPE
from em_ray_tracer.fields.base import AxialField, Field3D, FieldKind
from em_ray_tracer.interpolation import b_spline

_TOL = 1e-3


class SampledAxialField(AxialField):
    """An axial profile sampled at ``z_samples``."""

    def __init__(
        self,
        z_samples: torch.Tensor,
        values: torch.Tensor,
        kind_set: FieldKind | Tuple[FieldKind, ...],
        grounded_check=True,
        **B_kwargs,
    ):
        super().__init__()
        self.B_kwargs = B_kwargs

        values = torch.as_tensor(np.asarray(values), dtype=DTYPE)
        z_samples = torch.as_tensor(z_samples, dtype=DTYPE)

        # --- normalize kind_set to shape (FieldKind,) ---
        if not isinstance(kind_set, tuple):
            kind_set = (kind_set,)

        # --- format check ---
        if len(z_samples) != values.shape[-1]:
            raise TypeError(
                f"shape mismatch between sampled z and field values, got {len(z_samples)} and {values.shape[-1]} respectively"
            )

        # normalize all values to shape (n_fields,n_z)
        if values.shape == z_samples.shape:
            values = values.unsqueeze(0)
        if values.shape[0] != len(kind_set):
            raise ValueError(
                f"number of field kinds specified does not agree with number of field values provided, values is {values.shape[0]} and kind_set is {len(kind_set)}"
            )

        # --- check grounded fields ---
        negligible = torch.max(values, dim=-1).values * _TOL
        if grounded_check and (
            any(values[:, 0].abs() > negligible) or any(values[:, -1].abs() > negligible)
        ):
            raise ValueError(
                "\nThe edges of supplied fields must go to 0\n"
                f"     the lower is now: {values[:, 0]}\n"
                f"     the upper is now: {values[:, -1]}\n"
                "if you are aware of the error then this check can be ignored by passing grounded_check = False"
            )

        # --- setup dictionaries for easy indexing and field derivatives ---
        self._row = {kind: index for index, kind in enumerate(kind_set)}
        self.smoothed = {}

        self.register_buffer("z_samples", z_samples)
        self.register_buffer("values", values)
        self.kind_set = kind_set

    @classmethod
    def from_file(
        cls,
        path: str,
        kind_set: FieldKind | Tuple[FieldKind, ...],
        delimiter: str | None = None,
        grounded_check=True,
        **B_kwargs,
    ) -> Self:
        """this method accepts column txt or csv files with (z [m], values ... ), e.g. a COMSOL line-graph export.\n
        For multiple field kinds ensure that kind_set consists of a tuple of field names in the same order as the respective columns, example:
                kind_set=("magnetic","electrostatic")
        """
        data = np.loadtxt(fname=path, delimiter=delimiter)
        z_samples = data[..., 0]
        field_samples = data[..., 1:]

        # invert field_samples from shape (n_z,n_fields) to (n_fields,n_z)
        field_samples = [list(row) for row in zip(*field_samples)]
        return cls(z_samples, field_samples, kind_set, grounded_check=grounded_check, **B_kwargs)

    @property
    def half_extent(self) -> float:
        return float((self.z_samples[-1] - self.z_samples[0]) / 2)

    def derivative(self, n: int, z: torch.Tensor) -> dict:
        if not self.smoothed:
            kinds = self._row.values()
            self.smoothed = {
                self.kind_set[k]: b_spline(self.z_samples, self.values[k], **self.B_kwargs)
                for k in kinds
            }

        return {key: val(n, z) for key, val in self.smoothed.items()}


class FieldMap3D(Field3D):
    """The physical E [V/m] and B [T], as exported by a field solver, sampled on a regular grid
    with the given ``origin`` and ``spacing`` [m]. The potential is recovered from E by an FFT
    solve of laplacian(Phi) = -div(E) (E = -grad(Phi)), referenced to the mean of the first z
    slice; that suits maps whose box edges are grounded."""

    def __init__(
        self,
        E: torch.Tensor | None,
        B: torch.Tensor | None,
        origin: tuple[float, float, float],
        spacing: tuple[float, float, float],
        **B_kwargs,
    ):
        super().__init__()
        if E is None and B is None:
            raise ValueError("need E and/or B in the .npz")
        elif E is None:
            self.register_buffer("B", torch.as_tensor(B, dtype=DTYPE))
            self.register_buffer("E", torch.zeros_like(self.B))
        elif B is None:
            self.register_buffer("E", torch.as_tensor(E, dtype=DTYPE))
            self.register_buffer("B", torch.zeros_like(self.E))
        else:
            self.register_buffer("E", torch.as_tensor(E, dtype=DTYPE))
            self.register_buffer("B", torch.as_tensor(B, dtype=DTYPE))

        self.origin = origin
        self.spacing = spacing
        self.splined = None
        self.B_kwargs = B_kwargs

        if self.E.shape != self.B.shape:
            raise ValueError("E must have same shape as B")

        nx, ny, nz, _ = self.E.shape
        grid: list[int] = [nx, ny, nz]

        origin = torch.as_tensor(self.origin, dtype=DTYPE)
        spacing = torch.as_tensor(self.spacing, dtype=DTYPE)

        for i, n in enumerate(grid):
            grid[i] = origin[i] + spacing[i] * torch.arange(n, dtype=DTYPE)
        self.grid = grid
        self.half_extent = torch.as_tensor(0.5 * (nz - 1) * spacing[2], dtype=DTYPE)

    @classmethod
    def from_npz(cls, path: str, **B_kwargs) -> Self:
        """An ``.npz`` with arrays ``E`` and/or ``B`` of shape (nx, ny, nz, 3), plus ``origin``
        and ``spacing``."""
        data = np.load(path)
        return cls(
            E=data.get("E"),
            B=data.get("B"),
            origin=tuple(data["origin"]),
            spacing=tuple(data["spacing"]),
            **B_kwargs,
        )

    def setup(self):
        phi = _efield_to_potential_fft(self.E, self.spacing)
        self.register_buffer("Phi", phi)
        B_kwargs = self.B_kwargs
        B_kwargs.setdefault("order", 7)
        B_kwargs.setdefault("interpolate", True)

        fieldvalues = torch.cat([self.E, self.B, phi.unsqueeze(dim=-1)], dim=-1).to(DTYPE)
        self.splined = b_spline(self.grid, field_values=fieldvalues, **B_kwargs)

    def evaluate(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
        *,
        voltage: float = 0,
        n: tuple[int, ...] | int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.splined is None:
            self.setup()
        field_val: torch.Tensor = self.splined(
            n, z0=torch.stack(torch.broadcast_tensors(x, y, z), dim=-1)
        )
        E, B, Phi = torch.split(field_val, split_size_or_sections=[3, 3, 1], dim=-1)
        return (E, B, Phi.squeeze(dim=-1) + voltage)  # same output shape as laplace


def _efield_to_potential_fft(E, spacing):
    """The potential Phi of the physical field E = -grad(Phi) on a uniform 3D grid, by FFT."""
    nx, ny, nz, _ = E.shape
    dx, dy, dz = spacing

    dEx_dx = torch.zeros_like(E)[..., 0]
    dEy_dy = torch.zeros_like(E)[..., 1]
    dEz_dz = torch.zeros_like(E)[..., 2]

    dEx_dx[1:-1, :, :] = (E[2:, :, :, 0] - E[:-2, :, :, 0]) / (2 * dx)
    dEy_dy[:, 1:-1, :] = (E[:, 2:, :, 1] - E[:, :-2, :, 1]) / (2 * dy)
    dEz_dz[:, :, 1:-1] = (E[:, :, 2:, 2] - E[:, :, :-2, 2]) / (2 * dz)

    # Poisson equation: laplacian(Phi) = -div(E), as E = -grad(Phi)
    rho = -(dEx_dx + dEy_dy + dEz_dz)
    px, py, pz = nx // 2, ny // 2, nz // 2
    pad = (pz, pz, py, py, px, px)
    rho_p = torch.nn.functional.pad(rho, pad)
    Nx, Ny, Nz = rho_p.shape

    rho_fft = torch.fft.rfftn(rho_p)

    kx = 2 * torch.pi * torch.fft.fftfreq(Nx, d=dx, dtype=DTYPE)
    ky = 2 * torch.pi * torch.fft.fftfreq(Ny, d=dy, dtype=DTYPE)
    kz = 2 * torch.pi * torch.fft.rfftfreq(Nz, d=dz, dtype=DTYPE)
    KX, KY, KZ = torch.meshgrid(kx, ky, kz, indexing="ij")

    # Laplacian operator in Fourier space
    denom = -(KX**2 + KY**2 + KZ**2)
    denom[0, 0, 0] = 1.0  # Prevent division by zero

    Phi_fft = rho_fft / denom
    Phi_fft[0, 0, 0] = 0.0

    Phi = torch.fft.irfftn(Phi_fft, s=rho_p.shape)
    Phi = Phi[px : px + nx, py : py + ny, pz : pz + nz]
    Phi -= Phi[:, :, 0].mean()
    return Phi

"""Sampled fields from FEM simulations (COMSOL, FEMM, ...).

- ``SampledAxialField``: an on-axis profile B_z(z) or phi(z) exported from an axisymmetric FEM
  model, differentiated through a B-spline fit (not finite differences: the non-paraxial
  expansion needs derivatives up to order N + 1).
- ``FieldMap3D``: the physical E and B on a regular 3D grid, for elements without rotational
  symmetry, interpolated with a tensor-product B-spline (``interpolation.b_spline``) and traced
  by ``ODESolver`` with the non-paraxial equations.
"""

import math
from typing import Self, Tuple

import numpy as np
import torch

from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.fields.base import AxialField, Field3D, FieldKind
from em_ray_tracer.interpolation import b_spline
from em_ray_tracer.utilities.utils import as_tensor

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

        if isinstance(values, (list, tuple)) and values and isinstance(values[0], torch.Tensor):
            values = torch.stack(list(values))
        elif not isinstance(values, torch.Tensor):
            values = np.asarray(values)  # nested lists of samples, as from_file builds them
        values = as_tensor(values, dtype=get_default_dtype())
        z_samples = torch.as_tensor(z_samples, dtype=get_default_dtype(), device=values.device)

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
        negligible = values.abs().amax(dim=-1) * _TOL  # all-negative profiles too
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

    def _apply(self, fn, *args, **kwargs):
        out = super()._apply(fn, *args, **kwargs)
        self.smoothed = {}  # splines are rebuilt from the moved samples at the next call
        return out


class FieldMap3D(Field3D):
    """The physical E [V/m] and B [T], as exported by a field solver, sampled on a regular grid
    with the given ``origin`` and ``spacing`` [m]. The potential is recovered from E by
    :func:`neumann_fft`, referenced to the mean of the first z slice; the field need not vanish
    at the edges of the box."""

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
            self.register_buffer("B", as_tensor(B, dtype=get_default_dtype()))
            self.register_buffer("E", torch.zeros_like(self.B))
        elif B is None:
            self.register_buffer("E", as_tensor(E, dtype=get_default_dtype()))
            self.register_buffer("B", torch.zeros_like(self.E))
        else:
            self.register_buffer("E", as_tensor(E, dtype=get_default_dtype()))
            self.register_buffer("B", as_tensor(B, dtype=get_default_dtype()))

        self.origin = origin
        self.spacing = spacing
        self.splined = None
        self.B_kwargs = B_kwargs

        if self.E.shape != self.B.shape:
            raise ValueError("E must have same shape as B")

        nx, ny, nz, _ = self.E.shape
        grid: list[int] = [nx, ny, nz]

        kw = {"dtype": self.E.dtype, "device": self.E.device}
        origin = torch.as_tensor(self.origin, **kw)
        spacing = torch.as_tensor(self.spacing, **kw)

        # buffers, so the grid moves with the map under .to()
        for name, i, n in zip(("grid_x", "grid_y", "grid_z"), range(3), grid):
            self.register_buffer(name, origin[i] + spacing[i] * torch.arange(n, **kw))
        self.register_buffer("half_extent", 0.5 * (nz - 1) * spacing[2])

    @property
    def grid(self) -> list[torch.Tensor]:
        return [self.grid_x, self.grid_y, self.grid_z]

    def _apply(self, fn, *args, **kwargs):
        out = super()._apply(fn, *args, **kwargs)
        self.splined = None  # the spline is rebuilt from the moved buffers at the next call
        return out

    # unit suffix -> factor to SI. Matched case-sensitively, so mT (milli) and T differ.
    _LENGTH_UNITS = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "nm": 1e-9}
    _B_UNITS = {"T": 1.0, "mT": 1e-3, "uT": 1e-6, "G": 1e-4}

    @staticmethod
    def _grid_axis(values: np.ndarray) -> tuple[float, float, int]:
        """(origin, spacing, n) of a regular axis from the coordinate column of every row."""
        span = float(values.max() - values.min())
        if span == 0.0:
            raise ValueError("A grid axis has a single coordinate; need at least 2 points")
        # merge coordinates that differ only by text-roundoff in the file
        unique = np.unique(np.round(values / span, 9)) * span
        steps = np.diff(unique)
        spacing = float(steps.mean())
        if not np.allclose(steps, spacing, rtol=1e-3):
            raise ValueError("Grid axis is not uniformly spaced")
        return float(unique[0]), spacing, len(unique)

    @classmethod
    def _unit_scale(cls, name: str, header: str) -> float:
        """Factor to SI from the unit suffix of ``header`` for the column ``name`` (x, y, z, bx,
        by or bz); 1 when the header has no recognised suffix (already SI)."""
        _, sep, unit = header.rpartition("_")
        if not sep:
            return 1.0
        if name in ("x", "y", "z"):
            return cls._LENGTH_UNITS.get(unit, 1.0)
        if name in ("bx", "by", "bz"):
            return cls._B_UNITS.get(unit, 1.0)
        return 1.0

    @classmethod
    def _split_unit(cls, header: str) -> tuple[str, float]:
        """('bz_T' -> ('bz', 1.0)), ('x_mm' -> ('x', 1e-3)). Headers without a recognised
        unit suffix are returned lowercased with factor 1 (already SI)."""
        base, sep, unit = header.rpartition("_")
        if sep:
            kind = base.lower()
            if kind in ("x", "y", "z") and unit in cls._LENGTH_UNITS:
                return kind, cls._LENGTH_UNITS[unit]
            if kind in ("bx", "by", "bz") and unit in cls._B_UNITS:
                return kind, cls._B_UNITS[unit]
        return header.lower(), 1.0

    @classmethod
    def from_csv(
        cls,
        path: str,
        *,
        delimiter: str = ",",
        centerxy: tuple[float, float] | None = None,
        columns: dict[str, str] | None = None,
        skip_header: int = 0,
        **B_kwargs,
    ) -> Self:
        """A CSV with one row per grid point and a header line naming the columns
        ``x, y, z`` and any of ``Ex, Ey, Ez`` [V/m] and ``Bx, By, Bz``
        (names case-insensitive). The rows may come in any order but must fill a regular
        (nx, ny, nz) grid completely.

        Units are read from a suffix on the header and converted to SI (m, T):
        ``x_mm`` is converted from mm to m, ``Bz_T`` is already tesla, and ``Bx_mT``
        is converted from mT. Supported: m, cm, mm, um, nm for the axes; T, mT, uT, G for B.
        A header without a suffix is taken as SI. E must be in V/m.

        ``columns`` renames file headers to the expected names, e.g.
        ``{"bz": "field_z_mT"}`` (keys are the expected names, values the file's headers,
        case-insensitive). The unit suffix of the file header still applies.
        Lines starting with ``#`` are ignored.

        ``centerxy`` is the point (x, y) of the file's grid, in metres, that becomes the optical
        axis; by default the axis is at the file's x = y = 0. The file's z coordinates are not
        kept: the grid is centred on the lens's own z.
        """
        data = np.genfromtxt(
            path,
            delimiter=delimiter,
            names=True,
            skip_header=skip_header,
            comments="#",
            case_sensitive=True,  # keep the case: "mT" is not "MT"
            dtype=float,
        )
        rename = {v.lower(): k.lower() for k, v in (columns or {}).items()}

        table: dict[str, np.ndarray] = {}
        for header in data.dtype.names:
            if header.lower() in rename:
                name = rename[header.lower()]
                scale = cls._unit_scale(name, header)
            else:
                name, scale = cls._split_unit(header)
            table[name] = data[header] * scale

        def col(name: str) -> np.ndarray | None:
            return table.get(name)

        coords = [col(c) for c in "xyz"]
        if any(c is None for c in coords):
            raise ValueError(f"CSV needs x, y, z columns; found {sorted(table)}")

        axes = [cls._grid_axis(c) for c in coords]
        file_origin = tuple(a[0] for a in axes)  # for placing rows (file frame)
        spacing = tuple(a[1] for a in axes)
        shape = tuple(a[2] for a in axes)

        # origin handed to the lens: shifted so centerxy becomes (0, 0)
        cx, cy = (0.0, 0.0) if centerxy is None else centerxy
        z_origin = -0.5 * (shape[2] - 1) * spacing[2]  # centre the grid on z = 0
        origin = (file_origin[0] - cx, file_origin[1] - cy, z_origin)
        if len(data) != int(np.prod(shape)):
            raise ValueError(
                f"{len(data)} rows do not fill a {shape} grid ({int(np.prod(shape))} points)"
            )

        # each row's position in the grid, so row order in the file doesn't matter
        idx = tuple(
            np.rint((c - o) / s).astype(int) for c, o, s in zip(coords, file_origin, spacing)
        )
        if len(np.unique(np.ravel_multi_index(idx, shape))) != len(data):
            raise ValueError("Duplicate grid points in CSV")

        def field(prefix: str) -> np.ndarray | None:
            comps = [col(f"{prefix}{a}") for a in "xyz"]
            if all(c is None for c in comps):
                return None
            if any(c is None for c in comps):
                raise ValueError(f"CSV has only some of {prefix}x, {prefix}y, {prefix}z")
            out = np.empty((*shape, 3))
            out[idx] = np.stack(comps, axis=-1)
            return out

        E, B = field("e"), field("b")
        if E is None and B is None:
            raise ValueError("CSV has neither E (Ex, Ey, Ez) nor B (Bx, By, Bz) columns")
        return cls(E=E, B=B, origin=origin, spacing=spacing, **B_kwargs)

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
        phi = neumann_fft(self.E, self.spacing)
        self.register_buffer("Phi", phi)
        B_kwargs = self.B_kwargs
        B_kwargs.setdefault("order", 7)
        B_kwargs.setdefault("interpolate", True)
        B_kwargs.setdefault("extrapolate", "smoothoff")

        fieldvalues = torch.cat([self.E, self.B, phi.unsqueeze(dim=-1)], dim=-1)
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


def neumann_fft(E, spacing):
    """The potential Phi of the physical field E = -grad(Phi) on a uniform 3D grid: the
    least-squares solution, by a cosine transform (via FFT). The slope of Phi at the faces of the
    box comes from E, so the field need not vanish there. Phi has zero mean over the first z
    slice."""
    n = E.shape[:3]
    rhs = torch.zeros(n, dtype=E.dtype, device=E.device)
    lam = torch.zeros(n, dtype=E.dtype, device=E.device)
    for d, h in enumerate(spacing):
        Ed = E[..., d].movedim(d, 0)
        s = -0.5 * (Ed[1:] + Ed[:-1])  # slope of Phi on each grid edge
        zero = torch.zeros_like(Ed[:1])
        rhs += (torch.diff(torch.cat([zero, s, zero]), dim=0) / h).movedim(0, d)
        shape = [1, 1, 1]
        shape[d] = n[d]
        k = torch.arange(n[d], dtype=E.dtype, device=E.device)
        lam += ((2 * torch.cos(math.pi * k / n[d]) - 2) / h**2).reshape(shape)
    ext = rhs
    for d in range(3):
        ext = torch.cat([ext, ext.flip(d)], dim=d)  # even mirror: zero-flux faces
    F = torch.fft.fftn(ext)[: n[0], : n[1], : n[2]]
    for d in range(3):  # half-sample phase: DCT-II
        shape = [1, 1, 1]
        shape[d] = n[d]
        k = torch.arange(n[d], dtype=E.dtype, device=E.device)
        F = F * torch.exp(-0.5j * math.pi * k / n[d]).reshape(shape)
    C = F.real / torch.where(lam == 0, torch.ones_like(lam), lam)
    C[0, 0, 0] = 0
    for d in range(3):  # inverse DCT-II along each axis
        m = n[d]
        k = torch.arange(m, dtype=E.dtype, device=E.device)
        x = torch.arange(m, dtype=E.dtype, device=E.device) + 0.5
        M = torch.cos(math.pi * torch.outer(x, k) / m) * (2 / m)
        M[:, 0] = 1 / m
        C = torch.movedim(torch.tensordot(M, C.movedim(d, 0), dims=1), 0, d)
    C = C / 8  # each mirrored axis doubled the transform
    return C - C[:, :, 0].mean()

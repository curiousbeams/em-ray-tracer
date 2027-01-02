"""Sampled fields from FEM simulations (COMSOL, FEMM, ...).

- ``SampledAxialField``: an on-axis profile B_z(z) or phi(z) exported from an axisymmetric FEM
  model, differentiated through a B-spline fit (not finite differences: the non-paraxial
  expansion needs derivatives up to order N + 1).
- ``FieldMap3D``: the physical E and B on a rectilinear 3D grid, for elements without rotational
  symmetry, interpolated with a tensor-product B-spline (``interpolation.b_spline``) and traced
  by ``ODESolver`` with the non-paraxial equations. ``efield_to_potential`` recovers the
  potential those equations need from the sampled E.
"""

from collections.abc import Iterable
from typing import Any, Self, Tuple

import numpy as np
import torch

from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.fields.base import AxialField, Field3D, FieldKind
from em_ray_tracer.interpolation import b_spline
from em_ray_tracer.utilities.utils import as_tensor, plain

_TOL = 1e-3
# The splines of ``SampledAxialField.refits``: how much their number of coefficients grows from
# one to the next, the samples per knot span of the finest, and the most coefficients it gets.
_GROWTH, _PER_SPAN, _MOST = 1.7, 1.5, 1000


class _Refit:
    """One of ``SampledAxialField.refits``. The kinds of the field are the channels of its one
    spline, which is in float64 on the CPU; the derivatives come out as ``z`` goes in."""

    def __init__(self, spline: b_spline, kinds: tuple[FieldKind, ...]):
        self.spline, self.kinds = spline, kinds
        self.size = len(spline.coeff)  # the number of coefficients of each kind
        # what gives a ``SampledAxialField`` the same spline
        self.settings = {"order": spline.order, "n_spans": spline.n_spans}

    def derivatives(self, orders: Iterable[int], z: torch.Tensor) -> dict[int, dict]:
        """As ``AxialField.derivatives``."""
        at = z.detach().cpu().to(torch.float64)  # in two moves: see ``_axis_steps``
        values = {n: self.spline(n, at) for n in orders}
        return {
            n: {k: v[..., i].to(z) for i, k in enumerate(self.kinds)} for n, v in values.items()
        }


class SampledAxialField(AxialField):
    """An axial profile sampled at ``z_samples`` [m], ascending. Their z = 0 is the component's ``z``;
    it doesn't need to be the middle of the samples, or even among the samples."""

    estimates_error = True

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
        kind_set = (kind_set,) if isinstance(kind_set, str) else tuple(kind_set)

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
        self._refits: dict[int, list[_Refit]] = {}

        self.register_buffer("z_samples", z_samples)
        self.register_buffer("values", values)
        self.kind_set = kind_set
        self._z_centre = _centroid(z_samples, values)

    def config(self) -> dict[str, Any]:
        """The samples themselves, not the file they came from."""
        return {
            "type": type(self).__name__,
            "z_samples": plain(self.z_samples),
            "values": plain(self.values),
            "kind_set": list(self.kind_set),
            "grounded_check": False,  # passed, or waived, when the field was first built
        } | {name: plain(value) for name, value in self.B_kwargs.items()}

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
    def z_range(self) -> tuple[float, float]:
        return float(self.z_samples[0]), float(self.z_samples[-1])

    @property
    def z_centre(self) -> float:
        """The centroid of the squared profile. Not the middle of the samples: with a long tail
        on one side, a taper measured from there would reach into the lens on the other."""
        return self._z_centre

    def derivative(self, n: int, z: torch.Tensor) -> dict:
        if not self.smoothed:
            kinds = self._row.values()
            self.smoothed = {
                self.kind_set[k]: b_spline(self.z_samples, self.values[k], **self.B_kwargs)
                for k in kinds
            }

        return {key: val(n, z) for key, val in self.smoothed.items()}

    def refits(self, highest: int) -> list[_Refit]:
        """More splines through the same samples, from coarse to fine, to judge the one of the
        trace by. No single one can be trusted: with few coefficients a spline misses the profile,
        with many it follows the noise in the samples, and derivative n magnifies an error that
        varies over a length l by about l^-n. Where two of them agree, neither happens.

        Each has about 1.7 times as many coefficients as the one before, up to two for every
        three samples. A smaller change can leave two splines alike that both miss the profile.
        Their degree is ``highest`` + 2, for derivatives up to ``highest``. There are fewer than
        two if there are too few samples to compare, and one whose equations are singular, as
        very uneven samples can make them, is left out."""
        if highest not in self._refits:
            degree, n = highest + 2, len(self.z_samples)
            # to the CPU, then float64: in one move, an MPS tensor comes out wrong (``_axis_steps``)
            z = self.z_samples.detach().cpu().to(torch.float64)
            values = self.values.detach().cpu().to(torch.float64).T
            size, fits = min(_MOST, degree + (n - degree) / _PER_SPAN), []
            while size >= degree + 1:
                spans = int(size) - degree
                try:
                    fits.append(b_spline(z, values, degree, extrapolate="clamp", n_spans=spans))
                except ValueError:  # singular: the trace's own spline is fine, so go on without
                    pass
                size /= _GROWTH
            self._refits[highest] = [_Refit(fit, self.kind_set) for fit in reversed(fits)]
        return self._refits[highest]

    def with_spline(self, **settings) -> "SampledAxialField":
        """The same samples with a spline of these ``B_kwargs``. Of its own, only those for z
        outside the samples stay."""
        kept = {k: v for k, v in self.B_kwargs.items() if k in ("extrapolate", "smooth_width")}
        field = SampledAxialField(
            self.z_samples, self.values, self.kind_set, grounded_check=False, **kept, **settings
        )
        return field.to(self.values)

    def _apply(self, fn, *args, **kwargs):
        out = super()._apply(fn, *args, **kwargs)
        self.smoothed, self._refits = {}, {}  # rebuilt from the moved samples at the next call
        return out


class FieldMap3D(Field3D):
    """The physical E [V/m] and B [T], as exported by a field solver, sampled on a rectilinear
    grid that starts at ``origin`` [m]. Each entry of ``spacing`` [m] is the step of that axis, or
    its n - 1 steps (``torch.diff`` of the coordinates) if they vary. The
    potential is recovered from E by :func:`efield_to_potential`, referenced to the mean of the
    first z slice; the field need not vanish at the edges of the box."""

    def __init__(
        self,
        E: torch.Tensor | None,
        B: torch.Tensor | None,
        origin: tuple[float, float, float],
        spacing: tuple[float | torch.Tensor | np.ndarray, ...],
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
        # buffers, so the grid moves with the map under .to()
        for name, start, step, n in zip(("grid_x", "grid_y", "grid_z"), origin, spacing, grid):
            steps = _axis_steps(step, n)
            if np.ndim(step) == 0:
                points = float(start) + float(step) * torch.arange(n, **kw)
            else:
                points = float(start) + torch.cat([steps.new_zeros(1), steps.cumsum(0)])
            self.register_buffer(name, points.to(**kw))

    def config(self) -> dict[str, Any]:
        """The map itself, not the file it came from: about 20 bytes of JSON per number. A field
        that is zero everywhere is left out."""
        has_E = bool(self.E.any())
        has_B = bool(self.B.any()) or not has_E
        return {
            "type": type(self).__name__,
            "E": plain(self.E) if has_E else None,
            "B": plain(self.B) if has_B else None,
            "origin": plain(self.origin),
            "spacing": plain(self.spacing),
        } | {name: plain(value) for name, value in self.B_kwargs.items()}

    @property
    def grid(self) -> list[torch.Tensor]:
        return [self.grid_x, self.grid_y, self.grid_z]

    @property
    def z_range(self) -> tuple[float, float]:
        return float(self.grid_z[0]), float(self.grid_z[-1])

    def _apply(self, fn, *args, **kwargs):
        out = super()._apply(fn, *args, **kwargs)
        self.splined = None  # the spline is rebuilt from the moved buffers at the next call
        return out

    # unit suffix -> factor to SI. Matched case-sensitively, so mT (milli) and T differ.
    _LENGTH_UNITS = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "nm": 1e-9}
    _B_UNITS = {"T": 1.0, "mT": 1e-3, "uT": 1e-6, "G": 1e-4}

    @staticmethod
    def _grid_axis(values: np.ndarray) -> tuple[np.ndarray, float | np.ndarray, np.ndarray]:
        """(points, spacing, index) of an axis from the coordinate column of every row: its
        distinct coordinates, their step (the n - 1 steps if they vary), and each row's
        position among them."""
        span = float(values.max() - values.min())
        if span == 0.0:
            raise ValueError("A grid axis has a single coordinate; need at least 2 points")
        # merge coordinates that differ only by text-roundoff in the file
        unique, index = np.unique(np.round(values / span, 9), return_inverse=True)
        points = unique * span
        steps = np.diff(points)
        mean = float(steps.mean())
        uniform = np.allclose(steps, mean, rtol=1e-3, atol=0.0)
        return points, mean if uniform else steps, index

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
        (names case-insensitive). The rows may come in any order but must fill a
        rectilinear (nx, ny, nz) grid completely; the steps along an axis may vary.

        Units are read from a suffix on the header and converted to SI (m, T):
        ``x_mm`` is converted from mm to m, ``Bz_T`` is already tesla, and ``Bx_mT``
        is converted from mT. Supported: m, cm, mm, um, nm for the axes; T, mT, uT, G for B.
        A header without a suffix is taken as SI. E must be in V/m.

        ``columns`` renames file headers to the expected names, e.g.
        ``{"bz": "field_z_mT"}`` (keys are the expected names, values the file's headers,
        case-insensitive). The unit suffix of the file header still applies.
        Lines starting with ``#`` are ignored.

        ``centerxy`` is the point (x, y) of the file's grid, in metres, that becomes the optical
        axis; by default the axis is at the file's x = y = 0. The file's z coordinates are kept,
        relative to the lens's own z.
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
        points, spacing, idx = zip(*axes)  # idx: each row's place, so their order is free
        shape = tuple(len(p) for p in points)

        # origin handed to the lens: shifted so centerxy becomes (0, 0)
        cx, cy = (0.0, 0.0) if centerxy is None else centerxy
        origin = (float(points[0][0]) - cx, float(points[1][0]) - cy, float(points[2][0]))
        if len(data) != int(np.prod(shape)):
            raise ValueError(
                f"{len(data)} rows do not fill a {shape} grid ({int(np.prod(shape))} points)"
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
        """An ``.npz`` with arrays ``E`` and/or ``B`` of shape (nx, ny, nz, 3), plus either
        ``origin`` and ``spacing`` (3 numbers each) or the coordinates ``x``, ``y`` and ``z`` of
        the grid, whose steps may vary."""
        data = np.load(path)
        if "spacing" in data:
            origin, spacing = tuple(data["origin"]), tuple(data["spacing"])
        elif all(c in data for c in "xyz"):
            origin = tuple(float(data[c][0]) for c in "xyz")
            spacing = tuple(np.diff(data[c]) for c in "xyz")
        else:
            raise ValueError("the .npz needs origin and spacing, or x, y and z")
        return cls(
            E=data.get("E"),
            B=data.get("B"),
            origin=origin,
            spacing=spacing,
            **B_kwargs,
        )

    def setup(self):
        phi = efield_to_potential(self.E, self.spacing)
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


def _centroid(z: torch.Tensor, values: torch.Tensor) -> float:
    """The centroid along ``z`` of the squared profiles ``values`` (n_fields, n_z), each scaled
    to its own peak; the middle of the range if they are all zero."""
    z, values = z.detach(), values.detach()
    middle = (z[0] + z[-1]) / 2
    peak = values.abs().amax(dim=-1, keepdim=True)
    density = ((values / torch.where(peak > 0, peak, torch.ones_like(peak))) ** 2).sum(dim=0)
    total = torch.trapezoid(density, z)
    if not total > 0:
        return float(middle)
    return float(middle + torch.trapezoid(density * (z - middle), z) / total)


def _axis_steps(spacing, n: int) -> torch.Tensor:
    """The n - 1 steps (float64, on the CPU) of an axis of n points from its ``spacing``: one
    number for a uniform axis, or the steps themselves."""
    if isinstance(spacing, torch.Tensor):
        # to the CPU first: as_tensor(dtype=float64, device="cpu") of an MPS tensor gives zeros
        spacing = spacing.detach().cpu()
    steps = torch.as_tensor(spacing, dtype=torch.float64, device="cpu")
    if steps.ndim == 0:
        steps = steps.expand(n - 1)
    if steps.shape != (n - 1,):
        raise ValueError(f"an axis of {n} points needs 1 or {n - 1} steps, got {len(steps)}")
    if not (steps > 0).all():
        raise ValueError("grid steps must be positive")
    return steps


def efield_to_potential(
    E: torch.Tensor, spacing: tuple[float | torch.Tensor | np.ndarray, ...]
) -> torch.Tensor:
    """The potential Phi of the physical field E = -grad(Phi) on a rectilinear 3D grid.
    E [V/m] has shape (nx, ny, nz, 3) and Phi [V] (nx, ny, nz). Each entry of ``spacing`` [m] is
    the step of that axis, or its n - 1 steps if they vary.

    Phi is the least-squares solution: its slope on every grid edge is fitted to the mean of -E
    at the two ends, weighted by the volume of the edge. The slope at the faces of the box comes
    from E, so the field need not vanish there. Phi has zero mean over the first z slice.

    The normal equations separate into a small eigenproblem per axis. On a uniform axis its
    modes are the cosines of a DCT-II; on a graded one they have no FFT, so they are always
    computed and applied as matrices.
    """
    kw = {"dtype": E.dtype, "device": E.device}
    rhs = torch.zeros(E.shape[:3], **kw)
    lam = torch.zeros(E.shape[:3], **kw)
    forward, backward = [], []
    for d, axis_spacing in enumerate(spacing):
        n = E.shape[d]
        h = _axis_steps(axis_spacing, n)
        # width of the cell around each point; the end cells reach half a step past the box
        cell = 0.5 * (torch.cat([h[:1], h]) + torch.cat([h, h[-1:]]))

        # modes of -d2/dz2 with zero-flux ends, in float64: a graded axis is ill-conditioned
        D = torch.diff(torch.eye(n, dtype=h.dtype, device=h.device), dim=0)
        root = cell.sqrt()
        mu, Q = torch.linalg.eigh(D.T @ (D / h[:, None]) / (root[:, None] * root))
        mu[0] = 0.0  # the constant mode, which roundoff leaves slightly off zero
        forward.append((Q * root[:, None]).T.to(**kw))
        backward.append((Q / root[:, None]).to(**kw))

        shape = [1, 1, 1]
        shape[d] = n
        lam = lam + mu.to(**kw).reshape(shape)
        Ed = E[..., d].movedim(d, 0)
        slope = -0.5 * (Ed[1:] + Ed[:-1])  # of Phi, on each grid edge
        zero = torch.zeros_like(Ed[:1])
        flux = torch.diff(torch.cat([zero, slope, zero]), dim=0)
        rhs = rhs - (flux / cell.to(**kw)[:, None, None]).movedim(0, d)

    def transform(matrices, values):
        for d, M in enumerate(matrices):
            values = torch.tensordot(M, values.movedim(d, 0), dims=1).movedim(0, d)
        return values

    lam[0, 0, 0] = torch.inf  # Phi is fixed up to a constant: drop that mode
    phi = transform(backward, transform(forward, rhs) / lam)
    return phi - phi[:, :, 0].mean()

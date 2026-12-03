"""Extended (thick) elements defined by a field rather than a matrix. The transfer map is a STUB.

A ``FieldLens`` occupies [z - half_extent, z + half_extent]. Solvers handle it in two ways:

- ``ODESolver`` integrates the ray equation through the field directly.
- ``TransferMatrixSolver`` asks for ``transfer_map``, the thick-lens matrix. At first order
  this means integrating the principal rays g (g = 1, g' = 0) and h (h = 0, h' = 1) with the
  paraxial solver: their final values are the columns of the radial 2x2 block. A magnetic
  lens then adds its Larmor rotation, theta = integral of eta B / (2 sqrt(phi_hat)) dz, which
  couples x and y in the lab frame. Higher orders need either differential algebra (TEMGYM
  Advanced's approach) or a polynomial fit to traced rays.

The field's own z coordinate is measured from the lens centre ``z``.
"""

import math
from typing import Callable, Literal, Self

import torch

from em_ray_tracer.components.base import ComponentBase
from em_ray_tracer.constants import DTYPE
from em_ray_tracer.fields.analytic import (
    AxialAnalytical,
    GlaserField,
    MultipoleAnalytical,
    SchiskeField,
)
from em_ray_tracer.fields.base import AxialField, Field3D, FieldKind, MultipoleField
from em_ray_tracer.fields.sampled import FieldMap3D, SampledAxialField
from em_ray_tracer.fields.taper import smoothstep
from em_ray_tracer.transfer_map import TransferMap
from em_ray_tracer.utilities.utils import as_parameter


class FieldComponent(ComponentBase):
    """Base for elements with an extent and a field to integrate through.

    Solvers never cross a field component on its own: the schedule turns the fields into
    ``FieldSpan`` segments, where every field covering an interval is superposed.

    The profile falls smoothly to zero at the extent: over the outer ``taper`` fraction of the
    half-extent it is multiplied by a C^9 window (``fields.taper``). A field cut off at a
    nonzero value would give rays a spurious rotation at the cut. ``taper=0`` keeps the hard
    cut. In the core, the profile is the field's own.

    The default, 0.4 (a Glaser field is untouched within 6a), is wide enough that the window's
    derivatives stay on the scale of the tail's own: at 0.2 they inflate the fitted C70 of a
    Glaser lens fifteenfold and spread C30 across expansion orders by 2e-4, against 1e-6 here.
    """

    def __init__(
        self,
        field: AxialField | MultipoleField | Field3D,
        *,
        z: float,
        taper: float = 0.4,
        **kwargs,
    ):
        super().__init__(z=z, **kwargs)
        if not 0.0 <= taper <= 1.0:
            raise ValueError(f"taper is a fraction of the half-extent in [0, 1], got {taper}")
        self.field = field
        self.taper = float(taper)
        self.z_start_rel_cut = None
        self.z_end_rel_cut = None

    @property
    def z_start(self) -> torch.Tensor:
        if self.z_start_rel_cut:
            return self.z + self.z_start_rel_cut
        return self.z - self.field.half_extent

    @property
    def z_end(self) -> torch.Tensor:
        if self.z_end_rel_cut:
            return self.z + self.z_end_rel_cut
        return self.z + self.field.half_extent

    @z_start.setter
    def z_start(self, value):
        self.z_start_rel_cut = as_parameter(value) - self.z

    @z_end.setter
    def z_end(self, value):
        self.z_end_rel_cut = as_parameter(value) - self.z

    def config(self):
        raise NotImplementedError("config() for field components is not implemented yet")


class RoundFieldLens(FieldComponent):
    """A round lens defined by its axial field (magnetic or electrostatic)."""

    is_field = "axial"

    @classmethod
    def glaser(cls, B0: float, a: float, *, z: float, extent: float = 10.0, **kwargs) -> Self:
        """Magnetic lens with Glaser's bell-shaped field (see :class:`GlaserField`)."""
        return cls(GlaserField(B0=B0, a=a, extent=extent), z=z, **kwargs)

    @classmethod
    def schiske(
        cls, k: float, a: float, voltage: float, *, z: float, extent: float = 10.0, **kwargs
    ) -> Self:
        """Electrostatic einzel lens with Schiske's potential (see :class:`SchiskeField`)."""
        return cls(SchiskeField(k=k, a=a, extent=extent, voltage=voltage), z=z, **kwargs)

    @classmethod
    def from_axial_samples(
        cls,
        z_samples,
        values,
        *,
        kind_set: FieldKind | tuple[FieldKind, ...],
        z: float,
        grounded_check=True,
        **kwargs,
    ) -> Self:
        """From an on-axis profile exported by an FEM model (``z_samples`` relative to ``z``)."""
        return cls(
            SampledAxialField(z_samples, values, kind_set, grounded_check=grounded_check),
            z=z,
            **kwargs,
        )

    @classmethod
    def from_file_with_axial_samples(
        cls,
        path: str,
        kind_set: FieldKind | tuple[FieldKind, ...],
        z: float,
        delimiter: str | None = None,
        grounded_check=True,
        B_kwargs: dict = {},
        **kwargs,
    ) -> Self:
        """Build a lens from axial field samples stored in a text or CSV file.

        The file must have columns ``(z [m], values, ...)``, e.g. a COMSOL
        line-graph export. A B-spline is fitted to each value column so that
        smooth axial derivatives are available.

        Parameters
        ----------
        path : str
            Path to the column text or CSV file.
        kind_set : FieldKind or tuple of FieldKind
            Field kind of each value column, in the same order as the columns.
            For several kinds pass a tuple, e.g.
            ``("magnetic", "electrostatic")``.
        z : float
            Position of the lens along the optical axis [m].
        delimiter : str, optional
            Column delimiter used in the file.
        grounded_check : bool, default True
            Whether to check that the field is grounded at the ends of the
            sampled range.
        B_kwargs : dict
            Passed to the B-spline fit.
            See "Other Parameters" below which adjust parameters related to the underlying B-spline interpolation.

        Other parameters
        ----------
        order : int, default 5
            Spline degree p.
            lower the order for fewer sample points
        window_size : int, default 10
            Approximate number of samples per knot span (>= ``order + 1``).
        lam : float, default 0
            P-spline smoothing strength (0 = plain regression spline).
        extrapolate : {'error', 'clamp', 'polynomial'}, default error
            Behaviour outside the sampled z-range.

        Returns
        -------
        Self
            The lens, whose axial derivatives follow the fitted spline.
        """
        return cls(
            SampledAxialField.from_file(
                path, kind_set, delimiter, grounded_check=grounded_check, **B_kwargs
            ),
            z=z,
            **kwargs,
        )

    @classmethod
    def from_axial_analytical(
        cls,
        axial: Callable[[torch.Tensor], torch.Tensor],
        fieldkind: Literal["electrostatic"] | Literal["magnetic"] | tuple[str, ...],
        z: float,
        half_extent: float,
        **kwargs,
    ) -> Self:
        """On-axis profile given as a function of a single (0-d) z.

        ``axial`` maps a 0-d tensor z to a 0-d tensor (single field kind) or to a
        tensor of shape (K,) (one entry per name in ``fieldkind``, same order).
        It must be written with torch ops only (no .item(), no in-place ops).
        """
        return cls(
            AxialAnalytical(axial=axial, fieldkind=fieldkind, half_extent=half_extent),
            z=z,
            **kwargs,
        )

    def axial_derivative(self, n: int, z: torch.Tensor | float) -> dict:
        """The n-th derivative of the axial profile at the absolute position ``z`` (n = 0 is
        the profile), tapered at the ends. The field's own coordinate is measured from the lens
        centre."""
        zeta = torch.as_tensor(z, dtype=DTYPE) - self.z
        half = float(self.field.half_extent)
        width = self.taper * half
        if width == 0 or bool((zeta.detach().abs() <= half - width).all()):
            return self.field.derivative(n, zeta)  # all in the core: the window is 1
        # (f w)^(n) = sum_k C(n, k) f^(k) w^(n-k), with w(zeta) = S(t), t = (half - |zeta|) / width
        t = (half - zeta.abs()) / width
        slope = -torch.sign(zeta) / width  # dt/dzeta
        window = [smoothstep(m, t) * slope**m for m in range(n + 1)]
        parts = [self.field.derivative(k, zeta) for k in range(n + 1)]
        return {
            kind: sum(math.comb(n, k) * parts[k][kind] * window[n - k] for k in range(n + 1))
            for kind in parts[0]
        }

    def local_transfer_map(self, order: int = 1, voltage: float | None = None) -> TransferMap:
        """Constructs local transfer map from the for principal rays.
        order 1 uses paraxial while higher orders use non-paraxial laplace expansion, all use RK4.

        Higher order transfer maps may benefit from adjusting r in order to
        asses around a relevant order of magnitude and prevent blow up."""
        from em_ray_tracer.solvers.ode import span_transfer_map
        from em_ray_tracer.system import FieldSpan

        return span_transfer_map(
            FieldSpan.of(self), order=order, voltage=voltage, r_interest=self.r_interest
        )


class MultipoleFieldLens(FieldComponent):
    """A round lens defined by its axial field (magnetic or electrostatic)."""

    is_field = "multipole"

    @classmethod
    def from_axial_analytical(
        cls,
        multipole: dict[int, Callable[[torch.Tensor], torch.Tensor]],
        fieldkind: Literal["electrostatic"] | Literal["magnetic"] | tuple[str, ...],
        z: float,
        half_extent: float,
        **kwargs,
    ) -> Self:
        """Multipole strengths as functions of a single (0-d) z.

        ``multipole[m]`` is either one callable (normal component a_m only) or a pair of callable's
        ``(a_m, b_m)`` (normal, skew). Each callable maps a 0-d z to a 0-d tensor
        (single field kind) or a (K,) tensor, one entry per name in ``fieldkind``.
        Torch ops only (no .item(), no in-place ops).\n

        Convention: each callable should return a respective potential i.g. phi_e/phi_b
        m >= 1 are strengths of the scalar potential; m = 0 is the
        profile the expansion's m = 0 series expects and which should be returned by the multipole function,
        this should follow the convention: **E**=grad(phi_e), **B**=grad(phi_b).
        """
        return cls(
            MultipoleAnalytical(multipole=multipole, fieldkind=fieldkind, half_extent=half_extent),
            z=z,
            **kwargs,
        )

    def axial_derivative(self, m: int, n: int, z: torch.Tensor | float) -> dict:
        """The n-th z-derivative of harmonic ``m``'s strength at the absolute position ``z``
        (n = 0 is the strength itself), tapered at the ends. Returns {kind: (a, b)} like
        ``MultipoleField.derivative``. The field's own coordinate is measured from the lens centre."""
        zeta = torch.as_tensor(z, dtype=DTYPE) - self.z
        half = float(self.field.half_extent)
        width = self.taper * half
        if width == 0 or bool((zeta.detach().abs() <= half - width).all()):
            return self.field.derivative(m, n, zeta)  # all in the core: the window is 1

        # (f w)^(n) = sum_k C(n, k) f^(k) w^(n-k), with w(zeta) = S(t), t = (half - |zeta|) / width
        t = (half - zeta.abs()) / width
        slope = -torch.sign(zeta) / width  # dt/dzeta
        window = [smoothstep(j, t) * slope**j for j in range(n + 1)]
        parts = [self.field.derivative(m, k, zeta) for k in range(n + 1)]  # {kind: (a, b)} each

        return {
            kind: tuple(
                sum(math.comb(n, k) * parts[k][kind][c] * window[n - k] for k in range(n + 1))
                for c in (0, 1)  # normal (a) and skew (b) share the same window
            )
            for kind in parts[0]
        }

    def local_transfer_map(self, order: int = 1, voltage: float | None = None) -> TransferMap:
        """Constructs local transfer map from the for principal rays.
        order 1 uses paraxial while higher orders use non-paraxial laplace expansion, all use RK4.

        Higher order transfer maps may benefit from adjusting r in order to
        asses around a relevant order of magnitude and prevent blow up."""
        from em_ray_tracer.solvers.ode import span_transfer_map
        from em_ray_tracer.system import FieldSpan

        return span_transfer_map(
            FieldSpan.of(self), order=order, voltage=voltage, r_interest=self.r_interest
        )


class FieldLens(FieldComponent):
    """A lens defined by its 3D field (magnetic and/or electrostatic)."""

    is_field = "3D"

    def __init__(self, field: AxialField | Field3D, *, z: float, taper: float = 0.4, **kwargs):
        super().__init__(field, z=z, taper=taper, **kwargs)
        if self.field.grid[2][-1] != -self.field.origin[2]:
            self.z_end_rel_cut = self.field.grid[2][-1]
            self.z_start_rel_cut = self.field.grid[2][0]

    @classmethod
    def from_3D_samples(
        cls,
        E: torch.Tensor,
        B: torch.Tensor,
        origin: tuple[float, float, float],
        spacing: tuple[float, float, float],
        z: float,
        B_kwargs: dict = {},
        **kwargs,
    ) -> Self:
        return cls(FieldMap3D(E, B, origin, spacing, **B_kwargs), z=z, **kwargs)

    def evaluate(
        self,
        x: torch.Tensor | float,
        y: torch.Tensor | float,
        z: torch.Tensor | float,
        voltage: float = 0,
    ) -> dict:
        return self.field.evaluate(x, y, z - self.z, voltage=voltage)

    def local_transfer_map(self, order: int = 1, voltage: float | None = None) -> TransferMap:
        """Constructs local transfer map from the for principal rays.
        order 1 uses paraxial while higher orders use non-paraxial laplace expansion, all use RK4.

        Higher order transfer maps may benefit from adjusting r in order to
        asses around a relevant order of magnitude and prevent blow up."""
        from em_ray_tracer.solvers.ode import field3d_transfer_map

        return field3d_transfer_map(self, order=order, voltage=voltage, r_interest=self.r_interest)

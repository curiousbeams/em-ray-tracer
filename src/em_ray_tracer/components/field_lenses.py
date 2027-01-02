"""Extended (thick) elements defined by a field rather than a matrix.

Three kinds, by how the field is given (``is_field``):

- ``RoundFieldLens`` ("axial"): a round lens from its axial profile, B(z) or phi(z). The
  schedule superposes overlapping round fields into ``FieldSpan`` segments.
- ``MultipoleFieldLens`` ("multipole"): the axial strengths of multipole harmonics, expanded off
  the axis by ``MultipoleExpansion``.
- ``FieldLens`` ("3D"): a sampled 3D field map.

Multipole and 3D components are integrated on their own over their whole extent, and cannot
overlap other components yet. ``ODESolver`` integrates the ray equation through the field.
``TransferMatrixSolver`` uses the map from the principal rays g (g = 1, g' = 0) and h (h = 0,
h' = 1) traced through it: at first order, the thick-lens matrix with the Larmor rotation.

The field's own z coordinate is measured from the component's ``z``. An analytic field is centred
there; a sampled one lies wherever its samples put it (``field.z_range``).
"""

import math
from collections.abc import Sequence
from typing import Any, Callable, Literal, Self

import torch

from em_ray_tracer.components.base import ComponentBase
from em_ray_tracer.fields.analytic import (
    AxialAnalytical,
    GlaserField,
    MultipoleAnalytical,
    SchiskeField,
)
from em_ray_tracer.fields.base import AxialField, Field, Field3D, FieldKind, MultipoleField
from em_ray_tracer.fields.sampled import FieldMap3D, SampledAxialField
from em_ray_tracer.fields.taper import smoothstep
from em_ray_tracer.transfer_map import TransferMap
from em_ray_tracer.utilities.utils import as_parameter, plain


class FieldComponent(ComponentBase):
    """Base for elements with an extent and a field to integrate through.

    Solvers never cross a field component on its own: the schedule turns the fields into
    ``FieldSpan`` segments, where every field covering an interval is superposed.

    The profile falls smoothly to zero at the extent: over the outer ``taper`` fraction of the
    distance from the field's centre (``field.z_centre``) to each end it is multiplied by a C^9
    window (``fields.taper``). A field cut off at a nonzero value would give rays a spurious
    rotation at the cut. ``taper=0`` keeps the hard cut. In the core, the profile is the field's
    own.

    The default, 0.4 (a Glaser field is untouched within 6a), is wide enough that the window's
    derivatives stay on the scale of the tail's own: at 0.2 they inflate the fitted C70 of a
    Glaser lens fifteenfold and spread C30 across expansion orders by 2e-4, against 1e-6 here.
    """

    config_fields = ("taper",)
    _CUTS = ("z_start_rel_cut", "z_end_rel_cut")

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
            raise ValueError(f"taper is a fraction in [0, 1], got {taper}")
        self.field = field
        self.taper = float(taper)
        self.z_start_rel_cut = None
        self.z_end_rel_cut = None

    @property
    def z_start(self) -> torch.Tensor:
        if self.z_start_rel_cut is not None:
            return self.z + self.z_start_rel_cut
        return self.z + self.field.z_range[0]

    @property
    def z_end(self) -> torch.Tensor:
        if self.z_end_rel_cut is not None:
            return self.z + self.z_end_rel_cut
        return self.z + self.field.z_range[1]

    @z_start.setter
    def z_start(self, value):
        self.z_start_rel_cut = as_parameter(value) - self.z

    @z_end.setter
    def z_end(self, value):
        self.z_end_rel_cut = as_parameter(value) - self.z

    def _edges(
        self, z: torch.Tensor
    ) -> tuple[torch.Tensor, bool, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Where the absolute position ``z`` lies in the field: ``(zeta, core, inside, t, slope)``.

        ``zeta`` is z in the field's own coordinate, measured from the lens's ``z``. ``core``:
        every point is where the window is 1. ``inside``: which points are within the extent, its
        ends included. The window is S(t), with ``t`` running from 0 at the nearest end to 1 where
        the core starts, and ``slope`` = dt/dzeta; both are meaningless for ``taper = 0``."""
        (lo, hi), centre = self.field.z_range, self.field.z_centre
        if self.taper > 0 and not lo < centre < hi:
            raise ValueError(
                f"{self.name}: the field's centre, {centre} m, must lie inside its range "
                f"({lo}, {hi}) m, or the taper on one side has no width"
            )
        width_lo, width_hi = self.taper * (centre - lo), self.taper * (hi - centre)
        z = torch.as_tensor(z, dtype=self.z.dtype, device=self.z.device)
        zeta = z - self.z
        # Compare z with the ends as z_start and z_end round them. At z_end, zeta can round to just
        # above hi, and a hard cut would then have no field at its own end.
        at, start, end = z.detach(), self.z.detach() + lo, self.z.detach() + hi
        core = bool(((at >= start + width_lo) & (at <= end - width_hi)).all())
        inside = (at >= start) & (at <= end)
        before = zeta.detach() < centre
        slope = torch.where(
            before, torch.full_like(at, width_lo), torch.full_like(at, -width_hi)
        ).reciprocal()
        t = torch.where(before, zeta - lo, zeta - hi) * slope
        return zeta, core, inside, t, slope

    def peak_field(self, points: int = 1001) -> dict[str, torch.Tensor]:
        """The largest field on the axis of a round lens, from ``points`` evenly spaced over its
        whole extent: |B| [T] for "magnetic" and |phi'| [V/m] for "electrostatic"."""
        z0, z1 = self.z_start.detach(), self.z_end.detach()
        z = z0 + (z1 - z0) * torch.linspace(0, 1, points, dtype=z0.dtype, device=z0.device)
        peaks = {}
        for kind in self.axial_derivative(0, z[:1]):
            order = 1 if kind == "electrostatic" else 0
            peaks[kind] = self.axial_derivative(order, z)[kind].abs().max()
        return peaks

    def in_taper(self, z: torch.Tensor) -> bool:
        """Whether the absolute position ``z`` lies in one of the tapered ends of the field."""
        _, core, inside, _, _ = self._edges(z)
        return self.taper > 0 and not core and bool(inside.all())

    def convergence_radius(self, z: torch.Tensor) -> torch.Tensor | None:
        """``Field.convergence_radius`` at the absolute ``z``, for the profile without its end
        window (whose joins would formally give zero where it begins). None if not known."""
        zeta = torch.as_tensor(z, dtype=self.z.dtype, device=self.z.device) - self.z.detach()
        return self.field.convergence_radius(zeta)

    def config(self) -> dict[str, Any]:
        """As for every component, with the field's own config (``Field.config``) under
        ``"field"``, and the ends relative to ``z`` if ``z_start`` or ``z_end`` was set."""
        cuts = {name: plain(getattr(self, name)) for name in self._CUTS}
        cuts = {name: cut for name, cut in cuts.items() if cut is not None}
        return super().config() | cuts | {"field": self.field.config()}

    @classmethod
    def _from_config(cls, config: dict[str, Any]) -> Self:
        cuts = {name: config.pop(name) for name in cls._CUTS if name in config}
        lens = cls(Field.from_config(config.pop("field")), **config)
        for name, cut in cuts.items():
            setattr(lens, name, cut)
        return lens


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
        B_kwargs: dict | None = None,
        **kwargs,
    ) -> Self:
        """From an on-axis profile exported by an FEM model (``z_samples`` relative to ``z``;
        they need not be centred on it).

        ``B_kwargs`` go to the B-spline fit of :class:`SampledAxialField` (``order``,
        ``window_size``, ``n_spans``, ``lam``, ``extrapolate``; see
        :meth:`from_file_with_axial_samples`).
        The defaults suit a smooth export; samples from a coarse grid (a finite-difference
        solve, say) need a wider ``window_size`` or some ``lam`` before the higher derivatives
        that the non-paraxial expansion uses are trustworthy. With ``field_tolerance`` set
        (``ODESolver.nonparaxial``), a trace warns where they are not, and recommends other
        ``B_kwargs`` if they help.
        """
        return cls(
            SampledAxialField(
                z_samples, values, kind_set, grounded_check=grounded_check, **(B_kwargs or {})
            ),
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
            Position along the optical axis of the file's z = 0 [m], which need not be the
            middle of the samples.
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
        n_spans : int, optional
            The number of knot spans, instead of ``window_size``. A non-paraxial trace that warns
            of the spline recommends it with an ``order``, if it finds a better one.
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
        axial: Callable[..., torch.Tensor],
        fieldkind: Literal["electrostatic"] | Literal["magnetic"] | tuple[str, ...],
        z: float,
        half_extent: float | Callable[..., float],
        params: dict[str, float] | None = None,
        **kwargs,
    ) -> Self:
        """On-axis profile given as a function of a single (0-d) z.

        ``axial`` maps a 0-d tensor z to a 0-d tensor (single field kind) or to a
        tensor of shape (K,) (one entry per name in ``fieldkind``, same order).
        It must be written with torch ops only (no .item(), no in-place ops). Its keyword
        arguments after z, with their defaults overridden by ``params``, become the field's
        parameters ``"field.params.<name>"`` (``fields.analytic.AxialAnalytical``). Write
        ``p0 * (...) ** -1`` rather than ``p0 / (...)``: its higher derivatives are much faster.
        """
        return cls(
            AxialAnalytical(
                axial=axial, fieldkind=fieldkind, half_extent=half_extent, params=params
            ),
            z=z,
            **kwargs,
        )

    def axial_derivative(self, n: int, z: torch.Tensor | float) -> dict:
        """The n-th derivative of the axial profile at the absolute position ``z`` (n = 0 is
        the profile), tapered at the ends. The field's own coordinate is measured from the lens's
        ``z``."""
        return self.axial_derivatives((n,), z)[n]

    def axial_derivatives(
        self, orders: Sequence[int], z: torch.Tensor | float, field=None
    ) -> dict[int, dict]:
        """``axial_derivative`` for several n at once, ``{n: axial_derivative(n, z)}``. In the
        taper the n-th one needs all lower derivatives of the profile, which they share.
        ``field`` takes the place of the lens's own, in the same window (one of
        ``SampledAxialField.refits``)."""
        field = self.field if field is None else field
        zeta, core, inside, t, slope = self._edges(z)
        if core:
            return field.derivatives(orders, zeta)  # all in the core: the window is 1
        if self.taper == 0:  # a hard cut: the profile inside the extent, nothing outside
            return {
                n: {k: torch.where(inside, v, torch.zeros_like(v)) for k, v in values.items()}
                for n, values in field.derivatives(orders, zeta).items()
            }
        # (f w)^(n) = sum_k C(n, k) f^(k) w^(n-k), with w(zeta) = S(t)
        every = range(max(orders) + 1)
        window = [smoothstep(m, t) * slope**m for m in every]
        parts = field.derivatives(every, zeta)
        return {
            n: {
                kind: sum(math.comb(n, k) * parts[k][kind] * window[n - k] for k in range(n + 1))
                for kind in parts[0]
            }
            for n in orders
        }

    def local_transfer_map(self, order: int = 1, voltage: float | None = None) -> TransferMap:
        """Constructs local transfer map from the for principal rays.
        order 1 uses paraxial while higher orders use non-paraxial laplace expansion, all use RK4.

        Higher order transfer maps may benefit from adjusting r in order to
        asses around a relevant order of magnitude and prevent blow up."""
        from em_ray_tracer.solvers.ode import span_transfer_map
        from em_ray_tracer.system import FieldSpan

        return span_transfer_map(
            FieldSpan.of(self),
            order=order,
            voltage=voltage,
            r_interest=self.r_interest,
            aligned=True,  # the local map; ``transfer_map`` adds the misalignment
        )


class MultipoleFieldLens(FieldComponent):
    """A multipole element defined by the axial strengths of its harmonics, magnetic or
    electrostatic: m = 0 round, 1 dipole, 2 quadrupole, 3 hexapole, and so on.

    Traced by ``ODESolver`` with the non-paraxial equations (``MultipoleExpansion``). Its field
    can't be superposed with other fields, but planes, apertures and other thin components can
    sit inside it.
    """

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
        """Multipole strengths as functions of a single (0-d) z, centred on ``z``.

        ``multipole[m]`` is either one callable (normal component a_m only) or a pair of
        callables ``(a_m, b_m)`` (normal, skew). Each maps a 0-d z to a 0-d tensor (one field
        kind) or a (K,) tensor, one entry per name in ``fieldkind``. Torch ops only (no
        ``.item()``, no in-place ops).

        The strengths are those of the scalar potential: the coefficient of r^m cos(m theta)
        or r^m sin(m theta) near the axis, and for m = 0 the axial potential itself (phi_e, or
        phi_b with B_z = phi_b'). E = -grad(phi_e) and B = +grad(phi_b); see ``MultipoleField``.
        """
        return cls(
            MultipoleAnalytical(multipole=multipole, fieldkind=fieldkind, half_extent=half_extent),
            z=z,
            **kwargs,
        )

    def axial_derivative(self, m: int, n: int, z: torch.Tensor | float) -> dict:
        """The n-th z-derivative of harmonic ``m``'s strength at the absolute position ``z``
        (n = 0 is the strength itself), tapered at the ends. Returns {kind: (a, b)} like
        ``MultipoleField.derivative``. The field's own coordinate is measured from the lens's ``z``.

        The window multiplies the strength, which vanishes at the ends for every m >= 1 and for
        the grounded electrostatic potential at m = 0. The magnetic scalar potential of a round
        field does not (a Glaser lens's is B0 a atan(z/a), +-B0 a pi/2 at the ends): windowing it
        would add a field phi_b w' of order B0 a / (taper width). So for magnetic m = 0 the window
        multiplies B = phi_b', as ``RoundFieldLens`` does; the potential itself (n = 0) is never
        used for the magnetic force and is returned as it is."""
        zeta, core, inside, t, slope = self._edges(z)
        if core:
            return self.field.derivative(m, n, zeta)  # all in the core: the window is 1
        if self.taper == 0:  # a hard cut: the strengths inside the extent, nothing outside
            return {
                kind: tuple(torch.where(inside, c, torch.zeros_like(c)) for c in value)
                for kind, value in self.field.derivative(m, n, zeta).items()
            }

        # (f w)^(n) = sum_k C(n, k) f^(k) w^(n-k), with w(zeta) = S(t)
        window = [smoothstep(j, t) * slope**j for j in range(n + 1)]
        parts = [self.field.derivative(m, k, zeta) for k in range(n + 1)]  # {kind: (a, b)} each

        def tapered(kind: str, c: int) -> torch.Tensor:  # c: 0 normal (a), 1 skew (b)
            if m == 0 and kind == "magnetic":
                if n == 0:
                    return parts[0][kind][c]
                # (phi_b' w)^(n-1) = sum_k C(n-1, k) phi_b^(k+1) w^(n-1-k)
                return sum(
                    math.comb(n - 1, k) * parts[k + 1][kind][c] * window[n - 1 - k]
                    for k in range(n)
                )
            return sum(math.comb(n, k) * parts[k][kind][c] * window[n - k] for k in range(n + 1))

        return {kind: (tapered(kind, 0), tapered(kind, 1)) for kind in parts[0]}

    def peak_field(self, r: torch.Tensor, points: int = 1001) -> dict[str, torch.Tensor]:
        """The largest field at the distances ``r`` [m] from the axis, to leading order in r: [T]
        for "magnetic" and [V/m] for "electrostatic", each shaped like ``r``.

        A harmonic m >= 1 has a transverse field of m r^(m-1) sqrt(a_m^2 + b_m^2) there, the same
        in every direction, and the round part the longitudinal one |a_0'|, as for a round lens.
        Each has its own peak over the whole extent, from ``points`` evenly spaced z, and the
        transverse ones add up, which two harmonics do in some direction."""
        z0, z1 = self.z_start.detach(), self.z_end.detach()
        z = z0 + (z1 - z0) * torch.linspace(0, 1, points, dtype=z0.dtype, device=z0.device)
        longitudinal, transverse = {}, {}
        for m in self.field.harmonics:
            for kind, (a, b) in self.axial_derivative(m, 0 if m else 1, z).items():
                peak = torch.hypot(a, b).max()
                if m == 0:
                    longitudinal[kind] = peak
                else:
                    transverse[kind] = transverse.get(kind, 0) + m * peak * r ** (m - 1)
        nothing = torch.zeros_like(r)
        return {
            kind: torch.hypot(longitudinal.get(kind, nothing), transverse.get(kind, nothing))
            for kind in longitudinal | transverse
        }

    def local_transfer_map(self, order: int = 1, voltage: float | None = None) -> TransferMap:
        """The map from the principal rays traced through the expansion to ``order``. At order 1
        only the round, dipole and quadrupole parts act: a hexapole or higher harmonic has no
        field terms that are linear in the ray height.

        Higher-order maps may need ``r_interest`` to sample a relevant ray height."""
        from em_ray_tracer.solvers.ode import field_transfer_map

        return field_transfer_map(self, order=order, voltage=voltage, r_interest=self.r_interest)


class FieldLens(FieldComponent):
    """A lens defined by its 3D field (magnetic and/or electrostatic)."""

    is_field = "3D"

    @classmethod
    def from_3D_samples(
        cls,
        E: torch.Tensor | None,
        B: torch.Tensor | None,
        origin: tuple[float, float, float],
        spacing: tuple[float | torch.Tensor, ...],
        z: float,
        B_kwargs: dict = {},
        **kwargs,
    ) -> Self:
        """A lens at ``z`` from E [V/m] and/or B [T] of shape (nx, ny, nz, 3); pass None for a
        missing one. ``origin`` is the first grid point relative to the lens's ``z`` [m], and each
        entry of ``spacing`` the step of that axis, or its n - 1 steps (``torch.diff`` of the
        coordinates) if they vary. The potential follows from E by
        :func:`~em_ray_tracer.fields.sampled.efield_to_potential`. ``B_kwargs`` go to the
        B-spline."""
        return cls(FieldMap3D(E, B, origin, spacing, **B_kwargs), z=z, **kwargs)

    @classmethod
    def from_csv(
        cls,
        path: str,
        *,
        delimiter: str = ",",
        centerxy: tuple[float, float] | None = None,
        columns: dict[str, str] | None = None,
        skip_header: int = 0,
        z: float,
        B_kwargs: dict = {},
        **kwargs,
    ) -> Self:
        return cls(
            FieldMap3D.from_csv(
                path=path,
                delimiter=delimiter,
                centerxy=centerxy,
                columns=columns,
                skip_header=skip_header,
                **B_kwargs,
            ),
            z=z,
            **kwargs,
        )

    def evaluate(
        self,
        x: torch.Tensor | float,
        y: torch.Tensor | float,
        z: torch.Tensor | float,
        voltage: float = 0,
        k: int | None = None,
    ) -> dict:
        """The map's E, B and potential at (x, y, z). ``k``, the integrator's grid index, is
        ignored: a map is interpolated where it is, with no table to look up."""
        return self.field.evaluate(x, y, z - self.z, voltage=voltage)

    def local_transfer_map(self, order: int = 1, voltage: float | None = None) -> TransferMap:
        """Constructs local transfer map from the for principal rays.
        order 1 uses paraxial while higher orders use non-paraxial laplace expansion, all use RK4.

        Higher order transfer maps may benefit from adjusting r in order to
        asses around a relevant order of magnitude and prevent blow up."""
        from em_ray_tracer.solvers.ode import field_transfer_map

        return field_transfer_map(self, order=order, voltage=voltage, r_interest=self.r_interest)

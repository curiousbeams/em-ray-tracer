"""The forward model: an ordered set of components along the optic axis."""

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Literal, Self

import torch
from torch import nn

from em_ray_tracer.components.base import ComponentBase
from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.optimize.mixin import OptimizerMixin
from em_ray_tracer.transfer_map import TransferMap, drift_map
from em_ray_tracer.utilities.utils import device_of

_TOL = 1e-15


@dataclass(frozen=True)
class Gap:
    """Field-free space between ``z0`` and ``z1``: a drift for every solver."""

    z0: torch.Tensor
    z1: torch.Tensor


@dataclass(frozen=True)
class Element:
    """A component crossed as one action: a thin component, one kick of a split
    ``DoubleDeflector``, or an extended map component that nothing overlaps."""

    component: ComponentBase


def _smallest(radii) -> torch.Tensor | None:
    """The elementwise minimum of the radii that are known (not None), or None."""
    known = [r for r in radii if r is not None]
    if not known:
        return None
    out = known[0]
    for r in known[1:]:
        out = torch.minimum(out, r)
    return out


@dataclass(frozen=True, eq=False)
class FieldSpan:
    """``z0`` to ``z1``, crossed by integrating the superposition of ``components``.

    Every field component whose extent covers the interval contributes, in the lab frame:

    - B adds linearly, B(z) = sum_c B_c(z - z_c), and so does each of its derivatives;
    - phi adds linearly too. Each profile is the potential relative to ground and vanishes
      outside its extent, so the beam potential is V + sum_c phi_c(z - z_c). Everything
      nonlinear in phi (gamma, phi_hat, the paraxial coefficients) is computed from the sum,
      never summed per component;
    - the off-axis (Laplace) expansion is linear in the axial profile, so expanding the summed
      derivatives is exact.

    Superposing profiles computed separately assumes the sources don't interact: no saturated
    iron shared between pole pieces, no electrode that changes another lens's potential.
    """

    z0: torch.Tensor
    z1: torch.Tensor
    components: tuple[ComponentBase, ...]
    is_field = "axial"

    @classmethod
    def of(cls, component: ComponentBase) -> Self:
        """The span of one field component on its own, over its whole extent."""
        return cls(component.z_start, component.z_end, (component,))

    def axial_derivative(self, n: int, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """The n-th derivative of the summed axial profiles at the lab position ``z``."""
        return self.derivatives((n,), z)[n]

    def derivatives(self, orders: Sequence[int], z: torch.Tensor) -> dict[int, dict]:
        """``axial_derivative`` for several n at once, ``{n: axial_derivative(n, z)}``."""
        total: dict[int, dict[str, torch.Tensor]] = {n: {} for n in orders}
        for c in self.components:
            for n, values in c.axial_derivatives(orders, z).items():
                for kind, value in values.items():
                    total[n][kind] = value if kind not in total[n] else total[n][kind] + value
        return total

    # the AxialField interface, in lab z, so a LaplaceExpansion can expand the summed profiles
    derivative = axial_derivative

    def convergence_radius(self, z: torch.Tensor) -> torch.Tensor | None:
        """The smallest known convergence radius of the components' expansions at the lab
        position ``z`` (``Field.convergence_radius``): if one series diverges, so does the sum.
        None if no component knows its own."""
        return _smallest(c.convergence_radius(z) for c in self.components)

    @cached_property
    def kinds(self) -> tuple[str, ...]:
        """The field kinds present ("magnetic", "electrostatic"), from one probe in the span."""
        middle = ((self.z0 + self.z1) / 2).detach().reshape(1)
        return tuple(self.axial_derivative(0, middle))

    @property
    def whole(self) -> ComponentBase | None:
        """The component, if the span is one component over its whole extent; else ``None``."""
        if len(self.components) != 1:
            return None
        (c,) = self.components
        if abs(_value(self.z0) - _value(c.z_start)) > _TOL:
            return None
        if abs(_value(self.z1) - _value(c.z_end)) > _TOL:
            return None
        return c

    def transfer_map(
        self, order: int = 1, voltage: float | None = None, r_interest: float | None = None
    ) -> TransferMap:
        """The span's map. A whole component keeps its own (misalignment included); a partial
        or superposed span is mapped by tracing the principal rays through it."""
        if (c := self.whole) is not None:
            return c.transfer_map(order=order, voltage=voltage, r_interest=r_interest)
        if any(c.is_misaligned for c in self.components):
            raise NotImplementedError(
                f"Superposed or clipped field components must be aligned: "
                f"{[c.name for c in self.components]}"
            )
        from em_ray_tracer.solvers.ode import span_transfer_map

        return span_transfer_map(self, order=order, voltage=voltage, r_interest=r_interest)


def _magnetic(seg) -> bool:
    """Whether a segment of the schedule has a magnetic field that can turn the image."""
    if isinstance(seg, FieldSpan):
        return "magnetic" in seg.kinds
    if not isinstance(seg, FieldPiece):
        return False
    c = seg.component
    if c.is_field == "multipole":
        return 0 in c.field.harmonics and "magnetic" in c.field.fieldkind
    if c.is_field == "3D":
        sampled = getattr(c.field, "B", None)
        return not isinstance(sampled, torch.Tensor) or bool(sampled.detach().any())
    return False


def _on_axis(seg, z: torch.Tensor, voltage: float) -> tuple[torch.Tensor, torch.Tensor]:
    """B_z [T] and the potential [V] on the axis of a magnetic segment (``_magnetic``) at the
    lab positions ``z``: the superposed profiles of a span, or a component's own axis, in the
    frame the solver integrates it in."""
    if isinstance(seg, FieldSpan):
        profile = seg.axial_derivative(0, z)
        return profile["magnetic"], voltage + profile.get("electrostatic", torch.zeros_like(z))
    c = seg.component
    if c.is_field == "3D":
        zero = torch.zeros_like(z)
        _, B, phi = c.evaluate(zero, zero, z, voltage=voltage)
        return B[..., 2], phi
    # a multipole's round part: B = +grad of the magnetic scalar potential, so B_z = a_0'
    bz = c.axial_derivative(0, 1, z)["magnetic"][0]
    if "electrostatic" in c.field.fieldkind:
        return bz, voltage + c.axial_derivative(0, 0, z)["electrostatic"][0]
    return bz, voltage + torch.zeros_like(z)


@dataclass(frozen=True, eq=False)
class FieldPiece:
    """``z0`` to ``z1`` inside one multipole or 3D field component.

    These fields are expanded or interpolated on their own, so no other field may overlap them.
    Thin components (planes, apertures) can sit inside one, and the span's ends can cut it: the
    schedule then crosses it in pieces. A piece over the whole extent is crossed exactly as the
    component on its own.
    """

    z0: torch.Tensor
    z1: torch.Tensor
    component: ComponentBase

    @property
    def is_field(self) -> str:
        return self.component.is_field

    def convergence_radius(self, z: torch.Tensor) -> torch.Tensor | None:
        """The component's ``convergence_radius`` at the lab position ``z``, or None."""
        return _smallest([self.component.convergence_radius(z)])

    @property
    def whole(self) -> ComponentBase | None:
        """The component, if the piece is its whole extent; else ``None``."""
        c = self.component
        if abs(_value(self.z0) - _value(c.z_start)) > _TOL:
            return None
        if abs(_value(self.z1) - _value(c.z_end)) > _TOL:
            return None
        return c

    def transfer_map(
        self, order: int = 1, voltage: float | None = None, r_interest: float | None = None
    ) -> TransferMap:
        """The piece's map: the component's own over its whole extent, otherwise traced with
        principal rays over the piece, misalignment included."""
        if (c := self.whole) is not None:
            return c.transfer_map(order=order, voltage=voltage, r_interest=r_interest)
        from em_ray_tracer.solvers.ode import field_transfer_map

        local = field_transfer_map(
            self.component, order, voltage, r_interest, z0=self.z0, z1=self.z1
        )
        return self.component.to_lab(local, self.z0, self.z1)


Segment = Gap | Element | FieldSpan | FieldPiece

# the marks where a field starts or ends: round fields superpose, the others ("solo") don't
_FIELD_MARKS = ("on", "off", "solo_on", "solo_off")


def _value(z: torch.Tensor | float) -> float:
    return float(z.detach()) if isinstance(z, torch.Tensor) else float(z)


class OpticalSystem(nn.Module, OptimizerMixin):
    """Components placed along z, the forward model shared by every solver.

    Solvers never look at the components directly. They walk :meth:`segments`, an ordered
    list of :class:`Gap`, :class:`Element`, :class:`FieldSpan` and :class:`FieldPiece`, and each
    solver decides how to cross each kind.
    That is what makes solvers interchangeable.

    Components are stored in an ``nn.ModuleDict`` keyed by name, so parameters are named
    ``components.<name>.<parameter>`` (e.g. ``components.C1.power``) in ``state_dict`` and for
    ``torch.func.functional_call``. Names are fixed once a component is added.

    The system owns the optimizer (``OptimizerMixin``). Parameters are grouped under one key
    by default, or by component name for per-component learning rates::

        system.set_optimizer({"C1": OptimizerParams.Adam(lr=1e-2),
                              "C2": OptimizerParams.Adam(lr=1e-3)})
    """

    def __init__(self, components: Iterable[ComponentBase] = ()):
        nn.Module.__init__(self)
        OptimizerMixin.__init__(self)
        self.components = nn.ModuleDict()
        for component in components:
            self.add(component)

    # region --- entry points ---

    @classmethod
    def from_components(cls, *components: ComponentBase) -> Self:
        """
        Initialize an Optical System by specifying a number of components
        """
        return cls(components)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> Self:
        """Rebuild from :meth:`to_config` output: ``{"components": [{"type": ..., ...}]}``."""
        return cls(ComponentBase.from_config(c) for c in config["components"])

    def to_config(self) -> dict[str, Any]:
        return {"components": [c.config() for c in self]}

    # endregion --- entry points ---

    # region --- container ---

    def add(self, component: ComponentBase) -> Self:
        if component.name is None:
            base = type(component).__name__
            k = sum(type(c) is type(component) for c in self)
            while f"{base}{k}" in self.names:
                k += 1
            component.name = f"{base}{k}"
        name = component.name
        if name in self.components:
            raise ValueError(f"A component named {name!r} already exists")
        if not name or "." in name or hasattr(self.components, name):
            raise ValueError(f"{name!r} can't be a component name (empty, has '.', or reserved)")
        self.components[name] = component
        return self

    def remove(self, name: str) -> ComponentBase:
        return self.components.pop(name)

    @property
    def names(self) -> list[str]:
        """Component names in the order they were added."""
        return list(self.components.keys())

    def __getitem__(self, key: str | int) -> ComponentBase:
        """By name, or by position along z (``system[0]`` is the most upstream)."""
        if isinstance(key, int):
            return self.ordered()[key]
        if key not in self.components:
            raise KeyError(f"No component named {key!r}; have {self.names}")
        return self.components[key]

    def __iter__(self) -> Iterator[ComponentBase]:
        return iter(self.ordered())

    def __len__(self) -> int:
        return len(self.components)

    def ordered(self) -> list[ComponentBase]:
        """Components sorted by position (ties keep insertion order)."""
        return sorted(self.components.values(), key=lambda c: float(c.z_start.detach()))

    # endregion --- container ---

    # region --- geometry ---

    @property
    def z_last(self) -> torch.Tensor:
        """The downstream end of the last component."""
        if not len(self):
            raise ValueError("The system has no components")
        return max((c.z_end for c in self.components.values()), key=lambda z: float(z.detach()))

    def _device(self) -> torch.device:
        """Where the system's parameters live (torch's default device if it has none)."""
        return device_of(self)

    def segments(
        self, z_start: torch.Tensor | float, z_end: torch.Tensor | float | None = None
    ) -> list[Segment]:
        """The schedule from ``z_start`` to ``z_end`` (default: the last component).

        A sweep over breakpoints: the span's ends, every field component's start and end, and
        every thin action. Between consecutive breakpoints the space is a :class:`Gap` if no
        field covers it, a :class:`FieldSpan` of the round fields that do, or a
        :class:`FieldPiece` of the one multipole or 3D field that does. Each thin action is an
        :class:`Element` at its own z. So round fields superpose, and thin components
        (apertures, planes, the two kicks of a ``DoubleDeflector``) can sit inside any field.

        - Breakpoints are the components' own tensors, and segments are emitted even at zero
          length, so gradients reach every position.
        - A field that reaches past either end of the span is clipped to it, so rays can start
          or stop inside a field.
        - A multipole or 3D field can't be superposed: another field overlapping it raises.
        - An extended component that can't be split (``thin_parts()`` is ``None``) is crossed
          whole; anything inside it, or a span that cuts it, raises.
        - Thin components outside the span are skipped.
        """
        kw = {"dtype": get_default_dtype(), "device": self._device()}
        z_start = torch.as_tensor(z_start, **kw)
        z_end = self.z_last if z_end is None else torch.as_tensor(z_end, **kw)
        lo, hi = _value(z_start), _value(z_end)

        # (value, tensor, kind, payload); sorted by value, ties keep insertion order
        marks: list[tuple[float, torch.Tensor, str, Any]] = []
        active: list[ComponentBase] = []  # round fields that start before the span
        solo: list[ComponentBase] = []  # a multipole or 3D field, which nothing may overlap
        for c in self.ordered():
            c0, c1 = _value(c.z_start), _value(c.z_end)
            if c1 < lo - _TOL or c0 > hi + _TOL:
                continue
            if c.is_field in ("axial", "multipole", "3D"):
                if c1 <= lo + _TOL or c0 >= hi - _TOL:
                    continue  # touches the span at one end only
                on, off = ("on", "off") if c.is_field == "axial" else ("solo_on", "solo_off")
                if c0 < lo - _TOL:
                    (active if c.is_field == "axial" else solo).append(c)
                else:
                    marks.append((c0, c.z_start, on, c))
                if c1 <= hi + _TOL:
                    marks.append((c1, c.z_end, off, c))
                continue
            parts = c.thin_parts()
            if parts is None:
                if c0 < lo - _TOL or c1 > hi + _TOL:
                    raise ValueError(
                        f"{c.name} [{c0}, {c1}] straddles the span [{lo}, {hi}]; an extended "
                        "component that can't be split must lie wholly inside it"
                    )
                marks.append((c0, c.z_start, "whole", c))
                marks.append((c1, c.z_end, "whole_end", c))
                continue
            for part in parts:
                pz = _value(part.z_start)
                if lo - _TOL <= pz <= hi + _TOL:
                    marks.append((pz, part.z_start, "thin", part))
        marks.sort(key=lambda m: m[0])

        def no_overlap(name: str):
            fields = [*active, *solo]
            if solo and len(fields) > 1:
                raise ValueError(
                    f"{name} overlaps the field of {[f.name for f in fields]}. A multipole or 3D "
                    "field can't be superposed with other fields."
                )

        segments: list[Segment] = []
        cursor = z_start
        inside: ComponentBase | None = None  # an unsplittable component being crossed
        no_overlap("the start of the span")
        for value, z, kind, payload in [*marks, (hi, z_end, "end", None)]:
            if inside is not None:
                if kind == "whole_end" and payload is inside:
                    cursor, inside = z, None
                    continue
                if value < _value(inside.z_end) - _TOL or kind in _FIELD_MARKS:
                    name = getattr(payload, "name", "the end of the span")
                    raise ValueError(
                        f"{name} at {value} lies inside {inside.name} "
                        f"[{_value(inside.z_start)}, {_value(inside.z_end)}]. Overlapping "
                        "an extended component that can't be split is not supported."
                    )
            if solo:
                segments.append(FieldPiece(cursor, z, solo[0]))
            elif active:
                segments.append(FieldSpan(cursor, z, tuple(active)))
            else:
                segments.append(Gap(cursor, z))
            cursor = z
            match kind:
                case "on" | "solo_on":
                    (active if kind == "on" else solo).append(payload)
                    no_overlap(payload.name)
                case "off" | "solo_off":
                    (active if kind == "off" else solo).remove(payload)
                case "thin":
                    segments.append(Element(payload))
                case "whole":
                    if active or solo:
                        names = [f.name for f in [*active, *solo]]
                        raise ValueError(
                            f"{payload.name} lies inside the field of {names}. Overlapping an "
                            "extended component that can't be split is not supported."
                        )
                    segments.append(Element(payload))
                    inside = payload
        return segments

    # endregion --- geometry ---

    def forward(self, rays, solver=None, z_end=None, record: bool | Literal["light"] = False):
        """Trace ``rays`` (default solver: first-order transfer matrices) and return the
        ``Trace``. This makes the system usable with ``torch.func`` (``functional_call``,
        ``vmap``, ``jacrev``) as a function of its parameters."""
        from em_ray_tracer.solvers.base import SolverBase
        from em_ray_tracer.solvers.params import SolverParams

        solver = SolverBase.from_params(solver or SolverParams.TransferMatrix())
        return solver.trace(self, rays, z_end=z_end, record=record)

    # region --- first-order optics ---

    def transfer_map(
        self,
        z_start: torch.Tensor | float,
        z_end: torch.Tensor | float | None = None,
        order: int = 1,
        voltage: float | None = None,
        r_interest: float | None = None,
    ) -> TransferMap:
        """The composed map from ``z_start`` to ``z_end``. Every component must have one."""
        total = None
        for seg in self.segments(z_start, z_end):
            match seg:
                case Gap(z0, z1):
                    m = drift_map(z1 - z0)
                case Element(c):
                    m = c.transfer_map(order=order, voltage=voltage, r_interest=r_interest)
                    if m is None:
                        raise ValueError(f"{c.name} is not a polynomial map; trace rays instead")
                case FieldSpan() | FieldPiece():
                    m = seg.transfer_map(order=order, voltage=voltage, r_interest=r_interest)
            total = m if total is None else m @ total
        return total

    def gaussian_image(
        self, z_object: torch.Tensor | float, voltage: float | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Paraxial image of the object plane ``z_object``, as ``(z_image, magnification)``.

        A round system with image rotation theta maps complex (w, omega) as w' = e^{i theta}
        (A w + B omega), omega' = e^{i theta} (C w + D omega). A further drift d images when
        B + d D = 0. When that plane lies past the last component, or the system has no field
        before it, this closed form is the answer, exact and differentiable (a negative d with
        no field in the way is a virtual image).

        When it falls back inside a field (an immersion lens, say), drifting back is wrong:
        the rays meet inside the field. The image is then the last plane where the axial ray
        from the object really crosses the axis, found on a paraxial trace and refined by
        Newton steps on the map to that plane, the last of them differentiable.

        The magnification is complex, e^{i theta} (A + d C): its modulus is the scale and its
        argument the image rotation (Larmor rotation for magnetic lenses; 0 otherwise).
        Astigmatic systems have separate x and y image planes, and this is not defined for
        them.
        """
        A, B, C, D = self._complex_blocks(self.transfer_map(z_object, voltage=voltage))
        d = (-B / D).real
        z_image = self.z_last + d
        if float(d.detach()) < 0 and self._field_after(z_image.detach(), z_object):
            inside = self._image_inside_fields(z_object, voltage)
            if inside is not None:
                return inside
        return z_image, A + d * C

    def _field_after(self, z: torch.Tensor, z_object) -> bool:
        """Whether a field acts between ``z`` (or the object, if later) and the last component."""
        start = max(float(z), float(torch.as_tensor(z_object).detach()))
        return any(
            isinstance(seg, FieldSpan) and float(seg.z1.detach()) > start
            for seg in self.segments(z_object)
        )

    def _image_inside_fields(
        self, z_object, voltage: float | None, newton_steps: int = 4
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """The last real crossing of the axial ray from ``z_object``, as ``(z_image,
        magnification)``, or ``None`` if it never crosses after the object."""
        from em_ray_tracer.rays import Rays
        from em_ray_tracer.solvers.ode import ODESolver, map_integrator

        z0 = float(torch.as_tensor(z_object).detach())
        extents = [
            float((c.z_end - c.z_start).detach())
            for c in self.components.values()
            if c.is_field == "axial"
        ]
        state = torch.zeros(2, 5, dtype=get_default_dtype(), device=self._device())
        state[0, 0] = 1.0  # g: unit height, parallel to the axis
        state[1, 1] = 1.0  # h: from the axis at unit slope
        with torch.no_grad():
            traj = (
                ODESolver.paraxial(map_integrator(min(extents, default=0.0)))
                .trace(self, Rays(state=state, z=z0, voltage=voltage), record=True)
                .trajectory
            )
        z, s = traj.z, traj.state
        b, dd = torch.complex(s[:, 1, 0], s[:, 1, 2]), torch.complex(s[:, 1, 1], s[:, 1, 3])
        d = (-b / dd).real  # drift to the image if the rest were field-free
        step = z[1:] - z[:-1]
        tol = 1e-12 * max(1.0, abs(z0))
        # a crossing in [z_k, z_k+1): exact in a gap, to O(step^2) in a field (refined below)
        hits = (d[:-1] >= 0) & (d[:-1] <= step) & (step > 0) & (z[:-1] + d[:-1] > z0 + tol)
        idx = hits.nonzero().flatten()
        if len(idx) == 0:
            return None
        k = int(idx[-1])
        z_image = (z[k] + d[k]).to(get_default_dtype())
        for i in range(newton_steps):
            last = i == newton_steps - 1
            with torch.set_grad_enabled(last and torch.is_grad_enabled()):
                m = self.transfer_map(z_object, z_image.detach(), voltage=voltage)
                A, B, C, D = self._complex_blocks(m)
                step_d = (-B / D).real
            if last:
                return z_image.detach() + step_d, A + step_d * C
            z_image = z_image + step_d.detach()

    def focal_length(self, voltage: float | None = None, **kwargs) -> torch.Tensor:
        """Complex image-side focal length -1 / (e^{i theta} C). Unchanged by drifts before
        or after. Its modulus is |f| and its argument is the image rotation (mod pi).

        parameters
        ---------------
        order : int , default 1
            specifies the order of the (non)paraxial tracer
        voltage : float | None, default None
            specifies the voltage at which the transfermap is constructed
        r_interest : float | None , default None
            specifies the scale at which the transfermap is most accurate for non-linear components
        """
        first = min(float(c.z_start.detach()) for c in self.components.values())
        _, _, C, _ = self._complex_blocks(self.transfer_map(first, voltage=voltage, **kwargs))
        return -1.0 / C

    @staticmethod
    def _complex_blocks(m: TransferMap) -> tuple[torch.Tensor, ...]:
        """e^{i theta} (A, B, C, D) from the x-columns of a round system's map."""
        return tuple(
            torch.complex(m.entry(row, col), m.entry(row.replace("x", "y"), col))
            for row, col in (("x", "x"), ("x", "x'"), ("x'", "x"), ("x'", "x'"))
        )

    # endregion --- first-order optics ---

    #  region --- fields ---

    def fields(self, z_start: torch.Tensor | float, z_end: torch.Tensor | float):
        """The superposed axial fields from ``z_start`` to ``z_end``, as ``(z, phi, B)``.

        Field spans are sampled at 1000 points each and hold the summed profiles; gaps give
        zeros at their ends. Thin components add no samples: one inside a field must not show
        as a dip to zero, and one in a gap is already covered by the gap's zeros.
        """
        phi_space = []
        b_space = []
        z_space = []
        for seg in self.segments(z_start=z_start, z_end=z_end):
            match seg:
                case Gap(z0, z1):
                    z_space.append(torch.stack([z0, z1]).to(get_default_dtype()))
                    phi_space.append(z_space[-1].new_zeros(2))
                    b_space.append(z_space[-1].new_zeros(2))
                case FieldSpan(z0, z1):
                    z_local = torch.linspace(
                        z0, z1, 1000, dtype=get_default_dtype(), device=z0.device
                    )
                    deriv = seg.axial_derivative(0, z_local)
                    zeros = torch.zeros_like(z_local)
                    z_space.append(z_local)
                    phi_space.append(deriv.get("electrostatic", zeros))
                    b_space.append(deriv.get("magnetic", zeros))
        z_space = torch.cat(z_space)
        phi_space = torch.cat(phi_space)
        b_space = torch.cat(b_space)
        return z_space, phi_space, b_space

    def larmor_angle(
        self,
        z_start: torch.Tensor | float,
        z_end: torch.Tensor | float,
        voltage: float,
        points: int = 2001,
    ) -> torch.Tensor:
        """The paraxial image rotation from ``z_start`` to ``z_end``,
        theta = integral of eta B / (2 sqrt(phi_hat)) dz over the superposed fields, with
        phi_hat taken at the local potential. The full angle, not wrapped.

        Simpson's rule on ``points`` samples per field span, from the spans' own profiles, and
        per piece of a 3D map or multipole lens, from B_z on its own axis. Gaps and thin
        components add nothing.
        """
        from em_ray_tracer.constants import ETA, relativistic_potential

        if points % 2 == 0:
            raise ValueError("Simpson's rule needs an odd number of points")
        kw = {"dtype": get_default_dtype(), "device": self._device()}
        weights = torch.ones(points, **kw)
        weights[1:-1:2], weights[2:-1:2] = 4.0, 2.0
        steps = torch.linspace(0.0, 1.0, points, **kw)
        theta = torch.zeros((), **kw)
        for seg in self.segments(z_start=z_start, z_end=z_end):
            if not _magnetic(seg):
                continue
            z = seg.z0 + (seg.z1 - seg.z0) * steps
            bz, phi = _on_axis(seg, z, voltage)
            rate = ETA * bz / (2 * torch.sqrt(relativistic_potential(phi)))
            theta = theta + (seg.z1 - seg.z0) / (3 * (points - 1)) * (weights * rate).sum()
        return theta

    def has_magnetic_field(
        self, z_start: torch.Tensor | float, z_end: torch.Tensor | float
    ) -> bool:
        """Whether any magnetic field acts between ``z_start`` and ``z_end``: a round lens, a
        multipole lens with a magnetic round part (harmonic 0), or a 3D map whose B is not zero
        (one whose B is not sampled, as a ``Field3D`` of its own, counts)."""
        return any(_magnetic(seg) for seg in self.segments(z_start=z_start, z_end=z_end))

    # endregion --- fields ---

    # region --- optimization ---

    def get_optimization_parameters(self) -> dict[str, list[torch.Tensor]]:
        learnable = {c.name: [p for p in c.parameters() if p.requires_grad] for c in self}
        keys = set(self.optimizer_params)
        if keys == {self.DEFAULT_OPTIMIZER_KEY}:
            params = [p for ps in learnable.values() for p in ps]
            return {self.DEFAULT_OPTIMIZER_KEY: params} if params else {}
        return {k: learnable[k] for k in keys if learnable.get(k)}

    @property
    def learnable(self) -> dict[str, torch.Tensor]:
        return {f"{c.name}.{n}": p for c in self for n, p in c.learnable.items()}

    # endregion --- optimization ---

    def __repr__(self) -> str:
        rows = "\n".join(f"  {c!r}" for c in self)
        return f"{type(self).__name__}(\n{rows}\n)"

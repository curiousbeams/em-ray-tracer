"""Thin (zero-length) elements, plus the double deflector built from two of them.

Drifts are not components: they are the gaps between component positions, filled in by
``OpticalSystem.segments``.
"""

from typing import Literal, Self

import torch

from em_ray_tracer.components.base import ComponentBase
from em_ray_tracer.constants import get_default_dtype, lorentz_factor
from em_ray_tracer.rays import DELTA, STATE_DIM, XP, YP, Rays, X, Y
from em_ray_tracer.transfer_map import (
    TransferMap,
    deflection_map,
    drift_map,
    quadrupole_map,
    rotation_map,
    thin_lens_map,
)
from em_ray_tracer.utilities.utils import as_parameter, as_tensor


class ThinLens(ComponentBase):
    """Round thin lens, ideal unless given spherical or chromatic aberration.

    Parameterized by ``power`` = 1/f rather than f, so the lens can pass smoothly through zero
    strength and change sign during optimization. ``rotation`` is the image rotation a
    magnetic lens adds (its Larmor angle); 0 for electrostatic lenses.

    ``cs`` and ``cc`` [m] are the lens's spherical and chromatic aberration coefficients for
    an object at infinity, the convention of probe-forming lenses: a ray entering parallel to
    the axis at height r misses the focus by -cs (r/f)^3 in the back focal plane, and an
    electron with energy deviation delta focuses cc delta further downstream. The kick is

        w' -> w' - P w - cs P^4 |w|^2 w + cc P^2 delta w,      P = power,

    with the image rotation after it. For an object at finite distance the coefficients a
    fit reports follow from the imaging geometry (e.g. C30 = cs (1 + |M|)^4 / |M|^3 at a
    real image with magnification M). With ``cs`` or ``cc`` set, the lens acts through
    :meth:`apply` under every solver; its ``transfer_map`` holds the chromatic term at order
    >= 2 and the spherical one at order >= 3.
    """

    config_fields = ("power", "rotation", "cs", "cc")

    def __init__(
        self,
        power: float,
        *,
        z: float,
        rotation: float = 0.0,
        cs: float = 0.0,
        cc: float = 0.0,
        **kwargs,
    ):
        super().__init__(z=z, **kwargs)
        self.power = as_parameter(power)
        self.rotation = as_parameter(rotation)
        self.cs = as_parameter(cs)
        self.cc = as_parameter(cc)

    @classmethod
    def from_focal_length(cls, focal_length: float, *, z: float, **kwargs) -> Self:
        return cls(power=1.0 / focal_length, z=z, **kwargs)

    @property
    def focal_length(self) -> torch.Tensor:
        return 1.0 / self.power

    @property
    def is_ideal(self) -> bool:
        """No spherical or chromatic aberration, and none being learned."""
        return not any(p.requires_grad or bool(torch.any(p != 0)) for p in (self.cs, self.cc))

    def local_transfer_map(self, order: int = 1, voltage: float | None = None) -> TransferMap:
        linear = thin_lens_map(self.power, self.rotation)
        if self.is_ideal or order == 1:
            return linear  # an ideal thin lens is exactly linear
        dtype, device = linear.matrix.dtype, linear.matrix.device
        # the kick before the rotation, as T[i, j, k] s_j s_k and U[i, j, k, l] s_j s_k s_l
        T = torch.zeros(STATE_DIM, STATE_DIM, STATE_DIM, dtype=dtype, device=device)
        chroma = self.cc * self.power**2
        T[XP, X, DELTA], T[YP, Y, DELTA] = chroma, chroma
        higher = [T]
        if order >= 3:
            U = torch.zeros(STATE_DIM, STATE_DIM, STATE_DIM, STATE_DIM, dtype=dtype, device=device)
            sph = -self.cs * self.power**4
            for out, a in ((XP, X), (YP, Y)):  # -cs P^4 (x^2 + y^2) (x or y)
                U[out, a, X, X], U[out, a, Y, Y] = sph, sph
            higher.append(U)
        R = rotation_map(self.rotation).matrix[:STATE_DIM, :STATE_DIM].to(dtype)
        higher = [torch.einsum("ia,a...->i...", R, t) for t in higher] + [
            torch.zeros((STATE_DIM,) * (n + 1), dtype=dtype, device=device)
            for n in range(len(higher) + 2, order + 1)
        ]
        return TransferMap(linear.matrix, higher)

    def apply(self, rays: Rays, order: int = 1, r_interest: float | None = None) -> Rays:
        if self.is_ideal:
            return super().apply(rays, order=order, r_interest=r_interest)
        s = rays.state
        x, y = s[..., X] - self.shift[0], s[..., Y] - self.shift[1]  # the lens's own axis
        P = self.power
        gain = -P - self.cs * P**4 * (x**2 + y**2) + self.cc * P**2 * s[..., DELTA]
        xp, yp = s[..., XP] + gain * x, s[..., YP] + gain * y
        c, sn = torch.cos(self.rotation), torch.sin(self.rotation)
        xr, yr = x * c - y * sn, x * sn + y * c  # the image rotation, about the lens axis
        xpr, ypr = xp * c - yp * sn, xp * sn + yp * c
        state = torch.stack(
            [xr + self.shift[0], xpr, yr + self.shift[1], ypr, s[..., DELTA]], dim=-1
        )
        return rays.replace(state=state, z=self.z_end)


class Quadrupole(ComponentBase):
    """Thin quadrupole (or stigmator): focusing ``power`` along ``orientation``, defocusing
    at right angles to it. Produces pure two-fold astigmatism (A1 / C12)."""

    config_fields = ("power", "orientation")

    def __init__(self, power: float, *, z: float, orientation: float = 0.0, **kwargs):
        super().__init__(z=z, **kwargs)
        self.power = as_parameter(power)
        self.orientation = as_parameter(orientation)

    def local_transfer_map(self, order: int = 1, voltage: float | None = None) -> TransferMap:
        return quadrupole_map(self.power, self.orientation)


class Multipole(ComponentBase):
    """Thin multipole : nth order where order 2 is equal to quadrupole, the nth order specifies n-fold multipole"""

    config_fields = ("order", "power", "orientation")

    def __init__(
        self, order: int, power: float | complex, *, z: float, orientation: float = 0.0, **kwargs
    ):
        super().__init__(z=z, **kwargs)
        if not isinstance(order, int):
            raise TypeError("supply an integer order, non-integer order multipoles do not exist")
        if order < 1:
            raise ValueError(f"order must be larger or equal to 1, it is now {order}")
        if isinstance(power, complex) and power.imag != 0 and orientation != 0:
            raise ValueError(
                "power is complex while orientation is non-zero, this would compound the rotations. "
                "Please only use only one way of specifying rotation"
            )
        self.order = order
        self.power = as_parameter(power)
        self.orientation = as_parameter(orientation)

    def local_transfer_map(self, order=1, voltage=None):
        return None  # nonlinear: crossed by ``apply``

    def apply(self, rays: Rays, **kwargs):
        s = rays.state.clone()
        # measured from the multipole's own axis; a tilt does nothing to a zero-length kick
        w = torch.complex(s[..., X] - self.shift[0], s[..., Y] - self.shift[1])
        strength = self.power * torch.exp(1j * self.order * self.orientation)
        kick = -strength * w.conj() ** (self.order - 1)
        s[..., XP] = s[..., XP] + kick.real
        s[..., YP] = s[..., YP] + kick.imag
        return rays.replace(state=s, z=self.z_end)


DeflectorKind = Literal["magnetic", "electrostatic", "achromatic"]


def dispersion_coefficient(kind: DeflectorKind, voltage: float | None) -> float:
    """d(ln alpha)/d(delta) for a deflector, with delta = (E - E0)/E0 the kinetic-energy
    deviation. Zero when the kind is achromatic or the beam voltage is unknown."""
    if kind == "achromatic" or voltage is None:
        return 0.0
    gamma = lorentz_factor(voltage)
    if kind == "magnetic":  # alpha ~ 1/p
        return -gamma / (1 + gamma)
    if kind == "electrostatic":  # alpha ~ 1/(p v)
        return -(gamma**2 + 1) / (gamma * (gamma + 1))
    raise ValueError(f"Unknown deflector kind {kind!r}")


class Deflector(ComponentBase):
    """Thin dipole deflector: a constant slope kick ``deflection`` = (alpha_x, alpha_y).

    The kick sits in the homogeneous column of the transfer matrix. Off-energy rays are
    deflected by alpha (1 + k delta), with k from :func:`dispersion_coefficient`, which is a
    first-order entry M[x', delta]. It needs ``Rays.voltage``; without it the deflector acts
    as achromatic.
    """

    config_fields = ("deflection", "kind")

    def __init__(
        self,
        deflection: tuple[float, float],
        *,
        z: float,
        kind: DeflectorKind = "magnetic",
        **kwargs,
    ):
        super().__init__(z=z, **kwargs)
        self.deflection = as_parameter(deflection)
        self.kind = kind

    def local_transfer_map(self, order: int = 1, voltage: float | None = None) -> TransferMap:
        k = dispersion_coefficient(self.kind, voltage)
        return deflection_map(self.deflection[0], self.deflection[1], dispersion=k)


class DoubleDeflector(ComponentBase):
    """Two deflectors at ``z`` and ``z_2`` that tilt and shift the beam about a pivot plane.

    It is parameterized by what you control, not by the coil excitations. At the ``pivot``
    plane, every ray leaves displaced by ``beam_shift`` and tilted by ``tilt`` compared with no
    deflection. The two excitations follow from these (see :attr:`excitations`). The
    change of variables is linear and invertible, so nothing is lost. Its benefit is that a
    pure pivot, where the beam tilts but does not move at the pivot, is ``learn("tilt")`` with
    ``beam_shift`` left frozen, and it holds exactly at every optimizer step. Build one from
    measured excitations with :meth:`from_excitations`.

    An extended element: it occupies [z, z_2]. The ``pivot`` is usually below it (e.g. the
    specimen plane). The pivot condition assumes the space from ``z`` to the pivot is
    field-free, and it holds for the reference energy: an off-energy ray is deflected by
    a (1 + k delta), as for a single deflector.

    The schedule splits it into its two thin kicks (:meth:`thin_parts`), so the coils can sit
    inside a lens field or around other components. The kicks are then the two excitations
    above, applied where the coils are; ``tilt`` and ``beam_shift`` keep their meaning at the
    pivot only when nothing else acts between the first coil and the pivot.
    """

    config_fields = ("tilt", "beam_shift", "pivot", "z_2", "kind")

    def __init__(
        self,
        tilt: tuple[float, float],
        *,
        z: float,
        z_2: float,
        pivot: float,
        beam_shift: tuple[float, float] = (0.0, 0.0),
        kind: DeflectorKind = "magnetic",
        **kwargs,
    ):
        super().__init__(z=z, **kwargs)
        if z_2 <= z:
            raise ValueError(f"z_2 ({z_2}) must lie downstream of z ({z}): z_2 > z")
        self.tilt = as_parameter(tilt)
        self.beam_shift = as_parameter(beam_shift)
        self.pivot = as_parameter(pivot)
        self.z_2 = as_parameter(z_2)
        self.kind = kind

    @classmethod
    def from_excitations(
        cls,
        deflection: tuple[float, float],
        deflection_2: tuple[float, float],
        *,
        z: float,
        z_2: float,
        pivot: float,
        **kwargs,
    ) -> Self:
        """From the two deflection angles, e.g. calibrated coil excitations.

        The pair leaves slope a1 + a2 and, at the pivot, displacement
        a1 (z_2 - z) + (a1 + a2)(pivot - z_2).
        """
        a1 = as_tensor(deflection, dtype=get_default_dtype())
        a2 = as_tensor(deflection_2, dtype=get_default_dtype())
        tilt = a1 + a2
        beam_shift = a1 * (z_2 - z) + tilt * (pivot - z_2)
        return cls(tilt, z=z, z_2=z_2, pivot=pivot, beam_shift=beam_shift, **kwargs)

    @property
    def excitations(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The two deflection angles (a1, a2). They invert :meth:`from_excitations`:
        a1 = (beam_shift - tilt (pivot - z_2)) / (z_2 - z) and a2 = tilt - a1."""
        a1 = (self.beam_shift - self.tilt * (self.pivot - self.z_2)) / (self.z_2 - self.z)
        return a1, self.tilt - a1

    @property
    def z_end(self) -> torch.Tensor:
        return self.z_2

    def local_transfer_map(self, order: int = 1, voltage: float | None = None) -> TransferMap:
        k = dispersion_coefficient(self.kind, voltage)
        a1, a2 = self.excitations
        first = deflection_map(a1[0], a1[1], dispersion=k)
        second = deflection_map(a2[0], a2[1], dispersion=k)
        return second @ drift_map(self.z_2 - self.z) @ first

    def thin_parts(self) -> list["_Kick"]:
        """The two coils as thin kicks at ``z`` and ``z_2``.

        Splitting is exact, misalignment included: a constant kick is unchanged by the shift
        and tilt conjugation, and the drift between the coils is a straight line in any frame.
        """
        return [_Kick(self, 0), _Kick(self, 1)]


class _Kick:
    """One coil of a :class:`DoubleDeflector`, as a thin deflector for the schedule.

    It reads the parent's excitations when it acts, so gradients reach ``tilt`` and
    ``beam_shift``. It is not an ``nn.Module``: holding the parent must not register the
    parent as a child of its own part.
    """

    is_field = False

    def __init__(self, parent: DoubleDeflector, index: int):
        self.parent = parent
        self.index = index

    @property
    def name(self) -> str:
        return f"{self.parent.name}[{self.index + 1}]"

    @property
    def z(self) -> torch.Tensor:
        return self.parent.z if self.index == 0 else self.parent.z_2

    z_start = z_end = z

    def thin_parts(self) -> list["_Kick"]:
        return [self]

    def transfer_map(self, order: int = 1, voltage: float | None = None, **kwargs) -> TransferMap:
        k = dispersion_coefficient(self.parent.kind, voltage)
        a = self.parent.excitations[self.index]
        return deflection_map(a[0], a[1], dispersion=k)

    def apply(self, rays: Rays, order: int = 1, **kwargs) -> Rays:
        m = self.transfer_map(order=order, voltage=rays.voltage)
        return rays.replace(state=m.apply(rays.state), z=self.z_end)

    def __repr__(self) -> str:
        return f"_Kick({self.name}, z={float(self.z.detach())})"


class Biprism(ComponentBase):
    """Electrostatic biprism: a wire that kicks rays by ``deflection`` toward it (for a
    positive wire voltage), whichever side they pass.

    The kick direction depends on sign(x), so it is not a polynomial map: ``transfer_map``
    is ``None`` and a system containing one has no overall matrix. Rays that hit the wire
    (|u| < ``wire_radius``) are marked dead.
    """

    config_fields = ("deflection", "orientation", "wire_radius")

    def __init__(
        self,
        deflection: float,
        *,
        z: float,
        orientation: float = 0.0,
        wire_radius: float = 0.0,
        **kwargs,
    ):
        super().__init__(z=z, **kwargs)
        self.deflection = as_parameter(deflection)
        self.orientation = as_parameter(orientation)
        self.wire_radius = as_parameter(wire_radius)

    def local_transfer_map(self, order: int = 1, voltage: float | None = None) -> None:
        return None

    def apply(self, rays: Rays, **kwargs) -> Rays:
        # u: coordinate perpendicular to the wire, measured from the (possibly shifted) wire
        c, s = torch.cos(self.orientation), torch.sin(self.orientation)
        u = (rays.x - self.shift[0]) * c + (rays.y - self.shift[1]) * s
        kick = -self.deflection * torch.sign(u)
        state = rays.state.clone()
        state[..., XP] = state[..., XP] + kick * c
        state[..., YP] = state[..., YP] + kick * s
        alive = rays.alive & (u.abs() >= self.wire_radius)
        return rays.replace(state=state, alive=alive, z=self.z_end)


class Aperture(ComponentBase):
    """Circular aperture of ``radius``. Rays are never removed: a hard aperture clears
    ``Rays.alive`` for rays outside it, so the bundle keeps a static shape.

    With ``edge_width`` > 0 the edge is soft. Rays within the band
    ``radius +- edge_width / 2`` keep a fraction of their ``weight``: a smoothstep that goes
    from 1 inside to 0 outside, linear in r^2 (i.e. in area). That makes the transmitted
    weight, and every weighted quantity downstream (spot size, current, aberration fits), a
    smooth function of ``radius``, so ``learn("radius")`` gets useful gradients. Rays beyond
    the band carry zero weight and are marked dead.

    The gradient only comes from rays inside the band. Pick ``edge_width`` wide enough to
    hold several rays, e.g. a few percent of the beam radius with ``Rays.from_disk``. A hard
    edge (the default) is exact and is what a simulation should use once the radius is fixed.

    The state is unchanged, so the transfer map is the identity and a system with apertures
    still has an overall matrix.
    """

    config_fields = ("radius", "edge_width")

    def __init__(self, radius: float, *, z: float, edge_width: float = 0.0, **kwargs):
        super().__init__(z=z, **kwargs)
        if edge_width < 0 or (edge_width > 0 and edge_width >= 2 * radius):
            raise ValueError(f"edge_width must be in [0, 2 radius), got {edge_width}")
        self.radius = as_parameter(radius)
        self.edge_width = float(edge_width)

    def transmission(self, rays: Rays) -> torch.Tensor:
        """Per-ray transmitted fraction (0 or 1 for a hard edge)."""
        r2 = (rays.x - self.shift[0]) ** 2 + (rays.y - self.shift[1]) ** 2
        if self.edge_width == 0:
            return (r2 <= self.radius**2).to(rays.weight.dtype)
        outer2 = (self.radius + self.edge_width / 2) ** 2
        band = 2 * self.radius * self.edge_width  # outer^2 - inner^2
        t = ((outer2 - r2) / band).clamp(0, 1)
        return t * t * (3 - 2 * t)

    def local_transfer_map(
        self, order: int = 1, voltage: float | None = None, r: float | None = None
    ) -> TransferMap:
        return TransferMap.identity(dtype=self.z.dtype, device=self.z.device)

    def apply(self, rays: Rays, **kwargs) -> Rays:
        t = self.transmission(rays)
        alive = rays.alive & (t > 0)
        if self.edge_width == 0:
            return rays.replace(alive=alive, z=self.z_end)
        return rays.replace(weight=rays.weight * t, alive=alive, z=self.z_end)


class Plane(ComponentBase):
    """A named observation plane. It does nothing to the rays; the solver records the bundle
    here under ``trace.planes[name]``. Make ``z`` learnable to optimize where to look."""

    def __init__(self, *, z: float, name: str | None = None):
        super().__init__(z=z, name=name)

    def local_transfer_map(self, order: int = 1, voltage: float | None = None) -> TransferMap:
        return TransferMap.identity(dtype=self.z.dtype, device=self.z.device)

    def apply(self, rays: Rays, **kwargs) -> Rays:
        return rays.replace(z=self.z_end)

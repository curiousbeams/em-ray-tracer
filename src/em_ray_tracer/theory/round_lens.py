"""Third-order aberrations of a round magnetic lens, and closed forms for the Glaser field.

A field here is a function ``field(n, z)`` that returns the n-th z-derivative of the axial flux
density, B^(n)(z) [T/m^n], at z [m], and zero where there is no field. ``GlaserProfile`` is one.
To check a lens of the package, wrap the tapered profile it traces::

    def field(n, z):
        with torch.no_grad():
            return float(lens.axial_derivative(n, z)["magnetic"])

Lengths are in metres, B in tesla and voltages in volts. The object point is on the axis at
``z_obj`` (off it for the eikonal), and its rays leave with slope alpha.

Spherical aberration
--------------------
For a pure magnetic lens (phi_hat constant) and a point object on the axis (canonical angular
momentum zero), the radial motion in the frame rotating with the Larmor angle follows from the
reduced Lagrangian (up to the constant factor sqrt(phi_hat))

    L = sqrt(1 + r'^2) * sqrt(1 - q A^2),   q = eta^2 / phi_hat,   A = r B/2 - r^3 B''/16 + ...

Order 2 gives the paraxial equation r'' + (q B^2 / 4) r = 0. Order 4 is

    F4 = -r'^4/8 - (q B^2/16) r^2 r'^2 + (q B B''/32 - q^2 B^4/128) r^4

First-order perturbation theory with the Green function of the paraxial equation gives, for the
displacement at the Gaussian image plane, delta = M Cs alpha^3 with the object-side

    Cs = -4 * integral_{z_obj}^{z_img} F4(g, g') dz
       = integral [ g'^4/2 + (q B^2/4) g^2 g'^2 - (q B B''/8) g^4 + (q^2 B^4/32) g^4 ] dz

where g is the paraxial ray with g(z_obj) = 0, g'(z_obj) = 1, and M the magnification. The
image-side coefficient (angles measured on the image side) is M^4 Cs.

Off-axis object points
----------------------
Off the axis the rays carry angular momentum, and the reduced radial Lagrangian is not enough.
In complex form, w = x + iy, the Lagrangian of a round magnetic lens is (over sqrt(phi_hat),
with s = eta / sqrt(phi_hat) and A_theta = r a(r^2))

    L = sqrt(1 + |w'|^2) - s a(|w|^2) Im(conj(w) w'),   a = B/2 - r^2 B''/16 + ...

In the frame rotating with the Larmor angle, w = u e^{i theta}, theta' = beta = s B / 2, and with
J = Im(conj(u) u') this becomes L2 = |u'|^2/2 - beta^2 |u|^2/2 (the paraxial equation
u'' + beta^2 u = 0) and

    L4 = -(|u'|^2 + beta^2 |u|^2 + 2 beta J)^2 / 8 + kappa |u|^2 (J + beta |u|^2),
    kappa = s B'' / 16,

which for J = 0 is the radial F4 above. Along the paraxial ray u = w g + omega h (g and h the
field and axial rays of the object plane, Wronskian 1), |u|^2 and |u'|^2 are linear in
a = |w|^2, b = |omega|^2 and c = Re(conj(w) omega), and J = d = Im(conj(w) omega) is constant.
So the fourth-order eikonal S4, the integral of L4 from the object to the Gaussian image, is a
quadratic form in (a, b, c, d). The same perturbation argument as for Cs gives the third-order
deviation at the image, in the image frame with the rotation and the inversion removed:

    delta_w = 2 d chi / d conj(omega),   chi = -|M| S4(w, omega).

For an axial object point chi = -|M| S_bb |omega|^4, so C30 = -4 |M| S_bb = |M| Cs.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from em_ray_tracer.constants import ETA, relativistic_potential

FieldProfile = Callable[[int, float], float]
"""``field(n, z)``: the n-th z-derivative of the axial flux density at z [T/m^n]."""

EIKONAL_TERMS = ("bb", "bc", "bd", "cc", "ab", "cd", "ac", "ad", "dd")
"""The monomials of S4 in (a, b, c, d), as ``round_lens_eikonal`` returns them. a^2 is left out:
it does not depend on omega."""


def _solve_ivp():
    try:
        from scipy.integrate import solve_ivp
    except ImportError as error:
        raise ImportError(
            'em_ray_tracer.theory integrates with scipy: pip install "em-ray-tracer[theory]"'
        ) from error
    return solve_ivp


@dataclass(frozen=True)
class GlaserProfile:
    """Glaser's bell-shaped field, B(z) = B0 / (1 + ((z - zc) / a)^2) [T], zero outside
    [``z_start``, ``z_end``] (by default nowhere). Call it as ``profile(n, z)`` for B^(n)(z)."""

    B0: float
    a: float
    zc: float = 0.0
    z_start: float = -math.inf
    z_end: float = math.inf

    def __call__(self, n: int, z) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        zeta = (z - self.zc) / self.a
        # 1/(1+zeta^2) = Im[1/(zeta - i)],  d^n/dzeta^n -> (-1)^n n! / (zeta - i)^(n+1)
        value = np.imag((-1.0) ** n * math.factorial(n) / (zeta - 1j) ** (n + 1))
        value = self.B0 * value / self.a**n
        return np.where((z >= self.z_start) & (z <= self.z_end), value, 0.0)


def glaser_paraxial_ray(
    B0: float, a: float, voltage: float, z0: float, r0: complex, rp0: complex, zc: float = 0.0
) -> Callable[[float], complex]:
    """The paraxial ray through a whole Glaser field, in the frame rotating with the Larmor
    angle, that has height ``r0`` and slope ``rp0`` at ``z0``. Returns r(z).

    With z - zc = a cot(t) and r = u / sin(t), the paraxial equation becomes
    u'' + omega^2 u = 0 in t, with omega^2 = 1 + eta^2 B0^2 a^2 / (4 phi_hat).
    """
    k2 = ETA**2 * B0**2 / (4 * relativistic_potential(voltage))
    omega = math.sqrt(1 + k2 * a * a)
    t0 = math.atan2(a, z0 - zc)
    u0 = r0 * math.sin(t0)
    du0 = -a * rp0 / math.sin(t0) + r0 * math.cos(t0)

    def r(z: float) -> complex:
        t = math.atan2(a, z - zc)
        u = u0 * math.cos(omega * (t - t0)) + du0 / omega * math.sin(omega * (t - t0))
        return u / math.sin(t)

    return r


def glaser_larmor_angle(
    B0: float, a: float, voltage: float, z1: float, z2: float, zc: float = 0.0
) -> float:
    """The Larmor rotation [rad] from ``z1`` to ``z2`` in a Glaser field:
    theta = eta / (2 sqrt(phi_hat)) * integral of B dz. A real image adds pi to the rotation of
    the image, which this leaves out."""
    integral = B0 * a * (math.atan((z2 - zc) / a) - math.atan((z1 - zc) / a))
    return ETA / (2 * math.sqrt(relativistic_potential(voltage))) * integral


def cs_integral(
    field: FieldProfile, voltage: float, z_obj: float, z_max: float, *, rtol: float = 1e-12
) -> dict:
    """Spherical aberration of a round magnetic lens from the aberration integral, for a point
    object on the axis at ``z_obj`` and its first Gaussian image before ``z_max``.

    Returns ``{"Cs_object", "Cs_image", "M", "z_img"}``: the object-side Cs [m]
    (delta = M Cs alpha^3), the image-side M^4 Cs [m], the magnification and the image plane.
    """
    q = ETA**2 / relativistic_potential(voltage)

    def rhs(z, y):
        g, gp, c, cp, _ = y
        B, B2 = float(field(0, z)), float(field(2, z))
        qb2 = q * B * B
        return [
            gp,
            -0.25 * qb2 * g,
            cp,
            -0.25 * qb2 * c,
            0.5 * gp**4
            + 0.25 * qb2 * g**2 * gp**2
            - 0.125 * q * B * B2 * g**4
            + (q * q / 32.0) * B**4 * g**4,
        ]

    def image(z, y):  # the axial ray crosses the axis; it starts on it
        return y[0] if z > z_obj else 1.0

    image.terminal = True
    image.direction = -1

    sol = _solve_ivp()(
        rhs,
        (z_obj, z_max),
        [0.0, 1.0, 1.0, 0.0, 0.0],
        method="DOP853",
        rtol=rtol,
        atol=1e-20,
        events=image,
    )
    if not sol.t_events[0].size:
        raise ValueError("no real image before z_max: the axial ray never crosses the axis")
    _, _, magnification, _, cs = sol.y_events[0][0]
    return {
        "Cs_object": float(cs),
        "Cs_image": float(magnification**4 * cs),
        "M": float(magnification),
        "z_img": float(sol.t_events[0][0]),
    }


def _series_field(field: FieldProfile, x: float, y: float, z: float, nmax: int):
    """B_x, B_y, B_z off the axis from the axial profile, the Laplace series to r^(2 nmax)."""
    r2 = x * x + y * y
    bz = bt = 0.0  # B_x = x bt, B_y = y bt
    for n in range(nmax + 1):
        bz += (-1.0) ** n * r2**n * float(field(2 * n, z)) / (4.0**n * math.factorial(n) ** 2)
        if n >= 1:
            bt += (
                (-1.0) ** n
                / (2.0 ** (2 * n - 1) * math.factorial(n - 1) * math.factorial(n))
                * r2 ** (n - 1)
                * float(field(2 * n - 1, z))
            )
    return x * bt, y * bt, bz


def cs_by_tracing(
    field: FieldProfile,
    voltage: float,
    z_obj: float,
    z_img: float,
    magnification: float,
    alphas: tuple[float, float],
    nmax: int = 4,
) -> float:
    """The object-side Cs [m] at zero aperture, by tracing rays with exact kinematics through
    the Laplace series of ``field`` to r^(2 nmax): an independent check of ``cs_integral``.

    Each ray leaves the axial object point with one of the two slopes ``alphas``. The radial
    displacement at ``z_img``, in the Larmor frame, gives delta / (M alpha^3) for each; a
    Richardson step in alpha^2 removes the fifth-order term. Keep the rays within about 1 % of the
    field's width of the axis, so that the step has only that term to remove.
    """
    kappa = ETA / math.sqrt(relativistic_potential(voltage))

    def rhs(z, s):
        x, y, ux, uy, _ = s
        uz = math.sqrt(1.0 - ux * ux - uy * uy)
        bx, by, bz = _series_field(field, x, y, z, nmax)
        xp, yp = ux / uz, uy / uz
        return [xp, yp, kappa * (by - bz * yp), kappa * (-bx + bz * xp), 0.5 * kappa * field(0, z)]

    def delta(alpha):
        ux = alpha / math.sqrt(1.0 + alpha * alpha)
        sol = _solve_ivp()(
            rhs, (z_obj, z_img), [0.0, 0.0, ux, 0.0, 0.0], method="DOP853", rtol=1e-13, atol=1e-22
        )
        x, y, _, _, theta = sol.y[:, -1]
        return (x * math.cos(theta) + y * math.sin(theta)) / (magnification * alpha**3)

    a1, a2 = alphas
    d1, d2 = delta(a1), delta(a2)
    ratio = (a1 / a2) ** 2
    return float((ratio * d2 - d1) / (ratio - 1.0))


def round_lens_eikonal(
    field: FieldProfile, voltage: float, z_obj: float, z_max: float, *, rtol: float = 1e-12
) -> dict:
    """The fourth-order eikonal S4 of a round magnetic lens for the object plane ``z_obj``.

    The paraxial rays are traced to the first axis crossing of the axial ray before ``z_max``,
    the Gaussian image. Returns ``{"S": {term: value}, "M": ..., "z_img": ...}``, with the terms
    of ``EIKONAL_TERMS`` and M the (real) magnification in the rotating frame.
    """
    s = ETA / math.sqrt(relativistic_potential(voltage))

    def rhs(z, y):
        g, gp, h, hp = y[:4]
        beta = 0.5 * s * float(field(0, z))
        kappa = s * float(field(2, z)) / 16.0
        b2 = beta * beta
        ra, rb, rc = gp * gp + b2 * g * g, hp * hp + b2 * h * h, gp * hp + b2 * g * h
        pa, pb, pc = g * g, h * h, g * h
        kb = kappa * beta
        return [
            gp,
            -b2 * g,
            hp,
            -b2 * h,
            -rb * rb / 8 + kb * pb * pb,  # bb
            -rb * rc / 2 + 4 * kb * pb * pc,  # bc
            -beta * rb / 2 + kappa * pb,  # bd
            -rc * rc / 2 + 4 * kb * pc * pc,  # cc
            -ra * rb / 4 + 2 * kb * pa * pb,  # ab
            -beta * rc + 2 * kappa * pc,  # cd
            -ra * rc / 2 + 4 * kb * pa * pc,  # ac
            -beta * ra / 2 + kappa * pa,  # ad
            -b2 / 2,  # dd
        ]

    def image(z, y):  # the axial ray h crosses the axis; it starts on it
        return y[2] if z > z_obj else 1.0

    image.terminal = True
    image.direction = -1

    y0 = [1.0, 0.0, 0.0, 1.0] + [0.0] * len(EIKONAL_TERMS)
    sol = _solve_ivp()(
        rhs, (z_obj, z_max), y0, method="DOP853", rtol=rtol, atol=1e-24, events=image
    )
    if not sol.t_events[0].size:
        raise ValueError("no real image before z_max")
    y = sol.y_events[0][0]
    return {
        "S": dict(zip(EIKONAL_TERMS, map(float, y[4:]))),
        "M": float(y[0]),
        "z_img": float(sol.t_events[0][0]),
    }


def round_lens_deviation(eikonal: dict, w: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """The third-order deviation [m] at the Gaussian image, in the image frame (rotation and
    inversion removed), of rays that leave the object points ``w`` [m] with slopes ``omega``
    (complex arrays), from the ``eikonal`` of :func:`round_lens_eikonal`."""
    S, M = eikonal["S"], abs(eikonal["M"])
    a, b = np.abs(w) ** 2, np.abs(omega) ** 2
    c, d = (np.conj(w) * omega).real, (np.conj(w) * omega).imag
    # d/d conj(omega) of a, b, c, d: 0, omega, w/2, i w/2
    db, dc, dd = omega, w / 2, 1j * w / 2
    grad = (
        S["bb"] * 2 * b * db
        + S["bc"] * (c * db + b * dc)
        + S["bd"] * (d * db + b * dd)
        + S["cc"] * 2 * c * dc
        + S["ab"] * a * db
        + S["cd"] * (d * dc + c * dd)
        + S["ac"] * a * dc
        + S["ad"] * a * dd
        + S["dd"] * 2 * d * dd
    )
    return -2 * M * grad

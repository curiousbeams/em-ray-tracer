"""Independent reference values for the third-order aberrations of a round magnetic lens.

Nothing in here uses em_ray_tracer beyond its physical constants: only numpy and scipy. For
spherical aberration two routes are provided so they can check each other:

* ``glaser_c30``  : the aberration integral, Cs = -4 * integral of the fourth-order term of the
                    reduced Lagrangian over the paraxial object ray (derived below).
* ``trace_cs``    : brute-force ray tracing with exact kinematics and the off-axis field series
                    to high order, extrapolated to zero aperture.

For off-axis object points, ``round_lens_eikonal`` and ``round_lens_deviation`` give every
third-order aberration, isotropic and anisotropic, from the fourth-order eikonal (derived
further down); its spherical part reduces to ``glaser_c30``.

Setup: pure magnetic lens, B(z) = B0 / (1 + ((z - zc)/a)^2) inside [z_start, z_end] and zero
outside (the same truncation a finite component has). Object point on the axis at z_obj, the
rays leave it with slope alpha. Lengths in metres, B in tesla, voltage in volts.

Derivation (pure magnetic, phi_hat constant, canonical angular momentum zero, which holds for a
point object on the axis). In the frame rotating with the Larmor angle the radial motion follows
from the reduced Lagrangian (up to the constant factor sqrt(phi_hat))

    L = sqrt(1 + r'^2) * sqrt(1 - q A^2),   q = eta^2 / phi_hat,   A = r B/2 - r^3 B''/16 + ...

Order 2 gives the paraxial equation r'' + (q B^2 / 4) r = 0. Order 4 is

    F4 = -r'^4/8 - (q B^2/16) r^2 r'^2 + (q B B''/32 - q^2 B^4/128) r^4

First-order perturbation theory with the Green function of the paraxial equation gives, for the
displacement at the Gaussian image plane, delta = M * Cs * alpha^3 with the object-referred

    Cs = -4 * integral_{z_obj}^{z_img} F4(g, g') dz
       = integral [ g'^4/2 + (q B^2/4) g^2 g'^2 - (q B B''/8) g^4 + (q^2 B^4/32) g^4 ] dz

where g is the paraxial ray with g(z_obj) = 0, g'(z_obj) = 1, and M the magnification. The
image-referred coefficient (angle measured at the image side) is M^4 * Cs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp

from em_ray_tracer.constants import ETA, relativistic_potential


@dataclass(frozen=True)
class GlaserLens:
    B0: float
    a: float
    zc: float
    z_start: float
    z_end: float

    def inside(self, z: float) -> bool:
        return self.z_start <= z <= self.z_end

    def deriv(self, n: int, z):
        """n-th z-derivative of the axial profile, zero outside the component."""
        z = np.asarray(z, dtype=float)
        zeta = (z - self.zc) / self.a
        # 1/(1+zeta^2) = Im[1/(zeta - i)],  d^n/dzeta^n -> (-1)^n n! / (zeta - i)^(n+1)
        val = np.imag((-1.0) ** n * math.factorial(n) / (zeta - 1j) ** (n + 1))
        val = self.B0 * val / self.a**n
        return np.where((z >= self.z_start) & (z <= self.z_end), val, 0.0)


def glaser_c30(lens: GlaserLens, voltage: float, z_obj: float, *, rtol: float = 1e-12) -> dict:
    """Aberration-integral value of Cs for a point object on the axis at z_obj."""
    q = ETA**2 / relativistic_potential(voltage)
    if z_obj >= lens.z_end:
        raise ValueError("object must be upstream of the end of the component")

    # field-free drift from the object up to the start of the field
    z0 = max(z_obj, lens.z_start)
    d = z0 - z_obj
    g, gp, c, cp, integral = d, 1.0, 1.0, 0.0, 0.5 * d

    def rhs(z, y):
        g, gp, c, cp, _ = y
        B, B2 = float(lens.deriv(0, z)), float(lens.deriv(2, z))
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

    def hits_axis(z, y):
        return y[0]

    hits_axis.terminal = True
    hits_axis.direction = -1

    sol = solve_ivp(
        rhs,
        (z0, lens.z_end),
        [g, gp, c, cp, integral],
        method="DOP853",
        rtol=rtol,
        atol=1e-20,
        events=hits_axis,
    )
    g, gp, c, cp, integral = sol.y[:, -1]
    if sol.t_events[0].size:
        z_img = float(sol.t_events[0][0])  # image plane inside the field region
    else:
        if gp >= 0:
            raise ValueError("no real image: the object ray never crosses the axis")
        z_img = lens.z_end - g / gp  # exact: straight line after the lens
        dz = z_img - lens.z_end
        integral += 0.5 * gp**4 * dz
        c, cp = c + cp * dz, cp
    magnification = float(c)
    cs = float(integral)
    return {
        "Cs_object": cs,
        "Cs_image": magnification**4 * cs,
        "M": magnification,
        "z_img": float(z_img),
    }


def _series_field(lens: GlaserLens, x, y, z, nmax=4):
    """B_x, B_y, B_z from the axial profile, Laplace series to r^(2*nmax)."""
    r2 = x * x + y * y
    bz = np.zeros_like(r2)
    bt = np.zeros_like(r2)  # B_x = x * bt, B_y = y * bt
    for n in range(nmax + 1):
        bz += (-1.0) ** n * r2**n * lens.deriv(2 * n, z) / (4.0**n * math.factorial(n) ** 2)
        if n >= 1:
            bt += (
                (-1.0) ** n
                / (2.0 ** (2 * n - 1) * math.factorial(n - 1) * math.factorial(n))
                * r2 ** (n - 1)
                * lens.deriv(2 * n - 1, z)
            )
    return x * bt, y * bt, bz


def trace_cs(
    lens: GlaserLens,
    voltage: float,
    z_obj: float,
    z_img: float,
    magnification: float,
    alphas=None,
    nmax: int = 4,
) -> float:
    """Zero-aperture Cs from exact-kinematics tracing through the series field.

    Integrates the exact Lorentz equation in z (state: x, y, ux = x'/rho, uy = y'/rho, plus the
    paraxial Larmor angle to fix the sign of the radial displacement), reads the radial
    displacement at z_img, forms delta / (M alpha^3) and Richardson-extrapolates in alpha^2.
    """
    kappa = ETA / math.sqrt(relativistic_potential(voltage))
    if alphas is None:
        # keep the ray height at the lens centre below ~1% of a, so the Richardson step only has
        # to remove the fifth-order term
        s0 = 0.01 * lens.a / max(abs(lens.zc - z_obj), lens.a)
        alphas = (s0, s0 / 2)

    def rhs(z, s):
        x, y, ux, uy, _ = s
        uz = math.sqrt(1.0 - ux * ux - uy * uy)
        bx, by, bz = (float(v) for v in _series_field(lens, np.array(x), np.array(y), z, nmax))
        xp, yp = ux / uz, uy / uz
        return [
            xp,
            yp,
            kappa * (by - bz * yp),
            kappa * (-bx + bz * xp),
            0.5 * kappa * float(lens.deriv(0, z)),
        ]

    def delta(alpha):
        rho = math.sqrt(1.0 + alpha * alpha)
        ux, uy = alpha / rho, 0.0
        x = y = theta = 0.0
        z = z_obj
        if z_obj < lens.z_start:  # exact drift
            dz = lens.z_start - z_obj
            uz = math.sqrt(1 - ux * ux - uy * uy)
            x, y, z = x + ux / uz * dz, y + uy / uz * dz, lens.z_start
        z_stop = min(z_img, lens.z_end)
        sol = solve_ivp(
            rhs, (z, z_stop), [x, y, ux, uy, theta], method="DOP853", rtol=1e-13, atol=1e-22
        )
        x, y, ux, uy, theta = sol.y[:, -1]
        if z_img > z_stop:  # exact drift to the image plane
            uz = math.sqrt(1 - ux * ux - uy * uy)
            dz = z_img - z_stop
            x, y = x + ux / uz * dz, y + uy / uz * dz
        return (x * math.cos(theta) + y * math.sin(theta)) / (magnification * alpha**3)

    (a1, a2) = alphas
    d1, d2 = delta(a1), delta(a2)
    r = (a1 / a2) ** 2
    return float((r * d2 - d1) / (r - 1.0))  # removes the alpha^2 (fifth-order) term


# ------------------------------------------------------------------ off-axis third order
#
# For an object point off the axis the rays carry angular momentum, so the reduced radial
# Lagrangian above is not enough. In complex form, w = x + iy, the full Lagrangian of a round
# magnetic lens is (over sqrt(phi_hat), with s = eta / sqrt(phi_hat) and A_theta = r a(r^2))
#
#     L = sqrt(1 + |w'|^2) - s a(|w|^2) Im(conj(w) w'),   a = B/2 - r^2 B''/16 + ...
#
# In the frame rotating with the Larmor angle, w = u e^{i theta}, theta' = beta = s B / 2, and
# with J = Im(conj(u) u') this becomes L2 = |u'|^2/2 - beta^2 |u|^2/2 (the paraxial equation
# u'' + beta^2 u = 0) and
#
#     L4 = -(|u'|^2 + beta^2 |u|^2 + 2 beta J)^2 / 8 + kappa |u|^2 (J + beta |u|^2),
#     kappa = s B'' / 16,
#
# which for J = 0 is the radial F4 above. Along the paraxial ray u = w g + omega h (g, h the
# field and axial rays of the object plane, Wronskian 1), |u|^2 and |u'|^2 are linear in
# a = |w|^2, b = |omega|^2, c = Re(conj(w) omega), and J = d = Im(conj(w) omega) is constant.
# So the fourth-order eikonal S4 = integral of L4 from the object to the Gaussian image is a
# quadratic form in (a, b, c, d). First-order perturbation theory (the same Green-function
# argument as for Cs) gives the third-order deviation at the image, in the image frame with the
# rotation and the inversion of the image removed:
#
#     delta_w = 2 d chi / d conj(omega),   chi = -|M| S4(w, omega).
#
# For an axial object point chi = -|M| S[b^2] |omega|^4, i.e. C30 = |M| Cs_object as above.

# monomials of S4 in (a, b, c, d); a^2 is left out (it does not depend on omega)
MONOMIALS = ("bb", "bc", "bd", "cc", "ab", "cd", "ac", "ad", "dd")


def round_lens_eikonal(field, field_dd, voltage: float, z_obj: float, z_max: float, *, rtol=1e-12):
    """Coefficients of the fourth-order eikonal S4 of a round magnetic lens, object at z_obj.

    ``field(z)`` and ``field_dd(z)`` return B and B'' [T, T/m^2] at z as floats (zero where
    there is no field). The paraxial rays are traced to the first axis crossing of the axial
    ray before ``z_max``: the Gaussian image. Returns ``{"S": {monomial: value}, "M": ...,
    "z_img": ...}``, M being the (real) magnification in the rotating frame.
    """
    s = ETA / math.sqrt(relativistic_potential(voltage))

    def rhs(z, y):
        g, gp, h, hp = y[:4]
        beta = 0.5 * s * field(z)
        kappa = s * field_dd(z) / 16.0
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

    def image(z, y):
        return y[2] if z > z_obj else 1.0

    image.terminal = True
    image.direction = -1

    y0 = [1.0, 0.0, 0.0, 1.0] + [0.0] * len(MONOMIALS)
    sol = solve_ivp(rhs, (z_obj, z_max), y0, method="DOP853", rtol=rtol, atol=1e-24, events=image)
    if not sol.t_events[0].size:
        raise ValueError("no real image before z_max")
    y = sol.y_events[0][0]
    return {"S": dict(zip(MONOMIALS, y[4:])), "M": float(y[0]), "z_img": float(sol.t_events[0][0])}


def round_lens_deviation(eikonal: dict, w: np.ndarray, omega: np.ndarray) -> np.ndarray:
    """Third-order deviation at the Gaussian image, image frame (rotation and inversion
    removed), for rays leaving object points ``w`` with slopes ``omega`` (complex arrays)."""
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

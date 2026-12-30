"""Third-order and chromatic aberrations of round lenses, and closed forms for the Glaser field.

A magnetic field here is a function ``field(n, z)`` that returns the n-th z-derivative of the
axial flux density, B^(n)(z) [T/m^n], at z [m], and zero where there is no field.
``GlaserProfile`` is one. An electrostatic field is a function ``potential(n, z)`` that returns
the n-th z-derivative of the lens's axial potential [V/m^n], zero far from the lens, so that an
electron of the beam ``voltage`` has the kinetic potential voltage + potential(0, z), as in the
package. ``SchiskeProfile`` is one. A profile may return a numpy array or a torch tensor on any
device. To check a lens of the package, wrap the tapered profile it traces::

    def field(n, z):
        with torch.no_grad():
            return lens.axial_derivative(n, torch.as_tensor(z))["magnetic"]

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

Electrostatic and mixed lenses, and chromatic aberration
--------------------------------------------------------
With an electrostatic field the potential varies along the ray. For meridional rays from an
axial point, in the frame rotating with the Larmor angle, the same elimination of the angular
motion gives the reduced Lagrangian (over sqrt(2 m e))

    L = sqrt(1 + r'^2) * sqrt(F),   F = phi_hat(r, z) - eta^2 A^2 = F0 + F2 r^2 + F4 r^4 + ...

with phi the kinetic potential on the axis, phi_hat = phi (1 + eps phi), eps = e / 2 m c^2,
gamma = 1 + 2 eps phi, and

    F0 = phi_hat,   F2 = -(gamma phi'' + eta^2 B^2) / 4,
    F4 = gamma phi'''' / 64 + eps phi''^2 / 16 + eta^2 B B'' / 16.

Order 2 is the paraxial equation phi_hat r'' + (gamma phi' / 2) r' + ((gamma phi'' + eta^2 B^2)
/ 4) r = 0. Order 4 is

    L4 = sqrt(phi_hat) [-r'^4/8 + F2 r^2 r'^2 / (4 phi_hat)
                        + (F4 / (2 phi_hat) - F2^2 / (8 phi_hat^2)) r^4].

The Wronskian of two paraxial rays is now sqrt(phi_hat) times the plain one, so the argument
above gives delta = M Cs alpha^3 with

    Cs = -4 / sqrt(phi_hat_o) * integral of L4(g, g') dz,

which for a magnetic lens is the integral above. A change D of the kinetic potential everywhere,
which is a change of the electron's energy, adds D dL2/dphi to the paraxial Lagrangian, and the
same argument gives the chromatic deviation at the image, delta = -M Cc alpha d, with
d = gamma_o D / phi_hat_o the relative change of phi_hat at the object and

    Cc = 2 sqrt(phi_hat_o) / gamma_o * integral of dL2/dphi (g, g') dz,
    dL2/dphi = gamma r'^2 / (4 sqrt(phi_hat))
               + (r^2 / 2) [gamma (gamma phi'' + eta^2 B^2) / (8 phi_hat^(3/2))
                            - eps phi'' / (2 sqrt(phi_hat))].

For a magnetic lens this is Cc = eta^2 / (4 phi_hat) * integral of B^2 g^2 dz. The package's
energy deviation is relative to the kinetic energy of the beam voltage V, delta_E = D / V, so
d = kappa delta_E with kappa = gamma_o V / phi_hat_o (``kappa`` in the results), which differs
from gamma_o phi_o / phi_hat_o when the object sits inside an electrostatic field. Neither
integral is integrated by parts, so the object and the image may lie inside the field.
Image-side values refer the slope to the image side, alpha_i = alpha sqrt(phi_hat_o / phi_hat_i)
/ M, so Cs_i = M^4 (phi_hat_i / phi_hat_o)^(3/2) Cs and Cc_i = M^2 (phi_hat_i / phi_hat_o)^(1/2)
Cc, for the same d.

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
import torch

from em_ray_tracer.constants import ETA, REST_ENERGY_EV, relativistic_potential

FieldProfile = Callable[[int, float], float]
"""``field(n, z)``: the n-th z-derivative of the axial flux density at z [T/m^n]."""

PotentialProfile = Callable[[int, float], float]
"""``potential(n, z)``: the n-th z-derivative of the lens's axial potential at z [V/m^n], zero
far from the lens; the kinetic potential is the beam voltage plus potential(0, z)."""

EPS = 1 / (2 * REST_ENERGY_EV)
"""e / 2 m c^2 [1/V]: phi_hat = phi (1 + EPS phi)."""

EIKONAL_TERMS = ("bb", "bc", "bd", "cc", "ab", "cd", "ac", "ad", "dd")
"""The monomials of S4 in (a, b, c, d), as ``round_lens_eikonal`` returns them. a^2 is left out:
it does not depend on omega."""


def _integrate():
    """scipy.integrate, which the integrals need."""
    try:
        from scipy import integrate
    except ImportError as error:
        raise ImportError(
            'em_ray_tracer.theory integrates with scipy: pip install "em-ray-tracer[theory]"'
        ) from error
    return integrate


def _solve_ivp():
    return _integrate().solve_ivp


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


@dataclass(frozen=True)
class SchiskeProfile:
    """Schiske's model of an einzel lens, phi(z) = -k^2 voltage / (1 + ((z - zc) / a)^2) [V]: the
    lens's axial potential, which lowers the kinetic potential of a beam of ``voltage`` to
    voltage (1 - k^2) at the centre, zero outside [``z_start``, ``z_end``]. Call it as
    ``profile(n, z)`` for phi^(n)(z), like ``SchiskeField`` of the package."""

    k: float
    a: float
    voltage: float
    zc: float = 0.0
    z_start: float = -math.inf
    z_end: float = math.inf

    def __call__(self, n: int, z) -> np.ndarray:
        bell = GlaserProfile(1.0, self.a, self.zc, self.z_start, self.z_end)
        return -(self.k**2) * self.voltage * bell(n, z)


def _evaluate(profile, n: int, z: np.ndarray) -> np.ndarray:
    """profile(n, z) at every z: one call if it takes arrays, else one call per point."""
    if profile is None:
        return np.zeros_like(z)
    try:
        values = _host(profile(n, z))
        if values.shape == z.shape:
            return values
    except (TypeError, ValueError):
        pass
    return np.array([float(profile(n, float(zi))) for zi in z.ravel()]).reshape(z.shape)


def _host(values) -> np.ndarray:
    """values as a float array; a tensor is detached and copied from its device first."""
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu()
    return np.asarray(values, dtype=float)


def _axial(z, voltage, field, potential) -> dict:
    """The kinetic potential and the derivatives the integrals need, at z (a float or an array)."""
    z = np.asarray(z, dtype=float)
    return {
        "phi": voltage + _evaluate(potential, 0, z),
        "phi1": _evaluate(potential, 1, z),
        "phi2": _evaluate(potential, 2, z),
        "phi4": _evaluate(potential, 4, z),
        "B": _evaluate(field, 0, z),
        "B2": _evaluate(field, 2, z),
    }


def _integrands(axial: dict, g, gp, g2=None, gp2=None):
    """The integrands of Cs and Cc along the axial ray (module docstring): -4 L4 and dL2/dphi.
    ``g2`` and ``gp2`` (g^2 and g'^2) default to the squares of g and g'."""
    phi = axial["phi"]
    phi_hat = phi * (1 + EPS * phi)
    gamma = 1 + 2 * EPS * phi
    root = np.sqrt(phi_hat)
    eta2b2 = ETA**2 * axial["B"] ** 2
    f2 = -(gamma * axial["phi2"] + eta2b2) / 4
    f4 = (
        gamma * axial["phi4"] / 64
        + EPS * axial["phi2"] ** 2 / 16
        + ETA**2 * axial["B"] * axial["B2"] / 16
    )
    g2 = g * g if g2 is None else g2
    gp2 = gp * gp if gp2 is None else gp2
    cs = root * (
        gp2**2 / 2
        - f2 / phi_hat * g2 * gp2
        - (2 * f4 / phi_hat - f2**2 / (2 * phi_hat**2)) * g2**2
    )
    cc = gamma * gp2 / (4 * root) + g2 / 2 * (
        gamma * (gamma * axial["phi2"] + eta2b2) / (8 * phi_hat * root)
        - EPS * axial["phi2"] / (2 * root)
    )
    return cs, cc


def _coefficients(cs_integral, cc_integral, voltage, phi_o, phi_i, magnification, z_img) -> dict:
    hat_o, hat_i = relativistic_potential(phi_o), relativistic_potential(phi_i)
    gamma_o = 1 + 2 * EPS * phi_o
    cs = cs_integral / math.sqrt(hat_o)
    cc = 2 * math.sqrt(hat_o) / gamma_o * cc_integral
    ratio = hat_i / hat_o
    return {
        "Cs_object": float(cs),
        "Cs_image": float(magnification**4 * ratio**1.5 * cs),
        "Cc_object": float(cc),
        "Cc_image": float(magnification**2 * math.sqrt(ratio) * cc),
        "kappa": float(gamma_o * voltage / hat_o),
        "M": float(magnification),
        "z_img": float(z_img),
    }


def round_lens_integrals(
    voltage: float,
    z_obj: float,
    z_max: float,
    *,
    field: FieldProfile | None = None,
    potential: PotentialProfile | None = None,
    rtol: float = 1e-12,
) -> dict:
    """Cs and Cc of a round lens, magnetic (``field``), electrostatic (``potential``) or both,
    from the aberration integrals of the module docstring, relativistic, for a point object on
    the axis at ``z_obj`` and its first Gaussian image before ``z_max``. The paraxial rays are
    integrated here, with scipy, independently of the tracer.

    Returns ``{"Cs_object", "Cs_image", "Cc_object", "Cc_image", "kappa", "M", "z_img"}``: at
    the image, delta = M Cs alpha^3 - M Cc alpha d, with alpha the object-side slope and d the
    relative change of phi_hat at the object; ``kappa`` turns the package's energy deviation, which
    is relative to the beam ``voltage``, into d = kappa delta_E. Image-side values refer to the
    image-side slope, and M is the magnification in the Larmor frame.
    """
    if field is None and potential is None:
        raise ValueError("give the magnetic field, the electrostatic potential, or both")

    def rhs(z, y):
        g, gp, c, cp = y[:4]
        axial = _axial(z, voltage, field, potential)
        phi = float(axial["phi"])
        phi_hat, gamma = relativistic_potential(phi), 1 + 2 * EPS * phi
        damping = gamma * float(axial["phi1"]) / (2 * phi_hat)
        k = (gamma * float(axial["phi2"]) + ETA**2 * float(axial["B"]) ** 2) / (4 * phi_hat)
        cs, cc = _integrands(axial, g, gp)
        return [gp, -damping * gp - k * g, cp, -damping * cp - k * c, float(cs), float(cc)]

    def image(z, y):  # the axial ray crosses the axis; it starts on it
        return y[0] if z > z_obj else 1.0

    image.terminal = True
    image.direction = -1

    sol = _solve_ivp()(
        rhs,
        (z_obj, z_max),
        [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        method="DOP853",
        rtol=rtol,
        atol=1e-20,
        events=image,
    )
    if not sol.t_events[0].size:
        raise ValueError("no real image before z_max: the axial ray never crosses the axis")
    z_img = float(sol.t_events[0][0])
    _, _, magnification, _, cs, cc = sol.y_events[0][0]
    phi_o = float(_axial(z_obj, voltage, field, potential)["phi"])
    phi_i = float(_axial(z_img, voltage, field, potential)["phi"])
    return _coefficients(cs, cc, voltage, phi_o, phi_i, magnification, z_img)


def _crossing(z, g, gp) -> tuple[float, float]:
    """Where the cubic through (g, g') at z[0] and z[1] is zero, and its slope there."""
    h = z[1] - z[0]

    def cubic(t):  # Hermite basis on t in [0, 1]
        t2, t3 = t * t, t * t * t
        value = (2 * t3 - 3 * t2 + 1) * g[0] + (t3 - 2 * t2 + t) * h * gp[0]
        value += (-2 * t3 + 3 * t2) * g[1] + (t3 - t2) * h * gp[1]
        slope = (6 * t2 - 6 * t) * g[0] + (3 * t2 - 4 * t + 1) * h * gp[0]
        slope += (-6 * t2 + 6 * t) * g[1] + (3 * t2 - 2 * t) * h * gp[1]
        return value, slope / h

    t = g[0] / (g[0] - g[1])  # the straight line's zero, then Newton on the cubic
    for _ in range(20):
        value, slope = cubic(t)
        t = min(max(t - value / (slope * h), 0.0), 1.0)
    return z[0] + t * h, cubic(t)[1]


def aberration_integrals(
    z,
    ray,
    slope,
    voltage: float,
    *,
    field: FieldProfile | None = None,
    potential: PotentialProfile | None = None,
) -> dict:
    """Cs and Cc from the aberration integrals along an axial fundamental ray that you traced,
    for instance with the package's paraxial solver (``trace(record=True)``).

    ``z``, ``ray`` and ``slope`` sample the ray from the axial object point, where ``ray`` is 0,
    to its Gaussian image or beyond, increasing in z; repeated z are dropped. The integrals stop
    at the first crossing of the axis, found between samples on the cubic through the ray and its
    slope. The ray is either real, in the frame rotating with the Larmor angle, or complex,
    x + iy and x' + iy' in the laboratory, which this turns into the rotating frame. Its starting
    slope sets the scale. The integrals are evaluated with Simpson's rule on the samples, so
    their accuracy is that of the sampling. Returns the same as :func:`round_lens_integrals`.
    """
    integrate = _integrate()

    if field is None and potential is None:
        raise ValueError("give the magnetic field, the electrostatic potential, or both")
    z = np.asarray(z, dtype=float)
    ray, slope = np.asarray(ray), np.asarray(slope)
    if np.any(np.diff(z) < 0):
        raise ValueError("z must increase along the ray")
    keep = np.concatenate([[True], np.diff(z) > 0])
    z, ray, slope = z[keep], ray[keep], slope[keep]
    axial = _axial(z, voltage, field, potential)

    if np.iscomplexobj(ray) or np.iscomplexobj(slope):
        # the Larmor frame: u = w exp(-i theta), theta' = eta B / (2 sqrt(phi_hat)), so
        # u' = (w' - i theta' w) exp(-i theta); a meridional ray keeps one direction there
        turn = ETA * axial["B"] / (2 * np.sqrt(relativistic_potential(axial["phi"])))
        theta = integrate.cumulative_simpson(turn, x=z, initial=0.0)
        u = ray * np.exp(-1j * theta)
        up = (slope - 1j * turn * ray) * np.exp(-1j * theta)
    else:
        u, up = ray.astype(complex), slope.astype(complex)
    start = abs(up[0])
    if start == 0:
        raise ValueError("the ray must leave the object with a nonzero slope")
    if abs(u[0]) > 1e-9 * np.abs(u).max():
        raise ValueError(f"the ray must start on the axis; it starts {abs(u[0]):.2e} m off it")
    direction = np.conj(up[0]) / start
    g, gp = (u * direction).real / start, (up * direction).real / start  # signed, unit slope

    leaving = np.nonzero(g > 1e-3 * g.max())[0]
    after = leaving[0] if leaving.size else len(g)
    crossings = np.nonzero((g[after:-1] > 0) & (g[after + 1 :] <= 0))[0]
    if not crossings.size:
        raise ValueError("the ray does not cross the axis again: it does not reach an image")
    i = after + crossings[0]
    z_img, gp_img = _crossing(z[i : i + 2], g[i : i + 2], gp[i : i + 2])
    z = np.append(z[: i + 1], z_img)
    g2 = np.append(np.abs(u[: i + 1] / start) ** 2, 0.0)
    gp2 = np.append(np.abs(up[: i + 1] / start) ** 2, gp_img**2)
    axial = {
        key: np.append(value[: i + 1], _axial(z_img, voltage, field, potential)[key])
        for key, value in axial.items()
    }

    cs, cc = _integrands(axial, None, None, g2=g2, gp2=gp2)
    hat_o, hat_i = (
        relativistic_potential(axial["phi"][0]),
        relativistic_potential(axial["phi"][-1]),
    )
    magnification = math.sqrt(hat_o / hat_i) / gp_img  # the Wronskian, with g' = 1 at the object
    phi_o, phi_i = axial["phi"][0], axial["phi"][-1]
    return _coefficients(
        integrate.simpson(cs, x=z),
        integrate.simpson(cc, x=z),
        voltage,
        phi_o,
        phi_i,
        magnification,
        z_img,
    )


def cs_integral(
    field: FieldProfile, voltage: float, z_obj: float, z_max: float, *, rtol: float = 1e-12
) -> dict:
    """Spherical aberration of a round magnetic lens from the aberration integral, for a point
    object on the axis at ``z_obj`` and its first Gaussian image before ``z_max``.

    Returns ``{"Cs_object", "Cs_image", "M", "z_img"}``: the object-side Cs [m]
    (delta = M Cs alpha^3), the image-side M^4 Cs [m], the magnification and the image plane.
    :func:`round_lens_integrals` gives Cc too, and takes electrostatic lenses.
    """
    out = round_lens_integrals(voltage, z_obj, z_max, field=field, rtol=rtol)
    return {key: out[key] for key in ("Cs_object", "Cs_image", "M", "z_img")}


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

"""Image rotation fitted from the rays (the paraxial Larmor angle is
``OpticalSystem.larmor_angle``), and the inversion of a real image."""

import torch

from em_ray_tracer.rays import Rays


def with_inversion(theta: torch.Tensor | float, rays_in: Rays, rays_out: Rays) -> torch.Tensor:
    """``theta`` or ``theta + pi``: the full image rotation, the inversion of a real image
    included.

    A rotation fitted from ray positions is defined modulo pi, and the Larmor angle leaves out
    the pi of an inverted image. Removing too little turns every fitted coefficient's sign, so
    an uncorrected round lens would show a negative C30 at a real inverted image. The paraxial
    slope map settles it: the output slopes follow omega_out ~ e^{i theta} D omega_in, and
    theta + pi is taken where D < 0. With no spread in the input slopes (a parallel beam)
    ``theta`` is returned as it is.
    """
    theta = torch.as_tensor(theta, dtype=rays_in.state.dtype, device=rays_in.state.device)
    weight = rays_out.weight * (rays_in.alive & rays_out.alive)
    norm = weight.sum(-1, keepdim=True).clamp_min(torch.finfo(theta.dtype).tiny)
    d_omega = rays_in.slope - (rays_in.slope * weight).sum(-1, keepdim=True) / norm
    # sum_k w_k conj(d_omega_k) omega_out_k ~ e^{i theta} D sum_k w_k |d_omega_k|^2
    corr = (weight * d_omega.conj() * rays_out.slope).sum(-1)
    flip = (corr * torch.exp(-1j * theta.detach())).real < 0
    return torch.where(flip, theta + torch.pi, theta)


def _wrap_pi(theta):
    """Wrap to [-pi/2, pi/2), period pi."""
    return torch.remainder(theta + torch.pi / 2, torch.pi) - torch.pi / 2


# region --- direct fit ---
@torch.no_grad()
def fit_rotation(
    w: torch.Tensor,
    omega: torch.Tensor,
    w_out: torch.Tensor,
    weight: torch.Tensor | None = None,
    spread_tol: tuple[float, float] | None = None,
) -> torch.Tensor:
    if weight is None:
        weight = torch.ones_like(w.real)
    rho, nw, no = _joint_conditioning(w, omega, weight)

    if spread_tol is None:
        spread_tol = (1e-10, 1e-10)

    w_ok = nw > spread_tol[0]
    o_ok = no > spread_tol[1]

    if w_ok and o_ok and (rho < 0.9).all():
        theta = _fit_rotation_joint(w, omega, w_out, weight)
    elif o_ok and not w_ok:
        theta = _phase(omega, w_out, weight)
    elif w_ok and not o_ok:
        theta = _phase(w, w_out, weight)
    else:
        raise ValueError("Neither w nor omega has spread; the rotation is not determined.")

    return theta


def _fit_rotation_joint(w, omega, w_out, weight):
    sw = weight.sqrt().unsqueeze(-1)
    A = torch.stack([w, omega, torch.ones_like(w)], dim=-1) * sw  # (N, 3)
    c = torch.linalg.lstsq(A, (w_out.unsqueeze(-1) * sw)).solution.squeeze(-1)
    s = c[..., 0] ** 2 + c[..., 1] ** 2
    return 0.5 * torch.atan2(s.imag, s.real)  # defined modulo pi


def _joint_conditioning(w, omega, weight):
    def norm(x):
        return (x.abs().pow(2) * weight).sum(-1).sqrt()

    norm_w, norm_o, nweight = norm(w), norm(omega), norm(torch.ones_like(omega.real))
    cross = (w * omega.conj() * weight).sum(-1).abs()
    rho = cross / (norm_w * norm_o).clamp_min(1e-300)
    return rho, norm_w / nweight, norm_o / nweight


def _phase(ref, w_out, weight):
    z = (w_out * ref.conj() * weight).sum(-1)
    return _wrap_pi(torch.atan2(z.imag, z.real))


def from_one_point(rays_in: Rays, rays_out: Rays) -> bool:
    """Whether ``fit_rotation`` reads the rotation from the slopes alone: the rays leave one
    point (no spread in position), so the angle is the phase of how the positions at the plane
    follow the input slopes. Bundles in batches are left out."""
    if rays_out.w.dim() != 1:
        return False
    weight = rays_out.weight * (rays_in.alive & rays_out.alive)
    _, spread_w, spread_omega = _joint_conditioning(rays_in.w, rays_in.slope, weight)
    return bool(spread_w <= 1e-10 and spread_omega > 1e-10)


def rotation_mismatch(theta: torch.Tensor, larmor: torch.Tensor) -> float:
    """|theta - larmor| modulo pi [rad]: the fitted rotation is only defined modulo pi."""
    return float(_wrap_pi(torch.as_tensor(theta) - larmor).abs())


# endregion --- direct fit ---

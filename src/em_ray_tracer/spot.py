"""Spot-size measures of a ray bundle at a plane: RMS radius and FW50.

Both centre on the weighted centroid and weight each ray by ``weight * alive``, so they
measure current when the rays sample the beam uniformly (``Rays.from_disk``).
"""

import torch

from em_ray_tracer.rays import Rays


def _weights(rays: Rays) -> torch.Tensor:
    return rays.weight * rays.alive.to(rays.weight.dtype)


def centroid(rays: Rays) -> torch.Tensor:
    """The weighted mean complex position x + iy."""
    w = _weights(rays)
    return (rays.w * w).sum(-1) / w.sum(-1)


def rms_radius(rays: Rays) -> torch.Tensor:
    """The weighted RMS distance of the rays from their centroid."""
    w = _weights(rays)
    r2 = (rays.w - centroid(rays).unsqueeze(-1)).abs() ** 2
    return torch.sqrt((r2 * w).sum(-1) / w.sum(-1))


def fw50(rays: Rays, fraction: float = 0.5) -> torch.Tensor:
    """The diameter of the circle, centred on the centroid, that holds ``fraction`` of the
    weight: the FW50 of probe-size work (Barth and Kruit) for the default one half.

    The radius is interpolated between the two rays whose cumulative weight brackets the
    fraction, so it moves smoothly with the rays and carries gradients. It is only as good as
    the sampling: use enough rays, sampled uniformly in current.
    """
    if not 0 < fraction < 1:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}")
    w = _weights(rays)
    r = (rays.w - centroid(rays).unsqueeze(-1)).abs()
    order = torch.argsort(r.detach(), dim=-1)
    r_sorted, w_sorted = torch.gather(r, -1, order), torch.gather(w, -1, order)
    # each ray's weight counted at its midpoint, so a single ray's radius sits at its half
    cumulative = torch.cumsum(w_sorted, -1) - w_sorted / 2
    target = fraction * w.sum(-1, keepdim=True)
    hi = torch.searchsorted(cumulative.detach().contiguous(), target.detach().contiguous())
    hi = hi.clamp(1, r.shape[-1] - 1)
    lo = hi - 1
    c_lo, c_hi = torch.gather(cumulative, -1, lo), torch.gather(cumulative, -1, hi)
    r_lo, r_hi = torch.gather(r_sorted, -1, lo), torch.gather(r_sorted, -1, hi)
    t = ((target - c_lo) / (c_hi - c_lo).clamp_min(torch.finfo(r.dtype).tiny)).clamp(0, 1)
    return (2 * (r_lo + t * (r_hi - r_lo))).squeeze(-1)

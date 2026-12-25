import math

import torch

from em_ray_tracer import Rays, SpotSize, fw50, rms_radius
from em_ray_tracer.constants import get_default_dtype


def _disc(n=100_000, radius=1.0, centre=(0.3, -0.2)):
    k = torch.arange(n, dtype=get_default_dtype())
    r = radius * torch.sqrt((k + 0.5) / n)
    a = k * math.pi * (3 - math.sqrt(5))
    state = torch.zeros(n, 5, dtype=get_default_dtype())
    state[:, 0], state[:, 2] = r * torch.cos(a) + centre[0], r * torch.sin(a) + centre[1]
    return Rays.from_state(state)


def test_fw50_and_rms_of_a_uniform_disc():
    rays = _disc()
    assert abs(float(fw50(rays)) - math.sqrt(2)) < 1e-4
    assert abs(float(rms_radius(rays)) - 1 / math.sqrt(2)) < 1e-4


def test_fw50_ignores_a_halo_that_dominates_the_rms():
    core = _disc(10_000, centre=(0.0, 0.0))
    state = core.state.clone()
    ring = torch.arange(500, dtype=state.dtype) * (2 * math.pi / 500)
    state[-500:, 0], state[-500:, 2] = 100 * torch.cos(ring), 100 * torch.sin(ring)  # 5% halo
    halo = Rays.from_state(state)
    assert float(rms_radius(halo)) > 10 * float(rms_radius(core))
    assert float(fw50(halo)) < 1.2 * float(fw50(core))


def test_fw50_has_gradients_and_a_spot_objective():
    rays = _disc(2000)
    state = rays.state.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(fw50(Rays.from_state(state)), state)
    assert torch.isfinite(g).all() and float(g.abs().sum()) > 0
    assert SpotSize(metric="fw50").metric == "fw50"

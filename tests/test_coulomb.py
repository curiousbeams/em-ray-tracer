import pytest

from em_ray_tracer.coulomb import fw50_points, refocus, simulate_segment


@pytest.mark.float64  # 1e-14 m at z ~ 50 mm is below float32 roundoff
def test_a_weak_beam_is_ballistic():
    r = simulate_segment(100e-12, 5e3, 50e-3, 10e-3, steps=100, runs=40, seed=3)
    assert len(r.energy) > 30
    assert float(r.displacement.norm(dim=-1).median()) < 1e-14
    assert float(r.energy.abs().median()) < 1e-6


@pytest.mark.float64
def test_trajectory_displacement_grows_with_current():
    """Holtsmark-like growth (I^(2/3) gives 2.5 for a fourfold current), with a space-charge
    lens that refocusing removes."""
    # converged: 300 steps give the same ratios as 600
    low = simulate_segment(50e-9, 5e3, 50e-3, 30e-3, steps=300, seed=1)
    high = simulate_segment(200e-9, 5e3, 50e-3, 30e-3, steps=300, seed=1)
    res_low, shift, _ = refocus(low)
    res_high, _, _ = refocus(high)
    assert float(shift) != 0.0
    ratio = float(fw50_points(res_high) / fw50_points(res_low))
    assert 1.8 < ratio < 4.0

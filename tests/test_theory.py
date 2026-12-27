"""The reference results of ``em_ray_tracer.theory``, checked against each other and against the
tracer where they meet. The comparisons with fitted aberrations are in
``test_C30_matches_theory.py`` and ``test_field_aberrations.py``."""

import math

import numpy as np
import pytest

from em_ray_tracer import OpticalSystem, RoundFieldLens
from em_ray_tracer.theory import (
    GlaserProfile,
    cs_integral,
    glaser_larmor_angle,
    hexapole_a2,
    rose_dc30,
    rose_dc30_profile,
    rose_strength,
    round_lens_eikonal,
)

pytestmark = pytest.mark.float64  # Larmor angles to 1e-8

B0, A, ZC, VOLTAGE = 0.5, 2e-3, 30e-3, 1e4


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_glaser_profile_derivatives_match_finite_differences(n):
    profile, z, h = GlaserProfile(B0, A, ZC), ZC + 0.7 * A, 1e-6
    central = (profile(n - 1, z + h) - profile(n - 1, z - h)) / (2 * h)
    assert float(profile(n, z)) == pytest.approx(float(central), rel=1e-5)  # (h/a)^2


def test_glaser_profile_is_zero_outside_its_cut():
    profile = GlaserProfile(B0, A, ZC, z_start=ZC - 5 * A, z_end=ZC + 5 * A)
    assert float(profile(0, ZC - 6 * A)) == 0.0 and float(profile(2, ZC + 6 * A)) == 0.0
    assert float(profile(0, ZC)) == B0


def test_glaser_larmor_angle_matches_the_traced_field():
    """Inside the untapered core (within 6a of the centre), the tracer's field is Glaser's."""
    lens = RoundFieldLens.glaser(B0=B0, a=A, z=ZC)
    z1, z2 = ZC - 5 * A, ZC + 4 * A
    traced = float(OpticalSystem.from_components(lens).larmor_angle(z1, z2, voltage=VOLTAGE))
    assert traced == pytest.approx(glaser_larmor_angle(B0, A, VOLTAGE, z1, z2, zc=ZC), rel=1e-8)


def test_cs_integral_is_the_spherical_part_of_the_eikonal():
    profile = GlaserProfile(B0, A, ZC)
    cs = cs_integral(profile, VOLTAGE, 0.0, 1.0)
    eikonal = round_lens_eikonal(profile, VOLTAGE, 0.0, 1.0)
    assert cs["Cs_object"] > 0  # Scherzer
    assert cs["Cs_object"] == pytest.approx(-4 * eikonal["S"]["bb"], rel=1e-9)
    assert cs["z_img"] == pytest.approx(eikonal["z_img"], rel=1e-9)
    assert cs["Cs_image"] == pytest.approx(cs["M"] ** 4 * cs["Cs_object"], rel=1e-12)


def test_cs_integral_needs_an_image():
    with pytest.raises(ValueError, match="no real image"):
        cs_integral(GlaserProfile(1e-3, A, ZC), VOLTAGE, 0.0, 0.1)  # far too weak to focus


def test_rose_pair_of_a_hard_edged_profile_is_the_closed_form():
    K, length, h = 2e4, 40e-3, 3e-3
    z = np.linspace(0.0, length, 20_001)
    assert rose_dc30_profile(z, np.full_like(z, K / length), h) == pytest.approx(
        rose_dc30(K, length, h), rel=1e-6
    )


def test_rose_pair_of_a_gaussian_profile_is_the_closed_form():
    """For k = K N(0, sigma^2), iint k k |s - t| = K^2 E|X - Y| = K^2 2 sigma / sqrt(pi)."""
    K, sigma, h = 2e4, 10e-3, 3e-3
    z = np.linspace(-8 * sigma, 8 * sigma, 40_001)
    k = K * np.exp(-0.5 * (z / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
    expected = -4 * h**4 * K**2 * sigma / math.sqrt(math.pi)
    assert rose_dc30_profile(z, k, h) == pytest.approx(expected, rel=1e-6)


def test_rose_strength_cancels_the_c30():
    c30, length, h = 1.2e-3, 40e-3, 3e-3
    K = rose_strength(c30, length, h)
    assert rose_dc30(K, length, h) == pytest.approx(-c30, rel=1e-12)
    assert hexapole_a2(K, h) == pytest.approx(K * h**3)
    with pytest.raises(ValueError, match="> 0"):
        rose_strength(-c30, length, h)

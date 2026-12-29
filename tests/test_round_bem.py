"""RoundBEM against exact solutions: two coaxial tubes (a Bessel series), an eccentric sphere
for the dipole of a moved electrode, and the shift of a whole lens."""

import numpy as np
import pytest
import torch

from em_ray_tracer.fields import RingAxialField, RingMultipoleField, RoundBEM
from em_ray_tracer.fields.bem import ellipke

R, V1, V2 = 1e-3, 0.0, 1000.0
Z = np.linspace(-2.5 * R, 2.5 * R, 101)
Z = Z[np.abs(Z) > 0.2 * R]


def two_tube_potential(r, z, n_terms=400):
    """Exact potential inside two coaxial tubes of radius R with no gap: V1 for z < 0, V2 for
    z > 0. phi = (V1 + V2)/2 +- (V2 - V1)/2 [1 - 2 sum_n exp(-j_n |z|/R) J0(j_n r/R) / (j_n J1(j_n))]."""
    special = pytest.importorskip("scipy.special")
    r, z = np.broadcast_arrays(np.asarray(r, float), np.asarray(z, float))
    j = special.jn_zeros(0, n_terms)
    terms = (
        np.exp(-np.multiply.outer(np.abs(z), j) / R)
        * special.j0(np.multiply.outer(r, j) / R)
        / (j * special.j1(j))
    )
    return (V1 + V2) / 2 + np.sign(z) * (V2 - V1) / 2 * (1 - 2 * terms.sum(-1))


def two_tube_axial_derivative(z, n, n_terms=400):
    """The n-th z-derivative of ``two_tube_potential`` on the axis (z != 0, n >= 1)."""
    special = pytest.importorskip("scipy.special")
    j = special.jn_zeros(0, n_terms)
    s = np.sign(z)[..., None]
    terms = (-s * j / R) ** n * np.exp(-np.multiply.outer(np.abs(z), j) / R) / (j * special.j1(j))
    return -np.sign(z) * (V2 - V1) * terms.sum(-1)


def two_tubes(n=160, grade=0.7):
    bem = RoundBEM()
    bem.electrode([(R, -8 * R), (R, 0.0)], n=n, grade=grade)
    bem.electrode([(R, 0.0), (R, 8 * R)], n=n, grade=grade)
    bem.solve()
    return bem


def axial(bem, n, z, points=8, derivative=0, voltages=(V1, V2)):
    field = RingAxialField(
        bem.rings(points=points, derivative=derivative), "electrostatic", 10 * R, scale=voltages
    )
    zt = torch.as_tensor(z, dtype=torch.float64)
    return field.derivative(n, zt)["electrostatic"].double().cpu().numpy()


def test_elliptic_integrals_match_scipy():
    special = pytest.importorskip("scipy.special")
    m = np.array([0.0, 1e-9, 0.01, 0.3, 0.5, 0.9, 0.999, 1 - 1e-9, 1 - 1e-16])
    k, e = ellipke(m)
    np.testing.assert_allclose(k, special.ellipk(m), rtol=1e-14)
    np.testing.assert_allclose(e, special.ellipe(m), rtol=1e-14)


@pytest.mark.float64
def test_two_tubes_match_the_exact_series_on_and_off_the_axis():
    bem = two_tubes()
    assert np.abs(axial(bem, 0, Z) - two_tube_potential(0.0, Z)).max() < 2e-5 * (V2 - V1)
    off = bem.potential(0.5 * R, Z, [V1, V2])
    assert np.abs(off - two_tube_potential(0.5 * R, Z)).max() < 3e-5 * (V2 - V1)


@pytest.mark.float64
@pytest.mark.parametrize("n, tol", [(1, 1e-4), (3, 5e-4), (5, 1e-3), (7, 2e-3)])
def test_axial_derivatives_match_the_exact_series(n, tol):
    z = np.linspace(0.3 * R, 2.5 * R, 60)
    exact = two_tube_axial_derivative(z, n)
    assert np.abs(axial(two_tubes(), n, z) - exact).max() < tol * np.abs(exact).max()


@pytest.mark.float64
def test_two_rings_per_panel_are_as_good_as_eight():
    bem, z = two_tubes(), np.linspace(-4 * R, 4 * R, 81)
    for n in (0, 4):
        eight, two = axial(bem, n, z, points=8), axial(bem, n, z, points=2)
        assert np.abs(two - eight).max() < 1e-5 * np.abs(eight).max()


@pytest.mark.float64
def test_one_solve_serves_every_voltage():
    bem, z = two_tubes(n=60), np.linspace(-3 * R, 3 * R, 31)
    for voltages in ([1.0, 0.0], [0.0, 1.0], [-200.0, 700.0]):
        np.testing.assert_allclose(
            axial(bem, 0, z, voltages=voltages), bem.potential(0.0, z, voltages), atol=1e-9
        )
    # electrodes= keeps columns: the second tube alone
    alone = RingAxialField(bem.rings(electrodes=[1]), "electrostatic", 10 * R, scale=700.0)
    zt = torch.as_tensor(z)
    np.testing.assert_allclose(
        alone.derivative(0, zt)["electrostatic"].cpu().numpy(),
        axial(bem, 0, z, points=2, voltages=[0, 700.0]),
    )


def test_deep_inside_a_long_tube_the_potential_is_its_own():
    """As for ideal-iron pole pieces, whose bores reach the pole potential far from the gap."""
    bem = RoundBEM()
    bem.electrode([(R, -30 * R), (R, -0.5 * R)], n=80)
    bem.electrode([(R, 0.5 * R), (R, 30 * R)], n=80)
    bem.solve()
    psi = bem.potential(0.0, np.array([-15 * R, 15 * R]), [0.5, -0.5])
    np.testing.assert_allclose(psi, [0.5, -0.5], atol=1e-4)


@pytest.mark.float64
def test_a_moved_sphere_matches_the_eccentric_solution():
    """A sphere (radius a, voltage V) inside a grounded one (radius b), moved by a unit distance
    along x: to first order the potential between them gains (A r + B / r^2) x / r."""
    a, b, V, n = 1.0, 3.0, 1.0, 160
    t = np.linspace(0, np.pi, n + 1)
    bem = RoundBEM()
    bem.electrode([(a * np.sin(x), a * np.cos(x)) for x in t], n=1, grade=0.0)
    bem.electrode([(b * np.sin(x), b * np.cos(x)) for x in t], n=1, grade=0.0)
    bem.solve()
    A, B = np.linalg.solve([[a, 1 / a**2], [b, 1 / b**2]], [V * b / (a * (b - a)), 0.0])
    z = np.array([1.3, 1.8, 2.4, -2.0])
    exact = (A * np.abs(z) + B / z**2) / np.abs(z)
    dipole = RingMultipoleField(
        {1: bem.dipole_rings([0], points=8)}, "electrostatic", 3.0, scale=[V, 0.0]
    )
    ours = dipole.derivative(1, 0, torch.as_tensor(z))["electrostatic"][0].cpu().numpy()
    assert np.abs(ours / exact - 1).max() < 5e-4


@pytest.mark.float64
def test_moving_every_electrode_shifts_the_whole_lens():
    """The corrections cancel, and the dipole is dx phi''/2, electrode by electrode too."""
    mm = 1e-3
    bem = RoundBEM()
    for z0, z1 in [(-4.5 * mm, -3.5 * mm), (-0.5 * mm, 0.5 * mm), (3.5 * mm, 4.5 * mm)]:
        bem.electrode(
            [(2 * mm, z0), (2 * mm, z1), (10 * mm, z1), (10 * mm, z0), (2 * mm, z0)], n=20
        )
    bem.electrode([(0, -30 * mm), (15 * mm, -30 * mm), (15 * mm, 30 * mm), (0, 30 * mm)], n=60)
    bem.solve()
    voltages, shift = [0.0, -8000.0, 0.0, 0.0], 2e-6
    z = torch.linspace(-10 * mm, 10 * mm, 21, dtype=torch.float64)

    def a1(rings):
        field = RingMultipoleField({1: rings}, "electrostatic", 28 * mm, scale=voltages)
        return field.derivative(1, 0, z)["electrostatic"][0]

    one_by_one = sum(a1(bem.dipole_rings([e], shift)) for e in range(4))
    together = a1(bem.dipole_rings([0, 1, 2, 3], shift))
    phi = RingAxialField(bem.rings(), "electrostatic", 28 * mm, scale=voltages)
    reference = shift * phi.derivative(2, z)["electrostatic"] / 2
    scale = reference.abs().max()
    assert (one_by_one - reference).abs().max() < 1e-9 * scale
    assert (together - reference).abs().max() < 1e-9 * scale


def test_bad_input_is_refused():
    bem = RoundBEM()
    bem.electrode([(R, 0.0), (R, R)])
    with pytest.raises(RuntimeError, match="solve"):
        bem.rings()
    for outline in ([(R, 0.0)], [(-R, 0.0), (R, R)], [(R, 0.0), (R, 0.0)], [(0, 0), (0, R)]):
        with pytest.raises(ValueError):
            RoundBEM().electrode(outline)
    with pytest.raises(ValueError, match="grade"):
        RoundBEM().electrode([(R, 0.0), (R, R)], grade=1.5)
    with pytest.raises(ValueError, match="no electrode"):
        RoundBEM().solve()
    bem.solve()
    with pytest.raises(ValueError, match="one voltage per electrode"):
        bem.potential(0.0, 0.0, [1.0, 2.0])
    with pytest.raises(ValueError, match="moved"):
        bem.dipole_rings([3])

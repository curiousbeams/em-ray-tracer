"""Verify ``em_ray_tracer.interpolation.b_spline`` against scipy.

Run: pytest test_b_spline_vs_scipy.py -v

Checks, all against independent scipy computations:
  * knot vectors (not-a-knot for interpolation)
  * interpolation values + derivatives   (make_interp_spline)
  * least-squares regression             (make_lsq_spline on the same knots)
  * P-spline smoothing (lam > 0)         (numpy normal equations on scipy's design matrix)
  * multi-channel fields, scalar/batched input shapes
  * out-of-range handling, derivative order above degree
  * 2-D tensor product                   (RectBivariateSpline)
"""

import numpy as np
import pytest
import torch
from scipy.interpolate import (
    BSpline,
    RectBivariateSpline,
    make_interp_spline,
    make_lsq_spline,
)

from em_ray_tracer.interpolation import (
    b_spline,
    b_spline_make_knots,
    b_spline_make_knots_interp,
)

pytestmark = pytest.mark.float64  # a float64 cross-check against scipy

DT = torch.float64


# ---------- helpers ----------
def f_signal(z):
    return np.exp(-((z / 0.3) ** 2)) + 0.3 * np.sin(5 * z) + 0.1 * z


def f_signal2(z):
    return np.cos(3 * z) * np.exp(-(z**2))


def uniform_grid(n=200, lo=-1.0, hi=1.0):
    return np.linspace(lo, hi, n)


def nonuniform_grid(n=200, lo=-1.0, hi=1.0):
    """Denser near the centre, like a lens field sampled near its feature."""
    u = np.linspace(-1, 1, n)
    return lo + (hi - lo) * (np.sign(u) * np.abs(u) ** 1.5 + 1) / 2


def eval_points(z, m=400, seed=0):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(z[0], z[-1], m))
    return np.concatenate([[z[0]], x, [z[-1]]])  # include both endpoints


def tt(a):
    return torch.as_tensor(np.asarray(a), dtype=DT)


def assert_close(actual, expected, scale=None, rtol=1e-8):
    """Compare relative to the magnitude of the expected values (derivatives get big)."""
    actual, expected = np.asarray(actual), np.asarray(expected)
    scale = np.abs(expected).max() if scale is None else scale
    np.testing.assert_allclose(actual, expected, rtol=0, atol=rtol * max(scale, 1e-12))


GRIDS = {"uniform": uniform_grid, "nonuniform": nonuniform_grid}


# ---------- knots ----------
@pytest.mark.parametrize("p", [3, 5, 7])
@pytest.mark.parametrize("grid", GRIDS)
def test_interp_knots_match_scipy_not_a_knot(p, grid):
    z = GRIDS[grid](60)
    ours = b_spline_make_knots_interp(tt(z), p).cpu().numpy()
    theirs = make_interp_spline(z, f_signal(z), k=p).t  # default bc_type: not-a-knot
    np.testing.assert_allclose(ours, theirs, atol=1e-14)


# ---------- interpolation ----------
@pytest.mark.parametrize("p", [3, 5, 7])
def test_all_derivatives_uniform_grid_strict(p):
    z = uniform_grid(120)
    y = f_signal(z)
    ours = b_spline(tt(z), tt(y), order=p, interpolate=True)
    ref = make_interp_spline(z, y, k=p)
    x = eval_points(z)
    for n in range(p + 1):
        assert_close(ours(n, tt(x)).cpu().numpy(), ref(x, nu=n), rtol=1e-6)


@pytest.mark.parametrize("p", [3, 5])
def test_interpolation_reproduces_samples(p):
    z = nonuniform_grid(80)
    y = f_signal(z)
    ours = b_spline(tt(z), tt(y), order=p, interpolate=True)
    assert_close(ours(0, tt(z)).cpu().numpy(), y, scale=np.abs(y).max(), rtol=1e-10)


def test_interpolation_accuracy_vs_analytic_derivative():
    """Sanity check against the true function, not only against scipy."""
    z = uniform_grid(400)
    ours = b_spline(tt(z), tt(f_signal(z)), order=5, interpolate=True)
    x = np.linspace(-0.8, 0.8, 100)  # stay off the boundaries
    h = 1e-5
    fd = (f_signal(x + h) - f_signal(x - h)) / (2 * h)
    np.testing.assert_allclose(ours(1, tt(x)).cpu().numpy(), fd, atol=1e-5)


# ---------- regression (lam = 0) ----------
@pytest.mark.parametrize("p,window", [(3, 8), (5, 12), (7, 16)])
@pytest.mark.parametrize("grid", GRIDS)
def test_regression_matches_scipy_lsq(p, window, grid):
    z = GRIDS[grid](300)
    rng = np.random.default_rng(1)
    y = f_signal(z) + 1e-3 * rng.standard_normal(len(z))  # noisy: fit != interpolation

    ours = b_spline(tt(z), tt(y), order=p, window_size=window, lam=0.0)
    # same knots, independent solver (QR instead of normal equations)
    t = b_spline_make_knots(tt(z), p, max(1, len(z) // window)).cpu().numpy()
    ref = make_lsq_spline(z, y, t, k=p)

    np.testing.assert_allclose(ours.coeff.squeeze(-1).cpu().numpy(), ref.c, rtol=0, atol=1e-7)
    x = eval_points(z)
    for n in range(p + 1):
        assert_close(ours(n, tt(x)).cpu().numpy(), ref(x, nu=n), rtol=1e-6)


def test_n_spans_sets_the_knots_directly():
    """The same fit as the window that gives as many spans, and finer ones than any window does."""
    z = nonuniform_grid(240)
    y = f_signal(z)
    by_window = b_spline(tt(z), tt(y), order=5, window_size=12)
    by_number = b_spline(tt(z), tt(y), order=5, n_spans=240 // 12)
    assert torch.equal(by_number.coeff, by_window.coeff)
    fine = b_spline(tt(z), tt(y), order=5, n_spans=120)  # two samples per span
    assert len(fine.coeff) == 120 + 5
    assert_close(fine(0, tt(z)).cpu().numpy(), y, rtol=1e-8)
    with pytest.raises(ValueError, match="more basis functions than samples"):
        b_spline(tt(z), tt(y), order=5, n_spans=240)


# ---------- smoothing (lam > 0) ----------
@pytest.mark.parametrize("q", [1, 2, 3])
def test_pspline_smoothing_matches_reference(q):
    p, window, lam = 3, 8, 0.5
    z = uniform_grid(240)
    rng = np.random.default_rng(2)
    y = f_signal(z) + 5e-3 * rng.standard_normal(len(z))

    ours = b_spline(tt(z), tt(y), order=p, window_size=window, lam=lam, penalty_order=q)

    t = b_spline_make_knots(tt(z), p, len(z) // window).cpu().numpy()
    B = BSpline.design_matrix(z, t, p).toarray()
    D = np.diff(np.eye(B.shape[1]), n=q, axis=0)
    c = np.linalg.solve(B.T @ B + lam * D.T @ D, B.T @ y)
    ref = BSpline(t, c, p)

    np.testing.assert_allclose(ours.coeff.squeeze(-1).cpu().numpy(), c, rtol=0, atol=1e-9)
    x = eval_points(z)
    for n in range(p + 1):
        assert_close(ours(n, tt(x)).cpu().numpy(), ref(x, nu=n), rtol=1e-8)


def test_smoothing_reduces_noise():
    z = uniform_grid(400)
    rng = np.random.default_rng(3)
    clean = f_signal(z)
    y = clean + 1e-2 * rng.standard_normal(len(z))

    def err(s):
        return np.sqrt(np.mean((s(0, tt(z)).cpu().numpy() - clean) ** 2))

    rough = err(b_spline(tt(z), tt(y), order=5, window_size=10, lam=0.0))
    best = min(
        err(b_spline(tt(z), tt(y), order=5, window_size=10, lam=lam))
        for lam in np.logspace(-3, 1, 9)
    )
    assert best < rough  # some moderate lam must help


def test_smoothing_penalty_is_monotone_in_lam():
    """Penalised least squares: the roughness ||D c||^2 can only shrink as lam grows."""
    z = uniform_grid(300)
    rng = np.random.default_rng(5)
    y = f_signal(z) + 1e-2 * rng.standard_normal(len(z))
    rough = []
    for lam in [0.0, 0.01, 0.1, 1.0, 10.0, 100.0]:
        c = b_spline(tt(z), tt(y), order=3, window_size=8, lam=lam).coeff.squeeze(-1)
        rough.append(float((torch.diff(c, n=2) ** 2).sum()))
    assert all(a >= b - 1e-12 for a, b in zip(rough, rough[1:]))


# ---------- shapes / channels ----------
def test_multichannel_matches_scipy_per_channel():
    z = nonuniform_grid(150)
    y = np.stack([f_signal(z), f_signal2(z), z**2], axis=-1)  # (n, 3)
    ours = b_spline(tt(z), tt(y), order=5, interpolate=True)
    ref = make_interp_spline(z, y, k=5)  # scipy handles trailing axes
    x = eval_points(z, m=50)
    for n in range(4):
        out = ours(n, tt(x)).cpu().numpy()
        assert out.shape == (len(x), 3)
        assert_close(out, ref(x, nu=n), rtol=1e-7)


def test_scalar_and_batched_input_shapes():
    z = uniform_grid(100)
    spl = b_spline(tt(z), tt(f_signal(z)), order=3, interpolate=True)
    ref = make_interp_spline(z, f_signal(z), k=3)

    scalar = spl(0, 0.123)
    assert scalar.ndim == 0
    assert_close(scalar.item(), float(ref(0.123)), scale=1.0, rtol=1e-10)

    x = tt(np.linspace(-0.9, 0.9, 12))
    assert spl(1, x).shape == (12,)


def test_derivative_above_degree_is_zero():
    z = uniform_grid(50)
    spl = b_spline(tt(z), tt(f_signal(z)), order=3, interpolate=True)
    out = spl(4, tt(np.linspace(-0.5, 0.5, 7)))
    assert torch.all(out == 0)
    ref = make_interp_spline(z, f_signal(z), k=3)
    np.testing.assert_allclose(ref(np.linspace(-0.5, 0.5, 7), nu=4), 0.0, atol=1e-12)


# ---------- extrapolation ----------
def test_out_of_range_raises_by_default():
    z = uniform_grid(50)
    spl = b_spline(tt(z), tt(f_signal(z)), order=3, interpolate=True)
    with pytest.raises(ValueError):
        spl(0, tt([1.5]))


def test_clamp_equals_boundary_value():
    z = uniform_grid(50)
    spl = b_spline(tt(z), tt(f_signal(z)), order=3, interpolate=True, extrapolate="clamp")
    ref = make_interp_spline(z, f_signal(z), k=3)
    out = spl(0, tt([-2.0, 2.0])).cpu().numpy()
    np.testing.assert_allclose(out, ref([z[0], z[-1]]), atol=1e-12)


# ---------- input validation ----------
def test_even_order_interpolation_rejected():
    z = uniform_grid(50)
    with pytest.raises(ValueError):
        b_spline(tt(z), tt(f_signal(z)), order=4, interpolate=True)


def test_non_ascending_z_rejected():
    z = uniform_grid(50)[::-1].copy()
    with pytest.raises(ValueError):
        b_spline(tt(z), tt(f_signal(z)), order=3, interpolate=True)


# ---------- 2-D tensor product ----------
@pytest.mark.parametrize("p", [3, 5])
def test_2d_interpolation_matches_rect_bivariate_spline(p):
    zx = uniform_grid(40, -1, 1)
    zy = nonuniform_grid(50, 0, 2)
    X, Y = np.meshgrid(zx, zy, indexing="ij")
    F = np.sin(2 * X) * np.cos(Y) + 0.1 * X * Y

    ours = b_spline([tt(zx), tt(zy)], tt(F), order=p, interpolate=True)
    ref = RectBivariateSpline(zx, zy, F, kx=p, ky=p, s=0)

    rng = np.random.default_rng(4)
    px = rng.uniform(zx[0], zx[-1], 100)
    py = rng.uniform(zy[0], zy[-1], 100)
    pts = tt(np.stack([px, py], axis=-1))

    for dx, dy in [(0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (0, 2), (2, 1)]:
        expected = ref.ev(px, py, dx=dx, dy=dy)
        assert_close(ours((dx, dy), pts).cpu().numpy(), expected, rtol=1e-6)


def test_2d_multichannel_shape_and_values():
    zx, zy = uniform_grid(30), uniform_grid(35, 0, 1)
    X, Y = np.meshgrid(zx, zy, indexing="ij")
    F = np.stack([np.sin(X) * Y, np.cos(X + Y)], axis=-1)  # (nx, ny, 2)
    ours = b_spline([tt(zx), tt(zy)], tt(F), order=3, interpolate=True)
    pts = tt([[0.1, 0.4], [-0.5, 0.9]])
    out = ours((0, 0), pts)
    assert out.shape == (2, 2)
    for c in range(2):
        ref = RectBivariateSpline(zx, zy, F[..., c], kx=3, ky=3, s=0)
        assert_close(
            out[:, c].cpu().numpy(),
            ref.ev(pts[:, 0].cpu().numpy(), pts[:, 1].cpu().numpy()),
            rtol=1e-8,
        )

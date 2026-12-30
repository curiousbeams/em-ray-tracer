"""Tests for MultipoleAnalytical and the multi-harmonic MultipoleExpansion.

Conventions under test
----------------------
* Every harmonic m is the on-axis *scalar potential* strength (a_m normal, b_m skew), for both
  the electrostatic and the magnetic kind. derivative(m, n, z) -> {kind: (a, b)}.
* The expansion returns the gradient of its series. For the magnetic kind that is B directly
  (sign/mu0 live in the profile). For the electrostatic kind the physical field is
  E = -grad(phi), and ``p`` must be the physical potential, so E = -grad(p). Flip E_SIGN if you
  deliberately choose another convention (and then also make the potential consistent).
* evaluate() takes a 0-d z and 1-d x, y (one z per call, as the RK solver does).
"""

import math

import pytest
import torch

from em_ray_tracer.constants import get_default_dtype
from em_ray_tracer.fields.analytic import AxialAnalytical, MultipoleAnalytical
from em_ray_tracer.fields.laplace_axial import LaplaceExpansion
from em_ray_tracer.fields.laplace_multipole import MultipoleExpansion  # adjust import path

E_SIGN = -1.0  # E = E_SIGN * (gradient of the electrostatic series): the physical field

KINDS = ["electrostatic", "magnetic"]
SIGN = {"electrostatic": E_SIGN, "magnetic": 1.0}
IDX = {"electrostatic": 0, "magnetic": 1}  # position in evaluate()'s return tuple


# ------------------------------------------------------------------ profiles (0-d in, 0-d out)
def lorentz(z):
    return 1.0 / (1.0 + z**2)


def gauss(z):
    return torch.exp(-(z**2) / 0.5)


def bump(z):
    return z * torch.exp(-(z**2))


def const(z):
    return 0.7 * torch.ones_like(z)


def dn(f, n):
    """Vectorised n-th derivative of a 0-d function, via autograd (independent reference)."""
    g = f
    for _ in range(n):
        g = torch.func.grad(g)
    return torch.vmap(g)


def pts(n=4, scale=0.1):
    g = torch.Generator().manual_seed(0)  # drawn on the CPU, so every device sees the same points
    kw = {"generator": g, "dtype": get_default_dtype(), "device": "cpu"}
    x = (torch.rand(n, **kw) - 0.5) * 2 * scale
    y = (torch.rand(n, **kw) - 0.5) * 2 * scale
    return x.to(torch.get_default_device()), y.to(torch.get_default_device())


Z = torch.tensor(0.3, dtype=get_default_dtype())


def make(profiles, kind="electrostatic", order=3, longitudinal_order=None):
    mp = MultipoleAnalytical(profiles, fieldkind=kind, half_extent=10.0)
    return MultipoleExpansion(mp, order=order, longitudinal_order=longitudinal_order)


def field(exp, kind, x, y, z=Z):
    """The field of one kind (E or B) from evaluate."""
    out = exp.evaluate(x, y, z, voltage=0.0)
    return out[IDX[kind]]


# ------------------------------------------------------------------ MultipoleAnalytical
@pytest.mark.parametrize("n", [0, 1, 2, 3, 4, 5])
def test_derivative_matches_autograd(n):
    mp = MultipoleAnalytical({2: gauss}, fieldkind="electrostatic", half_extent=10.0)
    z = torch.linspace(-1, 1, 7, dtype=get_default_dtype())
    a, b = mp.derivative(2, n, z)["electrostatic"]
    torch.testing.assert_close(a, dn(gauss, n)(z))
    torch.testing.assert_close(b, torch.zeros_like(z))  # no skew profile given


def test_derivative_higher_n_terminates():
    """Regression: the derivative chain used to loop forever for n >= 1 with one harmonic."""
    mp = MultipoleAnalytical({0: lorentz}, fieldkind="electrostatic", half_extent=10.0)
    mp.derivative(0, 6, torch.zeros(3, dtype=get_default_dtype()))


def test_derivative_skew_and_absent_harmonic():
    mp = MultipoleAnalytical({2: (gauss, lorentz)}, fieldkind="magnetic", half_extent=10.0)
    z = torch.linspace(-1, 1, 5, dtype=get_default_dtype())
    a, b = mp.derivative(2, 1, z)["magnetic"]
    torch.testing.assert_close(a, dn(gauss, 1)(z))
    torch.testing.assert_close(b, dn(lorentz, 1)(z))
    a0, b0 = mp.derivative(5, 1, z)["magnetic"]  # harmonic that does not exist
    assert torch.count_nonzero(a0) == 0 and torch.count_nonzero(b0) == 0
    assert mp.harmonics == (2,) and mp.highest_angular == 2


def test_two_fieldkinds_split_correctly():
    mp = MultipoleAnalytical(
        {0: lambda z: torch.stack([lorentz(z), gauss(z)])},
        fieldkind=("electrostatic", "magnetic"),
        half_extent=10.0,
    )
    z = torch.linspace(-1, 1, 5, dtype=get_default_dtype())
    d = mp.derivative(0, 2, z)
    torch.testing.assert_close(d["electrostatic"][0], dn(lorentz, 2)(z))
    torch.testing.assert_close(d["magnetic"][0], dn(gauss, 2)(z))


# ------------------------------------------------------------------ round (m = 0) closed form
@pytest.mark.float64
@pytest.mark.parametrize("longitudinal", [3, 4])
@pytest.mark.parametrize("kind", KINDS)
def test_round_matches_laplace_series(kind, longitudinal):
    """m = 0, order 3: V = f - u/4 f'' + u^2/64 f''''. The transverse field is grad V; the
    longitudinal one stops at r^2 by default (L = 3) and is all of dV/dz with L = 4."""
    f = lorentz
    d = {n: dn(f, n)(Z.reshape(1)) for n in (1, 2, 3, 4, 5)}
    x, y = pts()
    u = x**2 + y**2
    exp = make({0: f}, kind, order=3, longitudinal_order=longitudinal)
    s = SIGN[kind]
    top = u**2 * d[5] / 64 if longitudinal == 4 else 0.0
    expected = torch.stack(
        (
            x * (-d[2] / 2 + u * d[4] / 16),
            y * (-d[2] / 2 + u * d[4] / 16),
            d[1] - u * d[3] / 4 + top,
        ),
        dim=-1,
    )
    torch.testing.assert_close(field(exp, kind, x, y), s * expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("order", [1, 3, 5])
@pytest.mark.parametrize("kind", KINDS)
def test_round_harmonic_matches_axial_expansion(kind, order):
    """The m = 0 harmonic and LaplaceExpansion truncate the same way at every order. The round
    expansion takes the axial field itself: phi for the electrostatic kind, B = phi_b' for the
    magnetic one."""
    from em_ray_tracer.fields import LaplaceExpansion
    from em_ray_tracer.fields.analytic import AxialAnalytical

    profile = lorentz if kind == "electrostatic" else torch.func.grad(lorentz)
    axial = AxialAnalytical(profile, fieldkind=kind, half_extent=10.0)
    x, y = pts()
    got = make({0: lorentz}, kind, order=order).evaluate(x, y, Z, voltage=0.0)
    want = LaplaceExpansion(axial, order=order).evaluate(x, y, Z, voltage=0.0)
    for g, w in zip(got, want):
        torch.testing.assert_close(g, w, rtol=1e-12, atol=1e-14)


def test_round_potential_series():
    """p = voltage + phi0 - u/4 phi0'' + u^2/64 phi0''''  (physical potential)."""
    x, y = pts()
    u = x**2 + y**2
    exp = make({0: lorentz}, "electrostatic", order=3)
    _, _, p = exp.evaluate(x, y, Z, voltage=5.0)
    d = {n: dn(lorentz, n)(Z.reshape(1)) for n in (0, 2, 4)}
    expected = 5.0 + d[0] - u * d[2] / 4 + u**2 * d[4] / 64
    torch.testing.assert_close(p, expected, rtol=1e-9, atol=1e-12)


def test_no_voltage_returns_no_potential():
    x, y = pts()
    assert make({0: lorentz}).evaluate(x, y, Z)[2] is None


# ------------------------------------------------------------------ quadrupole
def test_paraxial_normal_quadrupole():
    """order 1, m = 2, constant strength g: V = g (x^2 - y^2) -> grad = (2gx, -2gy, 0)."""
    x, y = pts()
    exp = make({2: const}, "magnetic", order=1)
    B = field(exp, "magnetic", x, y)
    g = 0.7
    torch.testing.assert_close(B[..., 0], 2 * g * x)
    torch.testing.assert_close(B[..., 1], -2 * g * y)
    torch.testing.assert_close(B[..., 2], torch.zeros_like(x))


def test_paraxial_skew_quadrupole():
    """V = g * 2xy -> grad = (2gy, 2gx, 0)."""
    x, y = pts()
    exp = make({2: (lambda z: torch.zeros_like(z), const)}, "magnetic", order=1)
    B = field(exp, "magnetic", x, y)
    g = 0.7
    torch.testing.assert_close(B[..., 0], 2 * g * y)
    torch.testing.assert_close(B[..., 1], 2 * g * x)


@pytest.mark.float64
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_skew_is_rotated_normal(kind, m):
    """b_m = a_m profile rotated by pi/(2m): V_b(r) = V_a(R r), so grad V_b = R^T grad V_a(R r).
    Exact to all orders because r^2 is rotation invariant."""
    import math

    ang = -math.pi / (2 * m)
    c, s = math.cos(ang), math.sin(ang)
    x, y = pts()

    def zero(z):
        return torch.zeros_like(z)

    fa = field(make({m: gauss}, kind, order=5), kind, c * x - s * y, s * x + c * y)
    fb = field(make({m: (zero, gauss)}, kind, order=5), kind, x, y)
    # rotate the transverse components back with R^T
    fa_x = c * fa[..., 0] + s * fa[..., 1]
    fa_y = -s * fa[..., 0] + c * fa[..., 1]
    torch.testing.assert_close(fb[..., 0], fa_x, rtol=1e-8, atol=1e-12)
    torch.testing.assert_close(fb[..., 1], fa_y, rtol=1e-8, atol=1e-12)
    torch.testing.assert_close(fb[..., 2], fa[..., 2], rtol=1e-8, atol=1e-12)


def test_quadrupole_has_no_axis_field():
    """On axis only m = 0 survives: a pure m >= 1 field must vanish at x = y = 0."""
    x = torch.zeros(3, dtype=get_default_dtype())
    for m in (1, 2, 3):
        B = field(make({m: gauss}, "magnetic", order=5), "magnetic", x, x)
        if m == 1:
            continue  # a dipole has a constant transverse field on axis
        torch.testing.assert_close(B, torch.zeros_like(B), atol=1e-14, rtol=0)


# ------------------------------------------------------------------ structure of the sum
@pytest.mark.float64
@pytest.mark.parametrize("kind", KINDS)
def test_superposition_of_harmonics(kind):
    x, y = pts()
    profiles = {0: lorentz, 2: gauss, 3: (bump, lorentz)}
    total = field(make(profiles, kind, order=5), kind, x, y)
    parts = sum(field(make({m: p}, kind, order=5), kind, x, y) for m, p in profiles.items())
    torch.testing.assert_close(total, parts, rtol=1e-10, atol=1e-13)


def test_kinds_are_independent():
    x, y = pts()
    both = MultipoleAnalytical(
        {
            0: lambda z: torch.stack([lorentz(z), gauss(z)]),
            2: lambda z: torch.stack([bump(z), lorentz(z)]),
        },
        fieldkind=("electrostatic", "magnetic"),
        half_extent=10.0,
    )
    E, B, _ = MultipoleExpansion(both, order=3).evaluate(x, y, Z, voltage=0.0)
    E_ref = field(make({0: lorentz, 2: bump}, "electrostatic", order=3), "electrostatic", x, y)
    B_ref = field(make({0: gauss, 2: lorentz}, "magnetic", order=3), "magnetic", x, y)
    torch.testing.assert_close(E, E_ref)
    torch.testing.assert_close(B, B_ref)


def test_magnetic_only_leaves_E_zero_and_p_is_voltage():
    x, y = pts()
    E, _, p = make({0: lorentz}, "magnetic").evaluate(x, y, Z, voltage=7.0)
    assert torch.count_nonzero(E) == 0
    torch.testing.assert_close(p, torch.full_like(x, 7.0))


# ------------------------------------------------------------------ sign convention
def test_E_is_minus_grad_of_potential():
    """Pins the E/p convention: E = -grad(p) with p the physical potential on the trajectory.
    With longitudinal_order = order + 1 the field is exactly the gradient of the truncated p."""
    exp = make(
        {0: lorentz, 2: gauss, 3: (bump, lorentz)}, "electrostatic", order=5, longitudinal_order=6
    )
    x, y = pts(3)
    x, y = x.clone().requires_grad_(), y.clone().requires_grad_()
    z = Z.clone().requires_grad_()
    E, _, p = exp.evaluate(x, y, z, voltage=1.0)
    gx, gy, gz = torch.autograd.grad(p.sum(), (x, y, z))
    # the series' E_z is a z-derivative at fixed (x, y); p depends on z only through the profiles
    torch.testing.assert_close(E[..., 0], -gx, rtol=1e-6, atol=1e-10)
    torch.testing.assert_close(E[..., 1], -gy, rtol=1e-6, atol=1e-10)
    torch.testing.assert_close(E[..., 2].sum(), -gz, rtol=1e-6, atol=1e-10)


# ------------------------------------------------------------------ Maxwell consistency
def _laplacian_residual(order):
    exp = make({0: lorentz, 2: gauss, 3: (bump, lorentz)}, "electrostatic", order=order)
    x = torch.tensor([0.08], dtype=get_default_dtype(), requires_grad=True)
    y = torch.tensor([-0.05], dtype=get_default_dtype(), requires_grad=True)
    z = torch.tensor(0.3, dtype=get_default_dtype(), requires_grad=True)
    _, _, p = exp.evaluate(x, y, z, voltage=0.0)
    grads = torch.autograd.grad(p.sum(), (x, y, z), create_graph=True)
    lap = sum(
        torch.autograd.grad(g.sum(), v, retain_graph=True)[0].sum()
        for g, v in zip(grads, (x, y, z))
    )
    return lap.abs().item()


def test_laplace_residual_shrinks_with_order():
    """The truncated potential obeys Laplace up to the unpaired top terms: raising the order
    must cut the residual strongly (it scales like r^order)."""
    r3, r5, r7 = (_laplacian_residual(n) for n in (3, 5, 7))
    assert r5 < r3 / 10
    assert r7 < r5 / 10


def test_round_divergence_unpaired_term():
    """Extension of the old identity test: m = 0, order N, longitudinal L = N + 1.
    div grad V = unpaired top term of the r-series, ~ r^(2K) f^(2K+2). Checked via Laplace
    residual falling by the right power when r is halved."""

    def resid(r):
        exp = make({0: lorentz}, "electrostatic", order=3, longitudinal_order=4)
        x = torch.tensor([r], dtype=get_default_dtype(), requires_grad=True)
        y = torch.zeros(1, dtype=get_default_dtype(), requires_grad=True)
        z = torch.tensor(0.3, dtype=get_default_dtype(), requires_grad=True)
        _, _, p = exp.evaluate(x, y, z, voltage=0.0)
        gs = torch.autograd.grad(p.sum(), (x, y, z), create_graph=True)
        return (
            sum(
                torch.autograd.grad(g.sum(), v, retain_graph=True)[0].sum()
                for g, v in zip(gs, (x, y, z))
            )
            .abs()
            .item()
        )

    ratio = resid(0.1) / resid(0.05)
    assert ratio > 2**3.5  # leading unpaired term scales as r^4 for order 3


# ------------------------------------------------------------------ precomputed grid
@pytest.mark.parametrize("kind", KINDS)
def test_pre_calc_matches_direct(kind):
    profiles = {0: lorentz, 2: (gauss, bump)}
    direct = make(profiles, kind, order=5)
    cached = make(profiles, kind, order=5)
    n_steps = 8
    z0, z1 = -0.5, 0.5
    cached.pre_calc(z0, z1, n_steps)
    x, y = pts()
    for k in range(2 * n_steps + 1):
        z = torch.tensor(z0 + k * (z1 - z0) / (2 * n_steps), dtype=get_default_dtype())
        torch.testing.assert_close(
            field(cached, kind, x, y, z), field(direct, kind, x, y, z), rtol=1e-10, atol=1e-13
        )
    assert cached.misses == 0


def uneven_z():
    """Unevenly spaced z in no particular order, one of them twice."""
    return torch.tensor([-0.9, 0.3, 0.31, 0.7, -0.2, 0.3], dtype=get_default_dtype())


def flat_field(exp, z, k=None):
    """E, B and the potential at the points of ``pts`` in one tensor."""
    E, B, p = exp.evaluate(*pts(), z, voltage=5.0, k=k)
    return torch.cat([E.flatten(), B.flatten(), p])


TABULATED = {0: lorentz, 2: (gauss, bump)}


@pytest.mark.float64
@pytest.mark.parametrize("kind", KINDS)
def test_table_rows_match_direct_evaluation(kind):
    table, direct, z = make(TABULATED, kind), make(TABULATED, kind), uneven_z()
    table.tabulate(z)
    wrong_z = torch.full((), torch.nan, dtype=z.dtype)  # a row is found by its number alone
    for k in range(len(z)):
        # the same formulas, but a batch of z may round differently from a single one
        torch.testing.assert_close(
            flat_field(table, wrong_z, k), flat_field(direct, z[k]), rtol=1e-12, atol=1e-14
        )
    assert table.misses == 0


@pytest.mark.float64
@pytest.mark.parametrize("kind", KINDS)
def test_gradients_flow_through_a_table(kind):
    """To a parameter of the profiles and to the z values the table was built from."""

    def grads(tabulated):
        strength = torch.tensor(0.7, dtype=get_default_dtype(), requires_grad=True)
        z = uneven_z().requires_grad_()
        exp = make({0: lorentz, 2: (lambda s: strength * gauss(s), bump)}, kind)
        if tabulated:
            exp.tabulate(z)
            rows = [flat_field(exp, z[k].detach(), k) for k in range(len(z))]
        else:
            rows = [flat_field(exp, z_k) for z_k in z]
        return torch.autograd.grad(torch.stack(rows).square().sum(), (strength, z))

    for got, want in zip(grads(True), grads(False)):
        assert want.abs().min() > 0
        # the backward pass sums the same terms in another order
        torch.testing.assert_close(got, want, rtol=1e-10, atol=0)


@pytest.mark.parametrize("kind", KINDS)
def test_pre_calc_tabulates_the_half_step_grid(kind):
    """Bit for bit: a fixed-step RK4 trace depends on these rows. MPS is not bit-reproducible,
    even for one table made twice (by 1e-8 in float32), so there they agree to rounding."""
    n = 7
    z0, z1 = torch.tensor([-0.6, 0.9], dtype=get_default_dtype())
    grid = z0 + (z1 - z0) / (2 * n) * torch.arange(2 * n + 1, dtype=z0.dtype)
    stepped, listed = make(TABULATED, kind), make(TABULATED, kind)
    stepped.pre_calc(z0, z1, n)
    listed.tabulate(grid)
    assert torch.equal(stepped.z_grid, grid)
    scale = float(stepped.coeff_grid.abs().max())
    exact = grid.device.type != "mps"
    tol = dict(rtol=0.0, atol=0.0 if exact else 8 * torch.finfo(grid.dtype).eps * scale)
    torch.testing.assert_close(stepped.coeff_grid, listed.coeff_grid, **tol)
    for k in range(2 * n + 1):
        a, b = flat_field(stepped, grid[k], k), flat_field(listed, grid[k], k)
        torch.testing.assert_close(a, b, rtol=0.0, atol=0.0 if exact else tol["atol"] * 1e3)


@pytest.mark.parametrize("kind", KINDS)
def test_only_the_half_step_grid_is_looked_up_by_z(kind):
    n = 4
    table, direct = make(TABULATED, kind), make(TABULATED, kind)
    grid = torch.linspace(-0.5, 0.5, 2 * n + 1, dtype=get_default_dtype())
    table.pre_calc(-0.5, 0.5, n)
    table.tabulate(uneven_z())
    for z in (*grid, *uneven_z()):  # the grid of the earlier pre_calc must not be found
        assert torch.equal(flat_field(table, z), flat_field(direct, z))
    table.pre_calc(-0.5, 0.5, n)
    for k, z in enumerate(grid):
        assert torch.equal(flat_field(table, z), flat_field(table, z, k))
    assert table.misses == 0


def test_a_table_at_a_parameter_can_be_replaced():
    """The positions may be a parameter being optimized; it must not become one of the field."""
    exp = make(TABULATED, "magnetic")
    names = [name for name, _ in exp.named_parameters()]
    exp.tabulate(torch.nn.Parameter(uneven_z()))
    assert [name for name, _ in exp.named_parameters()] == names
    exp.tabulate(uneven_z())
    exp.pre_calc(-0.5, 0.5, 2)


def test_a_changed_order_drops_the_table():
    exp, z = make(TABULATED, "magnetic", order=3), uneven_z()
    exp.tabulate(z)
    exp.radial_order = exp.longitudinal_order = 5
    direct = make(TABULATED, "magnetic", order=5)
    assert torch.equal(flat_field(exp, z[1], 1), flat_field(direct, z[1]))


def test_plan_rebuilds_when_order_changes():
    exp = make({0: lorentz, 2: gauss}, "magnetic", order=3)
    x, y = pts()
    a = field(exp, "magnetic", x, y)
    exp.radial_order = exp.longitudinal_order = 5
    b = field(exp, "magnetic", x, y)
    ref = field(make({0: lorentz, 2: gauss}, "magnetic", order=5), "magnetic", x, y)
    torch.testing.assert_close(b, ref)
    assert not torch.allclose(a, b)


# ------------------------------------------------------------------ truncation error
def flat_top(z):
    return (torch.tanh((z + 1) / 0.3) - torch.tanh((z - 1) / 0.3)) / 2


def ring(m):
    """The strength of a ring of radius 1 whose charge varies as cos(m theta)."""
    return lambda z: (1 + z**2) ** -(m + 0.5)


def exact_transverse(profiles, x, y, z):
    """(dV/dx, dV/dy) at (x, y) and one z, without a series: for strengths analytic within r of z
    in the complex plane, V = sum_m Re(w^m) U[a_m] + Im(w^m) U[b_m], with w = x + i y and

        U[f] = m! / (sqrt(pi) Gamma(m + 1/2)) * int_0^pi f(z + i r cos t) sin(t)^(2m) dt."""
    x, y = x.clone().requires_grad_(), y.clone().requires_grad_()
    n = 200
    t = (torch.arange(n, dtype=x.dtype) + 0.5) * math.pi / n
    at = z + 1j * torch.hypot(x, y)[:, None] * torch.cos(t)
    V = 0
    for m, (a, b) in profiles.items():
        weight = math.gamma(m + 1) / math.gamma(m + 0.5) * math.sqrt(math.pi) / n
        weight = weight * torch.sin(t) ** (2 * m)
        w = torch.complex(x, y) ** m
        V = V + w.real * (weight * a(at)).sum(-1).real + w.imag * (weight * b(at)).sum(-1).real
    return torch.stack(torch.autograd.grad(V.sum(), (x, y)), dim=-1)


def transverse_errors(profiles, order, r, z):
    """The estimated error at each ``r`` and ``z``, and the true one of the transverse field in
    the direction where it is largest."""
    expansion = make(profiles, "magnetic", order)
    theta = torch.arange(120, dtype=z.dtype) * math.pi / 60
    true = []
    for ri, zi in zip(r, z, strict=True):
        x, y = ri * torch.cos(theta), ri * torch.sin(theta)
        kept = field(expansion, "magnetic", x, y, zi)[:, :2]
        error = kept - exact_transverse(profiles, x, y, zi)
        true.append(torch.linalg.vector_norm(error, dim=-1).max())
    return expansion.first_omitted(r, z)["magnetic"], torch.stack(true)


def turned(f, angle=0.7):
    """A normal and a skew strength with the same profile."""
    return (lambda z: math.cos(angle) * f(z), lambda z: math.sin(angle) * f(z))


@pytest.mark.float64
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("m", [1, 2, 3, 4, 6])
def test_the_estimate_is_the_transverse_error_close_to_the_axis(m, order):
    """Also for a harmonic of which the expansion has no transverse field, m > order + 1."""
    z = torch.tensor([-1.7, -0.6, 0.15, 0.9, 2.3], dtype=torch.float64)
    r = torch.full_like(z, 0.05)
    estimate, true = transverse_errors({m: turned(lorentz)}, order, r, z)
    torch.testing.assert_close(estimate, true, rtol=0.1, atol=1e-3 * float(true.max()))


@pytest.mark.float64
@pytest.mark.parametrize("m", [1, 2, 3, 4])
@pytest.mark.parametrize("name", ["lorentz", "gauss", "flat top", "ring"])
def test_an_estimate_of_one_percent_is_close_to_the_error(name, m):
    """The largest one that rays at a fixed distance from the axis meet on their way through, as
    a fraction of the largest field at that distance, at order 3."""
    f = {"lorentz": lorentz, "gauss": gauss, "flat top": flat_top, "ring": ring(m)}[name]
    z = torch.linspace(-2.5, 2.5, 26, dtype=torch.float64)

    def errors(r):
        estimate, true = transverse_errors({m: turned(f)}, 3, torch.full_like(z, r), z)
        return float(estimate.max()) / (m * r ** (m - 1)), float(true.max()) / (m * r ** (m - 1))

    power = 4 if m < 3 else 2  # the estimate grows as r^power over the field
    r = 0.1 * (0.01 / errors(0.1)[0]) ** (1 / power)
    estimate, true = errors(r)
    assert estimate == pytest.approx(0.01)
    assert 0.0095 < true < 0.014


@pytest.mark.float64
def test_errors_of_several_harmonics_add_up_to_an_upper_bound():
    """One that is reached where the harmonics have their largest errors in one direction, as the
    first two have at the centre."""
    z = torch.linspace(-2.0, 2.0, 21, dtype=torch.float64)
    r = torch.full_like(z, 0.1)
    for profiles, at_least in (
        ({2: turned(lorentz, 0.0), 6: turned(gauss, 0.0)}, 0.98),
        ({1: turned(gauss), 3: turned(lorentz, -1.1)}, 0.6),
        ({1: turned(gauss), 2: turned(lorentz, 2.0), 3: turned(gauss, 0.3)}, 0.6),
    ):
        estimate, true = transverse_errors(profiles, 3, r, z)
        alone = [transverse_errors({m: f}, 3, r, z)[0] for m, f in profiles.items()]
        torch.testing.assert_close(estimate, sum(alone))
        assert (true < 1.05 * estimate + 1e-3 * estimate.max()).all()
        assert at_least < true.max() / estimate.max()


@pytest.mark.parametrize("order", [2, 3])
@pytest.mark.parametrize("kind", KINDS)
def test_the_round_part_has_the_estimate_of_a_round_lens(kind, order):
    """For a magnetic lens the strength is the scalar potential, B = phi_b'."""
    profile = dn(lorentz, 1) if kind == "magnetic" else lorentz
    axial = AxialAnalytical(lambda z: profile(z.reshape(1))[0], kind, half_extent=10.0)
    r, z = torch.full((5,), 0.4), torch.linspace(-1.5, 2.0, 5, dtype=get_default_dtype())
    torch.testing.assert_close(
        make({0: lorentz}, kind, order).first_omitted(r, z)[kind],
        LaplaceExpansion(axial, order=order).first_omitted(r, z)[kind],
    )


@pytest.mark.float64
def test_the_peak_field_is_the_largest_one_at_that_distance():
    """Over z and over the directions around the axis, for r much smaller than the lens."""
    from em_ray_tracer import MultipoleFieldLens

    profiles = {0: lorentz, 1: turned(gauss), 3: (lorentz, lambda z: 2e3 * gauss(z))}
    lens = MultipoleFieldLens.from_axial_analytical(
        profiles, "electrostatic", z=0.5, half_extent=10.0
    )
    r = torch.tensor([1e-3, 1e-2], dtype=torch.float64)
    transverse = 1 + 3 * r**2 * math.sqrt(1 + 4e6)
    expected = torch.hypot(torch.tensor(3 * math.sqrt(3) / 8).to(r), transverse)
    peak = lens.peak_field(r)
    assert set(peak) == {"electrostatic"}
    torch.testing.assert_close(peak["electrostatic"], expected, rtol=1e-4, atol=0)
    theta = torch.arange(720, dtype=torch.float64) * math.pi / 360
    x, y = 1e-2 * torch.cos(theta), 1e-2 * torch.sin(theta)
    centre = torch.zeros((), dtype=torch.float64)  # where both transverse parts peak
    del profiles[0]  # its transverse field is of a higher order in r
    E = field(make(profiles, order=5), "electrostatic", x, y, centre)
    largest = float(torch.linalg.vector_norm(E[:, :2], dim=-1).max())
    assert largest == pytest.approx(float(transverse[1]), rel=1e-3)


# ------------------------------------------------------------------ tracing a MultipoleFieldLens
TRACE_VOLTAGE = 1e4


def _trace_to(lens, state, z_out=0.1, order=3):
    from em_ray_tracer import ODESolver, OpticalSystem, Plane, Rays
    from em_ray_tracer.solvers.params import IntegratorParams

    solver = ODESolver.nonparaxial(order, IntegratorParams.RK4(dz=2e-5))
    system = OpticalSystem.from_components(lens, Plane(z=z_out, name="out"))
    rays = Rays.from_state(
        torch.tensor(state, dtype=get_default_dtype()), z=0.0, voltage=TRACE_VOLTAGE
    )
    with torch.no_grad():
        return solver.trace(system, rays).planes["out"]


def einzel(z):
    return -5e3 * torch.exp(-((z / 4e-3) ** 2))


def test_round_multipole_lens_traces_like_the_round_lens():
    """m = 0 alone is a round electrostatic lens: the same profile as a RoundFieldLens."""
    from em_ray_tracer import MultipoleFieldLens, RoundFieldLens

    state = [[1e-3, 0, 0, 0], [0, 2e-3, 5e-4, 0]]
    kw = dict(z=0.05, half_extent=20e-3)
    round_ = _trace_to(RoundFieldLens.from_axial_analytical(einzel, "electrostatic", **kw), state)
    multi = _trace_to(
        MultipoleFieldLens.from_axial_analytical({0: einzel}, "electrostatic", **kw), state
    )
    torch.testing.assert_close(multi.state, round_.state, rtol=1e-12, atol=1e-15)


def test_magnetic_quadrupole_lens_kicks_like_a_thin_multipole():
    """A weak magnetic quadrupole, potential a2(z) (x^2 - y^2), against the thin kick
    d(omega) = -K conj(w): K = 2i s int(a2) dz with s = eta / sqrt(phi_hat). The magnetic force
    turns the potential's pattern by 90/m degrees, hence the factor i."""
    import math

    from em_ray_tracer import MultipoleFieldLens
    from em_ray_tracer.constants import ETA, relativistic_potential

    amp, width, x0 = 2e-2, 3e-3, 1e-4
    a2 = lambda z: amp * torch.exp(-((z / width) ** 2))  # noqa: E731
    lens = MultipoleFieldLens.from_axial_analytical({2: a2}, "magnetic", z=0.05, half_extent=15e-3)
    out = _trace_to(lens, [[x0, 0, 0, 0], [0, 0, x0, 0]])
    k_from_x = -complex(float(out.xp[0]), float(out.yp[0])) / x0  # conj(w) = x0
    k_from_y = -complex(float(out.xp[1]), float(out.yp[1])) / complex(0, -x0)  # conj(i x0)
    s = ETA / math.sqrt(relativistic_potential(TRACE_VOLTAGE))
    expected = 2 * s * amp * width * math.sqrt(math.pi)
    for k in (k_from_x, k_from_y):
        assert k.imag == pytest.approx(expected, rel=1e-4)
        assert abs(k.real) < 1e-3 * expected  # second-order remainder only


@pytest.mark.float64
def test_round_magnetic_multipole_lens_traces_like_the_glaser_lens():
    """A Glaser field given as its m = 0 scalar potential, B0 a atan(z/a). That potential is
    +-B0 a pi/2 at the ends, so the taper must act on B = phi_b' (as for the round lens), not on
    the potential; both lenses then see the same tapered B and its expansion."""
    from em_ray_tracer import MultipoleFieldLens, RoundFieldLens

    B0, a = 0.1, 4e-3
    phi_b = lambda z: B0 * a * torch.atan(z / a)  # noqa: E731
    state = [[1e-3, 0, 0, 0], [0, 2e-3, 5e-4, 0]]
    glaser = _trace_to(RoundFieldLens.glaser(B0=B0, a=a, z=0.05), state)
    multi = MultipoleFieldLens.from_axial_analytical(
        {0: phi_b}, "magnetic", z=0.05, half_extent=10 * a
    )
    torch.testing.assert_close(_trace_to(multi, state).state, glaser.state, rtol=1e-12, atol=1e-15)


def test_multipole_lens_needs_the_nonparaxial_equations():
    from em_ray_tracer import MultipoleFieldLens, ODESolver, Rays

    lens = MultipoleFieldLens.from_axial_analytical(
        {0: einzel}, "electrostatic", z=0.0, half_extent=20e-3
    )
    rays = Rays.from_parallel(1e-3, 3, z=float(lens.z_start), voltage=TRACE_VOLTAGE)
    with pytest.raises(ValueError, match="non-paraxial"):
        ODESolver.paraxial().propagate(lens, rays)


@pytest.mark.float64
@pytest.mark.parametrize("kind", ["magnetic", "electrostatic"])
@pytest.mark.parametrize("m", [3, 4], ids=["hexapole", "octupole"])
def test_default_solver_treats_higher_multipoles_as_a_drift(m, kind):
    """The field of a pure hexapole or higher grows as r^2 or faster, so its first-order map, as
    used by the default solver, is that of a drift. No term of the expansion is left at order 1."""
    from em_ray_tracer import MultipoleFieldLens, OpticalSystem, Plane, Rays, RayTracer

    peak = {"magnetic": 20.0, "electrostatic": 2e9}[kind] * 1e3 ** (m - 3)
    lens = MultipoleFieldLens.from_axial_analytical(
        {m: lambda z: peak * torch.exp(-((z / 5e-3) ** 2))}, kind, z=0.05, half_extent=0.02
    )
    state = torch.tensor([[1e-4, 1e-3, 0, 0], [0, 1e-3, 5e-5, -1e-3]], dtype=get_default_dtype())
    drift = state.clone()
    drift[:, [0, 2]] += 0.1 * state[:, [1, 3]]

    system = OpticalSystem.from_components(lens, Plane(z=0.1, name="out"))
    rays = Rays.from_state(state, z=0.0, voltage=TRACE_VOLTAGE)
    with torch.no_grad():
        out = RayTracer.from_models(system, rays, verbose=False).trace().planes["out"]
    torch.testing.assert_close(out.state[:, :4], drift, rtol=0, atol=1e-12)

    # the lens is not weak: integrated to third order, it moves the same rays
    integrated = _trace_to(lens, state.tolist())
    assert (integrated.state[:, :4] - drift).abs().max() > 1e-8


def test_calling_a_multipole_field_gives_the_strengths_per_harmonic():
    field = MultipoleAnalytical(
        {0: lorentz, 2: (gauss, lorentz)}, fieldkind="magnetic", half_extent=10.0
    )
    z = torch.linspace(-1.0, 1.0, 5, dtype=get_default_dtype())
    got = field(z)
    assert set(got) == {0, 2}
    zero = torch.zeros_like(z)
    for m, expected in {0: (lorentz(z), zero), 2: (gauss(z), lorentz(z))}.items():
        torch.testing.assert_close(got[m]["magnetic"], expected)

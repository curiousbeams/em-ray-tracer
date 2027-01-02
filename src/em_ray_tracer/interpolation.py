"""Namespace holding different interpolation methods used throughout em-ray-tracer,
they allow compatibility with pytorch. \n
Supported interpolation methods:\n
    B-spline (tensor product, any number of dimensions)
    Linear interpolator (simpler, faster)
"""

from dataclasses import dataclass
from functools import lru_cache
from math import comb, factorial, perm, prod

import numpy as np
import torch
from numpy.polynomial import polynomial as P


# region ---------- B-spline ----------
@lru_cache(maxsize=None)
def _hermite_tail_coeffs(m: int) -> tuple[tuple[float, ...], ...]:
    """Monomial coefficients (ascending, length 2m) of the m polynomials H_k(u), k = 0..m-1.

    H_k has H_k^(j)(0) = delta_jk and H_k^(j)(1) = 0 for j < m, i.e. it carries the
    k-th derivative at u = 0 down to zero value and zero derivatives at u = 1:
        H_k(u) = u^k / k! * (1-u)^m * sum_{j<m-k} C(m-1+j, j) u^j
    """
    rows = []
    for k in range(m):
        s = [comb(m - 1 + j, j) for j in range(m - k)]
        q = P.polymul(s, P.polypow([1.0, -1.0], m))
        q = P.polymul(q, [0.0] * k + [1.0 / factorial(k)])
        row = np.zeros(2 * m)
        row[: len(q)] = q
        rows.append(tuple(row))
    return tuple(rows)


def _hermite_tail_deriv(m: int, k: int, n: int, u: torch.Tensor) -> torch.Tensor:
    """n-th derivative w.r.t. u of H_k at u (u clamped to <= 1 by the caller)."""
    if n >= 2 * m:
        return torch.zeros_like(u)
    c = _hermite_tail_coeffs(m)[k]
    out = torch.zeros_like(u)
    for i in range(n, 2 * m):
        out = out + c[i] * perm(i, n) * u ** (i - n)
    return out


# ---------- B-spline internals ----------
def b_spline_basis_funs(t: torch.Tensor, x: torch.Tensor, p: int):
    """Values of the p+1 nonzero B-splines at each x.
    Returns span index k (m,) and values (m, p+1) for B_{k-p..k, p}(x)."""
    n_basis = len(t) - p - 1
    k = (torch.searchsorted(t, x.contiguous(), right=True) - 1).clamp(p, n_basis - 1)

    N = torch.ones(len(x), 1, dtype=x.dtype, device=x.device)
    left = [None] * (p + 1)
    right = [None] * (p + 1)
    for j in range(1, p + 1):
        left[j] = x - t[k + 1 - j]
        right[j] = t[k + j] - x
        saved = torch.zeros_like(x)
        cols = []
        for r in range(j):
            temp = N[:, r] / (right[r + 1] + left[j - r])
            cols.append(saved + right[r + 1] * temp)
            saved = left[j - r] * temp
        cols.append(saved)
        N = torch.stack(cols, dim=1)
    return k, N


def b_spline_design_matrix(t: torch.Tensor, x: torch.Tensor, p: int) -> torch.Tensor:
    n_basis = len(t) - p - 1
    k, N = b_spline_basis_funs(t, x, p)
    cols = (k - p).unsqueeze(1) + torch.arange(p + 1, device=x.device)
    B = torch.zeros(len(x), n_basis, dtype=x.dtype, device=x.device)
    return B.scatter(1, cols, N)


def b_spline_make_knots(z: torch.Tensor, p: int, n_spans: int) -> torch.Tensor:
    """Clamped knot vector; interior knots placed at equal sample-count
    interval. It is assumed the input data has more points near features/non-linear sections"""
    idx = torch.linspace(0, len(z) - 1, n_spans + 1, dtype=z.dtype, device=z.device)[1:-1]
    lo, hi = idx.floor().int(), idx.ceil().int()
    frac = idx - lo
    interior = z[lo] * (1 - frac) + z[hi] * frac
    return torch.cat([z[:1].expand(p + 1), interior, z[-1:].expand(p + 1)])


def b_spline_make_knots_interp(z: torch.Tensor, p: int) -> torch.Tensor:
    """Clamped not-a-knot vector for odd p: n samples give exactly n basis functions."""
    h = (p + 1) // 2
    return torch.cat([z[:1].expand(p + 1), z[h : len(z) - h], z[-1:].expand(p + 1)])


_CHUNK_BYTES = 1 << 30  # gathered coefficients per evaluation chunk: 1 GiB


# ---------- B-spline main ----------
@dataclass
class b_spline:
    """
    Tensor-product B-spline fit on a rectilinear grid of any dimension d.

    z             1-D tensor (d = 1), or a list/tuple of d strictly ascending
                  1-D tensors with lengths n_1, ..., n_d
    field_values  shape (n_1, ..., n_d) for one field, or (n_1, ..., n_d, C)
                  for C fields. Axes follow the order of z (meshgrid "ij")
    order         spline degree p
    window_size   approx. samples per knot span (>= order + 1)
    n_spans       the number of knot spans, instead of window_size (None = use window_size)
    lam           P-spline smoothing strength (0 = plain regression spline)
    penalty_order order of the difference penalty used when lam > 0
    extrapolate   'error' | 'clamp' | 'polynomial'
    interpolate   bool

    order, window_size, n_spans, lam and penalty_order take either one value for all
    dimensions or a list/tuple with one value per dimension.

    setting interpolate = True ignores window_size and n_spans and enforces
    strict interpolation and no smoothing, this requires odd order
    and at least order + 1 samples per dimension.

    Returns f(n, z0) = derivative of order n at (batched) z0.
        d = 1:  n is an int; z0 is a scalar or (m,)
        d > 1:  n is a tuple of d ints, e.g. (1, 0, 0) = df/dx, (1, 0, 1) =
                d2f/dxdz (n = 0 gives the value); z0 is (d,) or (..., d)

    extrapolate   'error' | 'clamp' | 'polynomial' | 'smoothoff'
    'smoothoff': beyond the sampled range the field continues as a
    Hermite polynomial matching the spline's value and first (order-1)
    derivatives at the edge and going smoothly to 0 (with the same
    derivatives vanishing) over smooth_width. Exactly 0 further out.
    smooth_width  length of the tail per dimension (default: 10 % of that axis' range)
    """

    z: torch.Tensor | list | tuple
    field_values: torch.Tensor
    order: int | list | tuple = 5
    window_size: int | list | tuple = 10
    lam: float | list | tuple = 0.0
    penalty_order: int | list | tuple = 2
    extrapolate: str = "error"
    interpolate: bool = False  # exact interpolation (odd order, not-a-knot)
    smooth_width: float | list | tuple | None = None  # only for extrapolate='smoothoff'
    n_spans: int | list | tuple | None = None

    # --- setup checks ---
    def __post_init__(self):
        grids = list(self.z) if isinstance(self.z, (list, tuple)) else [self.z]
        d = len(grids)
        if d == 0 or any(g.ndim != 1 for g in grids):
            raise ValueError("z must be a 1-D tensor or a sequence of 1-D tensors")

        def per_dim(value, name):
            if not isinstance(value, (list, tuple)):
                return [value] * d
            if len(value) != d:
                raise ValueError(f"{name} needs one value per dimension ({d})")
            return list(value)

        orders = per_dim(self.order, "order")
        windows = per_dim(self.window_size, "window_size")
        spans = per_dim(self.n_spans, "n_spans")
        lams = per_dim(self.lam, "lam")
        penalties = per_dim(self.penalty_order, "penalty_order")

        if self.interpolate and any(lam > 0 for lam in lams):
            raise ValueError("lam > 0 is a smoothing option; use interpolate=False")

        for g, p, w, s in zip(grids, orders, windows, spans):
            if self.interpolate:
                if p % 2 == 0:
                    raise ValueError("interpolate=True needs an odd order")
                if len(g) < p + 1:
                    raise ValueError("interpolate=True needs at least order + 1 samples per axis")
            elif s is None and w < p + 1:
                raise ValueError("window_size must be at least order + 1")
            elif s is not None and s < 1:
                raise ValueError("n_spans must be at least 1")
            if torch.any(g[1:] <= g[:-1]):
                raise ValueError("z must be strictly ascending")
            if g.dtype != grids[0].dtype or g.device != grids[0].device:
                raise ValueError("all grid axes must share dtype and device")

        if self.extrapolate not in ("error", "clamp", "polynomial", "smoothoff"):
            raise ValueError("extrapolate must be 'error', 'clamp', 'polynomial' or 'smoothoff'")

        widths = per_dim(self.smooth_width, "smooth_width")
        self.widths = [
            0.1 * float(g[-1] - g[0]) if w is None else float(w) for g, w in zip(grids, widths)
        ]
        if any(w <= 0 for w in self.widths):
            raise ValueError("smooth_width must be positive")

        shape = tuple(len(g) for g in grids)
        if self.field_values.ndim not in (d, d + 1) or self.field_values.shape[:d] != shape:
            raise ValueError(f"field_values must have shape {shape} or {shape} + (C,)")
        self.squeeze = self.field_values.ndim == d
        y = self.field_values.unsqueeze(-1) if self.squeeze else self.field_values

        # --- calculation of coefficients ---
        # The tensor-product problem separates: solve the 1-D normal equations
        # along one axis at a time, never building the full (huge) system.
        knots = []
        coeff = y
        for axis, (g, p, w, s, lam, q) in enumerate(
            zip(grids, orders, windows, spans, lams, penalties)
        ):
            moved = coeff.movedim(axis, 0)
            rest = moved.shape[1:]
            rhs = moved.reshape(len(g), -1)

            if self.interpolate:
                t = b_spline_make_knots_interp(g, p)
                B = b_spline_design_matrix(t, g, p)  # square (n, n)
                n_basis = len(g)
                solved = torch.linalg.solve(B, rhs)  # LU, no BᵀB
            else:
                n_spans = max(1, len(g) // w) if s is None else s
                t = b_spline_make_knots(g, p, n_spans)
                n_basis = len(t) - p - 1
                if n_basis > len(g):
                    raise ValueError("more basis functions than samples, increase window_size")
                B = b_spline_design_matrix(t, g, p)
                A = B.T @ B
                if lam > 0:
                    D = torch.diff(torch.eye(n_basis, dtype=g.dtype, device=g.device), n=q, dim=0)
                    A = A + lam * D.T @ D
                L, info = torch.linalg.cholesky_ex(A)
                if info.item() != 0:
                    raise ValueError(
                        f"Normal equations are singular/ill-conditioned along axis {axis}: "
                        "too few samples per knot span (Schoenberg-Whitney). Increase "
                        "window_size, set lam > 0 or use float64."
                    )
                solved = torch.cholesky_solve(B.T @ rhs, L)

            coeff = solved.reshape((n_basis,) + rest).movedim(0, axis)
            knots.append(t)

        self.ndim = d
        self.orders = orders
        self.knots = knots
        self.lo = torch.stack([t[0] for t in knots])
        self.hi = torch.stack([t[-1] for t in knots])
        self.y = y
        self.coeff = coeff  # (nb_1, ..., nb_d, C)
        self._deriv_cache = {}

    # --- derivative coefficients ---
    def _derivative_coeff(self, n: tuple):
        """Coefficients, knots and degrees of the n-th (mixed) derivative."""
        knots, degrees = [], []
        for t, p, nd in zip(self.knots, self.orders, n):
            knots.append(t[nd : len(t) - nd])
            degrees.append(p - nd)

        if n in self._deriv_cache:
            return self._deriv_cache[n], knots, degrees

        cn = self.coeff
        for axis, (t, p, nd) in enumerate(zip(self.knots, self.orders, n)):
            for _ in range(nd):
                n_coeff = cn.shape[axis]
                dt = t[p + 1 : p + n_coeff] - t[1:n_coeff]
                shape = [1] * cn.ndim
                shape[axis] = -1
                cn = p * torch.diff(cn, dim=axis) / dt.reshape(shape)
                t = t[1:-1]
                p -= 1

        # not cached when part of an autograd graph, so repeated backward() works
        if not cn.requires_grad:
            self._deriv_cache[n] = cn
        return cn, knots, degrees

    def __call__(self, n, z0) -> torch.Tensor:
        d = self.ndim
        if isinstance(n, int):
            if d > 1 and n != 0:
                raise ValueError(f"for {d}-D data n must be a tuple of {d} ints")
            n = (n,) * d
        n = tuple(n)
        if len(n) != d or any(nd < 0 for nd in n):
            raise ValueError(f"n must hold {d} non-negative ints")

        z0 = torch.as_tensor(z0, dtype=self.lo.dtype, device=self.lo.device)
        if d == 1:
            batch = () if z0.ndim == 0 else (z0.numel(),)  # flattens
        else:
            if z0.ndim == 0 or z0.shape[-1] != d:
                raise ValueError(f"z0 must have shape (..., {d})")
            batch = z0.shape[:-1]
        x = z0.reshape(-1, d)  # (m, d)
        C = self.y.shape[-1]

        if self.extrapolate == "smoothoff":
            # one check for the whole batch (a host sync): the per-axis tails are only needed
            # when some point is outside, which an integrator inside the map rarely meets
            if ((x < self.lo) | (x > self.hi)).any():
                out = self._eval_smoothoff(n, x)
            else:
                out = self._eval_inside(n, x)
        else:
            # a point within roundoff of an edge (an integrator's last step landing a few ulp
            # past the end of the samples) counts as on the edge
            eps = torch.finfo(x.dtype).eps
            scale = self.hi.abs().maximum(self.lo.abs())
            tol = torch.maximum(1e-9 * (self.hi - self.lo), 64 * eps * scale)
            x = torch.where((x < self.lo) & (x >= self.lo - tol), self.lo, x)
            x = torch.where((x > self.hi) & (x <= self.hi + tol), self.hi, x)
            if self.extrapolate == "clamp":
                x = x.clamp(self.lo, self.hi)  # a no-op inside, so no check (and no sync)
            elif ((x < self.lo) | (x > self.hi)).any():
                if self.extrapolate == "error":
                    raise ValueError("z0 outside sample range")
                if self.extrapolate == "polynomial":
                    raise NotImplementedError()
            out = self._eval_inside(n, x)

        out = out.reshape(batch + (C,))
        return out[..., 0] if self.squeeze else out

    def _eval_inside(self, n: tuple, x: torch.Tensor) -> torch.Tensor:
        """The spline's n-th (mixed) derivative at points x (m, d) inside the box -> (m, C).

        Each point gathers prod(p + 1) coefficients of every channel (512 x C for a degree-7
        3D map), so a large batch gathers in chunks of about ``_CHUNK_BYTES``. The basis
        functions are computed once for the whole batch: their de Boor recursion is many small
        kernels, and on a GPU repeating them per chunk costs more than the chunks save.
        """
        m, C = len(x), self.y.shape[-1]
        if any(nd > p for nd, p in zip(n, self.orders)):
            return x.new_zeros(m, C)

        cn, knots, degrees = self._derivative_coeff(n)
        idx, basis = [], []  # per axis: the (p+1) coefficient indices and basis values
        for axis, (t, p) in enumerate(zip(knots, degrees)):
            k, Nv = b_spline_basis_funs(t, x[:, axis], p)
            idx.append((k - p).unsqueeze(1) + torch.arange(p + 1, device=x.device))
            basis.append(Nv)

        per_point = prod(p + 1 for p in degrees) * C * cn.element_size()
        rows = max(1, _CHUNK_BYTES // per_point)
        if m <= rows:
            return self._contract(cn, idx, basis)
        parts = []
        for a in range(0, m, rows):
            chunk = slice(a, a + rows)
            parts.append(self._contract(cn, [i[chunk] for i in idx], [b[chunk] for b in basis]))
        return torch.cat(parts)

    @staticmethod
    def _contract(cn: torch.Tensor, idx: list, basis: list) -> torch.Tensor:
        """Gather the coefficients around each point and contract them with its basis
        functions -> (m, C)."""
        m, C = len(idx[0]), cn.shape[-1]
        # flat indices of the (p_1+1)*...*(p_d+1) coefficients around each point
        flat = torch.zeros(m, 1, dtype=torch.long, device=cn.device)
        for axis, i in enumerate(idx):
            flat = (flat.unsqueeze(2) * cn.shape[axis] + i.unsqueeze(1)).flatten(1)
        out = cn.reshape(-1, C)[flat]  # (m, P, C)

        # contract one axis at a time, last axis first
        for Nv in reversed(basis):
            out = out.reshape(m, out.shape[1] // Nv.shape[1], Nv.shape[1], C)
            out = (out * Nv[:, None, :, None]).sum(dim=2)
        return out[:, 0]  # (m, C)

    def _eval_smoothoff(self, n: tuple, x: torch.Tensor, ax: int = 0) -> torch.Tensor:
        """n-th (mixed) derivative with the smooth-off tails, handled one axis at a time.

        Outside axis `ax` the field is P(t) = sum_k f_t^(k)(edge) L^k H_k(t/L), t the distance
        past the edge and f_t^(k) the k-th derivative in the outward direction, taken at the
        edge point (itself extended along the remaining axes). So in d > 1 it is a tensor
        product of 1-D tails.
        """
        if ax == self.ndim:
            return self._eval_inside(n, x)

        C = self.y.shape[-1]
        out = torch.zeros(len(x), C, dtype=self.coeff.dtype, device=x.device)
        xa = x[:, ax]
        lo, hi = self.lo[ax], self.hi[ax]
        p, L = self.orders[ax], self.widths[ax]

        inside = (xa >= lo) & (xa <= hi)
        if inside.any():
            out[inside] = self._eval_smoothoff(n, x[inside], ax + 1)

        for side, edge, mask in ((1, hi, xa > hi), (-1, lo, xa < lo)):
            if not mask.any():
                continue
            xs = x[mask]
            u = side * (xs[:, ax] - edge) / L
            live = (u < 1).to(u.dtype)  # exactly zero beyond the tail
            u = u.clamp(max=1.0)
            xe = xs.clone()
            xe[:, ax] = edge
            acc = torch.zeros(len(xs), C, dtype=out.dtype, device=x.device)
            for k in range(p):  # derivatives 0..p-1 at the edge: C^(p-1), like the spline
                a_k = self._eval_smoothoff(n[:ax] + (k,) + n[ax + 1 :], xe, ax + 1)
                h = _hermite_tail_deriv(p, k, n[ax], u)
                acc = acc + (side ** (k + n[ax])) * L ** (k - n[ax]) * a_k * h[:, None]
            out[mask] = acc * live[:, None]
        return out


# endregion ---------- B-spline ----------

# region --- Linear ---


def _segment(zq, z_sample):
    return (torch.searchsorted(z_sample, zq.contiguous(), right=True) - 1).clamp(
        0, len(z_sample) - 2
    )


def linear_interpolate(v: torch.Tensor, zq: torch.Tensor, z_sample: torch.Tensor):
    i = _segment(zq, z_sample)
    t = (zq - z_sample[i]) / (z_sample[i + 1] - z_sample[i])
    t = t.view(-1, *[1] * (v.ndim - 1))
    return torch.lerp(v[i], v[i + 1], t)

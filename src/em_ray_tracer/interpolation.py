
"""Namespace holding different interpolation methods used throughout em-ray-tracer,
they allow compatibility with pytorch. \n
Supported interpolation methods:\n
    B-spline (tensor product, any number of dimensions)
"""
from dataclasses import dataclass

import torch


# region ---------- B-spline ----------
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
    return torch.cat([z[:1].expand(p + 1), z[h:len(z) - h], z[-1:].expand(p + 1)])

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
    lam           P-spline smoothing strength (0 = plain regression spline)
    penalty_order order of the difference penalty used when lam > 0
    extrapolate   'error' | 'clamp' | 'polynomial'
    interpolate   bool

    order, window_size, lam and penalty_order take either one value for all
    dimensions or a list/tuple with one value per dimension.

    setting interpolate = True ignores window_size and enforces
    strict interpolation and no smoothing, this requires odd order
    and at least order + 1 samples per dimension.

    Returns f(n, z0) = derivative of order n at (batched) z0.
        d = 1:  n is an int; z0 is a scalar or (m,)
        d > 1:  n is a tuple of d ints, e.g. (1, 0, 0) = df/dx, (1, 0, 1) =
                d2f/dxdz (n = 0 gives the value); z0 is (d,) or (..., d)
    """
    z: torch.Tensor | list | tuple
    field_values: torch.Tensor
    order: int | list | tuple = 5
    window_size: int | list | tuple = 10
    lam: float | list | tuple = 0.0
    penalty_order: int | list | tuple = 2
    extrapolate: str = "error"
    interpolate: bool = False      # new: exact interpolation (odd order, not-a-knot)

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
        lams = per_dim(self.lam, "lam")
        penalties = per_dim(self.penalty_order, "penalty_order")

        if self.interpolate and any(l > 0 for l in lams):
            raise ValueError("lam > 0 is a smoothing option; use interpolate=False")
        
        for g, p, w in zip(grids, orders, windows):
            if self.interpolate:
                if p % 2 == 0:
                    raise ValueError("interpolate=True needs an odd order")
                if len(g) < p + 1:
                    raise ValueError("interpolate=True needs at least order + 1 samples per axis")
            elif w < p + 1:
                raise ValueError("window_size must be at least order + 1")
            if torch.any(g[1:] <= g[:-1]):
                raise ValueError("z must be strictly ascending")
            if g.dtype != grids[0].dtype or g.device != grids[0].device:
                raise ValueError("all grid axes must share dtype and device")
        
        if self.extrapolate not in ("error", "clamp", "polynomial"):
            raise ValueError("extrapolate must be 'error', 'clamp' or 'polynomial'")

        shape = tuple(len(g) for g in grids)
        if self.field_values.ndim not in (d, d + 1) or self.field_values.shape[:d] != shape:
            raise ValueError(f"field_values must have shape {shape} or {shape} + (C,)")
        self.squeeze = (self.field_values.ndim == d)
        y = self.field_values.unsqueeze(-1) if self.squeeze else self.field_values

        # --- calculation of coefficients ---
        # The tensor-product problem separates: solve the 1-D normal equations
        # along one axis at a time, never building the full (huge) system.
        knots = []
        coeff = y
        for axis, (g, p, w, lam, q) in enumerate(
                zip(grids, orders, windows, lams, penalties)):
            moved = coeff.movedim(axis, 0)
            rest = moved.shape[1:]
            rhs = moved.reshape(len(g), -1)

            if self.interpolate:
                t = b_spline_make_knots_interp(g, p)
                B = b_spline_design_matrix(t, g, p)            # square (n, n)
                n_basis = len(g)
                solved = torch.linalg.solve(B, rhs)            # LU, no BᵀB
            else:
                n_spans = max(1, len(g) // w)
                t = b_spline_make_knots(g, p, n_spans)
                n_basis = len(t) - p - 1
                if n_basis > len(g):
                    raise ValueError("more basis functions than samples, increase window_size")
                B = b_spline_design_matrix(t, g, p)
                A = B.T @ B
                if lam > 0:
                    D = torch.diff(torch.eye(n_basis, dtype=g.dtype, device=g.device),
                                   n=q, dim=0)
                    A = A + lam * D.T @ D
                L, info = torch.linalg.cholesky_ex(A)
                if info.item() != 0:
                    raise ValueError(
                        f"Normal equations are singular/ill-conditioned along axis {axis}: "
                        "too few samples per knot span (Schoenberg-Whitney). Increase "
                        "window_size, set lam > 0 or use float64.")
                solved = torch.cholesky_solve(B.T @ rhs, L)

            coeff = solved.reshape((n_basis,) + rest).movedim(0, axis)
            knots.append(t)
        
        self.ndim = d
        self.orders = orders
        self.knots = knots
        self.lo = torch.stack([t[0] for t in knots])
        self.hi = torch.stack([t[-1] for t in knots])
        self.y = y
        self.coeff = coeff                            # (nb_1, ..., nb_d, C)
        self._deriv_cache = {}

    # --- derivative coefficients ---
    def _derivative_coeff(self, n: tuple):
        """Coefficients, knots and degrees of the n-th (mixed) derivative."""
        knots, degrees = [], []
        for t, p, nd in zip(self.knots, self.orders, n):
            knots.append(t[nd: len(t) - nd])
            degrees.append(p - nd)

        if n in self._deriv_cache:
            return self._deriv_cache[n], knots, degrees

        cn = self.coeff
        for axis, (t, p, nd) in enumerate(zip(self.knots, self.orders, n)):
            for _ in range(nd):
                n_coeff = cn.shape[axis]
                dt = t[p + 1: p + n_coeff] - t[1: n_coeff]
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
            batch = () if z0.ndim == 0 else (z0.numel(),)      # flattens
        else:
            if z0.ndim == 0 or z0.shape[-1] != d:
                raise ValueError(f"z0 must have shape (..., {d})")
            batch = z0.shape[:-1]
        x = z0.reshape(-1, d)                                  # (m, d)
        m, C = len(x), self.y.shape[-1]

        if ((x < self.lo) | (x > self.hi)).any():
            if self.extrapolate == "error":
                raise ValueError("z0 outside sample range")
            if self.extrapolate == "clamp":
                x = x.clamp(self.lo, self.hi)
            if self.extrapolate == "polynomial":
                raise NotImplementedError()

        if any(nd > p for nd, p in zip(n, self.orders)):
            out = x.new_zeros(m, C)
        else:
            cn, knots, degrees = self._derivative_coeff(n)

            # flat indices of the (p_1+1)*...*(p_d+1) coefficients around each point
            flat = torch.zeros(m, 1, dtype=torch.long, device=x.device)
            basis = []
            for axis, (t, p) in enumerate(zip(knots, degrees)):
                k, Nv = b_spline_basis_funs(t, x[:, axis], p)
                idx = (k - p).unsqueeze(1) + torch.arange(p + 1, device=x.device)
                flat = (flat.unsqueeze(2) * cn.shape[axis] + idx.unsqueeze(1)).flatten(1)
                basis.append(Nv)
            out = cn.reshape(-1, C)[flat]                      # (m, P, C)

            # contract one axis at a time, last axis first
            for Nv in reversed(basis):
                out = out.reshape(m, out.shape[1] // Nv.shape[1], Nv.shape[1], C)
                out = (out * Nv[:, None, :, None]).sum(dim=2)
            out = out[:, 0]                                    # (m, C)

        out = out.reshape(batch + (C,))
        return out[..., 0] if self.squeeze else out
#endregion ---------- B-spline ----------

#region --- Linear ---

def _segment(zq,z_sample):
    return (torch.searchsorted(z_sample, zq.contiguous(), right=True) - 1).clamp(0, len(z_sample) - 2)

def linear_interpolate(v : torch.Tensor, zq : torch.Tensor, z_sample : torch.Tensor):  
    i = _segment(zq,z_sample)
    t = (zq - z_sample[i]) / (z_sample[i + 1] - z_sample[i])
    t = t.view(-1, *[1] * (v.ndim - 1))
    return torch.lerp(v[i], v[i + 1], t) 



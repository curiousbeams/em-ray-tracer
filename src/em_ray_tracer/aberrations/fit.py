"""Differentiable least-squares fit of an aberration basis to traced rays."""

from typing import Literal

import torch

from em_ray_tracer.aberrations.basis import AberrationBasis
from em_ray_tracer.aberrations.rotation import fit_rotation


def fit_coefficients(
    basis: AberrationBasis,
    omega: torch.Tensor,
    w: torch.Tensor,
    w_out: torch.Tensor,
    weight: torch.Tensor | None = None,
    rotation: torch.Tensor | Literal["standard"] = "standard",
    rcond: float = 1e-10,
    spread_tol: tuple[float, float] | None = None,
    delta: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Fit ``w_out ~ sum_k delta_w_k(omega, w)`` for the terms of ``basis``.

    Real and imaginary parts are stacked into one real least-squares problem (the model is
    real-linear, not complex-linear, in the coefficients). The problem is solved by QR on
    column-normalized data, which is differentiable, so fitted coefficients can be
    optimization targets. Columns are normalized because a constant shift and a cubic in
    10 mrad slopes differ by ~1e6 in scale. They are scaled by their largest entry rather
    than their norm: a seventh-order column at 1 mrad holds ~1e-21, whose square is a float32
    subnormal, and Apple GPUs flush those to zero.

    Returns ``(values, residual_rms, rotation, uncertainty)``: complex coefficients (real
    tensors for real terms), the weighted RMS of |w_out - model|, the rotation removed, and
    each coefficient's standard error, sigma sqrt(diag((A^T W A)^-1)) with sigma^2 the
    weighted residual sum of squares over the degrees of freedom (complex for complex terms:
    real and imaginary parts separately). ``delta``, the rays' energy deviations, is needed
    by chromatic terms.

    The residual of traced rays is not noise: it is what the basis leaves out (higher orders,
    or terms the symmetry was assumed to forbid). So the uncertainty says how well these rays
    determine a coefficient *given the basis*: a value within a few uncertainties of zero is
    not resolved. It does not measure the bias that the left-out terms cause, which is
    systematic and can be many uncertainties: fitted to third order, the fifth-order
    spherical aberration of a wide cone leaks into C30 and shows up as a "significant" C10.
    Refit with the next order, or with a smaller aperture, to see how far a value moves.

    Raises
    ------
    ValueError
        If the rays do not constrain some term, e.g. a meridional fan (y = y' = 0) cannot
        separate x- from y-astigmatism. The message names the terms.
    """

    # --- remove rotation ---
    if rotation == "standard":
        rotation = fit_rotation(w, omega, w_out, weight=weight, spread_tol=spread_tol)
    else:
        rotation = torch.as_tensor(rotation, dtype=w_out.real.dtype, device=w_out.device).detach()
    w_out = w_out * torch.exp(-1j * rotation)  # de-rotation

    # --- final fit ---
    A, index = basis.design_matrix(omega, w, delta)
    if weight is None:
        weight = torch.ones(w_out.shape, dtype=A.real.dtype, device=A.device)
    sw = weight.sqrt().unsqueeze(-1)
    A_real = torch.cat([A.real * sw, A.imag * sw], dim=-2)
    y = torch.cat([w_out.real * sw[..., 0], w_out.imag * sw[..., 0]], dim=-1)

    scale1 = A_real.detach().abs().amax(dim=-2).clamp_min(torch.finfo(A_real.dtype).tiny)
    scale2 = (A_real.detach() / scale1).norm(dim=-2).clamp_min(torch.finfo(A_real.dtype).tiny)
    scale = scale1 * scale2

    Q, R = torch.linalg.qr(A_real / (scale))
    diag = R.diagonal(dim1=-2, dim2=-1).abs().detach()
    bad = (diag < rcond * diag.max()).nonzero().flatten().tolist()
    if bad:
        parts = [f"{index[i][0]} ({'imag' if index[i][1] else 'real'})" for i in bad]
        raise ValueError(f"The rays do not constrain {parts}; use a fuller bundle or basis.")
    x = torch.linalg.solve_triangular(R, (Q.mT @ y).unsqueeze(-1), upper=True).squeeze(-1)
    x = x / scale

    residual = y - A_real @ x
    n = residual.shape[-1] // 2
    residual_rms = torch.sqrt(
        (residual[..., :n] ** 2 + residual[..., n:] ** 2).sum(-1)
        / weight.sum(-1).clamp_min(torch.finfo(weight.dtype).tiny)
    )

    # standard errors: (A^T W A)^-1 = (R^T R)^-1 in the scaled columns
    dof = 2 * (weight > 0).sum(-1) - A_real.shape[-1]
    sigma2 = (residual**2).sum(-1) / dof.clamp_min(1).to(residual.dtype)
    eye = torch.eye(R.shape[-1], dtype=R.dtype, device=R.device).expand_as(R)
    R_inv = torch.linalg.solve_triangular(R, eye, upper=True)
    sigma = torch.sqrt(sigma2.unsqueeze(-1) * (R_inv**2).sum(-1)) / scale

    def per_term(columns: torch.Tensor) -> dict[str, torch.Tensor]:
        re: dict[str, torch.Tensor] = {}
        im: dict[str, torch.Tensor] = {}
        for (name, is_imag), xi in zip(index, columns.unbind(-1)):
            (im if is_imag else re)[name] = xi
        return {name: torch.complex(re[name], im[name]) if name in im else re[name] for name in re}

    return per_term(x), residual_rms, rotation, per_term(sigma)

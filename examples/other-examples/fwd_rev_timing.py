"""Forward- vs reverse-mode derivative chains for an analytic axial profile.

``AxialAnalytical`` gets the n-th z-derivative of a profile by nesting ``torch.func.jacrev``
n times and mapping it over the z samples with ``vmap``. For a scalar function of a scalar,
forward and reverse mode give the same numbers, but the nested reverse chain is the faster one
(about 10x at the third derivative). This times both chains on a 1000-point z grid and checks
that they agree.

Run: uv run python examples/fwd_rev_timing.py
"""

import statistics
import time

import torch

from em_ray_tracer.constants import get_default_dtype


def analytic(z, phi0=8e3, Q=1e3, K=1.0, width=10e-3):
    """An electrostatic profile with soft edges: the difference of two arctan steps."""
    return phi0 * (
        torch.exp(K * torch.arctan(Q * (z + width / 2)))
        - torch.exp(K * torch.arctan(Q * (z - width / 2)))
    )


def chain(f, n, jac):
    for _ in range(n):
        f = jac(f)
    return torch.vmap(f)


def median_time(fn, z, repeats=30):
    fn(z)  # warm-up: tracing
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(z)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def main():
    z = torch.linspace(-50e-3, 50e-3, 1000, dtype=get_default_dtype())
    print(
        f"{'order':>5} {'jacfwd [ms]':>12} {'jacrev [ms]':>12} {'rev/fwd':>8} {'max rel diff':>13}"
    )
    for n in range(1, 6):
        fwd, rev = chain(analytic, n, torch.func.jacfwd), chain(analytic, n, torch.func.jacrev)
        a, b = fwd(z), rev(z)
        diff = float(((a - b).abs() / a.abs().max()).max())
        t_fwd, t_rev = median_time(fwd, z), median_time(rev, z)
        print(
            f"{n:>5} {t_fwd * 1e3:>12.3f} {t_rev * 1e3:>12.3f} {t_rev / t_fwd:>8.2f} {diff:>13.1e}"
        )


if __name__ == "__main__":
    main()

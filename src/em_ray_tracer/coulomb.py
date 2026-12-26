"""Stochastic Coulomb interactions in a field-free beam segment, by direct N-body simulation.

The ray tracer follows each ray on its own, with z as the variable, so it has no
electron-electron interactions. They need every electron's position at the same time, so this
module integrates them in time instead, for the simplest case that matters: a field-free
segment of a probe-forming column, between two lenses, with a crossover inside it.

Electrons enter the segment of length L at random (Poisson) times, at the rate I/e that makes
up the current. Without interactions, each would travel in a straight line through a crossover
of radius r_c at z = S_c L, inside a cone of half-angle alpha that it fills uniformly. Inside
the segment every electron pushes on every other one by Coulomb's law, and their motions are
integrated together with the leapfrog scheme. Afterwards each electron is projected back along
its final direction to the crossover plane: the distance from where it would have crossed is
its displacement, and the change in its kinetic energy its share of the Boersch effect.

Part of the displacement is the same for every electron on the same path: the space-charge
lens, which refocusing removes (:func:`refocus`). What is left is the trajectory displacement,
the blur that no lens can take out.

Non-relativistic (the beam voltage should be well below 511 kV), point electrons, no image
charges on electrodes, and no interactions with electrons outside the segment. SI units,
energies in eV. The pairwise forces cost O(n^2) per step for the n electrons in flight, which
the result reports, so currents that put more than a few thousand electrons in the segment at
once are slow.
"""

import math
from dataclasses import dataclass

import torch

from em_ray_tracer.constants import E_CHARGE, EPS0, M_E, get_default_dtype

K_COULOMB = E_CHARGE**2 / (4 * math.pi * EPS0 * M_E)
"""e^2 / (4 pi eps0 m) [m^3 s^-2]: the acceleration of an electron 1 m from another."""


@dataclass
class SegmentResult:
    """One row per electron that crossed the whole segment in steady state.

    Attributes
    ----------
    displacement : (n, 2) where it appears to cross the crossover plane, minus where it would
        have crossed without interactions [m].
    slope : (n, 2) its initial slope.
    start : (n, 2) where it would have crossed the crossover plane [m].
    energy : (n,) its change in kinetic energy [eV].
    in_flight : the largest number of electrons inside the segment at one time.
    """

    displacement: torch.Tensor
    slope: torch.Tensor
    start: torch.Tensor
    energy: torch.Tensor
    in_flight: int


def _uniform_disc(n: int, generator: torch.Generator, **kw) -> torch.Tensor:
    """n points spread uniformly over the unit disc."""
    r = torch.sqrt(torch.rand(n, generator=generator, **kw))
    phi = 2 * math.pi * torch.rand(n, generator=generator, **kw)
    return torch.stack([r * torch.cos(phi), r * torch.sin(phi)], dim=-1)


def simulate_segment(
    current: float,
    voltage: float,
    length: float,
    semiangle: float,
    crossover: float = 0.5,
    crossover_radius: float = 0.5e-6,
    steps: int = 1000,
    runs: int = 1,
    seed: int = 0,
    device: torch.device | str | None = None,
) -> SegmentResult:
    """Trace a stream of interacting electrons through a field-free beam segment.

    Parameters
    ----------
    current, voltage, length, semiangle
        The beam current [A], beam energy [eV], segment length [m], and half-angle of the
        beam [rad].
    crossover
        Position S_c of the crossover as a fraction of the length (0 at the entrance, 1 at
        the exit).
    crossover_radius
        Radius of the crossover without interactions [m], filled uniformly.
    steps
        Time steps per run; a run lasts three transit times. Check convergence by doubling it.
    runs
        Independent runs, with their electrons pooled.
    seed
        Seed of the first run; run k uses seed + k. The electrons are drawn on the CPU, so a
        seed gives the same electrons on every device.
    device
        Where the electrons are integrated; torch's default device if None.
    """
    device = torch.get_default_device() if device is None else torch.device(device)
    kw = {"dtype": get_default_dtype(), "device": device}
    draw = {"dtype": get_default_dtype(), "device": "cpu"}
    v = math.sqrt(2 * E_CHARGE * voltage / M_E)
    transit = length / v
    z_c = crossover * length
    dt = 3 * transit / steps
    rows: dict[str, list[torch.Tensor]] = {
        "displacement": [],
        "slope": [],
        "start": [],
        "energy": [],
    }
    in_flight = 0
    for run in range(runs):
        gen = torch.Generator().manual_seed(seed + run)
        # entry times over four transit times; keep the electrons that enter in the middle two
        rate = torch.tensor(current / E_CHARGE * 4 * transit, **draw)
        n = int(torch.poisson(rate, generator=gen))
        t_in = -transit + 4 * transit * torch.rand(n, generator=gen, **draw)
        start = crossover_radius * _uniform_disc(n, gen, **draw)
        slope = semiangle * _uniform_disc(n, gen, **draw)
        t_in, start, slope = (t.to(device) for t in (t_in, start, slope))
        # positions at t = 0 on the unperturbed paths (z < 0: not entered yet)
        z = -v * t_in
        pos = torch.cat([start + (z - z_c)[:, None] * slope, z[:, None]], dim=-1)
        vel = torch.cat([v * slope, torch.full((n, 1), v, **kw)], dim=-1)

        def acceleration(pos: torch.Tensor) -> tuple[torch.Tensor, int]:
            a = torch.zeros_like(pos)
            inside = ((pos[:, 2] >= 0) & (pos[:, 2] < length)).nonzero().squeeze(1)
            p = pos[inside]
            d = p[:, None, :] - p[None, :, :]
            r2 = (d**2).sum(-1)
            r2.fill_diagonal_(float("inf"))
            a[inside] = K_COULOMB * (d / r2[..., None] ** 1.5).sum(1)
            return a, len(inside)

        a, count = acceleration(pos)
        for _ in range(steps):  # leapfrog: kick, drift, kick
            vel = vel + 0.5 * dt * a
            pos = pos + dt * vel
            a, count = acceleration(pos)
            in_flight = max(in_flight, count)
            vel = vel + 0.5 * dt * a
        keep = (t_in >= 0) & (t_in < 2 * transit)
        p, u = pos[keep], vel[keep]
        final_slope = u[:, :2] / u[:, 2:]
        apparent = p[:, :2] - (p[:, 2:] - z_c) * final_slope
        rows["displacement"].append(apparent - start[keep])
        rows["slope"].append(slope[keep])
        rows["start"].append(start[keep])
        energy0 = 0.5 * M_E * v**2 * (1 + (slope[keep] ** 2).sum(1))  # its own initial energy
        rows["energy"].append((0.5 * M_E * (u**2).sum(1) - energy0) / E_CHARGE)
    return SegmentResult(**{k: torch.cat(v) for k, v in rows.items()}, in_flight=in_flight)


def refocus(
    result: SegmentResult, keep: float = 0.8
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Remove the space-charge lens from the displacements of :func:`simulate_segment`.

    Fits displacement = A slope + B start, the part that is the same for every electron on the
    same path, ignoring the largest (1 - keep) of the residuals so that rare close encounters
    do not set the lens. Returns the residual displacements (centred on their median), the
    shift of the crossover along the axis, -A [m], and its change in magnification, B.
    """
    s, x, d = result.slope, result.start, result.displacement
    X = torch.stack([torch.cat([s[:, 0], s[:, 1]]), torch.cat([x[:, 0], x[:, 1]])], dim=-1)
    y = torch.cat([d[:, 0], d[:, 1]])
    use = torch.ones(len(y), dtype=torch.bool, device=y.device)
    coef = torch.zeros(2, dtype=y.dtype, device=y.device)
    for _ in range(4):
        coef = torch.linalg.lstsq(X[use], y[use].unsqueeze(-1)).solution.squeeze(-1)
        r = (y - X @ coef).abs()
        use = r <= torch.quantile(r, keep)
    residual = (y - X @ coef).reshape(2, -1).T
    return residual - residual.median(dim=0).values, -coef[0], coef[1]


def fw50_points(points: torch.Tensor) -> torch.Tensor:
    """Diameter of the circle, centred on the median, that holds half of the points (n, 2)."""
    centre = points.median(dim=0).values
    return 2 * (points - centre).norm(dim=-1).median()

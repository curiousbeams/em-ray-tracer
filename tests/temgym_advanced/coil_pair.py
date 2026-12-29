"""Two overlapping current loops, tilted and shifted against each other: a field with no axis.

Used to compare em-ray-tracer with TEMGYM Advanced (docs/comparison-temgym-advanced.md). It
needs numpy only, so that both tracers can take the same field from here.

Without a common axis there is no paraxial or aberration theory to compare with. The field
is the Biot-Savart sum over ``N`` equal elements of each loop. For a smooth closed loop that sum
converges geometrically, as (distance from the loop's axis / radius)^N, to a magnetic field that
satisfies Maxwell's equations.
"""

import numpy as np

MU0 = 4e-7 * np.pi
VOLTAGE = 1e4  # V
Z_START, Z_END = -40e-3, 30e-3  # m, where the rays start and are compared
HALF_WIDTH = 3e-3  # m, half side of the box that contains the rays
N = 128

# radius [m], centre [m], tilt about x and y [rad], field at the loop's own centre [T]
LOOPS = (
    (8e-3, (0.3e-3, -0.2e-3, 0.0), (0.08, 0.00), 0.06),
    (7e-3, (-0.2e-3, 0.4e-3, 12e-3), (-0.03, 0.08), -0.05),
)


def _elements():
    t = 2 * np.pi * np.arange(N) / N
    points, elements = [], []
    for radius, centre, (tx, ty), b_centre in LOOPS:
        rx = np.array([[1, 0, 0], [0, np.cos(tx), -np.sin(tx)], [0, np.sin(tx), np.cos(tx)]])
        ry = np.array([[np.cos(ty), 0, np.sin(ty)], [0, 1, 0], [-np.sin(ty), 0, np.cos(ty)]])
        rot = ry @ rx
        current = 2 * radius * b_centre / MU0
        ring = radius * np.stack([np.cos(t), np.sin(t), 0 * t], -1)
        tangent = radius * np.stack([-np.sin(t), np.cos(t), 0 * t], -1) * 2 * np.pi / N
        points.append(ring @ rot.T + np.array(centre))
        elements.append(MU0 * current / (4 * np.pi) * tangent @ rot.T)
    return np.concatenate(points).T.copy(), np.concatenate(elements).T.copy()


(PX, PY, PZ), (LX, LY, LZ) = _elements()


def field(x, y, z):
    """(Bx, By, Bz) [T] at one point. Plain enough for numba."""
    dx, dy, dz = x - PX, y - PY, z - PZ
    w = (dx * dx + dy * dy + dz * dz) ** -1.5
    return (
        np.sum((LY * dz - LZ * dy) * w),
        np.sum((LZ * dx - LX * dz) * w),
        np.sum((LX * dy - LY * dx) * w),
    )


def sample(step):
    """The field on a grid over the box: values (nx, ny, nz, 3), origin and spacing. ``step`` is
    the transverse spacing; along z it is the nearest one that divides the length."""
    x = np.linspace(-HALF_WIDTH, HALF_WIDTH, round(2 * HALF_WIDTH / step) + 1)
    z = np.linspace(Z_START, Z_END, round((Z_END - Z_START) / step) + 1)
    out = np.empty((len(x), len(x), len(z), 3))
    for k, zk in enumerate(z):
        dx, dy, dz = x[:, None, None] - PX, x[None, :, None] - PY, zk - PZ
        w = (dx * dx + dy * dy + dz * dz) ** -1.5
        out[:, :, k, 0] = ((LY * dz - LZ * dy) * w).sum(-1)
        out[:, :, k, 1] = ((LZ * dx - LX * dz) * w).sum(-1)
        out[:, :, k, 2] = ((LX * dy - LY * dx) * w).sum(-1)
    spacing = (x[1] - x[0], x[1] - x[0], z[1] - z[0])
    return out, (-HALF_WIDTH, -HALF_WIDTH, Z_START), spacing


def rays():
    """(48, 4): x, x', y, y' at ``Z_START``. A cone of up to 20 mrad from each of two points."""
    out = []
    for x0, y0 in ((0.0, 0.0), (0.2e-3, -0.1e-3)):
        for slope in (5e-3, 10e-3, 20e-3):
            t = 2 * np.pi * np.arange(8) / 8 + 0.2
            for c, s in zip(np.cos(t), np.sin(t)):
                out.append((x0, slope * c, y0, slope * s))
    return np.array(out)

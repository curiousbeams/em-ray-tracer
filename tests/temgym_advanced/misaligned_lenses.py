"""A shifted round lens followed by a multipole on another axis: numbers only, no field code.

Used to compare em-ray-tracer with TEMGYM Advanced (docs/comparison-temgym-advanced.md). Each
tracer builds the off-axis field itself from these axial profiles, all exp(-(z/a)^2) times:

* round lens: B_z on its axis [T];
* multipole: a_m, for the magnetic scalar potential sum of a_m r^m cos(m theta), B = +grad.
"""

import numpy as np

VOLTAGE = 1e4  # V
Z_START, Z_END = -30e-3, 85e-3  # m
WIDTH = 4e-3  # a [m], both elements
EXTENT = 6  # em-ray-tracer ends each field at 6a, where the profile is 2e-16

ROUND = dict(z=0.0, shift=(0.2e-3, -0.15e-3), B0=0.06)
TILT = (10e-3, -5e-3)  # slopes of the round lens's axis, in the tilted variant
MULTIPOLE = dict(z=55e-3, shift=(-0.3e-3, 0.1e-3), a={1: 1e-3, 2: 0.3, 3: 60.0})  # T m^(1-m)


def rays():
    """(48, 4): x, x', y, y' at ``Z_START``. A cone of up to 20 mrad from each of two points."""
    out = []
    for x0, y0 in ((0.0, 0.0), (0.2e-3, -0.1e-3)):
        for slope in (5e-3, 10e-3, 20e-3):
            t = 2 * np.pi * np.arange(8) / 8 + 0.2
            for c, s in zip(np.cos(t), np.sin(t)):
                out.append((x0, slope * c, y0, slope * s))
    return np.array(out)

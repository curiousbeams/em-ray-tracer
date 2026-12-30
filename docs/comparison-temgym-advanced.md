# Comparison with TEMGYM Advanced

The same rays traced through the same field with em-ray-tracer (commit `d0a4fae`, which gives the same rays as `4f19789`, where the comparison was first run; the [tests](#reproduce) keep checking later versions) and [TEMGYM Advanced](https://github.com/AMCLab/TEMGYMAdvanced) (commit `7977e7b`; Landers et al., [Ultramicroscopy 250 (2023) 113738](https://doi.org/10.1016/j.ultramic.2023.113738)). No theory is involved: the two tracers are compared only with each other.

**Result:** with both converged, the largest differences over 48 rays are:

| System | Position | Slope |
|---|---|---|
| Two misaligned coils, as a 3D map | 8·10⁻¹³ m | 3·10⁻¹¹ |
| Shifted round lens and multipole, expanded from their axes | 2·10⁻¹² m | 3·10⁻¹¹ |
| The same, with the round lens tilted by 11 mrad | 3·10⁻⁷ m | 3·10⁻⁶ |
| The same, with TEMGYM Advanced given em-ray-tracer's frame for the tilt | 3·10⁻¹² m | 3·10⁻¹¹ |

The difference with the tilt is em-ray-tracer's small-angle treatment of it, see [below](#a-tilted-lens).

## Two misaligned coils

### System

Two overlapping current loops, shifted and tilted against each other and with opposite currents. They have no common axis, so there is no paraxial or aberration theory to compare with.

| Loop | Radius | Centre (x, y, z) | Tilt about x, y | Field at its centre |
|---|---|---|---|---|
| 1 | 8 mm | 0.3, −0.2, 0 mm | 80, 0 mrad | 60 mT |
| 2 | 7 mm | −0.2, 0.4, 12 mm | −30, 80 mrad | −50 mT |

- Beam: 10 kV, relativistic. The rays start at z = −40 mm and are compared at z = 30 mm.
- Rays: 24 from each of two points, (0, 0) and (0.2, −0.1) mm, at slopes of 5, 10 and 20 mrad.
- What the field does: it deflects the beam by about 3.4 mm, to slopes of up to 0.17, and focuses it to a spot about 0.05 mm wide.

#### Direct field and 3D map

The field is defined once, by a formula in `tests/temgym_advanced/coil_pair.py`: each loop is divided into 128 short current elements, and their Biot–Savart contributions are summed. For these smooth loops the sum is exact for practical purposes near the rays. The tracers can get the field from it in two ways:

- **Direct field:** at every step the solver evaluates the formula at the exact position of each ray. There is no grid and no interpolation.
- **3D map:** the formula is evaluated once, on a regular grid, and a B-spline is fitted through those values. During the trace the solver only sees the spline. This is how em-ray-tracer handles a field from a simulation or a measurement, for which there is no formula.

TEMGYM Advanced always uses the direct field here. em-ray-tracer uses the 3D map, except in the timing below, which has both. em-ray-tracer has no ready-made lens for a field given as a formula in x, y and z (it is on the [roadmap](roadmap.md)), so `tests/temgym_advanced/coil_pair_timing.py` adds the direct field as a small subclass of `Field3D`, passed to `FieldLens`. TEMGYM Advanced also has a sampled 3D field, but only its Euler tracer uses it, and it interpolates trilinearly, which is far less accurate than a B-spline on the same grid.

| | em-ray-tracer | TEMGYM Advanced |
|---|---|---|
| Field | `FieldLens`: 3D map on a grid, degree-7 B-spline | direct field |
| Ray equation | `ODESolver.nonparaxial` | `complete_model` |
| Integrator | RK4, fixed step | `odedopri`, adaptive Dormand–Prince 5(4) |

### Convergence

The numbers are the largest distance between final positions over all rays.

em-ray-tracer, against its own finest run (0.25 mm grid, 0.05 mm step) and against TEMGYM Advanced:

| Grid | Step | From own finest | From TEMGYM Advanced |
|---|---|---|---|
| 0.75 mm | 0.1 mm | 1.7·10⁻⁹ m | 1.7·10⁻⁹ m |
| 0.5 mm | 0.1 mm | 1.1·10⁻¹⁰ m | 1.1·10⁻¹⁰ m |
| 0.375 mm | 0.1 mm | 1.4·10⁻¹¹ m | 1.4·10⁻¹¹ m |
| 0.25 mm | 0.4 mm | 1.5·10⁻⁹ m | 1.5·10⁻⁹ m |
| 0.25 mm | 0.2 mm | 9.1·10⁻¹¹ m | 9.1·10⁻¹¹ m |
| 0.25 mm | 0.1 mm | 5.4·10⁻¹² m | 5.7·10⁻¹² m |
| 0.25 mm | 0.05 mm | – | 8.0·10⁻¹³ m |

Halving the step divides the difference by about 16, as RK4 should.

TEMGYM Advanced, against its own run at a tolerance of 10⁻¹²:

| Tolerance | From own finest |
|---|---|
| 10⁻⁶ | 1.8·10⁻¹¹ m |
| 10⁻⁸ | 8.4·10⁻¹⁴ m |
| 10⁻¹⁰ | 8.2·10⁻¹⁶ m |

Its second tracer, the parallel `euler_dz_simultaneous_rays`, is first order. It approaches the same rays as its step shrinks: 6.1, 3.1, 1.5 and 0.76 µm away at 5, 10, 20 and 40 thousand steps.

### Time and work

All 48 rays, float64, no gradients, one thread, on an Apple M4 Pro. "Error" is the largest distance from TEMGYM Advanced's rays at a tolerance of 10⁻¹². "Evaluations" counts the evaluations of the ray equation, and so of the field, per ray, including those of rejected steps.

em-ray-tracer is timed with both the [direct field and the 3D map](#direct-field-and-3d-map), TEMGYM Advanced with the direct field. The two em-ray-tracer columns differ only in where the field comes from, so their difference is the cost of the map.

| Error | em-ray-tracer: steps, evaluations | Time, direct field | Time, 3D map | TEMGYM: tolerance, steps accepted + rejected, evaluations | Time (TEMGYM) |
|---|---|---|---|---|---|
| 6·10⁻⁸ / 2·10⁻⁸ m | 70, 280 | 0.034 s | 0.30 s | 10⁻⁴, 27 + 8, 246 | 0.085 s |
| 4·10⁻⁹ / 1·10⁻⁹ m | 140, 560 | 0.067 s | 0.60 s | 10⁻⁵, 45 + 9, 375 | 0.13 s |
| 9·10⁻¹¹ / 5·10⁻¹¹ m | 350, 1400 | 0.17 s | 1.5 s | 10⁻⁶, 77 + 7, 589 | 0.20 s |
| 6·10⁻¹² / 5·10⁻¹² m | 700, 2800 | 0.35 s | 3.2 s | 10⁻⁷, 135 + 6, 981 | 0.34 s |
| 4·10⁻¹³ / 2·10⁻¹³ m | 1400, 5600 | 0.69 s | 5.9 s | 10⁻⁸, 239 + 3, 1695 | 0.59 s |

The rows pair the nearest errors (em-ray-tracer with the direct field / TEMGYM). The errors with the map are the same down to 6·10⁻¹² m and stop at 8·10⁻¹³ m. em-ray-tracer's default step of 0.1 mm is the fourth row.

- **With the same field source the two take about equally long.** em-ray-tracer is faster at low accuracy and TEMGYM at high accuracy: 2.5 times faster at the lowest here, 1.2 times slower at the highest.
- **The 3D map is what costs time in em-ray-tracer:** 9 times the direct sum (12 to 15 times on the Ryzen 7 7730U laptop on which the comparison was first timed). Every evaluation gathers 512 spline coefficients for each of seven channels, of which E and the potential are zero here. At 350 steps a spline of order 5 takes 1.1 s and one of order 3 takes 0.77 s, the latter with four times the error.
- **Batching:** em-ray-tracer advances all rays together, TEMGYM's adaptive integrator one ray at a time from Python. An evaluation costs em-ray-tracer 2.5 µs per ray with 48 rays and 1.2 µs with 960; it costs TEMGYM 7 µs, of which the field is 2.2 µs. Compiling TEMGYM's loop would change its times, not its evaluations.
- **Threads:** four instead of one change nothing for the direct field and save 27 % with the map, at this number of rays.
- **Not in the times:** the spline fit (0.02 s, once per map) and the compilation of TEMGYM's field by numba.
- TEMGYM's parallel Euler tracer takes 1.1 s on four threads for 40 000 steps and an error of 0.8 µm, so it does not reach these accuracies.

### Adaptive Dormand–Prince against fixed-step RK4

TEMGYM's `odedopri` estimates the error of each step from an embedded fourth-order result and sets the step from it. em-ray-tracer's RK4 takes equal steps of `dz`. Two things differ, the order (5 against 4) and the adaptivity. Running `odedopri` with a tolerance so loose that every step is accepted, and a step limit, makes its steps equal, which separates them:

| Evaluations | RK4, fixed | Dormand–Prince, fixed | Dormand–Prince, adaptive |
|---|---|---|---|
| ~270 | 6·10⁻⁸ m (280) | 8·10⁻⁹ m (280) | 2·10⁻⁸ m (246) |
| ~570 | 4·10⁻⁹ m (560) | 1·10⁻¹⁰ m (560) | 5·10⁻¹¹ m (589) |
| ~1050 | – | 4·10⁻¹² m (1120) | 5·10⁻¹² m (981) |
| ~2000 | – | 1·10⁻¹³ m (2240) | 2·10⁻¹³ m (1695) |

- **The gain comes from the order, not from the adaptivity.** For the same error, adaptive Dormand–Prince needs 2 to 3 times fewer evaluations than RK4, and more so the higher the accuracy. At equal steps it does just as well here.
- **Why adaptivity adds little here:** the field fills most of the path and is smooth. At a tolerance of 10⁻⁶ the steps still range up to 8.6 mm, but the rejected steps cost about what the long ones save. A narrow field in a long path should favour adaptive steps more; that was not tested. For separate lenses em-ray-tracer already crosses the field-free gaps in one exact drift.
- **Accuracy control:** a tolerance sets the step without a convergence check, while `dz` has to be checked by halving it. The tolerance is not the error of the result, though. `odedopri` applies one absolute number to the error per metre of positions and slopes alike; here the final error is 10⁻⁴ to 10⁻⁵ times that number in metres.
- **Batches and gradients:** equal steps let all rays advance together and give the same computation for every trace, which keeps the result a smooth function of the lens parameters. Adaptive steps differ per ray, and accepting or rejecting a step makes the result jump by about the tolerance when a parameter changes.
- `odedopri` evaluates the seventh stage again as the first of the next step. Reusing it would save about one evaluation in seven.

A fixed-step fifth-order method would therefore give em-ray-tracer most of the gain here without giving up batches or smooth gradients. This rests on one system.

## A shifted round lens and a multipole

### System

Here each tracer builds the off-axis field itself, from the axial profiles in `tests/temgym_advanced/misaligned_lenses.py`. All profiles are exp(−(z/a)²) with a = 4 mm, all fields magnetic. The two axes are 0.56 mm apart.

| Element | z | Shift (x, y) | Strength |
|---|---|---|---|
| Round lens | 0 mm | 0.2, −0.15 mm | B₀ = 60 mT |
| Multipole: dipole, quadrupole and hexapole | 55 mm | −0.3, 0.1 mm | a₁ = 1 mT, a₂ = 0.3 T/m, a₃ = 60 T/m² |

The beam is 10 kV, from z = −30 to 85 mm, with the same 48 starting positions and slopes as above. em-ray-tracer uses `RoundFieldLens` and `MultipoleFieldLens` without end taper, since the profiles vanish by themselves. TEMGYM Advanced uses its `RoundLensFieldCart` and the harmonics of its `MagPotentialCart`. Its `QuadrupoleFieldCart` was not used: it starts the transverse series one term late, which leaves out the main quadrupole field.

### Convergence

em-ray-tracer:

| Expansion order | Step | From own finest | From TEMGYM Advanced |
|---|---|---|---|
| 3 | 0.05 mm | 5.9·10⁻⁷ m | 5.9·10⁻⁷ m |
| 5 | 0.05 mm | 4.4·10⁻⁹ m | 4.4·10⁻⁹ m |
| 7 | 0.05 mm | 2.7·10⁻¹¹ m | 2.5·10⁻¹¹ m |
| 9 | 0.4 mm | 1.0·10⁻⁸ m | 1.0·10⁻⁸ m |
| 9 | 0.2 mm | 6.4·10⁻¹⁰ m | 6.4·10⁻¹⁰ m |
| 9 | 0.1 mm | 3.8·10⁻¹¹ m | 4.0·10⁻¹¹ m |
| 9 | 0.05 mm | – | 2.5·10⁻¹² m |

TEMGYM Advanced with 1, 2 and 3 correction terms is 6.0·10⁻⁷, 4.4·10⁻⁹ and 2.7·10⁻¹¹ m from its run with 4. Loosening its tolerance from 10⁻⁹ to 10⁻⁷ moves the rays by 1.8·10⁻¹² m.

### A tilted lens

Tilting the round lens by slopes of (10, −5) mrad moves the rays by up to 0.57 mm. The tracers then differ by up to 2.6·10⁻⁷ m, 0.05 % of that.

The cause is known. em-ray-tracer integrates in a sheared frame, x − t (z − z₀), and neglects the change of the axial coordinate, of order t·x (`EquationsOfMotion.misalign`). In TEMGYM Advanced the field was rotated exactly. With em-ray-tracer's sheared frame put into TEMGYM Advanced, the two agree to 2.6·10⁻¹² m again: there the round lens is traced in that frame up to the gap between the two elements, and the multipole after it, in the laboratory. The error is 8.1·10⁻⁸ m at half the tilt and 3.7·10⁻⁸ m at a quarter. Halving the tilt thus divides it by 3.2 and halving it again by 2.2: at 11 mrad a part quadratic in the tilt dominates, and only at smaller tilts does the error fall in proportion to the tilt.

## Limits

### How independent the two are

- They share no code. Field interpolation and integrators differ.
- Both integrate the Lorentz equation in slopes, with z as the variable. An error in that form itself would not show.
- They were given the same constants and relativistic potential, and for the coils the same field function. An error in any of those would not show either.
- For the lenses both use the series that Laplace's equation gives from the axial profile, in separate code: em-ray-tracer by recurrences on tabulated derivatives, TEMGYM Advanced symbolically.
- `complete_model` works in a frame that rotates with an axial field. That field was set to zero, which leaves the laboratory frame.
- `euler_dz_simultaneous_rays` was given its coupling constant with a minus sign, because TEMGYM Advanced traces towards −z.

### Not covered

- Electric fields and energy deviation.
- Skew multipoles, tilted multipoles, and harmonics above the hexapole. For m ≥ 6, TEMGYM Advanced's `MagPotentialCart` would need a fix first: it writes (2ᵏ)! for the (2k)! of the binomial coefficients in rᵐ cos mθ, which differ from k = 3 on.
- The end taper of field lenses, and overlapping field components.
- The aberration fit.

### Reproduce

TEMGYM Advanced is a set of scripts under GPL-3.0. It is not copied here and runs in its own environment, from a clone:

```bash
git clone https://github.com/AMCLab/TEMGYMAdvanced.git
```

```bash
uv run --no-project --with numpy,scipy,sympy,numba,tqdm,daceypy python tests/temgym_advanced/temgym_advanced_rays.py TEMGYMAdvanced coils
```

`lenses` in place of `coils` runs the second system, with the tilts. `time` prints the times and evaluations, and `fixed` the errors with equal steps. TEMGYM's rays are stored in `tests/temgym_advanced/*_temgym_advanced.csv`, next to the systems and the scripts. On another CPU they come out the same but for rounding, at most 2·10⁻¹⁷ m in position and 2·10⁻¹⁵ in slope.

em-ray-tracer's convergence, its distance from TEMGYM's rays and the summary at the top (half a minute):

```bash
uv run python -m tests.temgym_advanced.convergence
```

The times of em-ray-tracer (half a minute):

```bash
uv run python tests/temgym_advanced/coil_pair_timing.py
```

This compares em-ray-tracer with TEMGYM's rays for every system, and runs with the rest of the test suite:

```bash
uv run pytest -n 0 tests/temgym_advanced
```

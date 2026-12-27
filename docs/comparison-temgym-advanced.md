# Comparison with TEMGYM Advanced

The same rays traced through the same field with em-ray-tracer (commit `4f19789`) and [TEMGYM Advanced](https://github.com/AMCLab/TEMGYMAdvanced) (commit `7977e7b`; Landers et al., [Ultramicroscopy 250 (2023) 113738](https://doi.org/10.1016/j.ultramic.2023.113738)). No theory is involved: the two tracers are compared only with each other.

**Result:** with both converged, the final positions of all 48 rays agree to 8·10⁻¹³ m and the slopes to 3·10⁻¹¹.

## System

Two overlapping current loops, shifted and tilted against each other and with opposite currents. They have no common axis, so there is no paraxial or aberration theory to compare with.

| Loop | Radius | Centre (x, y, z) | Tilt about x, y | Field at its centre |
|---|---|---|---|---|
| 1 | 8 mm | 0.3, −0.2, 0 mm | 80, 0 mrad | 60 mT |
| 2 | 7 mm | −0.2, 0.4, 12 mm | −30, 80 mrad | −50 mT |

- Beam: 10 kV, relativistic. The rays start at z = −40 mm and are compared at z = 30 mm.
- Rays: 24 from each of two points, (0, 0) and (0.2, −0.1) mm, at slopes of 5, 10 and 20 mrad.
- What the field does: it deflects the beam by about 3.4 mm, to slopes of up to 0.17, and focuses it to a spot about 0.05 mm wide.

The field is defined once, as a Biot–Savart sum, in `tests/test_utilities/coil_pair.py`.

| | em-ray-tracer | TEMGYM Advanced |
|---|---|---|
| Field | `FieldLens`: 3D map on a grid, degree-7 B-spline | evaluated directly at every point |
| Ray equation | `ODESolver.nonparaxial` | `complete_model` |
| Integrator | RK4, fixed step | `odedopri`, adaptive Dormand–Prince 5(4) |

## Convergence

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

## How independent the two are

- They share no code. Field interpolation and integrators differ.
- Both integrate the Lorentz equation in slopes, with z as the variable. An error in that form itself would not show.
- They were given the same field function, constants and relativistic potential. An error in any of those would not show either.
- `complete_model` works in a frame that rotates with an axial field. That field was set to zero, which leaves the laboratory frame.
- `euler_dz_simultaneous_rays` was given its coupling constant with a minus sign, because TEMGYM Advanced traces towards −z.

## Not covered

- The off-axis expansions of round and multipole field lenses: this system uses a 3D map.
- Electric fields, energy deviation, and the shift and tilt of components (the misalignment here is in the map).
- The aberration fit.

## Reproduce

TEMGYM Advanced is a set of scripts under GPL-3.0. It is not copied here and runs in its own environment, from a clone:

```bash
git clone https://github.com/AMCLab/TEMGYMAdvanced.git
```

```bash
uv run --no-project --with numpy,scipy,sympy,numba,tqdm,daceypy python examples/other-examples/temgym_advanced_rays.py TEMGYMAdvanced rays.csv
```

Its rays are stored in `tests/test_utilities/coil_pair_temgym_advanced.csv`. This compares em-ray-tracer with them, on a 0.5 mm grid and a 0.2 mm step:

```bash
uv run pytest -n 0 tests/test_temgym_advanced.py
```

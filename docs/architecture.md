# Architecture

This page describes how the package is built and the conventions it keeps. [contributing.md](contributing.md) has the practical side: setup, tests, and how to add a component, field, solver or objective.

The same structure serves thin-lens matrices, analytic and sampled field lenses, multipoles and sampled 3D field maps. The code is split into three parts that can each be swapped without touching the others:

| Part | Question it answers | Where |
|---|---|---|
| **Forward model** | What does the electron pass through? | `components/`, `fields/`, `system.py` |
| **Solver** | How is a ray moved through it, and how accurately? | `solvers/` |
| **Analysis** | Which aberration coefficients describe the result? | `aberrations/` |

Supporting pieces sit alongside them: `rays.py` (the ray bundle), `optimize/` (optimizers and objectives), `spot.py` (RMS and FW50 spot sizes) and `coulomb.py` (a separate time-domain simulation of electron-electron interactions in a field-free segment). `RayTracer` (`tracer.py`) ties everything together:

```python
from em_ray_tracer import (
    AberrationBasis,
    Aperture,
    Magnification,
    OpticalSystem,
    Plane,
    Rays,
    RayTracer,
    SolverParams,
    ThinLens,
)

system = OpticalSystem.from_components(
    ThinLens.from_focal_length(2.0, z=3.0, name="L1"),
    Aperture(radius=5e-2, z=4.0),
    Plane(z=9.0, name="detector"),
)
rays = Rays.from_cone(semiangle=10e-3, n_azimuthal=16, n_shells=3)
tracer = RayTracer.from_models(system, rays, solver=SolverParams.TransferMatrix(order=1))

trace = tracer.trace(record=True)  # Trace: initial/final rays, planes, map, trajectory
coefs = tracer.fit_aberrations(AberrationBasis.axial(order=3), plane="detector")

system["L1"].learn("power")  # opt a parameter in to optimization
tracer.optimize(Magnification(target=-2.0), num_iters=10)
```

Everything is torch (float64 unless you choose float32, see [Units and numerics](#units-and-numerics)), so any number you compute can be a loss.

## Design rules

- **One class per swappable thing.** Examples: `ThinLens` vs `RoundFieldLens`, `TransferMatrixSolver` vs `ODESolver`, `AberrationBasis.axial` vs `.round_lens`.
- **Classmethods for alternative entry points; a plain `__init__` for the canonical one.** `ThinLens(power=...)` is canonical, and `ThinLens.from_focal_length(f)` converts from the familiar form. Likewise `DoubleDeflector(tilt, pivot=..., beam_shift=...)` is canonical because tilt and shift are what you optimize, and `DoubleDeflector.from_excitations(a1, a2, ...)` converts from coil excitations. The stored parameters are the ones you want to control, so that constraints are exact: a pure pivot is `learn("tilt")` with `beam_shift` frozen.
- **Dataclasses for configuration.** `SolverParams`, `IntegratorParams`, `OptimizerParams` and `SchedulerParams` are namespaces of `@dataclass`es with a `_name` and a `parse_dict`. A config can therefore be a dataclass or a plain dict (e.g. from YAML):
  ```python
  SolverParams.parse_dict({"name": "paraxial", "integrator": {"name": "rk4", "dz": 1e-6}})
  ```
- **Parameters are `nn.Parameter`s that start frozen.** `component.learn("power", "z")` opts them in. The system owns the optimizer through `OptimizerMixin`, which also supports the LBFGS closure.

## The ray state

`Rays.state` is `(..., N, 5)`: `[x, x', y, y', delta]`.
- Slopes are dx/dz, not angles.
- `delta = (E - E0)/E0` is the fractional energy deviation from `Rays.voltage`.
- Rays are never removed. Apertures clear `Rays.alive`, so every tensor keeps its shape and the whole bundle moves as one batched operation.
- `Rays.weight` is each ray's share of the current. Spot sizes, `Trace.transmission` (probe current / source current) and aberration fits are all weighted by it. For current to be meaningful the rays must sample the beam uniformly: `Rays.from_disk` does, and `Rays.from_cone` (shells, for visualization and fits) does not.

There is one Cartesian code path; a 2D (meridional) diagram is just `y = y' = 0` (`Rays.from_fan`).

First-order maps are **6×6 homogeneous matrices** acting on `[x, x', y, y', delta, 1]`. This is TEMGYM's 5×5 `[x, x', y, y', 1]` convention plus an energy row and column. The constant 1 is what lets these live in the last column of the matrix:
- deflectors
- misaligned elements
- beam shift and tilt

A 4×4 matrix cannot represent them because they do not depend on the ray.

With the 1 in place:
- **Composition is plain matrix multiplication.** rayTEM keeps `(M, a)` pairs instead and has to compose them as `(M2 M1, M2 a1 + a2)`.
- **Misalignment is conjugation.** A lens shifted by `s` is `T(s) M T(-s)`, which equals the centered lens plus a deflection `P s` (tested). The ODE solvers use the same frame for field components: they evaluate the equations at x − s − t(z − z_c), x′ − t, so a shifted or tilted field lens traces alike under every solver (exactly for the paraxial equations, to first order in the tilt for the non-paraxial ones).
- **Deflector dispersion is first order.** It is the entry `M[x', delta]`: −γ/(1+γ)·α for a magnetic deflector, −(γ²+1)/(γ(γ+1))·α for an electrostatic one.
- **Round-lens chromatic aberration (x·delta, x'·delta) is second order.** It belongs in the second-order map.

### The first-order maps

Every map acts on the column vector $r = (x,\ x',\ y,\ y',\ \delta,\ 1)^T$, so rows are outputs and columns are inputs in that order. Each map has the block form

$$
M = \begin{pmatrix} A & b \\ 0 & 1 \end{pmatrix},
\qquad
M_2 M_1 = \begin{pmatrix} A_2 A_1 & A_2 b_1 + b_2 \\ 0 & 1 \end{pmatrix},
$$

where $A$ is the $5\times5$ linear part and $b$ the constant kick (`TransferMap.linear`, `TransferMap.offset`). In every map below the $\delta$ row is $(0,0,0,0,1,0)$, because no element here changes the beam energy.

**Drift** over a length $L$ (`drift_map`). It is exact at every order, because a straight line is linear in slopes:

$$
D(L) = \begin{pmatrix}
1 & L & 0 & 0 & 0 & 0 \\
0 & 1 & 0 & 0 & 0 & 0 \\
0 & 0 & 1 & L & 0 & 0 \\
0 & 0 & 0 & 1 & 0 & 0 \\
0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 1
\end{pmatrix}
$$

**Rotation** about the axis by $\theta$ (`rotation_map`), with $c = \cos\theta$, $s = \sin\theta$:

$$
R(\theta) = \begin{pmatrix}
c & 0 & -s & 0 & 0 & 0 \\
0 & c & 0 & -s & 0 & 0 \\
s & 0 & c & 0 & 0 & 0 \\
0 & s & 0 & c & 0 & 0 \\
0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 1
\end{pmatrix}
$$

**Thin lens** of power $P = 1/f$ (`thin_lens_map`):

$$
L(P) = \begin{pmatrix}
1 & 0 & 0 & 0 & 0 & 0 \\
-P & 1 & 0 & 0 & 0 & 0 \\
0 & 0 & 1 & 0 & 0 & 0 \\
0 & 0 & -P & 1 & 0 & 0 \\
0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 1
\end{pmatrix}
$$

A magnetic lens adds its image rotation (the Larmor angle $\theta$; $0$ for an electrostatic lens), applied after the focusing:

$$
R(\theta)\,L(P) = \begin{pmatrix}
c & 0 & -s & 0 & 0 & 0 \\
-Pc & c & Ps & -s & 0 & 0 \\
s & 0 & c & 0 & 0 & 0 \\
-Ps & s & -Pc & c & 0 & 0 \\
0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 1
\end{pmatrix}
$$

**Thin quadrupole** of power $P$, focusing along the azimuth $\psi$ (`quadrupole_map`). It is built as $R(\psi)\,Q\,R(-\psi)$, with $C = \cos 2\psi$ and $S = \sin 2\psi$:

$$
\begin{pmatrix}
1 & 0 & 0 & 0 & 0 & 0 \\
-PC & 1 & -PS & 0 & 0 & 0 \\
0 & 0 & 1 & 0 & 0 & 0 \\
-PS & 0 & PC & 1 & 0 & 0 \\
0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 1
\end{pmatrix}
$$

**Deflector** $(\alpha_x, \alpha_y)$ with dispersion $k = \mathrm{d}\ln\alpha / \mathrm{d}\delta$ (`deflection_map`). For a magnetic deflector $k = -\gamma/(1+\gamma)$; for an electrostatic one $k = -(\gamma^2+1)/(\gamma(\gamma+1))$. Both are negative: a faster electron is deflected less.

$$
K(\alpha_x, \alpha_y) = \begin{pmatrix}
1 & 0 & 0 & 0 & 0 & 0 \\
0 & 1 & 0 & 0 & k\alpha_x & \alpha_x \\
0 & 0 & 1 & 0 & 0 & 0 \\
0 & 0 & 0 & 1 & k\alpha_y & \alpha_y \\
0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 1
\end{pmatrix}
$$

A **double deflector** is $K_2\, D(z_2 - z_1)\, K_1$.

**Translation** (`translation_map`), used for misalignment:

$$
T(d_x, d_y, d_{x'}, d_{y'}) = \begin{pmatrix}
1 & 0 & 0 & 0 & 0 & d_x \\
0 & 1 & 0 & 0 & 0 & d_{x'} \\
0 & 0 & 1 & 0 & 0 & d_y \\
0 & 0 & 0 & 1 & 0 & d_{y'} \\
0 & 0 & 0 & 0 & 1 & 0 \\
0 & 0 & 0 & 0 & 0 & 1
\end{pmatrix}
$$

**Misaligned element.** An element shifted by $s$ and tilted by $t$ acts in its own frame. For a thin element this is (`ComponentBase.transfer_map`)

$$
M_\text{lab} = T(s, t)\; M_\text{local}\; T(-s, -t).
$$

For a thin lens shifted by $s_x$, this gives $x' \to x' - P(x - s_x)$: the centered lens plus a deflection $P s_x$.

Higher orders follow the TRANSPORT convention. They are stored in `TransferMap.higher` as tensors T[i,j,k], U[i,j,k,l], … acting on the 5-vector (not the homogeneous one), so nothing is counted twice. `TransferMap.apply` already evaluates them. Truncated *composition* is not written yet, which is why the solver applies element maps one after another instead of multiplying out a single system map.

## Forward model

`OpticalSystem` is an ordered set of components. **Drifts are not components**: they are the gaps between positions, so a lens position is a parameter like any other and moving a lens is differentiable.

Solvers never touch components directly. They walk `system.segments(z_start, z_end)`, a list of:

- `Gap(z0, z1)`: field-free space, which every solver treats as a drift. This is exact at every order, because a straight line is linear in slope coordinates.
- `Element(component)`: a thin element (`z_start == z_end`), including each thin action of an extended component such as the two kicks of a `DoubleDeflector`.
- `FieldSpan(z0, z1, components)`: a stretch covered by one or more round field lenses, whose axial profiles superpose.
- `FieldPiece(z0, z1, component)`: a stretch of one multipole or 3D field. These fields are expanded on their own, so nothing else may overlap them.

The segments come from a sweep over breakpoints: every field's start and end, every thin element, and the ends of the span. So thin components (planes, apertures, deflectors) can sit inside any field, and a trace can start or stop inside one; the field is then crossed in pieces.

A component implements `local_transfer_map(order, voltage)`, its map in its own aligned frame. The base class adds misalignment. Elements that are not polynomial maps override `apply(rays)`:
- **Aperture:** a mask; its map is the identity. With `edge_width > 0` the edge is soft: rays in the band `radius ± edge_width/2` keep a smoothstep fraction of their weight. That makes current and weighted spot sizes differentiable in `radius`, so the aperture can be optimized, e.g. the smallest spot subject to a minimum current (`SpotSize` + `Transmission(target, at_least=True)`; see `examples/other-examples/optimize_lenses.py`). The gradient comes only from rays inside the band, so it should hold several of them. Use a hard edge for plain simulation.
- **Biprism:** a kick depending on sign(x); it has no map, so a system containing one has `trace.transfer_map = None`.

## Solvers

`SolverBase.trace` owns the loop over segments and records `Plane`s, the composed map, and optionally the trajectory. A solver only decides how to cross each kind of segment:

| Segment | `TransferMatrixSolver(order)` | `ODESolver(equations, integrator)` |
|---|---|---|
| `Element` | its map | its map, or `apply` |
| `FieldSpan` | the span's map, from principal rays (`span_transfer_map`) | integrate the equations of the summed profiles |
| `FieldPiece` | the piece's map, from principal rays (`field_transfer_map`) | integrate the non-paraxial equations of the field |

So a system of thin elements traces identically under both solvers, and so do field lenses, to the accuracy of the maps (both tested). Multipole and 3D fields need the non-paraxial equations: the paraxial `ODESolver` refuses them.

The maps of field segments are traced internally with RK4, whichever integrator the solver has, and two choices make them independent of the lens size:
- the step is the default `dz` or less, so that at least `MAP_MIN_STEPS` (1000) steps cross the shortest field (`map_integrator`). `OpticalSystem.gaussian_image` uses the same integrator and step;
- non-paraxial maps are the linear part of a trace of principal rays of height and slope `r_interest`. Its default is 1 µm, smaller in proportion for fields shorter than 1 cm (`default_r_interest`), so that the rays sample the same fraction of a small lens's bore as of a large one. The linearization error goes as `r_interest`²; pass a smaller value for maps that must compose exactly.

### Integrators

`ODESolver` integrates with RK4 unless told otherwise. The fifth-order Dormand–Prince method takes equal steps, as RK4 does, or adaptive ones:

```python
IntegratorParams.RK4(dz=1e-4)                                # the default
IntegratorParams.DormandPrince45(dz=1e-4)                    # equal steps
IntegratorParams.DormandPrince45(adaptive=True, rtol=1e-10)  # steps set by an error estimate
```

The docstring of `IntegratorParams` says which one suits which case, compiled RK4 included.

- **Equal steps** are for optimization: the steps don't depend on the strength of a field, so the result is a smooth function of it. Choose `dz` small against the shortest length over which the field changes, and check by halving it: the error should fall about 16× with RK4 and 32× with Dormand–Prince.
- **Adaptive steps** are for reaching an accuracy without that check, or for a narrow field in a long span. Where a field filled most of the path they gained little over equal steps of the same method ([comparison-temgym-advanced.md](comparison-temgym-advanced.md)), and the result can jump by about the tolerance when a parameter changes.

With adaptive steps:
- **Tolerances.** `rtol` is relative to each ray's own largest distance from the axis so far in the field segment, for its position, and to its own largest slope, for its slope. `atol` is added to both, in m and as a slope. They bound the error of one step, not the error at the end; lower `rtol` to see what is left. An `rtol` below 100 times the machine epsilon is raised to that (1.2e-5 in float32).
- **Step limits.** `dz` is only the first step tried in each field segment. `dz_max` is the longest one allowed, by default 1/50 of the extent of the shortest field in the segment. The error estimate can miss a field that falls between the points where a step evaluates it, so set `dz_max` yourself for a field much narrower than that.
- **One step for the whole bundle**, set by the ray with the largest error. Rays that an aperture stopped don't count, so their own error can be larger. A recorded trajectory has one snapshot per accepted step, so they are unevenly spaced.
- **Rays that diverge.** No step is shorter than 1e-8 of the field segment, or than z can resolve (10 times the machine epsilon times |z|). That step is taken even if it misses the tolerances, because at a jump in the field, such as a hard edge, no step may be short enough. A ray diverges or turns back if its error in it is above 1e-3 in slope or in m, plus 1e-3 of its own size, or if 1000 of these steps in a row miss the tolerances. It ends as NaN, and the others go on. One warning per field segment gives the z and the number of rays. Each such ray can cost hundreds of steps, which stay in the graph, so stop far-off rays with an aperture, or set `checkpoint=True`. A loss over the other rays keeps a finite gradient for the strength of the field and for the z of a plane inside it. If a drift follows the field, that drift carries the NaN into the gradient of its own length, so into the z of the lens before it and of the plane behind it. With equal steps and RK4 all of these gradients are NaN.
- **Gradients** flow through the accepted steps. The step sizes are constants without a gradient.

A velocity-Verlet step exists but is not wired into the solver, because it is second order and symplectic only for velocity-independent forces, and both the magnetic force and the electrostatic damping term (φ'/2φ) r' depend on velocity. A Boris pusher for time-domain tracing is planned ([roadmap.md](roadmap.md)). Building a solver with either raises `NotImplementedError`.

### Accuracy of the off-axis field

The non-paraxial equations take the field off the axis from a series in the distance r from it, cut off at `expansion_order`. With `field_tolerance` set, the solver checks that series after each crossing of a lens, at the ray farthest from the axis. The check is off by default, because it takes time and can warn at every step of an optimization. One value holds for all lenses. For a round lens with an exact profile the check works as follows; sampled profiles and multipole lenses differ in the estimated error, as described below.

- **Estimated error.** The first term left out of the longitudinal field and the first one left out of the transverse field, taken together, over the largest field on the axis of the lens (`LaplaceExpansion.first_omitted`). A trace warns if that is above `field_tolerance`, and names the lens, r and z:

  ```python
  ODESolver.nonparaxial(expansion_order=3, field_tolerance=0.01)  # warns above 1%
  ODESolver.nonparaxial(expansion_order=3)  # no estimate
  ```

  - It is an error of the field, not of where the rays land.
  - Round lenses whose fields overlap share one estimate: their errors add with their signs, over the largest peak of any of them.
  - It can be too low or too high. Where the true error is 1%, at order 3, it is within about a factor of 2 for bell-shaped profiles and 3.5 for a flat top with steep edges (`test_field_error.py`).
  - For a Glaser lens at order 3, 1% is reached at r = 0.4a at its centre, a being the half-width.
  - The estimate includes the taper at the ends of a field. The warning says so if the error is largest there.
- **Terms that grow.** The first terms left out measure the error only while the terms of the series get smaller. If at the worst ray they are larger than the last ones kept, the warning says so and gives no percentage:

  ```
  UserWarning: Off-axis field not converging at order 3 (field_tolerance = 1%)
    Lens:      quad
    Worst ray: r = 0.75 mm, z = 5.04 mm
    Cause:     the first terms left out are larger than the last ones kept
    Try:       rays closer to the axis, or a 3D field (a higher expansion_order need not help)
  ```

  - This quadrupole has edges tanh(z/w) with w = 0.1 mm, so at the edges its series converges only within πw/2 = 0.16 mm of the axis. At r = 0.75 mm the first term left out is 3.6, 50 and 800 times the field at orders 1, 3 and 5.
  - It compares terms up to this order, and doesn't know the radius. For a bell 1 / (1 + (z/a)²) at order 3 the terms grow from r = 1.15a on, although the radius is a. For a Gaussian the series converges at any r, but far out its terms first grow.
  - For six round profiles at orders 1, 2, 3 and 5, the terms grew only where the true error was above 1000% of the peak or the series diverged. Where they didn't grow the estimate was at most 131%, and any above 100% is given as "more than 100%".
- **Convergence radius.** Beyond the distance to the nearest singularity of the profile the series diverges, and the estimate means nothing. Where that radius is known (`Field.convergence_radius`), a warning about it replaces the one about the error. It doesn't need `field_tolerance`, so it is always on.
- **Layout.** All these warnings have the same rows, and Python shows them at the line of your script that led to them, not at one in this package (`utilities.utils.warn`):

  ```
  UserWarning: Off-axis field error of about 13% (field_tolerance = 1%)
    Lenses:    RoundFieldLens1, Field lens 1
    Worst ray: r = 0.86 mm, z = 44.7 mm
    Cause:     the expansion stops at order 3
    Try:       rays closer to the axis, a higher expansion_order (if the series converges there), or a 3D field
  ```

  The error is a fraction of the largest field on the axis, or for a multipole lens of its largest field at the distance r. `Then`, after a recommended spline, is the estimate with that spline.

Fields take part in the estimate if they set `Field.estimates_error`: Glaser, Schiske, round ring, analytical and sampled axial fields do, and so do analytical and ring multipoles. A 3D field is not expanded, so there is nothing to check. Except for sampled profiles, the estimate needs up to two more derivatives of the profile than the trace. For `from_axial_analytical` these come from nested autograd and take up to four times as long for each order: with 1000 rays and 400 RK4 steps the check added about 20% (magnetic) and 30% (electrostatic) to the time of a trace at order 3, and 65% and 200% at order 5. For a Glaser lens it added about 1%.

**Sampled profiles.** The spline that the trace puts through the samples has errors of its own, and it can't supply the estimate: its derivatives above its degree (5 by default) are zero. So the solver compares the field that the trace used with that of other splines through the same samples (`SampledAxialField.refits`, `LaplaceExpansion.refit_error`):

```
r, z       distance from the axis and position along it [m]
N          expansion_order
P          largest field on the axis: |B_z| [T], or |dphi/dz| [V/m] if electrostatic
B(r, z)    the field of the trace: the series to order N, from its own spline
R_k(r, z)  the same series with one more term in its longitudinal and in its transverse part, from
           spline k = 0, 1, ..., which has about 1.7 times as many coefficients as spline k - 1

U_k = max |R_(k+1) - R_k| / P     over the ray farthest from the axis at each z
U   = the smallest U_k            the uncertainty of the estimate
E   = max |R_k - B| / P           the estimated error, for the k with the smallest U_k
```

- **Why this k.** A spline with too few coefficients misses the profile, and one with too many follows the noise in the samples. Both change when the number of coefficients grows, so U_k is smallest in between. No noise level is needed, and the noise need not be random: samples taken from a finite-element mesh have kinks at its nodes.
- **For an exact profile**, R_k - B is the first terms left out, and E the estimate above.
- **Warnings.** One if E is above `field_tolerance`, which says whether the spline or the terms left out have the larger part in it. If U is above it but E - U is not, another takes its place, whatever E is: then the samples can't tell. The warning about terms that grow needs terms left out (of spline k) above both U and `field_tolerance`. If E is above 100% otherwise, the warning says "more than" E - U, or 100% if that is lower.
- **How often it is right.** For 1260 sets of samples of known fields (bell-shaped and flat-topped, exact, rounded, noisy and from a mesh, at orders 3 and 5) and a tolerance of 1%, 731 had a true error above 1%. Of these 601 got the first warning, 119 the second, and 11 none; the largest of those 11 errors was 1.84%. Of the 529 with a smaller error, 3 got the first warning and 59 the second.
- **The recommended spline.** A warning that blames the spline of the trace recommends spline k, the one behind the smallest U_k, as `B_kwargs={"order": ..., "n_spans": ...}` (the degree and the number of knot spans). With it in the trace the estimate becomes E' +- U, with E' the first terms left out alone. The smallest change between splines isn't proof of the smallest error, so it is recommended only if E' + U < E - U. For the 575 such warnings in these sets that was so in 480, and the true error was then lower than with the default spline in 478, half of the time by more than 18 times. Without the condition it was higher in 33 of the 575.
- **No spline helps where the samples can't tell.** U doesn't depend on the spline of the trace, so that warning stays whatever its settings are. In 122 of 178 such cases spline k had a larger true error than the default one.
- **Accuracy.** Where U is below 0.3 E, E was mostly 0.6 to 1.1 times a true error of 0.5 to 5%, for bell-shaped and flat-topped profiles from fine, coarse, rounded and noisy samples (`test_field_error.py`).
- **What it can't see** is an error that the samples share. The samples of a field that is linear between mesh nodes a distance h apart are off by h²/12 times its second derivative on average.
- **Cost.** 23% to 30% more time for 1000 rays, 400 RK4 steps and 2001 samples, at orders 3 and 5, without gradients. The other splines are made once per field, in 0.2 s for 2001 samples.

The default spline (degree 5, ten samples per knot span) needs samples closer together than the error of the off-axis series alone would ask for: for a Glaser field sampled every 0.1a it is off by 2.5% of the peak on the axis. The spline that the warning recommends removes that, and so does `B_kwargs={"interpolate": True}`, but only if the samples have no noise: with noise it is far worse.

**Multipole lenses.** Analytical and ring multipoles have the same check and setting (`MultipoleExpansion.first_omitted`). The field of a quadrupole or a higher multipole is zero on the axis, so the error is compared with the field at the distance of the ray:

```
r, theta, z  distance from the axis [m], angle around it, position along it [m]
N            expansion_order
a_m, b_m     normal and skew strength of harmonic m: the coefficients of r^m cos(m theta) and
             r^m sin(m theta) in the scalar potential, in V/m^m or, if magnetic, T/m^(m - 1)
|S_m^(n)|    sqrt((d^n a_m/dz^n)^2 + (d^n b_m/dz^n)^2); |S_m| is that for n = 0
c(m, k)      (-1/4)^k m! / (k! (k + m)!), the constants of the series in r^(m + 2k)
q            for each m, the first k = 0, 1, 2, ... with m + 2k > N + 1

T(r, z) = sum over m of  (m + 2q) |c(m, q)| r^(m + 2q - 1) |S_m^(2q)(z)|
P(r)    = sum over m of  m r^(m - 1) max_z |S_m(z)|
e(r, z) = T(r, z) / P(r)     the estimated error
```

T is the first term left out of the transverse field, and P the largest transverse field of the lens at the distance r. A round part (m = 0) adds the longitudinal terms of a round lens: sqrt(T² + L²) / sqrt(P² + F²), with L its first longitudinal term left out and F the largest |da_0/dz|. For a lens with nothing else, that is the estimate for a round lens.

- **Direction.** The error of harmonic m is largest where cos(m theta - atan2(b_m, a_m)) = ±1, and m / (m + 2q) of that halfway between. So the ray farthest from the axis need not have the largest error, but no ray has more than T at the farthest one, since T grows with r. In traces with rays all around the axis e was 0.99 to 1.13 times the error of the worst ray. For rays that are all halfway between the worst directions it was 1.4 to 2.9 times too high.
- **Several harmonics** add up in T, whatever their directions and signs. That is an upper bound, which was up to 1.4 times the largest sum around the axis.
- **Longitudinal field.** What is left out of it counts for m = 0 only. For m >= 1 it acts on a ray only times the slope of the ray, so it hardly matters, although it can be the larger one: an octupole at order 3 has none of its longitudinal field, 1% of the field at r = 0.06w for a_4 = 1 / (1 + (z/w)²), where the force on rays with slopes up to 0.1 is off by 0.1%.
- **Harmonics above N + 1** have no transverse field in the series at all (q = 0). The warning names them. If the lens has no other harmonic, e is 1 at the peak of its strength at any r > 0.
- **Accuracy.** Where the transverse field is off by 1% at worst on the way through a lens with one harmonic, e was 0.7 to 1.35 times that, for bell-shaped and flat-topped strengths at orders 1 to 5. For a_m = 1 / (1 + (z/w)²) at order 3, 1% is reached at r = 0.36w, 0.48w, 0.22w and 0.26w for m = 1, 2, 3 and 4.
- **Cost.** 9% to 16% more time for 1000 rays and 400 RK4 steps, at orders 3 and 5.

## Aberrations

A basis is a list of terms of the aberration function, `chi = Re[c · norm · omega^a conj(omega)^b w^c conj(w)^d]`:
- `omega = x' + i y'` is the input slope
- `w = x + i y` is the input position

The fit matches ray positions at a plane to `dw = 2 ∂chi/∂conj(omega)` by QR least squares, which is differentiable. Fitting chi rather than free polynomials ties together, for example, the two deviation monomials of B2.

- **Axial terms** use the polar notation C_nm, φ_nm of wave-optics codes, so `coefs.to_polar()` returns `{"C10", "C12", "phi12", ...}` (in meters; check the sign convention of C10 before passing it to a wave-optics code).
- **Off-axial terms** (`round_lens(order=3)`) are the Seidel set, whose imaginary parts are the anisotropic aberrations of magnetic lenses.
- **Every basis includes `shift`**, which absorbs deflections so they do not leak into C10.
- **Chromatic terms.** `chromatic=k` adds each term times δ¹ … δᵏ, named `<term>_d<k>`, fitted from rays with a spread in δ (the fifth state column). `C10_d1` is the chromatic change of focus, from which Cc follows; an uncorrected lens fits a negative one.
- **Uncertainties.** The fit reports a standard error for every coefficient, from the residuals and the design matrix, *given the basis*: a term left out of the basis shows up as a systematic error that the standard errors don't include. `coefs.significance(name)` and `coefs.significant(threshold)` tell real terms from fitting noise, which matters for the parasitic terms of a misaligned system.

**Convention:** the coefficients relate *image-plane positions* to *input slopes and positions*. A drift `dz` past a focus fits as `C10 = dz`. To refer them to image-side slopes (as a probe's Cs is quoted), use `coefs.rescaled(slope_scale=angular_magnification)`.

## Units and numerics

- SI throughout (m, V, T).
- float64 by default: third-order ray aberrations sit ~1e-6 below the paraxial terms.
  - `set_default_dtype(torch.float32)` builds every later parameter, ray and table in float32, which Apple GPUs (MPS) need. Paraxial traces and C30 then agree with float64 to a few parts in 1e4, but fifth-order terms do not survive. Call it before building anything.
  - Tolerances that guard grid lookups and spline edges scale with the dtype's machine epsilon.
- Devices: build on the device you want, or on the CPU and move with `system.to(device)` and `rays.to(device)`.
  - Factories put new tensors on the device of the data they come from; `Rays.from_*` take `device=`.
  - With equal steps the loop reads nothing back from the GPU per step: the integrator passes each stage's index into the precomputed table. RK4 and Dormand–Prince make it in the same way, by one call of `EquationsOfMotion.tabulate` with the z of all their stages, which `RK4_NODES` and `DOPRI45_NODES` place within a step. Adaptive steps make a small table for every step tried, and read the error back after it.
- Speed: an eager RK4 step through a field lens is some sixty small tensor operations, each with a fixed cost (a few microseconds of dispatch on a CPU, a kernel launch on a GPU), so up to a few thousand rays it takes as long for one ray as for all of them.
  - `IntegratorParams.RK4(dz, compile=True)` fuses each step through a round or multipole field lens, and each paraxial step, into one kernel with `torch.compile` (`solvers/compiled.py`). Eager and compiled steps evaluate the same pure functions, and agree to rounding (`test_compile.py`).
  - Through a Glaser lens or a ring field in float64, forward and with the gradient, it is 6 to 11 times faster than eager for 1 to 4096 rays on an M4 Pro CPU and 4 to 5 times faster at 16,000, and about 15 times faster for 1 to 16,000 rays on an A40. On a CPU a loop of a step runs in parallel only from 8192 elements a thread (`compiled.MIN_CHUNK`): below that, waking the threads costs more than they save.
  - Each kind of field compiles once per process for each dtype, device, gradient mode and ray count, in 2 to 10 s, so it pays for many traces, as in an optimization. 3D maps step eagerly, and if compiling fails the solver warns once and steps eagerly. Dormand–Prince steps are not compiled.
- Memory: `checkpoint=True`, on RK4 or Dormand–Prince, keeps the state only every ~√n steps and recomputes the rest during backward (`checkpoint=k`: every k steps). It has no effect without gradients. With them, adaptive steps are found first, without a graph, and the trace is then repeated on them. 3D B-spline maps are evaluated in chunks of rays, since each point gathers (order + 1)³ coefficients per channel.
- Every ray equation uses the relativistic potential `phi_hat = phi (1 + e phi / 2mc²)` (`constants.relativistic_potential`). Leaving it out is about 20% off at 200 kV.
- A 3D map stores E, but the equations of motion also need the potential. `efield_to_potential` (`fields/sampled.py`) fits it to E by least squares, taking the slope at the faces of the box from E, so a map may be cropped where the field is not zero. The steps along each axis may vary: the solve separates into one small eigenproblem per axis.
- LBFGS is the default optimizer. Its tolerances are absolute and tightened for SI-scale losses: a 2 µm error is a loss of 4e-12.

## Current limits

- Only round axial fields superpose. A multipole or 3D field can contain thin components but not another field.
- Higher-order maps can be applied but not composed, and field segments have first-order maps only, so chromatic and geometric aberrations of field lenses appear only under `ODESolver`.
- The tracer works in z, so electrons that turn back (mirrors, guns, particles starting at rest) cannot be traced.
- Nothing checks that equal steps of `dz` resolve the field.

[roadmap.md](roadmap.md) lists these and the rest of the open work.

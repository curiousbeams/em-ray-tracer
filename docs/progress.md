# Progress

A checklist of what is implemented, to tick off as work lands. [architecture.md](architecture.md#what-is-stubbed-in-suggested-order) explains each stub, and [roadmap.md](roadmap.md) the milestones. A stub's test in `tests/test_stubs.py` is marked `xfail(strict=True)`; when it starts passing, delete the marker and tick the box here.

## M1: analytic round lenses and the z-domain ODE

- [x] `GlaserField.derivative` and `SchiskeField.derivative`: the closed-form pole derivative (`tests/test_fields.py`)
- [x] `ParaxialEquations.bind`: the lab-frame paraxial equations, magnetic and electrostatic (`tests/test_stubs.py`, `tests/test_paraxial.py`)
- [x] `RoundFieldLens.local_transfer_map`: the thick-lens matrix from the principal rays (`test_weak_glaser_lens_approaches_thin_lens_power`, `test_thick_lens_matrix_matches_ode_trace`)
- [ ] Second-order maps: `TransferMap.compose` for `higher`, the thin `multipole_map`, and field-lens maps with chromatic aberration
- [x] `LaplaceExpansion.evaluate` and `NonParaxialEquations.bind`: the same Laplace series as the m = 0 case of `MultipoleExpansion`, in a separate class (`test_laplace_expansion_divergence_identity`); fit C30 of a Glaser lens against its closed form
- [x] `SampledAxialField`: B-spline, file format checks (`tests/test_sampled.py`)
- [x] User-friendly arbitrary analytic field compatibility (`AxialAnalytical`, learnable parameters)
- [x] `FieldMap3D`: tensor-product B-spline, potential from E by an FFT Poisson solve (internal checks only)
- [ ] Integrators: `dopri45_step` and `boris_push`
- [ ] `velocity_verlet_step` wired into `ODESolver` (the step function and `IntegratorParams.VelocityVerlet` exist, but the solver raises `NotImplementedError` for anything but RK4)
- [ ] `config()` for field components, so systems with field lenses round-trip

## M2: `MultipoleField`

- [x] On-axis multipole strengths a_ν(z), ν = 0…6, normal and skew, with exact derivatives (any harmonic m is accepted; only m = 2 and 3 are demonstrated)
- [x] Analytic profiles given as callables, electrostatic and magnetic
- [ ] Built-in profiles: Glaser, Gaussian, Enge
- [ ] Tabulated profiles (`from_sampled` multipole field)
- [ ] Learnable profile parameters (`MultipoleAnalytical` stores plain callables, not a `ParameterDict`)
- [ ] Overlap with other field components (multipole components are crossed whole)
- [x] Tests: Round closed forms at ν = 0, divergence- and curl-free fields, a short quadrupole's C12, a hexapole's A2

## M3: aberration analysis

- [x] χ-based formalism with complex coefficients; `axial`, `full` and `round_lens` bases (`round_lens`: orders 1 and 3 only; it adds coma, field astigmatism, field curvature and distortion)
- [x] Image-rotation removal: direct fit, Larmor integral or user-supplied, with the inversion of a real image settled
- [x] Least-RMS plane by grid search with refinement (`Trajectory.least_rms`)
- [ ] Rotational terms in GPT's sense (every column × i): real monomials such as C30 carry no imaginary part
- [x] Residual RMS of the fit, and an error for unconstrained terms
- [x] Standard errors from the QR factors (`AberrationCoefficients.uncertainty`, `significance`, `significant`), with the caveat that a traced residual is systematic (`tests/test_fixes.py`)
- [ ] Further statistics: covariance between terms, t/p-values, adjusted R², condition number
- [x] Energy order on every term: `chromatic=k` on every basis adds `<term>_d1 .. _dk`; `C10_d1` matches the change of focus with voltage (`tests/test_chromatic.py`)
- [ ] Conventions: `referred_to_object()` (`rescaled` exists but needs the magnification passed in by hand), frame rotation, a name map, angle–slope conversion
- [ ] Orders up to 7 validated (the bases are arbitrary-order and orders 5 and 7 are traced, but C50 and higher are not checked against theory)
- [ ] Field decomposition into multipoles

## M4: external fields and full 3D placement

- [x] Loaders: on-axis profiles (csv/txt) and 3D maps (npz/csv)
- [ ] Loaders: on-axis multipole exports and 2D (r, z) maps
- [x] Smooth interpolation: a differentiable B-spline in 1D and N-D, checked against SciPy
- [ ] Variable (non-uniform) 3D grid spacing
- [ ] `Pose`: a full rigid transform for field components
- [x] Overlapping round field components: `OpticalSystem.segments` superposes them into
  `FieldSpan`s, places thin components (and the two kicks of a `DoubleDeflector`) inside
  them, and clips fields to the traced span. A misaligned field component is integrated in its
  own frame by the ODE solvers (`tests/test_misalignment.py`); components superposed in one span
  must share one misalignment (equal shifts, no tilt)
- [ ] Overlap for multipole and 3D components (they must be crossed whole: `segments()` raises if anything overlaps or sits inside them)

## M5: exact tracers

- [x] z-domain tracer: `ODESolver` with fixed-step RK4, paraxial and non-paraxial, with planes at fixed z
- [ ] `ZDomainLorentz` with adaptive DOPRI-45 and exact screens
- [ ] `TimeDomainLorentz` with differentiable screen crossings (`SolverParams.Lorentz` raises `NotImplementedError`)
- [x] Checkpointing for backpropagation: `IntegratorParams.RK4(dz, checkpoint=True | k)` for the z-domain ODE solvers; gradients are bit for bit those without it (`tests/test_devices.py`)
- [x] Energy dependence in the force: a ray with energy deviation δ sees the potential φ + δV in the paraxial and non-paraxial equations (`tests/test_chromatic.py`)
- [x] `gaussian_image` finds an image inside a field (the axial ray's last real crossing), not only past the last component
- [ ] Convergence checks: series radius, step size

## Devices and precision

- [x] `set_default_dtype(torch.float32)`: float32 runs, and with them Apple GPUs (MPS); tests that need float64 tolerances are marked `float64` and skipped in float32
- [x] Build on the CPU and move with `.to(device)`; factories follow their data's device; `Rays.from_*(device=...)`
- [x] No host syncs per RK4 step: the integrator passes each half step's table index
- [x] Chunked evaluation of 3D B-spline maps, so large ray batches fit in GPU memory
- [x] `pytest --device cuda|mps` and `--dtype float32` run the suite elsewhere (`tests/conftest.py`)

## M6: design and calibration

- [x] Objectives: ray target, spot size (RMS or FW50, `em_ray_tracer.spot`), transmission, image plane, magnification, focal length, aberration target
- [x] `ThinLens` with spherical and chromatic aberration (`cs`, `cc`), for quick probe models
- [x] Stochastic Coulomb interactions in a field-free segment, by direct N-body simulation in time (`em_ray_tracer.coulomb`); not coupled to the z-domain tracer
- [x] Optimizers (Adam, AdamW, SGD, LBFGS) and schedulers (plateau, exponential, cosine); analytic-field optimization demonstrated
- [x] A worked design that optimizes strengths directly for a target objective
- [ ] Digital twin: fit excitations and misalignments to measurements
- [ ] Tolerancing: the Jacobian of aberrations with respect to misalignments
- [ ] Trade-offs: Pareto fronts from batched weight sweeps

## M7: external validation

- [x] Glaser closed forms: C30 to ~10⁻⁷ for non-paraxial orders 3 and up
- [x] Rose hexapole corrector against Rose's theory (0.17 % on the C30-cancelling strength, below 0.6 % elsewhere)
- [ ] An einzel-lens benchmark with an externally computed field
- [ ] Shared cases traced in GPT, TEMGYM Advanced and EOD
- [ ] An independent check of a 3D field (the tilted current loop)
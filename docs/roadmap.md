# Roadmap: toward a GPT-class differentiable tracer

[architecture.md](architecture.md) describes how the package is built and shortly states what is next. This page is the long view. It uses the commercial and well established General Particle Tracer (GPT) as the reference point and asks two questions:
- What would it take to trace electrons as completely as GPT does?
- Where can a differentiable torch code do *better*, rather than just reproduce it?

Space charge is out of scope.

**Status labels:**

- **Done**: implemented, and checked against theory or an independent implementation.
- **Done (internal checks only)**: implemented and consistency-tested, but not compared with theory or another code.
- **Partial**: some of the milestone exists; the gap is listed.
- **Open**: not started, or present only as a stub that raises `NotImplementedError`.

The short answer: (*see [progress.md](progress.md) for details on each M...*)
- **M1 (analytic round lenses and the z-domain ODE) is finished and validated.** Paraxial and non-paraxial equations, thick-lens maps and superposed axial fields all work.
- **M2 (multipole fields), most of M3 (aberration analysis) and half of M4 (external fields) exist.** Rose's hexapole corrector with magnetic Glaser lenses runs end to end and reproduces theory to better than 0.6 %.
- **The biggest remaining gap is external validation.** Nothing has been compared with GPT, TEMGYM Advanced or EOD, and 3D fields have only internal checks.
- **Energy dependence is in.** A ray's δ shifts the potential it sees in both ODE solvers, and every basis can carry chromatic terms, so Cc and the chromatic change of any term can be fitted.
- **Next in line:** overlap for multipole and 3D fields, adaptive integration, and convergence checks.
- **Optimization and hardware are where we're already ahead:** exact gradients, LBFGS/Adam, batched torch tensors, gradient checkpointing.

---

## 1. What GPT does

- **Equations of motion.** The full relativistic Lorentz force, dp/dt = q(E + v×B) with p = γmv, integrated in *time* for all particles together. There is no paraxial approximation and no transfer matrix anywhere; screens record where particles cross a fixed z.
- **Integrator.** A 5th-order embedded Runge–Kutta with adaptive steps. The error is controlled separately on positions and on γβ, and one "accuracy" setting chooses the number of significant digits.
- **Geometry.** Every element has its own frame, r_world = M r_element + o, where M is any rotation, built by chaining shifts and roll/pitch/yaw. Fields are computed in the element's frame, rotated back, and summed over all elements.
- **Fields.**
  - Analytic elements: Gaussian axial profiles with off-axis expansions; magnetic multipoles to 7th order with Enge-function fringe fields; solenoids, quadrupoles, sextupoles and so on.
  - 1D on-axis maps, which need high-order derivatives for accurate off-axis fields.
  - 2D (r, z) and 3D maps, with trilinear interpolation.
  - A built-in 3D boundary-element solver.
- **Aberration analysis.** A least-squares fit of the ray deviations, Δw = ∂(ψ + ψ̄)/∂ᾱ with ψ = C δᶜ αʲ ᾱᵏ βˡ β̄ᵐ, up to 7th order. On top of the basic fit it has:
  - "rotational" terms (the same columns × i), which are needed to fit beams that rotate correctly;
  - an energy order on every term (Cc is one of these);
  - statistics: the R² of the fit adjusted for the number of terms, and an rms error and p-value for each coefficient, with insignificant terms filtered out;
  - coefficients divided by the magnification and reported under literature names with prefactors (C1, C3, A1, coma, …).
- **Optimization.** Newton–Raphson or Powell's method with finite-difference derivatives, or a genetic algorithm needing hundreds of runs.

## 2. Where we stand

| Area | GPT | em-ray-tracer | Gap |
|---|---|---|---|
| Equations of motion | Full Lorentz, time domain, adaptive RK45 | z-domain paraxial and non-paraxial equations with the full kinematic factor; fixed-step RK4 only; δ does not enter the force; no reflection | Medium |
| Element placement | Full 3D frames | z position + shift/tilt (misalignment) on components | Medium |
| Fields | Superposed analytic elements, maps, BEM | Analytic and B-spline-sampled axial profiles, analytic multipole profiles (normal and skew), sampled 3D grids. Only round axial fields superpose | Medium |
| Aberration fit | χ basis to 7th order, energy orders, rotational terms, statistics | χ formalism like GPT's; axial and full bases to any order, round-lens basis with Seidel terms (order 3); complex coefficients; residual RMS only; no energy order | Small–medium: **same formalism** |
| Optimization | Finite differences, genetic search | Exact autodiff gradients, 7 objectives, Adam/AdamW/SGD/LBFGS, 3 schedulers | **We're ahead** |
| Platform | C, CPU | torch: batched, differentiable, CUDA-capable, checkpointed backprop | **We're ahead** |
| Validation | Established, widely used | Glaser theory (C30 to ~10⁻⁷), Rose corrector (< 0.6 %); nothing cross-checked against other tracers | Large |

Our χ terms ω^a ω̄^b w^c w̄^d with Δw = 2∂χ/∂ω̄ are GPT's ψ_jklm, so the aberration module grows rather than changes.

---

## 3. Milestones

### M1. Analytic round lenses and the z-domain ODE: **Done**

- Glaser and Schiske profiles with exact closed-form derivatives (any order, no finite differences), plus user-defined analytic profiles differentiated by nested `torch.func.jacrev`.
- Paraxial equations (coefficients precomputed on the RK4 half-step grid) and non-paraxial equations with a Laplace expansion of the fields to a chosen order. The non-paraxial form keeps the kinematic factor w = √(1 + x′² + y′²): only the *fields* are truncated.
- Thick-lens transfer maps from principal rays (`span_transfer_map`, `field_transfer_map`), so field components can be mixed with linear thin ones.
- Superposed axial fields (`FieldSpan`), with thin components (apertures, planes, kicks, the two kicks of a `DoubleDeflector`) allowed inside round fields.
- Every field profile falls to zero through a C⁹ window (`taper`, default 0.4 of the half-extent), so a cut-off field gives no spurious rotation.

Validation: the fitted C30 of a Glaser lens agrees with the third-order aberration integral to ~10⁻⁷ relative for non-paraxial orders 3, 5 and 7. Order 1 is off by ~4 %, which is expected (see section 4).

Still open from this milestone:
- Cc of the Glaser lens is checked only internally: the fitted `C10_d1` agrees with the change of C10 with the beam voltage (`tests/test_chromatic.py`), but not yet with the chromatic aberration integral.
- Electrostatic (Schiske) lenses are used in the test suite, but no aberration result for them is shown against theory.

### M2. `MultipoleField`: one element for every static lens: **Mostly done**

Implemented: `MultipoleFieldLens`, defined by one analytic on-axis profile per harmonic m, each with a **normal** (cos mθ) and optional **skew** (sin mθ) strength, for electrostatic and magnetic scalar potentials (m = 0 is the round part). The off-axis field follows from Laplace's equation, expanded in u = r² with a fused Horner pass (no trigonometric or complex dtypes). It is traced by the non-paraxial ODE only, with a separate `longitudinal_order` option to make the field exactly the gradient of the truncated potential. The existing thin `Quadrupole` and `Deflector` remain as thin-lens limits, and a general thin `Multipole` (n-fold kick, k = −p w̄ⁿ⁻¹) now exists.

$$
V_\nu = \sum_{\lambda \ge 0} \frac{(-1)^\lambda\, \nu!}{\lambda!\,(\lambda+\nu)!}\left(\frac{w\bar w}{4}\right)^{\lambda}\operatorname{Re}\!\left(a_\nu^{(2\lambda)}(z)\,\bar w^{\nu}\right), \qquad w = x + iy .
$$

| Item | Status |
|---|---|
| m = 0 round lenses (Laplace expansion), electrostatic and magnetic | Done |
| Any harmonic m, normal and skew | Implemented; only m = 2 (quadrupole) and m = 3 (hexapole) are demonstrated |
| Quadrupole and hexapole field lens against the thin-lens limit | Done (qualitative figure; no quantitative convergence test) |
| Hexapole produces a threefold A2 that a second hexapole cancels | Done (Rose example) |
| Analytic profiles with exact derivatives | Done (`jacrev` chain per harmonic) |
| Learnable position, misalignment and taper | Done; **profile shape parameters are not**: unlike `AxialAnalytical`, `MultipoleAnalytical` stores plain callables, not a `ParameterDict` |
| Sampled (tabulated) multipole profiles | Open: only analytic profiles are supported |
| Enge-function fringe fields | Open (the C⁹ taper is the only edge model) |
| Overlap with other fields | Open: multipole and 3D components must be crossed whole, and `segments()` raises if anything overlaps or sits inside them |
| Paraxial solver on a multipole lens | Not supported: `integrate_field` raises, use `ODESolver.nonparaxial` |
| Divergence- and curl-free tests of the expanded fields | Open |

### M3. Aberration analysis at GPT's level: **Mostly done**

Files: `aberrations/basis.py`, `fit.py`, `coefficients.py`, `rotation.py`.

| Item | Status |
|---|---|
| χ-based formalism: Δw = ∇_ω χ, terms χ_k = Re[c_k · ω^a ω̄^b w^c w̄^d], real-linear in (Re c, Im c) | Done |
| `axial(order)` basis (Krivanek C_nm, any order), `full(order)` basis (any order, for misaligned or multipole systems) | Done |
| `round_lens` basis: shift, magnification, C10, C30, coma, field astigmatism, field curvature, distortion | Done for orders 1 and 3 only (raises above that); fit with `Rays.from_object_points` |
| Complex coefficients (imaginary parts for non-real monomials) | Done: this covers the anisotropic terms of magnetic lenses |
| "Rotational" terms (every column × i) | Partial: real monomials such as C30 carry no imaginary part |
| Weighted least squares by QR with column scaling; raises a `ValueError` naming any unconstrained term | Done |
| Residual RMS of the fit | Done (`residual_rms`) |
| Full statistics (term covariance, rms errors, t/p-values, adjusted R², condition number) | Open |
| Image-rotation removal: direct fit, Larmor integral, or user-supplied; inversion of a real image settled from the slope map (`with_inversion`) | Done (see the Larmor/direct discrepancy in section 4) |
| Least-RMS plane | Done: grid search with ten refinements in `Trajectory.least_rms` (its z carries no gradient, its radius does). Gradient based optimization can also be used using the general optimization framework but is discouraged|
| Polar output (`to_polar`: C_nm and φ_nm) | Done|
| Referring coefficients to the image side (`rescaled(slope_scale, position_scale)`) | Partial: needs the angular magnification passed in by hand; no `referred_to_object()` using the complex magnification |
| Orders up to 7 | Partial: `axial` and `full` are arbitrary-order, and orders 5 and 7 are traced, but C50 and higher are not validated against theory |
| Energy order c on every term (Cc) | Open. Needs δ in the equations of motion (see M5), then a δ-column in the basis |
| Name map to GPT's names and prefactors | Open |
| Angle ↔ slope conversion helper | Open |
| Field decomposition into multipoles (fit on x, y → Eₓ, E_y) | Open |

### M4. External fields and full 3D placement: **Partial**

We rely on externally computed fields (COMSOL, FEMM, …) rather than our own field solver; see section 5.

| Item | Status |
|---|---|
| 1D on-axis profiles from csv/txt (`from_file_with_axial_samples`) via a differentiable B-spline, with a grounded-field check | Done |
| Hand-written differentiable B-spline (order, `window_size`, smoothing penalty `lam`, extrapolation modes `error`/`clamp`/`polynomial`/`smoothoff`), N-dimensional; checked against `scipy.interpolate.BSpline` | Done: ~10⁻⁶ error at 10⁴ samples (order 7); the 4th derivative reaches ~10⁻⁴ |
| 3D maps (npz/csv) with a tensor-product B-spline (default order 7, smooth-off edges, axis centring, unit parsing from CSV headers) | Done (internal checks only): the 20°-tilted, shifted current loop has no comparison against theory |
| Potential from sampled 3D E by a zero-padded FFT Poisson solve | Done (internal checks only): this is a free-space solve, so field maps with strong boundary sources are a risk worth testing |
| Sampled 3D grids must be uniform | Enforced (`ValueError`); variable spacing is open |
| 2D (r, z) map loader | Open |
| On-axis multipole exports feeding `MultipoleFieldLens` | Open (see M2) |
| `Pose`: full roll/pitch/yaw + offset | Open: only shift/tilt misalignment exists |
| `FieldSuperposition` for multipole and 3D fields | Open: only round axial fields superpose (`FieldSpan`); superposed or clipped spans must be aligned |
| Energy change across a field that does not end at its entry potential | Open: such fields fail the grounded check |
| `config()` / `from_config` for field components | Open: raises `NotImplementedError`, so systems with field lenses cannot be serialized |

### M5. Exact tracers: **Partial**

- **z-domain tracer: Done.** Planes record the rays at fixed z, and the least-RMS plane is found from the recorded trajectory.
- **Integrators.** Fixed-step RK4 is the only one wired into `ODESolver`. The field is tabulated once on the half-step grid (about 2.5× faster), and the step index is passed through so the step loop never reads back from the device.
- **Memory for backpropagation: Done.** `IntegratorParams.RK4(checkpoint=True)` keeps only the state every ~√n steps and recomputes the rest in backward, for 1.4–1.7× the time; an integer sets the segment length.
- **Velocity Verlet: Partial.** `velocity_verlet_step` and `IntegratorParams.VelocityVerlet` exist, but `ODESolver` raises `NotImplementedError` for anything but RK4. It would be only second order, and not symplectic for these equations.
- **Adaptive DOPRI5(4) with `rtol`/`atol`: Open.** `dopri45_step` is a stub and `IntegratorParams.DormandPrince45` is only a config class. An adaptive step must be reconciled with a fixed-shape autograd graph.
- **`TimeDomainLorentz`: Open.** `SolverParams.Lorentz` raises `NotImplementedError`, and `boris_push` is a stub. It is needed only for guns, mirrors, and particles that start at rest; the z-domain tracer cannot model reflection.
- **Energy dependence: Done for the z-domain solvers.** A ray with energy deviation δ sees the potential φ + δV in the paraxial and non-paraxial equations, which is exact for a static field (it traces like the same ray at voltage V(1 + δ)). Thin elements: `Deflector` (a δ-dependent kick) and `ThinLens(cc=...)`. Field-lens transfer maps stay first order, so their chromatic terms appear only under the ODE solvers.
- **Convergence checks: Open.** Nothing warns when the Laplace or multipole series is outside its convergence radius, or when Δz is too coarse (see section 4).
- **Config classes that fail late.** The `Params` dataclasses accept integrators that the solver rejects only at trace time; validate earlier.

### M6. Design and calibration: **Started**

- **Objectives: Done.** Ray target, spot size, transmission (one-sided by default, so it enforces a minimum probe current), image plane, magnification (optionally with rotation), focal length, and aberration target (squared difference to a target coefficient). Image plane, magnification and focal length need no ray trace.
- **Demonstrated:** a user-defined analytic field with a learnable shape parameter, optimized through RK4 and a soft-edged aperture to a transmission of exactly 0.3 in essentially one LBFGS step. Soft apertures give useful gradients.
- **Open:** a worked design that optimizes lens excitations or corrector strengths directly for a target C30 (the Rose corrector is currently solved by a root search on the hexapole strength, not by autodiff). `AberrationTarget` exists and the fit is differentiable, so this is a demonstration rather than new machinery.
- **Open:** digital twin (fitting excitations and misalignments to measurements, hand-off to a wave-optics probe simulator).
- **Open:** tolerancing as a packaged Jacobian d(aberrations)/d(misalignments) in one backward pass.
- **Open:** Pareto fronts from batched (vmapped) objective-weight sweeps.

### M7. External validation: **Open, highest priority**

The thesis states this plainly: the package has been tested against theory and internal consistency, but not against GPT, TEMGYM Advanced or EOD.

1. Run shared test cases in at least one external tracer: a Glaser lens (focal length, C30), an einzel lens (Schiske or a realistic electrode geometry with an externally computed field), and the Rose corrector.
2. Compare 3D-field traces (the tilted current loop is the obvious first case) with an independent Biot–Savart or analytic result, since this is the least-checked code path.
3. Resolve the convention differences in section 7 first, so that disagreements mean physics and not bookkeeping.

### Deferred

Our own field solver (section 5), space charge and time-dependent (RF) fields

### Validation ladder

1. **Done.** Glaser closed forms: C30 to ~10⁻⁷ (orders 3 and up), B-spline against SciPy, thick-lens maps against direct tracing.
2. **Done (internal).** Rose hexapole corrector against Rose's theory: the C30-cancelling strength K* = 21 449 m⁻² against 21 412 m⁻² predicted (0.17 %), the A2 of the first hexapole −0.34 %, and every other compared quantity below 0.6 %. The residual is attributed to the smooth-edged hexapole's slightly longer effective length.
3. **Open.** An einzel-lens benchmark: fully specified electrode geometry, an externally computed field, and a reference run in GPT where available.
4. **Open.** Shared test cases traced in GPT, TEMGYM Advanced and EOD.

---

## 4. Known limitations found so far

These are documented in the thesis discussion or in the source, and belong on the roadmap as concrete work.

- **Series divergence.** For r > a the Laplace expansion of the Glaser and Schiske fields diverges. The radius of convergence is set by the nearest complex singularity of the profile (r < min|z − z_k|). Nothing checks this at trace time. For sampled splines the knots add jumps scaling as rⁿ, so strong n-th derivatives hurt.
- **Order-1 is not paraxial.** Non-paraxial order 1 keeps the untruncated geometric terms (w, 1 + x′², x′y′) and a second-order electrostatic potential, so it differs from the strictly linear paraxial solver. This is a deliberate convention (truncate the fields, not the kinematics), and the Glaser C30 test shows ~4 % error at order 1 against ~10⁻⁷ at order 3 and above.
- **High-order fits depend on the edge window.** The `taper` docstring reports that a narrow window (0.2) inflates the fitted C70 of a Glaser lens fifteenfold and spreads C30 across expansion orders by 2·10⁻⁴, against 10⁻⁶ at the default 0.4. Any new profile (Enge, sampled) needs the same check.
- **Larmor fit versus direct fit.** On a Glaser lens the Larmor-integral rotation error grows linearly with excitation, because the integration span is finite. The direct fit shows an additional nonlinear error that is *not explained*, and it persists when tracing paraxially.
- **B-spline ringing.** High spline order with too few samples (Runge's phenomenon) can send rays off. The remedies are lower order, fewer knots than samples, a smoothing penalty, or an analytic profile; for 3D fields the only remedy today is more points.
- **Field discontinuities have to be smoothed** This leads to small errors when compared to theoretical models using piecewise-continous field such as Harold Rose's hexapole corrector.
- **Fixed step.** Δz must be small against the shortest field length scale. Halving Δz should reduce the error ~16×; this check is manual.
- **Beam energy is required.** Field components raise a `ValueError` unless `Rays(voltage=...)` is set.
- **z-domain only.** Electrons that reverse direction cannot be traced.

## 5. A boundary-element solver: analysis and decision

**Mathematically it's simple.**
- Flat triangles each carry a constant surface charge σ, and the potential is matched at the triangle centres: V = Mσ.
- The self-terms of M are analytic, nearby pairs use Gaussian quadrature, and the system is solved iteratively.
- Each electrode is solved once at 1 V with the others grounded, so real voltages are a linear rescaling and their gradients are free.
- The core is a few hundred lines of torch.

**The hard parts are operational:**
- mesh quality (graded, near-equilateral triangles);
- scale (ppm precision at 10⁵–10⁶ triangles needs a fast multipole method);
- accurate fields close to electrode surfaces and edges, where beams pass through apertures;

**Decision: external fields (M4) for now.** The 3D path already works on externally sampled grids (including recovering Φ by a Fourier-space Poisson solve), and it is the part most in need of validation (M7). If we come back to a solver, the best-value entry point is an **axisymmetric** solver for round electrostatic lenses: a few hundred ring elements and a dense solve that works with autograd, giving gradients with respect to electrode shape and consequent **shape optimization** could be within reach.

## 6. Where a differentiable code can beat GPT

- **Exact gradients** of image plane, magnification, focal length and aberration coefficients with respect to every excitation, position and misalignment, in one backward pass. *Status: gradients flow through RK4 (with optional checkpointing), the field expansions, the B-spline and the fit, and an optimization is demonstrated. The packaged Jacobian and a head-to-head timing against finite differences are still to do.*
- **Taylor-mode maps.** Nested forward-mode derivatives (`torch.func.jacfwd` / `jvp`) of a *single* traced reference ray give the exact Taylor coefficients of the map, with no fitting noise and no particle-count statistics. *Status: Open. `TransferMap` already has storage for higher orders (TRANSPORT convention) and `TransferMatrixSolver(order=n)` pushes rays element by element, but composing higher-order maps raises `NotImplementedError`, the thin `multipole_map` is a stub, and field components get their map from principal rays traced at a chosen amplitude (`r_interest`), which is a finite-amplitude linearization, not an exact Taylor expansion.*
- **GPU batching** over rays and over parameter sweeps. *Status: rays are batched as tensors, the half-step field table is shared across rays, `TransferMap` matrices take leading batch dimensions (for sweeps over strengths), and the system can be called through `torch.func`. CUDA is available through PyTorch, but no GPU benchmark or `vmap` sweep is documented.*
- **Open source and Python,** so it plugs into wave-optics and ptychography pipelines, and doubles as an **educational tool** (ideal thin components, standard Glaser/Schiske lenses, spot diagrams, a two-condenser SEM example).

To be realistic: GPT represents decades of engineering in robustness and breadth. We aim at what matters for electron-microscope columns (static fields, forward-moving beams, aberration-centred design and calibration), where gradients are a qualitative advantage.

## 7. Conventions to settle before comparing numbers with GPT

| Quantity | GPT | em-ray-tracer | Action |
|---|---|---|---|
| Independent variable | time t | z | Done for the z-domain; time domain is M5 |
| Transverse direction | α = atan(v_x/v_z) per component | slope ω = dx/dz | Conversion helper (below), still open |
| Energy deviation | (γ − γ₀)/(γ − 1) = (E − E₀)/E | (E − E₀)/E₀ (kinetic) | Same at first order; 2nd-order energy terms differ |
| Coefficient scaling | divided by M (object side), prefactors (C1 ×2, C3 ×4) | deviations at the plane against *input* (object-side) slope; `rescaled(slope_scale, …)`; a drift dz past focus fits as C10 = dz | `referred_to_object()` and a name map (M3) |
| Beam rotation | frame rotated to follow the beam | rotation removed before the fit (direct, Larmor or manual), inversion settled from the slope map | Complex magnification and frame rotation (M3) |
| Units | m | m | Same |
| Placement | frame (M, o), chained | z + shift/tilt | `Pose` (M4) |
| Overlapping fields | summed | summed for round axial fields only | Multipole/3D `FieldSuperposition` (M4) |
| Field interpolation | trilinear | $C^m\rightarrow C^n$ B-spline (1D, 3D or any input dimension, variable spaced grid) | variable spacing only open for 3D components due to $\Phi$ reconstruction method |
| Accuracy control | significant digits on x and γβ | fixed-step RK4 with Δz | Implementing DOPRI-45 with rtol/atol (M5) |

**Angles vs slopes.** Taking atan component by component differs from the slope at third order. It isn't rotationally symmetric either:

$$
\alpha \approx \omega - \tfrac14\,|\omega|^2\omega - \tfrac1{12}\,\bar\omega^{3}.
$$

The relation is checked numerically; the error is fifth order. So away from focus, a defocus C1 appears in angle-based fits as an extra C3 of C1/4 and a spurious fourfold term of C1/12. At focus (C1 ≈ 0) the two conventions agree to third order. *Not yet implemented as a helper.*

## 8. Suggested order of work

1. **M7: external validation** (GPT or TEMGYM on the Glaser, einzel and Rose cases; independent check of a 3D field)
2. **M2/M4 gaps:** multipole overlap and sampled multipole profiles, learnable multipole profile parameters, variable 3D grids, 2D (r, z) loader, field-component serialization.
3. **Convergence and step-size guards** (radius-of-convergence warning, automatic Δz/2 check, early validation of unsupported integrators), cheap and prevents silent errors.
4. **Energy dependence:** δ in the equations of motion, then the δ-column in the basis and Cc validation against the Glaser integral.
5. **M5:** DOPRI-45 and Lorentz/Boris time-domain solver, only if guns or mirrors are needed.
6. **M3 gaps:** `referred_to_object()`, statistics, GPT name map, round-lens basis above order 3.

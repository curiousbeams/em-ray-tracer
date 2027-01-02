# Roadmap

em-ray-tracer traces electrons through static electron-optical columns and fits their aberrations, with exact gradients of every result. This page covers what works, how it has been checked, what is missing, and the order in which we plan to add it. [architecture.md](architecture.md) describes how the package is built.

## Scope

The package aims at what matters for designing and calibrating electron-microscope columns:
- static electric and magnetic fields;
- beams that move forward along z;
- focus, magnification, aberrations, misalignments and their tolerances, all differentiable.

Fields come from analytic profiles, from a boundary-element solver for round electrodes (`fields.RoundBEM`), or from external field solvers, as sampled axial profiles or 3D grids. Three things are out of scope for now:
- a general field solver, for 3D geometry, dielectrics or saturated iron;
- space charge, beyond the separate simulation of Coulomb interactions in a field-free segment;
- time-dependent (RF) fields.

## What works

| Area | What works | What is missing |
|---|---|---|
| Round field lenses | Glaser, Schiske and user-defined analytic profiles, sums over rings of charge, from `RoundBEM` (round electrodes and ideal-iron pole pieces of any outline) or an external boundary-element solve, and B-spline-sampled ones; paraxial and non-paraxial equations to any expansion order; superposed fields; thin components inside fields; thick-lens maps | Enge-type edge models (the C⁹ taper is the only one); lenses whose ends are at different potentials; dielectrics and saturated iron in `RoundBEM` |
| Multipole field lenses | Any harmonic m, normal and skew, electrostatic and magnetic, from analytic axial profiles or sums over rings, including the first-order dipole of single electrodes moved sideways (`RoundBEM.dipole_rings`); thin components inside them | Superposition with other fields; sampled profiles; learnable profile parameters |
| 3D field maps | Rectilinear grids, with uniform or variable steps along each axis, and a tensor-product B-spline; the potential from a sampled E by a least-squares solve (`efield_to_potential`), so the field need not vanish at the edges of the box | Ready-made fields from a formula in x, y and z; 2D (r, z) maps; independent validation of electric maps |
| Placement | z position, and shift and tilt of every component under every solver | General orientation (roll, pitch and yaw) |
| Energy dependence | δ in the paraxial and non-paraxial equations; dispersion of deflectors; thin lenses with Cs and Cc | Chromatic terms in the maps of field lenses |
| Aberration fitting | Axial and full bases to any order; the third-order round-lens (Seidel) basis; complex coefficients for anisotropic terms; chromatic terms; standard errors and significance; image-rotation removal; image-side rescaling; polar output; the names in other conventions ([aberration-names.md](aberration-names.md)) | The round-lens basis above third order; object-side referral by the complex magnification |
| Spots and current | Weighted rays, RMS and FW50 spot sizes, soft-edged apertures, transmitted current | |
| Optimization | Exact gradients; LBFGS, Adam, AdamW and SGD with schedulers; objectives for ray targets, spot size, transmission, image plane, magnification, focal length and aberration coefficients | |
| Integration | RK4 with equal steps, and Dormand–Prince 5(4) with equal steps or adaptive ones (relative and absolute tolerances); tabulated fields and gradient checkpointing; RK4 steps compiled with `torch.compile` (`RK4(compile=True)`) for round, multipole and paraxial fields | Time-domain tracing; compiled Dormand–Prince steps; compiled steps through 3D maps; CUDA graphs |
| Maps | 6×6 first-order maps for thin elements and field segments | Composition of higher-order maps |

## Validation

Checked against theory (`em_ray_tracer.theory`, computed without the tracer):
- the fitted C30 of a Glaser lens matches the third-order aberration integral to ~10⁻⁷ at expansion orders 3, 5 and 7;
- the fitted C30 and chromatic defocus of electrostatic, magnetic and mixed round lenses match the relativistic Cs and Cc integrals (`round_lens_integrals`) to 10⁻⁸ at fine steps, at up to 200 kV, and also with the object inside an electrostatic field; the Cc integral itself matches a direct change of the potential;
- paraxial rays through a Glaser lens match its closed-form solution, and its Larmor rotation the closed-form integral;
- the third-order aberrations of off-axis object points match the fourth-order eikonal of the same lens;
- a Rose hexapole corrector made of Glaser lenses and field hexapoles: the hexapole strength that cancels C30 is within 0.17 % of the theoretical value, and every other compared quantity is within 0.6 %. The remainder comes from the smooth edges of the field hexapoles, which make them slightly longer than the sharp-edged ones of the theory;
- the potential that `efield_to_potential` recovers from a sampled E matches analytic potentials to about 1 %, on uniform and graded grids, also where the field does not vanish at the edges of the map;
- a thin lens with a given Cs fits the textbook C30 at each magnification tested, and one with a given Cc moves the focus as it should;
- `RoundBEM` matches the exact series of two coaxial tubes to 2·10⁻⁵ of the voltage step on and off the axis, and their axial derivatives up to the seventh to 2·10⁻³; the dipole of a moved electrode matches the exact first-order field of an eccentric sphere to 5·10⁻⁴, and moving every electrode gives the shift of the whole lens to 10⁻⁹.

Checked against another tracer:
- rays through a 3D magnetic field map of two misaligned coils, and through a shifted magnetic round lens and multipole, match TEMGYM Advanced to a few 10⁻¹² m, and so do those through a tilted round lens when TEMGYM Advanced tilts it in the same small-angle frame ([comparison-temgym-advanced.md](comparison-temgym-advanced.md)).

Checked for internal consistency:
- both solvers trace the same systems alike: thin elements exactly, field lenses to the accuracy of their maps;
- overlapping fields trace like one field with the summed profile;
- the closed-form derivatives of ring sums (`fields.rings`) match nested autograd to 10⁻¹¹ up to the eighth derivative, and a ring lens traces like the same sum given as an analytic profile;
- a field crossed in pieces traces like the same field crossed whole;
- a lens scaled in size, with its field scaled to match, scales its image and focal length;
- the fitted chromatic defocus matches the change of focus with the beam voltage;
- the B-spline interpolation agrees with SciPy's.

Not checked yet:
- electric fields and energy deviation compared with an established tracer (GPT, EOD, or TEMGYM);
- fifth- and higher-order coefficients against theory.

## Planned work

In order of priority:

1. **External validation.** Trace shared cases in at least one established tracer:
   - a Glaser lens (focal length, C30 and Cc);
   - an einzel lens with an externally computed field;
   - the Rose corrector.
2. **Guards.**
   - Offer an automatic check that halving `dz` changes nothing.
3. **Fields.**
   - Superposition for multipole and 3D fields.
   - A ready-made 3D field from a formula in x, y and z, as `from_axial_analytical` is for axial profiles (the TEMGYM Advanced comparison adds one by hand).
   - Sampled multipole profiles, and learnable parameters for analytic ones.
   - Enge-type edges.
   - 2D (r, z) maps.
4. **Aberration analysis.**
   - The round-lens basis above third order.
   - Referral to the object side by the complex magnification.
   - A conversion between slopes and angles.
   - A multipole decomposition of a sampled field.
5. **Maps.** Exact higher-order maps from nested forward-mode derivatives of one traced reference ray, instead of finite-amplitude principal rays, and their truncated composition. The transfer-matrix solver then carries aberrations too.
6. **Integrators.** A time-domain Lorentz solver (Boris pusher) for mirrors, guns, and particles that start at rest.
7. **Design tools.**
   - Tolerancing as one Jacobian of the aberrations with respect to every misalignment, from one backward pass.
   - Fitting excitations and misalignments to measured aberrations.
   - Batched sweeps over parameters with `torch.vmap`.

## Known limitations

- **Series convergence.** The off-axis expansion of a field converges only within the distance to the nearest complex singularity of its axial profile. For a Glaser or Schiske lens of half-width a, the poles at z = ±ia limit it to r < a at the lens center, and for a sum over rings the ring nearest the axis does the same: r < a_i near z_i. Sampled profiles add small jumps at the knots that grow as rⁿ in the n-th term. The non-paraxial solver warns when rays go beyond the radius of a field that gives one (`Field.convergence_radius`; the Glaser, Schiske and ring fields do), measured from the field's own axis. Inside it, and for sampled profiles and analytical axial and multipole ones, whose radius is not known, it says nothing by default. With `field_tolerance` set it warns when the estimated error of the truncated series is above that, and says so if its terms grow with the order ([architecture.md](architecture.md)); for sampled profiles that includes the error of the spline.
- **Order 1 is not paraxial.** The non-paraxial equations truncate the fields but not the kinematics, so at expansion order 1 they still differ from the paraxial equations. The C30 of a Glaser lens is ~4 % off at order 1, against ~10⁻⁷ from order 3 up.
- **Edge windows.** Every profile is tapered to zero at its extent, so that a cut-off field gives no spurious rotation. A narrow taper inflates high-order coefficients: at 0.2 of the half-extent the fitted C70 of a Glaser lens is fifteen times too large. The default, 0.4, is safe for the analytic profiles; check any new profile the same way.
- **Discontinuous fields** have to be smoothed, which leaves small differences from theories built on sharp-edged fields, such as the hexapole corrector above.
- **Image rotation.** The rotation from the Larmor integral differs from the directly fitted one by an amount that grows linearly with the excitation, because the integral runs over a finite span. The direct fit has a further, nonlinear difference that is not yet understood. For rays from one point, `rotation="standard"` reads the rotation from how the positions follow the slopes, which near a focus is the phase of the leading aberration. A skew term turns it by any angle: a Glaser lens cut hard at 40a, with the probe inside its field, gave an angle 86° off and a C30 fifteen times too small. `fit_aberrations` warns when the angle is more than 3° from the Larmor angle; `rotation="larmor"` avoids it.
- **B-spline ringing.** A high spline order with too few samples overshoots between them and can send rays off. Use a lower order, fewer knots than samples, the smoothing penalty, or an analytic profile. For 3D maps the only remedy is a finer grid.
- **Linearized maps.** The maps of field segments are linearizations of a trace of principal rays at a finite height (`r_interest`). Maps of adjacent pieces of a field therefore compose to the map of the whole only up to terms in `r_interest`²; a smaller `r_interest` makes them agree more closely.
- **Tilt.** Field lenses are tilted in a small-angle frame that neglects a term of order tilt × ray height. For a round lens tilted by 11 mrad it misplaces the rays by up to 0.26 µm, 0.05 % of what the tilt does ([comparison-temgym-advanced.md](comparison-temgym-advanced.md)).
- **Ends at different potentials.** Every profile is tapered to zero at the ends of its field, and between fields the beam keeps the voltage it started with. A lens whose two ends are at different potentials, an immersion lens or an accelerating stage, cannot be traced as one field. Trace to a plane where the potential is constant again, still inside the untapered core of the field, and start new rays there at the new voltage.
- **Step sizes.** With equal steps, `dz` must be small against the shortest length over which the field changes, and checking it is up to the user. The tolerances of adaptive steps bound the error of each step, not that of the whole trace, and the result can jump by about the tolerance when a parameter changes.
- **Optimizer step size.** LBFGS's first step is about `lr` long in each parameter's own units, so the default `lr = 1` suits parameters of order one, such as lens powers in 1/m. A parameter of micrometres needs an `lr` of about a tenth of its size. A step that makes the loss or a parameter non-finite is undone, with an error that suggests an `lr`.
- **z only.** Electrons that turn back cannot be traced.

## Comparing numbers with other codes

When comparing results with another tracer, check these conventions first, so that a disagreement means physics rather than bookkeeping:

| Quantity | em-ray-tracer | What to check in the other code |
|---|---|---|
| Independent variable | z | Codes that integrate in time record rays where they cross a plane |
| Transverse direction | slope dx/dz | Angles atan(v_x/v_z), per component |
| Energy deviation | δ = (E − E₀)/E₀ of the kinetic energy | Definitions in γ, which agree at first order only |
| Coefficient reference | image-plane deviations against object-side slopes and positions; a drift dz past focus is C10 = dz | Division by the magnification, and prefactors (C1 and C3 are often quoted with factors of 2 and 4) |
| Beam rotation | removed before the fit (direct, Larmor or given), with the inversion of a real image settled from the slopes | A frame that rotates with the beam |
| Overlapping fields | summed for round fields only | Summed for every element |
| Accuracy control | equal steps `dz` (RK4, the default, or Dormand–Prince), or adaptive steps with `rtol` relative to each ray's own height and slope | What a tolerance is relative to, and whether it bounds each step or the whole trace |

**Angles and slopes** differ at third order, and not in a rotationally symmetric way. With ω = x′ + iy′ the slope, the angles taken per component are

$$
\alpha \approx \omega - \tfrac14\,|\omega|^2\omega - \tfrac1{12}\,\bar\omega^{3},
$$

to fifth order. Away from focus, a defocus C1 therefore appears in an angle-based fit as an extra C3 of C1/4 and a spurious fourfold term of C1/12. At focus the two agree to third order.

# The BEM fields in em-ray-tracer 0.2.0

This note explains the boundary-element (BEM) work added in release 0.2.0 (pull request 7): what it fixes, the theory it uses, and how it differs from the other analytical imports. It assumes you know `from_axial_analytical` for round and multipole lenses, and the off-axis expansion they feed.

## Summary

- **The package itself has no BEM solver.** It gained a new kind of field, a sum over rings of charge, which is the form a BEM solution takes. The solver is about 40 lines of numpy in the example `examples/use-showcase/bem_einzel_lens.py`. The roadmap still lists "our own field solver" as out of scope.
- **It fixes the cost of derivatives.** A BEM profile is a sum over thousands of rings. `from_axial_analytical` can trace it, but nested autograd then takes gigabytes. The new fields get every derivative from a recursion, with almost no extra memory.
- **The rest of the tracer is unchanged.** Ring fields return `derivative(n, z)` like every other axial field, and go through the same off-axis expansion, taper and RK4 as your fields.
- **The link to what you know:** the Glaser field is the same formula with one ring and a different power (see [below](#glaser-is-a-special-case)).

| Where | What |
|---|---|
| `fields/rings.py`, `Rings` | the sum and its derivatives |
| `fields/rings.py`, `RingAxialField` | the profile of a round lens, for `RoundFieldLens` |
| `fields/rings.py`, `RingMultipoleField` | the strengths of harmonics, for `MultipoleFieldLens` |
| `examples/use-showcase/bem_einzel_lens.py` | a BEM solve of a three-tube einzel lens, traced with these fields |
| `tests/test_rings.py` | derivatives against nested autograd, and traces against `from_axial_analytical` |

## What it fixes

### Memory and time

The non-paraxial equations of order N need the axial profile's derivatives up to N for a magnetic lens and N + 1 for an electrostatic one. `AxialAnalytical` and `MultipoleAnalytical` get them by nesting `torch.func.jacrev`, under a `vmap` over every z of the trace. This keeps every intermediate value for every z, every ring and every level of nesting.

For a Glaser-like formula that is harmless, because there is only one term. For a sum over rings, memory grows as (z points) × (rings) × (a factor that rises steeply with the derivative order).

A small measurement, with 200 rings, 201 z points and one thread, gives the extra peak memory of one `derivative(n, z)` call:

| n | ring field | `AxialAnalytical` |
|---|---|---|
| 0 | 5 MB | 7 MB |
| 2 | 6 MB | 19 MB |
| 4 | 7 MB | 60 MB |
| 5 | 7 MB | 181 MB |
| 6 | 7 MB | 662 MB |

![Memory of one derivative call against the derivative order, for nested autograd and the ring recursion](images/bem/derivative-memory.png)

*The same measurement on a logarithmic scale. Nested autograd grows ever faster, the recursion stays flat.*

The two agree to about 10⁻¹⁵. At n = 4, doubling either the rings or the z points raises the autograd figure to about 108 MB. The pull request reports the same effect at full size, for an einzel lens of about 1700 rings (the peaks include about 0.4 GB for Python itself):

| Trace | `from_axial_analytical` | ring field |
|---|---|---|
| order 3, dz = 0.05 mm | 3.4 GB, 1.8 s | 0.59 GB, 0.6 s |
| order 3, dz = 0.02 mm | 7.6 GB, 4.5 s | 0.65 GB, 1.5 s |
| order 5, dz = 0.1 mm | 16 GB | 0.55 GB, 0.3 s |

### Other gains

- **Real electrodes.** Glaser and Schiske have shape parameters (a, k) that you fit to a lens. A BEM profile follows from the bore, gap and length of the actual electrodes.
- **No spline in between.** The other route for a BEM or FEM result is to sample the axis and use `from_axial_samples`, which loses accuracy in the high derivatives (see [the comparison](#how-it-differs-from-the-other-imports)).
- **One solve for all voltages.** Each electrode is solved once at 1 V, and `scale` holds the actual voltages. These can be learned.
- **A learnable multipole strength.** `MultipoleAnalytical` has no parameters. `RingMultipoleField` has `field.scale`.
- **Saving.** A profile built as a closure over ring arrays cannot be saved, because a config refers to a function by its module and name. Ring fields store the rings themselves.

## The theory

The whole route, and who does each step:

| Step | Input | Output | Where |
|---|---|---|---|
| Mesh | electrode shapes | panels on the electrode surfaces | your BEM solver, or the example |
| Solve | panels, electrode voltages | one surface charge σ_j per panel | your BEM solver, or the example |
| Rings | panels, σ_j | radius, position and weight of each ring | your BEM solver, or the example |
| Axial profile | rings | φ(0, z) and its z-derivatives, exactly | `Rings` in em-ray-tracer |
| Off-axis field | axial derivatives | the field at each ray, to a chosen order | `LaplaceExpansion` or `MultipoleExpansion` |

No field is needed as input. If you already have one, you don't need BEM.

### 1. From Maxwell to a surface charge

For a static electric field Maxwell's equations are ∇·E = ρ/ε₀ and ∇×E = 0. The second gives E = −∇φ, and the first then becomes

$$
\nabla^2\phi = -\frac{\rho}{\varepsilon_0}.
$$

The beam's own charge is neglected, and a conductor carries its charge on its surface. So between the electrodes ∇²φ = 0, and φ is the sum of the point-charge potentials q/(4πε₀ · distance) over the electrode surfaces:

$$
\phi(\mathbf r) = \frac{1}{4\pi\varepsilon_0}\oint \frac{\sigma(\mathbf r')}{|\mathbf r-\mathbf r'|}\,dA' .
$$

Here σ is the surface charge density [C/m²]. Any σ gives a potential that satisfies Laplace's equation between the electrodes and vanishes at infinity. So only one thing is left to impose: φ must equal the known voltage on each electrode. BEM solves for the σ that does this. Only the surfaces are discretised, not the space between them.

### 2. The electrode as a curve

A round electrode is a surface of revolution, so its shape is one curve in the (z, r) half-plane. Let **s** be the arc length along that curve [m], measured from one end, and S its total length:

$$
\big(z(s),\,r(s)\big),\quad 0\le s\le S,\qquad ds=\sqrt{dz^2+dr^2},\qquad dA=r(s)\,d\theta'\,ds .
$$

| Shape | z(s) | r(s) | ds |
|---|---|---|---|
| Tube of radius a, starting at z₀ | z₀ + s | a | dz |
| Disc face at z₀, from inner radius r₀ | z₀ | r₀ + s | dr |
| Cone at angle α to the axis | z₀ + s cos α | r₀ + s sin α | dz / cos α |

The cut follows s and not z. A disc face has dz = 0, so slices in z would give it no area and no charge.

![Left: a tube with one panel marked as a band around it. Right: a tube, a disc face and a cone in the (z, r) half-plane, cut along the arc length s](images/bem/surface-and-panels.png)

*Left: one panel, a full-circle band of width L_j with zero thickness. Right: three electrode shapes in the (z, r) half-plane, each cut into panels along its own s.*

For a round lens σ depends on s only, and the integral over θ′ can be done by hand:

$$
\phi(r,z)=\int_0^S \frac{\sigma(s)\,r(s)\,K(\kappa)}{\pi\varepsilon_0\,d}\,ds,\qquad
d^2=\big(r+r(s)\big)^2+\big(z-z(s)\big)^2,\qquad
\kappa=\frac{4\,r\,r(s)}{d^2}.
$$

K is the complete elliptic integral of the first kind, and κ is its parameter (`m` in the example). With several electrodes, add one such integral for each.

### 3. Panels and the solve

Choose edges 0 = s₀ < s₁ < … < s_N = S. **Panel j** is the piece s_(j−1) ≤ s ≤ s_j of the surface, all the way around the axis, on which σ is one constant σ_j. It has

- width L_j = s_j − s_(j−1) and midpoint s̄_j = (s_(j−1) + s_j)/2;
- zero thickness, because the charge is on the surface.

Require the voltage at the midpoint of every panel. V_l is the voltage of the electrode that panel l lies on, which you specify; the CAD model only gives the shape:

$$
\sum_{j=1}^{N}G_{lj}\,\sigma_j=V_l,\qquad
G_{lj}=\int_{s_{j-1}}^{s_j}\frac{r(s)\,K(\kappa)}{\pi\varepsilon_0\,d}\,ds ,
$$

with d and κ evaluated at the midpoint of panel l. That is N equations for N unknowns, solved directly. There is no least-squares fit and no grid in space. **G** depends only on the geometry, so the example solves once per electrode, with 1 V on that one and 0 V on the others. The real voltages come in later through `scale`.

**The diagonal.** A panel's effect on its own midpoint needs care, because K diverges there. On a tube of radius a, K ≈ ln(8a/|u|) at a small distance u along the surface. Integrating that over the panel gives the self-term in the code:

$$
G_{jj}=\frac{L_j}{2\pi\varepsilon_0}\left[\ln\frac{16a}{L_j}+1\right].
$$

This is also why the solve uses a surface charge and not line charges. A line charge has an infinite potential at its own position, which is exactly where the voltage is imposed. In addition, σ is a property of the electrode, while the line charge σ ds depends on how finely you cut.

**The panel widths are your choice.** The charge piles up at edges and corners, as 1/√(distance) at the edge of a thin tube, so the panels must be narrow there. The example uses cosine spacing, s_j = (S/2)[1 − cos(πj/n)] for j = 0 … n:

| Tube (radius 2 mm) | Length S | Panels n | Narrowest L_j (ends) | Widest L_j (middle) |
|---|---|---|---|---|
| Middle | 4 mm | 60 | 2.7 µm | 0.105 mm |
| Each outer | 20 mm | 100 | 4.9 µm | 0.31 mm |

In the middle tube, the outermost panel carries about 50 times the charge density of the centre.

![Solved surface charge along the three tubes, and the potential it produces in the (z, r) half-plane](images/bem/solved-charge-and-potential.png)

*The example's solution with the middle tube at 1 V and the outer tubes at 0 V. Top: the solved σ, one constant step per panel, rising sharply at the tube ends. Bottom: the potential of that charge. The black lines are the tubes, seen in the (z, r) half-plane.*

The number of panels sets the accuracy. Largest errors relative to the peak, for the middle tube at 1 V, compared with 1040 panels:

| Panels | φ(0, z) | 4th derivative |
|---|---|---|
| 130 | 3 × 10⁻⁴ | 5 × 10⁻³ |
| 260 (the example) | 6 × 10⁻⁵ | 1 × 10⁻³ |
| 520 | 1 × 10⁻⁵ | 3 × 10⁻⁴ |

### 4. From panels to rings

σ is constant on a panel, but the distance to a given point is not, so the integral over a panel is still needed. It is replaced by a sum over 8 thin rings at Gauss-Legendre points. With x_k and ω_k the fixed nodes and weights on [−1, 1], ring k of panel j has

$$
s_{jk}=\bar s_j+\tfrac{L_j}{2}\,x_k,\qquad \Delta s_{jk}=\tfrac{L_j}{2}\,\omega_k,\qquad \sum_k\Delta s_{jk}=L_j .
$$

| x_k | ±0.1834 | ±0.5255 | ±0.7967 | ±0.9603 |
|---|---|---|---|---|
| ω_k | 0.3627 | 0.3137 | 0.2224 | 0.1012 |
| Δs_jk / L_j | 0.181 | 0.157 | 0.111 | 0.051 |

![Top: the 60 panels of the middle tube. Bottom: the positions and widths of the 8 rings inside one panel](images/bem/panels-and-rings.png)

*Top: the panels of the middle tube, with one of them marked. Bottom: that panel stretched out, with its 8 rings. The height is the share of the panel width that each ring stands for.*

These numbers are the same for every panel and every lens. The x_k are the zeros of the Legendre polynomial P₈, and the rule is exact for polynomials up to degree 15. To see why, write such a polynomial as q P₈ + ρ, with q and ρ of degree at most 7. The integral of q P₈ is zero because P₈ is orthogonal to every lower degree, and its sum is zero because P₈(x_k) = 0. What remains is ρ, which 8 weights integrate exactly.

The rings lie next to each other along the surface, not stacked in r. They share the same σ_j, but not the same charge, because each stands for a different width: q_jk = σ_j · 2π r(s_jk) · Δs_jk.

The extra rings add no unknowns, only accuracy. Rerunning the example with other numbers of rings, against 16 per panel, gives these largest errors relative to the peak:

| Rings per panel | φ(0, z) | 4th derivative |
|---|---|---|
| 1 | 1 × 10⁻³ | 4 × 10⁻³ |
| 2 | 3 × 10⁻⁵ | 1 × 10⁻⁴ |
| 4 | 9 × 10⁻⁸ | 1 × 10⁻⁶ |
| 8 | 3 × 10⁻¹¹ | 7 × 10⁻¹⁰ |

With 260 panels the constant-σ approximation already costs 6 × 10⁻⁵, so 4 rings per panel would do.

### 5. The axial profile

On the axis r = 0, so κ = 0 and K = π/2, and the elliptic integral disappears. Every point of a ring is at the same distance from the axis point. Numbering all rings with one index i:

$$
\phi(0,z)=\sum_i\frac{w_i}{R_i(z)},\qquad R_i=\sqrt{a_i^2+(z-z_i)^2},
$$

| Symbol | Value for ring k of panel j | Unit |
|---|---|---|
| radius a_i | r(s_jk) | m |
| position z_i | z(s_jk) | m |
| weight w_i | σ_j a_i Δs_jk / (2ε₀), which equals q_i / (4πε₀) | V m |

This is what `Rings(radius, z, weight)` holds, and it is all that em-ray-tracer sees of the solve. The positions are free: any radius, any z, any order, no grid. The rings must be centred on the lens axis, because otherwise R_i is not the same for the whole ring.

![Left: a ring and a point on the axis, all at distance R_i. Right: contributions of the middle and outer tubes to the axial potential, and their sum](images/bem/rings-to-axis.png)

*Left: why no integral is left on the axis. Right: the example's axial potential with the middle tube at 1 V. The negative charge on the grounded outer tubes is what makes the sum fall to zero so quickly.*

R_i is never smaller than a_i, so the sum is smooth on the axis, and small-scale errors in σ die out before they reach it.

### 6. Exact derivatives from a recursion

The derivative of the sum is the sum of the derivatives, so one ring is enough. Take g = 1/R with u = z − z_i, so that R² = a² + u². Its first derivative is −u/R³, which can be written as R² g′ = −u g. Differentiating that once more gives

$$
2u\,g'+R^2g''=-g-u\,g'\quad\Rightarrow\quad R^2g''=-(3u\,g'+g).
$$

The second derivative follows from the first and the function itself. The same holds at every order and for every power g = R^(−p). Starting from R² g′ = −p u g and differentiating n times, the Leibniz rule stops after two terms, because R² is quadratic in u:

$$
R^2 g^{(n+1)} = -\left[(2n+p)\,u\,g^{(n)} + n(n+p-1)\,g^{(n-1)}\right].
$$

So each derivative follows from the previous two. Nothing older is kept, which is why the memory does not grow with n. No torch gradients are used for the z-derivatives. Autograd is still used for optimisation, with respect to `field.scale` or the lens position. In the second case it records the recursion for every z.

The recursion is that of the Gegenbauer polynomials,

$$
g^{(n)} = (-1)^n\,n!\;\frac{C_n^{(p/2)}(u/R)}{R^{\,p+n}},
$$

which for p = 1 are the Legendre polynomials P_n(u/R). Because |u/R| < 1, the forward recursion is stable. Against 60-digit arithmetic it stayed within 3 × 10⁻¹⁶ of the peak, up to n = 12. The code works in units of the mean ring radius, so that R^(−p−n) does not overflow in float32, and it evaluates a block of z points at a time.

#### Glaser is a special case

Take one ring with p = 2 and w = B₀a². The sum becomes B₀a²/(a² + z²), the Glaser field. For p = 2 the Gegenbauer polynomials are the Chebyshev polynomials U_n, with U_n(cos ψ) = sin((n+1)ψ)/sin ψ, and the general formula reduces to `pole_derivative` in `fields/analytic.py`. Numerically, `Rings([a], [0], [B0*a**2], power=2)` and `GlaserField(B0, a)` agree to 10⁻¹⁵ up to n = 8.

So the ring field extends the closed form you already use from one pole pair to a sum of many terms. Physical rings have odd p.

### 7. Multipoles and shifted electrodes

The rings are round, but the charge may vary around them. Let σ(θ′) = σ_m cos(mθ′), or sin(mθ′) for the skew part, with σ_m the amplitude [C/m²]. On the axis the positive and negative sides cancel. For m = 1, slightly off the axis at (r, θ), the distance to a point of the ring gives

$$
\frac{1}{\text{distance}}\approx\frac1R+\frac{a\,r\cos(\theta-\theta')}{R^3}.
$$

The first term cancels around the ring and the second does not, so the potential is proportional to r cos θ / R³. In general it is r^m cos(mθ) / R^(2m+1). Harmonic m is therefore the same kind of sum with `power = 2m + 1`, and the recursion applies unchanged. The sum is then the strength in front of r^m cos(mθ), not the potential on the axis.

![Three rings with uniform, cos θ and cos 2θ charge, and the potential inside each](images/bem/ring-harmonics.png)

*Charge on the ring (outer circle) and the potential in its plane, red positive and blue negative, each scaled to its own maximum. The black dot is the axis. The zone close to the ring is left out.*

The repository does not state the weights. For a ring of radius a and width Δs they are

$$
w=\frac{\sigma_m\,\Delta s\;a^{m+1}\,(2m-1)!!}{2^{m+1}\,m!\;\varepsilon_0}.
$$

| Harmonic | Weight w | `power` |
|---|---|---|
| m = 0, round | σ₀ a Δs / (2ε₀) | 1 |
| m = 1, dipole | σ₁ a² Δs / (4ε₀) | 3 |
| m = 2, quadrupole | 3 σ₂ a³ Δs / (16ε₀) | 5 |
| m = 3, hexapole | 5 σ₃ a⁴ Δs / (32ε₀) | 7 |

They were derived for this note and checked against direct integration around the ring for m = 1, 2 and 3 (agreement to 5 × 10⁻⁶).

**A shifted lens.** A round lens shifted by dx along x gains a dipole to first order. It follows from the r² term of the expansion:

$$
-\tfrac14\left[(x-dx)^2+y^2\right]\phi'' \;\Rightarrow\; a_1=\tfrac12\,dx\,\phi'' .
$$

In code this is the same set of rings with `derivative=2` and the weights times dx/2. The example compares it with em-ray-tracer's own lens shift: for 1 µm the image moves by −1.18287 and −1.18289 µm.

**One shifted electrode.** That dipole is then not enough, because the other electrodes must stay at their voltages. The charge everywhere gains a cos θ′ part, which has to be solved for and added with `power=3`. The field class accepts it, but the repository has no solver for m ≥ 1.

**Not round at all.** Rods, or a large shift, do not fit on rings centred on the axis. Use a 3D field map for those.

### 8. Magnetic lenses

In a bore without current Maxwell gives ∇×B = 0 and ∇·B = 0, so B = −μ₀∇ψ with ∇²ψ = 0: the same equation as before. With ideal iron (infinite permeability) the pole pieces are equipotentials of ψ, and NI ampere-turns set the difference between them. The rings then carry a fictitious magnetic charge on the iron, and the axial field is B = −μ₀ψ′:

- For `RingAxialField`, which takes B, use `Rings(..., derivative=1)` and `scale = -mu0 * NI`.
- For `RingMultipoleField`, which takes the scalar potential φ_b with B = +∇φ_b, use φ_b = −μ₀ψ directly, so leave `derivative` at 0 for m = 0.

Saturation is not included. The pull request benchmarks an iron lens, but the repository has no example of one.

### 9. Off the axis, and how far it holds

em-ray-tracer never evaluates the exact ring potential off the axis. As with your imports, it uses the expansion that Laplace's equation fixes from the axial profile:

$$
\phi(r,z)=\phi(0,z)-\frac{r^2}{4}\,\phi''(0,z)+\frac{r^4}{64}\,\phi''''(0,z)-\dots
$$

This converges within the distance from z to the nearest complex singularity of the profile. For Glaser that is a pole at ±ia. For a ring it is a branch point at z_i ± i a_i, at distance exactly R_i(z). So the series converges as long as the ray is closer to the axis point than the nearest charged ring is. Inside a tube, that means up to the wall.

The exact potential of the rings is known through K(κ), so the expansion can be tested directly. This is the error in the potential at the centre of the example's middle tube, with that tube at 1 V:

| r / bore radius | order 3 | order 5 |
|---|---|---|
| 0.10 | 7 × 10⁻⁹ V | 2 × 10⁻¹¹ V |
| 0.25 | 2 × 10⁻⁶ V | 4 × 10⁻⁸ V |
| 0.50 | 1 × 10⁻⁴ V | 1 × 10⁻⁵ V |
| 0.75 | 1 × 10⁻³ V | 3 × 10⁻⁴ V |
| 0.90 | 2.5 × 10⁻³ V | 1 × 10⁻³ V |

Ring fields report this radius through `convergence_radius`, and the non-paraxial solver warns when a ray goes beyond it.

## How it differs from the other imports

| | `glaser`, `schiske` | `from_axial_analytical` (round and multipole) | Ring fields | `from_axial_samples` |
|---|---|---|---|---|
| You supply | a few shape parameters | a torch function of z | ring radii, positions and weights from a solver | samples on the axis |
| The profile is | a model | whatever you write | the field of real electrodes, as accurate as the solve | a spline fit to a field |
| Derivatives | closed form | nested `jacrev` | recursion | derivatives of the spline |
| Accuracy of high derivatives | exact | exact | exact | worse with each order, zero above the spline degree |
| Memory for many terms | one term only | grows steeply with n | almost flat | independent of the source |
| Learnable | B₀, a, k, voltage | round: any keyword of the function; multipole: none | `field.scale`, one or one per electrode | none |
| Saved as | parameters | the function's name, top-level functions only | the rings | the samples |
| Warns beyond the convergence radius | yes | no | yes | no |

**Against `from_axial_analytical`.** Both are exact, and the tests show that they trace alike. The difference is in what each one knows. Your import treats the profile as a black box, so it works for any formula, and autograd has to do the work: each extra derivative differentiates the whole record of the previous one. The ring field knows that every term is R^(−p), so it can use the recursion, but it can represent only such sums. For a short formula your import is still the right tool, and it can learn shape parameters, which the ring field cannot.

**Against the multipole import.** The conventions are the same: normal and skew strengths a_m and b_m of the scalar potential, given as a `(normal, skew)` pair. The ring version takes one `scale` for all harmonics together.

**Against `from_axial_samples`.** The table samples the example's axial potential every 0.1 mm (bore radius 2 mm) and compares the spline's derivatives with the ring sum, for |z| < 12 mm:

| Largest error, relative to the peak | n = 0 | n = 2 | n = 4 | n = 6 |
|---|---|---|---|---|
| default fit (degree 5, 10 samples per span) | 2 × 10⁻⁴ | 2 × 10⁻² | 0.3 | 1 |
| `interpolate=True` | 10⁻¹⁰ | 10⁻⁶ | 4 × 10⁻³ | 1 |

Order 3 for an electrostatic lens uses n = 4, and order 5 uses n = 6, which a degree-5 spline does not have. Finer samples or a higher degree help, but the ring sum avoids the question.

## Using it

```python
from em_ray_tracer.components import RoundFieldLens
from em_ray_tracer.fields import RingAxialField, Rings

# radius, z_ring: (N,); weight: (N, E), one column per electrode at 1 V
field = RingAxialField(
    Rings(radius, z_ring, weight), "electrostatic", half_extent=20e-3, scale=[0.0, -5e3, 0.0]
)
lens = RoundFieldLens(field, z=0.0)
```

On one thread the full example took about 80 s here and peaked at 1.2 GB. It gives f = 30.94 mm at −5 kV on a 10 kV beam, and learns −5057.95 V for f = 30 mm.

## Limits to keep in mind

- **The geometry is not learnable.** Radii, positions and weights are fixed buffers, and the numpy solve is outside the autograd graph. You can optimise voltages, but not a bore or a gap.
- **Learning `field.scale` frees every electrode,** including the grounded ones. To learn one voltage, build the field from that electrode's column alone, as the example does.
- **The potential must reach zero at both ends.** The taper multiplies the potential by a window, so an end that is not at 0 V gets a false lens there. An einzel lens with grounded outer tubes is fine. A lens with different voltages at its two ends is not. `from_axial_samples` checks this and raises an error; the ring fields and `from_axial_analytical` do not.
- **You need the ring charges.** A solver that only exports the potential or field at sample points cannot feed the ring fields. Use `from_axial_samples` for a round lens, or a 3D field map otherwise.
- **The example's solver is deliberately simple.** It handles thin coaxial tubes of one radius, with no dielectrics and no m ≥ 1 charge. Discs or cones need their own **G**, but the ring fields take the result in the same way.
- **The accuracy is that of the solve.** The derivatives are exact for the rings you pass in. Check a new geometry by refining the panels until the result you care about stops changing.

## Sources

- Code and docstrings at v0.2.0 (commit 020918f), and the description of [pull request 7](https://github.com/curiousbeams/em-ray-tracer/pull/7). The full-size timings are from that description and were not repeated.
- All other numbers come from small single-threaded runs made for this note. `tests/test_rings.py` passes (95 tests); the full test suite was not run.

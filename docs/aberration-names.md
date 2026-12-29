# Aberration names in other conventions

em-ray-tracer names the terms it fits after the aberration function χ they come from (see `aberrations/basis.py`). This page converts those names to the others in use: the polar C<sub>nm</sub> of wave-optics codes, the names of corrector work, the classical names of the third-order round-lens aberrations, and the four-index notation of aberration codes.

## The aberration function

A fit refers every term to the object-side slope ω = x′ + iy′ and the object position w = x + iy, both complex. The positions are measured where the fit is made, usually the Gaussian image. Each term is

χ = Re[c · norm · ω<sup>j</sup> ω̄<sup>k</sup> w<sup>l</sup> w̄<sup>m</sup>],

and its ray deviation is Δw = 2 ∂χ/∂ω̄. The coefficient c is complex, and it is real when the monomial is real (j = k and l = m). A real-valued coefficient is the isotropic part of an aberration. An imaginary part is the anisotropic aberration of a magnetic lens. Fit with `rotation="larmor"` to refer the coefficients to the frame of the Larmor rotation.

Two things change the numbers without changing the physics:

- **Object or image side.** `coefficients.rescaled(slope_scale=s)` refers a term of slope degree j + k − 1 to the slope s·ω, by dividing it by s<sup>j+k−1</sup>. With s the angular magnification, 1/|M| when the object and the image are at the same potential, this gives the image-side values: the image-side C30 is |M|³ times the fitted one.
- **Slopes or angles.** The fit uses slopes, ω = tan α, and wave-optics codes use angles. At small angles the two agree to third order in α. A nonzero lower-order term leaks into the higher ones, though: tan α = α + α³/3 + …, so a defocus C10 adds C10/3 to the C30 of the angle expansion.

## Axial aberrations

The axial terms are those of one object point (l = m = 0). em-ray-tracer writes them in the polar notation of wave-optics codes such as abTEM:

χ = Σ C<sub>nm</sub> α<sup>n+1</sup> cos(m(φ − φ<sub>nm</sub>)) / (n + 1),

where n is the order of the ray deviation and m the number of times the term repeats around the axis. `AberrationBasis.axial(order)` fits them as `C{n}{m}`, and `coefficients.to_polar()` returns C<sub>nm</sub> and φ<sub>nm</sub>.

Corrector work writes the same function as

χ = Re[½ ω ω̄ C1 + ½ ω̄² A1 + ω² ω̄ B2 + ⅓ ω̄³ A2 + ¼ (ω ω̄)² C3 + ω³ ω̄ S3 + ¼ ω̄⁴ A3 + ω³ ω̄² B4 + ω⁴ ω̄ D4 + ⅕ ω̄⁵ A4 + ⅙ (ω ω̄)³ C5 + ω⁴ ω̄² S5 + ω⁵ ω̄ R5 + ⅙ ω̄⁶ A5],

with complex coefficients. Matching the two term by term gives the last column of the table. The terms B, S, D and R carry ω more often than ω̄, the conjugate of em-ray-tracer's monomial, so their azimuths change sign. Check the convention of the source before comparing angles: some papers use the conjugate form.

| `em-ray-tracer` | Name | Corrector notation | Four-index j k l m | Conversion |
|---|---|---|---|---|
| `C10` | defocus | C1 | 1 1 0 0 | C1 = C10 |
| `C12` | two-fold astigmatism | A1 | 0 2 0 0 | A1 = C12 e<sup>2iφ12</sup> |
| `C21` | axial coma | B2 | 1 2 0 0 | B2 = (C21/3) e<sup>−iφ21</sup> |
| `C23` | three-fold astigmatism | A2 | 0 3 0 0 | A2 = C23 e<sup>3iφ23</sup> |
| `C30` | spherical aberration, Cs | C3 | 2 2 0 0 | C3 = C30 |
| `C32` | star aberration | S3 | 1 3 0 0 | S3 = (C32/4) e<sup>−2iφ32</sup> |
| `C34` | four-fold astigmatism | A3 | 0 4 0 0 | A3 = C34 e<sup>4iφ34</sup> |
| `C41` | fourth-order axial coma | B4 | 2 3 0 0 | B4 = (C41/5) e<sup>−iφ41</sup> |
| `C43` | three-lobe aberration | D4 | 1 4 0 0 | D4 = (C43/5) e<sup>−3iφ43</sup> |
| `C45` | five-fold astigmatism | A4 | 0 5 0 0 | A4 = C45 e<sup>5iφ45</sup> |
| `C50` | fifth-order spherical aberration | C5 | 3 3 0 0 | C5 = C50 |
| `C52` | fifth-order star aberration | S5 | 2 4 0 0 | S5 = (C52/6) e<sup>−2iφ52</sup> |
| `C54` | rosette aberration | R5 | 1 5 0 0 | R5 = (C54/6) e<sup>−4iφ54</sup> |
| `C56` | six-fold astigmatism | A5 | 0 6 0 0 | A5 = C56 e<sup>6iφ56</sup> |

abTEM's `defocus` is Δf = −C10, so a positive defocus there is an underfocus. abTEM also expects lengths in Å, where em-ray-tracer gives metres. A round lens has only the rotationally symmetric C10, C30, C50 and so on. The other terms come from misalignment, multipoles, or the lack of symmetry of a real column.

## Off-axial aberrations of a round lens

`AberrationBasis.round_lens(3)` fits the five third-order aberrations a rotationally symmetric system allows. It fits them to rays from several object points (`Rays.from_object_points`), as the deviation

Δw = C30 |ω|² ω + 2 c<sub>coma</sub> |ω|² w + c̄<sub>coma</sub> ω² w̄ + c<sub>ast</sub> ω̄ w² + c<sub>curv</sub> |w|² ω + c<sub>dist</sub> |w|² w.

| `em-ray-tracer` | Classical (Seidel) name | Four-index j k l m | Conversion | Anisotropic part (magnetic lens) |
|---|---|---|---|---|
| `C30` | spherical aberration | 2 2 0 0 | C30 = 4 c<sub>2200</sub> | none |
| `coma` | coma | 1 2 1 0 | c<sub>coma</sub> = c<sub>1210</sub> | anisotropic coma |
| `field_astigmatism` | astigmatism | 0 2 2 0 | c<sub>ast</sub> = 2 c<sub>0220</sub> | anisotropic astigmatism |
| `field_curvature` | field curvature | 1 1 1 1 | c<sub>curv</sub> = 2 c<sub>1111</sub> | none |
| `distortion` | distortion | 0 1 2 1 | c<sub>dist</sub> = c<sub>0121</sub> | spiral (anisotropic) distortion |

The coma term is not real, so for a complex coefficient its anisotropic part enters the second term with the opposite sign. `em_ray_tracer.theory.round_lens_eikonal` gives all five from the fourth-order eikonal, and `tests/test_field_aberrations.py` compares them with the fit.

## The four-index notation

Aberration codes index each term of χ by four exponents, as Re[c<sub>jklm</sub> ω<sup>j</sup> ω̄<sup>k</sup> w<sup>l</sup> w̄<sup>m</sup>]. `AberrationBasis.full(order)` fits every such term up to the given order, named `o{j}{k}w{l}{m}`. A term and its conjugate (k j m l) are the same term, so the basis keeps one of the two. Each term has:

- order j + k + l + m − 1;
- an azimuthal pattern that repeats |j − k| times around a cone of rays;
- growth across the field as the distance from the axis to the power l + m.

A rotationally symmetric system allows only terms with (j − k) + (l − m) = 0. For the axial terms, C<sub>nm</sub> e<sup>imφ<sub>nm</sub></sup> = (n + 1) c<sub>jk00</sub>, with n = j + k − 1 and m = k − j.

Every basis also has `shift`, which is j k l m = 0 1 0 0, the offset of the chief ray. Bases with object points add `magnification`, which is 0 1 1 0, the complex magnification. Chromatic terms are the same terms times δ<sup>c</sup>, with δ the relative energy deviation of the ray. They are named with the suffix `_d{c}`, as `C10_d1`, and add c to the order. A round lens fits C10_d1 = −|M| κ Cc, where Cc is the object-side chromatic aberration coefficient and κ = γ V / φ̂ at the object (`em_ray_tracer.theory.round_lens_integrals`).

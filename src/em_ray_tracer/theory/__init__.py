"""Reference results to check the ray tracer against: closed forms and aberration integrals.

Nothing here uses the tracer, its fields or its fits: only the physical constants, numpy and,
for the integrals, scipy (``pip install "em-ray-tracer[theory]"``). The tests compare the tracer
with these results, and the examples plot the comparison.

Round magnetic lenses (:mod:`em_ray_tracer.theory.round_lens`):

- ``GlaserProfile``: Glaser's bell-shaped field and its derivatives, optionally cut off;
- ``glaser_paraxial_ray`` and ``glaser_larmor_angle``: closed forms for the Glaser field;
- ``cs_integral``: spherical aberration from the third-order aberration integral;
- ``cs_by_tracing``: the same by tracing with exact kinematics, an independent route;
- ``round_lens_eikonal`` and ``round_lens_deviation``: all third-order aberrations of an
  off-axis object point, from the fourth-order eikonal.

Hexapole correctors (:mod:`em_ray_tracer.theory.hexapole`):

- ``hexapole_a2``: the three-fold astigmatism of one hexapole;
- ``rose_dc30`` and ``rose_dc30_profile``: the C30 that a Rose-type pair adds, for hard-edged
  and for sampled profiles;
- ``rose_strength``: the hexapole strength that cancels a given C30.
"""

from em_ray_tracer.theory.hexapole import (
    hexapole_a2 as hexapole_a2,
    rose_dc30 as rose_dc30,
    rose_dc30_profile as rose_dc30_profile,
    rose_strength as rose_strength,
)
from em_ray_tracer.theory.round_lens import (
    EIKONAL_TERMS as EIKONAL_TERMS,
    GlaserProfile as GlaserProfile,
    cs_by_tracing as cs_by_tracing,
    cs_integral as cs_integral,
    glaser_larmor_angle as glaser_larmor_angle,
    glaser_paraxial_ray as glaser_paraxial_ray,
    round_lens_deviation as round_lens_deviation,
    round_lens_eikonal as round_lens_eikonal,
)

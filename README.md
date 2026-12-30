# EM Ray Tracer

Differentiable electron ray tracing in torch. It supports various electron-optical systems using thin components, round field lenses, multipole field lenses and complete 3D FEM fields. Standard components such as Glaser and Schiske round lenses are included, custom components can be made by providing a sampled data set, an analytical function, or the outlines of round electrodes, which `fields.RoundBEM` solves with ring-charge boundary elements (`examples/use-showcase/bem_einzel_lens.py`).

Electrons are traced using fixed-step 4th order Runge-Kutta, or 5th order Dormand–Prince with fixed or adaptive steps, the equations of motions are either paraxial or non-paraxial with a specified order for the axial field expansion.
Aberration coefficients on an arbitrary basis are fitted from the traced rays, with their standard errors and, for rays with an energy spread, chromatic terms; the plane ideal for imaging can be found using a least RMS search on the found trajectory, and spot sizes are measured as RMS or FW50.
Components can be shifted and tilted under every solver.
Gradients flow through all systems of EM Ray Tracer, every result can be optimized with respect to any system parameters.
Stochastic Coulomb interactions in a field-free beam segment can be simulated separately (`em_ray_tracer.coulomb`).

## Install

```bash
pip install em-ray-tracer   # or: uv add em-ray-tracer
```

`em_ray_tracer.theory` holds reference results to check traced systems against, such as the aberration integrals of round lenses and the closed forms of a Rose hexapole corrector. It needs scipy: `pip install "em-ray-tracer[theory]"`.

For development, clone the repository and use [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-groups          # package + test and dev tools
uv run pytest                 # in parallel; -n0 for one process
uv run pytest --device cuda -n 8   # or mps (float32); --dtype float32 on any device
```

## Quick start

```python
from em_ray_tracer import (
    AberrationBasis,
    Aperture,
    ImagePlane,
    OpticalSystem,
    Plane,
    Rays,
    RayTracer,
    ThinLens,
)

system = OpticalSystem.from_components(
    ThinLens.from_focal_length(0.2, z=0.2, name="C1"),
    Aperture(radius=0.03, z=0.6),
    ThinLens.from_focal_length(0.07, z=0.8, name="C2"),
    Plane(z=1.2, name="detector"),
)
tracer = RayTracer.from_models(system, Rays.from_cone(semiangle=10e-3))

trace = tracer.trace(record=True)
z_image, magnification = tracer.gaussian_image()
coefs = tracer.fit_aberrations(AberrationBasis.axial(order=3), plane="detector")

system["C2"].learn("power")
tracer.optimize(ImagePlane(target=1.2), num_iters=10)
```

## Documentation

- [`examples/`](https://github.com/curiousbeams/em-ray-tracer/tree/main/examples): runnable scripts. `use-showcase/` has end-to-end examples, and `other-examples/` shorter ones on single features.
- [docs/architecture.md](https://github.com/curiousbeams/em-ray-tracer/blob/main/docs/architecture.md): how the package is built, and the conventions used throughout.
- [docs/roadmap.md](https://github.com/curiousbeams/em-ray-tracer/blob/main/docs/roadmap.md): what works, how it has been validated, and what is planned.
- [docs/comparison-temgym-advanced.md](https://github.com/curiousbeams/em-ray-tracer/blob/main/docs/comparison-temgym-advanced.md): the same rays traced with em-ray-tracer and TEMGYM Advanced, their convergence, and the time each takes.
- [docs/aberration-names.md](https://github.com/curiousbeams/em-ray-tracer/blob/main/docs/aberration-names.md): the fitted aberrations in the notations of wave-optics codes, corrector work, and aberration codes.
- [docs/contributing.md](https://github.com/curiousbeams/em-ray-tracer/blob/main/docs/contributing.md): setup, tests, and how to add components, fields, solvers and objectives.

## License

MIT, see [LICENSE](https://github.com/curiousbeams/em-ray-tracer/blob/main/LICENSE).

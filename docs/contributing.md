# Contributing

This page is for anyone changing the code: how to set up, where things live, the conventions the package keeps, and how to add a component, field, solver or objective. [architecture.md](architecture.md) explains the design behind them, and [roadmap.md](roadmap.md) lists the open work.

## Setup

The project uses [uv](https://docs.astral.sh/uv/):

```bash
uv sync --all-groups          # the package, plus test and dev tools
uv run pre-commit install     # ruff check --fix and ruff format on every commit
uv run pytest                 # the whole suite, one worker per core (pytest-xdist)
uv run pytest -n0 tests/test_optics.py   # one process, e.g. for a debugger or a single file
uv run pytest --device cuda -n 8   # or mps (float32); --dtype float32 on any device
```

Each worker opens its own CUDA context, so limit the workers on a GPU, especially on a machine with many cores.

The pre-commit hook aborts a commit whenever it reformats a file. Stage the reformatted files and commit again. CI runs `ruff check` and the test suite on Python 3.11 to 3.14.

## Where things live

| Path | What it holds |
|---|---|
| `rays.py` | `Rays`: the ray state `[x, x', y, y', delta]`, weights, and the factories (`from_cone`, `from_disk`, `from_object_points`, `principal`, …) |
| `transfer_map.py` | `TransferMap` (6×6 homogeneous first-order maps) and the closed-form maps of drifts, lenses, deflectors and translations |
| `components/` | `ComponentBase` and its subclasses: thin elements in `thin.py`, field lenses in `field_lenses.py` |
| `fields/` | Axial, multipole and 3D field profiles (analytic and sampled), their expansions off the axis, and the edge taper |
| `system.py` | `OpticalSystem` and the segments that solvers walk (`Gap`, `Element`, `FieldSpan`, `FieldPiece`) |
| `solvers/` | `TransferMatrixSolver`, `ODESolver` and its equations of motion, the integrators and their parameter dataclasses |
| `aberrations/` | Aberration bases, the least-squares fit, the image-rotation fit, and `AberrationCoefficients` |
| `optimize/` | Optimizer and scheduler parameters, the `OptimizerMixin`, and the objectives |
| `tracer.py` | `RayTracer`, which ties a system, rays and a solver together |
| `spot.py`, `coulomb.py`, `visualization.py` | Spot sizes (RMS, FW50), the Coulomb-interaction segment simulation, and plotting |
| `theory/` | Reference results computed without the tracer: closed forms and aberration integrals for round lenses, and a Rose-type hexapole corrector. They need scipy (`pip install "em-ray-tracer[theory]"`) |

To learn the code, read it in the order the modules depend on each other: `rays.py`, `transfer_map.py`, `components/base.py`, `components/thin.py`, `system.py`, `solvers/`, `aberrations/`, `optimize/` and `tracer.py`. The scripts in `examples/use-showcase/` then show it end to end, and those in `examples/other-examples/` show single features.

## Conventions

- **Units.** SI throughout: m, V and T, and slopes dx/dz rather than angles. `delta` is the fractional energy deviation from the beam voltage.
- **Precision and devices.** float64 by default. Code that builds tensors takes its dtype from `get_default_dtype()` and its device from the data it is given, so `set_default_dtype` and `.to(device)` work for every component.
- **Parameters.** Physical quantities are stored with `as_parameter`, which makes a frozen `nn.Parameter`. Users opt them in to optimization with `component.learn("name")`. Keep the graph from a stored parameter to every result: `float()`, `.item()` and `.detach()` belong only where no gradient is wanted, such as step sizes, the sorting of breakpoints and printing.
- **Entry points.** A plain `__init__` takes the parameters you would optimize, and classmethods convert from other forms (`ThinLens.from_focal_length`, `DoubleDeflector.from_excitations`).
- **Configuration.** Solver, integrator, optimizer and scheduler settings are dataclasses with a `parse_dict`, so a config can also be a plain dict.
- **Docstrings** say what a function returns and in which units, and name the test that checks any physics claim they make.
- **Style.** ruff with a line length of 99. Commit messages are short and lowercase, and say what changed (`let thin components sit inside multipole fields`).

## Tests

Every physics result is tested against something independent of the code path that produced it:
- a closed form or an aberration integral from `em_ray_tracer.theory` (`test_closed_forms.py`, `test_C30_matches_theory.py`, `test_field_aberrations.py`, `test_aberration_integrals.py`; `test_theory.py` checks the references themselves), or an exact field solution (`test_round_bem.py`);
- another solver (`test_overlap.py` traces the same systems with `ODESolver` and `TransferMatrixSolver`);
- another tracer (`tests/temgym_advanced/` compares rays with those of TEMGYM Advanced, stored next to the scripts that made them; see [comparison-temgym-advanced.md](comparison-temgym-advanced.md));
- a symmetry (a scaled lens, a rotated multipole, a shifted lens against shifted rays).

Some practicalities:
- Mark tests whose tolerances only float64 meets with `@pytest.mark.float64`. They are skipped when the suite runs in float32.
- Tests build their tensors on torch's default device, so `--device` moves the whole suite. Don't pass `device="cpu"` in a test.
- Compiled steps (`RK4(compile=True)`) are compared with eager ones in `test_compile.py`, where a step that falls back to eager fails the test. New equations of motion compile once they return a `Kernel` from `kernel()`: a pure right-hand side that reads only its arguments, as `ParaxialEquations` and `NonParaxialEquations` do. A new field profile needs nothing, since its expansion is what is compiled.
- To check gradients, treat the system as a pure function of its parameters with `torch.func.functional_call(system, {"components.L1.power": p}, (rays,))` and run `torch.autograd.gradcheck`, as `test_optimize.py` does. Parameters are named `components.<component name>.<parameter>`.
- Tolerances should follow from the numerics: an RK4 error falls as dz⁴, a Dormand–Prince error as dz⁵ with equal steps and roughly as `rtol` with adaptive ones, and a linearization by principal rays as `r_interest`². Say in a comment why a tolerance is what it is.
- Keep tests fast: most take well under a second, and the whole suite runs in about 20 s on a laptop. Use the coarsest step that still passes at twice its value. A test that compares two traces with the same discretization, or autograd against finite differences of the same trace, does not need a fine step at all. Use equal steps for finite differences: adaptive ones change with the parameter, which autograd leaves out.

## Adding things

- **A component.** Subclass `ComponentBase`. Store physical quantities with `as_parameter`, list the constructor arguments in `config_fields` so that `OpticalSystem.to_config()` round-trips, and implement `local_transfer_map(order, voltage)`, the map in the component's own aligned frame. The base class adds misalignment. Override `apply(rays)` for anything that is not a polynomial map (`Aperture`, `Biprism`), and `thin_parts()` for an extended component made of thin actions (`DoubleDeflector`).
- **A field profile.** Subclass `AxialField` (round lenses) or `MultipoleField` in `fields/base.py`, and implement `derivative`, which returns the n-th z-derivative of the profile, and `z_range`, where it starts and ends in its own z. A profile that is symmetric about its own z = 0 can define `half_extent` instead. The taper is measured from `z_centre`, by default the middle of the range; override it if the field sits elsewhere in its range. Give closed-form derivatives where you can, and test them against autograd (`test_multipole.py::test_derivative_matches_autograd`). List its constructor arguments in `config_fields`, so that a lens holding it can be saved. If its derivatives can be trusted two orders beyond those of the trace, set `estimates_error = True`, so that the solver can check its off-axis expansion (`field_tolerance`). An axial profile that is itself a fit can do so if it has `refits`, as `SampledAxialField` has. Wrap the profile in a `RoundFieldLens` or `MultipoleFieldLens`, which adds placement, misalignment and the taper.
- **A solver.** Subclass `SolverBase` and implement `propagate(component, rays)` for thin elements and `cross(span, rays)` for `FieldSpan` and `FieldPiece` segments. The shared `trace` loop does the rest. Then add a `SolverParams` dataclass and a `case` in `SolverBase.from_params`.
- **Equations of motion.** Subclass `EquationsOfMotion`, set `f(z, state, index)` in `bind`, and implement `tabulate(z)`, which stores the coefficients at the given z so that `f` can read them at row `index`. The solver calls it with the z of all stages of the integrator. Without a table `index` is None, and `f` computes them at its own z. Adaptive steps also need the fields that `bind` was given, as `field_component`.
- **An objective.** Subclass `Objective` (a dataclass) and implement `loss(evaluation)`. Read everything through the `Evaluation`: `evaluation.rays(plane)`, `.trace`, `.gaussian_image`, `.focal_length` and `.aberrations(basis, plane)`. It computes each quantity on first use and shares it between the objectives of one loss, and it traces rays only if an objective asks for them.

## Examples

Examples are scripts, run from the repository root (`uv run python examples/use-showcase/sem_two_condenser.py`). They should run in a minute or two, and show their figures unless given an output path. If a change to the API breaks one, fix it in the same commit.

## Releasing

Releases go to [PyPI](https://pypi.org/project/em-ray-tracer/) from GitHub, through trusted publishing, so no API token is stored anywhere.

1. Bump the version with `uv version --bump patch` (or `minor`, or `major`), which updates `pyproject.toml` and `uv.lock`, and commit it.
2. Once that commit is on main, publish a GitHub release from main whose tag is the new version with a `v` in front, such as `v0.1.1`.
3. The release workflow (`.github/workflows/release.yml`) checks that the tagged commit is on main and that the tag matches the version, builds the sdist and the wheel, and imports the wheel.
4. A reviewer of the `pypi` environment approves the upload, and the workflow uploads both files.

Release tags (`v*`) cannot be moved or deleted once they are pushed, except by an admin.

`em_ray_tracer.__version__` reads the installed version, and `tests/test_version.py` checks that it matches `pyproject.toml`.

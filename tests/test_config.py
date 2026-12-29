"""Entry points: config dataclasses, dict parsing, system round trips, ray constructors."""

import math
import warnings

import pytest
import torch

from em_ray_tracer import (
    Aperture,
    Deflector,
    DoubleDeflector,
    IntegratorParams,
    ODESolver,
    OpticalSystem,
    OptimizerParams,
    Plane,
    Rays,
    RayTracer,
    RoundFieldLens,
    SchedulerParams,
    SolverBase,
    SolverParams,
    ThinLens,
    TransferMatrixSolver,
)
from em_ray_tracer.system import Element


def test_solver_params_parse_and_build():
    params = SolverParams.parse_dict(
        {"name": "paraxial", "integrator": {"name": "rk4", "dz": 1e-6}}
    )
    assert params == SolverParams.Paraxial(integrator=IntegratorParams.RK4(dz=1e-6))
    solver = SolverBase.from_params(params)
    assert isinstance(solver, ODESolver) and solver.integrator.dz == 1e-6

    tm = SolverBase.from_params({"name": "transfer_matrix", "order": 1})
    assert isinstance(tm, TransferMatrixSolver) and tm.order == 1


def test_dopri45_defaults_and_field_order():
    """The settings by position, in the order they are documented, are the defaults."""
    dopri45 = IntegratorParams.DormandPrince45
    assert dopri45() == dopri45(1e-4, False, 1e-10, 1e-14, None, False)


@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
def test_dopri45_can_be_configured(solver):
    config = {"name": solver, "integrator": {"name": "dopri45", "dz": 1e-6, "checkpoint": 20}}
    expected = IntegratorParams.DormandPrince45(dz=1e-6, checkpoint=20)
    assert SolverBase.from_params(config).integrator == expected


def test_the_field_tolerance_can_be_configured():
    def tolerance(**config):
        solver = SolverBase.from_params({"name": "nonparaxial", **config})
        return solver.equations.field_tolerance

    assert tolerance() == ODESolver.nonparaxial().equations.field_tolerance == 0.01
    assert tolerance(field_tolerance=1e-3) == 1e-3
    assert tolerance(field_tolerance=None) is None


def test_equal_steps_ignore_the_settings_of_adaptive_steps():
    """Without an error or a warning, so that ``adaptive`` alone switches between the two."""
    system = OpticalSystem.from_components(RoundFieldLens.glaser(B0=0.05, a=1e-3, z=0.0))
    rays = Rays.from_cone(1e-3, n_azimuthal=4, n_shells=1, z=-1e-2, voltage=1e4)

    def final(**unused):
        config = {"name": "dopri45", "dz": 1e-3, "adaptive": False, **unused}
        solver = SolverBase.from_params({"name": "paraxial", "integrator": config})
        return solver.trace(system, rays, z_end=1e-2).final.state

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert torch.equal(final(rtol=1e-2, atol=1.0, dz_max=1e-5), final())


UNSUPPORTED_INTEGRATORS = [IntegratorParams.VelocityVerlet(), IntegratorParams.Boris()]


@pytest.mark.parametrize("integrator", UNSUPPORTED_INTEGRATORS, ids=lambda i: i._name)
@pytest.mark.parametrize("build", [ODESolver.paraxial, ODESolver.nonparaxial])
def test_unsupported_integrator_raises_when_the_solver_is_built(build, integrator):
    """And names the integrators that do work."""
    with pytest.raises(
        NotImplementedError, match=rf"{type(integrator).__name__}.*RK4.*DormandPrince45"
    ):
        build(integrator=integrator)


@pytest.mark.parametrize("bad", [0.0, -1e-4, math.nan])
@pytest.mark.parametrize("name", ["dz", "dz_max"])
def test_a_step_that_is_not_positive_raises_when_the_solver_is_built(name, bad):
    """Only for adaptive steps: equal ones ignore ``dz_max``."""
    with pytest.raises(ValueError, match=rf"{name}.*positive"):
        ODESolver.paraxial(IntegratorParams.DormandPrince45(adaptive=True, **{name: bad}))
    ODESolver.paraxial(IntegratorParams.DormandPrince45(dz_max=bad))


@pytest.mark.parametrize("integrator", ["velocity_verlet", "boris"])
@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
def test_unsupported_integrator_in_a_config_raises_when_the_tracer_is_built(solver, integrator):
    """Before any ray is traced, and without a field in the system to trip over."""
    system = OpticalSystem.from_components(ThinLens(power=1.0, z=1.0))
    config = {"name": solver, "integrator": {"name": integrator}}
    with pytest.raises(NotImplementedError, match="ODESolver cannot integrate with"):
        RayTracer.from_models(system, Rays.principal(), solver=config)


def test_lorentz_solver_raises_and_names_the_alternatives():
    with pytest.raises(NotImplementedError, match="Lorentz.*NonParaxial"):
        SolverBase.from_params(SolverParams.Lorentz())


@pytest.mark.parametrize("solver", ["paraxial", "nonparaxial"])
def test_rk4_is_the_default_integrator_and_can_be_configured(solver):
    assert SolverBase.from_params({"name": solver}).integrator == IntegratorParams.RK4()
    config = {"name": solver, "integrator": {"name": "rk4", "dz": 1e-6, "checkpoint": True}}
    expected = IntegratorParams.RK4(dz=1e-6, checkpoint=True)
    assert SolverBase.from_params(config).integrator == expected


def test_optimizer_and_scheduler_params_parse():
    assert OptimizerParams.parse_dict({"type": "Adam", "lr": 0.1}) == OptimizerParams.Adam(lr=0.1)
    assert SchedulerParams.parse_dict({}) == SchedulerParams.NoneScheduler()
    with pytest.raises(ValueError, match="Unknown"):
        OptimizerParams.parse_dict({"name": "rmsprop"})


def test_system_config_roundtrip():
    system = OpticalSystem.from_components(
        ThinLens(power=0.5, z=1.0, rotation=0.1, name="C1"),
        Deflector((1e-3, -2e-3), z=1.5, kind="electrostatic"),
        DoubleDeflector((1e-3, 0.0), z=2.0, z_2=2.1, pivot=2.5, beam_shift=(0.0, 2e-5)),
        Aperture(radius=1e-3, z=2.2, shift=(1e-4, 0.0), edge_width=1e-5),
        Plane(z=3.0, name="detector"),
    )
    rebuilt = OpticalSystem.from_config(system.to_config())
    assert rebuilt.names == system.names
    torch.testing.assert_close(
        rebuilt.transfer_map(0.0, 3.0, voltage=200e3).matrix,
        system.transfer_map(0.0, 3.0, voltage=200e3).matrix,
    )


def test_names_are_unique_and_generated():
    system = OpticalSystem.from_components(ThinLens(power=1, z=1), ThinLens(power=1, z=2))
    assert system.names == ["ThinLens0", "ThinLens1"]
    with pytest.raises(ValueError, match="already exists"):
        system.add(ThinLens(power=1, z=3, name="ThinLens0"))


class _Slab(Deflector):
    """A test-only extended map component that can't be split into thin parts."""

    @property
    def z_end(self) -> torch.Tensor:
        return self.z + 1.0


def test_overlapping_an_unsplittable_extended_component_raises():
    system = OpticalSystem.from_components(_Slab((0.0, 0.0), z=1.0), ThinLens(power=1.0, z=1.5))
    with pytest.raises(ValueError, match="Overlapping"):
        system.segments(0.0)
    with pytest.raises(ValueError, match="straddles"):
        system.segments(1.5, 3.0)
    # nothing inside it: crossed whole, as one element
    system.remove("ThinLens0")
    assert sum(isinstance(s, Element) for s in system.segments(0.0)) == 1


def test_ray_constructors():
    cone = Rays.from_cone(semiangle=1e-2, n_azimuthal=8, n_shells=3)
    assert cone.state.shape == (24, 5)
    assert cone.slope.abs().max().item() == pytest.approx(torch.tan(torch.tensor(1e-2)).item())
    assert Rays.from_state(torch.zeros(3, 4)).state.shape == (3, 5)
    assert Rays.from_object_points(torch.zeros(2, 2), 1e-2, 8, 3).num_rays == 48
    assert bool(cone.alive.all()) and cone.weight.shape == (24,)


def test_principal_rays_trace_out_the_matrix_columns():
    system = OpticalSystem.from_components(
        ThinLens(power=0.7, z=1.0, rotation=0.3), Deflector((1e-3, 0.0), z=1.2)
    )
    trace = TransferMatrixSolver().trace(system, Rays.principal(), z_end=2.0)
    linear = trace.transfer_map.linear
    offset = trace.transfer_map.offset
    torch.testing.assert_close(trace.final.state - offset, linear.T)


def test_parameters_are_named_by_component():
    system = OpticalSystem.from_components(
        ThinLens(power=1, z=5, name="C2"), ThinLens(power=1, z=1, name="C1")
    )
    assert "components.C1.power" in dict(system.named_parameters())
    assert system.names == ["C2", "C1"]  # insertion order
    assert system[0].name == "C1"  # integer index: position along z
    system.remove("C2")
    assert system.names == ["C1"]
    for bad in ["", "a.b", "keys"]:
        with pytest.raises(ValueError, match="component name"):
            system.add(ThinLens(power=1, z=2, name=bad))

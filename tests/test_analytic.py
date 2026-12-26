import pytest
import torch

from em_ray_tracer.components.field_lenses import RoundFieldLens
from em_ray_tracer.constants import get_default_dtype

pytestmark = pytest.mark.float64  # closed-form derivatives and finite differences

# --- General setup ---
ORDERS = [0, 1, 2, 3, 4]
GLASER = dict(B0=0.1, a=4e-3)
SCHISKE = dict(k=0.5, a=4e-3, voltage=1e4)
VOLTAGE = 1e4
z0 = -4e-3
z_space = torch.linspace(-10 * 4e-3, 10 * 4e-3, 100, dtype=get_default_dtype())


def glaser_profile(B0, a):
    def B(z):
        return B0 / (1 + (z / a) ** 2)

    return B


def schiske_profile(k, a, voltage):
    def phi(z):
        return -voltage * k**2 / (1 + (z / a) ** 2)

    return phi


# --- initial calculation ---
glaser = RoundFieldLens.glaser(**GLASER, z=z0)
b = glaser_profile(**GLASER)
b_analyt = RoundFieldLens.from_axial_analytical(
    axial=b, fieldkind="magnetic", z=z0, half_extent=10 * 4e-3
)

schiske = RoundFieldLens.schiske(**SCHISKE, z=z0)
phi = schiske_profile(**SCHISKE)
phi_analyt = RoundFieldLens.from_axial_analytical(
    axial=phi, fieldkind="electrostatic", z=z0, half_extent=10 * 4e-3
)


@pytest.mark.parametrize("order", ORDERS)
def test_schiske(order):
    ana = phi_analyt.axial_derivative(order, z_space)
    base = schiske.axial_derivative(order, z_space)
    torch.testing.assert_close(ana, base)


@pytest.mark.parametrize("order", ORDERS)
def test_glaser(order):
    ana = b_analyt.axial_derivative(order, z_space)
    base = glaser.axial_derivative(order, z_space)
    torch.testing.assert_close(ana, base)


def glaser_with_parameters(z, B0=0.1, a=4e-3):
    return B0 / (1 + (z / a) ** 2)


def test_keyword_arguments_become_parameters():
    lens = RoundFieldLens.from_axial_analytical(
        glaser_with_parameters,
        "magnetic",
        z=0.0,
        half_extent=lambda a, **_: 10 * a,
        params={"a": 3e-3},
    )
    assert dict(lens.field.params.items()).keys() == {"B0", "a"}
    assert lens.field.half_extent == pytest.approx(3e-2)
    reference = RoundFieldLens.glaser(B0=0.1, a=3e-3, z=0.0)
    torch.testing.assert_close(
        lens.axial_derivative(2, z_space), reference.axial_derivative(2, z_space)
    )
    assert not any(p.requires_grad for p in lens.parameters())
    lens.field.learn("B0")
    lens.learn("field.params.a")
    assert set(lens.learnable) == {"field.params.B0", "field.params.a"}
    lens.field.freeze()
    assert not lens.learnable
    with pytest.raises(KeyError, match="has"):
        lens.field.learn("k")
    with pytest.raises(TypeError, match="no keyword"):
        RoundFieldLens.from_axial_analytical(
            glaser_with_parameters, "magnetic", z=0.0, half_extent=0.04, params={"k": 1.0}
        )


def test_gradients_reach_every_parameter():
    """d(final x)/d(B0, a) through a paraxial trace agrees with central differences."""
    from em_ray_tracer import OpticalSystem, Plane, Rays
    from em_ray_tracer.solvers.ode import ODESolver
    from em_ray_tracer.solvers.params import IntegratorParams

    # autograd and the differences below see the same discretization, so dz can be coarse
    solver = ODESolver.paraxial(IntegratorParams.RK4(dz=1e-4))
    rays = Rays.from_state(
        torch.tensor([[1e-4, 0, 0, 0]], dtype=get_default_dtype()), z=-0.05, voltage=VOLTAGE
    )

    def lens_with(**params):
        return RoundFieldLens.from_axial_analytical(
            glaser_with_parameters, "magnetic", z=0.0, half_extent=0.04, params=params
        )

    def final_x(lens):
        system = OpticalSystem.from_components(lens, Plane(z=0.05, name="end"))
        return solver.trace(system, rays).planes["end"].x[0]

    lens = lens_with().learn("field.params.B0", "field.params.a")
    grads = torch.autograd.grad(final_x(lens), [lens.field.params["B0"], lens.field.params["a"]])
    for (name, value, h), grad in zip((("B0", 0.1, 1e-6), ("a", 4e-3, 1e-9)), grads):
        with torch.no_grad():
            up, down = (
                final_x(lens_with(**{name: value + h})),
                final_x(lens_with(**{name: value - h})),
            )
        torch.testing.assert_close(grad, (up - down) / (2 * h), rtol=1e-5, atol=0)

"""Guards: rays where the off-axis expansion is inaccurate or beyond its convergence radius, rays
that no adaptive step is short enough for, an image rotation fitted far from the Larmor angle, and
an optimizer step to non-finite values."""

import ast
import math
import re
import warnings

import pytest
import torch

from em_ray_tracer import (
    AberrationBasis,
    Aperture,
    MultipoleFieldLens,
    ODESolver,
    OpticalSystem,
    OptimizerParams,
    Plane,
    Rays,
    RayTracer,
    RoundFieldLens,
    ThinLens,
    Transmission,
)
from em_ray_tracer.constants import (
    ETA,
    get_default_dtype,
    relativistic_potential,
    set_default_dtype,
)
from em_ray_tracer.fields.rings import RingAxialField, RingMultipoleField, Rings
from em_ray_tracer.solvers.ode import _error_ratio
from em_ray_tracer.solvers.params import IntegratorParams

A = 1e-3


def caught(action) -> list[str]:
    """The warnings, which name a line in this file and not one in the package."""
    with warnings.catch_warnings(record=True) as found, torch.no_grad():
        warnings.simplefilter("always")
        action()
    assert all(w.filename == __file__ for w in found)
    return [str(w.message) for w in found]


def trace_ray(
    height, shift=(0.0, 0.0), paraxial=False, method=IntegratorParams.RK4, lens=None, **settings
):
    """``settings`` go to ``ODESolver.nonparaxial``, which here warns above 1%."""
    lens = lens or RoundFieldLens.glaser(B0=0.05, a=A, z=0.0, shift=shift)
    system = OpticalSystem.from_components(lens, Plane(z=10 * A, name="end"))
    state = torch.zeros(1, 5)
    state[0, 0] = height
    rays = Rays.from_state(state, z=-10 * A, voltage=1e4)
    integrator = method(dz=A / 20)
    solver = (
        ODESolver.paraxial(integrator)
        if paraxial
        else ODESolver.nonparaxial(
            **({"integrator": integrator, "field_tolerance": 0.01} | settings)
        )
    )
    return lambda: RayTracer.from_models(system, rays, solver=solver).trace()


METHODS = pytest.mark.parametrize(
    "method",
    [IntegratorParams.RK4, IntegratorParams.DormandPrince45],
    ids=lambda method: method._name,
)


@METHODS
def test_rays_beyond_the_convergence_radius_warn(method):
    """A Glaser lens's series converges within |z - ia|, a at its centre."""
    (message,) = caught(trace_ray(1.5 * A, method=method))
    assert "1.5 times the convergence radius" in message and "RoundFieldLens" in message
    # the ray closes in on the axis, so r / |z - ia| peaks a little before the centre: at -0.008 mm
    z = re.search(r"r = 1\.5 mm, z = (-?[\d.]+) mm", message)
    assert z is not None and abs(float(z[1])) <= 0.01 and "within r = 1 mm" in message
    assert caught(trace_ray(0.9 * A, method=method, field_tolerance=None)) == []
    assert caught(trace_ray(1.5 * A, paraxial=True, method=method)) == []  # linear in r: no series


@METHODS
def test_the_radius_is_measured_from_the_field_s_own_axis(method):
    assert len(caught(trace_ray(0.0, shift=(1.2 * A, 0.0), method=method))) == 1
    assert caught(trace_ray(1.2 * A, shift=(1.2 * A, 0.0), method=method)) == []


def bell(z, B0=0.05, a=A):
    return B0 / (1 + (z / a) ** 2)


def analytical(half_extent=10 * A, z=0.0, **kwargs):
    return RoundFieldLens.from_axial_analytical(
        bell, "magnetic", z=z, half_extent=half_extent, **kwargs
    )


def sampled(spacing=A / 40, B0=0.05, noise=0.0, extent=10 * A, **kwargs):
    """The bell from samples ``spacing`` apart, with random errors of ``noise`` times its peak."""
    n = round(extent / spacing)
    z = torch.arange(-n, n + 1, dtype=get_default_dtype()) * spacing
    gen = torch.Generator().manual_seed(0)  # drawn on the CPU: the same errors on any device
    errors = torch.randn(len(z), generator=gen, dtype=torch.float32, device="cpu").to(z)
    return RoundFieldLens.from_axial_samples(
        z,
        bell(z, B0=B0) + noise * B0 * errors,
        kind_set="magnetic",
        z=0.0,
        grounded_check=False,
        **kwargs,
    )


STEPS = [
    IntegratorParams.RK4(dz=A / 20),
    IntegratorParams.DormandPrince45(dz=A / 20),
    IntegratorParams.DormandPrince45(adaptive=True, rtol=1e-8),
]


@pytest.mark.parametrize("steps", STEPS, ids=["rk4", "dopri45", "adaptive"])
@pytest.mark.parametrize(
    "make", [None, analytical, sampled], ids=["glaser", "analytical", "sampled"]
)
def test_an_inaccurate_expansion_warns_with_its_error(make, steps):
    """At the centre of the lens the first term left out at order 3 is 3/8 (r/a)^4 of B0."""

    def messages(height, **settings):
        lens = make and make(name="bell")
        return caught(trace_ray(height * A, lens=lens, integrator=steps, **settings))

    (message,) = messages(0.5)  # 3/8 / 16
    assert "error of about 2.3% (field_tolerance = 1%)" in message
    assert "stops at order 3" in message and "r = 0.499 mm, z = " in message
    assert ("bell" if make else "RoundFieldLens") in message and "tapered" not in message
    assert messages(0.35) == []  # 0.56%
    assert messages(0.5, field_tolerance=0.03) == []
    assert len(messages(0.35, field_tolerance=0.005)) == 1


def test_a_higher_order_lowers_the_error():
    """5/16 (r/a)^6 at order 5: 0.49% at r = a/2, against 2.3% at order 3."""
    assert caught(trace_ray(0.5 * A, expansion_order=5)) == []


def test_only_a_known_radius_replaces_the_error():
    """A function does not know its radius, so without a tolerance nothing is said beyond it."""
    (glaser,) = caught(trace_ray(1.5 * A))
    (function,) = caught(trace_ray(1.5 * A, lens=analytical()))
    assert "convergence radius" in glaser and "field_tolerance" not in glaser
    assert "field_tolerance" in function
    assert len(caught(trace_ray(1.5 * A, field_tolerance=None))) == 1
    assert caught(trace_ray(1.5 * A, lens=analytical(), field_tolerance=None)) == []


def percentages(message):
    """Those in a warning, besides the tolerance."""
    return re.findall(r"[\d.e+]+%", message.replace("(field_tolerance = 1%)", ""))


@pytest.mark.parametrize("order", [1, 3, 5])
@pytest.mark.parametrize("make", [analytical, sampled], ids=["analytical", "sampled"])
def test_terms_that_grow_give_no_percentage(make, order):
    """At the centre of the bell the longitudinal terms go as (r/a)^(2k) times 1, 1/2, 3/8, 5/16
    and 35/128. So at 1.8a the first one left out is larger than the last one kept at each of
    these orders, and at 0.9a it is smaller, although the error is above 10% there."""
    (message,) = caught(trace_ray(1.8 * A, lens=make(name="bell"), expansion_order=order))
    assert f"not converging at order {order} (field_tolerance = 1%)" in message
    assert "bell" in message and "r = 1.8 mm, z = " in message
    assert "the first terms left out are larger than the last ones kept" in message
    assert percentages(message) == []
    (message,) = caught(trace_ray(0.9 * A, lens=make(), expansion_order=order))
    assert "field error of about" in message and percentages(message)


@pytest.mark.float64  # which spline is best depends on the rounding of the samples
@pytest.mark.parametrize("noise, height, order", [(1e-3, 2.0, 3), (1e-3, 2.0, 5), (1e-2, 0.9, 5)])
def test_noisy_samples_give_no_percentage_above_100(noise, height, order):
    """Far out the splines through them differ by many times the field. So whether the terms grow
    is not known either, as in the last case, which is within the radius of the bell."""
    (message,) = caught(trace_ray(height * A, lens=sampled(noise=noise), expansion_order=order))
    assert "more than 100%" in message and "not converging" not in message
    assert all(float(number[:-1]) <= 100 for number in percentages(message))


def test_the_error_is_measured_from_the_field_s_own_axis():
    lens = dict(lens=analytical(shift=(0.6 * A, 0.0)))
    assert len(caught(trace_ray(0.0, **lens))) == 1
    assert caught(trace_ray(0.6 * A, **lens)) == []


@pytest.mark.parametrize("paraxial, height", [(True, 0.5), (False, 0.1)])
def test_no_error_warning_without_an_error(paraxial, height):
    assert caught(trace_ray(height * A, lens=analytical(), paraxial=paraxial)) == []
    unpowered = analytical(params={"B0": 0.0})
    assert caught(trace_ray(0.9 * A, lens=unpowered)) == []


def test_electrostatic_fields_warn_too():
    ring = RingAxialField(Rings([A], [0.0], [1.0]), "electrostatic", 10 * A, scale=0.1)
    for lens in (
        RoundFieldLens.schiske(k=0.3, a=A, voltage=1e4, z=0.0),
        RoundFieldLens(ring, z=0.0),
    ):
        (message,) = caught(trace_ray(0.7 * A, lens=lens))
        assert "field error" in message
        assert caught(trace_ray(0.15 * A, lens=lens)) == []


def test_the_taper_is_named_where_it_causes_the_error():
    """Cut off at 3a, the bell is tapered from 1.8a on, over little more than its half-width."""
    (message,) = caught(trace_ray(0.35 * A, lens=analytical(half_extent=3 * A, name="short")))
    assert "short is tapered to zero there" in message and "a larger extent" in message
    (message,) = caught(trace_ray(1.2 * A, lens=analytical(half_extent=3 * A, name="short")))
    assert "not converging" in message
    assert "short is tapered to zero there" in message and "a larger extent" in message


def crossing(*lenses, height, start, field_tolerance=0.01):
    system = OpticalSystem.from_components(*lenses, Plane(z=30 * A, name="end"))
    state = torch.zeros(1, 5)
    state[0, 0] = height
    rays = Rays.from_state(state, z=start, voltage=1e4)
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=A / 20), field_tolerance)
    return caught(lambda: RayTracer.from_models(system, rays, solver=solver).trace())


def test_a_weak_tail_is_compared_with_the_whole_lens():
    """At z = 3a the estimate is some 10% of the field there, but below 1% of the peak."""
    assert crossing(analytical(), height=1.2 * A, start=4 * A) == []


def test_overlapping_lenses_are_judged_by_their_summed_field():
    """Two bells on top of each other with opposite fields leave a weak field and a small error,
    also if one is sampled."""
    strong, weaker = analytical(name="one"), analytical(name="two", params={"B0": -0.04})
    (message,) = crossing(strong, height=0.5 * A, start=-10 * A)
    assert "one" in message
    assert crossing(strong, weaker, height=0.5 * A, start=-10 * A) == []
    assert crossing(strong, sampled(B0=-0.04), height=0.5 * A, start=-10 * A) == []
    (message,) = crossing(strong, sampled(name="three"), height=0.5 * A, start=-10 * A)
    assert "one, three" in message


def test_the_recommended_spline_is_for_the_sampled_lens():
    """Next to a lens that has none."""
    exact, few = analytical(name="exact"), sampled(A / 10, name="few")
    (message,) = crossing(exact, few, height=0.05 * A, start=-10 * A)
    assert recommended(message)
    assert "} for few\n" in message and "for exact" not in message


def recommended(message):
    """The ``B_kwargs`` in a warning."""
    return ast.literal_eval(re.search(r"B_kwargs=(\{.*?\})", message)[1])


def test_a_spline_that_misses_the_samples_warns_at_any_height():
    """With ten samples per knot span, a tenth of the half-width apart, the default spline is off
    by 2.5% of the peak on the axis already. One through every sample is not, nor is the one that
    the warning recommends. Farther out that leaves the error of the expansion."""
    few = dict(spacing=A / 10, name="few")
    (message,) = caught(trace_ray(0.05 * A, lens=sampled(**few)))
    assert "error of about 2.6%" in message and "the spline through the samples\n" in message
    assert "stops at order" not in message
    through = sampled(**few, B_kwargs={"interpolate": True})
    assert caught(trace_ray(0.05 * A, lens=through)) == []
    (message,) = caught(trace_ray(0.5 * A, lens=through))
    assert "stops at order 3" in message and "spline" not in message

    (message,) = caught(trace_ray(0.5 * A, lens=sampled(**few)))
    better = sampled(**few, B_kwargs=recommended(message))
    assert "Then:      an error of about 2.3%, as the expansion stops at order 3" in message
    assert caught(trace_ray(0.05 * A, lens=better)) == []
    (message,) = caught(trace_ray(0.5 * A, lens=better))
    assert "error of about 2.2%" in message and "spline" not in message


def test_a_spline_that_follows_the_noise_warns():
    """Until it has fewer knots, as the warning recommends."""
    noisy = dict(spacing=A / 200, noise=1e-3, extent=8 * A)
    (message,) = caught(trace_ray(0.3 * A, lens=sampled(**noisy)))
    assert "spline through the samples" in message
    better = recommended(message)
    assert better["n_spans"] < 3201 // 10  # the spans of the default window
    assert caught(trace_ray(0.3 * A, lens=sampled(**noisy, B_kwargs=better))) == []


def test_no_spline_is_recommended_without_a_clear_gain():
    """The error is too large by any of the splines, but which one is best the noise hides."""
    (message,) = caught(trace_ray(0.4 * A, lens=sampled(A / 50, noise=1e-2)))
    assert "spline through the samples" in message
    assert "no other spline is clearly better" in message and "B_kwargs" not in message


def test_the_estimate_itself_is_compared_with_the_tolerance():
    """1.8% +- 0.8%, so a tolerance of 1.4% warns although the error could be below it."""
    noisy = dict(spacing=A / 50, noise=5e-4)
    (message,) = caught(trace_ray(0.5 * A, lens=sampled(**noisy), field_tolerance=0.014))
    assert "error of about 1.8% ± 0.8% (field_tolerance = 1.4%)" in message
    assert caught(trace_ray(0.5 * A, lens=sampled(**noisy), field_tolerance=0.022)) == []


def test_samples_that_can_not_tell_warn_of_that():
    """The noise leaves too much open for either verdict; nine samples leave nothing to compare."""
    (message,) = caught(trace_ray(0.4 * A, lens=sampled(A / 10, noise=1e-2, name="vague")))
    assert "field error unknown" in message and "vague" in message
    assert "other B_kwargs do not help" in message
    (message,) = caught(trace_ray(0.4 * A, lens=sampled(2.5 * A, B_kwargs={"window_size": 6})))
    assert "too few samples" in message
    assert caught(trace_ray(0.4 * A, lens=sampled(A / 10, noise=1e-2), field_tolerance=None)) == []


@pytest.mark.parametrize("checkpoint", [False, True])
def test_the_estimate_leaves_rays_and_gradients_as_they_are(checkpoint):
    def run(tolerance):
        lens = analytical()
        lens.learn("field.params.B0", "field.params.a")
        system = OpticalSystem.from_components(lens, Plane(z=10 * A, name="end"))
        state = torch.zeros(2, 5)
        state[:, 0] = torch.tensor([0.2, 0.6]) * A
        rays = Rays.from_state(state, z=-10 * A, voltage=1e4)
        integrator = IntegratorParams.RK4(dz=A / 10, checkpoint=checkpoint)
        solver = ODESolver.nonparaxial(3, integrator, field_tolerance=tolerance)
        with warnings.catch_warnings(record=True) as found:
            warnings.simplefilter("always")
            final = RayTracer.from_models(system, rays, solver=solver).trace().final.state
            gradients = torch.autograd.grad(final[:, 0].sum(), list(lens.field.params.values()))
        return len(found), final.detach(), gradients

    (warned, final, gradients), (silent, final_off, gradients_off) = run(0.01), run(None)
    assert (warned, silent) == (1, 0)
    assert torch.equal(final, final_off)
    # a GPU's backward is not bit-reproducible: two runs without the estimate differ by an ulp
    exact = final.device.type == "cpu"
    rtol = 0.0 if exact else 8 * torch.finfo(final.dtype).eps
    for g, h in zip(gradients, gradients_off, strict=True):
        torch.testing.assert_close(g, h, rtol=rtol, atol=0.0)


@pytest.mark.parametrize("tolerance", [0, -0.01, math.nan])
def test_a_tolerance_is_positive_or_none(tolerance):
    with pytest.raises(ValueError, match="field_tolerance"):
        ODESolver.nonparaxial(field_tolerance=tolerance)


def multipole(strengths, half_extent=10 * A, z=0.0, **kwargs):
    """Bells of half-width A, for each harmonic m of the given strength / A^(m - 1) [T] on their
    axis. The fields are too weak to move a ray."""
    profiles = {
        m: (lambda z, peak=peak / A ** (m - 1): bell(z, peak)) for m, peak in strengths.items()
    }
    return MultipoleFieldLens.from_axial_analytical(
        profiles, "magnetic", z=z, half_extent=half_extent, **kwargs
    )


@pytest.mark.parametrize("steps", STEPS, ids=["rk4", "dopri45", "adaptive"])
def test_an_inaccurate_multipole_warns_with_its_error(steps):
    """At the centre of the quadrupole the first transverse term left out at order 3 is
    3/16 (r/a)^4 of its field at r, and at order 5 1/8 (r/a)^6."""

    def messages(height, **settings):
        lens = multipole({2: 1e-5}, name="quad")
        return caught(trace_ray(height * A, lens=lens, integrator=steps, **settings))

    (message,) = messages(0.6)
    assert "error of about 2.4%" in message and "quad" in message
    assert "stops at order 3" in message
    assert "harmonic" not in message and "tapered" not in message
    assert messages(0.45) == []  # 0.77%
    assert messages(0.6, expansion_order=5) == []  # 0.58%
    assert messages(0.6, field_tolerance=0.03) == messages(0.6, field_tolerance=None) == []
    assert len(messages(0.45, field_tolerance=0.005)) == 1


def test_a_harmonic_that_is_left_out_is_named():
    """At order 3 the transverse field of harmonic 6 is missing altogether, which is all of the
    field if there is no other harmonic, at any height but zero."""
    (message,) = caught(trace_ray(1e-3 * A, lens=multipole({6: 1e-5})))
    assert "error of about 100%" in message
    assert "without harmonic 6" in message and "expansion_order of at least 5" in message
    assert caught(trace_ray(0.0, lens=multipole({6: 1e-5}))) == []
    # next to a quadrupole it is 3 (r/a)^4 of the field
    both = {2: 1e-5, 6: 1e-5}
    assert caught(trace_ray(0.2 * A, lens=multipole(both))) == []  # 0.5%
    (message,) = caught(trace_ray(0.3 * A, lens=multipole(both)))
    assert "without harmonic 6" in message
    (message,) = caught(trace_ray(0.3 * A, lens=multipole(both | {5: 1e-5})))
    assert "without harmonics 5, 6" in message
    assert caught(trace_ray(0.3 * A, lens=multipole(both), expansion_order=5)) == []


@pytest.mark.parametrize("order", [1, 3, 5])
def test_a_quadrupole_with_steep_edges_gives_no_percentage_far_out(order):
    """Edges tanh(z / w) have poles at i pi w / 2, 0.16 mm from the axis for w = 0.1 mm. At
    0.75 mm the first term left out is 3.6, 50 and 800 times the field at orders 1, 3 and 5."""

    def strength(z, half_length=5e-3, w=1e-4):
        return 5e-3 * (torch.tanh((z + half_length) / w) - torch.tanh((z - half_length) / w))

    lens = MultipoleFieldLens.from_axial_analytical(
        {2: strength}, "magnetic", z=0.0, half_extent=10 * A, name="quad"
    )
    steps = IntegratorParams.RK4(dz=2e-5)
    settings = dict(lens=lens, integrator=steps, expansion_order=order)
    (message,) = caught(trace_ray(0.75e-3, **settings))
    assert f"not converging at order {order} (field_tolerance = 1%)" in message
    assert "quad" in message and percentages(message) == []
    (message,) = caught(trace_ray(0.14e-3, **settings))
    assert "field error of about" in message and percentages(message)


def test_the_error_of_a_multipole_is_measured_from_its_own_axis():
    shifted = dict(shift=(0.6 * A, 0.0))
    assert len(caught(trace_ray(0.0, lens=multipole({2: 1e-5}, **shifted)))) == 1
    assert caught(trace_ray(0.6 * A, lens=multipole({2: 1e-5}, **shifted))) == []


def test_the_taper_of_a_multipole_is_named_where_it_causes_the_error():
    (message,) = caught(trace_ray(0.4 * A, lens=multipole({2: 1e-5}, half_extent=3 * A)))
    assert "tapered to zero there" in message
    assert caught(trace_ray(0.4 * A, lens=multipole({2: 1e-5}))) == []


def test_a_weak_tail_of_a_multipole_is_compared_with_the_whole_lens():
    """At z = 4a the first term left out is 3% of the field there, and 0.2% of the peak."""
    assert crossing(multipole({2: 1e-5}), height=1.5 * A, start=4 * A) == []


def test_one_tolerance_holds_for_every_kind_of_lens():
    """Each lens on the way warns for itself, whatever its error is compared with."""
    lenses = (
        multipole({2: 1e-5}, z=-20 * A, name="quad"),
        sampled(name="samples"),
        analytical(z=20 * A, name="function"),
    )
    messages = crossing(*lenses, height=0.6 * A, start=-30 * A)
    for message, name in zip(messages, ("quad", "samples", "function"), strict=True):
        assert "field error of about" in message and f"Lens:      {name}\n" in message
    assert crossing(*lenses, height=0.3 * A, start=-30 * A) == []
    assert crossing(*lenses, height=0.6 * A, start=-30 * A, field_tolerance=None) == []


def test_ring_multipoles_warn_within_their_radius():
    """Of a ring of radius a, whose quadrupole strength goes as (a^2 + z^2)^(-5/2)."""

    def messages(height):
        rings = Rings([A], [0.0], [A**3], power=5)
        lens = MultipoleFieldLens(
            RingMultipoleField({2: (None, rings)}, "electrostatic", 10 * A, scale=1.0), z=0.0
        )
        return caught(trace_ray(height * A, lens=lens))

    assert messages(0.25) == []
    (message,) = messages(0.6)
    assert "field error of about" in message
    (message,) = messages(1.2)
    assert "convergence radius" in message and "field error" not in message


def test_radii_of_the_analytic_fields():
    for lens in (
        RoundFieldLens.glaser(B0=0.05, a=A, z=2 * A),
        RoundFieldLens.schiske(k=0.5, a=A, voltage=1e3, z=2 * A),
    ):
        z = torch.tensor([2 * A, 5 * A], dtype=get_default_dtype())
        expected = torch.tensor([A, math.hypot(3 * A, A)], dtype=get_default_dtype())
        assert torch.allclose(lens.convergence_radius(z), expected)


# --- adaptive steps: rays that are given up, and a loop that always ends ---

WIDE = 4e-3  # the half-width of a lens that diverging rays enter far outside its radius
PASSES = 0.1 * WIDE  # the height of a ray that comes through
DIVERGES, DIVERGES_LATER = 12.5 * WIDE, 6 * WIDE  # and of rays that no step is short enough for


def wide_lens(**settings):
    return RoundFieldLens.glaser(B0=0.05, a=WIDE, z=0.0, **settings)


def parallel(heights, z, alive=None):
    state = torch.zeros(len(heights), 5, dtype=get_default_dtype())
    state[:, 0] = torch.tensor(heights)
    rays = Rays.from_state(state, z=z, voltage=1e4)
    return rays if alive is None else rays.replace(alive=torch.tensor(alive))


def adaptive_trace(heights, *components, z=(-3 * WIDE, 2 * WIDE), alive=None, **settings):
    """A recorded trace of parallel rays, by default through ``wide_lens``."""
    system = OpticalSystem.from_components(*(components or [wide_lens()]))
    integrator = IntegratorParams.DormandPrince45(adaptive=True, **{"rtol": 1e-8, **settings})
    solver = ODESolver.nonparaxial(3, integrator)
    return solver.trace(system, parallel(heights, z[0], alive), z_end=z[1], record=True)


def given_up(messages):
    return [m for m in messages if "given up" in m]


@pytest.mark.float64
def test_one_warning_covers_all_rays_given_up_in_a_field():
    """Only those that count: not one that an aperture stopped, nor one that was lost before."""
    heights = [PASSES, DIVERGES, DIVERGES_LATER, DIVERGES, math.nan]
    traces = []
    messages = caught(
        lambda: traces.append(adaptive_trace(heights, alive=[True, True, True, False, True]))
    )
    (message,) = given_up(messages)
    assert "2 rays" in message
    gone = traces[0].trajectory.state.isnan().any(-1)
    assert gone[-1].tolist() == [False, True, True, True, True]
    assert gone[0].tolist() == [False, False, False, False, True]
    assert bool((gone[1:] | ~gone[:-1]).all())  # once given up, NaN from there on
    # the last z where each of the two is known are the ones that the message names
    z = [traces[0].trajectory.z[~gone[:, ray]][-1] for ray in (1, 2)]
    assert z[0] < z[1]
    assert f"z = {float(z[0]):.6g} m" in message and f"{float(z[1]):.6g} m" in message
    after = traces[0].trajectory.z[traces[0].trajectory.z >= z[1]]
    assert float(after[1] - after[0]) == pytest.approx(1e-4)  # dz, not the last tiny step


@pytest.mark.float64
@pytest.mark.parametrize("checkpoint", [False, True, 5])
@pytest.mark.parametrize(
    "other, alive", [(DIVERGES, True), (DIVERGES, False), (math.nan, True)], ids=str
)
def test_a_lost_ray_leaves_the_gradient_of_the_others(other, alive, checkpoint):
    """Its NaN must not get into the backward pass, where zero times NaN would spoil the gradient
    of every parameter that the rays share: here the field strength, and the z of a plane inside
    the field. The part of the field behind the plane is entered with the ray lost already."""

    def gradients(heights, alive):
        lens, plane = wide_lens(), Plane(z=WIDE, name="inside").learn("z")
        lens.field.B0.requires_grad_(True)
        settings = {"rtol": 1e-6, "checkpoint": checkpoint}
        trace = adaptive_trace(heights, lens, plane, alive=alive, **settings)
        x = trace["inside"].x[0] + trace.final.x[0]
        return torch.stack(torch.autograd.grad(x, [lens.field.B0, plane.z]))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        beside, alone = gradients([PASSES, other], [True, alive]), gradients([PASSES], [True])
    # other steps, so another error, but both are within about rtol = 1e-6
    torch.testing.assert_close(beside, alone, rtol=1e-4, atol=0)


@pytest.mark.float64
def test_a_checkpointed_trace_gives_up_the_same_rays_at_the_same_steps():
    """It finds the steps first and repeats the trace on them, with NaN in the same places."""
    results = []
    for checkpoint in (False, 5):
        lens = wide_lens()
        lens.field.B0.requires_grad_(True)
        with warnings.catch_warnings(record=True) as found:
            warnings.simplefilter("always")
            trace = adaptive_trace(
                [PASSES, DIVERGES, DIVERGES_LATER], lens, rtol=1e-5, checkpoint=checkpoint
            )
        (grad,) = torch.autograd.grad(trace.final.x[0], lens.field.B0)
        messages = [str(w.message) for w in found]
        results.append((trace.trajectory.z, trace.trajectory.state, grad, messages))
    (z, state, grad, messages), (z_again, state_again, grad_again, messages_again) = results
    assert messages == messages_again and len(given_up(messages)) == 1
    # to rounding: each segment evaluates its own first stage; near a singularity that rounding
    # grows, so the rays that diverge are compared by where they end only
    torch.testing.assert_close(z_again, z, rtol=0, atol=1e-15)
    torch.testing.assert_close(state_again[:, 0], state[:, 0], rtol=1e-10, atol=1e-16)
    assert torch.equal(state_again.isnan(), state.isnan())
    torch.testing.assert_close(grad_again, grad, rtol=1e-10, atol=0)


def box(strength, half_width=WIDE):
    """A profile with hard edges: ``strength`` within ``half_width`` of the centre."""
    return lambda z: torch.where(z.abs() < half_width, strength, 0.0 * z)


HARD_EDGES = {
    # no field at z_start and z_end themselves, but from 1 pm further in: a jump in the first and in
    # the last step. Parallel rays feel it because the field varies along z.
    "at both ends": lambda: RoundFieldLens.from_axial_analytical(
        lambda z: box(0.05 / (1 + (z / WIDE) ** 2), 3 * WIDE - 1e-12)(z),
        "magnetic",
        z=0.3,
        half_extent=3 * WIDE,
        taper=0.0,
    ),
    "round": lambda: RoundFieldLens.from_axial_analytical(
        box(0.05), "magnetic", z=0.3, half_extent=3 * WIDE
    ),
    "dipole": lambda: MultipoleFieldLens.from_axial_analytical(
        {1: box(1e-3)}, "magnetic", z=0.3, half_extent=3 * WIDE
    ),
}


@pytest.mark.float64
@pytest.mark.parametrize("rtol", [1e-6, 1e-10, 1e-13])
@pytest.mark.parametrize("name", HARD_EDGES)
def test_a_jump_in_the_field_gives_up_no_ray(name, rtol):
    """There the error of a step falls only as its length, and a ray that was parallel to the
    axis has almost no slope to compare it to, so no step is short enough for a small ``rtol``."""
    heights, z = [0.0, PASSES, -PASSES], (0.3 - 4 * WIDE, 0.3 + 4 * WIDE)
    traces = []
    messages = caught(
        lambda: traces.append(adaptive_trace(heights, HARD_EDGES[name](), z=z, rtol=rtol))
    )
    assert messages == []
    assert len(traces[0].trajectory.z) < 2000
    system = OpticalSystem.from_components(HARD_EDGES[name]())
    equal = ODESolver.nonparaxial(3, IntegratorParams.DormandPrince45(dz=2e-5))
    want = equal.trace(system, parallel(heights, z[0]), z_end=z[1]).final
    # an equal step that a jump falls in is off by up to its own length, 1/400 of the field
    torch.testing.assert_close(traces[0].final.state, want.state, rtol=5e-3, atol=1e-12)


@pytest.fixture
def float32():
    old = get_default_dtype()
    set_default_dtype(torch.float32)
    yield
    set_default_dtype(old)


def test_a_jump_in_the_field_gives_up_no_ray_in_float32(float32):
    """Far from z = 0 the shortest step that float32 can resolve is long, and so is the slope that
    a parallel ray gains in it at a hard edge."""
    for k in range(20):  # so that the edge falls at different places in the shortest step
        half = (1 + k / 20) * WIDE
        lens = MultipoleFieldLens.from_axial_analytical(
            {1: box(0.1, half)}, "magnetic", z=0.3, half_extent=3 * WIDE
        )
        z = (0.3 - half - 2e-4, 0.3 - half + 2e-4)
        assert not adaptive_trace([0.0, PASSES], lens, z=z, rtol=1e-6).final.x.isnan().any()


@pytest.mark.float64
def test_without_an_absolute_tolerance_rays_start_from_nothing():
    """A ray parallel to the axis enters a field without a slope, and one on it without a height,
    so a purely relative error allows them nothing at first. Here a shift bends both."""
    lens, z = wide_lens(shift=(1e-4, 0.0)), (-11 * WIDE, 11 * WIDE)  # it reaches to 10 * WIDE
    traces = []
    messages = caught(
        lambda: traces.extend(
            adaptive_trace([0.0, PASSES], lens, z=z, rtol=1e-10, atol=a) for a in (0.0, 1e-14)
        )
    )
    assert messages == []
    got, want = (trace.final.state for trace in traces)
    torch.testing.assert_close(got, want, rtol=1e-8, atol=1e-13)  # 100 steps or more at rtol


@pytest.mark.float64
def test_a_ray_that_turns_back_is_given_up():
    """In a uniform transverse field a ray runs along a circle, and z stops at its radius."""
    radius = 5e-3
    momentum = math.sqrt(float(relativistic_potential(torch.tensor(1e4)))) / ETA  # p/e [T m]
    lens = MultipoleFieldLens.from_axial_analytical(
        {1: lambda z: momentum / radius + 0.0 * z}, "magnetic", z=0.0, half_extent=0.02, taper=0.0
    )
    for rtol in (1e-6, 1e-10):
        traces = []
        messages = caught(
            lambda r=rtol: traces.append(adaptive_trace([0.0], lens, z=(0.0, 0.01), rtol=r))
        )
        assert len(given_up(messages)) == 1
        z, gone = traces[0].trajectory.z, traces[0].trajectory.state.isnan().any(-1)[:, 0]
        assert float(z[~gone][-1]) == pytest.approx(radius, rel=1e-5)


@pytest.mark.float64
@pytest.mark.parametrize("column, scale", [(0, 2.0), (2, 2.0), (1, 0.5), (3, 0.5)])
def test_the_error_ratio_weighs_heights_and_slopes_by_their_own_size(column, scale):
    """The larger of the two ratios, each to ``atol`` plus ``rtol`` times what the ray reached."""
    reached = torch.tensor([[2.0, 0.5]], dtype=torch.float64)
    error = torch.zeros(1, 5, dtype=torch.float64)
    error[0, column] = 3e-6
    ratio = _error_ratio(error, reached, rtol=1e-6, atol=1e-7)
    assert float(ratio) == pytest.approx(3e-6 / (1e-7 + 1e-6 * scale))
    error[0] = torch.tensor([3e-6, 1e-7, 4e-6, 1e-7, 0.0])  # x and y combine as a distance
    assert float(_error_ratio(error, reached, 1e-6, 1e-7)) == pytest.approx(5e-6 / 2.1e-6)


@pytest.mark.float64
def test_the_tolerance_follows_the_largest_size_a_ray_has_had():
    """A ray from the axis comes back to it after every turn in a uniform axial field. Relative to
    its height at the moment, no error would be allowed there, and the steps would shrink."""
    turn = (
        2 * math.pi * math.sqrt(float(relativistic_potential(torch.tensor(1e4)))) / ETA
    )  # at 1 T
    lens = RoundFieldLens.from_axial_analytical(
        lambda z: 1.0 + 0.0 * z, "magnetic", z=0.0, half_extent=6 * turn, taper=0.0
    )
    rays = Rays.from_state([[0.0, 1e-2, 0.0, 0.0]], z=0.0, voltage=1e4)
    integrator = IntegratorParams.DormandPrince45(adaptive=True, rtol=1e-6, dz_max=1.0)
    trace = ODESolver.paraxial(integrator).trace(
        OpticalSystem.from_components(lens), rays, z_end=5 * turn, record=True
    )
    z, state = trace.trajectory.z, trace.trajectory.state[:, 0]
    distance = torch.hypot(state[:, 0], state[:, 2])
    settled = z > turn  # its largest height is known by then
    assert float(distance[settled].min()) < 0.2 * float(distance.max())
    steps = z.diff()[settled[:-1]][:-2]  # the last two may be cut to fit the end
    assert float(steps.max() / steps.min()) < 1.1


@pytest.mark.float64
def test_the_dtypes_of_rays_and_system_may_differ():
    """As they may with equal steps."""
    system = OpticalSystem.from_components(wide_lens()).to(torch.float32)
    integrator = IntegratorParams.DormandPrince45(adaptive=True, rtol=1e-6)
    rays = parallel([PASSES], -3 * WIDE)  # the rays set one end of the span, the lens the other
    finals = [
        ODESolver.paraxial(i).trace(system, rays, z_end=11 * WIDE).final
        for i in (integrator, IntegratorParams.DormandPrince45())
    ]
    torch.testing.assert_close(finals[0].state, finals[1].state, rtol=1e-4, atol=0)


@pytest.mark.float64
def test_no_tolerance_is_finer_than_the_field():
    """A lens evaluates its field at a z of its own dtype. In float32 the field of a lens far
    from z = 0 has steps in z, and to follow them to 1e-10 would take thousands of steps."""
    lens = RoundFieldLens.glaser(B0=0.05, a=WIDE, z=0.3)
    system = OpticalSystem.from_components(lens).to(torch.float32)
    rays = parallel([PASSES], 0.3 - 5 * WIDE)  # the rays set both ends of the span
    fine, coarse = (
        ODESolver.nonparaxial(3, IntegratorParams.DormandPrince45(adaptive=True, rtol=rtol))
        .trace(system, rays, z_end=0.3 + 2.5 * WIDE, record=True)
        .trajectory.z
        for rtol in (1e-10, 1e-6)
    )
    torch.testing.assert_close(fine, coarse, rtol=0, atol=0)


def test_an_empty_bundle_passes():
    system = OpticalSystem.from_components(wide_lens())
    rays = Rays.from_state(torch.zeros(0, 5, dtype=get_default_dtype()), z=-3 * WIDE, voltage=1e4)
    solver = ODESolver.paraxial(IntegratorParams.DormandPrince45(adaptive=True))
    assert solver.trace(system, rays, z_end=2 * WIDE).final.state.shape == (0, 5)


TINY = 1e-14  # m; about ten times the smallest step at |z| = 1 m


@pytest.mark.float64
@pytest.mark.parametrize(
    "settings",
    [
        {"heights": [math.nan, math.inf]},
        {"alive": [False, False]},
        {"heights": [0.0, 0.0], "atol": 0.0},  # no error, and none allowed
        {"rtol": 0.0, "atol": 0.0},
        {"dz": 1e-30},
        {"dz": 1.0},
        {"dz": math.inf, "dz_max": math.inf},
        {"offset": 1.0, "z": (1.0, 1.0 + 40 * TINY), "dz_max": 1e-30},
        {"offset": 1.0, "z": (1.0, 1.0 + TINY / 10), "dz": 1e-30},
    ],
    ids=str,
)
def test_the_adaptive_loop_ends_without_giving_up_a_ray(settings):
    """For rays that don't count, and for steps below the smallest one that z can resolve or
    above the longest one."""
    settings = {"heights": [PASSES, -PASSES], **settings}
    heights = settings.pop("heights")
    lens = RoundFieldLens.glaser(B0=0.05, a=WIDE, z=settings.pop("offset", 0.0))
    traces = []
    messages = caught(lambda: traces.append(adaptive_trace(heights, lens, **settings)))
    assert given_up(messages) == []
    (trace,) = traces
    assert trace.final.z == settings.get("z", (None, 2 * WIDE))[1]
    assert len(trace.trajectory.z) < 1000
    lost = [not math.isfinite(h) for h in heights]
    assert trace.final.x.isnan().tolist() == lost


@pytest.mark.float64
def test_a_tiny_dz_still_gets_past_a_ray_that_is_given_up():
    """The loop starts again with ``dz`` there. Taken as it is, this one would be lost in the
    rounding of z, and the loop would not move."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        trace = adaptive_trace([PASSES, DIVERGES], dz=1e-30)
    assert trace.final.x.isnan().tolist() == [False, True]


def test_a_field_without_a_value_gives_up_every_ray_there():
    """Not even the finite values that stand in for lost rays get through it."""
    lens = RoundFieldLens.from_axial_analytical(
        lambda z: 0.05 * torch.exp(-((z / WIDE) ** 2)) * torch.where(z > 0, math.nan, 1.0),
        "magnetic",
        z=0.0,
        half_extent=3 * WIDE,
    )
    traces = []
    (message,) = caught(lambda: traces.append(adaptive_trace([PASSES, 0.0], lens)))
    assert "2 rays" in message
    assert bool(traces[0].final.x.isnan().all())


@pytest.mark.float64
@pytest.mark.parametrize("steps", [0.3, 1, 1 + 1e-13, 1.2, 3, 3 + 1e-13, 3.001, 3.999])
def test_adaptive_steps_end_on_the_end_without_a_tiny_one_before_it(steps):
    """For a span of ``steps`` times the longest step, which this loose tolerance always asks
    for. A last step much shorter than the others would cost as much as a full one."""
    dz_max, z0 = 1e-4, 0.3 * WIDE
    z1 = z0 + steps * dz_max
    trace = adaptive_trace([PASSES], z=(z0, z1), dz=1.0, dz_max=dz_max, rtol=1e-2)
    z = trace.trajectory.z
    taken = z.diff()
    assert z[-1] == torch.tensor(z1, dtype=z.dtype)
    assert len(taken) == max(1, math.ceil(steps - 1e-12))
    assert float(taken.max()) <= dz_max * (1 + 1e-9)
    assert float(taken.min()) > 0.499 * min(1, steps) * dz_max


def test_the_longest_step_follows_the_whole_extent_of_the_shortest_field():
    """Also in a span that is a piece of it. A field may be as narrow in a piece as elsewhere,
    but a piece alone says nothing about that."""
    lens, wider = wide_lens(extent=10), wide_lens(extent=20)
    z1 = 2 * WIDE  # 1/10 of the shorter field, so 5 of its fiftieths
    trace = adaptive_trace([PASSES], lens, wider, z=(0.0, z1), dz=1.0, rtol=1e-2, atol=1.0)
    steps = trace.trajectory.z.diff()
    torch.testing.assert_close(steps, torch.full_like(steps, z1 / 5), rtol=1e-4, atol=0)
    assert len(steps) == 5


def in_field_probe(taper):
    """A parallel beam focused by a Glaser lens; the probe lies inside its field. A hard cut at
    40a puts a skew term into the rays, which turns the "standard" rotation."""
    v, a = 200e3, 1e-3
    b0 = math.sqrt(4 * float(relativistic_potential(v)) * 0.08) / (ETA * a)
    f, z_focus = 8.4529e-3, 8.3916e-3  # the collimator, and the focus behind the lens centre
    zc = f + 5e-3 + 40 * a
    system = OpticalSystem.from_components(
        ThinLens.from_focal_length(f, z=f),
        RoundFieldLens.glaser(B0=b0, a=a, z=zc, extent=40.0, taper=taper),
        Plane(z=zc + z_focus, name="probe"),
    )
    rays = Rays.from_cone(semiangle=4e-3, n_azimuthal=8, n_shells=3, z=0.0, voltage=v)
    solver = ODESolver.nonparaxial(3, IntegratorParams.RK4(dz=a / 25))
    return RayTracer.from_models(system, rays, solver=solver)


def test_a_standard_rotation_far_from_the_larmor_angle_warns():
    tracer = in_field_probe(taper=0.0)
    trace = tracer.trace()
    fits = {}

    def fit(rotation):
        fits[rotation] = tracer.fit_aberrations(
            AberrationBasis.axial(5), plane="probe", rotation=rotation, trace=trace
        )

    (message,) = caught(lambda: fit("standard"))
    assert "degrees from the Larmor angle at plane 'probe'" in message
    assert caught(lambda: fit("larmor")) == []
    # the warning is right: the Larmor frame gives the C30 of the smooth lens (~165 mm)
    assert float(fits["larmor"]["C30"]) > 10 * float(fits["standard"]["C30"])
    tapered = in_field_probe(taper=0.4)
    assert caught(lambda: tapered.fit_aberrations(plane="probe")) == []


def stopping_aperture():
    disk = Rays.from_disk(semiangle=2e-3, num_rays=1000, z=-32e-3, voltage=200e3)
    aperture = Aperture(radius=10e-6, z=-25e-3, edge_width=2e-6, name="aperture")
    aperture.learn("radius")
    system = OpticalSystem.from_components(aperture, Plane(z=-24e-3, name="after"))
    return aperture, RayTracer.from_models(system, disk)


QUARTER = Transmission(target=0.25, plane="after", at_least=False)


def test_an_optimizer_step_to_nan_is_undone_and_explained():
    """LBFGS's first step is lr = 1 long in metres, a hundred thousand aperture radii here."""
    aperture, tracer = stopping_aperture()
    start = aperture.radius.detach().clone()
    with pytest.raises(FloatingPointError, match=r"aperture.radius = 1e-05.*lr=1e-06"):
        tracer.optimize(QUARTER, num_iters=5)
    assert torch.equal(aperture.radius.detach(), start)  # back where the failed step began


@pytest.mark.float64
def test_the_suggested_learning_rate_converges():
    aperture, tracer = stopping_aperture()
    tracer.optimize(QUARTER, num_iters=10, optimizer_params=OptimizerParams.LBFGS(lr=1e-6))
    # a quarter of the current: a hard edge at 7 um, this soft edge at sqrt(7^2 - 1^2) um
    assert float(aperture.radius.detach()) == pytest.approx(math.sqrt(48) * 1e-6, rel=1e-3)

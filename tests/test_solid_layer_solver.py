"""The solid iron layer in the entropy solver: rate and Jacobian, the energy of short calls that
pass the melting point of the core, and a restart inside the change of the heat flux."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip('sundials4py')
pytest.importorskip('jax')
pytest.importorskip('equinox')
from scipy.constants import Julian_year  # noqa: E402
from scipy.optimize import brentq  # noqa: E402

from aragog.core.solid_layer import RAMP_WIDTH  # noqa: E402
from tests.conftest import entropy_eos_copy, needs_eos  # noqa: E402
from tests.test_entropy_solver_core_module_smoke import UNENRICHED_PARAMS, _build  # noqa: E402
from tests.test_jax_dsdt_core_module import _build_jax_pieces  # noqa: E402

pytestmark = [pytest.mark.slow, pytest.mark.timeout(1200), needs_eos]

LAWS = {
    'none': dict(solid_creep='none'),
    'nishihara2023': dict(solid_creep='nishihara2023'),
    'constant': dict(solid_creep='constant', solid_viscosity=1e14),
}


class Planet:
    """Mantle of 0.75 Earth masses over a pure iron core that freezes 300 K above the mantle.

    ``t_melt`` [K] is the melting point of the core at the CMB and ``entropy`` [J/kg/K] that of
    the start mantle.
    """

    def __init__(self):
        self.eos = entropy_eos_copy()
        core = dict(melting_curve='quadratic', t_m0=1.0, t_m1=2.55e-12, t_m2=0.0, k_core=130.0)
        self.params = dict(UNENRICHED_PARAMS) | core | dict(ds_fusion=0.17)
        solver = _build('core_module', self.eos, self.params)
        p_cmb = np.array([float(solver._P_basic_flat[0])])
        self.entropy = float(self.eos.liquidus_entropy(p_cmb)[0]) + 50.0
        t_mantle = float(self.eos.temperature(p_cmb, np.array([self.entropy + 250.0]))[0])
        self.params['t_m0'] = (t_mantle + 300.0) / solver._core_module_budget.t_onset
        solver = _build('core_module', self.eos, self.params)
        self.t_melt = float(solver._core_module_budget.t_freeze)

    def solver(self, law, t_core, entropy=None, start=0.0, end=15.0, q_core=0.0, jax=True):
        """A solver from a core at ``t_core`` [K] with the heat source ``q_core`` [W], with the
        JAX rate and Jacobian or the NumPy rate."""
        s = _build(
            'core_module',
            self.eos,
            self.params | LAWS[law],
            end_time=end,
            solver_method='cvode',
            cvode_output_points=60,
            use_jax_jacobian=jax,
        )
        s.parameters.solver.start_time = start
        s.parameters.solver.rtol = s.parameters.solver.atol = 1e-8
        s._core_module_q_radio = q_core
        s.set_initial_core_temperature(t_core)
        s.set_initial_entropy(
            np.full(s._n_stag, self.entropy) if entropy is None else np.array(entropy)
        )
        if jax:
            s.set_jax_cvode_factory(lambda scales, mode: _callbacks(s, scales, mode))
        return s


def _callbacks(s, scales, mode):
    """Rate and Jacobian of the solver ``s`` in JAX, as a coupled run builds them."""
    from aragog.solver.cvode_jax import build_jax_rhs_and_jacobian

    law, s._core_module_ra_crit_cmb = s._core_module_ra_crit_cmb, None
    eos, phase, mesh, boundary, _, _, budget, *_ = _build_jax_pieces(s)
    s._core_module_ra_crit_cmb = law
    return build_jax_rhs_and_jacobian(
        eos_jax=eos,
        phase_params=phase,
        mesh_arrays=mesh,
        boundary_params=boundary,
        heating_array=np.zeros(s._n_stag),
        scales=scales,
        core_bc_mode=mode,
        core_module_budget=budget,
        core_module_q_radio=s._core_module_q_radio,
        core_module_ra_crit_cmb=law,
    )[:2]


@pytest.fixture(scope='module')
def planet():
    return Planet()


def _energy_miss(s, out, q_core=0.0):
    """Relative miss between the heat of the core and the heat through the CMB."""
    heat = out.step_dE_core_J - q_core * out.dt_actual * Julian_year
    return heat / -out.step_dE_F_cmb_J - 1.0


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', ['nishihara2023', 'constant'])
def test_the_two_paths_have_the_same_rate_and_its_derivative(planet, law):
    """Above, inside and below the ramp and with a mantle hotter than the core, the JAX rate is
    the NumPy rate and the Jacobian equals central differences in the core temperature and the
    bottom cell. Outside the frozen state the rate is that without a layer."""
    s = planet.solver(law, planet.t_melt)
    plain = planet.solver('none', planet.t_melt, jax=False)
    scales = s._build_nondim_scales()
    rhs, jac = _callbacks(s, scales, 'core_module')
    n = s._n_stag

    def rate(y):
        out = np.zeros(n + 2)
        assert rhs(0.0, (y - scales.state_offset) / scales.state_scale, out) == 0
        return out / scales.rhs_scale

    slowed = []
    for above, entropy in (
        (5.0, planet.entropy),
        (0.4 * RAMP_WIDTH, planet.entropy),
        (-20.0, planet.entropy),
        (-20.0, planet.entropy + 400.0),
    ):
        y = np.r_[np.full(n, entropy), 0.0, planet.t_melt + above]
        f, f_np = rate(y), s._dSdt_single(0.0, y)
        np.testing.assert_allclose(f[n + 1], f_np[n + 1], rtol=1e-8)
        np.testing.assert_allclose(f[0], f_np[0], rtol=1e-6)
        slowed.append(f_np[n + 1] / plain._dSdt_single(0.0, y)[n + 1])
        out = np.zeros((n + 2, n + 2), order='F')
        y_nd = (y - scales.state_offset) / scales.state_scale
        assert jac(0.0, y_nd, f, out) == 0
        for col, h in ((n + 1, 1e-5 if above > 0.0 else 1e-3), (0, 1e-3)):
            e = np.zeros(n + 2)
            e[col] = h
            central = (rate(y + e) - rate(y - e))[n + 1] / (2.0 * h)
            ratio = scales.state_scale[col] * scales.rhs_scale[n + 1]
            assert out[n + 1, col] == pytest.approx(central * ratio, rel=0.02)
    assert slowed[0] == 1.0 and slowed[3] == 1.0
    assert 0.0 < slowed[1] < 1.0 and 0.0 < slowed[2] < 0.1


@pytest.mark.physics_invariant
@pytest.mark.parametrize('law', sorted(LAWS))
@pytest.mark.parametrize(
    'above, end, q_core',
    [(0.5, 15.0, 0.0), (0.5, 60.0, 0.0), (-0.05, 15.0, 5e18)],
    ids=['freezes-15-yr', 'frozen-60-yr', 'melts-15-yr'],
)
def test_a_short_call_over_the_melting_point_keeps_the_energy(planet, law, above, end, q_core):
    """The heat through the CMB equals the heat of the core to 1e-6 in a call that freezes the
    core, and in one in which a heat source of the core melts it again. With a layer the core
    is still inside the ramp after 15 years and below the melting point after 60."""
    s = planet.solver(law, planet.t_melt + above, end=end, q_core=q_core)
    s.solve()
    out, t_core = s.get_state(), s._solution.y[s._n_stag + 1]
    assert out.dt_actual == pytest.approx(end)
    assert abs(_energy_miss(s, out, q_core)) < 1e-6
    assert s._core_tol == (None if law == 'none' else (1e-10, pytest.approx(above)))
    ramp_top = planet.t_melt + RAMP_WIDTH
    if q_core:
        assert t_core[0] < planet.t_melt and t_core[-1] > ramp_top
    else:
        assert t_core[0] > ramp_top > t_core[-1]
        assert (t_core[-1] < planet.t_melt) == (law == 'none' or end > 15.0)
    if law == 'none':
        assert np.isnan(out.core_T_top)
    elif q_core:
        assert out.core_T_top == pytest.approx(t_core[-1], abs=1e-9)
    else:
        t_mantle = float(planet.eos.temperature(s._P_basic_flat[:1], s._solution.y[:1, -1])[0])
        assert t_mantle < out.core_T_top < t_core[-1] - 100.0


@pytest.mark.physics_invariant
def test_a_core_that_starts_far_above_its_melting_point_keeps_the_energy(planet):
    """A core that cools by 12 K through its melting point keeps the heat to 1e-6. The error
    control follows the change of the core temperature: that of the distance to the melting
    point would be loose at the start, where the heat flux changes fastest, and miss 1.4e-6."""
    s = planet.solver('constant', planet.t_melt + 12.0, end=300.0)
    s.solve()
    t_core = s._solution.y[s._n_stag + 1]
    assert t_core[-1] < planet.t_melt < t_core[0]
    assert abs(_energy_miss(s, s.get_state())) < 1e-6
    assert s._core_tol == (1e-10, 0.0)


@pytest.mark.physics_invariant
def test_a_core_that_starts_in_balance_with_the_mantle_keeps_the_energy(planet):
    """A core 1e-6 K above the ramp with the temperature of the bottom cell loses no heat at the
    start. The mantle above cools the bottom cell and then the core, by 0.009 K in 15 years. A core
    300 K above its melting point loses 160 times more, so the miss is above 1e-6 of the small
    heat but smaller in joules; with the tolerance of the entropies it is 1e-4."""
    start = planet.t_melt + RAMP_WIDTH + 1e-6
    s = planet.solver('constant', start)
    p_cmb = s._P_basic_flat[:1]
    entropy = np.full(s._n_stag, planet.entropy)
    entropy[0] = brentq(
        lambda x: float(planet.eos.temperature(p_cmb, np.array([x]))[0]) - start,
        planet.entropy,
        planet.entropy + 1500.0,
    )
    s = planet.solver('constant', start, entropy)
    s.solve()
    out = s.get_state()
    assert abs(_energy_miss(s, out)) < 2e-5
    assert planet.t_melt < s._solution.y[s._n_stag + 1, -1] < planet.t_melt + 0.2 * RAMP_WIDTH
    assert out.core_T_top < planet.t_melt - 100.0


def test_a_retry_loosens_the_tolerance_of_the_core_too(planet, monkeypatch):
    """The factor of a repeated call acts on the tolerance of the core temperature as on that of
    the entropies, so this tolerance cannot stop every repeat. CVODE gets it in the units of the
    scaled state."""
    s = planet.solver('constant', planet.t_melt + 300.0, end=1.0)
    s._atol_sf = 5.0
    cvode, given = s._solve_cvode, []

    def spy(*args, **kwargs):
        given.append(kwargs['atol'] if 'atol' in kwargs else args[3])
        return cvode(*args, **kwargs)

    monkeypatch.setattr(s, '_solve_cvode', spy)
    s.solve()
    core, scale = s._n_stag + 1, s._build_nondim_scales().state_scale
    assert given and all(atol[core] * scale[core] == pytest.approx(5e-10) for atol in given)
    assert s._core_tol == (pytest.approx(5e-10), 0.0)
    assert s.get_state().dt_actual == pytest.approx(1.0)


@pytest.mark.parametrize('core_bc', ['core_module', 'quasi_steady'])
def test_a_solver_without_the_layer_forgets_its_iron_surface(planet, core_bc):
    """Once the layer is switched off in the same solver, or its core gets another boundary
    condition, ``core_T_top`` is NaN and the core has no tolerance of its own."""
    s = planet.solver('constant', planet.t_melt - 5.0, end=0.01, jax=False)
    s.solve()
    assert s._core_T_top < planet.t_melt - 100.0
    assert s._core_tol == (1e-10, 0.0)
    if core_bc == 'core_module':
        s._core_module_budget = planet.solver('none', planet.t_melt)._core_module_budget
    else:
        s.parameters.boundary_conditions.core_bc = core_bc
        s.reset()
        s.set_initial_entropy(np.full(s._n_stag, planet.entropy))
    s.solve()
    assert np.isnan(s.get_state().core_T_top)
    assert s._core_tol is None


@pytest.mark.parametrize('law', ['nishihara2023', 'constant'])
def test_a_restart_inside_the_ramp_repeats_the_rows(planet, law):
    """2 calls of 1 solver and a new solver that starts from the state between them give equal
    states; the first call ends while the resistance of the layer grows."""
    first = planet.solver(law, planet.t_melt + 0.5, end=12.5)
    first.solve()
    n = first._n_stag
    y, middle = first._solution.y[:, -1].copy(), first.get_state()
    assert planet.t_melt < y[n + 1] < planet.t_melt + RAMP_WIDTH
    assert middle.core_T_top < y[n + 1] - 10.0

    first.parameters.solver.start_time, first.parameters.solver.end_time = 12.5, 27.5
    first.set_initial_core_temperature(None)
    first.set_initial_entropy(y[:n].copy())
    first.solve()
    again = planet.solver(law, y[n + 1], y[:n], start=12.5, end=27.5)
    again.set_initial_dSdr_cmb(y[n])  # the third stored part of the state
    again.set_initial_entropy(y[:n])
    again.solve()
    np.testing.assert_array_equal(again._solution.y[:, -1], first._solution.y[:, -1])
    a, b = again.get_state(), first.get_state()
    assert a.core_T_top == b.core_T_top
    assert a.step_dE_F_cmb_J == b.step_dE_F_cmb_J


@pytest.mark.physics_invariant
def test_the_solver_without_jax_freezes_the_core_in_the_same_way(planet):
    """The NumPy rate with a finite-difference Jacobian gives the same core and iron surface
    after the switch as the JAX path, and the same energy."""
    ends = []
    for jax in (True, False):
        s = planet.solver('nishihara2023', planet.t_melt + 0.5, jax=jax)
        s.solve()
        out = s.get_state()
        assert abs(_energy_miss(s, out)) < 1e-6
        ends.append((s._solution.y[s._n_stag + 1, -1], out.core_T_top))
    assert ends[0][0] == pytest.approx(ends[1][0], abs=1e-6)
    assert ends[0][1] == pytest.approx(ends[1][1], abs=1e-2)

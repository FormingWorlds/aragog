"""The per-call count of interior stable faces where mixing carries more heat than conduction."""

from __future__ import annotations

import logging

import numpy as np
import pytest

from aragog.solver.entropy_state import stable_face_mixing
from tests.test_mlt_switch_width import W, _const_solver

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

# u = (dS/dr) / w of the stable faces: 5 mixed faces near 0+ and 1 steep face
U_STABLE = np.array([0.05, 0.1, 0.3, 0.6, 1.0, 1.0e3])


def test_a_constructed_face_set_gives_the_count_by_hand():
    """Faces 1..N-1 count when dS/dr > 0 and |J_conv| > |J_cond|: faces 1 and 4 here. The CMB and
    surface faces, the unstable face 3 and face 5 at dS/dr = 0 do not count, whatever their flux;
    the largest |J_conv| over the stable interior faces is 10 W/m2 and the largest |J_mix| 30 W/m2
    (the 7e9 W/m2 of the unstable face 3 and of the surface face do not enter)."""
    g = np.array([5.0, 1e-12, 2e-12, -1.0, 3.0, 0.0, 1.0, 7.0])
    jconv = np.array([-9e9, -10.0, -1.0, 5e9, -4.0, -5.0, 0.0, -8e9])
    jcond = np.array([1.0, 2.0, 2.0, 1.0, -3.0, 1.0, 1.0, 1.0])
    jmix = np.array([-7e9, -2.0, -30.0, -7e9, 0.0, -9.0, -1.0, -7e9])
    assert stable_face_mixing(g, jconv, jcond, jmix) == (2, 10.0, 30.0)


def test_the_largest_flux_is_taken_over_every_stable_interior_face():
    """A stable face where conduction carries more than mixing does not count, but its |J_conv| of
    50 W/m2 is the largest of the stable interior faces and sets the maximum."""
    g = np.array([1.0, 2.0, 3.0, 1.0])
    jconv = np.array([0.0, -10.0, -50.0, 0.0])
    jcond = np.array([1.0, 1.0, 100.0, 1.0])
    assert stable_face_mixing(g, jconv, jcond, np.zeros(4)) == (1, 50.0, 0.0)


def test_no_stable_interior_face_gives_zero():
    """An unstable interior with stable boundary faces gives (0, 0.0, 0.0)."""
    g = np.array([1.0, -1.0, -2.0, 1.0])
    assert stable_face_mixing(g, np.full(4, -1e9), np.ones(4), np.full(4, -1e9)) == (
        0,
        0.0,
        0.0,
    )


def _faces_at(w, eddy_thermal=None):
    """Count and largest flux of the NumPy state at width ``w`` on the profile U_STABLE * W."""
    s, y = _const_solver(
        lambda n: np.concatenate([U_STABLE * W, np.full(n - U_STABLE.size, -1.0e-3)])
    )
    s.state._mlt_switch_width = w
    if eddy_thermal is not None:
        s.state._eddy_diff_thermal = eddy_thermal
    s._dSdt_single(0.0, y)
    st = s.state
    g = np.ravel(st._dSdr)
    np.testing.assert_allclose(g[1 : 1 + U_STABLE.size] / W, U_STABLE, rtol=1e-3)
    return stable_face_mixing(
        g, *(np.ravel(a) for a in (st._jconv, st._jcond, st.jmix_heat))
    ), st


def test_the_hard_switch_gives_zero_on_stable_interior_faces():
    """At w = 0 and convective_threshold D = 0 the drive w ln(1 + e^-u) is replaced by max(-dS/dr, 0)
    and the floor acts only where dS/dr < D, so a stable interior face has no eddy diffusivity and
    no convective flux: the count and the largest flux are exactly 0, mixed faces near u = 0+
    included."""
    (n, fmax, _), st = _faces_at(0.0)
    assert st._convective_threshold == 0.0
    assert (n, fmax) == (0, 0.0)


@pytest.mark.parametrize('w', [0.0, W], ids=['hard', 'default'])
def test_a_negative_eddy_diffusivity_thermal_mixes_every_stable_face(w):
    """A negative eddy_diffusivity_thermal sets kappa_h to its magnitude, 1 m2/s here, also on the
    steep face at u = 1e3 that no switch mixes; 1 m2/s is far above the conductive diffusivity, so
    all 6 stable faces count at both widths, and at 1e-30 m2/s none does at w = 0."""
    (n, _, _), st = _faces_at(w, eddy_thermal=-1.0)
    assert n == U_STABLE.size
    assert np.ravel(st._eddy_diffusivity)[U_STABLE.size] == 1.0
    if w == 0.0:
        assert _faces_at(w, eddy_thermal=-1.0e-30)[0][0] == 0


@pytest.mark.parametrize('n_below', [5, 6])
def test_a_positive_threshold_mixes_the_stable_faces_below_it_at_the_hard_switch(n_below):
    """At w = 0 the floor of 1e8 m2/s lifts the stable faces with dS/dr below D, so they count."""
    d = 1.5 * U_STABLE[n_below - 1] * W
    s, y = _const_solver(
        lambda n: np.concatenate([U_STABLE * W, np.full(n - U_STABLE.size, -1.0e-3)])
    )
    s.state._mlt_switch_width, s.state._convective_threshold = 0.0, d
    s._dSdt_single(0.0, y)
    st = s.state
    assert (
        stable_face_mixing(
            *(np.ravel(a) for a in (st._dSdr, st._jconv, st._jcond, st.jmix_heat))
        )[0]
        == n_below
    )


def test_the_smooth_switch_counts_the_mixed_faces_and_not_the_steep_face():
    """At the default width the logistic floor share 1 / (1 + e^u) of 1e8 m2/s mixes the 5 faces
    at u <= 1 above their conduction; at u = 1e3 the share is 0 and the face does not count."""
    (n, fmax, _), st = _faces_at(W)
    jconv = np.ravel(st._jconv)[1 : 1 + U_STABLE.size]
    assert n == 5
    assert jconv[-1] == 0.0
    assert fmax == np.max(np.abs(jconv)) > 0.0


def test_the_solver_output_carries_the_count_of_its_end_state(monkeypatch):
    """get_state passes the end-state face arrays to stable_face_mixing and reports its result."""
    from aragog.solver import entropy_solver as es

    seen = []

    def spy(*arrays):
        seen.append([np.array(a) for a in arrays])
        return 7, 3.5, 2.5

    monkeypatch.setattr(es, 'stable_face_mixing', spy)
    s, y = _const_solver(
        lambda n: np.concatenate([U_STABLE * W, np.full(n - U_STABLE.size, -1.0e-3)])
    )
    s.set_initial_entropy(y)
    s.solve()
    out = s.get_state()
    assert (out.stable_mixing_faces, out.stable_mixing_flux_max) == (7, 3.5)
    assert out.stable_mixing_jmix_max == 2.5
    for got, ref in zip(seen[-1], (out.dSdr_b, out.jconv_b, out.jcond_b, out.jmix_b)):
        np.testing.assert_array_equal(got, ref)


def test_the_stable_face_line_is_logged_once_per_solve(caplog):
    """Two get_state() calls after one solve log one stable-face line; the next solve logs again."""
    s, y = _const_solver(lambda n: np.full(n, -1.0e-3))
    s.set_initial_entropy(y)
    with caplog.at_level(logging.INFO, logger='fwl.aragog.solver.entropy_solver'):
        s.solve()
        s.get_state()
        s.get_state()
        assert caplog.text.count('interior stable faces mix above conduction') == 1
        s.solve()
        s.get_state()
    assert caplog.text.count('interior stable faces mix above conduction') == 2


@pytest.mark.parametrize('down', [-3.0, 0.0], ids=['into-core', 'none'])
def test_the_solver_output_and_the_log_carry_the_downward_cmb_energy(caplog, down):
    """get_state reports the call's F_cmb_down integral as step_dE_F_cmb_down_J, apart from F_cmb,
    and logs the CMB energy into the core as a non-negative number."""
    s, y = _const_solver(lambda n: np.full(n, -1.0e-3))
    s.set_initial_entropy(y)
    s.solve()
    s._solution['energy_integrals'].update(F_cmb=-5.0, F_cmb_down=down)
    with caplog.at_level(logging.INFO, logger='fwl.aragog.solver.entropy_solver'):
        out = s.get_state()
    assert (out.step_dE_F_cmb_down_J, out.step_dE_F_cmb_J) == (down, -5.0)
    assert f'CMB energy into the core {0.0 - down:.6g} J' in caplog.text

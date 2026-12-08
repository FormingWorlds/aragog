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
    the largest |J_conv| over the stable interior faces is 10 W/m2."""
    g = np.array([5.0, 1e-12, 2e-12, -1.0, 3.0, 0.0, 1.0, 7.0])
    jconv = np.array([-9e9, -10.0, -1.0, 5e9, -4.0, -5.0, 0.0, -8e9])
    jcond = np.array([1.0, 2.0, 2.0, 1.0, -3.0, 1.0, 1.0, 1.0])
    assert stable_face_mixing(g, jconv, jcond) == (2, 10.0)


def test_the_largest_flux_is_taken_over_every_stable_interior_face():
    """A stable face where conduction carries more than mixing does not count, but its |J_conv| of
    50 W/m2 is the largest of the stable interior faces and sets the maximum."""
    g = np.array([1.0, 2.0, 3.0, 1.0])
    jconv = np.array([0.0, -10.0, -50.0, 0.0])
    jcond = np.array([1.0, 1.0, 100.0, 1.0])
    assert stable_face_mixing(g, jconv, jcond) == (1, 50.0)


def test_no_stable_interior_face_gives_zero():
    """An unstable interior with stable boundary faces gives (0, 0.0)."""
    g = np.array([1.0, -1.0, -2.0, 1.0])
    assert stable_face_mixing(g, np.full(4, -1e9), np.ones(4)) == (0, 0.0)


def _faces_at(w):
    """Count and largest flux of the NumPy state at width ``w`` on the profile U_STABLE * W."""
    s, y = _const_solver(
        lambda n: np.concatenate([U_STABLE * W, np.full(n - U_STABLE.size, -1.0e-3)])
    )
    s.state._mlt_switch_width = w
    s._dSdt_single(0.0, y)
    st = s.state
    g = np.ravel(st._dSdr)
    np.testing.assert_allclose(g[1 : 1 + U_STABLE.size] / W, U_STABLE, rtol=1e-3)
    return stable_face_mixing(g, np.ravel(st._jconv), np.ravel(st._jcond)), st


def test_the_hard_switch_gives_zero_on_stable_interior_faces():
    """At w = 0 and convective_threshold D = 0 the drive w ln(1 + e^-u) is replaced by max(-dS/dr, 0)
    and the floor acts only where dS/dr < D, so a stable interior face has no eddy diffusivity and
    no convective flux: the count and the largest flux are exactly 0, mixed faces near u = 0+
    included."""
    (n, fmax), st = _faces_at(0.0)
    assert st._convective_threshold == 0.0
    assert (n, fmax) == (0, 0.0)


def test_a_negative_eddy_diffusivity_thermal_mixes_stable_faces_at_the_hard_switch():
    """A negative eddy_diffusivity_thermal sets kappa_h to its magnitude on every node, so at w = 0
    and D = 0 the stable faces carry an eddy flux and the count is not 0."""
    s, y = _const_solver(
        lambda n: np.concatenate([U_STABLE * W, np.full(n - U_STABLE.size, -1.0e-3)])
    )
    s.state._mlt_switch_width = 0.0
    s.state._eddy_diff_thermal = -1.0
    s._dSdt_single(0.0, y)
    st = s.state
    n, fmax = stable_face_mixing(np.ravel(st._dSdr), np.ravel(st._jconv), np.ravel(st._jcond))
    assert n > 0
    assert fmax > 0.0


def test_the_smooth_switch_counts_the_mixed_faces_and_not_the_steep_face():
    """At the default width the logistic floor share 1 / (1 + e^u) of 1e8 m2/s mixes the 5 faces
    at u <= 1 above their conduction; at u = 1e3 the share is 0 and the face does not count."""
    (n, fmax), st = _faces_at(W)
    jconv = np.ravel(st._jconv)[1 : 1 + U_STABLE.size]
    assert n == 5
    assert jconv[-1] == 0.0
    assert fmax == np.max(np.abs(jconv)) > 0.0


def test_the_solver_output_carries_the_count_of_its_end_state(monkeypatch):
    """get_state passes the end-state face arrays to stable_face_mixing and reports its result; the
    downward CMB energy of the call is at most min(step_dE_F_cmb_J, 0)."""
    from aragog.solver import entropy_solver as es

    seen = []

    def spy(*arrays):
        seen.append([np.array(a) for a in arrays])
        return 7, 3.5

    monkeypatch.setattr(es, 'stable_face_mixing', spy)
    s, y = _const_solver(
        lambda n: np.concatenate([U_STABLE * W, np.full(n - U_STABLE.size, -1.0e-3)])
    )
    s.set_initial_entropy(y)
    s.solve()
    out = s.get_state()
    assert (out.stable_mixing_faces, out.stable_mixing_flux_max) == (7, 3.5)
    for got, ref in zip(seen[-1], (out.dSdr_b, out.jconv_b, out.jcond_b)):
        np.testing.assert_array_equal(got, ref)


@pytest.mark.parametrize('down', [-3.0, 0.0], ids=['into-core', 'none'])
def test_the_solver_output_and_the_log_carry_the_downward_cmb_energy(caplog, down):
    """get_state reports the call's F_cmb_down integral as step_dE_F_cmb_down_J, apart from F_cmb,
    and logs the CMB energy into the core as a non-negative number."""
    s, y = _const_solver(lambda n: np.full(n, -1.0e-3))
    s.set_initial_entropy(y)
    s.solve()
    s._solution['energy_integrals'] = {
        **s._compute_step_energy_integrals(),
        'F_cmb': -5.0,
        'F_cmb_down': down,
    }
    with caplog.at_level(logging.INFO, logger='fwl.aragog.solver.entropy_solver'):
        out = s.get_state()
    assert (out.step_dE_F_cmb_down_J, out.step_dE_F_cmb_J) == (down, -5.0)
    line = next(
        r.getMessage() for r in caplog.records if 'CMB energy into the core' in r.getMessage()
    )
    assert line.endswith(f'CMB energy into the core {0.0 - down:.6g} J')

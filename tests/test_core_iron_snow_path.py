"""Smoke tests of the falling-crystal path on a Gaussian Earth-like core with the Fe-S liquidus.

The path marches the shell state down a fixed grid of knots that starts at the first crystals
of the structure. These tests run the real liquidus and profiles at low shell counts: the shell
state at every knot, the single front where the freezing composition falls outward, the front
of pure iron against the present inner-core model, the Earth inner core against the present
model with full sulfur rejection, the stop at the eutectic, and the grid anchoring.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from aragog.core import iron_snow as snow
from aragog.core.alloy import AlloyLiquidus, eutectic
from aragog.core.module import build_core_module_budget
from aragog.core.profiles import GaussianCoreProfiles
from tests.conftest import assert_legend_clear, opaque_legend

pytestmark = [pytest.mark.smoke, pytest.mark.timeout(60)]

R_CMB, P_CMB = 3480e3, 136e9
PROFILE = dict(rho_cen=12500.0, length_scale=7200e3, alpha=1.35e-5, c_p=840.0)
LATENT, BETA = 7.0e5, 0.5


def _profiles():
    return GaussianCoreProfiles(r_cmb=R_CMB, p_cmb=P_CMB, adiabat_mode='power_law', **PROFILE)


def _path(x0, n_shells=120, step=0.5):
    shells = snow.SnowShells.from_profiles(
        _profiles(), AlloyLiquidus({'S': x0}), n_shells=n_shells
    )
    return snow.SnowPath(shells, x0, latent_heat=LATENT, beta=BETA, step=step)


def _position(mass, m_ic):
    """Inner-core boundary in shells: k + (m_ic - Q_k) / dm_k for the shell k that holds it."""
    q = np.concatenate([[0.0], np.cumsum(mass)])
    k = min(int(np.searchsorted(q, m_ic, side='right')) - 1, mass.size - 1)
    return k + (m_ic - q[k]) / mass[k]


def _front_excess(f, col, chi):
    """Sulfur of the liquid on the front above its limit at a knot where the inner core grew:
    the F of the front shell when the front lies inside it, else the larger F of the shell that
    froze last and the front shell (a peak there holds its own F). The front shell is the first
    shell that the inner core ``chi`` does not fill."""
    lo = int(np.argmax(chi < col.mass))
    inside = lo == 0 or chi[lo] > 1e-9 * col.mass[lo]
    return col.s[lo] / col.m[lo] - (f[lo] if inside else max(f[lo], f[lo - 1]))


def _single_front(mass, x_on, sulfur):
    """Single front on shells (shells freeze from the centre while the mixed liquid above is
    below their freezing composition, the last one in part); written apart from the module."""
    total, m_ic, q = float(np.sum(mass)), 0.0, 0.0
    for dm, f in zip(mass, x_on):
        if f <= 0.0 or sulfur / (total - m_ic) >= f:
            break
        m_ic = min(total - sulfur / f, q + dm)
        q += dm
        if m_ic < q:
            break
    return m_ic


def test_shells_sample_the_profiles():
    """Shells of equal width: the masses add up to the core mass, and pressure, potential and
    adiabat at each centre are those of the profiles."""
    prof = _profiles()
    shells = snow.SnowShells.from_profiles(prof, AlloyLiquidus({'S': 0.02}), n_shells=64)
    assert shells.faces[0] == 0.0 and shells.faces[-1] == R_CMB
    np.testing.assert_allclose(np.diff(shells.faces), R_CMB / 64, rtol=1e-12)
    assert math.isclose(shells.mass.sum(), float(prof.enclosed_mass(R_CMB)), rel_tol=1e-10)
    rc = 0.5 * (shells.faces[1:] + shells.faces[:-1])
    np.testing.assert_allclose(shells.pressure, np.asarray(prof.pressure(rc)), rtol=1e-12)
    np.testing.assert_allclose(shells.potential, np.asarray(prof.potential(rc)), rtol=1e-12)
    np.testing.assert_allclose(
        shells.temperature(4000.0), np.asarray(prof.adiabat(rc, 4000.0)), rtol=1e-12
    )
    np.testing.assert_allclose(
        shells.x_eutectic, np.asarray(eutectic('S', shells.pressure)[1]), rtol=1e-12
    )


@pytest.mark.physics_invariant
@pytest.mark.parametrize('x0', [0.02, 0.03])
def test_path_holds_the_rules_at_every_knot(x0):
    """Down to 100 K below the first crystals: each shell holds its mass, no liquid lies inside
    the inner core, Fe and S close to 1e-12, no liquid shell or zone lies below its freezing
    composition by more than the rule tolerance, and the inner core never shrinks. No liquid
    shell or zone holds more sulfur than the next one above it by more than the rule tolerance:
    sulfur makes the liquid lighter, and the shells of a knot share one temperature profile, so
    sulfur alone sets the density order. Where the inner core grows, the liquid on its front
    holds no more sulfur than the F of the shell that limits the front (rule 1)."""
    path = _path(x0)
    seen = []

    def check(k, t, col):
        f = path.shells.x_freeze(t)
        chi = np.clip(col.m_ic - (np.cumsum(col.mass) - col.mass), 0.0, col.mass)
        if col.m_ic > (seen[-1][1] if seen else 0.0) + 1e-15 * col.mass.sum():
            assert _front_excess(f, col, chi) <= 1e-12
        live = col.kind != snow.SOLID
        np.testing.assert_allclose(
            col.m[live] + chi[live], col.mass[live], rtol=0, atol=1e-12 * col.mass.max()
        )
        held = (col.kind != snow.SOLID) & (col.m > 0.0)
        x = col.s[held] / col.m[held]
        assert np.all(x >= f[held] - snow.END_TOL)
        assert np.all(x[:-1] - x[1:] <= snow.END_TOL)
        assert np.all(col.m[chi >= col.mass] == 0.0)
        assert math.isclose(math.fsum(col.s), x0 * col.mass.sum(), rel_tol=1e-12)
        assert math.isclose(math.fsum(col.m) + col.m_ic, col.mass.sum(), rel_tol=1e-13)
        seen.append((t, col.m_ic))

    path.extend(path.t_first - 100.0, on_knot=check)
    t, m_ic = np.array(seen).T
    assert t.size == 200 and np.all(np.diff(t) == -0.5)
    assert np.all(np.diff(m_ic) >= 0.0) and m_ic[-1] > 0.0
    far = np.abs(
        [
            _position(path.shells.mass, a) - _position(path.shells.mass, b)
            for a, b in zip(path.inner_core[1:], m_ic)
        ]
    )
    assert far.max() <= 0.5 + 1e-9  # the surface between the shell centres


@pytest.mark.physics_invariant
def test_the_inner_core_takes_a_cold_layer_shell_by_shell():
    """800 shells, 2 wt% S, 0.125 K knots: the inner core forms at knot 55. In that knot the
    iron of cold zones higher up melts in the bottom run and leaves it cold up to shell 11; the
    peak of that layer is the lowest live shell. The inner core takes the shells one by one and
    each frozen peak gives way to the next, so the front stops at shell 11, the first shell whose
    F lies below the liquid, and the liquid lies between the F of shells 11 and 10. A layer taken
    to the F of the lowest shell at once sends 6.8 times more iron to the inner core."""
    path = _path(0.02, n_shells=800, step=0.125)
    seen = []

    def check(k, t, col):
        if col.m_ic > (seen[-1] if seen else 0.0) + 1e-15 * col.mass.sum():
            chi = np.clip(col.m_ic - (np.cumsum(col.mass) - col.mass), 0.0, col.mass)
            assert _front_excess(path.shells.x_freeze(t), col, chi) <= 1e-12
        seen.append(col.m_ic)

    path.extend(path.t_first - 60 * 0.125, on_knot=check)
    assert int(np.argmax(path.inner_core > 0.0)) == 55
    f = path.shells.x_freeze(path.t_first - 55 * 0.125)
    mass = path.shells.mass
    assert seen[54] == pytest.approx(math.fsum(mass[:11]), rel=1e-12)
    assert f[11] < f[10]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_single_front_where_the_freezing_composition_falls_outward(validation_plot):
    """At 0.01, 0.1 and 1 wt% S the boundary stays within 0.02 shells of the single front on the
    same shells at every knot where the freezing composition falls outward through the liquid
    (the bottom-up front that rejects all sulfur into the liquid)."""
    runs = {}
    for x0 in (0.0001, 0.001, 0.01):
        path = _path(x0, n_shells=160)
        sulfur = x0 * path.shells.mass.sum()
        rows = []

        def check(k, t, col, path=path, sulfur=sulfur, rows=rows):
            x_on = path.shells.x_freeze(t)
            live = col.kind != snow.SOLID
            if np.all(np.diff(x_on[live]) <= 0.0):
                ref = _position(col.mass, _single_front(col.mass, x_on, sulfur))
                rows.append((path.t_first - t, _position(col.mass, col.m_ic), ref))

        path.extend(path.t_first - 100.0, on_knot=check)
        cooled, front, ref = np.array(rows).T
        assert cooled.size >= 100  # the comparison covers most of the 200 knots
        assert np.abs(front - ref).max() < 0.02
        # discrimination: a front that freezes whole shells only misses by more than 0.02 shells
        assert (ref - np.floor(ref)).max() > 0.02
        runs[x0] = cooled, front, ref

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.0, 3.4))
        for n, (x0, (cooled, front, ref)) in enumerate(runs.items()):
            lw, at = (2.6, 1.6, 1.0)[n], slice(2 + 3 * n, None, 10)
            (line,) = ax.plot(
                cooled, front, '-', lw=lw, label=f'{100 * x0:g} wt% S, shell rules'
            )
            ax.plot(cooled[at], ref[at], 'o', mfc='none', ms=5, color=line.get_color())
        ax.plot(
            [],
            [],
            'o',
            mfc='none',
            ms=5,
            color=plt.rcParams['text.color'],
            label='single front',
        )
        ax.set_xlabel('cooling below the first crystals (K)')
        ax.set_ylabel('front (shells)')
        opaque_legend(ax, loc='lower right')
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'core_iron_snow_single_front')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_pure_iron_front_against_the_present_model(validation_plot):
    """Without sulfur (and at x -> 0) the surface of the inner core stays within 0.005 shells of
    the boundary of the present model (root of the superheat on the continuous profile), and
    the front of the rules, which freeze a shell at its centre, within 1 shell."""
    runs = {}
    for x0 in (0.0, 1e-6):
        path = _path(x0, n_shells=160)
        present = build_core_module_budget(
            {
                **PROFILE,
                'adiabat_mode': 'power_law',
                'melting_curve': 'alloy',
                'w_S': x0,
                'D_S': 0.0,
                'latent_heat': LATENT,
            },
            r_cmb=R_CMB,
            p_cmb_fallback=P_CMB,
        )
        rows = []

        def check(k, t, col, path=path, present=present, rows=rows):
            m_ref = float(present.profiles.enclosed_mass(float(present.r_icb(t))))
            rows.append(
                [path.t_first - t]
                + [_position(col.mass, m) for m in (path.inner_core[-1], m_ref, col.m_ic)]
            )

        path.extend(path.t_first - 100.0, on_knot=check)
        cooled, front, ref, rules = np.array(rows).T
        assert cooled.size == 200 and np.abs(rules - ref).max() <= 1.0
        assert np.abs(front - ref).max() <= 5e-3
        assert _position(path.shells.mass, path.inner_core[-1]) > 40.0  # through many shells
        runs[x0] = cooled, front, ref, rules

    def figure():
        import matplotlib.pyplot as plt

        fig, (top, low) = plt.subplots(2, 1, figsize=(5.0, 5.2), sharex=True)
        cooled, front, ref, rules = runs[0.0]
        top.plot(cooled, ref, '-', label='inner core at the centre')
        top.plot(cooled[4::10], front[4::10], 'o', mfc='none', ms=5, label='falling crystals')
        top.set_ylabel('front (shells)')
        opaque_legend(top, loc='lower right')
        low.plot(cooled, rules - ref, lw=1.0, label='shells of the rules')
        low.plot(cooled, front - ref, lw=2.0, label='surface')
        low.set_ylim(-0.75, 1.25)
        low.set_xlabel('cooling below the first crystals (K)')
        low.set_ylabel('difference (shells)')
        opaque_legend(low, loc='upper center', ncol=2)
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'core_iron_snow_pure_iron_front')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_earth_inner_core_radius_against_the_present_model(validation_plot):
    """Earth-like core with 1 wt% S, where the present model with full rejection (D_S = 0)
    stays bottom-up for 150 K: the inner-core radius of the falling-crystal model stays within
    1e-5 of the present one wherever that spans 20 shells or more. The shells of the rules alone
    miss it by up to 1.9 %."""
    x0 = 0.01
    path = _path(x0, n_shells=400)
    present = build_core_module_budget(
        {
            **PROFILE,
            'adiabat_mode': 'power_law',
            'melting_curve': 'alloy',
            'w_S': x0,
            'D_S': 0.0,
            'latent_heat': LATENT,
        },
        r_cmb=R_CMB,
        p_cmb_fallback=P_CMB,
    )
    width = R_CMB / 400
    rows = []

    def check(k, t, col):
        rows.append(
            (
                path.t_first - t,
                path.shells.radius_of(path.inner_core[-1]),
                float(present.r_icb(t)),
                path.shells.radius_of(col.m_ic),
            )
        )

    path.extend(path.t_first - 150.0, on_knot=check)
    cooled, r_fall, r_ref, r_rules = np.array(rows).T
    wide = r_ref >= 20 * width
    errors = np.abs(r_fall[wide] / r_ref[wide] - 1.0)
    stairs = np.abs(r_rules[wide] / r_ref[wide] - 1.0)
    assert errors.size > 50 and errors.max() < 1e-5 and 0.01 < stairs.max() < 0.019

    def figure():
        import matplotlib.pyplot as plt

        fig, (top, low) = plt.subplots(2, 1, figsize=(5.0, 4.4), sharex=True)
        top.plot(cooled, r_ref / 1e3, '-', label='inner core at the centre')
        top.plot(
            cooled[3::6], r_fall[3::6] / 1e3, 'o', mfc='none', ms=5, label='falling crystals'
        )
        top.set_ylabel('radius (km)')
        opaque_legend(top, loc='lower right')
        for miss, label in ((stairs, 'shells of the rules'), (errors, 'surface')):
            low.semilogy(cooled[wide][::3], np.maximum(miss[::3], 1e-7), lw=0.8, label=label)
        low.axhline(1e-5, ls='--', lw=1.0, label='tolerance, surface')
        low.set_ylim(3e-8, 1e3)
        low.set_yticks([1e-7, 1e-5, 1e-3, 1e-1])
        low.minorticks_off()
        low.set_xlabel('cooling below the first crystals (K)')
        low.set_ylabel('difference')
        opaque_legend(low, loc='upper center', ncol=2)
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'core_iron_snow_earth_inner_core')


@pytest.mark.physics_invariant
def test_path_stops_when_liquid_reaches_the_eutectic():
    """Bulk sulfur 0.9 of the lowest eutectic composition: within 1000 K a liquid shell reaches
    its eutectic. The table ends on the knot before the last valid one, and when the core
    reaches that end the path stops with a message that names the shell and the knot. Advanced
    again from the last valid knot, the named shell is the first liquid at its eutectic."""
    prof = _profiles()
    shells = snow.SnowShells.from_profiles(prof, AlloyLiquidus({'S': 0.01}), n_shells=60)
    x0 = 0.9 * float(shells.x_eutectic.min())
    path = snow.SnowPath(
        snow.SnowShells.from_profiles(prof, AlloyLiquidus({'S': x0}), n_shells=60),
        x0,
        latent_heat=LATENT,
        beta=BETA,
        step=0.5,
    )
    far = path.t_first - 1000.0
    last = {}
    with pytest.raises(snow.EutecticError) as first:
        path.extend(far, on_knot=lambda k, t, col: last.update(t=t, col=col.copy()))

    def past(col):
        x = np.divide(col.s, col.m, out=np.zeros_like(col.m), where=col.m > 0.0)
        return (
            (col.kind != snow.SOLID) & (col.m > 0.0) & (x >= path.shells.x_eutectic - snow.TOL)
        )

    stopped = last['col'].copy()
    snow.advance(stopped, path.shells.x_freeze(last['t'] - path.step))
    shell = int(str(first.value).split('shell ')[1].split()[0])
    assert (
        not past(last['col']).any() and past(stopped)[shell] and not past(stopped)[:shell].any()
    )
    table = path.table(far, path.t_first, path.t_first)  # the stop waits for the core
    assert path.knots[-1] > far and table.t_end == path.knots[-2]
    above = path.table(far, float(np.nextafter(table.t_end, np.inf)), path.t_first)
    assert above.t_end == table.t_end and above.n == table.n  # no stop above the end
    with pytest.raises(snow.EutecticError, match=r'eutectic.*shell \d+.*K') as err:
        path.table(far, table.t_end, path.t_first)
    assert f'{path.knots[-1] - path.step:.3f} K' in str(err.value)
    assert path.inner_core.size == path.knots.size > 100


def test_first_crystals_put_one_shell_on_its_freezing_composition():
    """At the first knot one shell sits at the bulk composition and none is colder."""
    path = _path(0.02)
    x_on = path.shells.x_freeze(path.t_first)
    assert x_on.max() == pytest.approx(0.02, rel=1e-9)
    assert np.all(path.shells.x_freeze(path.t_first + 0.01) < 0.02)


@pytest.mark.physics_invariant
def test_ten_extensions_equal_one():
    """The knots start at the first crystals, so a path extended in 10 parts equals the path
    extended at once, bit for bit, in inner core, moment and released heat."""
    a, b = _path(0.02), _path(0.02)
    a.extend(a.t_first - 50.0)
    for k in range(1, 11):
        b.extend(b.t_first - 5.0 * k + 0.13)
    b.extend(b.t_first - 50.0)
    for name in ('knots', 'inner_core', 'moment', 'released'):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))


def test_released_heat_is_latent_plus_gravitational():
    """The released heat of each knot is L times the inner-core growth plus beta times the
    change of the light-element moment sum(psi_i s_i); both are positive while S rises."""
    path = _path(0.03)
    path.extend(path.t_first - 60.0)
    q = LATENT * (path.inner_core - path.inner_core[0]) + BETA * (path.moment - path.moment[0])
    np.testing.assert_allclose(path.released, q, rtol=1e-13, atol=0.0)
    assert path.moment[-1] > path.moment[0] and path.released[-1] > 0.0
    with pytest.raises(ValueError, match='step'):
        snow.SnowPath(path.shells, 0.03, latent_heat=LATENT, beta=BETA, step=0.0)
    with pytest.raises(ValueError, match='beta'):
        snow.SnowPath(path.shells, 0.03, latent_heat=LATENT, beta=-1.0)


def test_released_heat_does_not_depend_on_the_path_length():
    """Down to the knot before the last, the released heat and the inner core are the same bits
    on a path that reaches 20 K and one that reaches 60 K; in the last interval, whose slope
    depends on where the path ends, they are refused."""
    a, b = _path(0.01), _path(0.01)
    a.extend(a.t_first - 20.0)
    b.extend(b.t_first - 60.0)
    for t in (a.knots[-2], 0.5 * (a.knots[-3] + a.knots[-2]), a.t_first - 7.3):
        assert a.released_at(t) == b.released_at(t)
        assert a.inner_core_at(t) == b.inner_core_at(t)
    with pytest.raises(ValueError, match='knot'):
        a.released_at(0.5 * (a.knots[-2] + a.knots[-1]))


def _zone_path(x0=1e-4):
    """Sulfur mass fraction ``x0`` on a steep adiabat (alpha 3e-5), 64 shells. At 1e-4, from about
    knot 100, 2 zones at the top lie over a run of liquid at F = 0; at knot 160 the shells need
    0.99996 of the sulfur on their freezing composition, at knot 161 1.008 of it."""
    prof = GaussianCoreProfiles(
        rho_cen=13000.0, length_scale=8e6, r_cmb=3480e3, p_cmb=136e9, alpha=3e-5, c_p=850.0
    )
    shells = snow.SnowShells.from_profiles(prof, AlloyLiquidus({'S': x0}), n_shells=64)
    return snow.SnowPath(shells, x0, latent_heat=7.5e5, beta=0.8)


@pytest.mark.physics_invariant
def test_zones_over_a_hot_run_reach_their_fixed_point_on_a_path():
    """The path reaches knot 160, where a state exists, and its state there is a fixed point."""
    path = _zone_path()
    path.extend(path.t_first - 160 * path.step)
    assert len(path.knots) == 161
    col = path._col.copy()
    snow.advance(col, path.shells.x_freeze(path.knots[-1]))
    for name in ('m', 's', 'kind'):
        np.testing.assert_array_equal(getattr(col, name), getattr(path._col, name))


@pytest.mark.physics_invariant
def test_zones_that_need_more_sulfur_than_the_liquid_holds_stop():
    """At knot 161 the shells need more sulfur on their freezing composition than the core
    holds, and the liquid at the centre is above the melting point of iron, so no state exists:
    the path stops with a message that names both amounts and keeps the knots before it."""
    path = _zone_path()
    with pytest.raises(
        snow.SulfurBudgetError, match='holds .* kg of sulfur and needs .*no state at this'
    ):
        path.extend(path.t_first - 161 * path.step)
    assert len(path.knots) == 161


def test_the_table_keeps_the_knots_before_a_stop_until_the_core_reaches_them():
    """The path stops at knot 161. A table that reaches past it ends at knot 159, the knot before
    the last valid one, and raises nothing while the core stays above that knot; when the lowest
    core temperature reaches it, the table raises the stop."""
    path = _zone_path()
    far = path.t_first - 200 * path.step
    table = path.table(far, path.t_first, path.t_first)
    assert table.n == 161 and table.t_end == path.knots[159] and table.t_last == path.knots[160]
    with pytest.raises(snow.SulfurBudgetError, match='no state at this knot'):
        path.table(far, table.t_end, path.t_first)
    assert len(path.knots) == 161


def test_a_path_with_3_valid_knots_builds_its_table():
    """At 1e-6 S the path stops at knot 3. 3 valid knots are the fewest that build a table: it
    ends at knot 1, and the stop is raised when the core reaches that end."""
    path = _zone_path(1e-6)
    far = path.t_first - 200 * path.step
    table = path.table(far, path.t_first, path.t_first)
    assert len(path.knots) == 3
    assert table.n == 3 and table.t_end == path.knots[1] and table.t_last == path.knots[2]
    above = path.table(far, float(np.nextafter(table.t_end, np.inf)), path.t_first)
    assert above.t_end == table.t_end and above.n == table.n  # no stop above the end
    with pytest.raises(snow.SulfurBudgetError, match='no state at this knot'):
        path.table(far, table.t_end, path.t_first)


def test_a_path_with_2_valid_knots_stops_a_core_above_its_first_crystals():
    """At 5e-7 S the path stops at knot 2. With 2 valid knots the table has no interval past its
    end, so the stop is raised at once, also for a core 1 K above its first crystals."""
    path = _zone_path(5e-7)
    t0 = path.t_first + 1.0
    with pytest.raises(snow.SulfurBudgetError, match='no state at this knot'):
        path.table(t0 - 200 * path.step, t0, t0)
    assert len(path.knots) == 2


def test_a_stop_raised_again_keeps_a_short_traceback():
    """Each later call past a stop raises a new copy of it, so neither the tables built above
    the stop nor the calls that reach it make the stop hold a longer traceback."""
    path = _zone_path()
    far = path.t_first - 200 * path.step
    depths = []
    for _ in range(4):
        table = path.table(far, path.t_first, path.t_first)
        with pytest.raises(snow.SulfurBudgetError) as info:
            path.table(far, table.t_end, path.t_first)
        depths.append(len(info.traceback))
    assert len(set(depths)) == 1


def test_below_its_last_knot_the_table_holds_the_values_of_that_knot():
    """The table does not extrapolate its last cubic: below the last valid knot the released heat
    and the capacity equal their values at that knot."""
    path = _zone_path()
    table = path.table(path.t_first - 200 * path.step, path.t_first, path.t_first)
    for t in (table.t_last - 0.01, table.t_last - 0.5, table.t_last - 50.0):
        assert float(table.released(t)) == float(table.released(table.t_last))
        assert float(table.capacity(t)) == float(table.capacity(table.t_last))


def test_a_density_refusal_prints_a_factor_below_the_bound():
    """The message gives the density factor to all its digits, so a factor just below the bound
    does not print as the bound itself."""
    shells = _path(0.03).shells
    with pytest.raises(ValueError, match='density factor') as info:
        snow.SnowPath(shells, 0.03, latent_heat=LATENT, beta=0.2 / 0.03 * (1.0 + 1e-12))
    assert float(str(info.value).split(' is ')[1].split(',')[0]) < snow.LIN_FACTOR_MIN


@pytest.mark.physics_invariant
def test_a_bulk_factor_on_the_bound_builds_the_path():
    """The largest beta with 1 - beta x0 at or above the bound builds the path; the next
    larger beta is refused."""
    shells = _path(0.03).shells
    beta = 0.2 / 0.03
    while 1.0 - beta * 0.03 < snow.LIN_FACTOR_MIN:
        beta = np.nextafter(beta, 0.0)
    while 1.0 - np.nextafter(beta, np.inf) * 0.03 >= snow.LIN_FACTOR_MIN:
        beta = np.nextafter(beta, np.inf)
    assert 0.0 <= 1.0 - beta * 0.03 - snow.LIN_FACTOR_MIN <= 1e-15
    snow.SnowPath(shells, 0.03, latent_heat=LATENT, beta=float(beta))
    with pytest.raises(ValueError, match='density factor'):
        snow.SnowPath(shells, 0.03, latent_heat=LATENT, beta=float(np.nextafter(beta, np.inf)))


def test_a_trace_of_sulfur_freezes_right_or_stops_where_the_melting_line_is_flat():
    """A core of 2368 km with 0.01 wt% S and 800 shells: at the step of a run and at 1/8 of it,
    round-off in the shell masses decides whether the front runs too far, and the check then
    stops the path. A path that does not stop, and every path with steps of 0.0078 K, ends 0.5 K
    below the first crystals where the freezing composition of the shells equals that of the
    mixed liquid, to 2e-4 of the core mass."""
    core = GaussianCoreProfiles(
        rho_cen=10680.0,
        length_scale=6.4e6,
        alpha=2.38e-5,
        c_p=850.0,
        r_cmb=2368e3,
        p_cmb=83.6e9,
    )
    shells = snow.SnowShells.from_profiles(core, AlloyLiquidus({'S': 1e-4}), n_shells=800)
    total, ends = shells.mass.sum(), {}
    for part in (1, 8, 16):
        path = snow.SnowPath(shells, 1e-4, latent_heat=7.5e5, beta=0.8, step=snow.STEP / part)
        try:
            path.extend(path.t_first - 0.5)
        except snow.ShellStateError as stop:
            assert part < 16 and 'front liquid holds more sulfur' in str(stop)
        else:
            ends[part] = path.inner_core[-1]
    x_on = shells.x_freeze(path.t_first - 0.5)
    inside = np.cumsum(shells.mass) - 0.5 * shells.mass
    excess = x_on - 1e-4 * total / (total - inside)
    top = int(np.argmax(x_on))
    k = top + int(np.argmax(excess[top:] < 0.0))
    want = inside[k - 1] + shells.mass[k] * excess[k - 1] / (excess[k - 1] - excess[k])
    assert 0.05 * total < want < 0.07 * total and 16 in ends
    np.testing.assert_allclose(list(ends.values()), want, rtol=0.0, atol=2e-4 * total)


def test_a_stop_within_2_knots_of_the_first_crystals_raises_at_once(monkeypatch):
    """With fewer than 3 valid knots the table has no interval past its end, so a stop at
    knot 2 raises when the table is built."""
    path = _path(0.02)
    calls = []

    def stop_at_knot_2(col, x_on):
        calls.append(1)
        if len(calls) == 2:
            raise snow.SulfurBudgetError('no state at this knot')

    monkeypatch.setattr(snow, 'advance', stop_at_knot_2)
    with pytest.raises(snow.SulfurBudgetError):
        path.table(path.t_first - 10.0, path.t_first, path.t_first)
    assert len(path.knots) == 2


@pytest.mark.physics_invariant
def test_the_path_stops_where_the_liquid_passes_the_density_bound():
    """With beta = 0.2 / 0.031 the bulk factor 1 - beta x0 is 0.806; at knot 30 the richest
    liquid passes 0.031, where the factor falls below 0.8, the bound of the core alloy density
    law, and the path stops with the knots before it when the core reaches the end of the
    table. A bulk factor below the bound is refused when the path is built."""
    shells = _path(0.03).shells
    path = snow.SnowPath(shells, 0.03, latent_heat=LATENT, beta=0.2 / 0.031, step=0.5)
    far = path.t_first - 60.0
    table = path.table(far, path.t_first, path.t_first)  # the stop waits for the core
    assert len(path.knots) == 30 and table.t_end == path.knots[28]
    above = path.table(far, float(np.nextafter(table.t_end, np.inf)), path.t_first)
    assert above.t_end == table.t_end and above.n == table.n  # no stop above the end
    with pytest.raises(snow.DensityFactorError, match='density factor'):
        path.table(far, table.t_end, path.t_first)
    with pytest.raises(ValueError, match='density factor'):
        snow.SnowPath(shells, 0.03, latent_heat=LATENT, beta=0.2 / 0.0299)


@pytest.mark.physics_invariant
@pytest.mark.timeout(180)
def test_the_direct_solve_keeps_the_states_the_passes_reach(monkeypatch):
    """Up to knot 159 the passes reach the fixed point, at many knots only after more than 200
    passes. With the direct solve the path keeps the inner core of the passes, and its released
    heat differs by more than 0 and at most beta max|psi| TOL M: the passes stop within TOL of
    the freezing composition, the solve puts each zone on it."""
    fast = _zone_path()
    fast.extend(fast.t_first - 159 * fast.step)
    monkeypatch.setattr(snow, '_SOLVE_AFTER', snow._MAX_PASSES + 1)
    slow = _zone_path()
    slow.extend(slow.t_first - 159 * slow.step)
    np.testing.assert_array_equal(fast.inner_core, slow.inner_core)
    sh = fast.shells
    bound = fast.beta * np.abs(sh.potential).max() * snow.TOL * sh.mass.sum()
    assert 0.0 < np.max(np.abs(fast.released - slow.released)) <= bound


def _slow_knots(monkeypatch, path, drop):
    """Each knot of ``path`` down to ``drop`` [K] below its first crystals that the passes alone
    end after ``_SOLVE_AFTER`` passes, from 1 start by the passes alone (``slow``) and with the
    direct solve (``fast``): the columns, their passes, the passes at which the kind of a shell
    changed (``changes``) and the passes at which the solve ran (``tries``)."""
    solve, rule_pass, advance = snow._solve_zones, snow._pass, snow.advance
    rows, total = [], path.shells.mass.sum()

    def knot(col, f, direct):
        run = SimpleNamespace(col=col, passes=0, changes=[], tries=[], inside=False)

        def counted(c, f):
            if run.inside:
                return rule_pass(c, f)
            kinds, run.passes = c.kind.copy(), run.passes + 1
            acted = rule_pass(c, f)
            if (c.kind != kinds).any():
                run.changes.append(run.passes)
            return acted

        def tried(c, f):
            run.tries.append(run.passes)
            run.inside = True
            fixed = solve(c, f)
            run.inside = False
            return fixed

        with monkeypatch.context() as m:
            m.setattr(snow, '_pass', counted)
            m.setattr(snow, '_solve_zones', tried if direct else lambda *_: None)
            advance(col, f)
        return run

    def both(col, f):
        start = col.copy()
        slow = knot(col, f, False)
        if slow.passes > snow._SOLVE_AFTER:
            rows.append(SimpleNamespace(slow=slow, fast=knot(start, f, True)))

    with monkeypatch.context() as m:
        m.setattr(snow, 'advance', both)
        path.extend(path.t_first - drop)
    for r in rows:
        np.testing.assert_array_equal(r.fast.col.kind, r.slow.col.kind)
        assert abs(r.fast.col.m_ic - r.slow.col.m_ic) <= 1e-11 * total
        heat = [
            LATENT * c.m_ic + BETA * (c.moment() - path.moment[0])
            for c in (r.fast.col, r.slow.col)
        ]
        assert heat[0] == pytest.approx(heat[1], rel=1e-9)
    return rows


@pytest.mark.physics_invariant
@pytest.mark.timeout(180)
def test_the_direct_solve_moves_the_inner_core_and_stacked_runs(monkeypatch):
    """A core with 3 wt% S on 100 shells: at about 73 K below its first crystals, the zones lie
    over 2 runs of liquid and the inner core grows, and the passes alone need up to about 750
    passes. The direct solve ends each knot by pass 200, with the same kinds of shell and, from
    the same start, the same inner core to 1e-11 of the core mass and the same heat to 1e-9."""
    path = _path(0.03, n_shells=100, step=0.125)
    rows = _slow_knots(monkeypatch, path, 74.0)
    assert max(r.slow.passes for r in rows) > 3 * snow._SOLVE_AFTER
    assert all(r.fast.passes <= snow._SOLVE_AFTER + 1 for r in rows)
    last = rows[-1].fast.col
    runs = np.flatnonzero(np.diff(last.kind == snow.LIQUID, prepend=False)).size
    assert last.m_ic > 0.0 and runs >= 3  # both ends of the lower run, a start of the upper


@pytest.mark.physics_invariant
def test_the_direct_solve_waits_until_the_shells_keep_their_kinds(monkeypatch):
    """An Earth core with 2 wt% S on 100 shells: 14.5 K below its first crystals a shell still
    changes its kind at pass 106. The direct solve must not run at pass 200, where the kinds
    are 94 passes old, but at pass 400, and it ends where the passes alone end."""
    core = GaussianCoreProfiles(
        rho_cen=13000.0, length_scale=8e6, r_cmb=3480e3, p_cmb=136e9, alpha=1.3e-5, c_p=850.0
    )
    shells = snow.SnowShells.from_profiles(core, AlloyLiquidus({'S': 0.02}), n_shells=100)
    path = snow.SnowPath(shells, 0.02, latent_heat=LATENT, beta=BETA)
    rows = _slow_knots(monkeypatch, path, 14.6)
    late = [r for r in rows if max(r.slow.changes, default=0) > 100]
    assert late and all(r.fast.passes < r.slow.passes for r in late)
    for r in rows:
        for n in r.fast.tries:
            assert n >= 200 and not any(n - 100 < c <= n for c in r.fast.changes)


@pytest.mark.physics_invariant
def test_table_capacity_integrates_to_the_released_heat():
    """The capacity the core rate takes from the table integrates to the released heat that
    the ledger books, on cubic pieces across many knots, and is 0 above the lowest
    temperature reached."""
    from scipy.integrate import quad

    path = _path(0.01)
    t_low = path.t_first - 6.3
    table = path.table(t_low, path.t_first, path.t_first)
    cap = lambda t: float(table.capacity(t))  # noqa: E731
    knots = [path.t_first - k * path.step for k in range(int(6.3 / path.step) + 1)] + [t_low]
    total = math.fsum(
        quad(cap, b, a, epsabs=0.0, epsrel=1e-13)[0] for a, b in zip(knots, knots[1:])
    )
    assert total == pytest.approx(float(table.released(t_low)), rel=1e-11)
    assert float(table.released(t_low)) > 0.0 and float(table.released(path.t_first)) == 0.0
    above = path.table(t_low, path.t_first - 2.0, path.t_first)
    assert float(above.capacity(path.t_first - 1.0)) == 0.0
    assert float(above.capacity(path.t_first - 3.0)) == float(
        table.capacity(path.t_first - 3.0)
    )


@pytest.mark.physics_invariant
def test_a_call_that_ends_at_its_start_temperature_is_taken():
    """A call that cools 20 K below the first crystals and ends at its start temperature, bit
    for bit, grew crystals; the next start at that temperature takes the end of the call and
    keeps its inner core and lowest temperature."""
    path = _path(0.02)
    state = snow.CoreSnow(path)
    t0 = path.t_first + 2.0
    state.start(t0)
    state.begin_call(t0)
    state.table()
    state.root('turn', path.t_first - 20.0)
    state.end_call(t0)
    grown = state.result
    assert grown.t_core == t0 and grown.inner_core > 0.0
    state.start(t0)
    assert state.entry == grown == state.result

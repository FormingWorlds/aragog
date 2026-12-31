"""Heat of the melt that freezes on a lid, against a count of parcels of melt and crystals.

Module under test: ``aragog.lid_supply`` with the heat of ``aragog.separation``.
Physics context: ../docs/Explanations/surface_lid.md.
"""

from __future__ import annotations

import itertools
import json
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from hypothesis import assume, example, given
from hypothesis import strategies as st
from scipy.constants import Julian_year

from aragog.lid_supply import (
    check_melt_budget,
    counterflow_heat,
    lid_growth_rate,
    melt_budget,
    smoothed_heat_jump,
)
from aragog.separation import heat_of_moving_melt
from tests.conftest import write_ps_table
from tests.test_lid_supply_solver import _column, _set_lid

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60), pytest.mark.physics_invariant]
STORE = Path(__file__).parent / 'validation/data/lid_supply_heat_tables.npz'
PROVENANCE = STORE.with_name('lid_supply_heat_tables_provenance.json')


def boundary_values(pressure):
    """Read the stored tables of MgSiO3 at both ends of the mush, without the code of Aragog.

    Return the temperature at the solidus [K], that at the liquidus above it [K], the entropy
    between them [J/kg/K] and the heat capacities of crystals and melt there [J/kg/K].
    """
    with np.load(STORE) as z:
        out, ends = {}, {}
        for phase, boundary in (('solid', 'solidus'), ('melt', 'liquidus')):
            ends[phase] = np.interp(pressure, z['P'], z[boundary])
            for name in ('temperature', 'heat_capacity'):
                at_nodes = [
                    np.interp(ends[phase], z[f'S_{phase}'], v) for v in z[f'{name}_{phase}']
                ]
                out[name, phase] = float(np.interp(pressure, z['P'], at_nodes))
    return dict(
        solidus=out['temperature', 'solid'],
        width=out['temperature', 'melt'] - out['temperature', 'solid'],
        gap=ends['melt'] - ends['solid'],
        crystals=out['heat_capacity', 'solid'],
        melt=out['heat_capacity', 'melt'],
    )


VALUES = boundary_values(4.0e7)
RHO = 2900.0  # density of the top cell [kg/m³]
F_C = 0.02  # conduction and convection below the lid [W/m²]
FRACTIONS = (0.03, 0.1, 0.3, 0.6, 0.9)  # melt fraction of the top cell [1]
SHARES = (1.0, 0.5, 0.1)  # share of the crystals that stays on the lid [1]
SUPPLIES = (0.3, 0.9, 1.1, 30.0)  # melt that can rise, over the melt that can freeze [1]


class Mush:
    """Mush at 1 pressure in which the temperature is linear in the entropy.

    The heat capacity of each phase is constant. The default values are those of the tables of
    MgSiO3 at 40 MPa. The heat of the melt, counted down from the liquidus, and that of the
    crystals, counted up from the solidus, add up to the heat of the mush at each melt fraction
    only for ``c_l = c_s + A / 2``, with ``A`` the entropy between solidus and liquidus. The
    tables meet this within 0.3 % of ``c_l - c_s``.
    """

    def __init__(
        self,
        solidus=VALUES['solidus'],
        width=VALUES['width'],
        gap=VALUES['gap'],
        crystals=VALUES['crystals'],
        melt=VALUES['melt'],
    ):
        """Take temperatures [K], the entropy gap and the heat capacities [J/kg/K]."""
        self.T_s, self.D, self.A = solidus, width, gap
        self.c_s, self.c_l = crystals, melt
        self.H = float(self.excess(1.0))
        self.first, self.last = heat_of_moving_melt(self, np.array([4.0e7]), 'phase')

    def _lookup_at_phase_boundary(self, name, pressure, phase):
        """Return the temperature [K] or heat capacity [J/kg/K] at the solidus or liquidus."""
        values = {
            'temperature': (self.T_s, self.T_s + self.D),
            'heat_capacity': (self.c_s, self.c_l),
        }
        return np.full_like(pressure, values[name][phase == 'melt'])

    def solidus_entropy(self, pressure):
        """Return the entropy at the solidus [J/kg/K]."""
        return np.full_like(pressure, 2474.0)

    def liquidus_entropy(self, pressure):
        """Return the entropy at the liquidus [J/kg/K]."""
        return np.full_like(pressure, 2474.0 + self.A)

    def excess(self, x):
        """Heat that takes 1 kg from the solidus to the melt fraction ``x`` [J/kg]."""
        return self.A * (self.T_s * x + 0.5 * self.D * x**2)

    def heat(self, x):
        """Heat of the moving melt from the code at the melt fraction ``x`` [J/kg]."""
        return self.first[0] + x * (self.last[0] - self.first[0])

    def counterflow(self, x, share):
        """Heat that moves against the crystals for 1 kg of arriving melt, from the code [J/kg]."""
        return counterflow_heat(x, self.first[0], self.last[0], share)

    def grow(self, x, share, drive, largest, supply=None, counterflow=None, xp=np):
        """Growth [kg/m²/s] and heat lost by the cell [W/m²] with the law of the code.

        Callables of a wrong law replace the heat of the rising melt, ``supply(x)``, and that of
        the counterflow for 1 kg of arriving melt, ``counterflow(x, share)`` [J/kg].
        """
        supply = supply or self.heat
        counterflow = counterflow or self.counterflow
        speed, loss, _ = lid_growth_rate(
            drive + F_C,
            F_C,
            largest * supply(x),
            RHO,
            self.excess(x),
            self.H,
            1.0e5,
            share,
            counterflow(x, share),
            xp=xp,
        )
        return RHO * np.asarray(speed), np.asarray(loss)


def count(mush, x, share, drive, largest):
    """Slowest growth [kg/m²/s] that a balance of melt and crystals allows, by bisection.

    In 1 s and on 1 m² the mass ``melt`` arrives and ``crystals`` arrive, or fall back where the
    number is negative. Both have the temperature of the top cell. They cool and freeze to rock
    at the solidus and give the lid the heat ``drive``. The heat of the melt follows from the
    liquidus and that of the crystals from the solidus, without the heat of moving melt.
    """
    melt_heat = mush.H - mush.c_l * (1.0 - x) * mush.D
    crystal_heat = mush.c_s * x * mush.D
    low, high = 0.0, drive / (melt_heat - crystal_heat)
    for _ in range(100):
        melt = 0.5 * (low + high)
        crystals = (drive - melt * melt_heat) / crystal_heat
        growth = melt + crystals
        if melt - x * growth <= largest and growth >= share * melt:
            low = melt
        else:
            high = melt
    return growth


def largest_error(mush, wrong=None, xp=np):
    """Largest relative error of the growth against the count over all cases [1]."""
    drive, errors = 5.0, []
    for x, share, ratio in itertools.product(FRACTIONS, SHARES, SUPPLIES):
        largest = ratio * drive / mush.heat(x)
        growth, _ = mush.grow(x, share, drive, largest, **(wrong or {}), xp=xp)
        errors.append(abs(growth / count(mush, x, share, drive, largest) - 1.0))
    assert len(errors) == 60
    return max(errors)


def wrong_laws(mush):
    """Heats that a wrong formula, or a repair at only 1 of the 2 places, would use."""

    def both(heat):
        """Use ``heat(x)`` [J/kg] for the rising melt and for the melt that freezes."""
        return dict(supply=heat, counterflow=lambda x, share: (1.0 - share * x) * heat(x))

    def mixture(x):
        """Return the heat T dS that melts the mush [J/kg]."""
        return (mush.T_s + x * mush.D) * mush.A

    supply = dict(supply=lambda x: mush.H)
    freezing = dict(counterflow=lambda x, share: None)  # the law then takes the whole interval
    return {
        'interval in the supply only': supply,
        'interval in the freezing only': freezing,
        'interval in both': supply | freezing,
        'no heat of the crystals': both(lambda x: mixture(x) - mush.D * x * mush.c_l),
        'heat capacities exchanged': both(
            lambda x: mixture(x) - mush.D * (x * mush.c_s + (1.0 - x) * mush.c_l)
        ),
        'heat at the liquidus': both(lambda x: mush.last[0]),
    }


@pytest.fixture(params=['numpy', 'jax'])
def xp(request):
    """Run the same cases with both array libraries in double precision."""
    if request.param == 'numpy':
        return np
    jax = pytest.importorskip('jax')
    jax.config.update('jax_enable_x64', True)
    return jax.numpy


def test_the_growth_equals_a_count_of_melt_and_crystals(xp):
    """In 60 cases the growth lies within 1 % of the count, which never uses ``L(x)``."""
    assert largest_error(Mush(), xp=xp) < 0.01


@pytest.mark.parametrize('name', list(wrong_laws(Mush())))
def test_a_wrong_heat_fails_the_count(name):
    """Each wrong heat changes the growth by more than 10 % in at least 1 of the 60 cases."""
    mush = Mush()
    assert largest_error(mush, wrong_laws(mush)[name]) > 0.10


@given(
    solidus=st.floats(500.0, 6000.0),
    width=st.floats(1.0, 1500.0),
    gap=st.floats(200.0, 3000.0),
    crystals=st.floats(500.0, 2500.0),
    x=st.floats(0.05, 0.999),
    share=st.floats(0.0, 1.0),
    drive=st.floats(1.0e-3, 1.0e6),
    ratio=st.floats(1.0e-3, 1.0e3),
)
def test_the_growth_follows_the_count_in_any_consistent_mush(
    solidus, width, gap, crystals, x, share, drive, ratio
):
    """Where the heats of melt and crystals add up to that of the mush, the growth equals the count
    within 1 %. The cell loses between ``F_c`` and the heat that the lid takes."""
    mush = Mush(solidus, width, gap, crystals, crystals + 0.5 * gap)
    assume(mush.first[0] > 0.05 * solidus * gap)
    largest = ratio * drive / mush.heat(x)
    growth, loss = mush.grow(x, share, drive, largest)
    exact = count(mush, x, share, drive, largest)
    assert growth == pytest.approx(exact, rel=0.01, abs=1.0e-9 * drive / mush.excess(x))
    assert F_C * (1.0 - 1.0e-9) - 1.0e-9 * drive <= loss <= (drive + F_C) * (1.0 + 1.0e-12)


def switch_of_the_limits(mush, x, share):
    """Heat of the melt that rises over the drive at which both limits give the same speed [1]."""
    counterflow = mush.counterflow(x, share)
    return counterflow / (share * mush.excess(x) + counterflow)


@pytest.mark.parametrize('share', SHARES)
def test_the_growth_follows_the_count_where_the_other_limit_takes_over(share):
    """From 2 % melt on the growth holds within 0.7 % at the melt supply where both limits give the
    same speed. A misfit of the heats counts most there, so the mush has consistent heats."""
    mush = Mush(melt=VALUES['crystals'] + 0.5 * VALUES['gap'])
    for x in (0.02, *FRACTIONS):
        switch, speeds = switch_of_the_limits(mush, x, share), []
        for ratio in (0.98 * switch, switch, min(1.02 * switch, 1.0)):
            inputs = x, share, 5.0, ratio * 5.0 / mush.heat(x)
            speeds.append(float(mush.grow(*inputs)[0]))
            assert speeds[-1] == pytest.approx(count(mush, *inputs), rel=7.0e-3)
        assert speeds[0] > speeds[1] * (1.0 + 1.0e-3)
        assert speeds[2] == pytest.approx(speeds[1], rel=5.0e-3)


def slower(mush, x, share, melt_heat):
    """Part by which the lid of the law grows slower than that of the count [1], for a drive of
    5 W/m² and rising melt that can bring ``melt_heat`` [W/m²]."""
    inputs = x, share, 5.0, melt_heat / mush.heat(x)
    return 1.0 - float(mush.grow(*inputs)[0]) / count(mush, *inputs)


@pytest.mark.parametrize(
    'x, expected',
    [
        (0.02, (0.020, 0.033, 0.059, 0.128)),
        (0.05, (0.006, 0.011, 0.022, 0.051)),
        (0.14, (0.002, 0.003, 0.006, 0.015)),
    ],
)
def test_the_misfit_of_the_tables_counts_most_where_the_limits_switch(x, expected):
    """The largest differences between law and count are those of the table in
    ../docs/Validation/surface_lid.md, with all, 50 %, 25 % and 10 % of the crystals kept."""
    mush = Mush()
    for share, largest in zip((1.0, 0.5, 0.25, 0.1), expected):
        supplies = 5.0 * switch_of_the_limits(mush, x, share) * np.linspace(0.98, 1.02, 801)
        errors = [slower(mush, x, share, melt_heat) for melt_heat in supplies]
        assert min(errors) > 0.0 and max(errors) == pytest.approx(largest, abs=5.0e-4)


@pytest.mark.parametrize('x, largest', [(0.05, 0.35), (0.14, 0.13), (0.2, 0.08)])
def test_the_misfit_of_the_tables_is_larger_at_high_pressure(x, largest):
    """At 6.6 GPa the lid of the law grows 2 % to 5 % slower than that of the count where 1 limit
    sets the speed, and much slower where they switch."""
    mush = Mush(**json.loads(PROVENANCE.read_text())['mush_at_6.6_GPa'])
    assert mush.c_l - mush.c_s == pytest.approx(1.23 * mush.A / 2, rel=5.0e-3)
    for melt_heat in (0.0, 50.0):  # freezing alone, and more melt than can freeze
        assert 0.02 < slower(mush, x, 1.0, melt_heat) < 0.05
    errors = [slower(mush, x, 1.0, melt_heat) for melt_heat in np.linspace(0.0, 5.5, 1001)]
    assert max(errors) == pytest.approx(largest, abs=6.0e-3)


@pytest.mark.parametrize('share', [0.0, 0.5, 1.0])
def test_limits_with_the_heat_of_the_whole_interval(xp, share):
    """The heat of the whole interval is right in 2 limits, and there both laws agree: a mush that
    melts at 1 temperature, and clear melt at or above the liquidus that keeps all crystals."""
    narrow = Mush(width=0.0)
    interval = wrong_laws(narrow)['interval in both']
    for x, ratio in itertools.product((0.0, *FRACTIONS, 1.0), SUPPLIES):
        inputs = x, share, 5.0, ratio * 5.0 / narrow.H
        for new, old in zip(
            narrow.grow(*inputs, xp=xp), narrow.grow(*inputs, **interval, xp=xp)
        ):
            assert new == pytest.approx(old, rel=1.0e-12)
    mush = Mush()
    counterflow = mush.counterflow(1.0, share)
    for excess in (mush.H, 1.2 * mush.H):
        fixed = 5.0, 0.0, 1.0e9, RHO, excess, mush.H, 1.0e5, share
        new, old = (float(lid_growth_rate(*fixed, m, xp=xp)[0]) for m in (counterflow, None))
        assert new >= old and (new > 0.0) == (share > 0.0)  # share 0 leaves no rock on the lid
        assert (new == pytest.approx(old, rel=1.0e-12)) == (share != 0.5)


def budget_of(mush, strength, share):
    """Return the melt budget at 1025 melt fractions for the mass flux ``strength x³ (1 - x)``."""
    x = np.linspace(0.0, 1.0, 1025)

    def law(v):
        """Return the mass flux of the melt against the crystals [kg/m²/s]."""
        return strength * v**3 * (1.0 - v)

    return melt_budget(mush, np.array([4.0e7]), law, x, x, mush.H, share)


def largest_flux(budget, mush, x):
    """Largest mass flux [kg/m²/s] at ``x`` from the supply of the budget."""
    return np.interp(x, budget.fraction, budget.supply) / mush.heat(x)


def check(mush, budget, x, drive, growth, loss):
    """Pass a growth [kg/m²/s] and a heat loss [W/m²] to the check of the solver."""
    state = dict(rho=RHO, dh=mush.excess(x), q_b=drive + F_C, F_c=F_C)
    check_melt_budget(budget, x, **state, F_base=loss, speed=growth / RHO)


@given(
    x=st.floats(1.0e-6, 1.0),
    share=st.floats(0.0, 1.0),
    drive=st.floats(1.0e-3, 1.0e6),
    strength=st.floats(1.0e-9, 1.0e3),
)
@example(x=0.3125, share=5.0e-324, drive=308761.0, strength=24.0)  # the growth underflows
def test_the_check_accepts_the_law(x, share, drive, strength):
    """The growth of the law passes at each melt fraction, share, heat flux and melt supply."""
    mush = Mush()
    budget = budget_of(mush, strength, share)
    growth = mush.grow(x, share, drive, largest_flux(budget, mush, x))
    check(mush, budget, x, drive, *growth)


@pytest.mark.parametrize(
    'name', ['interval in the supply only', 'interval in the freezing only']
)
def test_the_check_refuses_the_heat_of_the_whole_interval(name):
    """The check refuses each growth that is slower than the law, so with the heat of the whole
    interval at 1 place it refuses some of 75 cases, and with that heat at both places all."""
    mush, refused = Mush(), {name: 0, 'interval in both': 0}
    for x, share, strength in itertools.product(
        FRACTIONS, SHARES, (1e-3, 1e-2, 0.1, 1.0, 10.0)
    ):
        budget = budget_of(mush, strength, share)
        inputs = x, share, 5.0, largest_flux(budget, mush, x)
        right, _ = mush.grow(*inputs)
        for law in refused:
            growth, loss = mush.grow(*inputs, **wrong_laws(mush)[law])
            slower = bool(growth < right * (1.0 - 1.0e-5))
            with pytest.raises(RuntimeError, match='the lid ') if slower else nullcontext():
                check(mush, budget, x, 5.0, growth, loss)
            refused[law] += slower
    assert 10 < refused[name] < 65
    assert refused['interval in both'] == 75


@pytest.mark.parametrize('share', [1.0e-300, 1.0e-9, 1.0e-3, 1.0])
def test_the_check_refuses_a_front_that_stands_still(share):
    """However few crystals must stay on the lid, a front that takes none of them fails."""
    mush = Mush()
    budget = budget_of(mush, 10.0, share)
    right = mush.grow(0.4, share, 5.0, largest_flux(budget, mush, 0.4))
    check(mush, budget, 0.4, 5.0, *right)
    with pytest.raises(RuntimeError, match='keeps the share 0 '):
        check(mush, budget, 0.4, 5.0, 0.0, 5.0 + F_C)


@pytest.mark.parametrize('strength, message', [(1.0e-3, 'needs melt'), (10.0, 'keeps')])
def test_the_check_finds_a_growth_that_is_a_little_too_slow(strength, message):
    """A growth 1e-4 below that of the law fails, where melt that rises or that freezes sets it."""
    mush = Mush()
    budget = budget_of(mush, strength, 1.0)
    growth, _ = mush.grow(0.1, 1.0, 5.0, largest_flux(budget, mush, 0.1))
    for factor in (1.0, 1.0 - 1.0e-4):
        slow = factor * growth
        state = slow, 5.0 + F_C - slow * mush.excess(0.1)
        if factor == 1.0:
            check(mush, budget, 0.1, 5.0, *state)
        else:
            with pytest.raises(RuntimeError, match=message):
                check(mush, budget, 0.1, 5.0, *state)


def test_the_check_adds_only_the_heat_of_the_numerical_width():
    """Close to the solidus the law adds the part ``1 - dh / W`` of the heat that is missing. The
    check refuses a cell that takes 1 % more, which melt that rises cannot bring."""
    mush = Mush()
    x = 5.0e-4
    budget = budget_of(mush, 1.0, 0.0)
    supply = np.interp(x, budget.fraction, budget.supply)
    drive = 1.25 * supply
    growth, loss = mush.grow(x, 0.0, drive, largest_flux(budget, mush, x))
    added = 1.0 - mush.excess(x) / smoothed_heat_jump(mush.excess(x), mush.H)
    assert added > 0.5 and loss - F_C == pytest.approx(supply + added * (drive - supply))
    check(mush, budget, x, drive, growth, loss)
    with pytest.raises(RuntimeError, match='needs melt'):
        check(mush, budget, x, drive, growth, loss + 0.01 * drive)


@pytest.fixture(scope='module')
def tables(tmp_path_factory):
    """Write the stored tables of MgSiO3 as files and return their folder."""
    folder = tmp_path_factory.mktemp('mgsio3')
    with np.load(STORE) as z:
        for key in (key for key in z.files if z[key].ndim == 2):
            name, phase = key.rsplit('_', 1)
            path = folder / f'{name.replace("dTdPs", "adiabat_temp_grad")}_{phase}.dat'
            write_ps_table(path, z['P'], z[f'S_{phase}'], z[key])
        for key in ('solidus', 'liquidus'):
            rows = '\n'.join(f'{p:.17g} {s:.17g}' for p, s in zip(z['P'], z[key]))
            head = f'# 5 {z["P"].size}\n#\n#\n#\n# 1 1\n'
            (folder / f'{key}_P-S.dat').write_text(f'{head}{rows}\n')
    return folder


@pytest.mark.reference_pinned
def test_the_solver_grows_the_lid_as_the_count(tables, validation_plot):
    """Over 2 % to 35 % melt of MgSiO3 a lid of 300 m grows in the solver as in the count, within
    1 %, and within 3 % between 4.7 % and 5 % melt, where the limits switch. With the heat of the
    whole interval the solver misses the count by at least 8 % and by up to more than 90 %."""
    marks = np.geomspace(0.02, 0.35, 25)
    x, curves = np.union1d(marks, np.linspace(0.047, 0.050, 121)), {}
    switch = (x >= 0.047) & (x <= 0.050)
    for share, at_switch in ((1.0, 0.008), (0.25, 0.028)):
        s, whole = (
            _column(share=share, thin=True, heat=heat, grain=1.0e-2, eos_dir=tables)
            for heat in ('phase', 'interval')
        )
        lids, others = ([_set_lid(c, v, 300.0, surface=500.0) for v in x] for c in (s, whole))
        for lid in lids + others:
            assert lid.rates.w == lid.rates.stop == 1.0 and lid.surf.T_s == 500.0
        mush, law = Mush(**boundary_values(s._lid_P)), s.state.separation_law(lid=True)
        exact = [
            count(mush, v, share, lid.surf.q_b - lid.F_c, law(np.array([[v]])).item()) / lid.rho
            for v, lid in zip(x, lids)
        ]
        speeds = [np.array([lid.rates.speed for lid in run]) for run in (lids, others)]
        error, missed = (np.abs(speed / exact - 1.0) for speed in speeds)
        assert np.max(error[~switch]) < 0.01 and np.min(missed) > 0.08 and np.max(missed) > 0.9
        assert np.max(error[switch]) == pytest.approx(at_switch, abs=1.0e-3)
        curves[share] = [1.0e3 * Julian_year * np.asarray(v) for v in (exact, *speeds)]
    # The crystals that stay change the speed only where they limit it.
    ratio = curves[1.0][1] / curves[0.25][1]
    np.testing.assert_allclose(ratio[x < 0.047], 1.0, rtol=1.0e-12)
    assert np.all(ratio[x > 0.05] > 3.0)

    def figure():
        """Show the speed of the front in mm/yr against the melt fraction of the top cell."""
        import matplotlib.pyplot as plt

        from tests.conftest import assert_legend_clear

        fig, ax = plt.subplots(figsize=(7.0, 3.6))
        for i, (share, (exact, code, whole)) in enumerate(curves.items()):
            ax.loglog(x, code, color=f'C{i}', label=f'{share:.0%} of crystals stay')
            ax.plot(x, whole, '--', color=f'C{i}')
            ax.plot(marks, np.interp(marks, x, exact), 'o', mfc='none', ms=4, color=f'C{i}')
        plain = plt.rcParams['text.color']
        ax.plot([], [], 'o', mfc='none', ms=4, color=plain, label='Count')
        ax.plot([], [], '--', color=plain, label='Whole interval')
        ax.set(xlabel='Melt in the top cell (%)', ylabel='Growth (mm/yr)')
        ax.set_xticks([0.02, 0.05, 0.1, 0.2], labels=['2', '5', '10', '20'])
        ax.xaxis.set_minor_formatter('')
        ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=True, framealpha=1.0)
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'lid_supply_heat')

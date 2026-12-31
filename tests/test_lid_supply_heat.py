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
    LidSupply,
    MeltBudget,
    check_melt_budget,
    counterflow_heat,
    lid_growth_rate,
)
from aragog.separation import (
    face_flux,
    heat_flux_law,
    heat_of_moving_melt,
    peak_melt_fraction,
)

pytestmark = [pytest.mark.unit, pytest.mark.timeout(60), pytest.mark.physics_invariant]
TABLE = json.loads(
    (Path(__file__).parent / 'validation/data/lid_supply_heat_mush.json').read_text()
)
RHO = TABLE['density']  # density of the top cell [kg/m³]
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
    tables meet this within 0.2 % of ``c_l - c_s``.
    """

    def __init__(
        self,
        solidus=TABLE['solidus_K'],
        width=TABLE['liquidus_K'] - TABLE['solidus_K'],
        gap=TABLE['entropy_gap'],
        crystals=TABLE['heat_capacity_crystals'],
        melt=TABLE['heat_capacity_melt'],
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


@pytest.mark.parametrize('share', SHARES)
def test_the_growth_follows_the_count_where_the_other_limit_takes_over(share):
    """The growth holds within 0.5 % at the melt supply where both limits give the same speed. A
    misfit of the heats counts most there, so the mush has the consistent heat of the melt."""
    mush = Mush(melt=TABLE['heat_capacity_crystals'] + 0.5 * TABLE['entropy_gap'])
    for x in FRACTIONS:
        arriving = share * mush.excess(x) + mush.counterflow(x, share)
        switch = (
            1.0 - share * mush.excess(x) / arriving
        )  # heat of the rising melt over the drive
        speeds = []
        for ratio in (0.98 * switch, switch, min(1.02 * switch, 1.0)):
            inputs = x, share, 5.0, ratio * 5.0 / mush.heat(x)
            speeds.append(float(mush.grow(*inputs)[0]))
            assert speeds[-1] == pytest.approx(count(mush, *inputs), rel=5.0e-3)
        assert speeds[0] > speeds[1] * (1.0 + 1.0e-3)
        assert speeds[2] == pytest.approx(speeds[1], rel=5.0e-3)


@pytest.mark.parametrize(
    'x, all_stay, half_stay', [(0.02, 0.019, 0.031), (0.05, 0.006, 0.011), (0.14, 0.002, 0.003)]
)
def test_the_misfit_of_the_tables_counts_most_where_the_limits_switch(x, all_stay, half_stay):
    """The largest differences between law and count are those of the table in
    ../docs/Validation/surface_lid.md, in parts of 1000."""
    mush = Mush()
    for share, expected in ((1.0, all_stay), (0.5, half_stay)):
        errors = [
            abs(mush.grow(*inputs)[0] / count(mush, *inputs) - 1.0)
            for melt_heat in np.linspace(3.5, 5.0, 301)  # heat of the melt that can rise [W/m²]
            if (inputs := (x, share, 5.0, melt_heat / mush.heat(x)))
        ]
        assert max(errors) == pytest.approx(expected, abs=1.0e-3)


@pytest.mark.parametrize('share', [0.0, 0.5, 1.0])
def test_limits_with_the_heat_of_the_whole_interval(xp, share):
    """The heat of the whole interval is right in 2 limits, and there both laws agree: a mush that
    melts at 1 temperature, and clear melt at or above the liquidus that keeps all crystals."""
    interval = wrong_laws(narrow := Mush(width=0.0))['interval in both']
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
        assert new >= old
        assert (new == pytest.approx(old, rel=1.0e-12)) == (share != 0.5)


def budget_of(mush, strength):
    """Return the melt budget at 1025 melt fractions for the mass flux ``strength x³ (1 - x)``."""
    heat_law = heat_flux_law(lambda x: strength * x**3 * (1.0 - x), mush.first, mush.last)
    peak = peak_melt_fraction(heat_law, 1)
    return MeltBudget(np.linspace(0.0, 1.0, 1025), heat_law, peak, mush.first, mush.last)


def largest_flux(budget, mush, x):
    """Largest mass flux [kg/m²/s] at ``x`` from a table with the nodes of the budget."""
    zeros = np.zeros_like(budget.fraction)
    supply = face_flux(budget.heat_law, budget.fraction, zeros, budget.peak)
    return np.interp(x, budget.fraction, supply) / mush.heat(x)


def check(mush, budget, x, share, drive, growth, loss):
    """Pass a growth [kg/m²/s] and a heat loss [W/m²] to the check of the solver."""
    table = LidSupply(budget.fraction, None, None, mush.H, 0.0, share, None)
    state = dict(rho=RHO, dh=mush.excess(x), q_b=drive + F_C, F_c=F_C)
    check_melt_budget(budget, table, x, **state, F_base=loss, speed=growth / RHO)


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
    budget = budget_of(mush, strength)
    growth = mush.grow(x, share, drive, largest_flux(budget, mush, x))
    check(mush, budget, x, share, drive, *growth)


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
        budget = budget_of(mush, strength)
        inputs = x, share, 5.0, largest_flux(budget, mush, x)
        right, _ = mush.grow(*inputs)
        for law in refused:
            growth, loss = mush.grow(*inputs, **wrong_laws(mush)[law])
            slower = bool(growth < right * (1.0 - 1.0e-5))
            with pytest.raises(RuntimeError, match='the lid ') if slower else nullcontext():
                check(mush, budget, x, share, 5.0, growth, loss)
            refused[law] += slower
    assert 10 < refused[name] < 65
    assert refused['interval in both'] == 75


@pytest.mark.parametrize('share', [1.0e-300, 1.0e-9, 1.0e-3, 1.0])
def test_the_check_refuses_a_front_that_stands_still(share):
    """However few crystals must stay on the lid, a front that takes none of them fails."""
    mush = Mush()
    budget = budget_of(mush, 10.0)
    right = mush.grow(0.4, share, 5.0, largest_flux(budget, mush, 0.4))
    check(mush, budget, 0.4, share, 5.0, *right)
    with pytest.raises(RuntimeError, match='keeps the share 0 '):
        check(mush, budget, 0.4, share, 5.0, 0.0, 5.0 + F_C)


@pytest.mark.parametrize('strength, message', [(1.0e-3, 'needs melt'), (10.0, 'keeps')])
def test_the_check_finds_a_growth_that_is_a_little_too_slow(strength, message):
    """A growth 1e-4 below that of the law fails, where melt that rises or that freezes sets it."""
    mush = Mush()
    budget = budget_of(mush, strength)
    growth, _ = mush.grow(0.1, 1.0, 5.0, largest_flux(budget, mush, 0.1))
    for factor in (1.0, 1.0 - 1.0e-4):
        slow = factor * growth
        state = slow, 5.0 + F_C - slow * mush.excess(0.1)
        if factor == 1.0:
            check(mush, budget, 0.1, 1.0, 5.0, *state)
        else:
            with pytest.raises(RuntimeError, match=message):
                check(mush, budget, 0.1, 1.0, 5.0, *state)


@pytest.mark.reference_pinned
def test_growth_against_the_count_from_solidus_to_liquidus(validation_plot):
    """With 5 W/m² the growth over a mush of MgSiO3 equals the count within 1 % at 34 melt
    fractions, with the mass flux of the separation law in a column of 1 Earth mass."""
    mush, drive = Mush(), 5.0
    to_speed = 1.0e3 * Julian_year / RHO  # kg/m²/s to mm/yr
    x, law = np.array(TABLE['melt_fraction']), np.array(TABLE['mass_flux'])
    # Above the peak the face carries the peak of the heat flux.
    largest = np.maximum.accumulate(law * mush.heat(x)) / mush.heat(x)
    interval = wrong_laws(mush)['interval in both']
    curves = {}
    for share in (1.0, 0.5):
        exact = np.array([count(mush, v, share, drive, m) for v, m in zip(x, largest)])
        code = [mush.grow(v, share, drive, m)[0] for v, m in zip(x, largest)]
        whole = [mush.grow(v, share, drive, m, **interval)[0] for v, m in zip(x, largest)]
        np.testing.assert_allclose(code, exact, rtol=0.01)
        assert np.max(np.abs(whole / exact - 1.0)) > 0.4
        curves[share] = [to_speed * np.asarray(v) for v in (exact, code, whole)]

    def figure():
        """Show the speed of the front in mm/yr against the melt fraction of the top cell."""
        import matplotlib.pyplot as plt

        from tests.conftest import assert_legend_clear

        fig, ax = plt.subplots(figsize=(7.0, 3.6))
        for i, (share, (exact, code, whole)) in enumerate(curves.items()):
            ax.loglog(x, code, color=f'C{i}', label=f'{share:.0%} of crystals stay')
            ax.plot(x, whole, '--', color=f'C{i}')
            ax.plot(x, exact, 'o', mfc='none', ms=4, color=f'C{i}')
        plain = plt.rcParams['text.color']
        ax.plot([], [], 'o', mfc='none', ms=4, color=plain, label='Count')
        ax.plot([], [], '--', color=plain, label='Whole interval')
        ax.set(xlabel='Melt fraction of the top cell', ylabel='Growth (mm/yr)')
        ax.legend(loc='upper left', bbox_to_anchor=(1.0, 1.0), frameon=True, framealpha=1.0)
        fig.tight_layout()
        assert_legend_clear(fig)
        return fig

    validation_plot(figure, 'lid_supply_heat')

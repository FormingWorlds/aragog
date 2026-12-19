"""Analytical heat and solute balances for retained crystals in an isothermal core.

Enclosed mass fraction x increases outwards. In each region x = a + b u,
where u is the fraction frozen in that region when the front arrives at x.
The region has mass M |b|, so u equals the total solid fraction up to the plateau. All liquid
shares one composition until the binary eutectic. The phase diagram and
potential are prescribed functions, independent of any planetary structure.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pytest
from scipy.integrate import quad

pytestmark = [pytest.mark.unit, pytest.mark.timeout(30)]

M = 1.0  # kg
CP = 800.0  # J/(kg K)
L = 700_000.0  # J/kg for either solid
V = 1e6  # potential difference in J/kg
BETA = 0.3  # compositional expansivity per unit mass fraction
C0, WE = 0.1, 0.5  # initial and eutectic mass fractions
T0 = 2000.0  # K at first contact with the primary liquidus
FLAT = 0.97  # fraction solid at the start of the isothermal plateau

# Resolve the mass balance to 1 part in 1e10. A front error of 1e-10
# shifts the terminal temperature by 4e-8 K. Allow 1 ppm per heat integral.
MASS_ATOL = 1e-10 * M
TEMP_ATOL = 1e-7
HEAT_RTOL = 1e-6
HEAT_ATOL = L * MASS_ATOL

CENTRE = ((0.0, 1.0),)
TOP = ((1.0, -1.0),)
BAND = ((0.35, -0.35), (0.35, 0.65))
BOTH = ((0.0, 0.25), (1.0, -0.75))


def _model(core, *, cycle):
    """Return snapshots on one path, with cumulative heat relative to liquid onset.

    For primary growth sample at the temperature for half solid. For a cycle
    record half solid, eutectic contact, plateau onset, half the plateau heat,
    completion, then the same events in reverse through the initial state.
    Locate contact and completion in the model. Reheat the same core.
    """
    if cycle:
        return _binary(core)
    return _primary(core, 0.5)


def _binary(core):
    """Supply the prescribed pressure path to the standalone heat inverse."""
    from aragog.core import CoreEnergyBudget, CoreModule, GaussianCoreProfiles, IronMeltingCurve
    from aragog.core.enrichment import EnrichedFronts
    from aragog.core.inventory import contact_fraction

    f = float(contact_fraction([C0], [core.d], [1 / WE]))
    half = _primary(core, 0.5)
    contact = _primary(core, 1 - f, n=1024)
    a, b = core.regions[0]
    terminal = core.liquidus(20e9 - 10e9 * (a + b), WE)
    lo, hi = 1 - f, 1.0
    for _ in range(54):
        mid = (lo + hi) / 2
        if core.liquidus(20e9 - 10e9 * (a + mid * b), WE) > terminal:
            lo = mid
        else:
            hi = mid
    # The pressure path is prescribed. Normalise the secular reservoir to M.
    volume = 4 * np.pi * quad(lambda r: r**2 * np.exp(-(r**2)), 0, 1)[0]
    p = GaussianCoreProfiles(
        rho_cen=M / volume, length_scale=1.0, r_cmb=1.0, p_cmb=10e9, alpha=1e-5, c_p=CP
    )
    assert float(p.enclosed_mass(1.0)) == pytest.approx(M, abs=MASS_ATOL)
    budget = CoreEnergyBudget(
        p, IronMeltingCurve(), ds_fusion=L / T0, icn_width=1.0, latent_heat=L
    )
    path = EnrichedFronts.__new__(EnrichedFronts)
    path.isolation = contact.temperature
    path.jump_temp = np.array([terminal])
    path.jump_mass = np.array([0.0, M * (1 - hi)])
    path.jump_heat = L * path.jump_mass
    t = np.array([T0, half.temperature, path.isolation, terminal])
    mass = np.array([0.0, sum(half.solid), sum(contact.solid), M * hi])
    work = np.array([0.0, half.gravity, contact.gravity, contact.gravity])
    path._table(budget, t, mass, np.zeros_like(mass), L * mass, work)
    budget.fronts = path
    model = CoreModule(budget, t_cmb=T0, n_substeps=1)
    target = [budget.heat_content(x) for x in t]
    losses = np.r_[-np.diff(target), np.repeat(path.jump_heat[-1] / 2, 2)]
    trapped = np.stack(
        (
            np.zeros_like(half.solid),
            half.frozen_solute,
            contact.frozen_solute,
            contact.frozen_solute + contact.liquid_solute,
        )
    )
    knots = np.r_[mass[:3], M]
    states = []
    for heat in np.r_[losses, -losses[::-1]]:
        temp = model.step(heat, 1.0)
        s = model.solid_mass()
        solid = s * core.weights
        frozen = np.array([np.interp(s, knots, values) for values in trapped.T])
        states.append(
            State(
                temp,
                float(budget.secular_capacity()) * (T0 - temp),
                float(path.released(temp) - path.work(temp)) + model.plateau_loss,
                float(path.work(temp)),
                solid,
                frozen,
                M * C0 * core.weights - frozen,
            )
        )
    return states


def _primary(core, stop, n=512):
    """Project the prescribed regions onto n equal intervals of freezing rank."""
    from aragog.core.inventory import advance

    a, b = np.array(core.regions).T
    edges = np.r_[np.linspace(0, stop, n + 1), 1.0]
    mass = M * np.outer(np.diff(edges), abs(b))
    psi = core.psi(a + np.outer((edges[1:] + edges[:-1]) / 2, b))
    solid = np.zeros_like(mass)
    frozen = np.zeros((1, mass.size))
    work = 0.0
    for i in range(n):
        growth = np.zeros_like(mass)
        growth[i] = mass[i]
        frozen, heat = advance(
            mass.ravel(),
            solid.ravel(),
            frozen,
            growth.ravel(),
            np.array([C0]),
            np.array([core.d]),
            np.array([BETA]),
            psi.ravel(),
        )
        work += heat
        solid += growth
    c = (M * C0 - frozen.sum()) / (mass - solid).sum()
    t = core.liquidus(20e9 - 10e9 * (a[0] + stop * b[0]), c)
    return State(
        t,
        M * CP * (T0 - t),
        L * solid.sum(),
        work,
        solid.sum(axis=0),
        frozen.reshape(mass.shape).sum(axis=0),
        c * (mass - solid).sum(axis=0),
    )


@dataclass(frozen=True)
class Core:
    """Front coefficients (dimensionless) and solid to liquid partition ratio."""

    regions: tuple[tuple[float, float], ...]
    d: float

    @property
    def weights(self):
        """Return region mass fractions in order of increasing enclosed mass."""
        return np.array([abs(b) for _, b in self.regions])

    def rank(self, x):
        """Return the freezing order at enclosed mass fraction x."""
        for a, b in self.regions:
            if min(a, a + b) <= x <= max(a, a + b):
                return (x - a) / b
        raise ValueError(x)

    @staticmethod
    def psi(x):
        """Return potential in J/kg at enclosed mass fraction x."""
        return V * (x - 1)

    def liquidus(self, pressure, c):
        """Return K for pressure in Pa and solute mass fraction c, up to WE.

        Pressure decreases from 20 to 10 GPa, linearly in enclosed mass.
        At c = WE this curve gives the local eutectic temperature.
        """
        x = (20e9 - pressure) / 10e9
        return T0 - 400 * min(self.rank(x), FLAT) - 500 * (c - C0)


@dataclass(frozen=True)
class State:
    """Temperature (K), heat out (J), then masses (kg) in each region."""

    temperature: float
    secular: float
    latent: float
    gravity: float
    solid: np.ndarray
    frozen_solute: np.ndarray
    liquid_solute: np.ndarray


def _state(core, s):
    """Integrate heat and inventories from liquid onset to solid fraction s.

    With liquid fraction f the remaining ranks are uniform on [1-f, 1].
    Their mean exceeds the front rank by f/2. Thus the mean potential
    difference for rejected solute is V sum(|b| b) f/2. Multiplication by
    beta (1-D) c0 f^(D-1) and integration over frozen mass give the work
    below. Congruent trapping after contact adds no gravitational work.
    """
    d = core.d
    f = max(1 - s, (C0 / WE) ** (1 / (1 - d)))
    c = C0 * f ** (d - 1)
    slope = sum(abs(b) * b for _, b in core.regions)
    gravity = M * BETA * V * slope * (1 - d) * C0 * (1 - f ** (1 + d)) / (2 * (1 + d))
    t = T0 - 400 * min(s, FLAT) - 500 * (c - C0)
    masses = M * core.weights
    liquid_solute = masses * (1 - s) * c
    return State(
        t,
        M * CP * (T0 - t),
        M * L * s,
        gravity,
        masses * s,
        masses * C0 - liquid_solute,
        liquid_solute,
    )


def _compare(actual, expected):
    """Check each heat in J and each regional inventory in kg separately."""
    assert actual.temperature == pytest.approx(expected.temperature, abs=TEMP_ATOL)
    for name in ('secular', 'latent', 'gravity'):
        assert getattr(actual, name) == pytest.approx(
            getattr(expected, name), rel=HEAT_RTOL, abs=HEAT_ATOL
        ), name
    for name in ('solid', 'frozen_solute', 'liquid_solute'):
        assert getattr(actual, name) == pytest.approx(getattr(expected, name), abs=MASS_ATOL), (
            name
        )


def _cycle(core):
    """Give the cooling and reheating states for a closed binary, including onset."""
    contact = 1 - (C0 / WE) ** (1 / (1 - core.d))
    path = [0.0, 0.5, contact, FLAT, (1 + FLAT) / 2, 1.0]
    return [_state(core, s) for s in path[1:] + path[-2::-1]]


def _compare_cycle(actual, expected):
    """Require the full terminal heat and mass transfer in both directions."""
    full = expected[4]
    for i, (got, want) in enumerate(zip(actual, expected, strict=True)):
        if i in (3, 5):
            # The plateau fixes total frozen mass but leaves the order of parcels free.
            assert sum(got.solid) == pytest.approx(sum(want.solid), abs=MASS_ATOL)
            assert np.all(got.solid >= expected[2].solid - MASS_ATOL)
            assert np.all(got.solid <= full.solid + MASS_ATOL)
            liquid = WE * (full.solid - got.solid)
            want = replace(
                want,
                solid=got.solid,
                liquid_solute=liquid,
                frozen_solute=full.frozen_solute - liquid,
            )
        _compare(got, want)
    _compare(actual[3], actual[5])
    _terminal_transfer(actual)


def _terminal_transfer(path):
    """Check the terminal changes from both contact states to complete solidification."""
    for start, end in ((1, 4), (7, 4)):
        rest = M - sum(path[start].solid)
        assert path[end].latent - path[start].latent == pytest.approx(L * rest, rel=HEAT_RTOL)
        trapped = path[end].frozen_solute - path[start].frozen_solute
        assert trapped == pytest.approx(path[start].liquid_solute, abs=MASS_ATOL)


@pytest.fixture(params=[0.0, 0.4], ids=['rejection', 'partial'])
def partition(request):
    """Return the dimensionless partition ratio."""
    return request.param


@pytest.fixture(params=[CENTRE, TOP, BAND, BOTH], ids=['centre', 'top', 'band', 'centre_top'])
def core(request, partition):
    """Prescribe the geometry without a search for roots."""
    return Core(request.param, partition)


@pytest.fixture(params=[CENTRE, BAND], ids=['centre', 'band'])
def binary(request, partition):
    """Prescribe one central front or two edges of an internal solid band."""
    return Core(request.param, partition)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_gravity_moment(core):
    """Compare transfer work with the final potential moment at half solid."""
    state = _state(core, 0.5)
    c = C0 * 0.5 ** (core.d - 1)
    assert state.secular == pytest.approx(M * CP * (200 + 500 * (c - C0)), abs=HEAT_ATOL)
    assert state.latent == pytest.approx(L * M / 2, abs=HEAT_ATOL)
    moment = 0.0
    for i, (a, b) in enumerate(core.regions):
        front = a + b / 2
        assert core.liquidus(20e9 - 10e9 * front, c) == pytest.approx(
            state.temperature, abs=TEMP_ATOL
        )

        def concentration(x):
            """Return local solute fraction from the composition at deposition."""
            u = core.rank(x)
            return core.d * C0 * (1 - u) ** (core.d - 1) if u < 0.5 else c

        assert state.solid[i] == pytest.approx(M * abs(front - a), abs=MASS_ATOL)
        solid = M * abs(quad(concentration, a, front)[0])
        liquid = M * abs(quad(concentration, front, a + b)[0])
        assert state.frozen_solute[i] == pytest.approx(solid, abs=MASS_ATOL)
        assert state.liquid_solute[i] == pytest.approx(liquid, abs=MASS_ATOL)
        lo, hi = sorted((a, a + b))
        moment += quad(lambda x: core.psi(x) * (concentration(x) - C0), lo, hi, points=[front])[
            0
        ]
    assert state.gravity == pytest.approx(BETA * M * moment, abs=HEAT_ATOL)
    assert (
        _state(Core(TOP, core.d), 0.5).gravity < 0 < _state(Core(CENTRE, core.d), 0.5).gravity
    )

    with pytest.raises(AssertionError, match='gravity'):
        _compare(replace(state, gravity=-state.gravity), state)
    if core.d:
        with pytest.raises(AssertionError, match='gravity'):
            _compare(replace(state, gravity=state.gravity / (1 - core.d)), state)
    if len(core.regions) == 2:
        for name in ('liquid_solute', 'frozen_solute') if core.d else ('liquid_solute',):
            with pytest.raises(AssertionError, match=name):
                _compare(replace(state, **{name: getattr(state, name)[::-1]}), state)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_terminal_balance(binary):
    """Check the closed parcel Rayleigh limit and the finite isothermal heat."""
    path = _cycle(binary)
    half, contact, plateau, middle, final = path[:5]
    rest = M - sum(contact.solid)
    assert (rest / M) ** (1 - binary.d) == pytest.approx(C0 / WE, abs=MASS_ATOL / M)
    assert sum(contact.liquid_solute) == pytest.approx(WE * rest, abs=MASS_ATOL)
    assert sum(final.frozen_solute) == pytest.approx(M * C0, abs=MASS_ATOL)
    assert half.temperature > contact.temperature > plateau.temperature
    assert final.temperature == pytest.approx(plateau.temperature, abs=TEMP_ATOL)
    assert middle.latent - plateau.latent == pytest.approx(
        L * M * (1 - FLAT) / 2, abs=HEAT_ATOL
    )
    assert final.gravity == pytest.approx(contact.gravity, abs=HEAT_ATOL)
    assert path[-1].temperature == pytest.approx(T0, abs=TEMP_ATOL)
    assert path[-1].secular + path[-1].latent + path[-1].gravity == pytest.approx(
        0, abs=HEAT_ATOL
    )
    assert sum(path[-1].liquid_solute) == pytest.approx(M * C0, abs=MASS_ATOL)
    for a, b in binary.regions:
        for s, event in ((1 - rest / M, contact), (1.0, final)):
            pressure = 20e9 - 10e9 * (a + b * s)
            assert event.temperature == pytest.approx(
                binary.liquidus(pressure, WE), abs=TEMP_ATOL
            )

    _terminal_transfer(path)
    for frozen, reheated in zip(path[:4], path[8:4:-1], strict=True):
        _compare(reheated, frozen)
    if len(binary.regions) == 2:
        # Complete the inner parcel first, then reverse the same transfer.
        shift = np.array([1.0, -1.0]) * (final.solid[0] - middle.solid[0])
        alternate = path.copy()
        alternate[3] = alternate[5] = replace(
            middle,
            solid=middle.solid + shift,
            frozen_solute=middle.frozen_solute + WE * shift,
            liquid_solute=middle.liquid_solute - WE * shift,
        )
        _compare_cycle(alternate, path)
        alternate[5] = middle
        with pytest.raises(AssertionError, match='solid'):
            _compare_cycle(alternate, path)

    wrong = path.copy()
    wrong[7] = plateau
    with pytest.raises(AssertionError):
        _compare_cycle(wrong, path)
    for name in ('latent', 'frozen_solute'):
        wrong = path.copy()
        wrong[4] = replace(final, **{name: getattr(contact, name)})
        with pytest.raises(AssertionError, match=name):
            _compare_cycle(wrong, path)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_retained_front_heat(core):
    """Compare the heat terms and regional solute with the half-solid solution."""
    expected = _state(core, 0.5)
    actual = _model(core, cycle=False)
    _compare(actual, expected)
    assert sum(actual.solid) == pytest.approx(M / 2, abs=MASS_ATOL)


@pytest.mark.reference_pinned
@pytest.mark.physics_invariant
def test_binary_reversal(binary):
    """Compare the full enthalpy path with the closed parcel solution."""
    expected = _cycle(binary)
    actual = _model(binary, cycle=True)
    _compare_cycle(actual, expected)
    assert sum(actual[-1].solid) == pytest.approx(0, abs=MASS_ATOL)

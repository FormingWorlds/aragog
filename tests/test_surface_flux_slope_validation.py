"""Validation of the surface flux with a slope (outer boundary 4): layers and columns with exact
cooling laws, on the NumPy and the JAX right-hand side."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.constants import Stefan_Boltzmann
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import brentq

from .conftest import legend_outside, needs_cvode
from .surface_flux_cases import C_P, R_OUT, RHO, YEAR, Column, write_tables

pytestmark = [pytest.mark.smoke, needs_cvode, pytest.mark.timeout(300)]

STEPS = (0.5, 2.0, 5.0, 20.0)  # step over response time C / lam
T_B, LAM = 2000.0, 100.0  # balance temperature [K] and true slope [W/m^2/K] of the atmosphere
DEPTH = 40e3  # width of the cells [m]


def mean_decay(y):
    """Mean of exp(-y u) over u from 0 to 1."""
    return -np.expm1(-y) / y if y else 1.0


def layer_factor(x, r):
    """Distance to balance after a step of ``x`` response times over the one before it, for a slope
    of ``r`` times the true one: 1 - (1 - exp(-r x)) / r."""
    return 1.0 - x * mean_decay(r * x)


@pytest.fixture(scope='module')
def tables(tmp_path_factory):
    return write_tables(tmp_path_factory.mktemp('constant_property_melt'))


@pytest.fixture(scope='module')
def jax_layer(tables):
    return Column(tables, depth=DEPTH, path='jax')


@pytest.fixture(scope='module', params=['numpy', 'jax'])
def layer(request, tables):
    if request.param == 'jax':
        return request.getfixturevalue('jax_layer')
    return Column(tables, depth=DEPTH)


CELLS, WIDTH, K = (
    40,
    100.0,
    4.0,
)  # cells of the column, their width [m] and conductivity [W/m/K]


@pytest.fixture(scope='module')
def columns(tables):
    """The column without and with conduction, compiled once for both surface nodes."""
    return [
        Column(tables, cells=CELLS, depth=WIDTH, conductivity=k, path='jax') for k in (0.0, K)
    ]


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_mixed_layer_goes_to_balance_by_the_exact_factor(layer, request):
    """1 layer under a linear atmosphere F = lam (T - T_b), with the slope s = r lam in the step:
    C dT/dt = -(F_n + s (T - T_n)) gives the factor 1 - (1 - exp(-r x)) / r with x = lam dt / C."""
    C, points = layer.C[-1], []
    for r in (0.35, 0.6, 1.0, 2.25):
        for x in STEPS:
            for start in (10.0, -10.0):
                T = T_B + start
                out = layer.call(layer.layer(T), LAM * start, x * C / LAM / YEAR, r * LAM, T)
                got = (out.T_magma - T_B) / start
                assert got == pytest.approx(layer_factor(x, r), abs=1e-3), (r, x, start)
                points.append((r, x, got))
                if r == 1.0:  # the same line, given at a temperature 5 K above the start
                    layer.call(
                        layer.layer(T), LAM * (start + 5.0), x * C / LAM / YEAR, LAM, T + 5.0
                    )
                    assert (layer.T[-1] - T_B) / start == pytest.approx(got, abs=1e-3)
            for wrong in (1.0 - x, layer_factor(x, -r)):  # held flux, slope of other sign
                assert abs(wrong - layer_factor(x, r)) > 0.04, (wrong, r, x)
    # The small faults show at the steps where the factor depends on them.
    assert abs(layer_factor(2.0 / 1.02, 0.35) - layer_factor(2.0, 0.35)) > 0.01
    assert abs(layer_factor(20.0, 1.02 * 0.35) - layer_factor(20.0, 0.35)) > 0.05

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        xx = np.geomspace(0.3, 30.0, 200)
        for i, r in enumerate((0.35, 0.6, 1.0, 2.25)):
            ax.plot(
                xx, [layer_factor(x, r) for x in xx], color=f'C{i}', label=f'{r:g} × true slope'
            )
            some = np.array([p[1:] for p in points if p[0] == r])
            ax.plot(some[:, 0], np.round(some[:, 1], 4), 'o', ms=5, color=f'C{i}')
        ax.plot(xx, 1.0 - xx, '--', color='C4', label='held flux')
        ax.set(xscale='log', ylim=(-2.2, 1.1), xlabel='call length / response time')
        ax.set_ylabel('distance to balance\nafter / before the call')
        legend_outside(fig, ax)
        return fig

    if layer.path == 'jax':  # 1 plot for both paths
        request.getfixturevalue('validation_plot')(figure, 'surface_flux_slope_layer')


def column_matrix(sigma, gamma, r, w, n, w_law=None):
    """1 exact step of ``n`` cells with diffusion, top cell last. ``sigma`` = K dt / dz^2, ``gamma``
    = lam dt / C, ``r`` = s / lam. The node is w T_N + (1 - w) T_N-1; ``w_law`` is the weight of
    another node in the law."""

    def node(weight):
        v = np.zeros(n)
        v[-1], v[-2] = weight, 1.0 - weight
        return v

    v, u = node(w), node(w if w_law is None else w_law)
    A = sigma * (np.eye(n, k=1) + np.eye(n, k=-1) - 2.0 * np.eye(n))
    A[0, 0] = A[-1, -1] = -sigma
    A[-1] -= r * gamma * u
    M = np.zeros((n + 1, n + 1))
    M[:n, :n], M[n - 1, n] = A, 1.0
    step = expm(M)
    return step[:n, :n] + np.outer(step[:n, n], r * gamma * u - gamma * v)


def lowest(matrix):
    return np.linalg.eigvals(matrix).real.min()


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('w', [1.0, 1.5], ids=['top_cell', 'extrapolated'])
def test_a_conducting_column_is_stable_up_to_the_exact_step(tables, columns, w, request):
    """40 cells with conduction. The exact step matrix gives the longest stable step and the
    profile that grows first; the solver turns this profile into the exact factor times itself.
    The surface node is the top cell, or the extension of the top 2 cells. The NumPy right-hand
    side runs 1 case, in which a law that reads another node misses the factor."""
    n, dz, k = CELLS, WIDTH, K
    numpy_column = Column(tables, cells=n, depth=dz, conductivity=k)
    limits = {}
    for sigma in (0.0, 1.0, 10.0):
        c = columns[sigma > 0.0]
        dt = max(sigma, 1.0) * dz * c.C[-1] / k  # [s]
        up = 1.0 if w == 1.0 else -1.0  # the top cell is above or below its neighbour [K]
        rest = 2000.0 + up * np.arange(n)
        carried = -k * up / dz if sigma else 0.0  # steady flux of this profile [W/m^2]
        c.bc.inner_boundary_value = numpy_column.bc.inner_boundary_value = carried
        weights = np.append(np.zeros(n - 2), [1.0 - w, w])
        assert np.ptp(c.C) < 2e-3 * c.C[-1]

        def factor(r, gamma, profile, c=c):
            lam = gamma * c.C[-1] / dt
            ends = []
            for T in (rest, rest + 0.2 * profile):
                node = weights @ T
                F = carried + lam * (node - weights @ rest)
                c.call(T, F, dt / YEAR, r * lam, node)
                ends.append(c.T)
            return (ends[1] - ends[0]) / 0.2

        for r in (0.0, 0.4):
            limit = brentq(lambda g: lowest(column_matrix(sigma, g, r, w, n)) + 1.0, 0.3, 80.0)
            limits[sigma, r] = limit
        for r, gamma in ((0.0, limits[sigma, 0.0]), (0.4, limits[sigma, 0.4]), (0.5, 20.0)):
            values, vectors = np.linalg.eig(column_matrix(sigma, gamma, r, w, n))
            first = np.argmin(values.real)
            profile = vectors[:, first].real / np.abs(vectors[:, first].real).max()
            got = factor(r, gamma, profile)
            assert got == pytest.approx(values[first].real * profile, abs=1e-3), (sigma, r)
            if (sigma, r) == (1.0, 0.5):
                same = factor(r, gamma, profile, numpy_column)
                assert same == pytest.approx(values[first].real * profile, abs=1e-3)
    known = {1.0: ((2.000, 2.233, 4.465), (4.024, 5.798, 15.13))}
    known[1.5] = ((1.333, 1.567, 3.798), (2.682, 4.433, 13.841))
    for r, values in zip((0.0, 0.4), known[w], strict=True):
        assert [limits[s, r] for s in (0.0, 1.0, 10.0)] == pytest.approx(values, rel=2e-3)
    # A law that reads the top cell under an atmosphere that reads the extended node grows.
    size = [
        np.abs(np.linalg.eigvals(column_matrix(1.0, 20.0, 0.5, 1.5, n, u))).max()
        for u in (None, 1.0)
    ]
    assert size[0] < 1.0 and size[1] == pytest.approx(1.53, abs=0.01)

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        g = np.geomspace(0.5, 40.0, 60)
        for i, r in enumerate((0.0, 0.4, 0.5, 1.0)):
            y = [lowest(column_matrix(1.0, x, r, w, n)) for x in g]
            ax.plot(
                g, y, color=f'C{i}', label='held flux' if r == 0.0 else f'{r:g} × true slope'
            )
            if r in (0.0, 0.4):
                ax.plot(limits[1.0, r], -1.0, 'o', color=f'C{i}')
        ax.axhline(-1.0, ls=':', color='0.5')
        ax.set(
            xscale='log', ylim=(-3.0, 1.1), xlabel='call length / response time of the top cell'
        )
        ax.set_ylabel('lowest factor of a call')
        legend_outside(fig, ax)
        return fig

    if w == 1.5:
        request.getfixturevalue('validation_plot')(figure, 'surface_flux_slope_column')


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_heat_of_a_long_step_is_exact_with_the_true_slope(layer, request):
    """1 layer under F = F_0 + lam (T - T_0). The exact heat of a step is
    F_0 dt (1 - exp(-x)) / x; the law gives it only with the true slope, at every step."""
    C, F_0, T_0, points = layer.C[-1], 2.0e4, 2200.0, []
    for x in STEPS:
        years = x * C / LAM / YEAR
        exact = F_0 * mean_decay(x)  # mean flux [W/m^2]
        for r in (0.5, 1.0, 2.0, 8.0):
            out = layer.call(layer.layer(T_0), F_0, years, r * LAM, T_0)
            got = layer.mean_flux(out)
            assert got == pytest.approx(F_0 * mean_decay(r * x), rel=1e-3), (r, x)
            lost = C * (T_0 - layer.T[-1]) / (years * YEAR)
            assert got == pytest.approx(lost, rel=1e-4)
            points.append((r, x, 100.0 * (got / exact - 1.0)))
            if r == 1.0:
                assert got == pytest.approx(exact, rel=1e-3)
            elif x >= 2.0:
                assert abs(got / exact - 1.0) > 0.4

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        xx = np.geomspace(0.3, 30.0, 100)
        for i, r in enumerate((0.5, 1.0, 2.0, 8.0)):
            y = [100.0 * (mean_decay(r * x) / mean_decay(x) - 1.0) for x in xx]
            ax.plot(xx, y, color=f'C{i}', label=f'{r:g} × true slope')
            some = np.array([p[1:] for p in points if p[0] == r])
            ax.plot(some[:, 0], np.round(some[:, 1], 2) + 0.0, 'o', ms=5, color=f'C{i}')
        y = [100.0 * (1.0 / mean_decay(x) - 1.0) for x in xx]
        ax.plot(xx, y, '--', color='C4', label='held flux')
        ax.set(xscale='log', ylim=(-100.0, 150.0), xlabel='call length / response time')
        ax.set_ylabel('error of the heat\nlost in a call [%]')
        legend_outside(fig, ax)
        return fig

    if layer.path == 'jax':  # 1 plot for both paths
        request.getfixturevalue('validation_plot')(figure, 'surface_flux_slope_heat')


# A steep atmosphere F = a T^7 - S, whose black-body slope 4 F_up / T is 4/7 of the true slope.
# a [W/m^2/K^7], S [W/m^2] and the start temperature T_7 [K].
A_7, S_7, T_7 = 1.0e-19, 3000.0, 2100.0


def steep_flux(T):
    return A_7 * T**7 - S_7


def steep_slope(T):
    return 7.0 * A_7 * T**6


def steep_heat(C, seconds):
    """Mean flux [W/m^2] of a layer that follows F = a T^7 - S without steps."""
    sol = solve_ivp(
        lambda t, T: -steep_flux(T) / C,
        (0.0, seconds),
        [T_7],
        rtol=1e-12,
        atol=1e-9,
        method='Radau',
    )
    return C * (T_7 - sol.y[0, -1]) / seconds


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_1_long_step_under_a_steep_atmosphere_loses_the_heat_of_the_straight_line(layer):
    """The slope of F = a T^7 - S falls during the step, so the straight line through its start
    loses too little heat: 2 to 47 % too little where the exact fall is 101 to 471 K."""
    C, F, s = layer.C[-1], steep_flux(T_7), steep_slope(T_7)
    for x, error, fall in zip(STEPS, (-2.2, -16.6, -35.0, -46.9), (101, 259, 382, 471)):
        years = x * C / s / YEAR
        got = layer.mean_flux(layer.call(layer.layer(T_7), F, years, s, T_7))
        assert got == pytest.approx(F * mean_decay(x), rel=1e-3)
        exact = steep_heat(C, years * YEAR)
        assert 100.0 * (got / exact - 1.0) == pytest.approx(error, abs=0.15)
        assert exact * years * YEAR / C == pytest.approx(fall, abs=1.0)
        assert F / exact - 1.0 > 0.2  # the held flux


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_the_error_of_the_heat_falls_with_the_square_of_the_step(jax_layer):
    """8 response times in 16, 32 and 64 steps under F = a T^7 - S. With the slope of the
    atmosphere the error of the heat is of second order in the step, with 4 F_up / T of first."""
    layer, C = jax_layer, jax_layer.C[-1]
    total = 8.0 * C / steep_slope(T_7)  # [s]
    exact = steep_heat(C, total)
    orders = {}
    for name, slope in (
        ('true', steep_slope),
        ('black body', lambda T: 4.0 * (steep_flux(T) + S_7) / T),
    ):
        error = []
        for n in (16, 32, 64):
            T, heat = T_7, 0.0
            for _ in range(n):
                out = layer.call(layer.layer(T), steep_flux(T), total / n / YEAR, slope(T), T)
                heat += layer.mean_flux(out) / n
                T = float(layer.T[-1])
            error.append(abs(heat / exact - 1.0))
        orders[name] = np.log2(np.divide(error[:-1], error[1:]))
    assert np.all((orders['true'] > 1.8) & (orders['true'] < 2.2)), orders
    assert np.all((orders['black body'] > 0.8) & (orders['black body'] < 1.2)), orders


def width_for(C):
    """Width [m] of a top cell of the heat capacity ``C`` [J/m^2/K] per surface area."""
    return R_OUT - (R_OUT**3 - 3.0 * R_OUT**2 * C / (RHO * C_P)) ** (1.0 / 3.0)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
@pytest.mark.parametrize('path', ['numpy', 'jax'])
def test_10_steps_lose_the_heat_of_the_closed_case(tables, path):
    """A layer of 5e11 J/m^2/K from 2000 K under F = 8 (T - 1990) W/m^2. In 10 steps of 1000 yr
    it loses C 10 K (1 - exp(-lam t / C)), a mean of 15.742 W/m^2."""
    layer = Column(tables, cells=3, depth=width_for(5.0e11), path=path)
    assert layer.C[-1] == pytest.approx(5.0e11, rel=1e-5)

    def mean_loss(r):
        T, heat, rows = 2000.0, 0.0, []
        for _ in range(10):
            F = 8.0 * (T - 1990.0)
            rows.append(F)
            slope = None if r == 0.0 else 8.0 * r
            out = layer.call(layer.layer(T), F, 1000.0, slope, None if r == 0.0 else T)
            heat += layer.mean_flux(out) / 10.0
            T = float(layer.T[-1])
        return heat, np.mean(rows)

    exact = 5.0e11 * 10.0 * -np.expm1(-8.0 * 1.0e4 * YEAR / 5.0e11) / (1.0e4 * YEAR)
    assert exact == pytest.approx(15.742, abs=1e-3)
    heat, rows = mean_loss(1.0)
    assert heat == pytest.approx(exact, abs=0.01)
    # the mean of the fluxes at the start of the steps is no measure of the heat
    assert rows - exact == pytest.approx(4.3, abs=0.05)
    assert mean_loss(0.5)[0] - exact == pytest.approx(0.059, abs=0.01)
    assert mean_loss(2.0)[0] - exact == pytest.approx(-0.244, abs=0.01)
    assert mean_loss(0.0)[0] - exact == pytest.approx(0.088, abs=0.01)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_slope_of_0_keeps_a_constant_heat_loss(layer):
    """At the radiation limit the heat loss does not follow the surface: 280 W/m^2 over 4000 yr
    leave a layer of 1.6e11 J/m^2/K from 1490 K. The black-body slope 4 F / T loses 24.7 % less."""
    F, T = 280.0, 1490.0
    T_end = T - F * 4000.0 * YEAR / layer.C[-1]
    out = layer.call(layer.layer(T, below=900.0), F, 4000.0, 0.0, T)
    assert layer.mean_flux(out) == pytest.approx(F, rel=1e-3)
    assert layer.T[-1] == pytest.approx(T_end, abs=0.01)
    grey = layer.call(layer.layer(T, below=900.0), F, 4000.0, 4.0 * F / T, T)
    assert layer.mean_flux(grey) / F - 1.0 == pytest.approx(-0.247, abs=0.002)


@pytest.mark.physics_invariant
@pytest.mark.reference_pinned
def test_a_black_body_cools_by_1100_k_in_1_requested_step(layer, request):
    """A layer under F = sigma T^4 needs C (T_1^-3 - T_0^-3) / (3 sigma) from 2800 to 1700 K. The
    caller asks for this time at once and for the rest after each call; every call ends when the
    surface has changed by 100 K. Without this limit the line misses 37 % of the heat."""
    C, T_0, T_1 = layer.C[-1], 2800.0, 1700.0
    total = C / (3.0 * Stefan_Boltzmann) * (T_1**-3 - T_0**-3) / YEAR  # [yr]

    def cool(cap, share=1.0):
        layer.energy.surface_temperature_step_cap = cap
        T, t, heat, runs = T_0, 0.0, 0.0, [(0.0, T_0)]
        while total - t > 1e-9 * total:
            F = Stefan_Boltzmann * T**4
            slope = share * 4.0 * F / T
            out = layer.call(layer.layer(T), F, total - t, slope, T)
            fall = T - layer.T[-1]
            heat += layer.mean_flux(out) * out.dt_actual * YEAR
            assert heat == pytest.approx(C * (T_0 - layer.T[-1]), rel=1e-5)
            assert F - slope * fall > 0.0  # the smallest heat loss of the call
            assert cap is None or 0.0 < fall <= cap + 1e-3
            T, t = float(layer.T[-1]), t + float(out.dt_actual)
            runs.append((t, T))
        return T, heat / (C * (T_0 - T_1)) - 1.0, runs

    try:
        T_end, miss, runs = cool(100.0)
        T_free, miss_free, free = cool(None)
        T_200, miss_200, _ = cool(200.0)
        T_held, miss_held, _ = cool(100.0, share=0.0)
    finally:
        layer.energy.surface_temperature_step_cap = None
    assert T_end == pytest.approx(T_1, abs=5.0) and abs(miss) < 0.005
    assert len(runs) - 1 <= 12
    assert T_free - T_1 > 400.0 and miss_free < -0.35 and len(free) == 2
    assert T_200 - T_1 > 5.0 and miss_200 < -0.005
    assert T_1 - T_held > 30.0 and miss_held > 0.03

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8.0, 4.0))
        T = np.linspace(T_0, T_1, 200)
        ax.plot(C / (3.0 * Stefan_Boltzmann) * (T**-3 - T_0**-3) / YEAR, T, label='exact')
        for data, style, label in (
            (runs, 'o', 'limit of 100 K'),
            (free, 's--', 'no limit'),
        ):
            t, y = np.round(data, 3).T
            ax.plot(t, y, style, ms=5, label=label)
        ax.set(xlabel='time [yr]', ylabel='surface temperature [K]')
        legend_outside(fig, ax)
        return fig

    if layer.path == 'jax':  # 1 plot for both paths
        request.getfixturevalue('validation_plot')(figure, 'surface_flux_slope_limit')

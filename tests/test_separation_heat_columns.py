"""Validation of the heat of moving melt in columns at 1 pressure: the clear layer that grows on
a mush, against its exact speed, and a rock of 2 components, whose column carries its composition.

Module under test: ``aragog.separation`` through the separation fluxes of ``aragog.jax.phase``.
Physics context: ../docs/Explanations/separation_flux.md, ../docs/Validation/separation_flux.md.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any, NamedTuple

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from aragog.separation import (
    face_flux,
    heat_flux_law,
    heat_of_moving_melt,
    peak_melt_fraction,
)
from tests.conftest import entropy_eos_jax
from tests.test_separation_columns import _finish_plot, store
from tests.test_separation_heat import _phase_heat

__all__ = ['store']

pytestmark = [
    pytest.mark.smoke,
    pytest.mark.reference_pinned,
    pytest.mark.physics_invariant,
    pytest.mark.timeout(300),
]

PRESSURE, GRAVITY, DEPTH = 6e10, 10.0, 1e5  # column [Pa, m/s^2, m]
STARTS = (0.3, 0.7, 0.9)  # melt fractions of the mush below the clear layer
HEAT_OF_ALL = ('interval', 'whole interval', 'C1')
HEAT_OF_THE_PHASE_CHANGE = ('phase', 'phase change', 'C0')
CROSSED = 0.6  # depth of the clear layer over the depth of the column at the end


class Faces(NamedTuple):
    """The 2 fields of the mesh that the separation fluxes read, at all nodes of a column."""

    P_basic: Any  # [Pa]
    gravity: Any  # [m/s^2]


def _phase_boundaries(store, pressure=PRESSURE):
    """T [K] and c_p [J/kg/K] of crystals at the solidus and of melt at the liquidus, and the
    entropy between them [J/kg/K], from the stored arrays and not with the EOS."""
    at = {
        phase: np.interp(pressure, store['P'], store[boundary])
        for phase, boundary in (('solid', 'solidus'), ('melt', 'liquidus'))
    }

    def table(quantity, phase):
        axes = store['P'], store[f'S_{phase}']
        grid = RegularGridInterpolator(axes, store[f'{quantity}_{phase}'])
        return grid([[pressure, at[phase]]])[0]

    out = {
        f'{quantity}_{phase}': table(quantity, phase)
        for quantity in ('temperature', 'heat_capacity')
        for phase in at
    }
    return SimpleNamespace(**out, gap=at['melt'] - at['solid'])


def _heat_content(at, x):
    """Heat that melts 1 kg from the solidus to the melt fraction ``x`` [J/kg]: the integral of
    T dS over a mush whose temperature and entropy are linear in ``x``."""
    width = at.temperature_melt - at.temperature_solid
    return at.gap * (at.temperature_solid * x + 0.5 * width * x**2)


def _melt_fraction(at, heat, xp=np):
    """Inverse of :func:`_heat_content`, also above the liquidus."""
    width, cold = at.temperature_melt - at.temperature_solid, at.temperature_solid
    return (xp.sqrt(cold**2 + 2.0 * width * heat / at.gap) - cold) / width


def _front(flux, content, start):
    """Speed times density [kg/m^2/s] at which a clear layer grows down into a mush of the melt
    fraction ``start``, from the flux and the content at evenly spaced melt fractions ``x``: the
    largest ``(flux(start) - flux(x)) / (content(x) - content(start))`` over ``x > start``, as in
    Kynch (1952)."""
    k = int(round(start * (flux.size - 1)))
    return np.max((flux[k] - flux[k + 1 :]) / (content[k + 1 :] - content[k]))


def _params(mode):
    """Separation with the drag of the mixture and the heat ``mode``. The crystals are as weak as
    the melt, so that a mush with a melt fraction of 0.3 moves too."""
    from aragog.jax.phase import PhaseParams

    return PhaseParams(
        phi_width=0.2,
        viscosity_solid=1e2,
        viscosity_liquid=1e2,
        matprop_smooth_width=0.01,
        grav_sep=True,
        separation_viscosity='mixture',
        separation_heat=mode,
    )


def test_1_kg_of_melt_carries_the_heat_of_the_phase_change(store, validation_plot):
    """Between 2 cells of 1 melt fraction ``x`` the heat flux over the mass flux law is
    ``T(x) A - D (x c_l + (1 - x) c_s)`` from the stored tables, to 1e-10, at 5, 60 and 130 GPa.
    It is 0.5 to 0.8 of the heat of the whole interval, which the setting ``'interval'`` gives."""
    import jax.numpy as jnp

    from aragog.jax.phase import (
        _as_heat,
        _flux_between_cells,
        separation_heat_law,
        separation_law,
    )

    eos, x = entropy_eos_jax(store['eos_dir']), np.linspace(0.05, 0.95, 19)
    nodes, heats, exact, whole = jnp.ones(x.size + 2), {}, {}, {}
    for pressure in (5e9, 6e10, 1.3e11):
        faces = Faces(pressure * nodes, GRAVITY * nodes)
        at = _phase_boundaries(store, pressure)
        exact[pressure], whole[pressure] = _phase_heat(at, x), _heat_content(at, 1.0)
        for mode, expected in (
            ('phase', exact[pressure]),
            ('interval', np.full(x.size, whole[pressure])),
        ):
            params = _params(mode)
            peak = peak_melt_fraction(separation_heat_law(eos, params, faces), x.size, xp=jnp)
            transfer = _flux_between_cells((x, x), peak, eos, params, faces)
            heat = np.asarray(_as_heat(transfer, params, eos.latent_heat(faces.P_basic[1:-1])))
            mass = np.asarray(separation_law(eos, params, faces)(x[None]))[0]
            assert mass.min() > 0.0
            heats[pressure, mode] = heat / mass
            np.testing.assert_allclose(heats[pressure, mode], expected, rtol=1e-10)
        ratio = heats[pressure, 'phase'] / heats[pressure, 'interval']
        print(pressure / 1e9, 'GPa', heats[pressure, 'phase'][[0, -1]], whole[pressure], ratio)
        assert np.all((ratio > 0.5) & (ratio < 0.8))

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        for (pressure, line), color in zip(exact.items(), ('C0', 'C1', 'C2'), strict=True):
            name = f'{pressure / 1e9:.0f} GPa'
            ax.plot(x, line / 1e6, color=color, lw=3.0, alpha=0.5, label=f'{name}, formula')
            ax.plot(
                x, heats[pressure, 'phase'] / 1e6, 'o', color=color, ms=3, label=f'{name}, code'
            )
            ax.axhline(whole[pressure] / 1e6, color=color, ls=':', label=f'{name}, interval')
        ax.set_ylim(0.0, None)
        return _finish_plot(fig, ax, 'melt fraction', 'heat [MJ/kg]')

    validation_plot(figure, 'separation_heat_per_kg')


def test_a_part_of_the_melt_freezes_as_it_enters_a_clear_layer(store):
    """The mush of Aragog has 1 composition, so melt from a mush is colder than a clear layer. An
    estimate for a mush that ends directly at the clear layer: of the melt that enters the layer
    from a mush with a melt fraction of 0.3 to 0.9, 29 % to 48 % freezes at 5 to 130 GPa. That is
    1 minus the growth of the layer from its heat balance over the growth from the mass of the melt
    alone. The least is at 70 GPa and the most at 9 GPa."""
    pressures = np.linspace(5e9, 1.3e11, 626)
    ends = heat_of_moving_melt(entropy_eos_jax(store['eos_dir']), pressures, 'phase')
    x, frozen = np.linspace(0.3, 0.9, 7), []
    for pressure, first, last in zip(pressures, *np.asarray(ends), strict=True):
        at = _phase_boundaries(store, pressure)
        heat = (1.0 - x) * first + x * last
        grown = heat * (1.0 - x) / (_heat_content(at, 1.0) - _heat_content(at, x))
        frozen.append(1.0 - grown)
    frozen = np.array(frozen)
    least, most = pressures[[frozen.min(1).argmin(), frozen.max(1).argmax()]]
    print(frozen.min(), frozen.max(), least, most)
    assert 0.29 < frozen.min() < 0.30 and 0.47 < frozen.max() < 0.48
    assert least == pytest.approx(7e10, rel=0.02) and most == pytest.approx(9e9, rel=0.04)


def _clear_layer(eos, at, mode, start, cells, crossing, steps):
    """Melt fractions of ``cells`` equal cells at the top of a deep mush of the melt fraction
    ``start``, base first, after ``steps`` steps in which the mass ``crossing`` times the flux
    [1/(kg/m^2/s)] of 1 cell passes. The heat fluxes are those of the JAX path of the solver."""
    import jax
    import jax.numpy as jnp

    from aragog.jax.phase import _as_heat, _flux_between_cells, separation_heat_law

    params, ends = _params(mode), jnp.ones(cells + 1)
    mesh = Faces(PRESSURE * ends, GRAVITY * ends)
    peak = peak_melt_fraction(separation_heat_law(eos, params, mesh), cells - 1, xp=jnp)

    def step(heat, _):
        melt = jnp.clip(_melt_fraction(at, heat, xp=jnp), 0.0, 1.0)
        transfer = _flux_between_cells((melt[:-1], melt[1:]), peak, eos, params, mesh)
        q = _as_heat(transfer, params, eos.latent_heat(mesh.P_basic[1:-1]))
        return heat - crossing * jnp.diff(q, prepend=q[:1], append=0.0), None

    heat = _heat_content(at, start) * jnp.ones(cells)
    return _melt_fraction(at, np.asarray(jax.lax.scan(step, heat, None, length=steps)[0]))


def _depth_of_the_edge(x, start):
    """Depth over the depth of the column at which ``x`` (base first) passes the middle between
    ``start`` and 1, on straight lines between the cell centres."""
    middle = 0.5 * (1.0 + start)
    k = np.flatnonzero(x < middle)[-1]
    return 1.0 - (k + 0.5 + (middle - x[k]) / (x[k + 1] - x[k])) / x.size


def test_a_clear_layer_grows_at_the_speed_of_its_heat_balance(store, validation_plot):
    """On top of a deep mush with a melt fraction of 0.3, 0.7 or 0.9 a clear layer grows. The
    depth of its edge is within 2e-3 of the exact one, on 40, 80 and 160 cells. With the heat of
    the whole interval the edge is deeper by 29 % to 39 %, as in its own exact solution."""
    from aragog.jax.phase import separation_law

    eos, at = entropy_eos_jax(store['eos_dir']), _phase_boundaries(store)
    x = np.linspace(0.0, 1.0, 20001)
    one_face = Faces(PRESSURE * np.ones(3), GRAVITY * np.ones(3))
    mass = np.asarray(separation_law(eos, _params('phase'), one_face)(x[:, None]))[:, 0]
    content = _heat_content(at, x)
    flux = {'phase': mass * _phase_heat(at, x), 'interval': mass * content[-1]}
    fastest = np.abs(np.gradient(flux['interval'], content)).max()
    edges, columns = {}, {}
    for start in STARTS:
        speed = {mode: _front(f, content, start) for mode, f in flux.items()}
        for mode, cells in (('phase', 40), ('phase', 80), ('phase', 160), ('interval', 80)):
            steps = int(np.ceil(CROSSED * cells * fastest / speed['phase']))
            crossing = CROSSED * cells / (speed['phase'] * steps)
            column = _clear_layer(eos, at, mode, start, cells, crossing, steps)
            assert column.max() < 1.0 + 1e-12
            exact = CROSSED * speed[mode] / speed['phase']
            edge = _depth_of_the_edge(column, start)
            print(start, mode, cells, f'{edge:.5f} {exact:.5f}')
            assert edge == pytest.approx(exact, rel=2e-3), (start, mode, cells)
            columns[start, mode, cells] = column
            edges[start, mode] = edge / exact * speed[mode]
        assert 1.28 < speed['interval'] / speed['phase'] < 1.40

    def profile():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        k = np.searchsorted(x, 0.7)
        depth, cells = np.linspace(0.0, 1.0, 401), (79.5 - np.arange(80)) / 80
        slope = depth[:, None] / CROSSED * _front(flux['phase'], content, 0.7)
        for mode, label, color in (HEAT_OF_ALL, HEAT_OF_THE_PHASE_CHANGE):
            exact = x[k + np.argmin(flux[mode][k:] + slope * content[k:], axis=1)]
            km = DEPTH / 1e3
            ax.plot(exact, depth * km, color=color, lw=3.0, alpha=0.5, label=f'{label}, exact')
            column = columns[0.7, mode, 80]
            ax.plot(column, cells * km, 'o', color=color, ms=3, label=f'{label}, code')
        ax.invert_yaxis()
        return _finish_plot(fig, ax, 'melt fraction', 'depth [km]')

    def speeds():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        starts = np.linspace(0.3, 0.95, 27)
        all_melt = {s: _front(mass, x, s) for s in (*starts, *STARTS)}
        for mode, label, color in (HEAT_OF_ALL, HEAT_OF_THE_PHASE_CHANGE):
            ratio = [_front(flux[mode], content, s) / all_melt[s] for s in starts]
            ax.plot(starts, ratio, color=color, lw=3.0, alpha=0.5, label=f'{label}, exact')
            marks = [edges[s, mode] / all_melt[s] for s in STARTS]
            ax.plot(STARTS, marks, 'o', color=color, label=f'{label}, code')
        ax.set_ylim(0.0, 1.05)
        return _finish_plot(fig, ax, 'melt fraction of the mush', 'relative speed')

    validation_plot(profile, 'separation_clear_layer')
    validation_plot(speeds, 'separation_clear_layer_speed')


# rock of 2 components: liquidus at the start [K], width of the melting interval [K], c_p
# [J/kg/K] of both phases, heat of the phase change [J/kg]
HOT, WIDTH, CP, LATENT = 4814.0, 963.0, 1700.0, 2.64e6


def _drag_law(x):
    """Mass flux of the melt over that at the Stokes speed, with the peak at 1/3 [1]."""
    return x * (1.0 - x) ** 2


def _exchange(flux, T):
    """Heat flux and flux of the composition at the faces between cells of the temperatures ``T``
    [K, base first], where melt of the cell below and as much mass of crystals of the cell above
    change places at the mass flux ``flux``: each phase carries its enthalpy and composition."""
    in_melt = (HOT - T) / WIDTH
    return flux * (LATENT - CP * np.diff(T)), flux * (in_melt[:-1] - (in_melt[1:] - 1.0))


def _two_components(start, cells, times):
    """Heat that the upper half of a closed column gains, over ``LATENT`` times the mass of the
    column, at the ``times`` [column depth over Stokes speed], the mean melt fraction, and the
    composition that the upper half gains times its share of the mass, for a rock of 2 components
    (Katz 2008, Eqs. 8 to 16).

    The enthalpy is ``c_p T + x L``. Crystals and melt of a cell have 1 temperature, and their
    compositions lie on 2 straight parallel phase boundaries: the solidus and the liquidus fall
    by ``WIDTH`` over 1 unit of composition ``c``, and that is also the difference between melt
    and crystals. Each phase carries its enthalpy and its composition across a face."""
    enthalpy = np.full(cells, CP * (HOT - WIDTH * (1.0 - start)) + LATENT * start)
    c, dt = np.zeros(cells), 0.2 / cells
    first, gain, melt, crossed = enthalpy.copy(), [], [], []
    for step in range(int(round(times[-1] / dt)) + 1):
        solidus = HOT - WIDTH * (1.0 + c)
        x = np.clip((enthalpy - CP * solidus) / (LATENT + CP * WIDTH), 0.0, 1.0)
        T = (enthalpy - LATENT * x) / CP
        gain.append((enthalpy - first)[cells // 2 :].sum() / cells / LATENT)
        melt.append(x.mean())
        crossed.append(c[cells // 2 :].sum() / cells)
        flux = np.minimum(
            _drag_law(np.minimum(x[:-1], 1.0 / 3.0)), _drag_law(np.maximum(x[1:], 1.0 / 3.0))
        )
        heat, solute = _exchange(flux, T)
        enthalpy = enthalpy - dt * cells * np.diff(heat, prepend=0.0, append=0.0)
        c = c - dt * cells * np.diff(solute, prepend=0.0, append=0.0)
    at = np.arange(len(gain)) * dt
    return [np.interp(times, at, values) for values in (gain, melt, crossed)]


def _one_composition(mode, start, cells, times):
    """As :func:`_two_components` for the mush of Aragog, whose temperature and entropy are
    linear in the melt fraction, with ``heat_of_moving_melt`` and ``face_flux``."""
    gap = (LATENT + CP * WIDTH) / (HOT - 0.5 * WIDTH)
    at = SimpleNamespace(temperature_solid=HOT - WIDTH, temperature_melt=HOT, gap=gap)
    values = {'temperature': {'solid': HOT - WIDTH, 'melt': HOT}}
    values['heat_capacity'] = dict.fromkeys(('solid', 'melt'), CP)
    eos = SimpleNamespace(
        _lookup_at_phase_boundary=lambda name, pressure, phase: values[name][phase],
        solidus_entropy=lambda pressure: 0.0,
        liquidus_entropy=lambda pressure: gap,
        latent_heat=lambda pressure: gap * (HOT - 0.5 * WIDTH),
    )
    law = heat_flux_law(_drag_law, *heat_of_moving_melt(eos, PRESSURE, mode))
    peak, dt = peak_melt_fraction(law, cells - 1), 0.2 / cells
    content = _heat_content(at, np.full(cells, start))
    first, gain, melt = content.copy(), [], []
    for step in range(int(round(times[-1] / dt)) + 1):
        x = np.clip(_melt_fraction(at, content), 0.0, 1.0)
        gain.append((content - first)[cells // 2 :].sum() / cells / LATENT)
        melt.append(x.mean())
        heat = face_flux(law, x[:-1], x[1:], peak)
        content = content - dt * cells * np.diff(heat, prepend=0.0, append=0.0)
    at_time = np.arange(len(gain)) * dt
    return np.interp(times, at_time, gain), np.interp(times, at_time, melt)


def test_the_exchange_of_2_components_carries_heat_and_composition():
    """Melt at 4000 K rises into a cell at 4100 K. Per kg the lower cell loses the enthalpy of the
    melt, c_p 4000 K + L, and gains that of the crystals, c_p 4100 K. The melt holds the
    composition of the liquidus at 4000 K and the crystals that of the solidus at 4100 K."""
    heat, solute = _exchange(np.array([2.0]), np.array([4000.0, 4100.0]))
    assert heat[0] == pytest.approx(2.0 * (LATENT - 100.0 * CP), rel=1e-12)
    liquidus, solidus = (HOT - 4000.0) / WIDTH, (HOT - WIDTH - 4100.0) / WIDTH
    assert solute[0] == pytest.approx(2.0 * (liquidus - solidus), rel=1e-12)
    assert solute[0] == pytest.approx(2.0 * (1.0 + 100.0 / WIDTH), rel=1e-12)


def test_the_heat_of_moving_melt_is_that_of_a_rock_of_2_components(validation_plot):
    """Melt rises through a column with a melt fraction of 0.5. Until a front arrives the upper
    half gains the mass that crosses the middle times the heat of the phase change, to 1e-3, in a
    rock of 2 components and with the heat of the moving melt; the heat of the whole interval is
    62 % too large. At 0.3 and 0.7 the mush of Aragog is off by -7.2 % and 7.2 %, because its
    entropy and not its enthalpy is linear in the melt fraction. In the rock of 2 components melt
    and crystals differ by 1 unit of composition, so the mass that crosses the middle is also the
    composition that crosses it. Its mean melt fraction stays; that of 1 composition falls."""
    times = np.linspace(0.0, 3.0, 61)
    whole = 1.0 + CP * WIDTH / LATENT
    slope = whole * WIDTH / (HOT - 0.5 * WIDTH)  # of the heat over LATENT in the melt fraction
    curves = {}
    for cells, start in itertools.product((100, 200), (0.3, 0.5, 0.7)):
        for name, ratio in (
            ('2 components', 1.0),
            ('phase', 1.0 + slope * (start - 0.5)),
            ('interval', whole),
        ):
            if name == '2 components':
                gain, melt, crossed = _two_components(start, cells, times)
                np.testing.assert_allclose(melt, start, rtol=1e-12)
                mass = 0.5 * _drag_law(start)
                assert np.interp(0.5, times, crossed) == pytest.approx(mass, rel=1e-3)
            else:
                gain, melt = _one_composition(name, start, cells, times)
                assert np.all(np.diff(melt) < 0.0)
            found = np.interp(0.5, times, gain) / (0.5 * _drag_law(start))
            print(cells, start, name, f'{found:.5f} {ratio:.5f}', melt[-1])
            assert found == pytest.approx(ratio, rel=1e-3), (cells, start, name)
            curves[start, name] = gain

    def figure():
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(5.4, 3.9))
        for name, label, color, style in (
            ('2 components', '2 components', 'C2', {'lw': 3.0, 'alpha': 0.5}),
            (*HEAT_OF_THE_PHASE_CHANGE, {'ls': '--'}),
            (*HEAT_OF_ALL, {'ls': ':'}),
        ):
            ax.plot(times, curves[0.5, name], color=color, label=label, **style)
        ax.axvline(0.5, color=plt.rcParams['text.color'], lw=0.8, alpha=0.5)
        return _finish_plot(fig, ax, 'relative time', 'relative heat gain')

    validation_plot(figure, 'separation_two_components')

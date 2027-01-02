"""Utilities for tests."""

from __future__ import annotations

import gc
import importlib.resources
import json
import logging
import os
import platform
import sys
import warnings
from contextlib import AbstractContextManager, contextmanager
from functools import partial
from importlib.resources.abc import Traversable
from pathlib import Path

import numpy as np
import pytest

from aragog import CFG_DATA
from aragog import logger as _PACKAGE_LOGGER
from aragog.eos.entropy import EntropyEOS
from aragog.solver import cvode
from tools.verification import _ssc_helpers
from tools.verification._ssc_helpers import _parsed

__all__ = [
    '_parsed',
    'assert_figure_legend_below',
    'assert_legend_clear',
    'entropy_eos_copy',
    'entropy_eos_jax',
    'opaque_legend',
    'package_logger_isolation',
    'write_ps_table',
]

_REPO_ROOT = Path(__file__).resolve().parent.parent
_FWL_DATA = os.environ.get('FWL_DATA')
_CANDIDATES = [
    os.environ.get('ARAGOG_TEST_EOS_DIR'),
    f'{_FWL_DATA}/aragog/spider_eos' if _FWL_DATA else None,
    str(_REPO_ROOT.parent / 'output' / 'coupled_parity' / 'spider' / 'data' / 'spider_eos'),
]
EOS_DIR = next(
    (Path(p) for p in _CANDIDATES if p and Path(p).exists()),
    Path(_CANDIDATES[-1]),
)
needs_cvode = pytest.mark.skipif(not cvode.available(), reason='CVODE requires sundials4py')
needs_eos = pytest.mark.skipif(
    not EOS_DIR.exists(),
    reason=f'SPIDER P-S tables not found at {EOS_DIR}.',
)


def entropy_eos_copy(
    eos_dir: Path | str = EOS_DIR, strict_range: bool = False, identity_alpha: bool = False
) -> EntropyEOS:
    """Return an independent copy of ``EntropyEOS(eos_dir, strict_range)``."""
    return _ssc_helpers.entropy_eos_copy(
        eos_dir, strict_range, identity_alpha, eos_class=EntropyEOS
    )


def mixing_length_profile_for(core_bc: str) -> str:
    """The mixing-length profile of the test builders: 'constant' for core_bc energy_balance or
    gradient, where the solver refuses 'nearest_boundary' with inner boundary condition 1."""
    return 'constant' if core_bc in ('energy_balance', 'gradient') else 'nearest_boundary'


def returns(fn, *args):
    """Return ``fn(*args)``; an exception fails the test (``Failed:``) instead of erroring it."""
    try:
        return fn(*args)
    except Exception as exc:
        pytest.fail(f'{getattr(fn, "__name__", fn)} raised {exc!r}')


def entropy_eos_jax(eos_dir: Path | str = EOS_DIR):
    """Return the ``EntropyEOS_JAX`` of ``eos_dir``, parsed once per process."""
    return _ssc_helpers.entropy_eos_jax(eos_dir)


PALEOS_CUT = Path(__file__).parent / 'validation' / 'data' / 'paleos_iron_liquid_cut_3tpa.npz'


EARTH = dict(
    rho_cen=12500.0, length_scale=7272e3, r_cmb=3480e3, p_cmb=136e9, alpha=1.35e-5, c_p=840.0
)


def gaussian_core_arrays(g, n: int) -> dict:
    """Core arrays ``r, m, P, rho, g`` of the Gaussian profile ``g`` on ``n`` uniform nodes."""
    r = np.linspace(0.0, g.r_cmb, n)
    names = {'m': g.enclosed_mass, 'P': g.pressure, 'rho': g.density, 'g': g.gravity}
    return {'r': r, **{k: np.asarray(f(r)) for k, f in names.items()}}


def write_core(path, rho_cen: float = 12500.0, n: int = 101, **extra):
    """Write the core arrays of an Earth Gaussian core (r_cmb 3480 km, P_cmb 136 GPa) as a
    Zalmoxis-style ``.npz`` at ``path``; return the path and the core mass [kg]."""
    from aragog.core.profiles import GaussianCoreProfiles

    g = GaussianCoreProfiles(**{**EARTH, 'rho_cen': rho_cen})
    arrays = gaussian_core_arrays(g, n)
    arrays |= {
        'phase': np.zeros(n),
        'M_ic': np.array(0.0),
        'w_layers': np.array('{"outer": {"S": 0.0}}'),
    }
    np.savez_compressed(path, **(arrays | extra))
    return path, float(arrays['m'][-1])


def reference_heat_change(b, t0, dt, n=256):
    """Composite 64-point Gauss-Legendre integral of the effective capacity on ``n`` panels per
    piece, in u = sqrt(T_onset - T) below the onset; split at the onset and freeze-out."""
    import jax

    x, w = np.polynomial.legendre.leggauss(64)
    cap = jax.jit(jax.vmap(b.effective_capacity))
    on, t1 = b.t_onset, t0 + dt
    inner = [c for c in (on, b.t_freeze) if min(t0, t1) < c < max(t0, t1)]
    cuts = sorted({t0, t1, *inner})
    total = 0.0
    for a, c in zip(cuts[:-1], cuts[1:]):
        above = a >= on
        lo, hi = (a, c) if above else (np.sqrt(on - c), np.sqrt(on - a))
        edges = np.linspace(lo, hi, n + 1)
        for e0, e1 in zip(edges[:-1], edges[1:]):
            s = 0.5 * (e0 + e1) + 0.5 * (e1 - e0) * x
            vals = np.asarray(cap(s)) if above else np.asarray(cap(on - s**2)) * 2.0 * s
            total += 0.5 * (e1 - e0) * float(np.sum(w * vals))
    return total if dt > 0 else -total


def legend_outside(fig, ax) -> None:
    """Put the legend of ``ax`` right of the axes and assert that it covers no data."""
    legend = ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1.0), fontsize='small')
    fig.tight_layout()
    fig.canvas.draw()
    assert legend.get_window_extent().x0 >= ax.get_window_extent().x1


def opaque_legend(ax, **kwargs):
    """Draw a legend of ``ax`` in 8 pt whose frame, in the axes colour, hides the grid."""
    kwargs.setdefault('fontsize', 8)
    return ax.legend(
        frameon=True, framealpha=1.0, facecolor=ax.get_facecolor(), edgecolor='none', **kwargs
    )


def write_ps_table(path, P, S, values) -> None:
    """Write a P-S table in the SPIDER layout (P varies fastest, unit scales); values (n_P, n_S)."""
    rows = [
        f'{p:.17g} {s:.17g} {values[i, j]:.17g}'
        for j, s in enumerate(S)
        for i, p in enumerate(P)
    ]
    head = f'# 5 {len(P)} {len(S)}\n#\n#\n#\n# 1 1 1\n'
    Path(path).write_text(head + '\n'.join(rows) + '\n')


def assert_figure_legend_below(fig) -> None:
    """The figure legend sits below the axes: it overlaps neither the axes nor any text."""
    import matplotlib.pyplot as plt
    from matplotlib.text import Text

    fig.canvas.draw()
    (legend,) = fig.legends
    box, own = legend.get_window_extent(), set(legend.findobj())
    for ax in fig.axes:
        assert not box.overlaps(ax.get_window_extent())
    for text in fig.findobj(Text):
        if text.get_visible() and text.get_text() and text not in own:
            assert not box.overlaps(text.get_window_extent()), text.get_text()
    plt.close(fig)


def assert_legend_clear(fig) -> None:
    """Assert that no legend of ``fig`` covers a marker or a line of its axes, or a text.

    Each drawn line is sampled at 50 points per segment in display space, markers at their
    points, and the legend box is padded by half the marker size. The frame must be opaque, so
    that no gridline shows behind the text, and the box must stay off every band of the axes.
    No drawn text of the figure outside the legend may overlap the legend box; a tick label
    outside its axis limits stays visible as an object, but is not drawn.
    """
    from matplotlib.text import Text

    fig.canvas.draw()
    undrawn = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            pad = 1.0e-6 * (hi - lo)
            for tick in axis.get_major_ticks() + axis.get_minor_ticks():
                if not lo - pad <= tick.get_loc() <= hi + pad:
                    undrawn |= {tick.label1, tick.label2}
    for ax in fig.axes:
        legend = ax.get_legend()
        if legend is None:
            continue
        assert legend.get_frame_on() and legend.get_frame().get_facecolor()[3] == 1.0, (
            f'the legend frame of {ax.get_ylabel()!r} is not opaque'
        )
        for band in ax.patches:
            assert not legend.get_window_extent().overlaps(band.get_window_extent()), (
                f'the legend of {ax.get_ylabel()!r} covers a band'
            )
        paths = [
            (
                ln.get_transform().transform(ln.get_xydata()),
                ln.get_markersize(),
                ln.get_linestyle(),
            )
            for ln in ax.get_lines()
            if ln.get_visible()
        ]
        for coll in ax.collections:
            if hasattr(coll, 'get_segments'):
                tr = coll.get_transform()
                paths += [(tr.transform(seg), 0.0, '-') for seg in coll.get_segments()]
        for xy, ms, ls in paths:
            box = legend.get_window_extent().padded(0.5 * ms * fig.dpi / 72.0)
            s = np.linspace(0.0, 1.0, 2 if ls in ('None', '', ' ') else 50)[:, None]
            dense = np.concatenate(
                [xy[:1]] + [a + s * (b - a) for a, b in zip(xy[:-1], xy[1:])]
            )
            hit = box.count_contains(dense[np.all(np.isfinite(dense), axis=1)])
            assert hit == 0, f'the legend of {ax.get_ylabel()!r} covers {hit} plotted points'
        box, own = legend.get_window_extent(), set(legend.findobj()) | undrawn
        for text in fig.findobj(Text):
            if text.get_visible() and text.get_text() and text not in own:
                assert not box.overlaps(text.get_window_extent()), (
                    f'a legend covers the text {text.get_text()!r}'
                )


def make_mesh(N: int = 10, scale_p: float = 1.0):
    """Build a canonical MeshArrays test fixture."""
    import jax.numpy as jnp

    from aragog.jax.phase import MeshArrays

    r_inner = 3.480e6
    r_outer = 6.371e6
    r_stag = np.linspace(r_inner, r_outer, N)
    dr = np.diff(r_stag)
    r_basic = np.zeros(N + 1)
    r_basic[0] = r_inner
    r_basic[-1] = r_outer
    r_basic[1:-1] = 0.5 * (r_stag[:-1] + r_stag[1:])
    area = 4.0 * np.pi * r_basic**2
    volume = (4.0 / 3.0) * np.pi * np.diff(r_basic**3)
    ml = np.maximum(np.minimum(r_basic - r_inner, r_outer - r_basic), 1.0)
    d_dr = np.zeros((N + 1, N))
    for i in range(1, N):
        d_dr[i, i - 1] = -1.0 / dr[i - 1]
        d_dr[i, i] = 1.0 / dr[i - 1]
    d_dr[0, :] = d_dr[1, :]
    d_dr[-1, :] = d_dr[-2, :]
    q_mat = np.zeros((N + 1, N))
    q_mat[0, 0] = 1.0
    q_mat[-1, -1] = 1.0
    for i in range(1, N):
        q_mat[i, i - 1] = 0.5
        q_mat[i, i] = 0.5
    p_stag = np.linspace(135e9, 1e5, N) * scale_p
    p_basic = q_mat @ p_stag
    return MeshArrays(
        d_dr_matrix=jnp.asarray(d_dr),
        quantity_matrix=jnp.asarray(q_mat),
        area=jnp.asarray(area),
        volume=jnp.asarray(volume),
        cell_density=jnp.full_like(jnp.asarray(volume), 4000.0),
        radii_basic=jnp.asarray(r_basic),
        radii_stag=jnp.asarray(r_stag),
        mixing_length=jnp.asarray(ml),
        mixing_length_sq=jnp.asarray(ml**2),
        mixing_length_cu=jnp.asarray(ml**3),
        P_stag=jnp.asarray(p_stag),
        P_basic=jnp.asarray(p_basic),
        gravity=jnp.full(N + 1, 10.0),
    )


def pytest_collection_finish(session):
    """Parse the tables before the first test, outside every per-test timeout.

    A failed parse is reported as a warning and re-raised in each test that needs the tables.
    """
    if session.config.option.collectonly or not EOS_DIR.exists():
        return
    modules = {getattr(item, 'module', None) for item in session.items}
    for helper in (entropy_eos_copy, entropy_eos_jax):
        if any(hasattr(m, helper.__name__) for m in modules):
            try:
                helper(EOS_DIR)
            except Exception as exc:
                warnings.warn(f'EOS table warm-up failed: {exc!r}', stacklevel=1)


@contextmanager
def package_logger_isolation():
    """Restore the level, handlers and flags of the package logger on exit.

    Each handler attached in the block and not attached before it is closed, also one that the code
    in the block detached again. Child loggers, filters and ``logging.disable`` are not covered.
    """
    lg = _PACKAGE_LOGGER
    level, propagate, disabled = lg.level, lg.propagate, lg.disabled
    handlers = list(lg.handlers)
    outer_recorder = vars(lg).get('addHandler')
    forward = outer_recorder or partial(logging.Logger.addHandler, lg)
    added = []

    def record(handler):
        added.append(handler)
        forward(handler)

    lg.addHandler = record
    try:
        yield
    finally:
        if outer_recorder is None:
            del lg.addHandler
        else:
            lg.addHandler = outer_recorder
        for handler in dict.fromkeys(added + lg.handlers):
            if handler not in handlers:
                handler.close()
        lg.handlers = handlers
        lg.propagate = propagate
        lg.disabled = disabled
        lg.setLevel(level)


@pytest.fixture(autouse=True)
def _isolated_package_logger():
    """Restore the package logger after each test, see ``package_logger_isolation``.

    ``aragog run`` sets the logger to DEBUG with a console and a file handler for the rest of the
    process.
    """
    with package_logger_isolation():
        yield


@pytest.fixture
def keep_energy_trace(monkeypatch):
    """Keep the quadrature nodes of each CVODE solve as ``energy_trace``, for a test that
    reads the nodes; it adds a copy of them and changes nothing the solve computes."""
    from aragog.solver.entropy_solver import EntropySolver

    monkeypatch.setattr(EntropySolver, 'keep_energy_trace', True)


@pytest.fixture
def mass_from_tables(monkeypatch):
    """Take the cell mass of the right-hand side from the table density on both paths.

    Arrays stored with that mass then compare every other part of the current code. With equal
    densities the structure mass gives the same result, so this is also the check that only
    the mass differs.
    """
    from aragog.solver.entropy_solver import EntropySolver
    from aragog.solver.entropy_state import EntropyState

    def density(state):
        rho = np.ravel(state.phase_staggered.density())
        return rho if rho.size else state.__dict__['cell_density']  # empty before an update

    def keep(state, value):
        state.__dict__['cell_density'] = value

    def mass(solver):
        return solver.state.cell_density * solver._volume_flat

    def ignore(*_):
        """The live mass replaces the one that the solver sets at its start."""

    monkeypatch.setattr(EntropyState, 'cell_density', property(density, keep), raising=False)
    monkeypatch.setattr(EntropySolver, '_mass_flat', property(mass, ignore), raising=False)
    try:
        import equinox as eqx
        import jax

        from aragog.jax import solver as jax_solver
    except ImportError:
        yield
        return

    def with_table_mass(parts):
        def rates(t, y, args, *mode_and_areas, **options):
            eos, params, mesh, *rest = args
            S = y[: mesh.P_stag.shape[0]]
            phase = jax_solver.evaluate_phase(
                eos, params, mesh.P_stag, S, include_rheology=False
            )
            mesh = eqx.tree_at(lambda m: m.cell_density, mesh, phase.density)
            return parts(t, y, (eos, params, mesh, *rest), *mode_and_areas, **options)

        return rates

    # the mode functions of the powers come from a registry, so ``step_powers`` has its own
    for name in (
        '_dSdt_parts',
        '_dSdt_energy_balance_parts',
        '_dSdt_core_module_parts',
        'step_powers',
    ):
        monkeypatch.setattr(jax_solver, name, with_table_mass(getattr(jax_solver, name)))
    jax.clear_caches()
    yield
    jax.clear_caches()


@pytest.fixture
def stored_marks(request):
    """Return ``marks(name, data)``, the solver points that a validation plot draws.

    Step positions and errors near round-off differ between platforms, so the plot reads them
    from ``tests/validation/data/<name>.json``. With ``--validation-plots`` the file is first
    written from ``data``, the points of this run (lists of numbers, kept to 4 digits).
    """

    def short(x):
        return [short(v) for v in x] if hasattr(x, '__len__') else float(f'{x:.4g}')

    def marks(name, data):
        path = Path(__file__).parent / 'validation' / 'data' / f'{name}.json'
        if request.config.getoption('--validation-plots') is not None:
            rows = {'platform': f'{platform.system()} {platform.machine()}'}
            rows |= {k: short(v) for k, v in data.items()}
            body = ',\n'.join(f'{json.dumps(k)}: {json.dumps(v)}' for k, v in rows.items())
            path.write_text('{\n' + body + '\n}\n')
        return json.loads(path.read_text())

    return marks


def _recorded(monkeypatch, name):
    """List of the values that each call of the CVODE function ``name`` passes, in order."""
    seen, change = [], getattr(cvode.cvodes, name)

    def record(mem, *values):
        """Note the values, then set them."""
        seen.append(values if len(values) > 1 else values[0])
        return change(mem, *values)

    monkeypatch.setattr(cvode.cvodes, name, record)
    return seen


@pytest.fixture
def limits_set(monkeypatch):
    """Every value that CVODE receives as its largest step."""
    return _recorded(monkeypatch, 'CVodeSetMaxStep')


@pytest.fixture
def bounds_set(monkeypatch):
    """Every pair of growth factors between which CVODE is told to keep its step and order."""
    return _recorded(monkeypatch, 'CVodeSetEtaFixedStepBounds')


@pytest.fixture(autouse=True, scope='module')
def _free_jax_caches_per_file():
    """Free the compiled JAX programs each time a process leaves a test file."""
    yield
    if 'jax' in sys.modules:
        sys.modules['jax'].clear_caches()
    gc.collect()


class Helper:
    """Helper class for tests

    Args:
        atol: Absolute tolerance for passing tests. Defaults to 1.0e-4.
        rtol: Relative tolerance for passing tests Defaults to 1.0e-4.

    Attributes:
        atol: Absolute tolerance
        rtol: Relative tolerance
        test_data: Path to the reference test data
    """

    def __init__(self, atol: float = 1.0e-4, rtol: float = 1.0e-4):
        self.atol: float = atol
        self.rtol: float = rtol
        self.test_data: Traversable = importlib.resources.files('tests.reference')

    @staticmethod
    def get_cfg_file(filename: str) -> AbstractContextManager[Path]:
        return importlib.resources.as_file(CFG_DATA.joinpath(filename))

    def get_reference_file(self, filename: str) -> AbstractContextManager[Path]:
        return importlib.resources.as_file(self.test_data.joinpath(filename))


@pytest.fixture(scope='module')
def helper():
    return Helper()


def option_z_parameters(*, n_nodes: int = 12, end_time: float = 2.0):
    """Short quasi_steady CVODE run with ``use_jax_jacobian = true`` on the SPIDER tables."""
    from aragog.parser import (
        Parameters,
        _BoundaryConditionsParameters,
        _EnergyParameters,
        _InitialConditionParameters,
        _MeshParameters,
        _PhaseMixedParameters,
        _PhaseParameters,
        _SolverParameters,
    )

    bc = _BoundaryConditionsParameters(
        outer_boundary_condition=1,
        outer_boundary_value=1500.0,
        inner_boundary_condition=2,
        inner_boundary_value=0.0,
        emissivity=1.0,
        equilibrium_temperature=255.0,
        core_heat_capacity=880.0,
        core_bc='quasi_steady',
    )
    en = _EnergyParameters(
        conduction=True,
        convection=True,
        gravitational_separation=False,
        mixing=False,
        radionuclides=False,
        tidal=False,
        solver_method='cvode',
        use_jax_jacobian=True,
    )
    ic = _InitialConditionParameters(
        initial_condition=1, surface_temperature=3500.0, basal_temperature=3500.0
    )
    mesh = _MeshParameters(
        outer_radius=6.371e6,
        inner_radius=3.480e6,
        number_of_nodes=n_nodes,
        mixing_length_profile='nearest_boundary',
        core_density=10500.0,
        eos_method=1,
        cmb_cell_thickness=0.0,  # uniform mesh: the reference numbers of its tests
        surface_cell_thickness=0.0,
    )
    pl = _PhaseParameters(
        density=4000.0,
        heat_capacity=1000.0,
        melt_fraction=1.0,
        thermal_conductivity=4.0,
        thermal_expansivity=3e-5,
        viscosity=10.0,
    )
    ps = _PhaseParameters(
        density=4200.0,
        heat_capacity=1000.0,
        melt_fraction=0.0,
        thermal_conductivity=4.0,
        thermal_expansivity=3e-5,
        viscosity=1e21,
    )
    pm = _PhaseMixedParameters(
        latent_heat_of_fusion=4.0e5,
        rheological_transition_melt_fraction=0.4,
        rheological_transition_width=0.15,
        solidus='solidus.dat',
        liquidus='liquidus.dat',
        phase='mixed',
        phase_transition_width=0.01,
        grain_size=1.0e-3,
    )
    sv = _SolverParameters(
        start_time=0.0,
        end_time=end_time,
        atol=1.0e-6,
        rtol=1.0e-6,
        tsurf_poststep_change=30.0,
    )
    return Parameters(
        boundary_conditions=bc,
        energy=en,
        initial_condition=ic,
        mesh=mesh,
        phase_solid=ps,
        phase_liquid=pl,
        phase_mixed=pm,
        radionuclides=[],
        solver=sv,
    )

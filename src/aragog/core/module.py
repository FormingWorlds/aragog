"""Standalone core-evolution module and the config-driven budget factory.

Two couplings expose the same physics. The solver-coupled path appends
``T_cmb`` to the entropy solver's state vector (``core_bc =
'core_module'``), so the core temperature advances inside every CVODE
sub-step. The module here is the pure coupling: :class:`CoreModule` holds
the core state itself and advances it over an externally supplied heat-flow
interval with fixed Runge-Kutta sub-steps, recording the sub-step
trajectory so a caller integrating over a coupling step never loses the
fast transients inside it. Both couplings share :class:`CoreEnergyBudget`,
so they can be compared on identical physics.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import numbers
import pathlib

import jax
import jax.numpy as jnp
import numpy as _np

from aragog.core.alloy import ELEMENTS, INERT, AlloyLiquidus
from aragog.core.boundary_layer import RA_CRIT_CMB_DEFAULT, check_ra_crit
from aragog.core.budget import CoreEnergyBudget
from aragog.core.entropy import CoreEntropyBudget
from aragog.core.iron_table import LiquidIronTable
from aragog.core.melting import IronMeltingCurve, QuadraticMeltingCurve
from aragog.core.profiles import GaussianCoreProfiles
from aragog.core.profiles_tabulated import (
    C_P_OVERRIDE,
    TabulatedCoreProfiles,
    is_positive_number,
)
from aragog.core.regime import (
    REGIME_FULLY_FROZEN,
    crystallization_regime,
    refuse_unmodelled_regime,
)

logger = logging.getLogger('fwl.' + __name__)

jax.config.update('jax_enable_x64', True)

# Factory defaults: Earth-like values so a bare configuration is runnable.
# The entropy of fusion is the PALEOS calibration anchor, 1.16 k_B per atom
# of iron (Zhang et al. 2015), converted to 172.8 J/kg/K.
_FACTORY_DEFAULTS = {
    'rho_cen': 12500.0,
    'length_scale': 7272e3,
    'alpha': 1.35e-5,
    'c_p': 840.0,
    'ds_fusion': 172.8,
    'icn_width': 10.0,
}

_PROFILE_KEYS = frozenset(
    {
        'rho_cen',
        'length_scale',
        'p_cmb',
        'alpha',
        'c_p',
        'pressure_mode',
        'adiabat_mode',
        'm_core',
        'p_cen',
        'fit_profile',
    }
)
_CURVE_KEYS = {
    'iron': frozenset({'light_element_fraction', 'depression'}),
    'quadratic': frozenset({'t_m0', 't_m1', 't_m2'}),
    # bulk mass fractions of the light elements, constant
    'alloy': frozenset(f'w_{el}' for el in ELEMENTS),
}
# Per-element partition coefficient (absent = 1) and compositional expansivity (absent = 0) of
# an alloy core, passed to the budget as ``partition`` and ``expansivity``.
_ALLOY_BUDGET_KEYS = {
    **{f'D_{el}': ('partition', el, 1.0) for el in ELEMENTS},
    **{f'beta_{el}': ('expansivity', el, 0.0) for el in ELEMENTS},
}
_BUDGET_KEYS = frozenset(
    {
        'ds_fusion',
        'icn_width',
        'latent_heat',
        'alpha_c',
        'c_light',
        'capacity_mode',
        'freezing_mode',
        'legacy_rho_core',
        'legacy_tfac',
        'stratification',
        'k_core',
    }
)
# The tabulated core: the PALEOS liquid iron table and the Zalmoxis core arrays (.npz).
PROFILE_SOURCES = ('gaussian', 'paleos')
_TABULATED_FILES = ('core_liquid_table', 'core_profile_file')
_TABULATED_KEYS = frozenset({'profile_source', 'core_cp_override', 'core_t_cmb_step'})
CORE_CP_OVERRIDE_DEFAULT = C_P_OVERRIDE
# Shell settings of a stratified core: config key -> CoreShell keyword.
_LAYER_KEYS = {
    'layer_base_fraction': 'base_fraction',
    'layer_cells': 'n_cells',
    'layer_top_cell': 'top_cell',
    'layer_k_mix': 'k_mix',
    'layer_g_mix': 'g_mix',
}
# Every key build_core_module_budget accepts; both curves' keys are accepted whatever the
# selector, since a config surface (the PROTEUS attrs block) carries every field.
CORE_MODULE_KEYS = (
    _PROFILE_KEYS
    | _CURVE_KEYS['iron']
    | _CURVE_KEYS['quadratic']
    | _CURVE_KEYS['alloy']
    | _BUDGET_KEYS
    | set(_ALLOY_BUDGET_KEYS)
    | set(_LAYER_KEYS)
    | {'melting_curve'}
    | _TABULATED_KEYS
    | set(_TABULATED_FILES)
)


def _check_budget_params(params: dict) -> str:
    """Refuse an unrecognised key, an unknown melting-curve selector, a quadratic curve without
    its three coefficients, a mass fraction, partition or expansivity key off its default with
    another curve, a depression key of the iron curve off 0 with an alloy curve and a
    ``fit_profile`` that is not a boolean; return the selector. The quadratic coefficients,
    which a config surface always carries, are accepted and not used with an alloy curve. The
    budget refuses an alloy curve with a nonzero ``alpha_c`` or ``c_light``."""
    unknown = set(params) - CORE_MODULE_KEYS
    if unknown:
        raise ValueError(f'unrecognised core_module_params keys: {sorted(unknown)}')
    curve_kind = params.get('melting_curve', 'iron')
    if curve_kind not in _CURVE_KEYS:
        raise ValueError(f'unknown melting_curve {curve_kind!r}')
    missing = sorted(k for k in _CURVE_KEYS['quadratic'] if params.get(k) is None)
    if curve_kind == 'quadratic' and missing:
        raise ValueError(f"melting_curve = 'quadratic' needs {missing}")
    if curve_kind == 'alloy':
        defaults, only = dict.fromkeys(_CURVE_KEYS['iron'], 0.0), 'iron'
    else:
        defaults = {
            **{k: default for k, (_, _, default) in _ALLOY_BUDGET_KEYS.items()},
            **dict.fromkeys(_CURVE_KEYS['alloy'], 0.0),
        }
        only = 'alloy'
    off = sorted(
        k
        for k, default in defaults.items()
        if params.get(k) is not None and not _equals(params[k], default)
    )
    if off:
        raise ValueError(f"{off} act only with melting_curve = '{only}'")
    if params.get('fit_profile') not in (None, True, False):
        raise ValueError(f'fit_profile must be true or false, got {params["fit_profile"]!r}')
    _check_tabulated_params(params)
    return curve_kind


def _equals(value, default: float) -> bool:
    """True for a real number (not a boolean) equal to ``default``."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and value == default


def _check_tabulated_params(params: dict) -> None:
    """Refuse an unknown ``profile_source``, table files without ``'paleos'``, a ``'paleos'``
    source without its files or with a stratified core, and a bad c_p override or grid step."""
    source = params.get('profile_source')
    if source is not None and source not in PROFILE_SOURCES:
        raise ValueError(f'profile_source must be one of {PROFILE_SOURCES}, got {source!r}')
    given = [k for k in _TABULATED_FILES if params.get(k) is not None]
    if source in (None, 'gaussian'):
        if given:
            raise ValueError(f"{given} are read only with profile_source = 'paleos'")
        return
    missing = sorted(set(_TABULATED_FILES) - set(given))
    if missing:
        raise ValueError(f"profile_source = 'paleos' needs {missing}")
    for k in _TABULATED_FILES:
        if not isinstance(params[k], (str, pathlib.PurePath)) or not str(params[k]):
            raise ValueError(f'{k} must be a file path, got {params[k]!r}')
    if params.get('stratification'):
        raise ValueError("profile_source = 'paleos' does not support stratification yet")
    cp = params.get('core_cp_override')
    if cp is not None and cp != 'table' and not is_positive_number(cp):
        raise ValueError(f"core_cp_override must be a positive number or 'table', got {cp!r}")
    step = params.get('core_t_cmb_step')
    if step is not None and not is_positive_number(step):
        raise ValueError(f'core_t_cmb_step must be a positive number, got {step!r}')


def file_md5(path) -> str:
    """md5 of the bytes of the file at ``path``."""
    return hashlib.md5(pathlib.Path(path).read_bytes(), usedforsecurity=False).hexdigest()


def core_module_cache_key(params: dict, r_cmb: float, p_cmb: float) -> tuple:
    """Key under which a solver keeps a built budget: the parameters, the CMB geometry and
    the content of the tabulated-core files, so that a structure update that rewrites a file
    at the same path rebuilds the budget."""
    files = tuple(file_md5(params[k]) for k in _TABULATED_FILES if params.get(k) is not None)
    return (sorted(params.items()), float(r_cmb), params.get('p_cmb', p_cmb), files)


@functools.lru_cache(maxsize=4)
def _liquid_table(path: str, md5: str) -> LiquidIronTable:
    """The table at ``path``, read once per content."""
    return LiquidIronTable.from_file(path)


def load_core_arrays(path) -> dict:
    """Core arrays of a Zalmoxis structure from an ``.npz`` with the names of its
    ``result['core']``; 0-d arrays (``M_ic``, ``R_icb``, ``P_icb``) come back as floats and a
    string array (``w_layers``, JSON) as ``str``.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    ValueError
        If ``path`` is not an ``.npz`` file.
    """
    path = pathlib.Path(path)
    if path.suffix != '.npz':
        raise ValueError(f'core_profile_file must be an .npz file, got {path.name}')
    if not path.is_file():
        raise FileNotFoundError(f'core_profile_file not found: {path}')
    out = {}
    with _np.load(path, allow_pickle=False) as data:
        for key in data.files:
            arr = data[key]
            if arr.ndim == 0:
                out[key] = str(arr) if arr.dtype.kind in 'US' else float(arr)
            else:
                out[key] = arr
    return out


def _tabulated_profiles(params: dict, r_cmb: float, p_cmb: float, m_core: float | None):
    """The tabulated profile of a ``'paleos'`` source, checked against the solver CMB radius;
    a CMB pressure more than 1 % from the solver value ``p_cmb`` [Pa] is logged."""
    table_path = str(params['core_liquid_table'])
    table = _liquid_table(table_path, file_md5(table_path))
    cp = params.get('core_cp_override')
    profiles = TabulatedCoreProfiles(
        load_core_arrays(params['core_profile_file']),
        table,
        c_p=None if cp == 'table' else (CORE_CP_OVERRIDE_DEFAULT if cp is None else cp),
        t_cmb_step=params.get('core_t_cmb_step') or 10.0,
        m_core=m_core,
    )
    if not abs(profiles.r_cmb - r_cmb) <= max(1.0, 1e-9 * r_cmb):
        raise ValueError(
            f'core_profile_file ends at r = {profiles.r_cmb:.6e} m, the mesh CMB at '
            f'{r_cmb:.6e} m'
        )
    if not abs(profiles.p_cmb - p_cmb) <= 0.01 * abs(p_cmb):
        logger.warning(
            'core_profile_file has a CMB pressure of %.4e Pa, the mesh %.4e Pa',
            profiles.p_cmb,
            p_cmb,
        )
    return profiles


def split_core_module_params(
    params: dict | None,
) -> tuple[dict, float, float | str | None]:
    """Split ``core_module_params`` into the budget keys, ``q_radio`` [W] and ``ra_crit_cmb``.

    Raises
    ------
    ValueError
        On a ``ra_crit_cmb`` that is not None, ``'phase'`` or a positive finite number, or on
        budget keys that
        :func:`build_core_module_budget` refuses before it builds the core profile.
    """
    params = dict(params or {})
    q_radio = float(params.pop('q_radio', 0.0))
    ra_crit = check_ra_crit(params.pop('ra_crit_cmb', RA_CRIT_CMB_DEFAULT))
    _check_budget_params(params)
    return params, q_radio, ra_crit


def build_core_module_budget(
    params: dict,
    *,
    r_cmb: float,
    p_cmb_fallback: float,
    m_core: float | None = None,
    p_cen: float | None = None,
) -> CoreEnergyBudget:
    """Build a :class:`CoreEnergyBudget` from a flat config dict.

    Recognised keys: profile parameters (``rho_cen``, ``length_scale``,
    ``p_cmb``, ``alpha``, ``c_p``, ``pressure_mode``, ``adiabat_mode``, ``m_core``,
    ``p_cen``, ``fit_profile``), the melting-curve selector
    ``melting_curve`` (``'iron'`` with ``light_element_fraction`` and
    ``depression``, ``'quadratic'`` with ``t_m0``/``t_m1``/``t_m2``, or ``'alloy'``
    with the bulk mass fractions ``w_S``, ``w_C``, ``w_O``, ``w_Si``, ``w_H``, ``w_N``, an
    unset one zero, for an :class:`AlloyLiquidus`),
    and the budget parameters (``ds_fusion``, ``icn_width``,
    ``latent_heat``, ``alpha_c``, ``c_light``, ``capacity_mode``,
    ``legacy_rho_core``, ``legacy_tfac``, ``stratification``,
    ``k_core``), and the shell of a stratified core (``layer_base_fraction``,
    ``layer_cells``, ``layer_top_cell``, ``layer_k_mix``, ``layer_g_mix``). The CMB radius comes from the caller (the solver's
    mesh), never from the dict, and ``p_cmb`` falls back to the
    caller's value when absent.

    ``profile_source = 'paleos'`` builds a :class:`TabulatedCoreProfiles` instead, from the
    core arrays in ``core_profile_file`` (an ``.npz`` with the names of the Zalmoxis
    ``result['core']``) on the PALEOS liquid iron table ``core_liquid_table``, with the
    secular c_p ``core_cp_override`` (840 J/kg/K by default, ``'table'`` for the table value
    at the CMB) and the CMB temperature grid step ``core_t_cmb_step`` [K] (10 by default).
    The Gaussian profile keys are then unused; ``m_core`` must equal the mass of the arrays
    to 1e-10 and their last radius the mesh CMB to ``max(1 m, 1e-9 r_cmb)``.

    When both ``m_core`` and ``p_cen`` are provided (and ``fit_profile`` is
    not ``False``), ``rho_cen`` and ``length_scale`` are fitted to the
    structure constraints via :meth:`GaussianCoreProfiles.from_structure`.

    Raises
    ------
    ValueError
        From the underlying constructors on any invalid value, or here on
        an unknown melting-curve selector, an unrecognised key, a quadratic
        curve without its three coefficients, an alloy curve with an invalid mass
        fraction, a mass fraction, partition or expansivity key off its default with another
        curve, ``light_element_fraction`` or ``depression`` off 0 with an alloy curve, a
        ``fit_profile`` that is not a boolean, one of ``m_core`` and ``p_cen`` given alone, or
        ``fit_profile = True`` without either.
    """
    params = {**_FACTORY_DEFAULTS, **params}
    curve_kind = _check_budget_params(params)
    params.pop('melting_curve', None)
    cfg = {k: params.pop(k, None) for k in ('m_core', 'p_cen', 'fit_profile')}
    m_core = cfg['m_core'] if m_core is None else m_core
    p_cen = cfg['p_cen'] if p_cen is None else p_cen
    fit_profile = cfg['fit_profile']
    given = (m_core is not None) + (p_cen is not None)
    fit = given == 2 if fit_profile is None else bool(fit_profile)
    tabulated = params.get('profile_source') == 'paleos'
    if tabulated:
        given, fit = 2, False  # the profile comes from the file; m_core only checks it
    if given == 1:
        raise ValueError('m_core and p_cen go together: give both or neither')
    if fit and given == 0:
        raise ValueError('fit_profile = true needs both m_core and p_cen')

    profile_kwargs = {k: params[k] for k in _PROFILE_KEYS if k in params}
    profile_kwargs['r_cmb'] = r_cmb
    profile_kwargs.setdefault('p_cmb', p_cmb_fallback)

    if tabulated:
        profiles = _tabulated_profiles(params, r_cmb, p_cmb_fallback, m_core)
    elif fit:
        profiles = GaussianCoreProfiles.from_structure(
            m_core=m_core,
            p_cen=p_cen,
            **{k: v for k, v in profile_kwargs.items() if k not in ('rho_cen', 'length_scale')},
        )
    else:
        profiles = GaussianCoreProfiles(**profile_kwargs)

    if curve_kind == 'alloy':
        w = {k[2:]: params[k] for k in _CURVE_KEYS['alloy'] if params.get(k) is not None}
        curve = AlloyLiquidus(w)
    else:
        curve_kwargs = {k: params[k] for k in _CURVE_KEYS[curve_kind] if k in params}
        curve_class = {'iron': IronMeltingCurve, 'quadratic': QuadraticMeltingCurve}[curve_kind]
        curve = curve_class(**curve_kwargs)

    budget_kwargs = {k: params[k] for k in _BUDGET_KEYS if k in params}
    if curve_kind == 'alloy':
        for k, (kwarg, el, _) in _ALLOY_BUDGET_KEYS.items():
            if params.get(k) is not None:
                budget_kwargs.setdefault(kwarg, {})[el] = params[k]
    layer = {v: params[k] for k, v in _LAYER_KEYS.items() if params.get(k) is not None}
    if layer:
        budget_kwargs['layer'] = layer
    return CoreEnergyBudget(profiles, curve, **budget_kwargs)


class CoreModule:
    """Stateful core evolving under an externally supplied CMB heat flow.

    The core is one temperature, so a stratified budget, whose shell is state, is refused;
    the solver evolves it.

    Parameters
    ----------
    budget : CoreEnergyBudget
        The energy budget that supplies the cooling rate.
    t_cmb : float
        Initial CMB temperature [K], positive.
    entropy : CoreEntropyBudget, optional
        When given, diagnostics include the entropy margin and field
        strength alongside the energy-side quantities.
    q_radio : float
        Internal source power [W] passed to every cooling-rate call.
    n_substeps : int
        Fixed classical Runge-Kutta sub-steps per :meth:`step` call;
        positive. The trajectory arrays carry ``n_substeps + 1`` samples.
    """

    def __init__(
        self,
        budget: CoreEnergyBudget,
        *,
        t_cmb: float,
        entropy: CoreEntropyBudget | None = None,
        q_radio: float = 0.0,
        n_substeps: int = 32,
    ) -> None:
        if not float(t_cmb) > 0.0:
            raise ValueError(f't_cmb must be positive, got {t_cmb}')
        if int(n_substeps) < 1:
            raise ValueError(f'n_substeps must be at least 1, got {n_substeps}')
        if budget.stratification:
            raise ValueError(
                'CoreModule holds one core temperature; a stratified core needs the solver'
            )
        if budget.tabulated:
            budget.profiles.check_t_cmb(t_cmb)
        self.budget = budget
        if budget.fronts is not None:
            self.unresolved_heat = 0.0
            self.plateau_loss = 0.0
        self.entropy = entropy
        self.t_cmb = float(t_cmb)
        self.q_radio = float(q_radio)
        self.n_substeps = int(n_substeps)
        self.last_times: jnp.ndarray | None = None
        self.last_t_cmb: jnp.ndarray | None = None
        self.last_q_cmb: jnp.ndarray | None = None
        # The rate compiled once per budget form (RK4 calls it hundreds of times per step);
        # q_radio is an argument, so a later change of the attribute reaches it.
        self._rhs = self.budget.rate

    def step(self, q_cmb: float, dt: float, q_cmb_end: float | None = None) -> float:
        """Advance ``T_cmb`` over ``dt`` seconds of heat flow ``q_cmb`` [W].

        The heat flow ramps linearly from ``q_cmb`` to ``q_cmb_end`` (equal
        to ``q_cmb`` when omitted) across the interval, and the state
        advances with ``n_substeps`` classical RK4 sub-steps. For retained
        solid each sub-step instead inverts the integrated heat balance.
        The signed heat [J] lost to temperature rounding carries over to the
        next step as ``unresolved_heat``. The sub-step
        trajectory is stored on ``last_times`` / ``last_t_cmb`` /
        ``last_q_cmb`` so the caller can see through the coupling interval
        instead of only its endpoints. Returns the new ``T_cmb`` [K].

        Raises
        ------
        ValueError
            If ``dt`` is not positive, or, for a tabulated profile, a sub-step ends outside its
            isentropes (the state is then unchanged; a Runge-Kutta stage between two sub-step
            ends is not checked and reads the edge of the table).
        """
        if not float(dt) > 0.0:
            raise ValueError(f'dt must be positive, got {dt}')
        q_end = float(q_cmb) if q_cmb_end is None else float(q_cmb_end)
        h = float(dt) / self.n_substeps

        def q_at(t: float) -> float:
            return float(q_cmb) + (q_end - float(q_cmb)) * (t / float(dt))

        def rhs(t: float, temp):
            return self._rhs(temp, q_at(t), self.q_radio)

        if self.budget.fronts is not None:
            return self._retained_step(q_at, h)
        times = [0.0]
        temps = [self.t_cmb]
        temp = jnp.asarray(self.t_cmb)
        t = 0.0
        for _ in range(self.n_substeps):
            k1 = rhs(t, temp)
            k2 = rhs(t + h / 2.0, temp + h / 2.0 * k1)
            k3 = rhs(t + h / 2.0, temp + h / 2.0 * k2)
            k4 = rhs(t + h, temp + h * k3)
            temp = temp + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            t += h
            times.append(t)
            temps.append(float(temp))
        if self.budget.tabulated:
            self.budget.profiles.check_t_cmb(temps)
        self.last_times = jnp.asarray(times)
        self.last_t_cmb = jnp.asarray(temps)
        self.last_q_cmb = jnp.asarray([q_at(x) for x in times])
        self.t_cmb = float(temp)
        return self.t_cmb

    def _retained_step(self, q_at, h):
        """Invert the heat balance across changes in the number of fronts."""
        from scipy.optimize import brentq

        b = self.budget
        times = _np.arange(self.n_substeps + 1) * h
        power = _np.array([q_at(t) for t in times])
        sec = float(b.secular_capacity())
        temps = [self.t_cmb]
        carry = self.unresolved_heat
        loss = self.plateau_loss
        for q in (power[:-1] + power[1:]) / 2:
            target = (self.q_radio - q) * h + carry
            start = temps[-1]

            if not _np.isfinite(target):
                raise ValueError('retained freezing needs a finite heat increment')
            if b.fractionating and b.fronts.jump_temp is not None:
                temp, loss, carry = b.fronts.invert(start, target - loss, sec)
                if not temp > 0:
                    raise ValueError('core temperature must remain positive')
                temps.append(temp)
                continue

            def residual(delta):
                return b.heat_change(start, delta) - target

            lo, hi = sorted((0.0, _np.nextafter(target / sec, target)))
            if b.fractionating and target:
                # Downward mixing can absorb heat, so the secular estimate need not bracket.
                while residual(lo) > 0 or residual(hi) < 0:
                    lo, hi = 2 * lo, 2 * hi
            delta = brentq(residual, lo, hi, xtol=_np.finfo(float).tiny) if target else 0.0
            temps.append(start + delta)
            if not temps[-1] > 0:
                raise ValueError('core temperature must remain positive')
            # Near a stationary contact a finite heat loss can round to zero kelvin.
            carry = -residual(temps[-1] - start)
        refuse_unmodelled_regime(b, temps)
        self.unresolved_heat = carry
        self.plateau_loss = loss
        self.last_times = jnp.asarray(times)
        self.last_t_cmb = jnp.asarray(temps)
        self.last_q_cmb = jnp.asarray(power)
        self.t_cmb = temps[-1]
        return self.t_cmb

    def solid_mass(self) -> float:
        """Mass of all solid [kg], including partial progress on a plateau."""
        b = self.budget
        mass = float(b.solid_mass(self.t_cmb))
        if b.fronts is None or not self.plateau_loss:
            return mass
        f = b.fronts
        i = int(f.jump_index(self.t_cmb))
        fraction = self.plateau_loss / (f.jump_heat[i] - f.jump_heat[i - 1])
        return float(mass + fraction * (f.jump_mass[i] - f.jump_mass[i - 1]))

    def diagnostics(self, q_cmb: float | None = None) -> dict:
        """Current core state as plain floats.

        Always contains ``t_cmb``, ``t_cen``, ``r_icb``,
        ``nucleation_factor``, ``effective_capacity``, and the phase flags
        ``inner_core_present`` / ``fully_frozen``; a tabulated profile adds
        ``core_eos_outside_calibration``, the mass fraction outside the calibration window of
        the Luo et al. (2024) liquid. An alloy core adds ``core_w_<el>_oc``, the outer-core mass
        fraction of each light element, and ``core_past_eutectic``, whether that composition is
        past the eutectic at any pressure of the liquid, from the boundary (the centre before
        onset) to the CMB (:meth:`CoreEnergyBudget.liquid_eutectic_excess`). With an entropy
        budget attached and ``q_cmb`` given, adds ``entropy_margin``, ``dynamo_active``, and
        ``b_rms_core``.
        """
        b = self.budget
        t = self.t_cmb
        radius = float(b.r_icb(t))
        out = {
            't_cmb': t,
            't_cen': float(b.profiles.t_cen(t)),
            'r_icb': radius,
            'nucleation_factor': float(b.nucleation_factor(t)),
            'effective_capacity': float(b.effective_capacity(t)),
            'inner_core_present': bool(radius > 0.0),
            'fully_frozen': bool(~b._liquid_remains(t)),
            'regime': int(crystallization_regime(b, t)),
        }
        if b.fronts is not None:
            unknown = not b.fractionating and bool(
                b.c_light or getattr(b.melting_curve, 'light_element_fraction', 0)
            )
            out['core_missing_terminal_data'] = unknown or any(el in INERT for el in b.enriched)
            out['core_congruent_solute'] = unknown or bool(
                b.enriched and (self.plateau_loss or t < b.fronts.jump_temp[-1])
            )
            total = float(b.profiles.enclosed_mass(b.profiles.r_cmb))
            solid = self.solid_mass()
            if (
                self.plateau_loss
                and t == b.t_freeze
                and self.plateau_loss == b.fronts.jump_heat[1]
            ):
                radius = float(b.profiles.r_cmb)
                out.update(
                    r_icb=radius,
                    fully_frozen=True,
                    inner_core_present=True,
                    regime=REGIME_FULLY_FROZEN,
                )
            outside = solid - float(b.profiles.enclosed_mass(radius))
            out['M_solid_outside_ic_kg'] = outside if outside > 1e-10 * total else 0.0
            out['core_mixed_across_band'] = getattr(b.fronts, 'band', False)
            out['core_mixed_under_lid'] = getattr(b.fronts, 'lid', False)
            out['core_local_freezing'] = bool(b.enriched and t <= b.fronts.isolation)
            out['core_density_outside_calibration'] = getattr(b.fronts, 'dense', False)
            out['core_eutectic_extrapolated'] = getattr(b.fronts, 'outside', False)
        if b.tabulated:
            out['core_eos_outside_calibration'] = b.profiles.outside_calibration_fraction(t)
        if b.fractionating and b.enriched:
            c = (
                b.composition(solid)
                if t > b.fronts.isolation
                else dict.fromkeys(ELEMENTS, _np.nan)
            )
            out.update({f'core_w_{el}_oc': float(c[el]) for el in ELEMENTS})
            out['core_past_eutectic'] = b.fronts.projected
        elif isinstance(b.melting_curve, AlloyLiquidus):
            c = {
                el: float(v)
                for el, v in b.composition(b.profiles.enclosed_mass(radius)).items()
            }
            out.update({f'core_w_{el}_oc': c[el] for el in ELEMENTS})
            out['core_past_eutectic'] = bool(float(b.liquid_eutectic_excess(t)) > 0.0)
        if self.entropy is not None and q_cmb is not None and b.fronts is None:
            margin = float(self.entropy.entropy_margin(t, q_cmb, self.q_radio))
            out['entropy_margin'] = margin
            out['dynamo_active'] = bool(margin > 0.0)
            out['b_rms_core'] = float(self.entropy.b_rms_core(t, q_cmb))
        return out

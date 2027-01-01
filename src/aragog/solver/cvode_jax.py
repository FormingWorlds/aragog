"""CVODE solver with JAX RHS and analytic Jacobian (option Z).

Combines the existing JAX physics RHS (``aragog.jax.solver.dSdt``)
with SUNDIALS CVODE via sundials4py. JAX derives the Jacobian from
the RHS instead of CVODE's default finite-difference approximation:
from a few products where a rate depends on few states and on the
shared numbers of the lid stress law (``_local_support``,
``_lid_products``), else from ``jax.jacrev``.

Benefits over pure scipy/CVODE (numpy RHS):
- JIT-compiled RHS via XLA: 2-5x faster per RHS call typically
- Analytic Jacobian: no FD truncation noise → better Newton
  convergence at phase boundaries (the underlying mechanism for
  the marginal-stability bifurcation)
- Single source of truth for physics (JAX), no risk of numpy/JAX
  divergence

Supported ``core_bc_mode`` values:
- ``quasi_steady``: state vector is N entropy values; RHS is
  ``jax.solver.dSdt``.
- ``energy_balance``: state vector is N+1 (entropy + dSdr_cmb);
  RHS is ``jax.solver.dSdt_energy_balance``. This is the
  production PROTEUS path.
- ``core_module``: state vector is N+2 (entropy + dSdr_cmb +
  T_core) plus the shell temperatures of a stratified core; RHS
  is ``jax.solver.dSdt_core_module``, closed by the core evolution
  budget passed as ``core_module_budget``.

Unsupported (factory raises ``UnsupportedCoreBCError`` and the calling
solver falls back to numpy RHS + FD Jacobian after logging a warning):
- ``bower2018``: extended state with absolute T_core. No JAX
  closure for the core thermal balance has been implemented.
- ``gradient``: extended state with both boundary entropies. No
  JAX implementation.

Status: PROTOTYPE for the supported modes; fallback for the rest.
"""

from __future__ import annotations

import functools
import logging
import sys
from typing import Any, Callable

import numpy as np
from scipy.constants import Julian_year

from aragog.config.boundary import CORE_BC_MODES
from aragog.config.phases import LID_SHARED

logger = logging.getLogger('fwl.' + __name__)

# Fixed lengths avoid retracing. With a lid, padded states run serially.
C: int = 512
C_LID: int = 64

# The core_bc modes with a JAX RHS, each with its count of state entries after the entropies.
_JAX_N_EXTRA = {'quasi_steady': 0, 'energy_balance': 1, 'core_module': 2}

# Module-level counters for JIT tracing events.
_TRACE_COUNTERS = {'rhs': 0, 'jac': 0, 'dense_jac': 0, 'powers': 0}

# Largest miss of the check, as a fraction of the largest entry of the row. Above the round-off
# of the products, except where the temperature tables are flat in entropy.
JAC_CHECK_TOL: float = 3e-6
# Smallest limit, also for a row of zeros. Over 4000 yr it adds 1.3e-19 to the Newton matrix.
JAC_CHECK_FLOOR_PER_SECOND: float = 1e-30


class UnsupportedCoreBCError(ValueError):
    """A config ``core_bc_mode`` with no JAX RHS (bower2018, gradient); solve() uses NumPy."""


class _ByValue:
    """A pytree held as a static program argument: its leaves are compile-time constants, and
    two holders are equal when their treedefs and the bytes of their leaves are equal.

    The leaves are read-only host copies, so a later in-place change of the source cannot reach
    a compiled program. The hash is taken once; equality is identity first.
    """

    __slots__ = ('tree', '_leaves', '_treedef', '_hash')

    def __init__(self, tree) -> None:
        import jax

        leaves, treedef = jax.tree.flatten(tree)
        held = []
        for x in leaves:
            a = np.array(x)
            a.flags.writeable = False
            held.append(a)
        for name, value in (
            ('tree', jax.tree.unflatten(treedef, held)),
            ('_leaves', tuple(held)),
            ('_treedef', treedef),
            (
                '_hash',
                hash((treedef, tuple((a.tobytes(), a.dtype.str, a.shape) for a in held))),
            ),
        ):
            object.__setattr__(self, name, value)

    def __setattr__(self, name, value) -> None:
        raise AttributeError('a _ByValue cannot change after it is built')

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other) -> bool:
        if self is other:
            return True
        if not isinstance(other, _ByValue) or self._hash != other._hash:
            return False
        return self._treedef == other._treedef and all(
            a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
            for a, b in zip(self._leaves, other._leaves, strict=True)
        )


# One static argument tuple per value, so a program's jit cache matches builds by identity.
_HELD: dict = {}

# Core budget leaves held as program constants, by attribute path: the config constants. The
# profile fit (rho_cen, length_scale, d_scale) and the CMB follow the structure and stay traced.
_BUDGET_CONSTANTS = frozenset(
    {
        ('alpha_c',),
        ('c_light',),
        ('ds_fusion',),
        ('icn_width',),
        ('latent_heat',),
        ('melting_curve', 'depression'),
        ('melting_curve', 'light_element_fraction'),
        ('melting_curve', 't_m0'),
        ('melting_curve', 't_m1'),
        ('melting_curve', 't_m2'),
        ('profiles', 'alpha'),
        ('profiles', 'c_p'),
        ('outer_floor',),
    }
)


@functools.cache
def _budget_constants() -> frozenset:
    """``_BUDGET_CONSTANTS`` and the partition and expansivity leaf of each alloy element."""
    from aragog.core.alloy import ELEMENTS  # here: importing the solver loads no core module

    return _BUDGET_CONSTANTS | {(f'{k}_{el}',) for k in ('D', 'beta') for el in ELEMENTS}


def _is_constant(path) -> bool:
    """Whether the leaf at ``path`` of ``(data, phase_params, eos, budget)`` is held as a
    program constant: every phase parameter and EOS table value, and the budget config
    constants."""
    part = path[0].idx
    if part == 3:
        return tuple(getattr(k, 'name', None) for k in path[1:]) in _budget_constants()
    return part in (1, 2)


# At most this many input forms keep compiled CVODE programs; a new form beyond it clears them.
MAX_FORMS = 8
_FORMS: set = set()


def clear_jit_cache() -> None:
    """Drop the compiled programs of the CVODE path and of the separation law, the record of their
    input forms, the interned static arguments and the trace counters."""
    _clear_cvode_programs()
    phase = sys.modules.get('aragog.jax.phase')  # not imported: nothing to drop
    for program in phase.SEPARATION_PROGRAMS if phase else ():
        program.clear_cache()


def _clear_cvode_programs() -> None:
    """:func:`clear_jit_cache` without the programs of the separation law."""
    if _programs.cache_info().currsize:
        for program in _programs():
            program.clear_cache()
    _FORMS.clear()
    _HELD.clear()
    for key in _TRACE_COUNTERS:
        _TRACE_COUNTERS[key] = 0


def _bound_forms(core_bc_mode, use_radio, data, consts) -> None:
    """Record the input form of a factory build; a new form beyond ``MAX_FORMS`` first clears the
    compiled programs.

    Notes
    -----
    The bound covers the 5 CVODE programs of ``_programs``, by the count of input forms. It counts
    builds: a factory built before a clear and called again compiles once more, and its static
    arguments then match those of a later equal build by value, not identity. Outside the bound:

    - the programs of ``aragog.jax.phase.SEPARATION_PROGRAMS``: 1 of each per shape of the mesh
      and of the tables and per value of the static fields of the 3 inputs, such as
      the EOS grid axes, the solid rheology and ``matprop_smooth_width``;
    - the budget programs of ``aragog.core.budget``: their batch calls are padded to a power-of-2
      length, so they compile once per length class and budget form; a tabulated core whose grid
      length follows ``r_cmb`` is a new budget form, so it compiles them again at each structure
      update;
    - the executables JAX keeps for eager array operations, 1 per operation and input shape, so a
      new mesh size adds some.

    A tabulated core with the default ``t_cmb_range`` sizes its CMB temperature grid from the
    core pressures, so a structure update that changes its length is also a new form of the RHS
    and Jacobian.
    """
    import jax

    leaves, treedef = jax.tree_util.tree_flatten((data, consts))
    form = (
        core_bc_mode,
        use_radio,
        treedef,
        tuple(
            x if isinstance(x, _ByValue) else (np.shape(x), getattr(x, 'dtype', type(x)))
            for x in leaves
        ),
    )
    if form in _FORMS:
        return
    if len(_FORMS) >= MAX_FORMS:
        logger.debug('JAX CVODE programs: %d input forms held, clearing them', len(_FORMS))
        _clear_cvode_programs()
    _FORMS.add(form)


def _args_from_data(
    data, phase_params: Any, eos_jax: Any, use_radio: bool, budget: Any = None
) -> tuple:
    """Build the physical RHS argument tuple from the program arguments ``data``, the phase
    parameters and the EOS; for core_module it ends with the budget and the data entries after
    the state offset."""
    from aragog.jax import solver as js

    mesh_arrays, boundary_params, heating_jax, radio_arrays = data[:4]
    H_radio_fn = (
        functools.partial(js.compute_radio_heating, radio_arrays=radio_arrays)
        if use_radio
        else js._no_radio
    )
    args = (eos_jax, phase_params, mesh_arrays, boundary_params, heating_jax, H_radio_fn)
    return args if budget is None else args + (budget, *data[8:])


def _eval_core(core_bc_mode, use_radio, t_nd, y_nd, data, consts, *lid_shift):
    """Nondimensional RHS of the state ``y_nd`` at time ``t_nd``; ``consts`` holds the phase
    parameters, the EOS and the core_module budget (None in the other modes). With
    ``lid_shift`` (core_module, lid stress law) the rates take the numbers of ``LID_SHARED`` and
    the crust weights of the sub-grid lid, without the one of the top interior face, as held
    values plus these 2 shifts. The second result is then the vector of the numbers, not held."""
    from aragog.jax import solver as js

    rhs = {
        'quasi_steady': js.dSdt,
        'energy_balance': js.dSdt_energy_balance,
        'core_module': js.dSdt_core_module,
    }[core_bc_mode]
    phase_params, eos_jax, budget = consts
    state_scale_jax, rhs_scale_jax, t_ref_jax, offset_jax = data[4:8]
    args_tuple = _args_from_data(data, phase_params, eos_jax, use_radio, budget)
    t_phys, y_phys = t_nd * t_ref_jax, y_nd * state_scale_jax + offset_jax
    if not lid_shift:
        return rhs(t_phys, y_phys, args_tuple) * rhs_scale_jax
    parts = js._dSdt_core_module_parts(t_phys, y_phys, args_tuple, *lid_shift)
    return parts.rate * rhs_scale_jax, parts.lid_shared


def _inputs(held, layout, leaves):
    """``(data, phase_params, eos, budget)`` with the constant leaves from the static holder
    ``held`` and the other leaves flat; ``layout`` is its treedef and its mask of constant
    leaves."""
    import jax

    treedef, mask = layout
    const, traced = iter(jax.tree.map(jax.numpy.asarray, held.tree)), iter(leaves)
    return jax.tree.unflatten(treedef, [next(const if m else traced) for m in mask])


def _flat_core(core_bc_mode, use_radio, held, layout, t_nd, y_nd, leaves):
    """``_eval_core`` with the arguments of ``_inputs``."""
    data, *consts = _inputs(held, layout, leaves)
    return _eval_core(core_bc_mode, use_radio, t_nd, y_nd, data, consts)


def _rhs_program(core_bc_mode, use_radio, held, layout, t_nd, y_nd, *leaves):
    _TRACE_COUNTERS['rhs'] += 1
    return _flat_core(core_bc_mode, use_radio, held, layout, t_nd, y_nd, leaves)


def _dense_jac_program(core_bc_mode, use_radio, held, layout, t_nd, y_nd, *leaves):
    _TRACE_COUNTERS['dense_jac'] += 1
    return _flat_core(core_bc_mode, use_radio, held, layout, t_nd, y_nd, leaves)


def _lid_stress(phase_params) -> bool:
    """Whether the solid rheology is on with its lid stress law."""
    rheology = getattr(phase_params, 'rheology', None)
    return getattr(rheology, 'enabled', False) and rheology.stress_closure_mode == 'lid'


def _is_local(n_cells, lid_params, shell, phase_params, core_bc_mode) -> bool:
    """Whether each rate depends only on the states of ``_local_support`` and, in core_module
    with a rheological lid base, on the numbers of ``LID_SHARED`` and the crust weights of the
    sub-grid lid. A sub-grid lid without that stress law, the shell of a stratified core and the
    other forms of the law couple many cells."""
    known = lid_params is None
    if _lid_stress(phase_params):
        base = phase_params.rheology.lid_base_mode
        known = core_bc_mode == 'core_module' and base == 'rheological'
    return n_cells >= 3 and shell is None and known


def _reach(phase_params) -> int:
    """How many cells below and above its own the rate of a cell reads: 1, or 2 with the lid
    stress law, whose mask at a face takes the temperature slope between the 2 faces beside it."""
    return 2 if _lid_stress(phase_params) else 1


def _local_support(core_bc_mode, size, reach=1, lid_stress=False, lid=False):
    """The Jacobian entries that can differ from 0, and groups of states that share no rate.

    A cell exchanges heat through its 2 faces, so its rate depends on itself and on ``reach``
    cells on each side. Number cells from the base. The basal rates, those of cell 0 and of the
    core states, use cells 0 to ``reach`` and the core states, so the CMB slope can share a group
    with cell ``reach + 1``. In core_module they can also depend on the top cell via the critical
    Rayleigh number. Give that cell and the core temperature separate groups. With the lid stress
    law the mask of the second face takes the CMB slope, so the rate of cell 1 depends on it, and
    the slope shares the group of cell ``reach + 2``. The 2 states of the sub-grid lid act on the
    top cell and on each other, and the thickness also on the cell below it; both lid rates read
    the 3 top cells. The 2 states share the groups of the cells that these rates do not read.

    Parameters
    ----------
    core_bc_mode : str
        A mode of ``_JAX_N_EXTRA``.
    size : int
        Number of states, at least 3 cells and the extra states of the mode.
    reach : int
        1 or 2, from :func:`_reach`.
    lid_stress : bool
        The lid stress law in core_module, with ``reach`` 2.
    lid : bool
        The sub-grid lid, whose thickness and energy are the last 2 states (with ``lid_stress``).

    Returns
    -------
    rows, columns : ndarray of int
        Rate and state of each entry.
    group : ndarray of int, shape (size,)
        Group of each state. No rate depends on 2 states of a group, so 1 forward product gives
        all their columns (Gebremedhin et al. 2008, doi:10.1007/978-3-540-68942-3_29, sect. 3).
    """
    n = size - _JAX_N_EXTRA[core_bc_mode] - 2 * lid
    core = list(range(n, n + _JAX_N_EXTRA[core_bc_mode]))
    top = [n - 1] if core_bc_mode == 'core_module' else []
    row, column = np.indices((size, size))
    depends = (abs(row - column) <= reach) & (row < n) & (column < n)
    depends[np.ix_([0, *core], [*range(reach + 1), *top, *core])] = True
    width = 2 * reach + 1
    group = np.arange(size) % width
    group[top] = width
    group[core] = [reach + 1, width + 1][: len(core)]
    if lid_stress:
        depends[1, n] = True
        group[n] = reach + 2
    if lid:
        delta, energy = size - 2, size - 1
        depends[np.ix_([n - 1, delta, energy], [n - 3, n - 2, n - 1, delta, energy])] = True
        depends[n - 2, delta] = True
        group[[delta, energy]] = (n - 1) % width, (n - 5) % width
    assert all(depends[:, group == k].sum(axis=1).max() <= 1 for k in set(group))
    return *np.nonzero(depends), group


def _lid_products(rates, y, seeds, crust=None):
    """The 2 terms of the Jacobian of rates f(y, z(y), c(y)) with the numbers z of ``LID_SHARED``
    and the weights c of the crust with a sub-grid lid.

    Parameters
    ----------
    rates : Callable
        ``(f, z) = rates(y, z_shift, c_shift)``, with f at the held numbers plus ``z_shift`` and
        the held weights plus ``c_shift``.
    y : Array, shape (size,)
        Nondimensional state.
    seeds : Array, shape (groups, size)
        Directions for the derivative by y at held z and c.
    crust : Callable or None
        The held weights ``c(y)`` of the faces 2 to n - 2 of n cells; None without a sub-grid lid.

    Returns
    -------
    products : Array, shape (groups, size)
        ``df/dy`` along each seed, from 1 forward product each.
    coupling : Array, shape (size, size)
        ``df/dz @ dz/dy + df/dc @ dc/dy``: 1 forward and 1 reverse product per number, and 2
        forward products for all weights, since a weight acts only on the 2 cells of its face.
    """
    import jax
    import jax.numpy as jnp

    dc_dy = jnp.zeros((0, y.size)) if crust is None else jax.jacfwd(crust)(y)
    still, z_shift, c_shift = (jnp.zeros(n) for n in (y.size, len(LID_SHARED), len(dc_dy)))
    dz_dy = jax.jacrev(lambda y: rates(y, z_shift, c_shift)[1])(y)
    _, forward = jax.linearize(lambda *x: rates(*x)[0], y, z_shift, c_shift)
    products = jax.vmap(forward, (0, None, None))(seeds, z_shift, c_shift)
    df_dz = jax.vmap(forward, (None, 0, None), 1)(still, jnp.eye(z_shift.size), c_shift)
    coupling = df_dz @ dz_dy
    if len(dc_dy):
        face = np.arange(2, 2 + len(dc_dy))
        every_second = np.eye(2)[:, face % 2]
        df_dc = jax.vmap(forward, (None, None, 0))(still, z_shift, every_second)
        for cell in (face - 1, face):  # below and above the face
            coupling = coupling.at[cell].add(df_dc[face % 2, cell][:, None] * dc_dy)
    return products, coupling


def _jac_program(core_bc_mode, use_radio, held, layout, floor, t_nd, y_nd, probe, *leaves):
    """Jacobian of the rates that ``_is_local`` accepts, with a check along the vector ``probe``.

    Returns
    -------
    jac : Array, shape (size, size)
        The nondimensional Jacobian from 1 forward product per group of ``_local_support``, and
        with the lid stress law the coupling of :func:`_lid_products`.
    miss, limit : Array, shape (size,)
        Per rate ``|jac @ probe - D_probe f|``, with the derivative of the full rates, and the
        value that it must not exceed.
    """
    import jax
    import jax.numpy as jnp

    from aragog.surface_lid import crust_weights

    _TRACE_COUNTERS['jac'] += 1
    data, *consts = _inputs(held, layout, leaves)
    lid_stress = _lid_stress(consts[0])
    lid = data[1].lid if lid_stress else None

    def rates(y, *lid_shift):
        return _eval_core(core_bc_mode, use_radio, t_nd, y, data, consts, *lid_shift)

    def product(vector):
        return jax.jvp(rates, (y_nd,), (vector,))[1]

    def crust(y):
        """Weights of the crust that ``_lid_apply`` holds, from the nondimensional state."""
        entropy = (y * data[4] + data[7])[: lid.S_sol_cells.size]
        return crust_weights(entropy - lid.S_sol_cells, jnp)[:-1]

    rows, columns, group = _local_support(
        core_bc_mode, y_nd.size, _reach(consts[0]), lid_stress, lid is not None
    )
    seeds = (group == np.arange(group.max() + 1)[:, None]).astype(float)
    if lid_stress:
        products, coupling = _lid_products(rates, y_nd, seeds, None if lid is None else crust)
        along_probe = product(probe)
    else:
        products = jax.vmap(product)(jnp.vstack([seeds, probe]))
        along_probe = products[-1]
    jac = jnp.zeros((y_nd.size, y_nd.size))
    jac = jac.at[rows, columns].set(products[group[columns], rows])
    if lid_stress:
        jac = jac + coupling
    largest = jnp.abs(jac).max(axis=1)
    limit = jnp.maximum(JAC_CHECK_TOL * largest, floor)
    return jac, jnp.abs(jac @ probe - along_probe), limit


def _jacobian_probe(rng, size):
    """Draw a dimensionless direction with entries at least 1/size apart.

    Use the middle half of each equal interval of [-1, 1]. In the interval centred on
    zero, use either edge of that half so every entry has magnitude at least 0.5/size.
    """
    probe = 2 * np.arange(size) + 1 - size + rng.uniform(-0.5, 0.5, size)
    if size % 2:
        probe[size // 2] = np.copysign(0.5, probe[size // 2])
    rng.shuffle(probe)
    return probe / size


def _jacobian_form(run, local_jit, dense_jit, size, info):
    """``jacobian(t, y)`` of a factory: the local form while its check holds, else the dense one.

    A finite discrepancy above the limit selects the dense form for this and all later calls
    of this factory. A non-finite input or discrepancy selects it for this call alone.
    """
    rng = np.random.default_rng(0)

    def jacobian(t, y):
        if info['local_jac'] and np.isfinite(t) and np.isfinite(y).all():
            probe = _jacobian_probe(rng, size)
            jac, miss, limit = map(np.asarray, run('jac', local_jit, t, y, probe))
            finite = np.isfinite(miss).all() and np.isfinite(limit).all()
            if finite and (miss <= limit).all():
                return jac
            if finite:
                info['local_jac'] = False
                row = int(np.argmax(miss - limit))
                logger.warning(
                    'JAX Jacobian: check failed for rate %d of %d (%.1e, limit %.1e). '
                    'Check for a distant state or a number missing from LID_SHARED. '
                    'This factory will use the dense Jacobian.',
                    row, size, miss[row], limit[row],
                )  # fmt: skip
        return run('dense_jac', dense_jit, t, y)

    return jacobian


def _over_states(node, t_chunk, Y_chunk, lid):
    """``node(t, y)`` at each state of a chunk, the columns of ``Y_chunk``.

    With the lid the states run one after the other. Under ``vmap`` the ``lax.cond`` of the lid
    is a selection, so both sides run and each state gets its own copy of the EOS tables, and
    the sums over the lid profile of all states are in memory at once.
    """
    import jax

    if lid:
        return jax.lax.map(lambda state: node(*state), (t_chunk, Y_chunk.T))
    return jax.vmap(node, in_axes=(0, 1))(t_chunk, Y_chunk)


def _in_chunks(program, size, t, Y):
    """Evaluate nonempty batches, repeat the last state for padding and trim the result.

    Convert each result on the host before dispatching the next chunk so a failed
    transfer raises at the chunk that produced it.
    """
    n = t.size
    pad = -n % size
    t = np.pad(t, (0, pad), mode='edge')
    Y = np.pad(Y, ((0, 0), (0, pad)), mode='edge')
    chunks = []
    for k in range(0, t.size, size):
        chunks.append(np.asarray(program(t[k : k + size], Y[:, k : k + size])))
    return np.concatenate(chunks)[:n]


def _powers_program(core_bc_mode, use_radio, t_chunk, Y_chunk, data, aux, consts):
    from aragog.jax import solver as js

    _TRACE_COUNTERS['powers'] += 1
    phase_params, eos_jax, budget = consts

    def _eval_node(t_phys, y_phys):
        args_tuple = _args_from_data(data, phase_params, eos_jax, use_radio, budget)
        return js.step_powers(t_phys, y_phys, args_tuple, core_bc_mode, aux, check_lid=True)

    boundary_params = data[1]
    return _over_states(_eval_node, t_chunk, Y_chunk, lid=boundary_params.lid is not None)


def _lid_weight_program(core_bc_mode, use_radio, t_chunk, Y_chunk, data, consts):
    from aragog.jax import solver as js

    phase_params, eos_jax, budget = consts

    def _eval_node(t_phys, y_phys):
        args_tuple = _args_from_data(data, phase_params, eos_jax, use_radio, budget)
        return js.lid_weight(t_phys, y_phys, args_tuple, core_bc_mode)

    return _over_states(_eval_node, t_chunk, Y_chunk, lid=True)


@functools.cache
def _programs():
    """The RHS, local Jacobian, dense Jacobian, step-power and lid-weight programs, with the
    core_bc mode and the radiogenic switch static. JAX compiles a program at its first call, so a
    run on the local Jacobian never compiles the reverse-mode dense one. The RHS and both
    Jacobians also take as static arguments the by-value holder of the constant leaves (the phase
    parameters, the EOS tables and the budget config constants) and the layout (treedef and mask),
    and every other leaf flat; the step-power and lid-weight programs take all inputs as traced
    arguments."""
    import jax

    return (
        jax.jit(_rhs_program, static_argnums=(0, 1, 2, 3)),
        jax.jit(_jac_program, static_argnums=(0, 1, 2, 3)),
        jax.jit(jax.jacrev(_dense_jac_program, argnums=5), static_argnums=(0, 1, 2, 3)),
        jax.jit(_powers_program, static_argnums=(0, 1)),
        jax.jit(_lid_weight_program, static_argnums=(0, 1)),
    )


def _strong(tree):
    """``tree`` with its Python and NumPy float leaves as strong float64 scalars and its weak JAX
    arrays as strong arrays, so that every build passes the same argument types."""
    import jax

    def leaf(x):
        if isinstance(x, jax.Array) and x.weak_type:
            return x.astype(x.dtype)
        return np.float64(x) if isinstance(x, (float, np.floating)) else x

    return jax.tree_util.tree_map(leaf, tree)


class LidFactoryMismatch(ValueError):
    """The JAX factory and the solver disagree on the sub-grid lid."""


def build_jax_rhs_and_jacobian(
    eos_jax,
    phase_params,
    mesh_arrays,
    boundary_params,
    heating_array,
    scales,
    core_bc_mode: str = 'quasi_steady',
    radio_isotope_params: tuple = (),
    core_module_budget=None,
    core_module_q_radio: float = 0.0,
    core_module_ra_crit_cmb: float | str | None = None,
    start_time: float | None = None,
    *,
    lid_params=None,
    core_module_surface_temperature: float | None = None,
):
    """Build CVODE-compatible RHS and Jacobian functions backed by JAX.

    Parameters
    ----------
    eos_jax : EntropyEOS_JAX
        JAX EOS tables.
    phase_params : PhaseParams
        Material parameters as a JAX pytree.
    mesh_arrays : MeshArrays
        Mesh geometry as a JAX pytree.
    boundary_params : BoundaryParams
        Boundary conditions as a JAX pytree.
    heating_array : ndarray, shape (n,)
        Internal heating per cell [W/kg]. Will be cast to a JAX array.
    scales : NonDimScales
        Single source of truth for the nondim scaling (state_scale,
        rhs_scale, t_ref). Constructed by EntropySolver via
        ``_build_nondim_scales``; the contract
        ``rhs_scale = t_ref / state_scale`` is enforced inside
        ``NonDimScales.__post_init__``. The factory validates the
        per-call shape against ``heating_array`` and ``core_bc_mode``.
    core_bc_mode : str, default 'quasi_steady'
        Which JAX RHS to wrap: 'quasi_steady' uses ``jax.solver.dSdt``
        (N-state), 'energy_balance' uses ``jax.solver.dSdt_energy_balance``
        (N+1 state with the dSdr_cmb closure equation), and
        'core_module' uses ``jax.solver.dSdt_core_module`` (N+2 state
        with dSdr_cmb and T_core; requires ``core_module_budget``).
    radio_isotope_params : tuple, default ()
        Optional 5-tuple ``(heat_prod, abundance, concentration,
        t0_years, half_life_years)`` of 1D arrays of one shape, one entry per
        radionuclide. When non-empty, the JAX RHS evaluates the
        radiogenic source at the live integrator time ``t_phys`` so
        the heating reflects in-step decay. Empty default disables
        radio heating.
    core_module_budget : CoreEnergyBudget, optional
        The core evolution budget whose ``dtcmb_dt`` closes the
        boundary for ``core_bc_mode='core_module'``; required in that
        mode, ignored otherwise. Its methods are pure JAX, so the
        Jacobian differentiates through it (the boundary solve carries
        a custom JVP).
    core_module_q_radio : float, default 0.0
        Constant core internal source power [W] for the core_module
        closure.
    core_module_ra_crit_cmb : float, 'phase' or None
        Critical Rayleigh number of the CMB boundary layer for the
        core_module flux (``aragog.core.cmb_boundary_layer_flux``),
        the solver's ``_core_module_ra_crit_cmb``; None selects Thiriet
        et al. (2019) eq. 16; 'phase' blends 450 and eq. 16 by the melt weight of the
        viscosity blend of the bottom cell (``1 - visc_solid_weight``); checked with
        ``aragog.core.check_ra_crit``.
    core_module_surface_temperature : float or None
        Surface temperature [K] of the shell contrast of eq. 16, the solver's
        ``cmb_shell_surface_temperature()``; None or NaN: the top cell's temperature.
    lid_params : aragog.jax.surface_lid.LidParams, optional
        The sub-grid lid of the solver (``EntropySolver.jax_lid_params()``). With it the state
        ends with the lid thickness and energy, and ``rhs_fn.lid`` and ``info['lid']`` are
        True; None, the default, builds the RHS without the lid. It decides the lid of the
        factory, also over a ``lid`` in ``boundary_params``.
    start_time : float, optional
        Time [yr] at which the radiogenic heating of each isotope of ``radio_isotope_params``
        must be finite (``aragog.parser.validate_radionuclide``); None skips the check.
        ``EntropySolver.solve`` passes no start time to the factory, and no caller in
        aragog or PROTEUS passes one.

    Returns
    -------
    rhs_fn : callable
        Aragog RHS signature ``rhs_fn(t_nd, y_nd, ydot_nd) -> int``.
        Carries ``step_powers(t_nodes, Y_nodes, aux) -> ndarray (n, 7)``
        for batched per-call energy power evaluation in physical units.
    jacfn : callable
        Aragog Jacobian signature
        ``jacfn(t_nd, y_nd, fy_nd, J, user_data=None) -> int``.
        Fills ``J`` in-place with the nondim Jacobian matrix.
    info : dict
        Diagnostic info dict (counters, JIT compile times) populated
        on first call.

    Raises
    ------
    RuntimeError
        When JAX or ``aragog.jax`` cannot be imported (a broken install: JAX is a core
        dependency), for a supported ``core_bc_mode``.
    TypeError
        For ``scales`` that is not a ``NonDimScales``.
    UnsupportedCoreBCError
        For a ``core_bc_mode`` of ``aragog.config.boundary.CORE_BC_MODES`` with no JAX RHS
        ('bower2018', 'gradient').
    ValueError
        For a missing ``core_module_budget``, a ``core_bc_mode`` outside ``CORE_BC_MODES``,
        inputs of the wrong size or shape, a type 5 setup that
        ``aragog.jax.solver.check_surface_temperature`` refuses, and radionuclide arrays
        that ``aragog.jax.solver.check_radio_arrays`` refuses.

    Notes
    -----
    The RHS and Jacobian programs compile once per input form: the mode, the radiogenic
    switch, the shape and dtype of each traced leaf, and the values of the compile-time
    constants. Those are every leaf of ``phase_params`` and of ``eos_jax``, the budget leaves
    named by ``_budget_constants``, and every static field of the inputs, which the treedef
    holds: the EOS pressure and entropy grid axes, the boundary condition types and
    ``param_utbl``, the mesh flag ``top_limited``, the static phase fields
    ``matprop_smooth_width`` and ``rheology``, and the non-array budget attributes. The mesh
    and boundary arrays and every other budget leaf are traced, so a structure update with new
    mesh, boundary and core profile values compiles nothing; a new EOS table value compiles
    once.
    """
    if core_bc_mode == 'core_module' and core_module_budget is None:
        raise ValueError(
            "core_bc_mode='core_module' requires core_module_budget "
            '(the CoreEnergyBudget the solver built from its config); '
            'got None.'
        )
    if core_bc_mode not in _JAX_N_EXTRA:
        err = UnsupportedCoreBCError if core_bc_mode in CORE_BC_MODES else ValueError
        raise err(
            f'core_bc_mode={core_bc_mode!r} is not supported by the JAX CVODE factory. '
            f'Supported modes: {tuple(_JAX_N_EXTRA)}. Set ``use_jax_jacobian = false`` for '
            'the NumPy RHS; with it true, the other config modes use the NumPy RHS after a '
            'warning.'
        )

    try:
        import jax
        import jax.numpy as jnp

        import aragog.jax.solver
    except ImportError as exc:
        raise RuntimeError(
            'The JAX CVODE factory cannot import JAX or aragog.jax, core dependencies of '
            f'fwl-aragog; reinstall fwl-aragog. Original error: {exc}'
        ) from exc

    aragog.jax.solver.check_surface_temperature(
        eos_jax, phase_params, mesh_arrays, boundary_params
    )

    # NonDimScales enforces the internal nondim contract
    # rhs_scale = t_ref / state_scale in __post_init__. The factory
    # validates only the per-call shape compatibility with
    # ``heating_array`` and ``core_bc_mode``.
    from aragog.jax.nondim import NonDimScales

    if not isinstance(scales, NonDimScales):
        raise TypeError(
            'scales must be an aragog.jax.nondim.NonDimScales instance; '
            f'got {type(scales).__name__}. Build NonDimScales('
            'state_scale=..., t_ref=...) and let it derive rhs_scale.'
        )
    heating_np = np.asarray(heating_array)
    n_extra = _JAX_N_EXTRA[core_bc_mode]
    shell = (
        getattr(core_module_budget, 'shell', None) if core_bc_mode == 'core_module' else None
    )
    n_extra += 0 if shell is None else shell.n_cells
    n_extra += 0 if lid_params is None else 2
    if getattr(boundary_params, 'lid', None) is not lid_params:
        import equinox as eqx

        boundary_params = eqx.tree_at(
            lambda b: b.lid, boundary_params, lid_params, is_leaf=lambda x: x is None
        )
    expected_size = heating_np.size + n_extra
    if scales.n != expected_size:
        msg = (
            f'state_scale length {scales.n} is incompatible '
            f'with core_bc_mode={core_bc_mode!r} and heating_array length '
            f'{heating_np.size}; expected {expected_size}.'
        )
        if lid_params is None and scales.n == expected_size + 2:
            raise LidFactoryMismatch(
                f'{msg} If the solver runs the sub-grid lid (2 more states), pass '
                'lid_params=solver.jax_lid_params() to build_jax_rhs_and_jacobian.'
            )
        if lid_params is not None and scales.n == expected_size - 2:
            raise LidFactoryMismatch(
                f'{msg} lid_params is given but the solver runs without the sub-grid lid; '
                'pass lid_params=None.'
            )
        raise ValueError(msg)

    state_scale_jax = jnp.asarray(scales.state_scale)
    rhs_scale_jax = jnp.asarray(scales.rhs_scale)
    t_ref_jax = jnp.asarray(float(scales.t_ref), dtype=jnp.float64)
    heating_jax = jnp.asarray(heating_array)

    radio_arrays = ()
    if radio_isotope_params:
        if len(radio_isotope_params) != 5:
            raise ValueError(
                'radio_isotope_params must be a 5-tuple '
                '(heat_prod, abundance, concentration, t0_years, '
                f'half_life_years); got length {len(radio_isotope_params)}'
            )
        try:
            shapes = [np.shape(a) for a in radio_isotope_params]
        except (ValueError, TypeError) as exc:
            raise ValueError(f'Radionuclide arrays: no 5 arrays of numbers ({exc})') from exc
        if len(set(shapes)) > 1:
            raise ValueError(
                f'All radio_isotope_params arrays must have identical shapes, got {shapes}'
            )
        checked = aragog.jax.solver.check_radio_arrays(
            *radio_isotope_params, start_time=start_time
        )
        radio_arrays = checked if checked[0].size > 0 else ()
    use_radio = bool(radio_arrays)

    if phase_params is not None:  # None: a caller that checks only the shapes
        from aragog.jax.phase import with_separation_peak

        mesh_arrays = with_separation_peak(mesh_arrays, eos_jax, phase_params)

    data = (
        mesh_arrays,
        boundary_params,
        heating_jax,
        radio_arrays,
        state_scale_jax,
        rhs_scale_jax,
        t_ref_jax,
        jnp.asarray(scales.state_offset),
    )
    if core_bc_mode == 'core_module':
        from aragog.core import RA_CRIT_PHASE, check_ra_crit

        q_radio, ra_crit = core_module_q_radio, check_ra_crit(core_module_ra_crit_cmb)
        phase_law = ra_crit == RA_CRIT_PHASE
        # NaN carries 'eq. 16' (ra_crit None, also the base of the law by phase) through the
        # traced arguments; the last entry switches the law by phase on.
        data = data + (
            jnp.float64(q_radio),
            jnp.float64(jnp.nan if ra_crit is None or phase_law else ra_crit),
            jnp.float64(
                jnp.nan
                if core_module_surface_temperature is None
                else core_module_surface_temperature
            ),
            jnp.float64(1.0 if phase_law else 0.0),
        )

    budget = core_module_budget if core_bc_mode == 'core_module' else None
    data, consts = _strong(data), _strong((phase_params, eos_jax, budget))
    paths, treedef = jax.tree_util.tree_flatten_with_path((data, *consts))
    mask = tuple(_is_constant(p) for p, _ in paths)
    held = _ByValue(tuple(x for (_, x), m in zip(paths, mask, strict=True) if m))
    _bound_forms(core_bc_mode, use_radio, data, (held, consts))
    rhs_program, jac_program, dense_program, powers_program, weights_program = _programs()

    # flattened once per build, on the device from the first call on, not at every call
    leaves = [x for (_, x), m in zip(paths, mask, strict=True) if not m]
    static_args = (core_bc_mode, use_radio, held, (treedef, mask))
    # after the bound, which can clear _HELD
    static_args = _HELD.setdefault(static_args, static_args)

    rhs_jit = functools.partial(rhs_program, *static_args)
    # per unit of nondimensional time; scales.t_ref is in years
    floor = np.float64(JAC_CHECK_FLOOR_PER_SECOND * Julian_year * scales.t_ref)
    jac_jit = functools.partial(jac_program, *static_args, floor)
    dense_jit = functools.partial(dense_program, *static_args)

    labels = {'rhs': 'RHS', 'jac': 'Jacobian', 'dense_jac': 'dense Jacobian'}
    on_device = False

    def run(kind, program, *state):
        """Run ``program``. Its first call puts the traced leaves on the device and logs whether
        it compiled a program or reused one."""
        nonlocal on_device
        label = labels.get(kind)
        if label is None:
            return program(*state, *leaves)
        if not on_device:
            leaves[:] = [jnp.asarray(x) for x in leaves]
            on_device = True
        before = _TRACE_COUNTERS[kind]
        out = program(*state, *leaves)
        del labels[kind]
        compiled = _TRACE_COUNTERS[kind] > before
        how = 'compiled for new inputs' if compiled else 'reused'
        logger.log(
            logging.INFO if compiled else logging.DEBUG,
            'JAX %s first call: program %s',
            label,
            how,
        )
        return out

    info = {
        'lid': lid_params is not None,
        'local_jac': _is_local(heating_np.size, lid_params, shell, phase_params, core_bc_mode),
        'rhs_calls': 0,
        'jac_calls': 0,
        'first_rhs_compile_done': False,
        'first_jac_compile_done': False,
    }

    jacobian = _jacobian_form(run, jac_jit, dense_jit, expected_size, info)

    def rhs_fn(t_nd, y_nd, ydot_nd):
        """Aragog RHS function: fills ydot in-place."""
        try:
            y = jnp.asarray(y_nd, dtype=jnp.float64)
            ydot_nd[:] = np.asarray(run('rhs', rhs_jit, float(t_nd), y))
            info['first_rhs_compile_done'] = True
            info['rhs_calls'] += 1
            return 0
        except Exception as exc:
            logger.error('JAX RHS failed: %s', exc)
            return 1

    def jacfn(t_nd, y_nd, fy_nd, J, user_data=None):
        """Aragog Jacobian function: fills J in-place."""
        try:
            y = jnp.asarray(y_nd, dtype=jnp.float64)
            J[...] = np.asarray(jacobian(float(t_nd), y))
            info['first_jac_compile_done'] = True
            info['jac_calls'] += 1
            return 0
        except Exception as exc:
            logger.error('JAX Jacobian failed: %s', exc)
            return 1

    from aragog.jax.solver import _PARTS_REGISTRY

    if core_bc_mode in _PARTS_REGISTRY:

        def step_powers(t_nodes, Y_nodes, aux):
            """Batched per-node energy powers [W] for accepted trajectory nodes.

            Parameters
            ----------
            t_nodes : array_like, shape (n,)
                Times at evaluation nodes [yr].
            Y_nodes : array_like, shape (dim, n)
                State at evaluation nodes in physical units (entropy [J/kg/K],
                plus the extra slots of energy_balance and core_module).
            aux : StepPowersAux
                Boundary areas.

            Returns
            -------
            ndarray, shape (n, 7), or (n, 8) with a lid
                Powers in the order:
                [-F_int*A_int, F_cmb*A_cmb, Q_radio, Q_tidal,
                 Q_radio_cons, Q_tidal_cons, residual], then the miss of the lid heat
                [J/m²] as in ``heat_fault``. A refused lid raises ``LidFluxError``.
            """
            t_arr = np.asarray(t_nodes, dtype=np.float64)
            if t_arr.ndim > 1:
                raise ValueError(f't_nodes must be 1D; got ndim={t_arr.ndim}')
            t_arr = t_arr.ravel()
            n = t_arr.size

            Y_arr = np.asarray(Y_nodes, dtype=np.float64)
            if Y_arr.ndim != 2:
                raise ValueError(f'Y_nodes must be 2D of shape (dim, n); got ndim={Y_arr.ndim}')
            if Y_arr.shape[1] != n:
                raise ValueError(
                    f'Y_nodes second dimension {Y_arr.shape[1]} does not match t_nodes length {n}'
                )
            if Y_arr.shape[0] != expected_size:
                raise ValueError(
                    f'Y_nodes first dimension {Y_arr.shape[0]} does not match '
                    f'expected dimension {expected_size}'
                )

            if n == 0:
                return np.empty((0, 7 if lid_params is None else 8), dtype=np.float64)

            def program(t, Y):
                return powers_program(core_bc_mode, use_radio, t, Y, data, aux, consts)

            result = _in_chunks(program, C if lid_params is None else C_LID, t_arr, Y_arr)
            if lid_params is not None:
                from aragog.lid_balance import LidFluxError

                bad = np.flatnonzero(~(result[:, 7] <= 0.0))
                if bad.size:
                    i = bad[0]
                    raise LidFluxError(
                        f'Lid heat balance failed at t={t_arr[i]:.12g} yr: thickness '
                        f'{Y_arr[-2, i]:.9g} m, heat {Y_arr[-1, i]:.9g} J/m², miss '
                        f'{result[i, 7]:.6g} J/m² (inf: the fluxes)'
                    )
            return result

        rhs_fn.step_powers = step_powers

        if lid_params is not None:

            def lid_weights(t_nodes, Y_nodes):
                """Lid weight at each accepted node, shape (n,), states in physical units."""
                t_arr = np.asarray(t_nodes, dtype=np.float64).ravel()
                Y_arr = np.asarray(Y_nodes, dtype=np.float64)
                if Y_arr.shape != (expected_size, t_arr.size):
                    raise ValueError(
                        f'Y_nodes shape {Y_arr.shape}, expected ({expected_size}, {t_arr.size})'
                    )
                if t_arr.size == 0:
                    return np.empty(0, dtype=np.float64)

                def program(t, Y):
                    return weights_program(core_bc_mode, use_radio, t, Y, data, consts)

                return _in_chunks(program, C_LID, t_arr, Y_arr)

            rhs_fn.lid_weights = lid_weights

    if getattr(getattr(phase_params, 'rheology', None), 'enabled', False) and hasattr(
        mesh_arrays, 'validate_for_rheology'
    ):
        mesh_arrays.validate_for_rheology()
    rhs_fn.phase_params = phase_params
    rhs_fn.rheology = getattr(phase_params, 'rheology', None)
    rhs_fn.lid = lid_params is not None
    rhs_fn.program_args = (data, consts)

    return rhs_fn, jacfn, info


def verify_jax_vs_numpy_rhs(
    rhs_numpy: Callable,
    rhs_jax_phys: Callable,
    t_test: float,
    S_test: np.ndarray,
    rtol: float = 1e-8,
    atol: float = 1e-12,
) -> tuple[bool, dict]:
    """Compare JAX physical RHS against numpy physical RHS.

    The JAX RHS used in CVODE must match numpy's RHS to within
    integrator tolerance, otherwise CVODE's Newton iteration with
    the (analytic JAX) Jacobian will fail to converge against the
    (numpy) RHS. This is a pre-flight check before enabling Z.

    Returns
    -------
    matched : bool
        True if max relative error < rtol.
    info : dict
        Diagnostic with max errors per component.
    """
    import jax.numpy as jnp

    f_np = np.asarray(rhs_numpy(t_test, S_test)).ravel()
    f_jax = np.asarray(rhs_jax_phys(t_test, jnp.asarray(S_test))).ravel()
    abs_err = np.abs(f_np - f_jax)
    denom = np.maximum(np.maximum(np.abs(f_np), np.abs(f_jax)), atol)
    rel_err = abs_err / denom
    matched = bool(np.all(rel_err < rtol))
    info = {
        'matched': matched,
        'max_abs_err': float(abs_err.max()),
        'max_rel_err': float(rel_err.max()),
        'argmax_rel': int(rel_err.argmax()),
        'rtol': rtol,
        'atol': atol,
        'n_components': int(f_np.size),
    }
    return matched, info

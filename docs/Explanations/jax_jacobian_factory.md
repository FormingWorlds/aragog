# The JAX Jacobian factory

CVODE advances the mantle state in time. At each implicit step it needs the rates of change of the state variables.
Its Newton iteration also needs the Jacobian, the matrix of derivatives of those rates.
Aragog builds a pair of functions for these calculations from the same heat flux laws.
The function that creates the pair is called a factory.

## What the factory returns

`build_jax_rhs_and_jacobian` in `aragog.solver.cvode_jax` takes the mesh, the equation of state tables, the boundary conditions and the sources of heat.
It also takes the material properties and the scales of the states and time.
Its 3 return values are

- `rhs(t, y, ydot)`, which writes the right-hand side of the evolution equations into `ydot`,
- `jac(t, y, fy, J)`, which writes the full matrix into `J`, and
- `info`, a dictionary with the call counts and the choice of Jacobian (`local_jac`).

Time `t`, state `y`, rates `fy` and the matrix are dimensionless.
For example, the first mantle state is the entropy of the lowest cell divided by the reference entropy, both in J/(kg K).

## How the Jacobian is built

Most cells exchange heat through 2 faces and only their neighbours affect these fluxes.
Aragog uses this property to compute several derivatives at once.
The matrix passed to CVODE has the same size for both methods below.

### Columns that share a pass

Each row of the Jacobian $J$ describes how one rate responds to every state variable.
Column $j$ gives the response of all rates to a change in variable $j$ alone.
A forward product gives $Jv$ for a direction $v$.
Set the entries of $v$ to 1 for a group of variables and to 0 elsewhere.
The result is the sum of their columns.

Choose the groups so that each row has at most 1 possible contribution from each group.
Each entry of the sum then belongs to a known column.
This is the direct recovery method of Gebremedhin et al. (2008)[^cite-gebremedhin2008].

Number the $N$ mantle cells from 0 at the base.
Away from the boundaries, rate $i$ depends on cells $i-1$, $i$ and $i+1$.
Every third cell can therefore share a group.
At the core-mantle boundary (CMB), the choice of heat flux law sets the additional dependencies.

| Core boundary | Variables in addition to the cell entropies | Groups |
|---|---|---|
| `quasi_steady` | None | 3 |
| `energy_balance` | Entropy gradient at the CMB | 3 |
| `core_module` | Entropy gradient at the CMB and core temperature | 5 |

The lowest cell and the gradient equation use cells 0 and 1, so the gradient can share the group of cell 2.
In `core_module`, the core temperature and the top cell each get a separate group.
The [CMB heat flux](core_bc.md#cmb-heat-flux-law) can depend on the temperature contrast through the mantle via the critical Rayleigh number.
A prescribed surface temperature or a constant critical Rayleigh number removes this dependence on the top cell.
The grouping allows for both cases.

### The check in every call

A new heat flux can couple cells that share a group.
For each local matrix, Aragog takes 1 more forward product of the full rates along a fresh random direction.
The vector has one entry in the middle half of each of $n$ equal intervals between $-1$ and $1$, in random order.
Here $n$ is the number of state variables.
If an interval straddles zero, its entry is either $-1/(2n)$ or $1/(2n)$.
This puts any two entries at least $1/n$ apart, so a derivative in the wrong column changes the product even if the two columns share a group.
Aragog compares the forward product with the assembled matrix times the same vector.

The limit in each row is the larger of

- $3 \times 10^{-6}$ times the largest absolute entry of the row and
- an absolute floor of $10^{-30}\,\mathrm{s}^{-1}$ for rates of the scaled state variables, multiplied by the reference time in seconds.

Even over $4000$ years the floor contributes less than $1.3 \times 10^{-19}$ to the product of the time step and the Jacobian.

A finite discrepancy above this limit can indicate a missing dependence or numerical error.
Aragog returns the dense derivative for that call and all later calls of the same pair of functions.
It logs 1 warning with the row number.
A non-finite state or discrepancy calls for the dense derivative on that call alone, without a warning.

One direction cannot detect every missing term. Contributions can cancel, or their sum can fall below the limit.
Add each new dependence to `_local_support` in `aragog.solver.cvode_jax` and test it against the full derivative.

### When the matrix is dense

For fewer than 3 cells Aragog uses reverse differentiation (`jax.jacrev`) from the first call.
The following options also select it because a rate can depend on many cells.

- A sub-grid surface lid
- A stratified core with its own shell temperatures
- Solid rheology with the lid stress law enabled

JAX compiles the reverse program only when a call needs it.

**Where this is checked.** The [numerical tests](../Validation/numerics.md#the-jacobian-of-the-mantle-rates) compare both methods on the same entropy profiles.

## Why a factory and not a method

The mesh and the thermal properties can change between calls to `solve()`.
For example, Zalmoxis can supply new cell radii.
The factory binds these inputs once for the current solve.
CVODE then supplies just the time, the state and the output arrays.
JAX can reuse compiled programs when the input shapes, types and static parameters agree.

## What "registered before solve()" means

`EntropySolver.set_jax_cvode_factory(factory)` stores a function on the solver.
With `solver_method = 'cvode'` and `use_jax_jacobian = true`, the solver calls `factory(scales, core_bc_mode)`.
It passes the resulting `(rhs, jac)` to CVODE.
The [PROTEUS wrapper](../How-to/proteus_coupling.md) registers this factory for `backend = 'jax'`.

Without a registered factory, CVODE uses the NumPy rates and estimates derivatives by finite differences.
A factory that raises `UnsupportedCoreBCError` for `gradient` or `bower2018` selects the same calculation with a warning.
This differs from the dense JAX calculation, which still differentiates the JAX rates.

## When the factory itself is the problem

If a solve fails, record the time, state, mesh and boundary conditions at the failure.
A successful run with `use_jax_jacobian = false` alone cannot identify the cause.
That switch can change both the rates and their derivatives.

1. Compare the NumPy and JAX rates at the same physical time and state.
2. With the same nondimensional inputs, call `rhs(t, y, fy)` and then `jac(t, y, fy, J)`. Check that both return 0.
3. Compare `J` with the full reverse derivative of the same scaled rates. The tests in `tests/test_cvode_jax_local.py` give examples.

See [CVODE and JAX](cvode_jax.md) for the solver options and [Heat transport](heat_transport.md) for the fluxes.

[^cite-gebremedhin2008]: A. H. Gebremedhin, A. Pothen, A. Walther, *[Exploiting Sparsity in Jacobian Computation via Coloring and Automatic Differentiation: A Case Study in a Simulated Moving Bed Process](https://doi.org/10.1007/978-3-540-68942-3_29)*, Advances in Automatic Differentiation, 327-338, 2008.

# The JAX Jacobian factory

How does Aragog give CVODE the derivatives of the rates that it integrates?
JAX, a Python library that differentiates functions automatically, computes them from the same heat flux laws as the rates.
A forward pass is the derivative of all rates along 1 direction, and a reverse pass is the derivative of 1 number by all state variables.
Where each rate depends only on a few cells, 3 to 5 forward passes give the whole matrix.
With `core_bc = "core_module"` and `lid_base_mode = "rheological"`, the [lid stress law](#the-lid-stress-law) of the solid mantle needs 14 forward and 7 reverse passes, and a [sub-grid lid](#the-sub-grid-lid) with this law needs 2 more forward passes on more than 3 cells.
These forms need a mesh of at least 3 cells, and 1 more forward pass checks the matrix.
A stratified core and [some other options](#when-the-matrix-is-dense) need the dense matrix.

CVODE, the integrator of the SUNDIALS library, advances the mantle state in time.
At each implicit step it needs the rates of change of the state variables, also called the right-hand side (RHS).
Its Newton iteration also needs the Jacobian, the matrix of derivatives of those rates.
A wrong Jacobian does not change the equations, but the iteration can then converge slowly, fail or [stop too early](cvode_jax.md#newton-settings).

## What the factory returns

`build_jax_rhs_and_jacobian` in `aragog.solver.cvode_jax` takes the mesh, the equation of state (EOS) tables, the boundary conditions and the sources of heat.
It also takes the material properties and the scales of the states and time.
Its 3 return values are

- `rhs(t, y, ydot)`, which writes the right-hand side of the evolution equations into `ydot`,
- `jac(t, y, fy, J)`, which writes the full matrix into `J`, and
- `info`, a dictionary with the call counts and the choice of Jacobian (`local_jac`).

Time `t`, state `y`, rates `fy` and the matrix are dimensionless.
For example, the first mantle state is the entropy of the lowest cell divided by the reference entropy, both in J/(kg K).

The solver does not call `build_jax_rhs_and_jacobian` itself.
You register a short function, the factory, that calls it and returns its first 2 values ([example](cvode_jax.md#how-the-factory-plumbing-works)).

## What "registered before solve()" means

`EntropySolver.set_jax_cvode_factory(factory)` stores the factory on the solver.
With `solver_method = 'cvode'` and `use_jax_jacobian = true`, the solver calls `factory(scales, core_bc_mode)`.
It passes the resulting `(rhs, jac)` to CVODE.
The [PROTEUS wrapper](../How-to/proteus_coupling.md#backend-selection) registers a factory for `backend = 'jax'`.
If JAX does not import or the registration fails, it registers none and logs a warning. With `PROTEUS_CI_NIGHTLY=1` this is an error.
A separation buoyancy that differs from the config stops the run.

Without a registered factory, CVODE uses the NumPy rates and estimates derivatives by finite differences.
A factory that raises `UnsupportedCoreBCError` for `gradient` or `bower2018` selects the same calculation with a warning.
Any other error from the factory stops the solve.

## Why a factory and not a method

The mesh and the thermal properties can change between calls to `solve()`.
For example, Zalmoxis can supply new cell radii.
The factory binds these inputs once for the current solve.
CVODE then supplies just the time, the state and the output arrays.
JAX reuses a compiled program when the shapes and types of the inputs agree and the compile-time constants are the same.
These constants include the material properties, the EOS tables and the types of the boundary conditions.

## How the Jacobian is built

Most cells exchange heat through 2 faces and only their neighbours affect these fluxes.
Aragog uses this property to compute several columns of the matrix at once: the grouped matrix.
The [lid stress law](#the-lid-stress-law) couples every cell, but only through 7 numbers, so in `core_module` with `lid_base_mode = "rheological"` a few passes can still build the matrix.
In the [other cases where a rate can depend on many cells](#when-the-matrix-is-dense), Aragog computes the dense matrix by reverse differentiation (`jax.jacrev`).
Both methods write the same full matrix for CVODE.

### Columns that share a pass

Column $j$ of the Jacobian $J$ gives the response of all rates to a change in state variable $j$ alone.
A forward pass along a direction $v$ in state space gives the product $Jv$ without $J$ itself.

Set the entries of $v$ to 1 for a group of variables and to 0 elsewhere.
The product is then the sum of their columns.
If no rate depends on 2 variables of the group, each entry of the sum belongs to a known column.
So 1 pass per group gives the whole matrix.
This is the direct recovery method of Gebremedhin et al. (2008)[^cite-gebremedhin2008].

Number the $N$ mantle cells from 0 at the base.
Away from the boundaries, rate $i$ depends on cells $i-1$, $i$ and $i+1$.
Every third cell can therefore share a group.
The core-mantle boundary (CMB) adds state variables and changes what the lowest cell depends on:

| `core_bc` | States after the $N$ cells | What the rates of the lowest cell and of these states depend on | Passes |
|---|---|---|---|
| `quasi_steady` | None | Cells 0 and 1 | 3 |
| `energy_balance` | Entropy gradient at the CMB | Cells 0 and 1, the gradient | 3 |
| `core_module` | Entropy gradient at the CMB, core temperature | Cells 0 and 1, the top cell, the gradient, the core temperature | 5 |

The gradient can share the group of cell 2, because no rate depends on both.
In `core_module`, the core temperature and the top cell each get their own group.
The critical Rayleigh number of the [CMB heat flux](core_bc.md#cmb-heat-flux-law) can depend on the temperature contrast through the mantle, and so on the top cell.
A prescribed surface temperature or a constant critical Rayleigh number removes this dependence.
The grouping allows for both cases.

### The lid stress law

A cold, stiff layer can form at the top of a solid mantle: the [stagnant lid](solid_state_convection.md#3-finding-the-stagnant-lid).
With the solid rheology and [`stress_closure_mode = "lid"`](solid_state_convection.md#8-stress-closure-modes), the convection of the whole mantle below sets the stress on this lid and so its viscosity.
Every rate can then depend on every cell, so the groups above are not enough on their own.

Aragog still needs only a few passes in `core_module` with the default `lid_base_mode = "rheological"`, on a mesh of at least 3 cells without a stratified core.
In this form the law first reduces the mantle to 7 numbers, and each face then uses only these numbers and a few cells:

| Number | Unit | Meaning |
|---|---|---|
| `dT_rh` | K | Temperature drop that changes the viscosity by a factor $e$ |
| `theta` | 1 | Logarithm of the viscosity contrast: the temperature drop from the convecting interior to the surface over the drop for a factor $e$, blended from the values at 2 depths |
| `T_lid_iso` | K | Temperature that marks the base of the lid |
| `w_active` | 1 | Weight of the convection, from 0 (none) to 1 (active) |
| `tau_d_lid` | Pa | Driving stress on the lid |
| `tau_y_lid` | Pa | Yield stress at the base of the lid |
| `eta_i` | Pa s | Viscosity of the convecting interior |

### The 2 terms of the lid Jacobian

Write the rates as $f(y, z)$, where $y$ is the state and $z(y)$ holds the 7 numbers.
The chain rule then gives the exact Jacobian as 2 terms:

$$
J = \left.\frac{\partial f}{\partial y}\right|_z + \frac{\partial f}{\partial z}\,\frac{\mathrm{d} z}{\mathrm{d} y}
$$

- **First term, with $z$ held.** Each rate depends on few cells again, so 1 forward pass for each of 7 groups of states gives it. These groups are not the 7 numbers. A face also reads the temperature slope between the 2 faces beside it, so rate $i$ depends on cells $i-2$ to $i+2$. The rate of cell 1 also depends on the entropy gradient at the CMB. The rates of the lowest cell and of the core states can depend on cells 0 to 2, the top cell, this gradient and the core temperature.
- **Second term.** For each of the 7 numbers, 1 forward pass gives its effect on all rates. A reverse pass gives the derivative of 1 number by all states at once, so 7 of them complete this term.

This makes 14 forward and 7 reverse passes, and 1 more forward pass checks the matrix.
Their number does not grow with the number of cells.

### The sub-grid lid

With [`subgrid_lid = true`](surface_lid.md) the state has 2 more variables: the thickness $\delta$ and the heat $E_\mathrm{lid}$ of the crust at the surface.
With the lid stress law, in `core_module` and with `lid_base_mode = "rheological"`, a few passes still give the matrix, because the lid adds only 3 kinds of links:

- **The lid and the top of the mantle.** The rates of the top cell, of $\delta$ and of $E_\mathrm{lid}$ can depend on the 3 top cells and on the 2 lid variables. The rate of the cell below the top one can also depend on $\delta$, which sets the length of the first link of a solid crust. The 2 lid variables share groups with cells that these rates do not read, so they need no extra pass.
- **The 7 numbers.** They stay the same numbers. The lid rates can depend on them through the flux at the lower face of the top cell.
- **The crust.** Heat flows by conduction through the lid and the [solid cells below it](surface_lid.md#where-the-crust-takes-its-heat-from). A face carries this flux with a weight between 0 and 1. The weight of a cell is 1 at the solidus and falls to 0 at 0.5 J/(kg K) above it, and the weight of a face is the product over all cells above the face.

The weight of the top interior face depends only on the top cell, so it stays in the first term. Write all other weights as $c(y)$. The matrix is then

$$
J = \left.\frac{\partial f}{\partial y}\right|_{z,c} + \frac{\partial f}{\partial z}\,\frac{\mathrm{d} z}{\mathrm{d} y} + \frac{\partial f}{\partial c}\,\frac{\mathrm{d} c}{\mathrm{d} y}
$$

Each of these weights changes only the flux through its own face, and so only the rates of the 2 cells beside it.
Every second face can therefore share a pass, and 2 forward passes give the effect of all weights.
A mesh of 3 cells has no such weight and needs no pass for them.
The derivative $\mathrm{d} c / \mathrm{d} y$ needs no evaluation of the fluxes, only 1 cheap forward pass of the weights for each state variable.

The third term acts only where a cell of the crust is partly solid, in the last 0.5 J/(kg K) above the solidus.
This is a short time in the life of each cell, but without the term the check below would select the dense matrix there for the rest of the call.

### The check in every call

A new heat flux can couple cells of 1 group, which makes the grouped matrix wrong.
So Aragog compares each grouped matrix times a new random direction $v$ with 1 more forward pass of the full rates along $v$.

Let $n$ be the number of state variables, and divide $[-1, 1]$ into $n$ equal intervals.
Each entry of $v$ lies in the middle half of its own interval, and the entries are in random order.
For odd $n$ one interval straddles zero, and its entry is $-1/(2n)$ or $1/(2n)$.
Any two entries are then at least $1/n$ apart, so a derivative in the wrong column of the same group changes the product.

For each rate, the difference must not exceed the larger of

- $3 \times 10^{-6}$ times the largest absolute entry of its row and
- a floor of $10^{-30}\,\mathrm{s}^{-1}$ times the reference time in seconds, also for a row of zeros.

Over $4000$ years, an entry as large as the floor changes the product of the time step and the Jacobian by less than $1.3 \times 10^{-19}$.

- **A difference above the limit**, if it is a finite number, gives the dense matrix in this call and in all later calls of the same pair of functions. Aragog logs 1 warning with the row number.
- **A state, time or difference that is not finite** gives the dense matrix in this call only, without a warning.

Round-off alone can exceed the limit where the terms of a lid rate almost cancel, and where the tables give 1 temperature for a range of entropies.
In the test tables, the melt at $10^5$ Pa has such ranges above about 10,700 J/(kg K), or 4450 K.
Below them, the difference stayed under $10^{-12}$ of the row for mantles of uniform entropy.
A false alarm costs only time, because the dense matrix is also correct.

CVODE accepts a step only from the rates themselves, so an error that passes the check changes the speed of a solve and hardly its result.
In a solve of 600 yr with a closed lid 445 m thick on 320 levels (the run is not in the repository), an error of $3 \times 10^{-6}$ of the row maximum in every entry changed no temperature by more than $3 \times 10^{-11}$ K and the surface flux of 6.4 W/m² by less than $10^{-13}$ W/m².
An error 100 times larger changed them by up to $3.1 \times 10^{-7}$ K and $3.7 \times 10^{-7}$ W/m², and the solve needed 2.4 times as many evaluations of the rates.

One direction cannot detect every missing term: contributions can cancel or fall below the limit.
An example is the partly covered surface: the thickness and the heat of the lid then depend on the cell below the top one, through the temperature of the node under the open surface.
These 2 entries can be less than $3 \times 10^{-6}$ of their rows, so the check does not see their loss, and only the comparison with the limit $10^{-9}$ in `tests/test_cvode_jax_lid_matrix.py` guards them.
Add each new dependence to `_local_support` in `aragog.solver.cvode_jax`, or to `LID_SHARED` in `aragog.rheology_lid` if it is a new number of the lid stress law (and to `_held_lid` in `aragog.jax.phase` if the lid mask uses it). Test it against the dense matrix.

### When the matrix is dense

For fewer than 3 cells Aragog uses the dense matrix from the first call.
The following options also select it because a rate can depend on many cells:

- a sub-grid surface lid (`subgrid_lid = true`) without the lid stress law,
- a stratified core with its own shell temperatures (`stratification = true`), and
- the solid rheology (`[phase_solid.rheology]`) with `stress_closure_mode = "lid"`, the default, unless `core_bc = "core_module"` and `lid_base_mode = "rheological"`.

JAX compiles the reverse program only when a call needs it.

**Where this is checked.** The [numerical tests](../Validation/numerics.md#the-jacobian-of-the-mantle-rates) compare both methods on the same entropy profiles.
The [case with the lid stress law](../Validation/numerics.md#the-jacobian-with-the-lid-stress-law) compares the grouped matrix of this law with a forward derivative (`jax.jacfwd`) of the same rates.
Other tests in `tests/test_cvode_jax_local.py` add a dependence on a distant cell to one rate, and a test in `tests/test_cvode_jax_lid_stress.py` does so with the lid stress law and leaves out each of the 7 numbers in turn.
Where the difference exceeds the limit of the check, the dense matrix and the warning must follow.
The [case with a sub-grid lid](../Validation/numerics.md#the-jacobian-with-a-sub-grid-lid) compares the matrix in 9 states of the lid, and a test in `tests/test_cvode_jax_lid_matrix.py` leaves out each kind of entry in turn, also the 2 entries that the check in every call does not see.

## When the factory itself is the problem

At `INFO` level the solver logs `option Z active` when it uses the JAX functions, and `using CVODE (solver_method=cvode)` when it uses the NumPy rates.
If a solve fails, record the time, state, mesh and boundary conditions at the failure.
A successful run with `use_jax_jacobian = false` alone cannot identify the cause.
That switch can change both the rates and their derivatives.

1. Compare the NumPy and JAX rates at the same physical time and state.
2. Scale the inputs: `t` is the time in years divided by `scales.t_ref`, and `y` is the state minus `scales.state_offset`, divided by `scales.state_scale`. Call `rhs(t, y, fy)` and then `jac(t, y, fy, J)`. Check that both return 0.
3. Compare `J` with the dense matrix of the same scaled rates. The tests in `tests/test_cvode_jax_local.py` give examples.
4. If they differ, look for one of these:
    - a missing dependence in `_local_support`,
    - with the lid stress law, a missing number in `LID_SHARED`,
    - with a sub-grid lid, a long-range link of the crust other than `crust_weights` in `aragog.surface_lid`,
    - a branch that has no derivative: a `tanh` switch that is too narrow, a `where` over a NaN, or a clip.

See [CVODE and JAX](cvode_jax.md) for the solver options and [Heat transport](heat_transport.md) for the fluxes.

[^cite-gebremedhin2008]: A. H. Gebremedhin, A. Pothen, A. Walther, *[Exploiting Sparsity in Jacobian Computation via Coloring and Automatic Differentiation: A Case Study in a Simulated Moving Bed Process](https://doi.org/10.1007/978-3-540-68942-3_29)*, Advances in Automatic Differentiation, 327-338, 2008.

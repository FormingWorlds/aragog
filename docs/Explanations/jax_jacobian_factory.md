# The JAX Jacobian factory

How does Aragog give CVODE the derivatives of the rates that it integrates?
CVODE, the integrator of the SUNDIALS library, advances the mantle state in time.
At each implicit step it needs the rates of change of the state variables, also called the right-hand side (RHS).
Its Newton iteration also needs the Jacobian, the matrix of derivatives of those rates.
A wrong Jacobian does not change the equations, but the iteration can then converge slowly, fail or [stop too early](cvode_jax.md#newton-settings).

JAX, a Python library that differentiates functions automatically, computes these derivatives from the same heat flux laws as the rates.
A forward pass is the derivative of all rates along 1 direction.
A reverse pass is the derivative of 1 number by all state variables.
Where each rate depends only on a few cells, 3 to 5 forward passes give the whole matrix.
With `core_bc = "core_module"` and `lid_base_mode = "rheological"`, the [lid stress law](#the-lid-stress-law) of the solid mantle needs 14 forward and 7 reverse passes.
A [sub-grid lid](#the-sub-grid-lid) with this law needs 2 more forward passes on more than 3 cells.
These forms need a mesh of at least 3 cells, and 1 more forward pass checks the matrix.
A stratified core and [some other options](#when-the-matrix-is-dense) need the dense matrix.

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
| `theta` | 1 | Frank-Kamenetskii parameter: the temperature drop from the convecting interior to the surface over the local drop for a factor $e$, blended from the values at 2 depths |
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

With [`subgrid_lid = true`](surface_lid.md), the state adds 2 variables for the surface lid: its thickness $\delta$ (m) and its heat per unit area $E_\mathrm{lid}$ (J/m²).
With the lid stress law in `core_module` and `lid_base_mode = "rheological"`, a few passes still build the matrix.
The lid adds only 3 kinds of links:

- **The lid and the top of the mantle.** The rates of the top cell, $\delta$ and $E_\mathrm{lid}$ can depend on the 3 top cells and the 2 lid variables. The rate of the second cell from the top can also depend on $\delta$, which sets the first link of a solid crust. The 2 lid variables use groups with no cell that these rates read, so they need no extra pass.
- **The same 7 numbers.** The lid rates can depend on them through the flux at the lower face of the top cell, and directly through `T_lid_iso` without the mush base.
- **The crust.** Heat conducts through the lid and the [solid cells below it](surface_lid.md#where-the-crust-takes-its-heat-from). Each face carries this flux with a weight between 0 and 1. A cell weight is 1 at the solidus and falls to 0 at 0.5 J/(kg K) above it. The face weight is the product over all cells above the face.

### The crust-weight term

The weight of the top interior face depends only on the top cell, so it stays in the first term.
Write all other crust weights as $c(y)$.
The matrix is then

$$
J = \left.\frac{\partial f}{\partial y}\right|_{z,c} + \frac{\partial f}{\partial z}\,\frac{\mathrm{d} z}{\mathrm{d} y} + \frac{\partial f}{\partial c}\,\frac{\mathrm{d} c}{\mathrm{d} y}
$$

Each weight in $c(y)$ changes only the flux through its own face, and so only the rates of the 2 cells beside it.
Every second face can therefore share a pass, and 2 forward passes give the effect of all weights.
On a mesh of 3 cells the only weight is that of the top interior face, so no pass is needed (a sub-grid lid on this mesh needs `lid_handover_cells` below its default of 3).
The derivative $\mathrm{d} c / \mathrm{d} y$ needs no flux evaluation, only 1 cheap forward pass of the weights for each state variable.

The third term acts only where a crust cell is partly solid, from the solidus to 0.5 J/(kg K) above it.
This phase is brief for each cell.
Without the term, the check below refuses the grouped matrix in the state `partly solid crust` of the tests.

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

### False alarms and what the check can miss

Round-off alone can exceed the limit where the terms of a lid rate almost cancel.
An example is a hot lid whose temperature falls only near its surface: the heat flux at its base is then the difference of 2 almost equal terms.
Round-off can also exceed the limit where the EOS tables give 1 temperature over a range of entropies.
In the test tables, the melt at $10^5$ Pa has such ranges above about 10,700 J/(kg K), or 4450 K.
Below them, uniform-entropy mantles stayed under $10^{-12}$ of the row.
A false alarm costs only time and memory, because the dense matrix is also correct.
The [cost of an alarm](#what-an-alarm-costs) is below.

One direction cannot catch every missing term, because contributions can cancel or fall below the limit.
Under a partly covered surface, the thickness and the heat of the lid depend on the second cell from the top, through the temperature of the node under the open surface.
These 2 entries can be below $3 \times 10^{-6}$ of their rows, so the check misses their loss.
Only the $10^{-9}$ comparison in `tests/test_cvode_jax_lid_matrix.py` guards them.
Add new local links to `_local_support` in `aragog.solver.cvode_jax`.
Add new lid stress numbers to `LID_SHARED` in `aragog.rheology_lid`, and to `_held_lid` in `aragog.jax.phase` if the lid mask uses them.
Test every new dependence against the dense matrix.

### What an alarm costs

How much time does JAX need to prepare the dense Jacobian after an alarm?
In a test with a closed lid, this took about 551 s of the 1048 s solve.
The estimate includes tracing, conversion to compiler input and compilation.
The compiler itself took 497 s.
The log records conversion times above 1 s only.

The dense program uses `jax.jacrev` to differentiate all rates together in reverse mode.
The timings do not apply to a program that handles one rate at a time.

Each solve covered the same 10 yr of lid growth on 320 levels, on 1 core of an Intel Xeon Gold 6148.
CVODE took 137 steps and requested 137 Jacobians per solve.
Without an alarm, Aragog evaluates 137 grouped matrices.
With an alarm on the first request, Aragog discards 1 grouped matrix and evaluates 137 dense matrices, 138 evaluations in all.

The table gives 4 successive solves in 1 process.
The test set the check limit to zero in calls 2 and 4 to force an alarm.
The run files are outside the repository.

| Call | Whole solve (s) | Of which, program preparation (s) | Peak process memory (GiB) |
|---|---|---|---|
| 1, grouped matrix | 1237 | 1179 | 5.7 |
| 2, alarm | 1048 | 551 | 8.6 |
| 3, grouped matrix | 53 | 0 | 8.4 |
| 4, alarm | 514 | 0 | 8.4 |

PROTEUS builds a new pair of functions for each solve, so call 3 starts with the grouped matrix again.
The process keeps the compiled dense program for call 4.
With a filled JAX compilation cache, the first solve in a new process took 270 s and its alarm solve 573 s.
The peak was 5.3 GiB.
In each process the final mantle entropies were the same for every solve.

### How an error in the matrix changes a solve

The equation that the Newton iteration solves holds the new state, earlier states and the rates, but not the matrix.
An error in the matrix changes how fast the iteration converges, and how close to the solution it stops.
A run of 600 yr on 320 levels, in which a closed lid grew from 406 m to 445 m, measured this for errors with random signs that were added after the check (the run is not in the repository).
At the end, the surface flux was 6.4 W/m².
The table gives the largest change at this time, and the evaluations of the rates in the whole run, when every entry has an error of the given fraction of its row maximum:

| Error | Change of the mantle temperature (K) | Change of the ground temperature (K) | Change of the surface flux (W/m²) | Evaluations of the rates |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 309 |
| $3 \times 10^{-6}$ | $3 \times 10^{-11}$ | $3 \times 10^{-13}$ | $1 \times 10^{-14}$ | 386 |
| $3 \times 10^{-4}$ | $3 \times 10^{-7}$ | $8 \times 10^{-6}$ | $4 \times 10^{-7}$ | 741 |

This run does not cover a larger error that the check misses because its contributions cancel.

### When the matrix is dense

For fewer than 3 cells Aragog uses the dense matrix from the first call.
The following options also select it because a rate can depend on many cells:

- a sub-grid surface lid (`subgrid_lid = true`) without the lid stress law,
- a stratified core with its own shell temperatures (`stratification = true`), and
- the solid rheology (`[phase_solid.rheology]`) with `stress_closure_mode = "lid"`, the default, unless `core_bc = "core_module"` and `lid_base_mode = "rheological"`.

JAX compiles the reverse program only when a call needs it.

**Where this is checked.** The [numerical tests](../Validation/numerics.md#the-jacobian-of-the-mantle-rates) compare both methods on the same entropy profiles.
The [lid stress case](../Validation/numerics.md#the-jacobian-with-the-lid-stress-law) compares its grouped matrix with a forward derivative (`jax.jacfwd`) of the same rates.
Tests in `tests/test_cvode_jax_local.py` add a distant-cell link to one rate.
A test in `tests/test_cvode_jax_lid_stress.py` does the same with the lid stress law and omits each of the 7 numbers in turn.
Above the check limit, the dense matrix and warning must follow.
The [sub-grid lid case](../Validation/numerics.md#the-jacobian-with-a-sub-grid-lid) compares the matrix in 9 lid states.
A test in `tests/test_cvode_jax_lid_matrix.py` omits entries of the matrix 1 at a time, including the 2 that the check does not see, and then the whole term of the crust weights.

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

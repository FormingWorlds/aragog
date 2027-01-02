# Why `phi_step_cap` is a SUNDIALS root function

The `phi_step_cap` parameter limits the per-call change in the mass-weighted mean melt fraction $\Phi_\mathrm{global}$ and in the melt fraction of each cell. The user-facing description and configuration recipe are in [How-to: phi_step_cap](../How-to/phi-step-cap.md). This page covers the *design choice*: why a SUNDIALS root function is the right tool for this and what alternatives were considered. It also explains `phase_boundary_cap`, which limits the single steps inside a call close to melting and solidification. The [melt levels of the lowest cell](#melt-levels-of-the-lowest-cell) determine when `cmb_transition_levels` ends a call as that cell freezes.

## The problem

CVODE's adaptive step selection is based on local truncation error in the state vector. The state vector for Aragog is the entropy profile (plus the extra states of the `core_bc` mode: a single dS/dr value at the CMB in the default `energy_balance`). The step-size controller has no notion of melt fraction.

Through the rheological transition this matters. A single CVODE step that an LTE controller considers acceptable can take the mantle from $\Phi_\mathrm{global} = 0.45$ to $\Phi_\mathrm{global} = 0.10$ in one shot. Locally the truncation error in $S(r)$ is fine; globally the planet has just transitioned through the rheological front in a way that:

- the user cannot see in the helpfile (the transition is interior to the step),
- the next-step initial guess for the integrator is a mushy-zone solution that's significantly different from the previous step,
- and the PROTEUS outer loop (which compares interior cooling against atmospheric flux at end-of-step) sees a big jump it did not request.

The problem is not numerical; the truncation error is bounded. The problem is *resolution*: the integrator was free to skip past a physically meaningful state.

## Three candidate fixes

### 1. Tighten `atol` / `rtol`

Tightening tolerances drops the typical step size globally. It works but is wasteful: most of the integration is far from the rheological transition and gets none of the benefit. A 1 Myr CHILI run would slow by 5x or more.

### 2. Add a step-size cap (`max_step`)

CVODE supports `max_step` directly. But `max_step` is a constant in time; it has no notion of "the mantle is currently in the mushy zone". A cap tight enough to resolve the transition forces the same tightness on the smooth pre-transition phase.

### 3. SUNDIALS root function on $|\Delta\Phi_\mathrm{global}|$

CVODE's rootfn API lets the caller register a function $g(t, y)$ and asks CVODE to return at the time where $g$ first crosses zero. CVODE narrows the interval around the zero until it is about 100 times the round-off of the time, and returns its end. The cap therefore holds within this tolerance, which grows with the time.

Aragog registers

$$
g(t, y) = \mathrm{cap} - \max\!\left(|\Phi_\mathrm{global}(t, y) - \Phi_\mathrm{global}(t_\mathrm{start})|,\; \max_i |\phi_i(t, y) - \phi_i(t_\mathrm{start})|\right)
$$

at every call into `solve()`, with the melt fraction $\phi_i$ of each cell $i$. The integrator runs at its native step size until $g$ reaches zero, then returns control with `CV_ROOT_RETURN`. The next `solve()` call resumes from there. Cost: one rootfn evaluation per step, in the calls that register the function. This depends on the start state only: a call that starts far above the liquidus runs without the cap, also when it cools into the melting interval ([when the cap applies](../How-to/phi-step-cap.md#how-it-works)). Benefit: the rest of the integration runs unimpeded.

The third option is what landed.

## Why mass-weighted, not volume-weighted

`Phi_global` in the helpfile is mass-weighted ($M_\mathrm{liquid} / M_\mathrm{mantle}$). The volume-weighted variant `Phi_global_vol` is also reported but not used by the cap. The choice is not arbitrary:

- Mass-weighted $\Phi_\mathrm{global}$ tracks how much *thermodynamic* state has changed (latent heat scales with mass, not volume).
- Volume-weighted $\Phi_\mathrm{global}$ is a geometry diagnostic (which fraction of the mantle volume is liquid).

A cap on $\Delta\Phi_\mathrm{global}$ (mass) tracks the energy budget; a cap on $\Delta\Phi_\mathrm{global,vol}$ would track the visual geometry. The integrator is bounded by energy resolution, not by visual geometry, so the mass-weighted choice is the right one.

## Why gating before registration

A mantle that is molten and far above its liquidus does not change its melt fraction in a short call. Registering the rootfn anyway means CVODE evaluates $g$ at every internal step, paying the cost (one $\Phi_\mathrm{global}$ evaluation per step) for nothing.

`EntropySolver.solve()` registers the root function when a cell is near the liquidus or the solidus, in the mush, or below its solidus. Only a mantle that is molten everywhere and far from the liquidus goes without it, and the solver then runs at full speed. A solid mantle gets the root function because it can melt again. The gradient core does not support the caps. The check compares the cell entropies with the solidus and the liquidus of the tables; near means within `phase_boundary_entropy_margin`, as for `phase_boundary_cap`.

## Scipy-fallback equivalence

The two scipy paths (`Radau` / `BDF`) do not have CVODE's native rootfn API but they have `solve_ivp` events. Aragog registers the same $g(t, y)$ as a `scipy.integrate.solve_ivp` event with `terminal = True` and `direction = -1`. The behaviour is equivalent up to integrator class.

The tests run both paths and check the root function on given states. They do not compare the times at which the cap fires.

## Failure modes the cap does *not* fix

The cap caps the step, not the trajectory. A run that's already trapped in a hidden quasi-equilibrium will not be unstuck by adding a cap. Symptoms that are *not* the cap's job:

- `T_magma` byte-pinned at a constant for thousands of steps (consistent with a `prevent_warming = true` clamp; see [PROTEUS coupling](proteus_coupling.md)).
- Phi oscillating at the rheological transition with no monotone trend (consistent with a thermodynamic attractor; the cap will fire but neither prevent nor accelerate the oscillation).
- Numerical Jacobian noise near the rheological transition (use the JAX Jacobian; see [JAX Jacobian factory](jax_jacobian_factory.md)).

The cap is a step-resolution tool, not a state-correction tool. Match it to the symptom before reaching for it.

## How `phase_boundary_cap = 'rate'` segments steps through the solidus

How does the rate-based phase-boundary step controller (`phase_boundary_cap = 'rate'`) choose the maximum CVODE step size as a mantle cools through the liquidus and solidus, and why does it relax once every cell is below the solidus?

While `phi_step_cap` limits the global melt-fraction change per `solve()` call, `phase_boundary_cap = 'rate'` splits a single CVODE call into segments whenever any cell sits near or inside the melting interval. At the start of each segment, `_rate_phase_boundary_max_step` (`src/aragog/solver/entropy_solver.py`) sets `max_step` to one-tenth of the shortest estimated boundary-crossing time over all staggered cells. The upper bound $L$ is `energy.phase_boundary_max_step_yr` in years. It defaults to 100 yr and accepts values from 100 to 10000 yr. Once every cell reaches or falls below the solidus, the controller lifts this bound on the initial step estimate and tightens the segment tolerances.

At each staggered cell $i$, let $S_i$ be the specific entropy in $\mathrm{J\,kg^{-1}\,K^{-1}}$, $\dot{S}_i = \mathrm{d}S_i/\mathrm{d}t$ be the entropy rate of change in $\mathrm{J\,kg^{-1}\,K^{-1}\,yr^{-1}}$, $m_i$ be the cell mass in $\mathrm{kg}$, and $S_{\mathrm{sol},i}$ and $S_{\mathrm{liq},i}$ be the solidus and liquidus entropies in $\mathrm{J\,kg^{-1}\,K^{-1}}$. The stiff-zone half-width $\delta$ around each phase boundary is

$$
\delta = \max\!\left(3w \max_j(S_{\mathrm{liq},j} - S_{\mathrm{sol},j}),\; 10\ \mathrm{J\,kg^{-1}\,K^{-1}}\right),
$$

where $w = \mathtt{matprop\_smooth\_width}$ is the dimensionless material-property smoothing width (`src/aragog/parser.py`).

To prevent a single stagnant cell from dividing by zero, the controller defines a mass-weighted rate floor $r_{\mathrm{floor}}$ in $\mathrm{J\,kg^{-1}\,K^{-1}\,yr^{-1}}$ equal to the mass-weighted mean of $|\dot{S}_i|$ over the mantle. The effective rate at cell $i$ is

$$
r_{\mathrm{used},i} = \max(|\dot{S}_i|,\; r_{\mathrm{floor}}).
$$

For cells outside the stiff zone ($d_i \ge \delta$, where $d_i = \min(|S_i - S_{\mathrm{liq},i}|, |S_i - S_{\mathrm{sol},i}|)$ is the entropy distance to the nearer phase boundary in $\mathrm{J\,kg^{-1}\,K^{-1}}$), the controller measures the distance $d_{\mathrm{ahead},i}$ to the next phase boundary in the direction of $\dot{S}_i$.

The progress root of `_PhaseBoundarySegmentRoot` (`src/aragog/solver/entropy_solver.py`) ends a segment once a moving cell has moved by $\mathrm{reach}_i = \max(0.5\,d_i,\; 0.5\,\delta)$; the stiff-zone entry and exit roots can end it earlier. When a cooling cell steps through a stiff-zone entry root at $d_i = \delta$ and two consecutive progress roots of $0.5\,\delta$ each, it lands directly on the phase boundary ($d_i \approx 0$). To match the progress-root stride $\mathrm{reach}_i \ge 0.5\,\delta$ and prevent $d_i \approx 0$ from pinning `max_step` to the $1\ \mathrm{yr}$ lower bound while the next root is $0.5\,\delta$ away, the controller uses, for a cell inside the stiff zone ($d_i < \delta$) or a cell above the solidus ($S_i > S_{\mathrm{sol},i}$) that moves slower than $r_{\mathrm{floor}}$, the effective stiff-zone distance

$$
d_{\mathrm{eff},i} = \max(d_i,\; 0.5\,\delta),
$$

and computes the cell crossing time $t_{c,i} = d_{\mathrm{eff},i} / r_{\mathrm{used},i}$ in years.

The segment step cap is then ten percent of the minimum crossing time over all cells, clipped between a lower bound $t_{\min} = 1\ \mathrm{yr}$ and an upper bound $t_{\max}$:

$$
\Delta t_{\max} = \mathrm{clip}\!\left(0.1 \min_i t_{c,i},\; t_{\min},\; t_{\max}\right).
$$

As a worked example of `_rate_phase_boundary_max_step` (`src/aragog/solver/entropy_solver.py`) with one cell, consider a cell with solidus entropy $S_{\mathrm{sol}} = 1000.0\ \mathrm{J\,kg^{-1}\,K^{-1}}$, stiff-zone half-width $\delta = 50.0\ \mathrm{J\,kg^{-1}\,K^{-1}}$, boundary distance $d_i = 2.4e-11\ \mathrm{J\,kg^{-1}\,K^{-1}}$ after landing on the solidus, and cooling rate $\dot{S}_i = -0.05\ \mathrm{J\,kg^{-1}\,K^{-1}\,yr^{-1}}$. The effective distance is $d_{\mathrm{eff},i} = \max(2.4e-11,\; 25.0) = 25.0\ \mathrm{J\,kg^{-1}\,K^{-1}}$, giving $\Delta t_{\max} = 0.1 \times 25.0 / 0.05 = 50.0\ \mathrm{yr}$ instead of collapsing to the $1.0\ \mathrm{yr}$ floor. Once that cell cools to $S_i = 980.0\ \mathrm{J\,kg^{-1}\,K^{-1}}$ (below the solidus inside the stiff zone) at $\dot{S}_i = -0.005\ \mathrm{J\,kg^{-1}\,K^{-1}\,yr^{-1}}$, the upper bound $t_{\max}$ relaxes to $\infty$ and $\Delta t_{\max} = 0.1 \times 25.0 / 0.005 = 500.0\ \mathrm{yr}$; once it cools below $S_{\mathrm{sol}} - \delta = 950.0\ \mathrm{J\,kg^{-1}\,K^{-1}}$ ($S_i = 940.0\ \mathrm{J\,kg^{-1}\,K^{-1}}$), no phase boundary lies ahead ($t_{c,i} = \infty$) and $\Delta t_{\max} = \infty$.

The controller enforces four bounds and regime transitions:

- In a partially molten or super-solidus mantle ($\max_i(S_i - S_{\mathrm{sol},i}) > 0$), the segment upper bound is $t_{\max} = L$ and the lower bound is $t_{\min} = 1.0\ \mathrm{yr}$, with CVODE using the caller's `rtol` and `atol`.
- In a fully sub-solidus mantle ($\max_i(S_i - S_{\mathrm{sol},i}) \le 0$, where the bottom cell also counts with the solidus at the CMB pressure), the upper bound relaxes to $t_{\max} = \infty$ (`np.inf`). A cooling cell has no phase boundary ahead; a heating cell still has the solidus ahead, and the sub-items below say how it sets the step.
    - A cell within $\delta$ of the solidus that heats ($\dot{S}_i > 0$) still has the solidus ahead. Its time to the solidus $t_{c,i}$ uses a distance of at least $0.5\,\delta$ and a rate of at least the rate floor.
    - The cell with the smallest $t_{c,i}$ sets `max_step` to $0.1\,t_{c,i}$, at least $1\ \mathrm{yr}$.
    - The progress root ends the segment at the latest once the heating cell has moved $0.5\,\delta$.
    - The `solidus` root ends it earlier if a cell passes its solidus first (by $10^{-6}\,\delta$), so the next segment starts mushy, with the ceiling $L$ and the caller's tolerances.
    - In every segment that starts with $\max_i(S_i - S_{\mathrm{sol},i}) \le 0$, `EntropySolver._solve_cvode_segments` tightens the segment relative tolerance to $\min(\mathtt{rtol},\; 10^{-9})$ and the physical absolute tolerance to at most $10^{-8}$ in the unit of each state entry ($\mathrm{J\,kg^{-1}\,K^{-1}}$ for entropy, $\mathrm{K}$ for a temperature; `atol = np.minimum(caller_atol, 1e-8 / state_scale)`). A tighter caller tolerance is kept. A looser one, also from a retry that raises `rtol` or the absolute-tolerance scale, does not loosen these segments.
    - With these tolerances the sub-solidus controller case V3-R4 on the CI test table in [Numerical verification](../Validation/numerics.md#phase-boundary-rate-controller-verification) stays inside $1.3 \times 10^{-4}\ \mathrm{K}$ without the $100\ \mathrm{yr}$ ceiling. V3-R4 has no segment that starts with a cell heating within $\delta$ of the solidus. The case [Heated sub-solidus segment that ends at the solidus](../Validation/numerics.md#heated-sub-solidus-segment-that-ends-at-the-solidus) checks one that reaches the solidus; a heated cell that stays below its solidus, within $0.5\,\delta$ of it, can be outside the $1.3 \times 10^{-4}\ \mathrm{K}$ bound at rtol $10^{-9}$ (the known limit of that case).
- When `phase_boundary_cap = 'rate'` is used with a loose caller tolerance (`rtol > 1e-7`), `EntropySolver` logs one `WARNING` because loose local-truncation-error control degrades segment-boundary accuracy.
- When `rate` is selected on non-CVODE integrators (`Radau`, `BDF`) or `core_bc = 'gradient'`, the solver falls back to the $1.0\ \mathrm{yr}$ fixed step cap and logs one message (`INFO` when `rate` is the default, `WARNING` when explicitly configured).

**Where this is checked.** The controller and its accuracy bounds are checked in `tests/test_phase_boundary_cap.py` and in [Numerical verification](../Validation/numerics.md).

### How the limit follows the state inside a segment

Why can the solver keep taking short steps long after a sudden change? In a coupled run, a new surface flux or a new mesh makes the rates high at the call start, so the first limit is often $1\ \mathrm{yr}$. The segment roots above look at how far a cell has moved, not at its rate. The rates can therefore fall long before the next root ends the segment. In a call whose first limit is below $90\ \mathrm{yr}$, the solver also reads the rates between the roots (`_StepLimit` in `src/aragog/solver/entropy_solver.py`). It uses four quantities, all in years:

- $H$ is the limit at the call start or at the last segment end that one of the roots above caused.
- $c$ is the present limit.
- $t_e$ is the time of the call start, of the last such segment end or of the last fall, whichever is latest. A raise leaves it as it is.
- $h(t)$ is $0.1 \min_i t_{c,i}$ of the present state, without the lower bound of $1\ \mathrm{yr}$.

**When the limit rises.** The selected upper bound $L$ also limits increases between events. While $c < 0.9L$, the solver calculates

$$
R(t) = \min\!\left(h(t),\; \frac{t - t_e}{400},\; L\right).
$$

Once $R$ reaches $2c$, or $0.99L$ if that is less, a new segment starts with $c = R$. The term $(t - t_e)/400$ keeps the limit small soon after a sudden change, because the error of the temperature grows with the step.

**When the limit falls.** When $h(t)$ drops to half of a raised limit, a new segment starts with $c = \max(H, h)$. $H$ stays as it is, and $t_e$ is set to this time.

**Example.** Take the default $L = 100\ \mathrm{yr}$, $H = 1\ \mathrm{yr}$ and a state that soon permits $100\ \mathrm{yr}$. The limit doubles at $800$, $1600$, $3200$, $6400$, $12\,800$ and $25\,600\ \mathrm{yr}$ and reaches $99\ \mathrm{yr}$ at $39\,600\ \mathrm{yr}$. A call of $100\ \mathrm{kyr}$ takes about $3600$ steps in place of $100\,000$.

The update has these bounds:

- A new limit outside $[H,L]$ stops the run with a `RuntimeError`.
- The first limit must be below $90\ \mathrm{yr}$ to activate updates between events. This threshold stays fixed so that a larger $L$ does not activate extra events in calls that start at or above $90\ \mathrm{yr}$. For example, with $L = 1000\ \mathrm{yr}$, a first limit of $91\ \mathrm{yr}$ stays in force until the next event or the end of the call.
- A call without a raise takes the same steps as without the update. When another root lies in the same step as a possible raise, CVODE searches for both, and the time of that root can change by about $10^{-11}\ \mathrm{yr}$.
- When $\mathrm{d}S/\mathrm{d}t$ cannot be evaluated at the call start or at a root above, that segment starts at $1\ \mathrm{yr}$ and the solver logs a warning. A step at which it cannot be evaluated permits no raise and no fall; the solver logs this once. If it fails only for some steps, the next step with a value can raise the limit again. If it fails while a raise or a fall is applied, the limit goes back to $H$. If it fails for the rest of the call, the limit stays as it is.
- A fault of the core-mantle boundary closure or of the mixing-length diffusivity is not such a failure: it ends the call.
- The solver reads the rates at the end of each step, so a term that changes and returns within one step can stay unseen, and one that repeats with the length of a step looks constant. Every solver that sets its step from an error estimate has this limit. In a call only the radioactive heating depends on the time itself, and the shortest half-life in the supplied configurations is $7 \times 10^5\ \mathrm{yr}$.
- Inside the stiff zone $h$ counts a distance of at least $\delta/2$, so it does not see a much narrower layer in which the cooling slows down. Such a layer can be passed in one step, with or without the update ([measured limit](../Validation/numerics.md#crossing-a-phase-boundary-after-the-limit-has-grown)).

#### Why the solver keeps order 2 at the limit

How can a constant limit hurt the accuracy? CVODE chooses the order that permits the longest step. When the limit is far below the steps that both orders permit, this choice says nothing about the error, and at the same step order 1 has the larger error. CVODE also applies a new order only together with a new step size. When all steps are as long as the limit, round-off therefore decides which order the run keeps.

While a raised limit is active, the solver removes this chance (`keep_high_order` in `src/aragog/solver/cvode.py`). It acts during each step, before CVODE chooses the next one:

- **While a step is as long as the limit**, the solver lowers the limit by 1 part in $10^6$. If CVODE then asks for order 2, it also gets a new step size, so the new order takes effect.
- **At order 2 and at the limit**, CVODE keeps its order and its step until a step fails. CVODE still tests the error of every step. Shorter steps follow the ordinary rules.

**Where this is checked.** See [Steps after a sudden change of the state](../Validation/numerics.md#steps-after-a-sudden-change-of-the-state), which also shows the errors without the change of order, and [Crossing a phase boundary after the limit has grown](../Validation/numerics.md#crossing-a-phase-boundary-after-the-limit-has-grown).

### What the default trades

`rate` is the default because it keeps long runs from stalling near the solidus.
Without the distance floor, a cell that starts a segment almost on its solidus limits the step to $1\ \mathrm{yr}$ for as long as it stays there.
In the 100-node `rheo_on` validation case, one such interval near $96\ \mathrm{Myr}$ takes 459 767 steps with $1\ \mathrm{yr}$ steps and 4598 steps with the floor.
The price is accuracy close to the solidus.
In the sub-solidus check on the CI test table, the run takes 1033 steps with the rules and 3690 without them; its error against a run with $1\ \mathrm{yr}$ steps is $7.50 \times 10^{-5}\ \mathrm{K}$ with the rules and $3.10 \times 10^{-5}\ \mathrm{K}$ without them, inside the bound of $1.3 \times 10^{-4}\ \mathrm{K}$.
In the slow-landing check the run takes 224 steps with the rules and 272 without them, for an error of $3.23 \times 10^{-5}$ against $2.78 \times 10^{-5}\ \mathrm{K}$.
With the CVODE defaults for the [Newton iteration](cvode_jax.md#newton-settings), the error with the rules is 2.8 times smaller, $1.16 \times 10^{-5}\ \mathrm{K}$ in the same number of steps, because the error of the iteration then cancels part of the error of the time steps: a setup of the linear solver on every step gives $3.23 \times 10^{-5}\ \mathrm{K}$ by itself, and neither a smaller convergence coefficient nor a new Jacobian on every step changes that value.
In the 96 Myr interval the end temperature at rtol $10^{-9}$ differs by up to $8.4 \times 10^{-4}\ \mathrm{K}$ from the run with $1\ \mathrm{yr}$ steps; at rtol $10^{-10}$ to $10^{-12}$ the difference is at most $4.3 \times 10^{-6}\ \mathrm{K}$.
In the coupled case that crosses the solidus, `T_magma` ends $1.0 \times 10^{-3}\ \mathrm{K}$ from a strict reference, against $7.5 \times 10^{-4}\ \mathrm{K}$ without the rules near and below the solidus.
There the run also takes 9.7 % more steps.
[Numerical verification](../Validation/numerics.md#full-solidification-without-solver-stalling) states both as known limits ([coupled case through the solidus](../Validation/numerics.md#coupled-planetary-evolution-crossing-the-solidus-into-the-solid-regime)).

## Melt levels of the lowest cell

How can a caller get states inside the time in which the base of the mantle freezes, when 1 call can jump over all of it?
With `energy.cmb_transition_levels = n` a call ends when the melt fraction of the lowest cell reaches the next of $n + 1$ equally spaced levels.
The caller starts the next call from this state and so follows the freezing in small parts.

The melt fraction of the lowest cell, $x$, is linear in entropy between the solidus and the liquidus:

$$
x = \frac{S_0 - S_\mathrm{sol}}{S_\mathrm{liq} - S_\mathrm{sol}},
$$

with $S_0$ the entropy of the lowest cell and $S_\mathrm{sol}$ and $S_\mathrm{liq}$ the solidus and liquidus entropy at the pressure of its centre, all in $\mathrm{J\,kg^{-1}\,K^{-1}}$.
$x$ is above 1 in a melt hotter than the liquidus and below 0 in a solid colder than the solidus.

The levels are $k/n$, with $k$ from $n$ (the liquidus) to 0 (the solidus).
At the call start the solver takes the highest level that lies more than 0.002 of an interval, $0.002/n$, below $x$.
The distance keeps a call that starts on a level from ending at once.
The root function is

$$
g = S_0(t) - \left[S_\mathrm{sol} + \frac{k}{n}\,(S_\mathrm{liq} - S_\mathrm{sol})\right].
$$

It is positive at the call start and crosses zero when the cell reaches the level.

**Example.** With $n = 32$ a lowest cell at $x = 0.60$ has the next level at $19/32 = 0.594$.
When the call ends there, the next call starts at 0.594 and ends at $18/32 = 0.5625$ at the latest.

What the caller can rely on:

- The end lies on the level, to 0.002 of an interval.
- A level that the solver cannot place in time is passed. CVODE finds a stop only to $2.2 \times 10^{-14}$ of the model time: $2 \times 10^{-7}$ yr at 10 Myr and $10^{-4}$ yr at 4.5 Gyr. When the cell falls more than 0.002 of an interval in that time, at the mean rate of the call, the level cannot end the call. The solver then writes a warning and solves the call again from its start, with the next lower level. So no state is given for this level. When no lower level can end the call, it has the same result as with `cmb_transition_levels = 0`. The older the planet, the smaller the excess temperature of the lowest cell that gives such a fast fall. The integrator steps of each repeat count for `solver.max_steps_per_call`.
- `SolverOutput.dt_actual` is then shorter than the time asked for, and `SolverOutput.cmb_melt_level` holds the level. When the cell reaches the level just at the end of the call, `dt_actual` equals the time asked for. The level is NaN when the call failed, when nothing stopped it, or when it stopped elsewhere.
- The step caps and the EOS floor stay active, and the first stop reached ends the call. A cap or the floor at most 0.002 of an interval above the level set at the call start also gives this level, because the next call passes it. A level that was passed for its speed is not given.
- A call that nothing stopped and that ends at most 0.002 of an interval above a level also makes the next call pass this level. Its state then stands for the level, but `cmb_melt_level` stays NaN. Neighbouring states are at most $1.004/n$ apart while the cell freezes and no level is passed for its speed.
- A cell that melts passes the levels without a stop. The level is set once, at the call start, so a cell that melts and freezes again inside 1 call stops first at this level. After a cell has melted, the next call starts at its new, larger $x$, so the levels below this $x$ end calls a second time. A new mesh with another pressure at the lowest cell can raise $x$ in the same way.
- A call that runs to the time asked for before it reaches a level has the same steps and the same result as with `cmb_transition_levels = 0`.

The levels say how far the lowest cell has frozen. The solver sets no time at which the mantle closes off the core, because no source gives the melt fraction for it.

**Where this is checked.** The [times of the melt levels](../Validation/numerics.md#times-of-the-melt-levels-of-the-lowest-cell) are compared with a closed form. `tests/test_cmb_transition_levels_solve.py` also runs calls that end at a cap next to a level, fail, are repeated or are refused for the EOS floor, and calls at 1 Myr to 4.5 Gyr whose lowest cell falls through its levels within $10^{-3}$ yr.

## Cross-references

- [How-to: phi_step_cap](../How-to/phi-step-cap.md): config recipe and tuning advice.
- [Heat transport](heat_transport.md): the mushy-zone smoothing that motivates the cap.
- [CVODE and JAX](cvode_jax.md): the integrator family the rootfn is registered with.
- [Energy equation](energy_equation.md#phase-aware-step-size-control): phase-boundary step-size control and accuracy table.

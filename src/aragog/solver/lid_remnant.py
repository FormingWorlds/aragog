"""Cold remnants of an opened lid: their number, time and heat, and the loss of a lid."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger('fwl.' + __name__)

# Largest change of the top cell by the cold heat of a lost lid [K].
LOST_LID_KELVIN = 5.0


class RemnantLedger:
    """Accepted states whose lid is a remnant outside the family of heat profiles.

    A lid is lost where a remnant begins, whatever its cover was before. The surface balance then
    has no lid that holds the heat, which stays in the lid energy outside every profile. The call
    ends at the first state where this heat would change the temperature of the top cell by more
    than ``LOST_LID_KELVIN``. The heat capacity of the cell falls as it freezes, so the state with
    the largest heat is not always the one with the largest change.

    A remnant at the first state goes on from the call before where that call or a restart gives
    its heat (``_lid_start_remnant``). It is not counted again and adds only what it gains, so the
    sums over a run do not depend on the number of calls.

    Attributes
    ----------
    nodes : int
        Number of remnant states in the call.
    time : float
        Their time [yr], by the trapezoidal rule between accepted states.
    heat : float
        Heat outside the profile of the remnant at the last state [J/m²], its largest value since
        it began; 0 without a remnant there.
    gained : float
        Heat that the remnants gained in the call [J/m²], each above its largest value before.
    losses : list of dict
        Largest ``heat`` outside the profile [J/m²] and description of each lost lid.
    """

    def __init__(self, solver):
        self.s = solver
        self.nodes, self.time, self.gained = 0, 0.0, 0.0
        self.heat = getattr(solver, '_lid_start_remnant', 0.0)
        self.losses = []
        self.now = {'since': 'before the call'}  # the present remnant
        self.prev = None
        self.cover = solver._lid_seed

    def add(self, t, y, heat, cover) -> None:
        """Book states ``y`` at times ``t`` [yr] with ``heat`` [J/m²] outside the profile, or 0.

        Raises
        ------
        LostLidError
            At the first remnant whose heat is above the limit.
        """
        on, kelvin = heat > 0.0, self._kelvin(y, heat)
        before = np.r_[self.cover, cover[:-1]]
        for k in range(t.size):
            if not on[k]:
                self.heat = 0.0
                continue
            if self.heat == 0.0:
                self.now = {'since': f'at t={t[k]:.6e} yr, after a cover of {before[k]:.4g}'}
                self.losses.append(self.now)
            if not kelvin[k] <= LOST_LID_KELVIN:
                from aragog.solver.entropy_solver import LostLidError

                text = self._describe(t[k], y[:, k], heat[k], kelvin[k], self.now['since'])
                raise LostLidError(f'sub-grid lid: {text}; the limit is {LOST_LID_KELVIN:g} K')
            if heat[k] > self.heat:
                self.gained += float(heat[k]) - self.heat
                self.heat = float(heat[k])
                self.now.update(heat=self.heat, node=k)
        for loss in self.losses:
            if (k := loss.pop('node', None)) is not None:
                loss['text'] = self._describe(t[k], y[:, k], heat[k], kelvin[k], loss['since'])
        self.cover = cover[-1]
        self.nodes += int(on.sum())
        if self.prev is not None:
            t, on = np.r_[self.prev[0], t], np.r_[self.prev[1], on]
        self.time += float(np.trapezoid(on.astype(float), t))
        self.prev = t[-1], on[-1]

    def _kelvin(self, y, heat):
        """Change of the top cell [K] by the ``heat`` [J/m²] outside the profile at each state."""
        s, on, kelvin = self.s, heat > 0.0, np.zeros(heat.size)
        if on.any():
            S = np.array([s._stag_entropy(state)[-1] for state in y[:, on].T])
            # The blend of the solid and melt tables has no heat of melting.
            cp = s.entropy_eos.heat_capacity(np.full(S.size, s._P_stag_flat[-1]), S)
            kelvin[on] = heat[on] * s._lid_area / (s._mass_flat[-1] * np.ravel(cp))
        return kelvin

    def _describe(self, t, y, heat, kelvin, since) -> str:
        """The remnant with ``heat`` [J/m²] at the state ``y``, and the loss of its lid."""
        s = self.s
        s._dSdt_single(float(t), y)
        ev = s._lid_last
        return (
            f'a cold lid of {ev.delta:.6g} m is lost {since}: at t={t:.6e} yr '
            f'{heat:.6g} J/m² of its heat stay outside every profile, {kelvin:.4g} K of the top '
            f'cell of {s._lid_h_top:.6g} m, at a surface temperature of {ev.surf.T_s:.6g} K and '
            f'a net loss of {ev.rates.F_top:.6g} W/m²'
        )

    def report(self, sol, t, surface_heat) -> None:
        """Write the ledger and the last cover to the solution of the call to ``t`` [yr] and the
        ledger to the log; ``surface_heat`` [J] is the heat through the surface in the call,
        positive into the mantle."""
        sol.setdefault('lid_cover', float(self.cover))  # lid_events sets it from the end state
        sol.lid_remnant_nodes, sol.lid_remnant_time = self.nodes, self.time
        sol.lid_remnant_heat = self.heat
        sol.lid_lost, sol.lid_lost_heat = len(self.losses), self.gained
        for loss in self.losses:
            text = loss['text']
            if surface_heat:  # 0 in a call of length 0
                share = abs(loss['heat'] * self.s._lid_area / surface_heat)
                text += f'; {share:.3g} of the heat lost in the call'
            logger.warning('sub-grid lid: %s', text)
        if self.nodes:
            logger.warning(
                'sub-grid lid: a cold remnant below open melt lies outside the heat profiles '
                'at %d accepted states of the call to t = %.6e yr, for %.6g yr, and gains '
                '%.6g J/m² of heat outside the profile',
                self.nodes,
                t,
                self.time,
                self.gained,
            )

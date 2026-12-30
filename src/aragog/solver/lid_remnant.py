"""Cold remnants of an opened lid: their number, time and heat, and the loss of a closed lid."""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger('fwl.' + __name__)

# Largest change of the top cell by the cold heat of a lost closed lid [K].
LOST_LID_KELVIN = 5.0
# A lid with a cover above this is closed [-].
LOST_LID_COVER = 0.5


class RemnantLedger:
    """Accepted states whose lid is a remnant outside the family of heat profiles.

    A closed lid is lost at a remnant whose accepted state before has a cover above
    ``LOST_LID_COVER``; before the first state of a call this is the saved cover. The surface
    balance then has no closed surface that holds the heat, which stays in the lid energy
    outside every profile. The loss ends the call where this heat would change the temperature
    of the top cell by more than ``LOST_LID_KELVIN``.

    Attributes
    ----------
    nodes : int
        Number of remnant states in the call.
    time : float
        Their time [yr], by the trapezoidal rule between accepted states.
    heat : float
        Largest heat outside the profile [J/m²].
    losses : list of tuple
        Heat outside the profile [J/m²] and description of each lost closed lid.
    """

    def __init__(self, solver):
        self.s = solver
        self.nodes, self.time, self.heat = 0, 0.0, 0.0
        self.losses = []
        self.prev = None
        self.cover = solver._lid_seed

    def add(self, t, y, heat, cover) -> None:
        """Book states ``y`` at times ``t`` [yr] with ``heat`` [J/m²] outside the profile, or 0.

        Raises
        ------
        LostLidError
            At a lost closed lid whose heat is above the limit.
        """
        on = np.asarray(heat > 0.0, dtype=float)
        before = np.r_[self.cover, cover[:-1]]
        for k in np.flatnonzero((on > 0.0) & ~(before <= LOST_LID_COVER)):
            self._lose(float(t[k]), y[:, k], float(heat[k]))
        self.cover = cover[-1]
        self.nodes += int(on.sum())
        self.heat = max(self.heat, float(heat.max()))
        if self.prev is not None:
            t, on = np.r_[self.prev[0], t], np.r_[self.prev[1], on]
        self.time += float(np.trapezoid(on, t))
        self.prev = t[-1], on[-1]

    def _lose(self, t, y, heat) -> None:
        """Book one lost closed lid, or end the call above the limit."""
        s = self.s
        s._dSdt_single(t, y)
        ev = s._lid_last
        # The blend of the solid and melt tables has no heat of melting.
        cp = float(s.entropy_eos.heat_capacity(s._P_stag_flat[-1], ev.S_f))
        kelvin = heat * s._lid_area / (s._mass_flat[-1] * cp)
        text = (
            f'a closed lid of {ev.delta:.6g} m is lost at t={t:.6e} yr: {heat:.6g} J/m² of its '
            f'heat stay outside every profile, {kelvin:.4g} K of the top cell of '
            f'{s._lid_h_top:.6g} m, at a surface temperature of {ev.surf.T_s:.6g} K and a net '
            f'loss of {ev.rates.F_top:.6g} W/m²'
        )
        if not kelvin <= LOST_LID_KELVIN:
            from aragog.solver.entropy_solver import LostLidError

            raise LostLidError(f'sub-grid lid: {text}; the limit is {LOST_LID_KELVIN:g} K')
        self.losses.append((heat, text))

    def report(self, sol, t, surface_heat) -> None:
        """Write the ledger and the last cover to the solution of the call to ``t`` [yr] and the
        ledger to the log; ``surface_heat`` [J] is the heat through the surface in the call,
        positive into the mantle."""
        sol.setdefault('lid_cover', float(self.cover))  # lid_events sets it from the end state
        sol.lid_remnant_nodes, sol.lid_remnant_time = self.nodes, self.time
        sol.lid_remnant_heat = self.heat
        sol.lid_lost, sol.lid_lost_heat = len(self.losses), sum(q for q, _ in self.losses)
        for heat, text in self.losses:
            if surface_heat:  # 0 in a call of length 0
                share = abs(heat * self.s._lid_area / surface_heat)
                text += f'; {share:.3g} of the heat lost in the call'
            logger.warning('sub-grid lid: %s', text)
        if self.nodes:
            logger.warning(
                'sub-grid lid: a cold remnant below open melt lies outside the heat profiles '
                'at %d accepted states of the call to t = %.6e yr, for %.6g yr; largest heat '
                'outside the profile %.6g J/m²',
                self.nodes,
                t,
                self.time,
                self.heat,
            )

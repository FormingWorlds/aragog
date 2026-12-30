"""Cold remnants of an opened lid: their number, time and heat, and the loss of a lid."""

from __future__ import annotations

import logging

import numpy as np

from aragog.lid_balance import REMNANT_COVER

logger = logging.getLogger('fwl.' + __name__)

# Largest change of the top cell by the cold heat of a lost lid [K].
LOST_LID_KELVIN = 5.0


class RemnantLedger:
    """Accepted states whose lid is a remnant outside the family of heat profiles.

    A lid is lost where a remnant begins, whatever its cover was before. The surface balance then
    has no lid that holds the heat, which stays in the lid energy outside every profile. The call
    ends where the largest heat of a remnant would change the temperature of the top cell by more
    than ``LOST_LID_KELVIN``. A remnant at the first state goes on from the call before, and is
    not counted again, where the saved cover is one of a remnant, up to ``REMNANT_COVER``.

    Attributes
    ----------
    nodes : int
        Number of remnant states in the call.
    time : float
        Their time [yr], by the trapezoidal rule between accepted states.
    heat : float
        Largest heat outside the profile [J/m²].
    losses : list of dict
        Largest ``heat`` outside the profile [J/m²] and description of each lost lid.
    """

    def __init__(self, solver):
        self.s = solver
        self.nodes, self.time, self.heat = 0, 0.0, 0.0
        self.losses = []
        self.prev = None
        self.cover = solver._lid_seed
        self.on = self.cover <= REMNANT_COVER
        self.now = {'heat': 0.0, 'since': 'before the call'}

    def add(self, t, y, heat, cover) -> None:
        """Book states ``y`` at times ``t`` [yr] with ``heat`` [J/m²] outside the profile, or 0.

        Raises
        ------
        LostLidError
            Where the heat of a remnant is above the limit.
        """
        on = heat > 0.0
        new = on & ~np.r_[self.on, on[:-1]]
        before = np.r_[self.cover, cover[:-1]]
        number = np.cumsum(new)  # 0 for a remnant that began in an earlier chunk or call
        for i in np.unique(number[on]):
            nodes = np.flatnonzero(on & (number == i))
            if i:
                since = f'at t={t[nodes[0]]:.6e} yr, after a cover of {before[nodes[0]]:.4g}'
                self.now = {'heat': 0.0, 'since': since}
                self.losses.append(self.now)
            k = nodes[np.argmax(heat[nodes])]
            if heat[k] > self.now['heat']:
                self._grow(float(t[k]), y[:, k], float(heat[k]))
        self.cover, self.on = cover[-1], on[-1]
        self.nodes += int(on.sum())
        self.heat = max(self.heat, float(heat.max()))
        if self.prev is not None:
            t, on = np.r_[self.prev[0], t], np.r_[self.prev[1], on]
        self.time += float(np.trapezoid(on.astype(float), t))
        self.prev = t[-1], on[-1]

    def _grow(self, t, y, heat) -> None:
        """Take a new largest heat of the present remnant, or end the call above the limit."""
        s = self.s
        s._dSdt_single(t, y)
        ev = s._lid_last
        # The blend of the solid and melt tables has no heat of melting.
        cp = float(s.entropy_eos.heat_capacity(s._P_stag_flat[-1], ev.S_f))
        kelvin = heat * s._lid_area / (s._mass_flat[-1] * cp)
        text = (
            f'a cold lid of {ev.delta:.6g} m is lost {self.now["since"]}: at t={t:.6e} yr '
            f'{heat:.6g} J/m² of its heat stay outside every profile, {kelvin:.4g} K of the top '
            f'cell of {s._lid_h_top:.6g} m, at a surface temperature of {ev.surf.T_s:.6g} K and '
            f'a net loss of {ev.rates.F_top:.6g} W/m²'
        )
        if not kelvin <= LOST_LID_KELVIN:
            from aragog.solver.entropy_solver import LostLidError

            raise LostLidError(f'sub-grid lid: {text}; the limit is {LOST_LID_KELVIN:g} K')
        self.now.update(heat=heat, text=text)

    def report(self, sol, t, surface_heat) -> None:
        """Write the ledger and the last cover to the solution of the call to ``t`` [yr] and the
        ledger to the log; ``surface_heat`` [J] is the heat through the surface in the call,
        positive into the mantle."""
        sol.setdefault('lid_cover', float(self.cover))  # lid_events sets it from the end state
        sol.lid_remnant_nodes, sol.lid_remnant_time = self.nodes, self.time
        sol.lid_remnant_heat = self.heat
        sol.lid_lost, sol.lid_lost_heat = len(self.losses), sum(x['heat'] for x in self.losses)
        for loss in self.losses:
            text = loss['text']
            if surface_heat:  # 0 in a call of length 0
                share = abs(loss['heat'] * self.s._lid_area / surface_heat)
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

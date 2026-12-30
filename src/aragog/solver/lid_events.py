"""Stop at a fold of the surface balance and continue on the other stable branch."""

from __future__ import annotations

import logging

import numpy as np

from aragog.lid_balance import LidFluxError

logger = logging.getLogger('fwl.' + __name__)
MAX_LID_EVENTS = 32


class LidEvents:
    """Track one stable cover per integration segment of a permanent lid.

    Parameters
    ----------
    solver
        Entropy solver with an exposed melt and a common surface temperature.
    scales
        Conversion of solver time and state to years and physical units.
    """

    def __init__(self, solver, scales):
        self.s = solver
        self.scales = scales
        self.events = []

    def surface(self, t, y):
        """Return the surface balance at a dimensionless time and state."""
        sc = self.scales
        self.s._dSdt_single(t * sc.t_ref, y * sc.state_scale + sc.state_offset)
        return self.s._lid_last.surface

    def start(self, t, y):
        """Select a stable branch from the initial cover before building the Jacobian."""
        initial = self.surface(t, y)
        if not initial.margin > 0.0:
            raise LidFluxError('No stable lid cover at the start of the call')
        logger.info('Lid cover at the call start %.4f, saved %.4f', initial.w, self.s._lid_seed)
        self.s._lid_side = int(initial.side)

    def __call__(self, t, y):
        """Return the signed deficit at the extremum, positive beyond the fold."""
        return -float(self.surface(t, y).margin)

    def switch(self, t, y):
        """Change only the algebraic surface, leaving the thermal state untouched."""
        if len(self.events) >= MAX_LID_EVENTS:
            raise RuntimeError(f'More than {MAX_LID_EVENTS} lid folds in one call')
        old = self.surface(t, y)
        self.s._lid_side *= -1
        new = self.surface(t, y)
        if not new.margin > 0.0:
            raise LidFluxError('No stable lid cover remains at the surface transition')
        self.events.append((float(t * self.scales.t_ref), float(old.w), float(new.w)))

    def advance(self, run, start, y, end, nodes, refresh=None):
        """Integrate to each fold and keep both fluxes at its time.

        Parameters
        ----------
        run
            Integrate one segment, with the lid root reserved for the fold.
        start, end
            Dimensionless times of the interval.
        y
            Initial state in solver units.
        nodes
            Stream of quadrature nodes and checks shared by all segments.
        refresh
            Rebuild the callbacks that capture the branch, when present.

        Returns
        -------
        OptimizeResult
            Joined solution with one output state per transition and both covers.
        """
        parts = []
        while True:
            res = run(start, y)
            nodes.close()
            if not res.get('lid_handover'):
                break
            res.lid_handover = False
            start, y = float(res.t[-1]), res.y[:, -1]
            self.switch(start, y)
            if refresh is not None:
                refresh()
            if end - start <= 1e-12 * abs(end):
                nodes.add(start, y)
                nodes.close()
                break
            parts.append(res)
        if parts:
            _join(parts, res)
        res.lid_events = tuple(self.events)
        if res.status >= 0:
            final = self.surface(res.t[-1], res.y[:, -1])
            if not final.margin >= 0.0:
                raise LidFluxError('The final lid cover lies beyond a fold')
            res.lid_cover = float(final.w)
        return res


def _join(parts, last):
    """Include all completed segments in the output and solver statistics."""
    last.t = np.concatenate([*(r.t[:-1] for r in parts), last.t])
    last.y = np.concatenate([*(r.y[:, :-1] for r in parts), last.y], axis=1)
    for name in ('nfev', 'njev', 'nlu', 'cvode_nst', 'cvode_nfe', 'cvode_nje'):
        if name in last:
            last[name] += sum(r.get(name, 0) for r in parts)
    if 'segments' in last:
        last.segments = [seg for r in (*parts, last) for seg in r.segments]

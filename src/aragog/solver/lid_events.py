"""Stop at a fold of the surface balance and continue on the other stable branch."""

from __future__ import annotations

import logging

import numpy as np

from aragog.config.boundary import check_surface_temperature
from aragog.lid_balance import LidFluxError, LidRangeError

logger = logging.getLogger('fwl.' + __name__)
MAX_LID_EVENTS = 32


def surface_range_margin(temperature, reference, limits):
    """Return how far a surface lies inside its range around the atmosphere column.

    Parameters
    ----------
    temperature, reference : float
        Surface temperature and that of the column [K].
    limits : tuple of float
        Largest cooling and warming relative to ``reference`` [1].

    Returns
    -------
    float
        Distance to the nearer limit relative to ``reference`` [1], negative outside the range.
    """
    change = (temperature - reference) / reference
    return min(limits[0] + change, limits[1] - change)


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
        self.reference, self.limits = solver._lid_surface_range()
        check_surface_temperature(self.reference)
        self.stopped = False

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
        if self.temperature_margin() <= 0.0:
            raise LidRangeError(
                f'The lid surface starts outside the temperature range of the atmosphere column: '
                f'{self.s._lid_last.surf.T_s:.6g} K, column {self.reference:.6g} K'
            )

    def temperature_margin(self):
        """Return the distance of the surface from the range of its column [1]."""
        if self.limits is None:
            return np.inf
        temperature = float(self.s._lid_last.surf.T_s)
        if not np.isfinite(temperature):
            raise LidFluxError('The lid needs a finite surface temperature')
        return surface_range_margin(temperature, self.reference, self.limits)

    def __call__(self, t, y):
        """Stop at the first zero of the cover or temperature margin."""
        fold = float(self.surface(t, y).margin)
        return -min(fold, self.temperature_margin())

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
        """Integrate to each fold and keep both fluxes at its time, up to a temperature limit.

        Parameters
        ----------
        run
            Integrate one segment, with the lid root reserved for the fold and the limit.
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
            ``lid_surface_stop`` is True where it ends at a temperature limit.

        Raises
        ------
        LidRangeError
            For a limit less than 100 floating-point spacings of the dimensionless time after
            ``start``.
        LidFluxError
            For a final state beyond a fold, or beyond a limit that did not end the call.
        """
        parts, first = [], start
        while True:
            res = run(start, y)
            nodes.close()
            if not res.get('lid_handover'):
                break
            res.lid_handover = False
            start, y = float(res.t[-1]), res.y[:, -1]
            fold = float(self.surface(start, y).margin)
            if self.temperature_margin() <= fold:
                self.stopped = True
                break
            self.switch(start, y)
            if refresh is not None:
                refresh()
            self.stopped = self.temperature_margin() <= 0.0
            if self.stopped or end - start <= 1e-12 * abs(end):
                nodes.add(start, y)
                nodes.close()
                break
            parts.append(res)
        if self.stopped and start - first < 100.0 * np.spacing(abs(first)):
            raise LidRangeError('The lid surface leaves its range without a step in time')
        if parts:
            _join(parts, res)
        res.lid_events = tuple(self.events)
        res.lid_surface_stop = self.stopped
        if res.status >= 0:
            final = self.surface(res.t[-1], res.y[:, -1])
            if not final.margin >= 0.0:
                raise LidFluxError('The final lid cover lies beyond a fold')
            if not self.stopped and self.temperature_margin() < 0.0:
                raise LidFluxError(
                    'The final lid surface lies outside the atmosphere temperature range'
                )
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

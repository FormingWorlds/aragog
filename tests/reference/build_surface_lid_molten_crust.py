"""Build ``surface_lid_molten_crust.npz``: resolved references of a crust that freezes over mush.

The reference is ``Column``, a planar column of mush and rock that carries no lid and has its own
fluxes and time stepping. It shares inputs with the solver: the EOS tables, the pressure and cell
density of the structure, and the size and onset of the diffusivity floor. Its cells grow by 3 %
from the surface down. The cases are the molten 25 km shell (``shell``), whose stored values also hold a
400-node Aragog run without the lid (``mesh``), the 406 km column with 2 % melt (``deep``), the
shell with 30 % melt set below its crust at 6000 yr (``remelt``), and the shell with 2 % melt
under a 500 K equilibrium temperature on the SPIDER test tables (``live``).

``ARAGOG_LOWT_EOS_DIR=<table> PYTHONPATH=src:. python <this file> [<case> ...]`` runs the named
cases, or all of them, and keeps the stored values of the others; each takes 1 to 15 min. The
``mesh`` values take hours on a cluster and come from its row file: ``mesh=<rows.json>``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.constants import Julian_year, Stefan_Boltzmann
from scipy.integrate import BDF
from scipy.sparse import diags

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT)]

from tests.reference.surface_lid_v2_column import (  # noqa: E402
    DEEP_TIMES_YR,
    LIVE_T_EQ,
    LIVE_TIMES_YR,
    REMELT_CRUST_M,
    REMELT_TIMES_YR,
    REMELT_YR,
    shell,
)

OUT = Path(__file__).with_name('surface_lid_molten_crust.npz')
YR, K, T_EQ = Julian_year, 4.0, 255.0  # s, W/m/K, K
HEAT_SCALE = 1e10  # J/m^2 per unit of the heat lost in the last state
HEAT_TOL = 1e-4  # heat of the cells against the heat lost through the surface
TIMES_YR = np.geomspace(100.0, 24000.0, 41)


def widths(depth: float, top: float) -> np.ndarray:
    """Widths [m] of cells that fill ``depth`` [m], about ``top`` [m] wide at first and 3 % wider
    each."""
    d = top * 1.03 ** np.arange(np.ceil(np.log(1 + 0.03 * depth / top) / np.log(1.03)))
    return d * depth / d.sum()


class Column:
    """Entropy of planar cells [J/kg/K], top cell first, under a grey surface with ``T_eq`` [K];
    with ``face`` [m] a cell ends at that depth."""

    def __init__(self, eos, depth: float, top: float, face=None, T_eq: float = T_EQ):
        s = shell(101, False, eos, 1.0, depth=depth)
        z_s = s._r_basic_flat[-1] - s._r_stag_flat
        P, rho = (
            np.polynomial.Polynomial.fit(z_s, values, 3)
            for values in (s._P_stag_flat, s.state.cell_density)
        )
        self.d = widths(face or depth, top)
        if face:
            self.d = np.r_[self.d, widths(depth - face, 1.03 * self.d[-1])]
        self.z = np.r_[0.0, np.cumsum(self.d)]
        self.zc = 0.5 * (self.z[1:] + self.z[:-1])
        self.P, self.P_face, self.eos, self.T_eq = P(self.zc), P(self.z[1:-1]), eos, T_eq
        self.rho = rho(self.zc)  # cell mass over volume, as in the solver
        self.low = (self.z[1:-1] - self.zc[:-1]) / np.diff(self.zc)  # weight of the lower cell
        self.kappa = float(s.parameters.energy.kappah_floor)
        phase = s.state.phase_staggered
        self.rheo = phase._phi_rheo, phase._phi_width
        n = self.d.size
        pattern = diags([1.0] * 3, [-1, 0, 1], shape=(n + 1, n + 1)).tolil()
        pattern[n, :], pattern[n, 0], pattern[n - 1, n] = 0.0, 1.0, 0.0
        self.pattern = pattern.tocsc()

    def start(self, fraction: float):
        """Entropy ``fraction`` of the way from the solidus to the liquidus in each cell."""
        lo, hi = self.eos.solidus_entropy(self.P), self.eos.liquidus_entropy(self.P)
        return lo + fraction * (hi - lo)

    def floor(self, S_face):
        """Conductivity of the diffusivity floor to entropy [W/m per J/kg/K] at the faces: 0 in
        rock and full in melt, along a tanh of the melt fraction."""
        centre, width = self.rheo
        phi = self.eos.melt_fraction(self.P_face, S_face)
        ramp, rock, melt = (np.tanh((v - centre) / width) for v in (phi, 0.0, 1.0))
        on = np.clip((ramp - rock) / (melt - rock), 0.0, 1.0)
        rho = np.ravel(self.eos.density(self.P_face, S_face))
        return self.kappa * on * rho * np.ravel(self.eos.temperature(self.P_face, S_face))

    def surface_flux(self, T_top: float) -> float:
        """Flux [W/m^2] of the grey surface that the upper half of the top cell feeds."""
        T, c = T_top, 2.0 * K / self.d[0]
        for _ in range(60):
            f = Stefan_Boltzmann * (T**4 - self.T_eq**4) - c * (T_top - T)
            step = f / (4.0 * Stefan_Boltzmann * T**3 + c)
            T -= step
            if abs(step) < 1e-11 * T:
                break
        return c * (T_top - T)

    def rhs(self, t, y):
        """Entropy rates [J/kg/K/s] and the surface flux [HEAT_SCALE W/m^2]."""
        S = y[:-1]
        T, gap = self.eos.temperature(self.P, S), np.diff(self.zc)
        S_face = S[:-1] + self.low * np.diff(S)
        unstable = np.maximum(np.diff(S), 0.0)
        F = (K * np.diff(T) + self.floor(S_face) * unstable) / gap
        F = np.r_[self.surface_flux(T[0]), F, 0.0]
        return np.r_[np.diff(F) / (self.d * self.rho * T), F[0] / HEAT_SCALE]

    def run(self, S0, times_yr, t0_yr: float = 0.0):
        """Flux [W/m^2] and heat lost since the start [J/m^2] at ``times_yr``, and the last
        entropy. The heat of the cells must fall by the heat lost to ``HEAT_TOL``."""
        times = np.asarray(times_yr) * YR
        solver = BDF(
            self.rhs, t0_yr * YR, np.r_[S0, 0.0], times[-1],
            rtol=1e-6, atol=1e-6, jac_sparsity=self.pattern, first_step=1e-3,
        )  # fmt: skip
        flux, lost, i = [], [], 0
        while i < times.size:
            with np.errstate(
                over='ignore', invalid='ignore'
            ):  # the Jacobian of the unused state
                message = solver.step()
            assert solver.status != 'failed', message
            f = solver.dense_output()
            while i < times.size and times[i] <= solver.t:
                y = f(times[i])
                flux.append(self.surface_flux(float(self.eos.temperature(self.P[0], y[0]))))
                lost.append(HEAT_SCALE * y[-1])
                i += 1
        path = np.linspace(S0, solver.y[:-1], 2001)
        T = np.array([np.ravel(self.eos.temperature(self.P, S)) for S in path])
        heat = float(np.dot(self.d * self.rho, np.trapezoid(T, path, axis=0)))
        miss = -heat / lost[-1] - 1.0
        print(f'heat of the cells off by {miss:.1e}')
        assert abs(miss) <= HEAT_TOL
        return np.array(flux), np.array(lost), solver.y[:-1]


def main() -> None:
    """Run the cases of the command line and store them."""
    from tests.conftest import entropy_eos_copy
    from tests.test_entropy_solver_bc_dispatch_smoke import EOS_DIR
    from tests.test_surface_lid_permanent import lowt_eos

    stored = dict(np.load(OUT)) if OUT.exists() else {}
    eos = lowt_eos()
    for name in sys.argv[1:] or ['shell', 'deep', 'remelt', 'live']:
        if name.startswith('mesh='):
            rows = [r for r in json.loads(Path(name[5:]).read_text())['rows'] if r['row']]
            for key, column in (('t', 't'), ('flux', 'F_s'), ('crust', 'crust_m')):
                stored[f'mesh_{key}'] = np.array([r[column] for r in rows], dtype=float)
        elif name == 'deep':
            c = Column(eos, 4.06e5, 4.0)
            F, Q, _ = c.run(c.start(0.02), DEEP_TIMES_YR)
            stored |= {'deep_t': DEEP_TIMES_YR, 'deep_flux': F, 'deep_lost': Q}
        elif name == 'shell':
            c = Column(eos, 2.5e4, 0.0625)
            F, Q, _ = c.run(c.start(1.1), TIMES_YR)
            stored |= {'column_t': TIMES_YR, 'column_flux': F, 'column_lost': Q}
        elif name == 'live':
            c = Column(entropy_eos_copy(EOS_DIR), 2.5e4, 0.0625, T_eq=LIVE_T_EQ)
            F, Q, _ = c.run(c.start(0.02), LIVE_TIMES_YR)
            stored |= {'live_flux': F, 'live_lost': Q}
        elif name == 'remelt':
            c = Column(eos, 2.5e4, 0.0625, face=REMELT_CRUST_M)
            S = c.run(c.start(1.1), [REMELT_YR])[2]
            below = c.zc > REMELT_CRUST_M
            S[below] = c.start(0.3)[below]
            F, Q, _ = c.run(S, REMELT_TIMES_YR, REMELT_YR)
            stored |= {'remelt_flux': F, 'remelt_lost': Q}
        else:
            raise SystemExit(f'no case {name!r}: shell, deep, remelt, live or mesh=<rows.json>')
        print(name, 'stored')
        np.savez_compressed(OUT, **stored)


if __name__ == '__main__':
    main()

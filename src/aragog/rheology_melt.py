"""Viscosity of the silicate melt as a function of pressure and temperature.

``log10_melt_viscosity`` holds the only copy of the law. Both codes and PROTEUS call it. The
page ``docs/Explanations/melt_viscosity.md`` gives its sources and its limits.
``MELT_VISCOSITY_LAWS`` lists the laws that the option ``melt_viscosity`` can select.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np

from aragog.rheology import _require_x64_if_jax

MELT_VISCOSITY_DEFAULT: str = 'constant'

TEMPERATURE_MIN = 1400.0  # [K] below it the law keeps its value: it has a pole at 1000 K
DATA_PRESSURE_MAX = 1160.784e9  # [Pa] highest pressure of the simulated states

# Fit to 91 states of liquid MgSiO3 (Luo et al. 2021; Luo and Deng 2025); eta in Pa s.
_A = (-8.1295, -0.36216, 0.34437)
_B = (4.05829, 14.40374, -2.63263)
_B_LOW_PRESSURE = 2.35196
_P_SCALE, _P_DECAY = 50.0, 3.0  # [GPa]
_T_POLE = 1000.0  # [K]


def check_melt_viscosity(value: Any, const_properties: bool = False) -> None:
    """Raise ``ValueError`` unless ``value`` is a mode that fits the other settings.

    Parameters
    ----------
    value : Any
        Value of the option ``melt_viscosity``.
    const_properties : bool
        Whether the constant-property mode is on. It sets its own viscosity, so the law would
        have no effect.
    """
    modes = ('constant', *MELT_VISCOSITY_LAWS)
    if not isinstance(value, str) or value not in modes:
        raise ValueError(f'melt_viscosity must be one of {modes}, got {value!r}')
    if const_properties and value != 'constant':
        raise ValueError(
            f'melt_viscosity = {value!r} has no effect with const_properties, which sets its own '
            'viscosity'
        )


def log10_melt_viscosity(temperature: Any, pressure: Any, xp: Any = np) -> Any:
    """Decimal logarithm of the viscosity of liquid MgSiO3.

    ``ln eta = a0 + a1 x + a2 x^2 + (b0 + b1 x + b2 x^2 + b3 exp(-P / 3)) 1000 / (T - 1000)`` with
    ``x = ln(1 + P / 50)``, ``P`` in GPa, ``T`` in K and ``eta`` in Pa s.

    Parameters
    ----------
    temperature : float or array
        Temperature of the melt [K]. Below 1400 K the value at 1400 K is returned.
    pressure : float or array
        Pressure [Pa]. A negative value counts as 0.
    xp : module
        ``numpy`` (default) or ``jax.numpy``; JAX needs 64-bit precision.

    Returns
    -------
    float or array
        ``log10(eta / Pa s)`` in the precision of the inputs; NaN where an input is NaN.

    Notes
    -----
    The fit has 91 simulated states, 0 to 1160 GPa and 2200 to 14,000 K, and matches them with an
    rms factor of 1.19. The viscosity falls with temperature at every pressure up to 15,000 GPa.
    """
    _require_x64_if_jax(xp)
    p = xp.maximum(pressure, 0.0) * 1.0e-9
    x = xp.log1p(p / _P_SCALE)
    theta = 1000.0 / (xp.maximum(temperature, TEMPERATURE_MIN) - _T_POLE)
    a = _A[0] + x * (_A[1] + x * _A[2])
    b = _B[0] + x * (_B[1] + x * _B[2]) + _B_LOW_PRESSURE * xp.exp(-p / _P_DECAY)
    return (a + b * theta) / math.log(10.0)


# Laws of melt_viscosity: law(temperature [K], pressure [Pa], xp=np) -> log10(eta / Pa s).
# JAX compiles a law at its first use: do not replace an entry in a running session.
MELT_VISCOSITY_LAWS: dict[str, Callable[..., Any]] = {'mgsio3': log10_melt_viscosity}

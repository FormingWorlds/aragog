"""Utilities"""

from __future__ import annotations

from cProfile import Profile
from functools import wraps
from pathlib import Path
from pstats import SortKey, Stats
from typing import Any, TypeVar

import numpy as np
import numpy.typing as npt
import pandas as pd

MultiplyT = TypeVar('MultiplyT', float, npt.NDArray, pd.Series, pd.DataFrame)

FloatOrArray = float | npt.NDArray


def profile_decorator(func):
    """Decorator to profile a function"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        with Profile() as profile:
            result = func(*args, **kwargs)
        stats = Stats(profile).strip_dirs().sort_stats(SortKey.TIME)
        stats.print_stats()
        return result

    return wrapper


def is_file(value: Any) -> bool:
    """Checks if value is a file.

    Args:
        value: Object to be checked

    Returns:
        True if the value is a file, otherwise False
    """
    if isinstance(value, (str, Path)):
        return Path(value).is_file()

    return False


def is_monotonic_increasing(some_array: npt.NDArray) -> bool:
    """Returns True if an array is monotonically increasing, otherwise returns False."""
    return np.all(np.diff(some_array) > 0)


def is_number(value: Any) -> bool:
    """Checks if value is a number.

    Args:
        value: Object to be checked

    Returns:
        True if the value is a number, otherwise False
    """
    try:
        float(value)
        return True

    except (TypeError, ValueError):
        return False


def tanh_weight(value: FloatOrArray, threshold: float, width: float) -> npt.NDArray:
    """Computes the tanh weight for viscosity profile and smoothing.

    Args:
        value: Value
        threshold: Threshold value
        width: Width of smoothing

    Returns:
        weight
    """
    arg: FloatOrArray = (value - threshold) / width
    weight: npt.NDArray = 0.5 * (1.0 + np.tanh(arg))

    return weight


def blend_weight(gphi: FloatOrArray, width: float) -> npt.NDArray:
    """Weight of the mixed-phase properties in the phase blend (SPIDER ``get_smoothing``).

    Parameters
    ----------
    gphi : float or ndarray
        Melt coordinate ``(S - S_sol) / (S_liq - S_sol)``, not clipped [-].
    width : float
        Smoothing width in the melt coordinate; 0 gives 1 inside [0, 1] and 0 outside.

    Returns
    -------
    ndarray
        Weight in [0, 1]; above 0 inside the mush and in a band around it for a width above 0.
    """
    gphi = np.asarray(gphi, dtype=float)
    if width > 0:
        return np.where(
            gphi > 0.5, 1.0 - tanh_weight(gphi, 1.0, width), tanh_weight(gphi, 0.0, width)
        )
    return np.where((gphi >= 0.0) & (gphi <= 1.0), 1.0, 0.0)


def zero_anchored_weight(
    weight_fn: Any, value: FloatOrArray, threshold: float, width: float, xp: Any = np
) -> Any:
    """Rescale ``weight_fn`` to 0 at ``value = 0`` and 1 at ``value = 1``, clipped to [0, 1].

    Parameters
    ----------
    weight_fn : Callable[[Any, float, float], Any]
        Base transition weight callable accepting ``(value, threshold, width)``.
    value : FloatOrArray
        Dimensionless phase coordinate (such as melt fraction in ``[0, 1]``).
    threshold : float
        Transition centre (dimensionless, typically in ``[0, 1]``).
    width : float
        Transition width (dimensionless, strictly positive in ``(0, +inf)``).
    xp : module, default numpy
        Array backend (``numpy`` or ``jax.numpy``).

    Returns
    -------
    FloatOrArray
        Zero-anchored transition weight (dimensionless, in ``[0, 1]``) satisfying
        ``w(0) = 0`` and ``w(1) = 1``.
    """
    w0 = weight_fn(0.0, threshold, width)
    w1 = weight_fn(1.0, threshold, width)
    scaled = (weight_fn(value, threshold, width) - w0) / xp.maximum(w1 - w0, 1.0e-30)
    return xp.clip(scaled, 0.0, 1.0)


def onset_ramp(dsdr: FloatOrArray, width: float, xp: Any = np) -> Any:
    """Weight ``r = s^2 (3 - 2 s)``, ``s = clip(-dS/dr / w, 0, 1)``, of the mixing-length onset law.

    ``r`` is 0 for ``dS/dr >= 0`` and 1 for ``-dS/dr >= w``, with ``r'`` 0 at both ends, so a flux
    ``r(x) x`` is continuously differentiable in ``x = -dS/dr``.

    Parameters
    ----------
    dsdr : FloatOrArray
        Entropy gradient [J kg^-1 K^-1 m^-1].
    width : float
        Switch width ``w`` [J kg^-1 K^-1 m^-1], strictly positive.
    xp : module, default numpy
        Array backend (``numpy`` or ``jax.numpy``).

    Returns
    -------
    FloatOrArray
        Weight in [0, 1] (dimensionless).
    """
    s = xp.clip(-dsdr / width, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def positive_gravity(gravity: Any, where: str) -> npt.NDArray:
    """Returns gravity as an array after checking it is finite and positive on every node.

    The separation velocity takes gravity as a positive magnitude, so its sign
    sets the direction of melt-solid separation.

    Args:
        gravity: Gravity at the mesh nodes [m/s^2]
        where: Mesh and source named in the error message

    Returns:
        gravity as a float array

    Raises:
        ValueError: if any value is not finite or not positive
    """
    g = np.asarray(gravity, dtype=float)
    bad = np.flatnonzero(~(np.isfinite(g) & (g > 0.0)))
    if bad.size:
        raise ValueError(
            f'gravity on the {where} must be finite and positive; node {bad[0]} has '
            f'{float(g.ravel()[bad[0]])!r} ({bad.size} such nodes)'
        )
    return g


def combine_properties(weight: Any, property1: Any, property2: Any) -> Any:
    """Linear weighting of two quantities.

    Args:
        weight: The weight to apply to property1
        property1: The value of the first property
        property2: The value of the second property

    Returns:
        The combined (weighted) property
    """
    out = weight * property1 + (1.0 - weight) * property2

    return out


MIX_CLIP_EPS = 1.0e-3  # smooth-clip width of gphi; also the numpy cubic_hermite Jgrav clip [-]
MIX_TAIL_START = 0.01  # distance beyond a phase boundary where a clip tail cut starts [-]
MIX_TAIL_END = 0.02  # distance from which the mixing melt fraction is exactly 1 or 0 [-]


def smooth_clip(x: FloatOrArray, eps: float = MIX_CLIP_EPS, xp: Any = np) -> Any:
    """Smooth clip of ``x`` to [0, 1]: 2 sqrt smooth-max steps of bandwidth ``eps``.

    Parameters
    ----------
    x : float or ndarray
        Value to clip, in the same units as ``eps``.
    eps : float, default ``MIX_CLIP_EPS``
        Bandwidth; the result deviates from the hard clip by at most ``eps / 2``.
    xp : module, default numpy
        Array backend (``numpy`` or ``jax.numpy``).

    Returns
    -------
    float or ndarray
        Smoothly clipped value. At a distance ``d`` outside [0, 1] it differs from the hard
        clip by about ``eps^2 / (4 d)`` above 1 and by ``eps^2 |1/d - 1| / 4`` below 0, so it is
        slightly negative below -1, down to ``-eps^2 / 4``.
    """
    eps2 = eps * eps
    lo = 0.5 * (x + xp.sqrt(x * x + eps2))
    return 0.5 * (lo + 1.0 - xp.sqrt((1.0 - lo) * (1.0 - lo) + eps2))


def mixing_melt_fraction(gphi: FloatOrArray, xp: Any = np) -> Any:
    """Cell melt fraction of the mixing flux.

    The lever-rule coordinate is clipped to [0, 1] with the sqrt smooth clip of bandwidth
    ``MIX_CLIP_EPS``, which keeps a small tail beyond each phase boundary (``smooth_clip``
    gives its size). Between the distances ``MIX_TAIL_START`` and ``MIX_TAIL_END`` beyond a
    boundary the cubic smoothstep blends the tail to exactly 1 above the liquidus and to exactly
    0 below the solidus, with a continuous value and slope, so 2 pure-melt or 2 pure-solid cells
    have no mixing flux between them. Between the 2 joins the result is the smooth clip unchanged.

    Parameters
    ----------
    gphi : float or ndarray
        Lever-rule coordinate ``(S - S_sol) / (S_liq - S_sol)``, not clipped [-].
    xp : module, default numpy
        Array backend (``numpy`` or ``jax.numpy``).

    Returns
    -------
    float or ndarray
        Melt fraction in ``[0, 1]``, non-decreasing in ``gphi`` [-]. NaN for a NaN or infinite
        ``gphi``, and for ``|gphi|`` above about 1e154, where ``gphi**2`` overflows.
    """
    phi = smooth_clip(gphi, xp=xp)
    width = MIX_TAIL_END - MIX_TAIL_START
    x = xp.clip((gphi - 1.0 - MIX_TAIL_START) / width, 0.0, 1.0)
    y = xp.clip((-gphi - MIX_TAIL_START) / width, 0.0, 1.0)
    melt = 1.0 - (1.0 - x * x * (3.0 - 2.0 * x)) * (1.0 - phi)
    return xp.where(x > 0.0, melt, (1.0 - y * y * (3.0 - 2.0 * y)) * phi)

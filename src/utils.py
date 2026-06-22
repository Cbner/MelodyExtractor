"""Utility functions: Hann window, dB conversion, linear interpolation."""

import numpy as np


def hann_window(n: int) -> np.ndarray:
    """Generate an n-point symmetric Hann (Hanning) window.

    hann[i] = 0.5 * (1 - cos(2*pi*i / (n-1))), for i = 0..n-1

    This is a standard raised-cosine window used before FFT to reduce
    spectral leakage.  Implemented from scratch per the assignment's
    self-implementation requirement.

    Parameters
    ----------
    n : int
        Window length in samples.

    Returns
    -------
    np.ndarray, shape (n,), dtype float64
    """
    i = np.arange(n)
    return 0.5 * (1.0 - np.cos(2.0 * np.pi * i / (n - 1)))


def amplitude_to_db(amplitude: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """Convert linear amplitude to decibels.

    db = 20 * log10(max(|amplitude|, eps))

    Parameters
    ----------
    amplitude : np.ndarray
        Linear amplitude values (must be non-negative).
    eps : float
        Floor value to avoid log10(0).

    Returns
    -------
    np.ndarray
    """
    return 20.0 * np.log10(np.maximum(np.abs(amplitude), eps))


def linear_interpolate(x: np.ndarray, y: np.ndarray, x_new: float) -> float:
    """Linearly interpolate y at x_new given sorted (x, y) pairs.

    If x_new is outside [x[0], x[-1]], returns the nearest endpoint value.

    Parameters
    ----------
    x : np.ndarray
        Sorted x coordinates.
    y : np.ndarray
        y values at each x coordinate.
    x_new : float
        The x position at which to interpolate.

    Returns
    -------
    float
    """
    if x_new <= x[0]:
        return float(y[0])
    if x_new >= x[-1]:
        return float(y[-1])

    # Find insertion index via binary search
    idx = np.searchsorted(x, x_new)
    x_left, x_right = x[idx - 1], x[idx]
    y_left, y_right = y[idx - 1], y[idx]

    # Linear interpolation formula
    t = (x_new - x_left) / (x_right - x_left)
    return float(y_left + t * (y_right - y_left))

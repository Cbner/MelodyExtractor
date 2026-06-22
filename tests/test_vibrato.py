"""Unit tests for the vibrato depth estimator."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.vibrato import estimate_vibrato_depth, _linear_detrend, _median_1d


def test_linear_detrend_removes_slope():
    """A perfect linear ramp should detrend to ~zero."""
    y = np.linspace(100.0, 200.0, 13)
    residual = _linear_detrend(y)
    assert np.allclose(residual, 0.0, atol=1e-10)


def test_linear_detrend_preserves_oscillation():
    """A linear trend plus a sinusoid should detrend to a residual that
    is highly correlated with the sinusoid (the linear fit absorbs only
    a small portion of the sinusoid) and uncorrelated with ``t``.
    """
    W = 13
    t = np.arange(W, dtype=np.float64)
    sine = 10.0 * np.sin(2.0 * np.pi * 3 * t / W)  # 3 cycles -> high freq, low linear correlation
    y = 3.0 * t + 50.0 + sine
    r = _linear_detrend(y)
    # Residual should still look like the sinusoid.
    corr_sine = float(np.corrcoef(r, sine)[0, 1])
    assert corr_sine > 0.95, f"Correlation with sine too low: {corr_sine:.3f}"
    # Linear trend should be removed.
    corr_lin = float(np.corrcoef(r, t)[0, 1])
    assert abs(corr_lin) < 0.05, f"Linear trend not removed: corr={corr_lin:.3f}"


def test_median_1d_preserves_constant():
    x = np.full(10, 7.0)
    out = _median_1d(x, 3)
    assert np.allclose(out, 7.0)


def test_median_1d_removes_single_spike():
    """A single outlier in a constant signal should be replaced."""
    x = np.array([1.0, 1.0, 1.0, 100.0, 1.0, 1.0, 1.0])
    out = _median_1d(x, 3)
    assert out[3] == 1.0


def test_vibrato_depth_zero_on_constant_pitch():
    """A constant pitch contour has no vibrato."""
    pitch = np.full(100, 6900.0)  # A4 in cents
    depth = estimate_vibrato_depth(pitch, frame_rate=43.0, window_s=0.3)
    assert np.all(depth < 1e-3)


def test_vibrato_depth_zero_on_pure_slope():
    """A linear pitch slide (glissando) has no vibrato after detrending.

    Edge frames are skipped (no full window) and return 0 by design;
    interior frames detrend to ~zero.
    """
    t = np.arange(100, dtype=np.float64)
    pitch = 6900.0 + 10.0 * t  # linear rise
    depth = estimate_vibrato_depth(pitch, frame_rate=43.0, window_s=0.3)
    # Interior frames (where the full window fits) must be ~zero.
    # Window is 13 frames -> half=6 -> interior is [6, 93].
    interior = depth[6:94]
    assert np.all(interior < 1.0), (
        f"Max interior depth {interior.max():.3f} should be ~0"
    )


def test_vibrato_depth_nonzero_on_sinusoidal_vibrato():
    """A 5 Hz vibrato with 60-cent depth should give a clear depth estimate."""
    frame_rate = 43.0
    duration_s = 2.0
    n = int(frame_rate * duration_s)
    t = np.arange(n) / frame_rate
    vibrato_rate = 5.0  # Hz
    vibrato_amp_cents = 60.0
    pitch = 6900.0 + vibrato_amp_cents * np.sin(2 * np.pi * vibrato_rate * t)
    depth = estimate_vibrato_depth(pitch, frame_rate, window_s=0.3)

    # Check the middle 50% of frames (avoid edge effects).
    mid = depth[n // 4 : 3 * n // 4]
    median_depth = float(np.median(mid))
    # Expected amplitude ≈ vibrato_amp_cents (within a factor of 2).
    assert median_depth > vibrato_amp_cents * 0.5, (
        f"Depth {median_depth:.1f} too small; expected ~{vibrato_amp_cents}"
    )
    assert median_depth < vibrato_amp_cents * 2.0, (
        f"Depth {median_depth:.1f} too large"
    )


def test_vibrato_depth_handles_nan_silence():
    """NaN frames (silent) should be interpolated without crashing."""
    pitch = np.full(50, 6900.0)
    pitch[20:25] = np.nan  # brief silence
    depth = estimate_vibrato_depth(pitch, frame_rate=43.0, window_s=0.3)
    assert depth.shape == (50,)
    assert np.all(np.isfinite(depth))


def test_vibrato_depth_empty_input():
    depth = estimate_vibrato_depth(np.array([]), frame_rate=43.0)
    assert depth.shape == (0,)

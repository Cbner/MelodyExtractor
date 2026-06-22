"""Unit tests for the octave-error post-filter."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.postprocess import selective_weighted_median_filter, _weighted_median
from src.notes import freq_to_midi


def test_weighted_median_simple():
    """Median of three values with weights picks the middle."""
    v = np.array([1.0, 2.0, 3.0])
    w = np.array([1.0, 1.0, 1.0])
    assert _weighted_median(v, w) == 2.0


def test_weighted_median_weight_skews():
    """Heavy weight on the smallest value pulls the median down."""
    v = np.array([1.0, 2.0, 3.0])
    w = np.array([10.0, 1.0, 1.0])
    # Total = 12, half = 6.  Cumulative after value 1.0 = 10 >= 6 -> median = 1.0
    assert _weighted_median(v, w) == 1.0


def test_weighted_median_zero_weights_fallback():
    """All-zero weights should fall back to the unweighted median."""
    v = np.array([5.0, 1.0, 3.0])
    w = np.array([0.0, 0.0, 0.0])
    assert _weighted_median(v, w) == 3.0


def test_postprocess_passes_through_consistent_melody():
    """A melody that stays on one pitch should be unchanged."""
    f = 440.0
    melody = [(f, 1.0)] * 20
    out = selective_weighted_median_filter(melody, window=5, trigger_semitones=6.0)
    assert len(out) == len(melody)
    for (fo, _), (fi, _) in zip(out, melody):
        assert abs(fo - fi) < 1e-6


def test_postprocess_corrects_octave_outlier():
    """A single-frame octave jump should be snapped back."""
    base_freq = 440.0
    melody: list[tuple[float, float]] = []
    for i in range(11):
        if i == 5:
            # One octave error (880 Hz, +12 semitones).
            melody.append((base_freq * 2.0, 0.5))
        else:
            melody.append((base_freq, 1.0))
    out = selective_weighted_median_filter(melody, window=5, trigger_semitones=6.0)
    # Frame 5 should be corrected back to ~440 Hz.
    assert abs(out[5][0] - base_freq) < 5.0, (
        f"Expected ~{base_freq}, got {out[5][0]}"
    )


def test_postprocess_preserves_legit_large_leap():
    """A real octave leap sustained for many frames should be preserved."""
    melody: list[tuple[float, float]] = []
    # 15 frames at 440 Hz, then 15 frames at 880 Hz (real octave leap).
    for _ in range(15):
        melody.append((440.0, 1.0))
    for _ in range(15):
        melody.append((880.0, 1.0))
    out = selective_weighted_median_filter(melody, window=5, trigger_semitones=6.0)

    # Frames in the second half (away from the leap boundary) should stay at 880.
    for i in range(20, 30):
        assert abs(out[i][0] - 880.0) < 5.0, (
            f"Frame {i}: expected 880 Hz, got {out[i][0]}"
        )


def test_postprocess_handles_silence():
    """Silent frames should pass through unchanged."""
    melody = [(0.0, 0.0)] * 10 + [(440.0, 1.0)] * 10
    out = selective_weighted_median_filter(melody, window=3, trigger_semitones=6.0)
    for i in range(10):
        assert out[i][0] == 0.0


def test_postprocess_empty():
    out = selective_weighted_median_filter([])
    assert out == []

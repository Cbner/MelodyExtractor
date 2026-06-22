"""Unit tests for chroma extraction and beat aggregation."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.chroma import (
    compute_chroma,
    aggregate_chroma_by_beats,
    freq_to_pitch_class,
    FREF_DEFAULT,
)


def test_freq_to_pitch_class_c():
    """C2, C3, C4, C5 should all map to pitch class 0 (C)."""
    assert freq_to_pitch_class(65.41, FREF_DEFAULT) == 0   # C2
    assert freq_to_pitch_class(130.81, FREF_DEFAULT) == 0  # C3
    assert freq_to_pitch_class(261.63, FREF_DEFAULT) == 0  # C4
    assert freq_to_pitch_class(523.25, FREF_DEFAULT) == 0  # C5


def test_freq_to_pitch_class_a():
    """A2, A3, A4 should all map to pitch class 9 (A)."""
    assert freq_to_pitch_class(110.0, FREF_DEFAULT) == 9   # A2
    assert freq_to_pitch_class(220.0, FREF_DEFAULT) == 9   # A3
    assert freq_to_pitch_class(440.0, FREF_DEFAULT) == 9   # A4


def test_freq_to_pitch_class_e():
    """E4 ≈ 329.6 Hz should map to pitch class 4 (E)."""
    assert freq_to_pitch_class(329.63, FREF_DEFAULT) == 4


def test_freq_to_pitch_class_zero_freq():
    assert freq_to_pitch_class(0.0) == 0
    assert freq_to_pitch_class(-1.0) == 0


def test_compute_chroma_single_tone():
    """A single-frame spectrogram with energy at A4 should produce
    a chroma vector peaked at pitch class 9 (A)."""
    # Build a synthetic spectrum with freqs that include exactly 440 Hz.
    freqs = np.array([0.0, 100.0, 200.0, 300.0, 400.0, 440.0, 500.0, 1000.0])
    mags = np.zeros((1, len(freqs)))
    # Put energy at the 440 Hz bin.
    a4_bin = int(np.argmin(np.abs(freqs - 440.0)))
    mags[0, a4_bin] = 10.0
    chroma = compute_chroma(mags, freqs)
    assert chroma.shape == (1, 12)
    assert np.argmax(chroma[0]) == 9, f"Expected pc=9 (A), got {np.argmax(chroma[0])}"


def test_compute_chroma_octave_invariance():
    """Energy at 440 Hz and 880 Hz should accumulate into the same bin."""
    freqs = np.array([0.0, 100.0, 200.0, 300.0, 400.0, 440.0, 500.0, 880.0, 1000.0])
    mags = np.zeros((1, len(freqs)))
    a4_bin = int(np.argmin(np.abs(freqs - 440.0)))
    a5_bin = int(np.argmin(np.abs(freqs - 880.0)))
    mags[0, a4_bin] = 5.0
    mags[0, a5_bin] = 5.0
    chroma = compute_chroma(mags, freqs)
    assert np.argmax(chroma[0]) == 9  # both are A


def test_compute_chroma_silence():
    """A silent frame should produce a zero (or near-zero) chroma vector."""
    freqs = np.linspace(50, 5000, 100)
    mags = np.zeros((1, 100))
    chroma = compute_chroma(mags, freqs)
    assert np.allclose(chroma, 0.0)


def test_compute_chroma_l2_normalised():
    """Non-silent frames should have unit L2 norm."""
    freqs = np.array([100.0, 200.0, 300.0, 400.0, 500.0, 1000.0, 2000.0])
    mags = np.zeros((3, len(freqs)))
    mags[0, 3] = 10.0   # 400 Hz
    mags[1, 1] = 5.0    # 200 Hz
    mags[2, 5] = 8.0    # 1000 Hz
    chroma = compute_chroma(mags, freqs)
    norms = np.linalg.norm(chroma, axis=1)
    for i in range(3):
        if norms[i] > 0:
            assert abs(norms[i] - 1.0) < 1e-10


def test_aggregate_chroma_by_beats():
    """Chroma should average correctly within beat intervals."""
    # 10 frames, 2 beats at frames 0 and 5.
    chroma = np.zeros((10, 12), dtype=np.float64)
    # Frames 0-4: peak at pc 0 (C)
    chroma[:5, 0] = 1.0
    # Frames 5-9: peak at pc 7 (G)
    chroma[5:, 7] = 1.0
    times = np.arange(10) * 0.1  # 0.0, 0.1, ..., 0.9 s
    beats = np.array([0.0, 0.5])
    beat_chroma, beat_times = aggregate_chroma_by_beats(chroma, times, beats)

    assert beat_chroma.shape == (2, 12)
    assert np.argmax(beat_chroma[0]) == 0  # first beat -> C
    assert np.argmax(beat_chroma[1]) == 7  # second beat -> G


def test_aggregate_chroma_empty_beats():
    chroma = np.zeros((10, 12))
    times = np.arange(10) * 0.1
    beat_chroma, beat_times = aggregate_chroma_by_beats(chroma, times, np.array([]))
    assert beat_chroma.shape == (0, 12)
    assert len(beat_times) == 0

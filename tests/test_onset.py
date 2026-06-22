"""Unit tests for the hybrid onset detector."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.onset import (
    compute_spectral_flux,
    detect_flux_onsets,
    detect_pitch_jumps,
    merge_onsets,
    detect_onsets,
    _sliding_median,
    _sliding_mad,
)


# --- Sliding-window primitives ----------------------------------------------

def test_sliding_median_constant():
    x = np.full(20, 5.0)
    out = _sliding_median(x, 5)
    assert np.allclose(out, 5.0)


def test_sliding_median_removes_spike():
    x = np.array([1.0, 1.0, 1.0, 100.0, 1.0, 1.0, 1.0])
    out = _sliding_median(x, 5)
    assert out[3] == 1.0  # spike replaced by median of neighbours


def test_sliding_mad_zero_on_constant():
    x = np.full(20, 7.0)
    med = _sliding_median(x, 5)
    mad = _sliding_mad(x, 5, med)
    assert np.allclose(mad, 0.0)


# --- Spectral flux ----------------------------------------------------------

def test_spectral_flux_empty_for_static_signal():
    """A constant magnitude spectrogram should give ~zero flux."""
    spec = np.ones((10, 100)) * 5.0
    flux = compute_spectral_flux(spec)
    assert flux[0] == 0.0
    assert np.allclose(flux[1:], 0.0)


def test_spectral_flux_detects_energy_increase():
    """A step in magnitude at frame 5 should produce a flux spike at frame 5."""
    spec = np.ones((10, 50)) * 1.0
    spec[5:] *= 10.0
    flux = compute_spectral_flux(spec)
    # Flux at frame 5 should be much larger than the baseline.
    assert flux[5] > 1.0
    assert flux[5] > flux[4] * 10


# --- Flux onset detection ---------------------------------------------------

def test_detect_flux_onsets_finds_step():
    """A single energy step should yield a single onset at the step."""
    n_frames = 50
    flux = np.zeros(n_frames)
    flux[20] = 10.0
    times = np.arange(n_frames) * 0.0232
    onsets = detect_flux_onsets(flux, times, window_s=0.2, beta=2.0)
    assert len(onsets) >= 1
    # The onset should be at frame 20 (the spike location).
    assert abs(onsets[0] - times[20]) < 0.05


def test_detect_flux_onsets_no_false_positives_on_flat():
    """A flat flux envelope should produce no onsets."""
    flux = np.full(30, 1.0)
    times = np.arange(30) * 0.0232
    onsets = detect_flux_onsets(flux, times)
    assert len(onsets) == 0


# --- Pitch-jump detection ---------------------------------------------------

def test_detect_pitch_jumps_finds_large_jump():
    """A pitch jump > 1 semitone should be detected as an onset."""
    melody = []
    # 20 frames at 440 Hz (A4)
    for _ in range(20):
        melody.append((440.0, 1.0))
    # 20 frames at 660 Hz (E5, 7 semitones up)
    for _ in range(20):
        melody.append((660.0, 1.0))
    times = np.arange(40) * 0.0232
    onsets = detect_pitch_jumps(melody, times)
    assert len(onsets) >= 1
    # Onset should be around frame 20.
    assert any(abs(o - times[20]) < 0.05 for o in onsets)


def test_detect_pitch_jumps_ignores_vibrato():
    """A 5 Hz vibrato with 30-cent depth should NOT trigger onsets."""
    frame_rate = 43.0
    n = int(frame_rate * 2.0)
    t = np.arange(n) / frame_rate
    vibrato_cents = 30.0 * np.sin(2 * np.pi * 5.0 * t)
    freq = 440.0 * 2.0 ** (vibrato_cents / 1200.0)
    melody = [(float(f), 1.0) for f in freq]
    times = np.arange(n) / frame_rate
    onsets = detect_pitch_jumps(melody, times, min_semitones=1.0)
    # Allow at most 1 spurious onset (vibrato can momentarily trigger).
    assert len(onsets) <= 1, f"Expected ~0 onsets from vibrato, got {len(onsets)}"


def test_detect_pitch_jumps_handles_all_silence():
    melody = [(0.0, 0.0)] * 30
    times = np.arange(30) * 0.0232
    onsets = detect_pitch_jumps(melody, times)
    assert len(onsets) == 0


# --- Merge ------------------------------------------------------------------

def test_merge_onsets_union():
    a = np.array([0.1, 0.3, 0.5])
    b = np.array([0.2, 0.4, 0.6])
    merged = merge_onsets(a, b, merge_window_s=0.05)
    # 0.1 and 0.2 are within 0.05 of each other? 0.2 - 0.1 = 0.1 >= 0.05 -> both kept
    # All 6 should be kept because adjacent differences are all >= 0.05.
    assert len(merged) == 6
    assert np.allclose(merged, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6])


def test_merge_onsets_dedup():
    a = np.array([0.100, 0.300])
    b = np.array([0.120, 0.310])  # both within 0.05 of a counterpart
    merged = merge_onsets(a, b, merge_window_s=0.05)
    # 0.100 and 0.120 -> dedup to 0.100
    # 0.300 and 0.310 -> dedup to 0.300
    assert len(merged) == 2
    assert np.allclose(merged, [0.100, 0.300])


def test_merge_onsets_empty():
    merged = merge_onsets(np.array([]), np.array([]))
    assert len(merged) == 0


# --- Top-level detect_onsets ------------------------------------------------

def test_detect_onsets_synthetic_steps():
    """Synthetic spectrogram + melody with two pitch steps should yield >= 2 onsets."""
    sr = 22050
    hop = 512
    frame_rate = sr / hop
    n_frames = 100

    # Build a magnitude spectrogram with three energy bursts (frames 10, 40, 70).
    spec = np.zeros((n_frames, 1025))
    for burst_frame, freq_bin in [(10, 50), (40, 80), (70, 110)]:
        for t in range(max(0, burst_frame - 1), min(n_frames, burst_frame + 2)):
            spec[t, freq_bin] = 10.0

    # Build a matching melody that also jumps at those frames.
    melody: list[tuple[float, float]] = []
    boundaries = [0, 10, 40, 70, n_frames]
    freqs = [0.0, 200.0, 300.0, 400.0, 0.0]
    for seg in range(len(boundaries) - 1):
        for _ in range(boundaries[seg + 1] - boundaries[seg]):
            melody.append((freqs[seg], 1.0 if freqs[seg] > 0 else 0.0))

    times = np.arange(n_frames) / frame_rate
    onsets = detect_onsets(spec, melody, times)
    assert len(onsets) >= 2, f"Expected >=2 onsets, got {len(onsets)}: {onsets}"

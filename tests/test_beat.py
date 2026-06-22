"""Unit tests for the beat tracker."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.beat import estimate_tempo, track_beats, smooth_envelope


def _make_click_train(duration_s: float, bpm: float, frame_rate: float = 43.0) -> np.ndarray:
    """Synthesise a periodic onset envelope at the given BPM."""
    T = int(duration_s * frame_rate)
    period = frame_rate * 60.0 / bpm
    env = np.zeros(T, dtype=np.float64)
    t = 0
    while t < T:
        env[t] = 1.0
        t += int(round(period))
    return env


def test_smooth_envelope_preserves_constant():
    x = np.full(20, 5.0)
    out = smooth_envelope(x, window=5)
    assert np.allclose(out, 5.0)


def test_smooth_envelope_averages():
    x = np.array([0.0, 0.0, 10.0, 0.0, 0.0])
    out = smooth_envelope(x, window=5)
    assert abs(out[2] - 2.0) < 0.5  # average of the 5 values


def test_estimate_tempo_finds_correct_bpm():
    """A clean click train at 120 BPM should be estimated accurately."""
    env = _make_click_train(10.0, 120.0)
    bpm = estimate_tempo(env, frame_rate=43.0)
    assert abs(bpm - 120.0) < 5.0, f"Expected ~120 BPM, got {bpm:.1f}"


def test_estimate_tempo_finds_slow_bpm():
    env = _make_click_train(10.0, 80.0)
    bpm = estimate_tempo(env, frame_rate=43.0)
    assert abs(bpm - 80.0) < 5.0, f"Expected ~80 BPM, got {bpm:.1f}"


def test_estimate_tempo_finds_fast_bpm():
    env = _make_click_train(10.0, 160.0)
    bpm = estimate_tempo(env, frame_rate=43.0)
    assert abs(bpm - 160.0) < 8.0, f"Expected ~160 BPM, got {bpm:.1f}"


def test_track_beats_aligns_to_clicks():
    """Beats should land on (or very near) the clicks."""
    bpm = 120.0
    frame_rate = 43.0
    period = frame_rate * 60.0 / bpm
    T = int(10.0 * frame_rate)
    env = np.zeros(T, dtype=np.float64)
    click_frames = []
    t = 0
    while t < T:
        env[t] = 1.0
        click_frames.append(t)
        t += int(round(period))
    times = np.arange(T) / frame_rate
    beats = track_beats(env, times, frame_rate, bpm)

    assert len(beats) > 5
    # Each detected beat should be within 1 frame (~23ms) of a click.
    click_times = times[np.array(click_frames)]
    for bt in beats:
        assert np.min(np.abs(click_times - bt)) < 0.05, (
            f"Beat at {bt:.3f}s not near any click"
        )


def test_track_beats_handles_silence():
    env = np.zeros(100)
    times = np.arange(100) / 43.0
    beats = track_beats(env, times, frame_rate=43.0, tempo_bpm=120.0)
    # Should produce some beats (DP still picks the best path even
    # with all-zero onset), but the output should not crash.
    assert isinstance(beats, np.ndarray)


def test_estimate_tempo_short_input():
    """Very short input should fall back to the default tempo."""
    env = np.zeros(3)
    bpm = estimate_tempo(env, frame_rate=43.0)
    assert bpm == 120.0

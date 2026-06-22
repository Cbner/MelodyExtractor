"""Tests for DP melody tracking."""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tracking import track_melody, semitone_distance, SILENCE_FREQ


def test_semitone_distance():
    assert semitone_distance(440.0, 440.0) == 0.0
    assert abs(semitone_distance(440.0, 880.0) - 12.0) < 0.001
    assert abs(semitone_distance(440.0, 466.16) - 1.0) < 0.01  # A#4


def test_single_frame():
    scored = [[(440.0, 100.0), (330.0, 50.0)]]
    melody = track_melody(scored, top_k=15)
    assert len(melody) == 1
    assert melody[0][0] == 440.0


def test_prefers_smooth_sequence():
    """DP should prefer a slightly-lower-salience smooth sequence over a
    high-salience sequence with huge jumps."""
    scored = [
        [(440.0, 100.0), (880.0, 10.0)],   # frame 0
        [(450.0, 80.0), (880.0, 10.0)],    # frame 1: 450 is smooth from 440
        [(460.0, 80.0), (200.0, 10.0)],    # frame 2
    ]
    melody = track_melody(scored, top_k=15, smoothness=5.0)
    freqs = [f for f, _ in melody]
    # Should pick the smooth path 440 -> 450 -> 460
    assert abs(freqs[0] - 440.0) < 1.0
    assert abs(freqs[1] - 450.0) < 1.0
    assert abs(freqs[2] - 460.0) < 1.0


def test_empty_input():
    melody = track_melody([], top_k=15)
    assert melody == []


def test_silence_state():
    """Silence pseudo-state should be chosen when salience is very low."""
    scored = [
        [(440.0, 100.0)],                  # frame 0: strong pitch
        [(440.0, -200.0)],                 # frame 1: very weak (below threshold)
        [(440.0, 100.0)],                  # frame 2: strong again
    ]
    melody = track_melody(scored, top_k=15, smoothness=5.0, silence_threshold=-100.0)
    assert melody[0][0] == 440.0
    assert melody[1][0] == SILENCE_FREQ
    assert melody[2][0] == 440.0


def test_all_silent():
    scored = [
        [(440.0, -200.0)],
        [(440.0, -200.0)],
    ]
    melody = track_melody(scored, top_k=15, silence_threshold=-100.0)
    assert all(f == SILENCE_FREQ for f, _ in melody)

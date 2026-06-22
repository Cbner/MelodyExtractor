"""Tests for frequency/MIDI/note-name conversion."""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.notes import freq_to_midi, midi_to_note_name, freq_to_note_name, freq_to_binary_search


def test_freq_to_midi_a4():
    assert abs(freq_to_midi(440.0) - 69.0) < 0.001


def test_freq_to_midi_c4():
    assert abs(freq_to_midi(261.63) - 60.0) < 0.1


def test_freq_to_midi_octave_up():
    # A5 = 880 Hz = MIDI 81
    assert abs(freq_to_midi(880.0) - 81.0) < 0.001


def test_freq_to_midi_octave_down():
    # A3 = 220 Hz = MIDI 57
    assert abs(freq_to_midi(220.0) - 57.0) < 0.001


def test_midi_to_note_name():
    assert midi_to_note_name(69) == "A4"
    assert midi_to_note_name(60) == "C4"
    assert midi_to_note_name(61) == "C#4"
    assert midi_to_note_name(70) == "A#4"
    assert midi_to_note_name(71) == "B4"


def test_freq_to_note_name():
    assert freq_to_note_name(440.0) == "A4"
    assert freq_to_note_name(261.63) == "C4"


def test_binary_search_exact():
    freqs = np.array([100.0, 200.0, 300.0, 400.0, 500.0])
    assert freq_to_binary_search(300.0, freqs) == 2


def test_binary_search_closer_left():
    freqs = np.array([100.0, 200.0, 300.0])
    # 150 is closer to 100 (idx 0) than 200 (idx 1)
    assert freq_to_binary_search(150.0, freqs) == 0


def test_binary_search_closer_right():
    freqs = np.array([100.0, 200.0, 300.0])
    assert freq_to_binary_search(260.0, freqs) == 2


def test_binary_search_boundaries():
    freqs = np.array([100.0, 200.0, 300.0])
    assert freq_to_binary_search(50.0, freqs) == 0
    assert freq_to_binary_search(500.0, freqs) == 2

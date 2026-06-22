"""Unit tests for chord templates, key estimation, and HMM decoding."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.chord_templates import (
    build_chord_templates,
    build_key_templates,
    estimate_key,
    chords_in_key,
    _build_one_chord_template,
    N_STATES,
    N_CHORDS,
    CHORD_TONES,
)
from src.chord_hmm import (
    build_transition_matrix,
    viterbi_decode,
    recognise_chords,
    cosine_similarity_matrix,
)


# --- Chord templates -------------------------------------------------------

def test_chord_template_count():
    """Should produce 48 chord templates + 1 N.C. = 49."""
    templates, labels = build_chord_templates()
    assert templates.shape == (N_STATES, 12)
    assert len(labels) == N_STATES
    assert labels[-1] == "N.C."


def test_chord_template_normalised():
    """Each template should be L2-normalised."""
    templates, _ = build_chord_templates()
    norms = np.linalg.norm(templates, axis=1)
    assert np.allclose(norms, 1.0)


def test_major_template_peaks_at_root_third_fifth():
    """C major template should have peaks at C (0), E (4), G (7)."""
    t = _build_one_chord_template(0, "maj")
    # The peaks should be at positions 0, 4, 7.
    top3 = np.argsort(t)[::-1][:3]
    assert set(top3) == {0, 4, 7}, f"Expected {{0, 4, 7}}, got {set(top3)}"


def test_minor_template_uses_minor_third():
    """C minor template should peak at C (0), Eb (3), G (7)."""
    t = _build_one_chord_template(0, "min")
    top3 = np.argsort(t)[::-1][:3]
    assert set(top3) == {0, 3, 7}, f"Expected {{0, 3, 7}}, got {set(top3)}"


def test_maj7_template_includes_seventh():
    """C maj7 should have energy at B (11) from the major seventh."""
    t_maj = _build_one_chord_template(0, "maj")
    t_maj7 = _build_one_chord_template(0, "maj7")
    # The maj7 template should have more energy at pc 11 (B).
    assert t_maj7[11] > t_maj[11], "maj7 should add energy at B (pc 11)"


def test_dom7_template_includes_minor_seventh():
    """C dom7 should have energy at Bb (10) from the minor seventh."""
    t_maj = _build_one_chord_template(0, "maj")
    t_dom7 = _build_one_chord_template(0, "dom7")
    assert t_dom7[10] > t_maj[10], "dom7 should add energy at Bb (pc 10)"


# --- Key estimation --------------------------------------------------------

def test_key_templates_count():
    templates, labels = build_key_templates()
    assert templates.shape == (24, 12)
    assert len(labels) == 24


def test_estimate_key_c_major():
    """A chroma vector with strong C, E, G should be estimated as C major."""
    chroma = np.zeros(12)
    chroma[[0, 4, 7]] = 1.0  # C major triad
    chroma = chroma / np.linalg.norm(chroma)
    _, label = estimate_key(chroma)
    assert label == "C:maj", f"Expected C:maj, got {label}"


def test_estimate_key_a_minor():
    """A chroma vector with strong A, C, E should be estimated as A minor."""
    chroma = np.zeros(12)
    chroma[[9, 0, 4]] = 1.0  # A minor triad
    chroma = chroma / np.linalg.norm(chroma)
    _, label = estimate_key(chroma)
    assert label == "A:min", f"Expected A:min, got {label}"


def test_estimate_key_d_major():
    """D major: D, F#, A."""
    chroma = np.zeros(12)
    chroma[[2, 6, 9]] = 1.0
    chroma = chroma / np.linalg.norm(chroma)
    _, label = estimate_key(chroma)
    assert label == "D:maj", f"Expected D:maj, got {label}"


# --- Chords-in-key ---------------------------------------------------------

def test_chords_in_c_major():
    """C major key should include C maj, D min, E min, F maj, G maj, A min."""
    diatonic = chords_in_key(0)  # C major
    # maj templates are rows 0..11, min are rows 12..23
    assert 0 in diatonic        # C maj
    assert 12 + 2 in diatonic   # D min
    assert 12 + 4 in diatonic   # E min
    assert 5 in diatonic        # F maj
    assert 7 in diatonic        # G maj
    assert 12 + 9 in diatonic   # A min
    # Out-of-key chords should not be present
    assert 1 not in diatonic    # C# maj not in C major
    assert 12 + 1 not in diatonic  # C# min not in C major


# --- Transition matrix -----------------------------------------------------

def test_transition_matrix_self_zero():
    """Self-transitions should have zero cost."""
    trans = build_transition_matrix(key_idx=0)  # C major
    for i in range(N_STATES):
        assert trans[i, i] == 0.0


def test_transition_matrix_out_of_key_penalised():
    """Transitions into out-of-key chords should be more costly than
    transitions into in-key chords."""
    trans = build_transition_matrix(key_idx=0)  # C major
    diatonic = chords_in_key(0)
    # Transition from C maj (0) to G maj (7, in key) should cost less
    # than from C maj to C# maj (1, out of key).
    cost_in = trans[0, 7]
    cost_out = trans[0, 1]
    assert cost_out < cost_in, (
        f"Out-of-key cost {cost_out} should be < in-key cost {cost_in}"
    )


# --- Viterbi decoding ------------------------------------------------------

def test_viterbi_single_state():
    """With one state, the path should be all zeros."""
    emission = np.array([[1.0], [2.0], [3.0]])
    trans = np.array([[0.0]])
    path, score = viterbi_decode(emission, trans)
    assert np.array_equal(path, [0, 0, 0])


def test_viterbi_picks_consistent_state():
    """If one state has much higher emission every frame, Viterbi
    should pick it throughout."""
    emission = np.array([
        [0.1, 1.0],
        [0.1, 1.0],
        [0.1, 1.0],
    ])
    # Self = 0, change = -5
    trans = np.array([[0.0, -5.0], [-5.0, 0.0]])
    path, _ = viterbi_decode(emission, trans)
    assert np.array_equal(path, [1, 1, 1])


def test_viterbi_allows_change_when_emission_demands():
    """If state 0 has high emission at frame 0 and state 1 has high
    emission at frame 1, Viterbi should switch (when change cost is
    small enough)."""
    emission = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ])
    trans = np.array([[0.0, -0.1], [-0.1, 0.0]])
    path, _ = viterbi_decode(emission, trans)
    assert path[0] == 0
    assert path[1] == 1


# --- End-to-end chord recognition ------------------------------------------

def test_recognise_chords_c_major_chromas():
    """Per-beat chromas in a clear C-major progression (C-G-Am-F-C-G-C)
    should produce the corresponding chord labels, and the key should
    be C major."""
    # Build a longer, clearly C-major progression so key estimation
    # is stable.
    c_maj = np.zeros(12); c_maj[[0, 4, 7]] = 1.0
    g_maj = np.zeros(12); g_maj[[7, 11, 2]] = 1.0  # G, B, D
    a_min = np.zeros(12); a_min[[9, 0, 4]] = 1.0   # A, C, E
    f_maj = np.zeros(12); f_maj[[5, 9, 0]] = 1.0   # F, A, C
    # Repeat each chord twice to give the HMM enough data.
    beat_chroma = np.stack([
        c_maj, c_maj, g_maj, g_maj, a_min, a_min,
        f_maj, f_maj, c_maj, c_maj, g_maj, g_maj, c_maj, c_maj,
    ])
    beat_chroma = beat_chroma / np.linalg.norm(beat_chroma, axis=1, keepdims=True)

    path, chord_labels, key_label = recognise_chords(beat_chroma)
    assert len(chord_labels) == 14
    # Key should be C major (given the clear diatonic progression).
    assert key_label == "C:maj", f"Expected C:maj, got {key_label}"
    # The first chord should be C:maj.
    assert chord_labels[0] == "C:maj", f"Expected C:maj, got {chord_labels[0]}"


def test_recognise_chords_empty_input():
    path, labels, key = recognise_chords(np.zeros((0, 12)))
    assert len(path) == 0
    assert labels == []
    assert key == "N.C."


def test_cosine_similarity_matrix():
    A = np.array([[1.0, 0.0], [0.0, 1.0]])
    B = np.array([[1.0, 0.0], [1.0, 1.0]])
    sim = cosine_similarity_matrix(A, B)
    assert sim.shape == (2, 2)
    # A[0] = [1,0], B[0] = [1,0] -> similarity = 1
    assert abs(sim[0, 0] - 1.0) < 1e-10
    # A[0] = [1,0], B[1] = [1,1]/sqrt(2) -> similarity = 1/sqrt(2)
    assert abs(sim[0, 1] - (1.0 / np.sqrt(2))) < 1e-10

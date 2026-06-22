"""End-to-end chord recognition evaluation with synthetic ground truth.

We synthesise audio signals containing known chord progressions, run
the full chord recognition pipeline, and evaluate the output with
``mir_eval.chord``.  Because the ground truth is exactly known (we
generated the audio), this is a rigorous end-to-end test.

Synthesis approach:
  - Each chord is rendered as a sum of pure sinusoids at its chord
    tones (root, third, fifth, ...) plus a few harmonics.
  - Chords are concatenated with fixed duration (0.5 s each = 120 BPM
    at 1 chord/beat).
  - The signal is written to a temp WAV, loaded, and run through the
    pipeline.

Run with::

    python3 -m pytest tests/test_chord_eval.py -v -s
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


# ---------------------------------------------------------------------------
# Synthetic chord audio generation
# ---------------------------------------------------------------------------

# MIDI note numbers for common chords (root = C).
CHORD_MIDI_NOTES = {
    "C:maj":  [60, 64, 67],           # C, E, G
    "G:maj":  [55, 59, 62],           # G, B, D
    "A:min":  [57, 60, 64],           # A, C, E
    "F:maj":  [53, 57, 60],           # F, A, C
    "D:min":  [50, 53, 57],           # D, F, A
    "E:min":  [52, 55, 59],           # E, G, B
    "C:maj7": [60, 64, 67, 71],       # C, E, G, B
    "G:dom7": [55, 59, 62, 65],       # G, B, D, F
}


def midi_to_freq(midi: int) -> float:
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def synth_chord_audio(
    chord_label: str,
    duration_s: float,
    sr: int = 22050,
) -> np.ndarray:
    """Synthesise a chord as a sum of sinusoids with harmonics.

    Parameters
    ----------
    chord_label : str
        Key into ``CHORD_MIDI_NOTES``.
    duration_s : float
    sr : int

    Returns
    -------
    np.ndarray, shape (n_samples,)
    """
    midi_notes = CHORD_MIDI_NOTES[chord_label]
    n = int(sr * duration_s)
    t = np.arange(n) / sr
    signal = np.zeros(n, dtype=np.float64)
    for midi in midi_notes:
        f0 = midi_to_freq(midi)
        # Add fundamental + 2 harmonics.
        for h in [1, 2, 3]:
            signal += (1.0 / h) * np.sin(2.0 * np.pi * f0 * h * t)
    # Normalise to [-0.3, 0.3] to avoid clipping.
    max_val = np.max(np.abs(signal))
    if max_val > 0:
        signal = signal / max_val * 0.3
    return signal


def synth_progression(
    chords: list[str],
    chord_duration: float = 0.5,
    sr: int = 22050,
) -> tuple[np.ndarray, list[tuple[float, float, str]]]:
    """Synthesise a chord progression.

    Returns
    -------
    audio : np.ndarray
    gt_segments : list of (start_s, end_s, chord_label)
    """
    pieces = []
    gt_segments = []
    t_cursor = 0.0
    for label in chords:
        piece = synth_chord_audio(label, chord_duration, sr)
        pieces.append(piece)
        gt_segments.append((t_cursor, t_cursor + chord_duration, label))
        t_cursor += chord_duration
    audio = np.concatenate(pieces)
    return audio, gt_segments


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

def run_chord_pipeline(audio: np.ndarray, sr: int = 22050):
    """Run the full chord recognition pipeline on a signal."""
    from src.stft import compute_stft
    from src.onset import compute_spectral_flux
    from src.beat import estimate_tempo, track_beats, smooth_envelope
    from src.chroma import compute_chroma, aggregate_chroma_by_beats
    from src.chord_hmm import recognise_chords

    spec, freqs, times = compute_stft(audio, sr, window_size=2048, hop_size=512)
    frame_rate = float(sr) / 512.0

    flux = compute_spectral_flux(spec, freqs=freqs)
    env = smooth_envelope(flux, window=5)
    tempo = estimate_tempo(env, frame_rate)
    beats = track_beats(env, times, frame_rate, tempo)

    if len(beats) < 2:
        # Fall back to fixed beats if beat tracking fails.
        beat_dt = 0.5
        beats = np.arange(times[0], times[-1], beat_dt)

    chroma = compute_chroma(spec, freqs)
    beat_chroma, beats = aggregate_chroma_by_beats(chroma, times, beats)
    path, labels, key = recognise_chords(beat_chroma)
    return beats, labels, key


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def segments_to_mir_eval_format(
    segments: list[tuple[float, float, str]],
) -> tuple[np.ndarray, list[str]]:
    """Convert (start, end, label) segments to mir_eval format.

    Returns
    -------
    intervals : np.ndarray, shape (n, 2)
    labels : list[str]
    """
    intervals = np.array([(s, e) for s, e, _ in segments])
    labels = [label for _, _, label in segments]
    return intervals, labels


def beats_to_segments(
    beats: np.ndarray,
    labels: list[str],
) -> list[tuple[float, float, str]]:
    """Convert per-beat labels to (start, end, label) segments."""
    segments = []
    for i, label in enumerate(labels):
        start = float(beats[i])
        if i + 1 < len(beats):
            end = float(beats[i + 1])
        else:
            end = start + 0.5
        segments.append((start, end, label))
    return segments


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def mir_eval_module():
    pytest.importorskip("mir_eval")
    import mir_eval
    return mir_eval


def test_chord_eval_simple_progression(mir_eval_module):
    """End-to-end: synthesize C-G-Am-F, recognise, evaluate with mir_eval.

    This is a I-V-vi-IV progression in C major — one of the most
    common pop progressions.  The pipeline should recognise most of
    the chords correctly.
    """
    mir_eval = mir_eval_module
    sr = 22050
    chords = ["C:maj", "G:maj", "A:min", "F:maj"] * 4  # 16 chords, 8 s
    audio, gt_segments = synth_progression(chords, chord_duration=0.5, sr=sr)

    beats, est_labels, key = run_chord_pipeline(audio, sr)
    est_segments = beats_to_segments(beats, est_labels)

    gt_intervals, gt_labels = segments_to_mir_eval_format(gt_segments)
    est_intervals, est_labels_arr = segments_to_mir_eval_format(est_segments)

    # Evaluate with mir_eval.chord.
    scores = mir_eval.chord.evaluate(
        gt_intervals, gt_labels,
        est_intervals, est_labels_arr,
    )

    print("\n--- mir_eval chord metrics (C-G-Am-F x4) ---")
    for k in sorted(scores.keys()):
        print(f"  {k:30s} {scores[k]:.3f}")

    # We assert that the root-note accuracy is reasonable (not perfect —
    # the beat tracker may not align perfectly with the synthetic
    # chords, and the HMM may swap some chords for relatives).
    assert "root" in scores
    assert scores["root"] > 0.3, (
        f"Root accuracy {scores['root']:.3f} too low"
    )
    # Triad-level accuracy (majmin) should also be non-trivial.
    assert scores["majmin"] > 0.2, (
        f"Majmin accuracy {scores['majmin']:.3f} too low"
    )


def test_chord_eval_single_chord(mir_eval_module):
    """A single sustained C major chord should be recognised as C:maj
    (or a close relative)."""
    mir_eval = mir_eval_module
    sr = 22050
    audio, gt_segments = synth_progression(["C:maj"] * 8, chord_duration=0.5, sr=sr)

    beats, est_labels, key = run_chord_pipeline(audio, sr)
    est_segments = beats_to_segments(beats, est_labels)

    gt_intervals, gt_labels = segments_to_mir_eval_format(gt_segments)
    est_intervals, est_labels_arr = segments_to_mir_eval_format(est_segments)

    scores = mir_eval.chord.evaluate(
        gt_intervals, gt_labels,
        est_intervals, est_labels_arr,
    )

    print("\n--- mir_eval chord metrics (C:maj x8) ---")
    for k in sorted(scores.keys()):
        print(f"  {k:30s} {scores[k]:.3f}")

    # For a single sustained chord, root accuracy should be high.
    assert scores["root"] > 0.5, (
        f"Root accuracy {scores['root']:.3f} too low for single chord"
    )


def test_chord_eval_key_estimation():
    """A clear C-major progression should yield C:maj or A:min as key."""
    sr = 22050
    chords = ["C:maj", "G:maj", "A:min", "F:maj"] * 4
    audio, _ = synth_progression(chords, chord_duration=0.5, sr=sr)
    _, _, key = run_chord_pipeline(audio, sr)
    # C:maj or A:min (relative minor) are both acceptable.
    assert key in ("C:maj", "A:min"), f"Expected C:maj or A:min, got {key}"

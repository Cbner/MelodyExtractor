"""End-to-end evaluation against a manual ground-truth annotation.

This test is **skipped** if ``data/candles_gt.txt`` does not exist, so
the rest of the test suite still passes on a fresh checkout before the
user has annotated the 30-second segment in Sonic Visualiser.

Run with::

    python3 -m pytest tests/test_eval_real.py -v -s

The ``-s`` flag lets the printed metrics show up in the terminal.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

# Make the project root importable when running pytest from anywhere.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.audio import load_audio
from src.stft import compute_stft
from src.peaks import detect_peaks_per_frame
from src.salience import score_all_frames
from src.tracking import track_melody
from src.postprocess import selective_weighted_median_filter
from src.onset import detect_onsets

from tests.eval_utils import (
    load_note_gt,
    notes_to_f0_frames,
    melody_to_f0_frames,
)


GT_PATH = os.path.join(ROOT, "data", "candles_gt.txt")
AUDIO_PATH = os.path.join(ROOT, "data", "Candles-Sobrem.wav")
EVAL_SEGMENT_END = 30.0  # seconds; matches the GT annotation window


@pytest.fixture(scope="module")
def mir_eval_module():
    """Import mir_eval lazily; skip the whole module if not installed."""
    pytest.importorskip("mir_eval")
    import mir_eval
    return mir_eval


@pytest.fixture(scope="module")
def gt_available():
    if not os.path.exists(GT_PATH):
        pytest.skip(f"Ground truth not found at {GT_PATH}; annotate first")
    return load_note_gt(GT_PATH)


@pytest.fixture(scope="module")
def extracted_melody():
    """Run the full pipeline on the test song and return (melody, times)."""
    if not os.path.exists(AUDIO_PATH):
        pytest.skip(f"Audio not found at {AUDIO_PATH}")
    audio, sr = load_audio(AUDIO_PATH, target_sr=22050)
    spec, freqs, times = compute_stft(audio, sr, window_size=2048, hop_size=512)
    candidates = detect_peaks_per_frame(spec, freqs)
    scored = score_all_frames(spec, freqs, candidates)
    melody = track_melody(scored, top_k=15, smoothness=5.0)
    melody = selective_weighted_median_filter(melody)
    return melody, times


def test_pipeline_produces_pitched_output(extracted_melody):
    """Sanity check: the pipeline should yield a non-trivial pitched path."""
    melody, _ = extracted_melody
    n_pitched = sum(1 for f, _ in melody if f > 0)
    assert n_pitched > 100, f"Expected many pitched frames, got {n_pitched}"


def test_eval_metrics(extracted_melody, gt_available, mir_eval_module):
    """Compute standard mir_eval melody metrics on the 30-second segment."""
    melody, times = extracted_melody
    mir_eval = mir_eval_module

    # Restrict both reference and estimate to the annotated window.
    mask = times <= EVAL_SEGMENT_END
    times_seg = times[mask]
    melody_seg = [melody[t] for t in range(len(melody)) if mask[t]]

    ref_freq = notes_to_f0_frames(gt_available, times_seg)
    est_freq = melody_to_f0_frames(melody_seg, times_seg)

    # mir_eval expects ref_freq / est_freq to use 0 for unvoiced frames.
    scores = mir_eval.melody.evaluate(
        times_seg, ref_freq, times_seg, est_freq,
    )

    print("\n--- mir_eval melody metrics (first 30 s of Candles) ---")
    for k in sorted(scores.keys()):
        print(f"  {k:30s} {scores[k]:.3f}")

    # We don't assert hard thresholds (the pipeline is a course project,
    # not a SOTA system), but we do assert that the metrics ran.
    assert "Overall Accuracy" in scores
    assert 0.0 <= scores["Overall Accuracy"] <= 1.0

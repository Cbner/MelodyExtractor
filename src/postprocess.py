"""Selective salience-weighted median filter for octave-error correction.

The DP melody tracker occasionally flips to an octave error: the chosen
pitch at frame t is 2 * f0 or 0.5 * f0 because the harmonic salience
function ``salience.compute_salience`` gave a higher score to a
harmonic than to the true fundamental.  Such errors typically last
only a few frames and stand out as large deviations from the local
pitch trend.

We post-process the melody path with a *selective* weighted median
filter:

  For each frame t, look at the window [t-W, t+W].
  Compute the unweighted median m of the MIDI pitches in the window.
  If |midi(t) - m| > trigger_semitones (default 6, i.e. a tritone),
  we suspect an octave error: replace midi(t) with the salience-
  weighted median of the window.  The weighted median uses salience
  as the per-sample weight, which naturally down-weights other
  outlier frames (they too have low salience) and the silence state.

  Frames whose pitch is consistent with their neighbours are left
  untouched, so legitimate large melodic leaps are preserved.

Two DSA primitives are exercised here:
  - Median of a sliding window (generalised to weighted median).
  - Weighted median via cumulative-weight crossing (O(W log W) sort
    + O(W) scan; for our small W=5 this is the simplest correct
    implementation).

Built entirely from scratch.
"""

from __future__ import annotations

import numpy as np

from .tracking import SILENCE_FREQ
from .notes import freq_to_midi


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Salience-weighted median.

    The weighted median is the smallest value v such that the sum of
    weights of all samples <= v is at least half the total weight.

    Implementation: sort (values, weights) by value; walk the sorted
    array accumulating weight; return the value where the cumulative
    weight crosses ``total / 2``.

    Parameters
    ----------
    values : np.ndarray, shape (W,)
    weights : np.ndarray, shape (W,)
        Non-negative weights.

    Returns
    -------
    float
    """
    if len(values) == 0:
        return 0.0
    if len(values) == 1:
        return float(values[0])
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    total = float(w.sum())
    if total <= 0.0:
        # All weights zero — fall back to unweighted median.
        return float(np.median(values))
    cumulative = 0.0
    half = total / 2.0
    for i in range(len(v)):
        cumulative += w[i]
        if cumulative >= half:
            return float(v[i])
    return float(v[-1])


def selective_weighted_median_filter(
    melody: list[tuple[float, float]],
    window: int = 5,
    trigger_semitones: float = 6.0,
    min_total_salience: float = 1.0,
) -> list[tuple[float, float]]:
    """Octave-error correction via selective weighted median filtering.

    Parameters
    ----------
    melody : list[tuple[float, float]]
        ``melody[t] = (freq_Hz, salience)`` from ``tracking.track_melody``.
    window : int
        Half-window size in frames; full window length = 2*window + 1
        (default 5 -> 11-frame window ≈ 256 ms @ hop=512, sr=22050).
    trigger_semitones : float
        Deviation from the local unweighted median above which a frame
        is considered an outlier and replaced (default 6.0 semitones,
        i.e. a tritone — below an octave, covers any octave confusion).
    min_total_salience : float
        If the total salience in the window falls below this, the
        frame is left unchanged (low-confidence regions are not
        force-corrected).

    Returns
    -------
    list[tuple[float, float]]
        New melody list of the same length, with outlier frames
        replaced.  Salience values are preserved from the input.
    """
    T = len(melody)
    if T == 0:
        return []

    # Convert to MIDI floats; silence -> NaN (excluded from median).
    midi = np.full(T, np.nan, dtype=np.float64)
    salience = np.zeros(T, dtype=np.float64)
    for t, (f, s) in enumerate(melody):
        if f > SILENCE_FREQ:
            midi[t] = freq_to_midi(f)
        salience[t] = float(s)

    out: list[tuple[float, float]] = []
    for t in range(T):
        f_curr, s_curr = melody[t]
        if f_curr <= SILENCE_FREQ:
            # Silent frame — pass through unchanged.
            out.append((f_curr, s_curr))
            continue

        lo = max(0, t - window)
        hi = min(T, t + window + 1)
        win_midi = midi[lo:hi]
        win_sal = salience[lo:hi]
        # Consider only pitched (non-NaN) frames.
        valid = ~np.isnan(win_midi)
        if valid.sum() < 3:
            out.append((f_curr, s_curr))
            continue

        win_midi_v = win_midi[valid]
        win_sal_v = win_sal[valid]
        if win_sal_v.sum() < min_total_salience:
            out.append((f_curr, s_curr))
            continue

        local_median = float(np.median(win_midi_v))
        if abs(midi[t] - local_median) <= trigger_semitones:
            # Consistent with neighbours — keep.
            out.append((f_curr, s_curr))
            continue

        # Outlier: replace with salience-weighted median of the window.
        new_midi = _weighted_median(win_midi_v, win_sal_v)
        # Convert MIDI back to Hz: f = 440 * 2^((midi - 69) / 12).
        new_freq = 440.0 * 2.0 ** ((new_midi - 69.0) / 12.0)
        out.append((float(new_freq), s_curr))

    return out

"""Harmonic summation pitch salience scoring.

For each candidate fundamental frequency f0 we compute a salience score by
summing the magnitude at integer multiples:

    salience(f0) = sum_{h=1..5} (1/h) * mag(h * f0)

Magnitudes at non-integer bin positions are obtained via linear interpolation
from utils.py.  This approach embodies the harmonic series model of pitched
sounds — the more harmonic energy a candidate collects, the more likely it
is to be the true fundamental.

Built entirely from scratch — no pitch-tracking or chroma library.
"""

import numpy as np
from .utils import linear_interpolate


def compute_salience(
    magnitude_spectrum: np.ndarray,
    freqs: np.ndarray,
    candidates: list[tuple[float, float]],
    n_harmonics: int = 5,
) -> list[tuple[float, float]]:
    """Score candidate pitches by harmonic summation.

    For each (freq, _) candidate we look up the magnitude at f0, 2f0, ...
    n_harmonics*f0 and sum them with weight 1/h.

    Parameters
    ----------
    magnitude_spectrum : np.ndarray, shape (n_bins,)
        Magnitude spectrum for a single frame.
    freqs : np.ndarray, shape (n_bins,)
        Centre frequency of each FFT bin (Hz).
    candidates : list[tuple[float, float]]
        List of (freq_Hz, original_magnitude) from peak detection.
    n_harmonics : int
        Number of harmonics to sum (default 5).

    Returns
    -------
    scored : list[tuple[float, float]]
        List of (freq_Hz, salience_score), sorted by salience descending.
    """
    max_bin_freq = freqs[-1]
    results = []

    for f0, _ in candidates:
        score = 0.0
        for h in range(1, n_harmonics + 1):
            f_h = f0 * h
            if f_h > max_bin_freq:
                break
            mag = linear_interpolate(freqs, magnitude_spectrum, f_h)
            score += mag / h
        results.append((f0, score))

    # Sort by salience descending
    results.sort(key=lambda x: x[1], reverse=True)
    return results


def score_all_frames(
    spectrogram: np.ndarray,
    freqs: np.ndarray,
    all_candidates: list[list[tuple[float, float]]],
    n_harmonics: int = 5,
) -> list[list[tuple[float, float]]]:
    """Harmonic salience scoring for every frame.

    Parameters
    ----------
    spectrogram : np.ndarray, shape (n_frames, n_bins)
    freqs : np.ndarray, shape (n_bins,)
    all_candidates : list[list[tuple[float, float]]]
        Output of detect_peaks_per_frame.
    n_harmonics : int

    Returns
    -------
    scored_frames : list[list[tuple[float, float]]]
        scored_frames[t] = [(freq, salience), ...], sorted by salience descending.
    """
    n_frames = spectrogram.shape[0]
    results = []
    for t in range(n_frames):
        scored = compute_salience(spectrogram[t], freqs, all_candidates[t], n_harmonics)
        results.append(scored)
    return results

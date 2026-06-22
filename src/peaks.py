"""Spectral peak detection — linear scan + greedy selection.

For each frame of the magnitude spectrogram we:
1. Linear-scan for local maxima (mag[i] > mag[i-1] AND mag[i] > mag[i+1])
2. Sort candidates by amplitude (descending)
3. Greedily deduplicate by enforcing a minimum frequency gap

This is built entirely from scratch — no external peak-finding library.
"""

import numpy as np


def detect_peaks_per_frame(
    magnitudes: np.ndarray,
    freqs: np.ndarray,
    max_peaks: int = 20,
    min_freq: float = 50.0,
    max_freq: float = 4000.0,
    min_gap_cents: float = 50.0,
) -> list[list[tuple[float, float]]]:
    """Detect spectral peaks for each frame of a magnitude spectrogram.

    Algorithm per frame:
      1. Restrict to [min_freq, max_freq].
      2. Find local maxima via linear scan.
      3. Sort by magnitude descending.
      4. Greedy dedup: keep peak only if its frequency is at least
         `min_gap_cents` away from every already-kept peak.

    This is a classic greedy interval-scheduling variant.

    Parameters
    ----------
    magnitudes : np.ndarray, shape (n_frames, n_bins)
        Magnitude spectrogram.
    freqs : np.ndarray, shape (n_bins,)
        Centre frequency of each bin (Hz).
    max_peaks : int
        Maximum number of peaks to return per frame.
    min_freq : float
        Lower frequency bound for peak search (Hz).
    max_freq : float
        Upper frequency bound for peak search (Hz).
    min_gap_cents : float
        Minimum frequency gap between retained peaks, in cents
        (100 cents = 1 semitone).

    Returns
    -------
    candidates : list[list[tuple[float, float]]]
        candidates[t] = [(freq_Hz, magnitude), ...] for frame t,
        sorted by magnitude descending.
    """
    # Frequency mask
    lo_bin = int(np.searchsorted(freqs, min_freq))
    hi_bin = int(np.searchsorted(freqs, max_freq))
    lo_bin = max(1, lo_bin)
    hi_bin = min(len(freqs) - 1, hi_bin)

    n_frames = magnitudes.shape[0]
    results: list[list[tuple[float, float]]] = []

    for t in range(n_frames):
        frame = magnitudes[t]

        # Step 1 & 2: linear scan for local maxima
        peak_indices = []
        for i in range(lo_bin, hi_bin):
            if frame[i] > frame[i - 1] and frame[i] > frame[i + 1]:
                peak_indices.append(i)

        # Step 3: sort by magnitude descending
        peak_indices.sort(key=lambda i: frame[i], reverse=True)

        # Step 4: greedy dedup by frequency gap
        kept: list[tuple[float, float]] = []
        # cent_factor: convert frequency ratio to cents
        # gap_min_ratio = 2^(min_gap_cents / 1200)
        gap_min_ratio = 2.0 ** (min_gap_cents / 1200.0)

        for idx in peak_indices:
            f_peak = freqs[idx]
            # Check against all already-kept peaks
            too_close = False
            for f_kept, _ in kept:
                ratio = max(f_peak, f_kept) / min(f_peak, f_kept)
                if ratio < gap_min_ratio:
                    too_close = True
                    break
            if not too_close:
                kept.append((float(f_peak), float(frame[idx])))
            if len(kept) >= max_peaks:
                break

        results.append(kept)

    return results

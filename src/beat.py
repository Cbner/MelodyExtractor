"""Beat tracking via autocorrelation tempo estimation + DP alignment.

Implements the Ellis 2007 beat tracking algorithm ("Beat Tracking by
Dynamic Programming").  Two stages:

  1. Tempo estimation
     ------------------
     Compute the autocorrelation of the (smoothed) onset envelope via
     FFT:  acf = IFFT(|FFT(x)|^2).  Restrict to positive lags
     corresponding to 60-180 BPM and pick the maximum.  The lag with
     the highest autocorrelation energy gives the beat period ``tau``
     in frames.

  2. Beat DP alignment
     -------------------
     Given the onset envelope O(t) and beat period tau, find the beat
     times {t_i} that maximise:

         sum_i O(t_i)  -  alpha * sum_i (t_i - t_{i-1} - tau)^2

     The first term rewards beats that land on onset peaks; the second
     term penalises deviations from the ideal inter-beat interval.
     This is a continuous-state DP (the state is the previous beat
     time), not a discrete Viterbi DP — but it admits the same
     recursive decomposition:

         C(t) = O(t) + max_{t' < t} { C(t') - alpha * (t - t' - tau)^2 }

     We solve it in O(T^2) by brute-force maximisation over t'.
     For T ~ 12000 frames this is ~150M operations — fast enough in
     numpy.  (Ellis 2007 uses a windowed search for O(T * W) but we
     keep the full search for clarity; the constant is small.)

Built entirely from scratch — only ``numpy`` is used.
"""

from __future__ import annotations

import numpy as np


# Default tempo search range (beats per minute).
TEMPO_BPM_MIN = 60.0
TEMPO_BPM_MAX = 180.0


def smooth_envelope(x: np.ndarray, window: int = 5) -> np.ndarray:
    """Smooth a 1-D envelope with a moving average of length ``window``.

    A tiny helper that avoids ``scipy.signal``; we implement the moving
    average directly via cumulative sum (O(N)).
    """
    if window < 2:
        return x.copy()
    n = len(x)
    half = window // 2
    padded = np.concatenate([
        np.full(half, x[0]),
        x,
        np.full(half, x[-1]),
    ])
    # Cumulative-sum trick for O(N) moving average.
    csum = np.cumsum(padded)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = i
        hi = i + window
        if lo == 0:
            out[i] = csum[hi - 1] / window
        else:
            out[i] = (csum[hi - 1] - csum[lo - 1]) / window
    return out


def estimate_tempo(
    onset_env: np.ndarray,
    frame_rate: float,
    bpm_min: float = TEMPO_BPM_MIN,
    bpm_max: float = TEMPO_BPM_MAX,
) -> float:
    """Estimate the global tempo (BPM) via FFT autocorrelation.

    Parameters
    ----------
    onset_env : np.ndarray, shape (T,)
        Onset strength envelope (e.g. smoothed spectral flux).
    frame_rate : float
        Frames per second.
    bpm_min, bpm_max : float
        Tempo search range in beats per minute.

    Returns
    -------
    float
        Estimated tempo in BPM.
    """
    T = len(onset_env)
    if T < 4:
        return 120.0  # safe default

    # Center the envelope (subtract mean) so the autocorrelation at
    # lag 0 doesn't dominate and mask tempo peaks.
    x = onset_env - onset_env.mean()
    # FFT-based autocorrelation:  acf = IFFT(|FFT(x)|^2)
    # Zero-pad to next power of 2 >= 2T to avoid circular correlation.
    n_fft = 1
    while n_fft < 2 * T:
        n_fft *= 2
    X = np.fft.rfft(x, n=n_fft)
    acf = np.fft.irfft(X * np.conj(X), n=n_fft)[:T]

    # Lag range corresponding to [bpm_min, bpm_max].
    # lag (frames) = frame_rate * 60 / bpm
    lag_min = int(np.floor(frame_rate * 60.0 / bpm_max))
    lag_max = int(np.ceil(frame_rate * 60.0 / bpm_min))
    lag_max = min(lag_max, T - 1)
    if lag_max <= lag_min:
        return 120.0

    # Find the strongest peak in the lag range.  We also apply a small
    # Gaussian window centred at 120 BPM to mildly prefer mid-tempo
    # interpretations when the autocorrelation is ambiguous.
    lags = np.arange(lag_min, lag_max + 1)
    acf_band = acf[lags]
    # Gaussian prior centred at lag corresponding to 120 BPM,
    # sigma = 1 octave (i.e. 0.5..2x the central lag).
    central_lag = frame_rate * 60.0 / 120.0
    sigma = central_lag * 0.5
    prior = np.exp(-0.5 * ((lags - central_lag) / sigma) ** 2)
    score = acf_band * prior
    best_idx = int(np.argmax(score))
    best_lag = float(lags[best_idx])
    bpm = 60.0 * frame_rate / best_lag
    return float(bpm)


def track_beats(
    onset_env: np.ndarray,
    times: np.ndarray,
    frame_rate: float,
    tempo_bpm: float,
    alpha: float = 1.0,
) -> np.ndarray:
    """Align beat times to the onset envelope via DP (Ellis 2007).

    Maximises::

        sum_i O(t_i) - alpha * sum_i (t_i - t_{i-1} - tau)^2

    where ``tau`` is the beat period in frames (from ``tempo_bpm``).

    The onset envelope is L2-normalised before the DP so that ``alpha``
    is scale-independent: a value of 1.0 means a 1-frame deviation
    costs as much as a unit-magnitude onset reward.

    Parameters
    ----------
    onset_env : np.ndarray, shape (T,)
        Onset strength envelope (non-negative).
    times : np.ndarray, shape (T,)
        Frame centre times (s) — only used to map beat frames back
        to seconds.
    frame_rate : float
        Frames per second.
    tempo_bpm : float
        Estimated tempo (from ``estimate_tempo``).
    alpha : float
        Regularity penalty weight (default 1.0, applied to the
        normalised envelope).

    Returns
    -------
    np.ndarray
        Sorted array of beat times in seconds.
    """
    T = len(onset_env)
    if T < 2:
        return np.zeros(0, dtype=np.float64)

    tau = frame_rate * 60.0 / tempo_bpm  # beat period in frames

    # Normalise the onset envelope so alpha is scale-independent.
    # We use max-normalisation (divide by max) rather than L2 so that
    # the strongest onset has reward 1.0, which matches the alpha
    # interpretation: alpha=1 means a 1-frame deviation costs as
    # much as hitting the strongest onset.
    max_val = float(onset_env.max())
    if max_val <= 0:
        return np.zeros(0, dtype=np.float64)
    O = onset_env / max_val

    # DP tables:
    #   C[t]   = best score of a beat sequence ending at frame t
    #   back[t] = previous beat frame (for path reconstruction)
    C = np.full(T, -np.inf, dtype=np.float64)
    back = np.full(T, -1, dtype=np.int64)

    # Search window for the previous beat: beats should be roughly
    # tau apart, so we only search t' in [t - 2*tau, t - 0.5*tau].
    # This is the windowed-search optimisation from Ellis 2007 — it
    # reduces complexity from O(T^2) to O(T * W) with W ~ 1.5*tau.
    half_window = max(1, int(round(tau * 0.5)))
    full_window = max(2, int(round(tau * 2.0)))

    # Initialise: any frame can start the beat sequence with score O(t).
    for t in range(T):
        C[t] = O[t]

    # Fill DP table.
    for t in range(1, T):
        lo = max(0, t - full_window)
        hi = max(0, t - half_window)
        if hi <= lo:
            continue
        # Vectorised inner loop over candidate previous beats.
        prev_indices = np.arange(lo, hi)
        deviations = (t - prev_indices - tau) ** 2
        penalties = alpha * deviations
        scores = C[prev_indices] - penalties
        best_j = int(np.argmax(scores))
        best_score = float(scores[best_j])
        # Only update if this transition improves the score.
        if best_score + O[t] > C[t]:
            C[t] = best_score + O[t]
            back[t] = int(prev_indices[best_j])

    # Backtrack from the best ending frame (anywhere in the last
    # tau frames, to avoid forcing a beat at the very end).
    search_start = max(0, T - int(round(tau)))
    best_end = int(np.argmax(C[search_start:])) + search_start

    beats: list[int] = []
    t = best_end
    while t >= 0 and back[t] >= 0:
        beats.append(t)
        t = int(back[t])
    if t >= 0:
        beats.append(t)
    beats.reverse()

    if len(beats) == 0:
        return np.zeros(0, dtype=np.float64)
    return times[np.array(beats, dtype=np.int64)]

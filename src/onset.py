"""Onset detection: spectral flux + pitch-jump, fused via union.

This module implements the hybrid onset detector described in the
project's optimisation plan.  Two independent onset sources are
computed and merged into a single sorted list of onset times:

  Source A — Spectral flux onsets
      1. Log-compress the magnitude spectrogram: L = log(1 + |STFT|).
      2. Flux(t) = sum over bins of max(0, L[t] - L[t-1]).
      3. Peak-pick Flux with an adaptive threshold
            thresh(t) = median(Flux[t-W:t+W]) + beta * MAD(Flux[t-W:t+W])
         using a sliding-window median (textbook DSA data-structure
         problem; here implemented via per-window sort because the
         window is short, ~9 frames).
      4. Local maxima above thresh(t) are onsets.

  Source B — Pitch-jump onsets (vibrato-aware)
      For each pair of consecutive pitched frames we compute the
      semitone distance d(t) = |12 * log2(f_t / f_{t-1})|.  The
      threshold is adaptive:  thresh(t) = max(100 cents, 1.5 * depth(t))
      where depth(t) is the local vibrato depth from ``vibrato.py``.
      This prevents vibrato cycles from being mis-detected as onsets.

  Fusion
      Union of the two onset streams, with onsets closer than
      ``merge_window_s`` collapsed into a single (earliest) event.
      This is the standard "merge two sorted lists" algorithm (DSA
      topic: two-pointer merge), augmented with a deduplication pass.

The whole module is built from scratch — only ``numpy`` is used.
"""

from __future__ import annotations

import numpy as np

from .vibrato import estimate_vibrato_depth


# ---------------------------------------------------------------------------
# Sliding-window median + MAD helper (used by flux peak picking).
# ---------------------------------------------------------------------------

def _sliding_median(x: np.ndarray, win: int) -> np.ndarray:
    """Sliding-window median with symmetric edge replication.

    Parameters
    ----------
    x : np.ndarray, shape (T,)
    win : int
        Odd window length.

    Returns
    -------
    np.ndarray, shape (T,)
        median(x[t-W/2 : t+W/2+1]) at every position t.
    """
    if win < 1:
        return x.copy()
    if win % 2 == 0:
        win += 1
    half = win // 2
    n = len(x)
    padded = np.concatenate([
        np.full(half, x[0]),
        x,
        np.full(half, x[-1]),
    ])
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        out[i] = np.median(padded[i : i + win])
    return out


def _sliding_mad(x: np.ndarray, win: int, medians: np.ndarray) -> np.ndarray:
    """Sliding-window MAD (median absolute deviation).

    MAD(t) = median(|x[i] - medians[t]|  for i in window around t)

    Parameters
    ----------
    x : np.ndarray, shape (T,)
    win : int
        Odd window length.
    medians : np.ndarray, shape (T,)
        Pre-computed sliding medians (returned by ``_sliding_median``).

    Returns
    -------
    np.ndarray, shape (T,)
    """
    if win < 1:
        return np.zeros_like(x)
    if win % 2 == 0:
        win += 1
    half = win // 2
    n = len(x)
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        dev = np.abs(x[lo:hi] - medians[i])
        out[i] = np.median(dev)
    return out


# ---------------------------------------------------------------------------
# Source A: spectral flux
# ---------------------------------------------------------------------------

def compute_spectral_flux(
    magnitudes: np.ndarray,
    freqs: np.ndarray | None = None,
    min_freq: float = 100.0,
    max_freq: float = 2000.0,
) -> np.ndarray:
    """Log-compressed spectral flux (positive difference sum).

    Flux(t) = sum_bins max(0, log(1 + |STFT[t]|) - log(1 + |STFT[t-1]|))

    The log compression emphasises perceptually-relevant changes at low
    amplitudes and de-emphasises large-magnitude swings in already-loud
    frames.  Only positive differences contribute, because we care about
    *onsets* (energy increases), not offsets.

    When ``freqs`` is provided, the flux is restricted to bins whose
    centre frequency falls in ``[min_freq, max_freq]``.  This focuses
    the onset detector on the melody's frequency range (default
    100-2000 Hz, covering the vocal range) and prevents high-frequency
    content (cymbals, hi-hats, fret noise) from dominating the flux
    envelope — a lightweight alternative to full HPSS.

    Parameters
    ----------
    magnitudes : np.ndarray, shape (T, n_bins)
        Magnitude spectrogram.
    freqs : np.ndarray, shape (n_bins,), optional
        Centre frequency of each bin in Hz.  If None, all bins are used.
    min_freq : float
        Lower bound of the melody frequency range (default 100 Hz).
    max_freq : float
        Upper bound of the melody frequency range (default 2000 Hz).

    Returns
    -------
    np.ndarray, shape (T,)
        Non-negative flux envelope.  Frame 0 is 0 by definition.
    """
    log_mag = np.log1p(magnitudes)

    if freqs is not None:
        band_mask = (freqs >= min_freq) & (freqs <= max_freq)
        log_mag = log_mag[:, band_mask]

    diff = np.diff(log_mag, axis=0)
    pos = np.maximum(diff, 0.0)
    flux = pos.sum(axis=1)
    return np.concatenate([[0.0], flux])


def detect_flux_onsets(
    flux: np.ndarray,
    times: np.ndarray,
    window_s: float = 0.2,
    beta: float = 3.0,
    alpha: float = 0.05,
    frame_rate: float | None = None,
) -> np.ndarray:
    """Peak-pick the flux envelope with an adaptive median + MAD threshold.

    Onset at frame t iff:
        flux[t] > thresh(t)
        flux[t] is a local maximum over a small neighbourhood
        flux[t] > 0 (trivially true for non-silent frames)
    where
        thresh(t) = max(local_median + beta * local_MAD,
                        alpha * global_max_flux)

    The absolute floor ``alpha * global_max`` rejects baseline
    fluctuations (vocal consonants, guitar string noise, reverb tails)
    that the local median + MAD threshold alone is too sensitive to
    catch — in quiet sections the local MAD is tiny and any small flux
    increase would otherwise trigger.

    Parameters
    ----------
    flux : np.ndarray, shape (T,)
        Spectral flux envelope (from ``compute_spectral_flux``).
    times : np.ndarray, shape (T,)
        Centre time (s) of each frame.
    window_s : float
        Adaptive-threshold window length in seconds (default 0.2 s).
    beta : float
        MAD multiplier (default 3.0).
    alpha : float
        Absolute-floor coefficient: threshold is at least
        ``alpha * max(flux)`` (default 0.05).
    frame_rate : float, optional
        Frames per second.  If None, inferred from ``times``.

    Returns
    -------
    np.ndarray
        Sorted array of onset times (seconds).
    """
    T = len(flux)
    if T < 3:
        return np.zeros(0, dtype=np.float64)

    if frame_rate is None:
        if len(times) < 2:
            frame_rate = 1.0 / 0.0232  # fall back to 22050/512
        else:
            frame_rate = 1.0 / float(times[1] - times[0])

    W = max(3, int(round(window_s * frame_rate)))
    if W % 2 == 0:
        W += 1

    medians = _sliding_median(flux, W)
    mads = _sliding_mad(flux, W, medians)
    local_thresh = medians + beta * mads
    # Global absolute floor: rejects baseline noise in quiet sections.
    global_floor = alpha * float(flux.max())
    thresh = np.maximum(local_thresh, global_floor)

    onset_frames: list[int] = []
    for t in range(1, T - 1):
        if flux[t] > thresh[t] and flux[t] > flux[t - 1] and flux[t] >= flux[t + 1]:
            onset_frames.append(t)

    if not onset_frames:
        return np.zeros(0, dtype=np.float64)
    return times[np.array(onset_frames, dtype=np.int64)]


# ---------------------------------------------------------------------------
# Source B: pitch-jump onsets (vibrato-aware)
# ---------------------------------------------------------------------------

def detect_pitch_jumps(
    melody: list[tuple[float, float]],
    times: np.ndarray,
    frame_rate: float | None = None,
    min_semitones: float = 1.0,
    vibrato_factor: float = 1.5,
    vibrato_cap_semitones: float = 6.0,
    window_s: float = 0.3,
) -> np.ndarray:
    """Detect note onsets from pitch jumps in the DP melody path.

    A frame t is an onset iff:
        d(t) > max(min_semitones,
                   min(vibrato_factor * depth(t), vibrato_cap_semitones))
    where d(t) = |12 * log2(f_t / f_{t-1})|  in semitones,
    and depth(t) is the local vibrato depth (also in semitones,
    obtained from ``vibrato.estimate_vibrato_depth``).

    The adaptive threshold prevents vibrato cycles (which can swing
    60-80 cents) from being mis-detected as note onsets, while still
    catching real 1-semitone steps when there is no vibrato.  The cap
    guards against spurious depth estimates at note transitions: a
    real vibrato never exceeds ~200 cents, so any estimate above
    ``vibrato_cap_semitones`` (default 6 semitones = 600 cents) is
    almost certainly an artefact of the step itself, and we fall back
    to the cap rather than masking a genuine onset.

    Parameters
    ----------
    melody : list[tuple[float, float]]
        ``melody[t] = (freq_Hz, salience)`` from ``tracking.track_melody``.
        Use ``SILENCE_FREQ = 0.0`` to indicate silent frames.
    times : np.ndarray, shape (T,)
        Centre time (s) of each frame.
    frame_rate : float, optional
        Frames per second (auto-inferred from ``times`` if None).
    min_semitones : float
        Floor on the adaptive threshold (default 1.0 = 100 cents).
    vibrato_factor : float
        Multiplier on vibrato depth (default 1.5).
    vibrato_cap_semitones : float
        Ceiling on the vibrato-induced threshold contribution (default
        6.0 semitones).  Prevents step artefacts from masking real onsets.
    window_s : float
        Vibrato estimation window (default 0.3 s).

    Returns
    -------
    np.ndarray
        Sorted array of onset times (seconds).
    """
    T = len(melody)
    if T < 2:
        return np.zeros(0, dtype=np.float64)

    if frame_rate is None:
        if len(times) < 2:
            frame_rate = 1.0 / 0.0232
        else:
            frame_rate = 1.0 / float(times[1] - times[0])

    # --- Build pitch contour in cents (relative to A4 = 440 Hz).
    # Silent frames (freq <= 0) are filled by NaN; the vibrato module
    # handles NaNs via local interpolation.
    freqs = np.array([f for f, _ in melody], dtype=np.float64)
    valid = freqs > 0
    if not valid.any():
        return np.zeros(0, dtype=np.float64)

    pitch_cents = np.full(T, np.nan, dtype=np.float64)
    pitch_cents[valid] = 1200.0 * np.log2(freqs[valid] / 440.0)

    # --- Estimate vibrato depth (in cents) and convert to semitones.
    depth_cents = estimate_vibrato_depth(pitch_cents, frame_rate, window_s=window_s)
    depth_semitones = depth_cents / 100.0

    # --- Adaptive threshold per frame, with cap to guard against
    #     spurious depth estimates at note transitions.
    vibrato_term = np.minimum(vibrato_factor * depth_semitones, vibrato_cap_semitones)
    thresh = np.maximum(min_semitones, vibrato_term)

    onset_frames: list[int] = []
    for t in range(1, T):
        f_prev = melody[t - 1][0]
        f_curr = melody[t][0]
        if f_prev <= 0 or f_curr <= 0:
            # Entering / leaving silence is itself an onset signal,
            # but the flux source will catch most such events; we
            # ignore silence boundaries here to avoid double-counting.
            continue
        d = abs(12.0 * np.log2(f_curr / f_prev))
        if d > thresh[t]:
            onset_frames.append(t)

    if not onset_frames:
        return np.zeros(0, dtype=np.float64)
    return times[np.array(onset_frames, dtype=np.int64)]


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

def merge_onsets(
    onsets_a: np.ndarray,
    onsets_b: np.ndarray,
    merge_window_s: float = 0.05,
) -> np.ndarray:
    """Union of two onset streams with window-based deduplication.

    Two-pointer merge of the two sorted onset arrays; if two onsets
    (from the same or different sources) fall within ``merge_window_s``
    of each other, the earlier one is kept and the later is dropped.

    Parameters
    ----------
    onsets_a, onsets_b : np.ndarray
        Sorted arrays of onset times (seconds).
    merge_window_s : float
        Merge window (default 50 ms).  Onsets within this distance are
        considered the same event.

    Returns
    -------
    np.ndarray
        Sorted, deduplicated onset times.
    """
    i = j = 0
    merged: list[float] = []

    while i < len(onsets_a) and j < len(onsets_b):
        if onsets_a[i] <= onsets_b[j]:
            merged.append(float(onsets_a[i]))
            i += 1
        else:
            merged.append(float(onsets_b[j]))
            j += 1

    while i < len(onsets_a):
        merged.append(float(onsets_a[i]))
        i += 1
    while j < len(onsets_b):
        merged.append(float(onsets_b[j]))
        j += 1

    if not merged:
        return np.zeros(0, dtype=np.float64)

    # Deduplication pass: drop any onset within merge_window_s of the
    # previously kept onset.
    dedup: list[float] = [merged[0]]
    for t in merged[1:]:
        if t - dedup[-1] >= merge_window_s:
            dedup.append(t)
    return np.array(dedup, dtype=np.float64)


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------

def detect_onsets(
    magnitudes: np.ndarray,
    melody: list[tuple[float, float]],
    times: np.ndarray,
    freqs: np.ndarray | None = None,
    flux_window_s: float = 0.2,
    flux_beta: float = 3.0,
    flux_alpha: float = 0.05,
    flux_min_freq: float = 100.0,
    flux_max_freq: float = 2000.0,
    vibrato_window_s: float = 0.3,
    min_semitones: float = 1.0,
    vibrato_factor: float = 1.5,
    merge_window_s: float = 0.05,
) -> np.ndarray:
    """Run hybrid onset detection and return a sorted onset-time array.

    Parameters mirror the sub-functions; see their docstrings for detail.

    Returns
    -------
    np.ndarray
        Sorted onset times in seconds.
    """
    flux = compute_spectral_flux(
        magnitudes, freqs=freqs, min_freq=flux_min_freq, max_freq=flux_max_freq
    )
    onsets_flux = detect_flux_onsets(
        flux, times, window_s=flux_window_s, beta=flux_beta, alpha=flux_alpha
    )
    onsets_pitch = detect_pitch_jumps(
        melody, times,
        frame_rate=None,
        min_semitones=min_semitones,
        vibrato_factor=vibrato_factor,
        window_s=vibrato_window_s,
    )
    return merge_onsets(onsets_flux, onsets_pitch, merge_window_s)

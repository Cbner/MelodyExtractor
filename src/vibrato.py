"""Vibrato depth estimation via detrending + bandpass FFT.

For each frame we slide a window over the pitch contour (in cents),
detrend it with a linear least-squares fit (removes macro pitch motion
such as glissando and note transitions), and measure the amplitude of
energy within the 4-8 Hz band — the typical range of human / string
vibrato.  The resulting per-frame depth estimate is used downstream by
``onset.detect_pitch_jumps`` to set an adaptive pitch-jump threshold:
jumps that exceed ``max(100 cents, 1.5 * depth)`` are treated as note
onsets.

Algorithm (per frame t):
  1. Take window p[t-W/2 : t+W/2+1] of pitch contour (cents).
  2. Subtract a linear least-squares fit -> detrended residual r[.].
  3. Apply Hann window, take rFFT.
  4. Sum energy in [4, 8] Hz (using frame rate sr_frame = 1 / hop_dt).
  5. Amplitude estimate = 2 * sqrt(energy) / sum(hann)  (single-sided).
  6. Edge frames use symmetric padding; output is smoothed by a 3-frame
     median to remove isolated spikes.

This module is built from scratch — only ``numpy.fft`` is used as
infrastructure (same FFT routine as ``stft.py``), in keeping with the
project's self-implementation requirement.
"""

from __future__ import annotations

import numpy as np

from .utils import hann_window


# Typical vibrato frequency range (Hz) for voice / strings.
VIBRATO_FMIN = 4.0
VIBRATO_FMAX = 8.0


def _linear_detrend(y: np.ndarray) -> np.ndarray:
    """Remove the best straight-line fit from y and return the residual.

    Uses the normal-equation form of least squares with two predictors
    (constant + slope).  This is a textbook linear-algebra primitive;
    we keep it explicit rather than calling ``numpy.polyfit`` so the
    mechanism stays visible.

    Parameters
    ----------
    y : np.ndarray, shape (W,)

    Returns
    -------
    np.ndarray, shape (W,)
        Residual after subtracting the linear fit.
    """
    n = len(y)
    # Design matrix: [1, t] for t = 0..n-1
    t = np.arange(n, dtype=np.float64)
    A = np.column_stack([np.ones(n), t])
    # Solve (A^T A) coef = A^T y via the closed-form 2x2 system
    # (avoids a general linear solver; numerically fine for n ~ 13).
    s_tt = float((t * t).sum())
    s_t = float(t.sum())
    denom = n * s_tt - s_t * s_t
    if abs(denom) < 1e-12:
        # Degenerate window (all same t, e.g. n == 1) — just subtract mean.
        return y - float(y.mean())
    s_y = float(y.sum())
    s_ty = float((t * y).sum())
    slope = (n * s_ty - s_t * s_y) / denom
    intercept = (s_y - slope * s_t) / n
    return y - (intercept + slope * t)


def _median_1d(x: np.ndarray, win: int) -> np.ndarray:
    """1-D median filter with symmetric edge padding.

    A small DSA-flavoured helper: median is the canonical order-statistic
    operation, and we apply it at every position with a sliding window.
    For window size ``win`` we sort the (at most) ``win`` samples and
    pick the middle — O(T * win * log win), which is fine for our
    short contours (T ~ thousands, win = 3).

    Parameters
    ----------
    x : np.ndarray, shape (T,)
    win : int
        Window length, must be odd.

    Returns
    -------
    np.ndarray, shape (T,)
    """
    if win < 1:
        return x.copy()
    if win % 2 == 0:
        win += 1
    half = win // 2
    n = len(x)
    out = np.empty(n, dtype=x.dtype)
    padded = np.concatenate([
        np.full(half, x[0]),
        x,
        np.full(half, x[-1]),
    ])
    for i in range(n):
        out[i] = np.median(padded[i : i + win])
    return out


def estimate_vibrato_depth(
    pitch_cents: np.ndarray,
    frame_rate: float,
    window_s: float = 0.3,
    fmin: float = VIBRATO_FMIN,
    fmax: float = VIBRATO_FMAX,
    smooth_win: int = 3,
) -> np.ndarray:
    """Per-frame vibrato depth estimate (in cents).

    Parameters
    ----------
    pitch_cents : np.ndarray, shape (T,)
        Pitch contour in cents (e.g. ``1200 * log2(freq / 440) + 6900``
        or any affine transform of it — only relative motion matters
        because we detrend).  Silent frames should be NaN-filled by the
        caller, or set to the previous valid value (we handle NaNs by
        local interpolation).
    frame_rate : float
        Frames per second (``sr / hop_size``).
    window_s : float
        Estimation window length in seconds (default 0.3 s ≈ 13 frames
        @ hop=512, sr=22050).  Must cover at least 1.5 vibrato cycles.
    fmin, fmax : float
        Vibrato band limits in Hz (default 4-8 Hz).
    smooth_win : int
        Final median-smoothing window (default 3 frames).

    Returns
    -------
    np.ndarray, shape (T,)
        Non-negative vibrato depth in cents.  Frames with no detectable
        vibrato return 0.
    """
    T = len(pitch_cents)
    if T == 0:
        return np.zeros(0, dtype=np.float64)

    # --- Pre-clean: replace NaNs (silent frames) by local forward-fill.
    pc = pitch_cents.astype(np.float64).copy()
    if np.isnan(pc).any():
        last = np.nan
        for i in range(T):
            if np.isnan(pc[i]):
                if np.isnan(last):
                    # No prior value yet — back-fill from next valid.
                    j = i + 1
                    while j < T and np.isnan(pc[j]):
                        j += 1
                    last = pc[j] if j < T else 0.0
                pc[i] = last
            else:
                last = pc[i]

    # --- Window length in frames (force odd for symmetric padding).
    W = max(5, int(round(window_s * frame_rate)))
    if W % 2 == 0:
        W += 1
    half = W // 2

    # Hann window applied to each segment before FFT (reduces leakage).
    hann = hann_window(W)

    # Pre-compute FFT bin frequencies for the W-length window.
    # rfftfreq gives cycles/sample; multiply by frame_rate -> Hz.
    bin_freqs = np.fft.rfftfreq(W, d=1.0 / frame_rate)
    band_mask = (bin_freqs >= fmin) & (bin_freqs <= fmax)

    # Normalisation: sum of squared Hann values, used to convert a
    # band-energy sum into a per-bin amplitude estimate.  For a real
    # sinusoid A*cos(.) windowed by h, the rFFT power spectrum summed
    # over positive frequencies equals A^2 * sum(h^2) / 2 (half the
    # energy lives in the negative frequencies).  Hence
    #     A = sqrt(2 * energy / sum(h^2)).
    hann_sq_sum = float((hann * hann).sum())

    depths = np.zeros(T, dtype=np.float64)

    # Only estimate vibrato at frames whose full window lies inside the
    # original signal.  Edge frames would require extrapolating the
    # contour, and replicated padding breaks the linear trend that
    # ``_linear_detrend`` is supposed to remove — leaving a spurious
    # residual that masquerades as vibrato.  At the edges we return 0
    # (no vibrato detected), which makes the downstream pitch-jump
    # threshold fall back to its 100-cent floor — a safe default.
    interior_lo = half
    interior_hi = T - half

    for t in range(interior_lo, interior_hi):
        # Centre the window at frame t in the original contour.
        # We are in the interior, so the full window fits without padding.
        seg = pc[t - half : t + half + 1]
        # 1. Detrend (remove linear pitch motion over the window).
        residual = _linear_detrend(seg)
        # 2. Window + FFT.
        windowed = residual * hann
        spec = np.fft.rfft(windowed)
        mag = np.abs(spec)
        # 3. Sum energy (|X|^2) inside the vibrato band.
        energy = float((mag[band_mask] ** 2).sum())
        if energy <= 0.0 or hann_sq_sum <= 0.0:
            depths[t] = 0.0
            continue
        # 4. Recover sinusoid amplitude from band energy.
        #    A = sqrt(2 * energy / sum(h^2))
        amplitude = np.sqrt(2.0 * energy / hann_sq_sum)
        # amplitude is in cents (because the input was in cents).
        depths[t] = float(amplitude)

    # --- Smooth out isolated spikes with a 3-frame median.
    depths = _median_1d(depths, smooth_win)

    # Ensure non-negative (numerical noise can push slightly below 0).
    np.clip(depths, 0.0, None, out=depths)
    return depths

"""Short-Time Fourier Transform using numpy.fft + self-implemented Hann window.

This is the first stage of the melody extraction pipeline.  We use numpy's FFT
(which is a textbook divide-and-conquer algorithm) and our own Hann window from
utils.py.  No high-level audio analysis library is used.
"""

import numpy as np
from .utils import hann_window


def compute_stft(
    audio: np.ndarray,
    sr: int,
    window_size: int = 2048,
    hop_size: int = 512,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the magnitude spectrogram via STFT.

    The STFT slices the signal into overlapping frames of length `window_size`,
    applies a Hann window, and computes the magnitude of the FFT for each.

    Parameters
    ----------
    audio : np.ndarray, shape (n_samples,)
        Mono audio signal.
    sr : int
        Sample rate in Hz.
    window_size : int
        FFT size (and window length) in samples.  Default 2048.
    hop_size : int
        Step between consecutive frames in samples.  Default 512.

    Returns
    -------
    spectrogram : np.ndarray, shape (n_frames, n_bins)
        Magnitude spectrogram.  n_bins = window_size // 2 + 1.
    freqs : np.ndarray, shape (n_bins,)
        Centre frequency (Hz) of each FFT bin.
    times : np.ndarray, shape (n_frames,)
        Centre time (s) of each frame.
    """
    n = len(audio)
    n_frames = max(1, (n - window_size) // hop_size + 1)
    n_bins = window_size // 2 + 1

    window = hann_window(window_size)
    spectrogram = np.zeros((n_frames, n_bins), dtype=np.float64)

    for frame_idx in range(n_frames):
        start = frame_idx * hop_size
        chunk = audio[start : start + window_size] * window
        # Zero-pad if chunk is shorter than window_size (shouldn't happen)
        if len(chunk) < window_size:
            padded = np.zeros(window_size, dtype=np.float64)
            padded[: len(chunk)] = chunk
            chunk = padded
        fft = np.fft.rfft(chunk)
        spectrogram[frame_idx] = np.abs(fft)

    freqs = np.fft.rfftfreq(window_size, d=1.0 / sr)
    times = np.arange(n_frames) * hop_size / sr

    return spectrogram, freqs, times

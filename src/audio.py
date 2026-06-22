"""Audio loading, mono conversion, and resampling."""

import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio(filepath: str, target_sr: int = 22050) -> tuple[np.ndarray, int]:
    """Load an audio file and convert to mono at target sample rate.

    Supports .wav natively via soundfile, and .mp3 (or any other format
    that ffmpeg can decode) by auto-converting to temporary WAV first.

    Parameters
    ----------
    filepath : str
        Path to a .wav or .mp3 file.
    target_sr : int
        Desired output sample rate in Hz.  Default 22050.

    Returns
    -------
    audio : np.ndarray, shape (n_samples,)
        Mono audio signal at target_sr.
    sr : int
        Actual sample rate (== target_sr on success).
    """
    ext = os.path.splitext(filepath)[1].lower()

    if ext == ".wav":
        return _load_wav(filepath, target_sr)
    else:
        return _load_via_ffmpeg(filepath, target_sr)


def _load_wav(filepath: str, target_sr: int) -> tuple[np.ndarray, int]:
    """Load a .wav file via soundfile (thin libsndfile wrapper)."""
    data, orig_sr = sf.read(filepath, always_2d=True)

    if data.ndim == 2 and data.shape[1] > 1:
        mono = data.mean(axis=1)
    else:
        mono = data[:, 0] if data.ndim == 2 else data

    if orig_sr != target_sr:
        from math import gcd
        g = gcd(orig_sr, target_sr)
        up = target_sr // g
        down = orig_sr // g
        mono = resample_poly(mono, up, down)

    return mono.astype(np.float64), target_sr


def _load_via_ffmpeg(filepath: str, target_sr: int) -> tuple[np.ndarray, int]:
    """Convert any audio format to raw PCM via ffmpeg, then load with numpy."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        cmd = [
            "ffmpeg", "-y",
            "-i", filepath,
            "-ac", "1",
            "-ar", str(target_sr),
            "-f", "wav",
            "-loglevel", "error",
            tmp_path,
        ]
        subprocess.run(cmd, check=True)
        return _load_wav(tmp_path, target_sr)
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

"""Tests for spectral peak detection."""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.peaks import detect_peaks_per_frame


def make_sine_spectrum(freqs, peak_freqs, peak_mags):
    """Create a synthetic magnitude spectrum with peaks at given frequencies."""
    mag = np.zeros_like(freqs)
    for f, m in zip(peak_freqs, peak_mags):
        # Find closest bin
        idx = np.argmin(np.abs(freqs - f))
        mag[idx] = m
    return mag


def test_single_peak():
    freqs = np.linspace(0, 8000, 4097)
    mag = make_sine_spectrum(freqs, [440.0], [10.0])
    mag = mag.reshape(1, -1)

    result = detect_peaks_per_frame(mag, freqs, max_peaks=10)
    assert len(result) == 1
    assert len(result[0]) == 1
    assert abs(result[0][0][0] - 440.0) < 10.0  # freq within 10 Hz
    assert result[0][0][1] == 10.0


def test_multiple_peaks_sorted_by_mag():
    freqs = np.linspace(0, 8000, 4097)
    mag = make_sine_spectrum(freqs, [440, 880, 220], [5.0, 10.0, 3.0])
    mag = mag.reshape(1, -1)

    result = detect_peaks_per_frame(mag, freqs, max_peaks=10)
    assert len(result[0]) == 3
    # Should be sorted by magnitude descending
    assert result[0][0][1] == 10.0  # 880 Hz
    assert result[0][1][1] == 5.0   # 440 Hz
    assert result[0][2][1] == 3.0   # 220 Hz


def test_frequency_gap_dedup():
    """Closely spaced peaks should be deduplicated."""
    freqs = np.linspace(0, 8000, 4097)
    # Two peaks within 50 cents (~3% at low freq)
    mag = make_sine_spectrum(freqs, [440.0, 445.0, 880.0], [10.0, 9.0, 8.0])
    mag = mag.reshape(1, -1)

    result = detect_peaks_per_frame(mag, freqs, max_peaks=10, min_gap_cents=50.0)
    # 440 and 445 are too close; should only keep one of them + 880
    assert len(result[0]) == 2


def test_max_peaks_limit():
    freqs = np.linspace(0, 8000, 4097)
    many_freqs = [100 * i for i in range(1, 31)]  # 30 peaks
    mag = make_sine_spectrum(freqs, many_freqs, [1.0] * 30)
    mag = mag.reshape(1, -1)

    result = detect_peaks_per_frame(mag, freqs, max_peaks=5)
    assert len(result[0]) <= 5


def test_frequency_bounds():
    freqs = np.linspace(0, 8000, 4097)
    # Peak below min_freq and above max_freq should be ignored
    mag = make_sine_spectrum(freqs, [30.0, 440.0, 5000.0], [10.0, 8.0, 10.0])
    mag = mag.reshape(1, -1)

    result = detect_peaks_per_frame(
        mag, freqs, max_peaks=10, min_freq=50.0, max_freq=4000.0
    )
    assert len(result[0]) == 1
    assert abs(result[0][0][0] - 440.0) < 10.0

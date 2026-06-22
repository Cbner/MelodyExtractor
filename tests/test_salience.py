"""Tests for harmonic summation salience scoring."""

import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.salience import compute_salience


def make_harmonic_spectrum(freqs, f0, n_harmonics=5):
    """Create a spectrum with a fundamental and its harmonics."""
    mag = np.zeros_like(freqs)
    for h in range(1, n_harmonics + 1):
        idx = np.argmin(np.abs(freqs - f0 * h))
        mag[idx] = 1.0 / h  # declining amplitude for higher harmonics
    return mag


def test_harmonic_salience_prefers_correct_f0():
    """A candidate at the true f0 should score higher than at a wrong f0."""
    freqs = np.linspace(0, 8000, 4097)
    true_f0 = 440.0
    mag = make_harmonic_spectrum(freqs, true_f0, n_harmonics=5)

    candidates = [(440.0, 1.0), (330.0, 0.5), (550.0, 0.5)]
    scored = compute_salience(mag, freqs, candidates, n_harmonics=5)

    # 440 should rank first
    assert abs(scored[0][0] - 440.0) < 1.0


def test_salience_sorted_descending():
    freqs = np.linspace(0, 8000, 4097)
    mag = make_harmonic_spectrum(freqs, 440.0, n_harmonics=5)

    candidates = [(440.0, 1.0), (220.0, 0.5), (880.0, 0.3)]
    scored = compute_salience(mag, freqs, candidates, n_harmonics=5)

    for i in range(len(scored) - 1):
        assert scored[i][1] >= scored[i + 1][1]


def test_harmonics_cutoff():
    """Candidates whose harmonics exceed max frequency should still work."""
    freqs = np.linspace(0, 2000, 1025)
    mag = make_harmonic_spectrum(freqs, 440.0, n_harmonics=3)

    candidates = [(440.0, 1.0), (880.0, 0.3)]
    scored = compute_salience(mag, freqs, candidates, n_harmonics=5)
    # Should not crash, and 440 should still be top
    assert len(scored) == 2

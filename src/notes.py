"""Frequency / MIDI / note-name conversion with binary search.

All melodic pitch representations ultimately rest on the twelve-tone
equal-temperament scale:

    MIDI = 69 + 12 * log2(f / 440)

where MIDI note 69 = A4 = 440 Hz.  This module provides:
- Closed-form freq -> MIDI and MIDI -> note name (O(1))
- Binary search to find the nearest frequency bin in a sorted array (O(log N))
"""

import numpy as np

# Note names for equal temperament, starting from C
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def freq_to_midi(freq: float) -> float:
    """Convert frequency (Hz) to MIDI note number (float).

    Uses the closed-form equal-temperament formula.  Returns a float so
    sub-semitone pitch deviations are preserved.

    Parameters
    ----------
    freq : float
        Frequency in Hz.  Must be > 0.

    Returns
    -------
    float
    """
    return 69.0 + 12.0 * np.log2(freq / 440.0)


def midi_to_note_name(midi: float) -> str:
    """Convert a MIDI note number to a note name with octave.

    Examples: 69 -> "A4", 60 -> "C4", 61 -> "C#4", 70 -> "A#4"

    Parameters
    ----------
    midi : float
        MIDI note number.

    Returns
    -------
    str
        Note name, e.g. "C4", "F#5".
    """
    midi_int = int(round(midi))
    octave = (midi_int // 12) - 1
    name = NOTE_NAMES[midi_int % 12]
    return f"{name}{octave}"


def freq_to_note_name(freq: float) -> str:
    """Convert frequency (Hz) directly to note name.

    Convenience wrapper: freq -> MIDI -> note name.

    Parameters
    ----------
    freq : float
        Frequency in Hz.

    Returns
    -------
    str
    """
    return midi_to_note_name(freq_to_midi(freq))


def freq_to_binary_search(freq: float, freq_array: np.ndarray) -> int:
    """Find the index of the closest frequency in a sorted array via binary search.

    This demonstrates the binary search algorithm (course topic).  Uses
    np.searchsorted for the initial probe, then picks the closer of the two
    adjacent bins.

    Parameters
    ----------
    freq : float
        Target frequency in Hz.
    freq_array : np.ndarray
        Sorted array of frequencies (ascending).

    Returns
    -------
    int
        Index of the nearest frequency in freq_array.
    """
    idx = np.searchsorted(freq_array, freq)

    if idx == 0:
        return 0
    if idx >= len(freq_array):
        return len(freq_array) - 1

    # Compare distances to left and right neighbours
    left = freq_array[idx - 1]
    right = freq_array[idx]
    if freq - left <= right - freq:
        return idx - 1
    else:
        return idx

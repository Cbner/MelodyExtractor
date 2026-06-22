"""Utilities for loading ground-truth annotations and converting between
note-level and frame-level representations.

Ground truth format (``data/candles_gt.txt``)::

    # onset(s)  offset(s)  midi
    0.340       0.820      64
    0.820       1.290      67
    ...

Lines starting with ``#`` are ignored.  Fields are whitespace-separated.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np


def load_note_gt(path: str) -> list[tuple[float, float, int]]:
    """Load a note-level ground-truth annotation file.

    Parameters
    ----------
    path : str
        Path to a text file with ``onset  offset  midi`` per line.

    Returns
    -------
    list[tuple[float, float, int]]
        Sorted list of ``(onset_s, offset_s, midi_int)``.
    """
    notes: list[tuple[float, float, int]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            try:
                onset = float(parts[0])
                offset = float(parts[1])
                midi = int(round(float(parts[2])))
            except ValueError:
                continue
            notes.append((onset, offset, midi))
    notes.sort(key=lambda n: n[0])
    return notes


def midi_to_freq(midi: float) -> float:
    """MIDI note number -> frequency in Hz."""
    return 440.0 * 2.0 ** ((midi - 69.0) / 12.0)


def notes_to_f0_frames(
    notes: Iterable[tuple[float, float, int]],
    times: np.ndarray,
) -> np.ndarray:
    """Expand note-level ground truth into a frame-level f0 contour.

    For each frame time ``t``, if ``t`` falls inside some note's
    ``[onset, offset)`` interval, the output is that note's frequency;
    otherwise the output is 0 (silence).  If two notes overlap (which
    should not happen in a monophonic annotation but we guard against
    it anyway), the earlier note wins.

    This is a classic interval-fill problem: sort note start events and
    note end events, then sweep through frame times maintaining the
    currently-active note.  O(N_notes log N_notes + N_notes + T) after
    sorting.

    Parameters
    ----------
    notes : iterable of (onset, offset, midi)
    times : np.ndarray, shape (T,)
        Frame centre times (s).

    Returns
    -------
    np.ndarray, shape (T,)
        f0 in Hz at each frame (0 = silence).
    """
    note_list = sorted(notes, key=lambda n: n[0])
    if len(note_list) == 0:
        return np.zeros(len(times), dtype=np.float64)

    # Event list: (time, +1, freq) for note on, (time, -1, freq) for note off.
    events: list[tuple[float, int, float]] = []
    for onset, offset, midi in note_list:
        freq = midi_to_freq(float(midi))
        events.append((onset, +1, freq))
        events.append((offset, -1, freq))
    events.sort(key=lambda e: (e[0], -e[1]))  # note-ons before note-offs at tie

    out = np.zeros(len(times), dtype=np.float64)
    active_freq = 0.0
    active_count = 0
    ei = 0
    for ti, t in enumerate(times):
        # Process all events that occur at or before t.
        while ei < len(events) and events[ei][0] <= t:
            _, sign, freq = events[ei]
            if sign > 0:
                if active_count == 0:
                    active_freq = freq
                active_count += 1
            else:
                active_count = max(0, active_count - 1)
                if active_count == 0:
                    active_freq = 0.0
            ei += 1
        out[ti] = active_freq if active_count > 0 else 0.0
    return out


def melody_to_f0_frames(
    melody: list[tuple[float, float]],
    times: np.ndarray,
) -> np.ndarray:
    """Convert a (freq, salience) per-frame melody path to an f0 array.

    Silent frames (``freq <= 0``) become 0.0 — matching the convention
    used by ``mir_eval.melody.evaluate``.

    Parameters
    ----------
    melody : list[tuple[float, float]]
    times : np.ndarray

    Returns
    -------
    np.ndarray, shape (T,)
    """
    out = np.zeros(len(times), dtype=np.float64)
    for t, (f, _) in enumerate(melody):
        if t >= len(out):
            break
        if f > 0:
            out[t] = float(f)
    return out

"""Output generation: note segmentation, MIDI export, text score, plot.

The note segmentation step converts a per-frame melody path
(``list[(freq, salience)]``) plus a list of onset times into a list of
discrete notes.  Each onset defines a note's start; the next onset
defines its end (further truncated at the last non-silent frame, to
avoid extending a note into a trailing silence).  Pitch within a note
is decided by a salience-weighted histogram argmax over MIDI integer
bins — a robust statistic that naturally down-weights DP outlier
frames and silent frames (salience = 0).
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pretty_midi

from .notes import freq_to_midi, midi_to_note_name
from .tracking import SILENCE_FREQ


# ---------------------------------------------------------------------------
# Note segmentation
# ---------------------------------------------------------------------------

# One-hop "release tail" appended after the last non-silent frame so
# notes do not end too abruptly.  Caller can override.
DEFAULT_RELEASE_HOP = 1


def notes_from_melody(
    melody: list[tuple[float, float]],
    times: np.ndarray,
    onsets: np.ndarray,
    min_note_duration: float = 0.05,
    min_note_salience: float = 1.0,
    release_hops: int = DEFAULT_RELEASE_HOP,
    merge_same_pitch: bool = True,
    max_gap_s: float = 0.15,
) -> list[tuple[float, float, int, float]]:
    """Segment a per-frame melody path into discrete notes.

    Parameters
    ----------
    melody : list[tuple[float, float]]
        ``melody[t] = (freq_Hz, salience)`` from ``tracking.track_melody``
        (post-processed by ``postprocess.selective_weighted_median_filter``).
    times : np.ndarray, shape (T,)
        Centre time (s) of each frame.
    onsets : np.ndarray
        Sorted array of onset times (s) from ``onset.detect_onsets``.
    min_note_duration : float
        Notes shorter than this are dropped (default 0.05 s).
    min_note_salience : float
        Notes whose total salience (summed over all frames in the
        interval) falls below this are dropped as noise (default 1.0).
        This filters out frames where the DP picked a spurious
        harmonic with near-zero salience during silent intro/outro.
    release_hops : int
        Number of hop frames to append as a release tail after the last
        non-silent frame (default 1).  Clamped so the tail does not
        overlap the next note's start.
    merge_same_pitch : bool
        If True (default), consecutive notes with the same MIDI pitch
        and gap <= ``max_gap_s`` are merged into a single note.  This
        counteracts flux-driven over-segmentation of sustained notes.
    max_gap_s : float
        Maximum gap for same-pitch merging (default 0.15 s).

    Returns
    -------
    list[tuple[float, float, int, float]]
        Each tuple is ``(start_s, end_s, midi_int, total_salience)``.
    """
    T = len(melody)
    if T == 0 or len(onsets) == 0:
        return []

    hop_dt = float(times[1] - times[0]) if T > 1 else 0.0232

    # Build onset frame indices by searching ``times`` for each onset.
    onset_frames = np.searchsorted(times, onsets, side="left")
    onset_frames = np.clip(onset_frames, 0, T - 1)

    # Append a sentinel "end" frame one past the last frame, so the
    # final note has an explicit upper bound.
    boundaries = list(onset_frames) + [T]

    notes: list[tuple[float, float, int, float]] = []
    for i in range(len(boundaries) - 1):
        start_f = int(boundaries[i])
        end_f = int(boundaries[i + 1])

        # --- Truncate the note's end at the last non-silent frame.
        last_pitched = -1
        for t in range(start_f, end_f):
            if melody[t][0] > SILENCE_FREQ:
                last_pitched = t
        if last_pitched < 0:
            # Entire interval is silent -> skip.
            continue
        # Clamp the release tail so it does not cross the next onset
        # boundary (avoids overlapping with the next note).
        end_truncated = min(end_f - 1, last_pitched + release_hops)
        end_truncated = max(start_f, end_truncated)  # safety

        start_time = float(times[start_f])
        end_time = float(times[end_truncated]) + hop_dt
        if end_time - start_time < min_note_duration:
            continue

        # --- Salience-weighted histogram argmax over MIDI bins.
        hist = np.zeros(128, dtype=np.float64)
        total_sal = 0.0
        for t in range(start_f, end_truncated + 1):
            f, s = melody[t]
            if f <= SILENCE_FREQ:
                continue
            midi = int(round(freq_to_midi(f)))
            if 0 <= midi < 128:
                hist[midi] += max(0.0, float(s))
                total_sal += max(0.0, float(s))

        if total_sal < min_note_salience:
            continue

        midi_int = int(np.argmax(hist))
        notes.append((start_time, end_time, midi_int, float(total_sal)))

    # --- Post-process: merge consecutive same-pitch notes whose gap is
    # small.  Flux onsets fire on every syllable articulation, so a
    # single sustained note often gets split into several same-pitch
    # fragments.  Merging fragments of the same MIDI pitch that are
    # separated by less than ``max_gap_s`` reconstructs the true note.
    if merge_same_pitch:
        notes = _merge_same_pitch_notes(notes, max_gap_s=max_gap_s)

    return notes


def _merge_same_pitch_notes(
    notes: list[tuple[float, float, int, float]],
    max_gap_s: float = 0.15,
) -> list[tuple[float, float, int, float]]:
    """Merge consecutive notes with the same MIDI pitch and small gap.

    Parameters
    ----------
    notes : list of (start, end, midi, salience)
        Must be sorted by start time.
    max_gap_s : float
        Maximum gap between two consecutive same-pitch notes for them
        to be merged (default 0.15 s).  Gaps larger than this are
        considered real rests and the notes are kept separate.

    Returns
    -------
    list of (start, end, midi, salience)
    """
    if len(notes) <= 1:
        return notes
    merged: list[tuple[float, float, int, float]] = [notes[0]]
    for start, end, midi, sal in notes[1:]:
        prev_start, prev_end, prev_midi, prev_sal = merged[-1]
        if midi == prev_midi and (start - prev_end) <= max_gap_s:
            # Merge: extend the previous note's end and accumulate salience.
            merged[-1] = (prev_start, max(prev_end, end), prev_midi, prev_sal + sal)
        else:
            merged.append((start, end, midi, sal))
    return merged


# --- MIDI export -------------------------------------------------------------

def _render_arpeggio(
    notes: list[int],
    start: float,
    end: float,
    velocity: int,
    pattern: str = "alberti",
) -> list[pretty_midi.Note]:
    """Render a chord as an arpeggio (broken chord) across [start, end].

    Patterns:
      - "block": all notes held for the full duration (not arpeggiated)
      - "ascending": 1-3-5-1'-3'-5'... evenly spaced
      - "alberti": 1-5-3-5-1-5-3-5... (classic Alberti bass)
      - "rolling": 1-3-5-3-1-3-5-3... (rolling pattern)

    Parameters
    ----------
    notes : list[int]
        MIDI note numbers for the chord tones (ascending).
    start, end : float
        Time interval in seconds.
    velocity : int
        MIDI velocity.
    pattern : str
        Arpeggiation pattern.

    Returns
    -------
    list[pretty_midi.Note]
    """
    if not notes:
        return []

    duration = end - start
    if duration <= 0:
        return []

    if pattern == "block" or len(notes) == 1:
        return [
            pretty_midi.Note(velocity=velocity, pitch=int(m), start=start, end=end)
            for m in notes
        ]

    # Build the arpeggiation sequence by extending into the next octave
    # if the pattern requires more notes than the chord has.
    # For a triad (3 notes), extend to 6 notes (add octave-up root, etc.)
    extended = list(notes) + [n + 12 for n in notes]  # one octave up

    if pattern == "ascending":
        seq = extended
    elif pattern == "alberti":
        # 1-5-3-5 repeating: root, fifth, third, fifth, ...
        if len(notes) >= 3:
            seq = [notes[0], notes[2], notes[1], notes[2]] * 2  # repeat
            # Extend if needed
            while len(seq) * (duration / len(seq)) > 0.15:
                break
            # Use as many repetitions as fit
            n_reps = max(1, int(duration / 0.2))
            seq = [notes[0], notes[2], notes[1], notes[2]] * n_reps
        else:
            seq = extended
    elif pattern == "rolling":
        # 1-3-5-3-1-3-5-3...
        if len(notes) >= 3:
            n_reps = max(1, int(duration / 0.25))
            seq = ([notes[0], notes[1], notes[2], notes[1]] * n_reps)
        else:
            seq = extended
    else:
        seq = extended

    # Distribute notes evenly across the beat.
    n_notes = len(seq)
    note_dt = duration / n_notes
    # Each arpeggio note is held slightly longer than its slot to
    # create a legato, sustained feel (like a piano pedal).
    sustain = min(note_dt * 1.5, note_dt + 0.08)

    result: list[pretty_midi.Note] = []
    for i, midi in enumerate(seq):
        n_start = start + i * note_dt
        n_end = min(end, n_start + sustain)
        result.append(pretty_midi.Note(
            velocity=velocity, pitch=int(midi), start=float(n_start), end=float(n_end),
        ))
    return result


def export_midi_with_chords(
    melody: list[tuple[float, float]],
    times: np.ndarray,
    out_path: str,
    onsets: Optional[np.ndarray] = None,
    chord_labels: Optional[list[str]] = None,
    beat_times: Optional[np.ndarray] = None,
    melody_velocity: int = 80,
    chord_velocity: int = 55,
    min_note_duration: float = 0.05,
    arpeggiate: bool = True,
    arpeggio_pattern: str = "alberti",
    chord_root_octave: int = 3,
) -> None:
    """Export a two-track MIDI file: melody + chord accompaniment.

    Track 0 (melody): the extracted melody notes, same as ``export_midi``.
    Track 1 (chords): the chord progression rendered as arpeggiated
    (broken) chords in a lower register, mimicking a piano left-hand
    accompaniment.  When ``arpeggiate=False``, chords are written as
    block chords (all notes held for the beat duration).

    Parameters
    ----------
    melody : list[tuple[float, float]]
        Per-frame melody from the DP tracker.
    times : np.ndarray
        Frame centre times.
    out_path : str
    onsets : np.ndarray, optional
        Onset times for melody segmentation.
    chord_labels : list[str], optional
        Chord label per beat (from ``chord_hmm.recognise_chords``).
        If None, only the melody track is written.
    beat_times : np.ndarray, optional
        Beat times corresponding to ``chord_labels``.
    melody_velocity : int
        MIDI velocity for melody notes (default 80).
    chord_velocity : int
        MIDI velocity for chord notes (default 55, softer than melody).
    min_note_duration : float
    arpeggiate : bool
        If True (default), render chords as arpeggios; if False, block chords.
    arpeggio_pattern : str
        Arpeggiation pattern: "alberti", "ascending", "rolling", or "block".
    chord_root_octave : int
        Octave for chord roots (default 3 → MIDI ~48-59, piano left-hand range).
    """
    from .chord_templates import chord_label_to_midi_notes

    pm = pretty_midi.PrettyMIDI()

    # --- Track 0: Melody (piano, upper register) ---
    melody_instrument = pretty_midi.Instrument(program=0, name="Melody")

    if len(melody) > 0:
        if onsets is not None and len(onsets) > 0:
            notes = notes_from_melody(
                melody, times, onsets, min_note_duration=min_note_duration
            )
            for start, end, midi_int, _ in notes:
                note = pretty_midi.Note(
                    velocity=melody_velocity,
                    pitch=int(midi_int),
                    start=float(start),
                    end=float(end),
                )
                melody_instrument.notes.append(note)
        else:
            # Legacy: merge consecutive same-pitch frames.
            frame_duration = times[1] - times[0] if len(times) > 1 else 0.01
            i = 0
            while i < len(melody):
                freq, score = melody[i]
                if freq == SILENCE_FREQ:
                    i += 1
                    continue
                start_time = times[i]
                j = i + 1
                while j < len(melody):
                    f_next, _ = melody[j]
                    if f_next == SILENCE_FREQ:
                        break
                    if abs(12.0 * np.log2(max(freq, f_next) / min(freq, f_next))) < 0.25:
                        j += 1
                    else:
                        break
                end_time = min(times[j - 1] + frame_duration, times[-1] + frame_duration)
                if end_time - start_time >= min_note_duration:
                    midi_pitch = int(round(freq_to_midi(freq)))
                    midi_pitch = max(0, min(127, midi_pitch))
                    note = pretty_midi.Note(
                        velocity=melody_velocity, pitch=midi_pitch,
                        start=float(start_time), end=float(end_time),
                    )
                    melody_instrument.notes.append(note)
                i = j

    pm.instruments.append(melody_instrument)

    # --- Track 1: Chords (piano, lower register, arpeggiated) ---
    if chord_labels is not None and beat_times is not None and len(chord_labels) > 0:
        chord_instrument = pretty_midi.Instrument(program=0, name="Chords")

        for i, label in enumerate(chord_labels):
            chord_notes = chord_label_to_midi_notes(label, root_octave=chord_root_octave)
            if not chord_notes:
                continue

            start = float(beat_times[i])
            if i + 1 < len(beat_times):
                end = float(beat_times[i + 1])
            else:
                end = start + 0.5  # last beat gets a default duration

            if arpeggiate:
                arp_notes = _render_arpeggio(
                    chord_notes, start, end,
                    velocity=chord_velocity,
                    pattern=arpeggio_pattern,
                )
                chord_instrument.notes.extend(arp_notes)
            else:
                for midi in chord_notes:
                    chord_instrument.notes.append(pretty_midi.Note(
                        velocity=chord_velocity,
                        pitch=int(midi),
                        start=start,
                        end=end,
                    ))

        pm.instruments.append(chord_instrument)

    pm.write(out_path)


def export_full_score_midi(
    melody_notes: list[tuple[float, float, int]],
    chord_labels: list[str],
    beat_times: np.ndarray,
    out_path: str,
    melody_velocity: int = 86,
    chord_velocity: int = 58,
    chord_root_octave: int = 3,
    block_chords: bool = True,
    arpeggio_pattern: str = "alberti",
) -> None:
    """Export a playable full score MIDI: clean melody + harmony.

    Unlike ``export_midi_with_chords``, this function uses the cleaned
    transcription notes rather than the raw DP melody path, so the
    score MIDI matches ``*_score.txt``.  Chords are block chords by
    default because a score should represent simultaneous harmony;
    arpeggiation remains available for a more pianistic playback.
    """
    from .chord_templates import chord_label_to_midi_notes

    pm = pretty_midi.PrettyMIDI()
    melody_inst = pretty_midi.Instrument(program=0, name="Melody")
    harmony_inst = pretty_midi.Instrument(program=0, name="Harmony")

    for start, end, midi_int in melody_notes:
        if end <= start:
            continue
        melody_inst.notes.append(pretty_midi.Note(
            velocity=melody_velocity,
            pitch=int(midi_int),
            start=float(start),
            end=float(end),
        ))

    n = min(len(chord_labels), len(beat_times))
    for i in range(n):
        label = chord_labels[i]
        chord_notes = chord_label_to_midi_notes(label, root_octave=chord_root_octave)
        if not chord_notes:
            continue
        start = float(beat_times[i])
        if i + 1 < n:
            end = float(beat_times[i + 1])
        elif n >= 2:
            end = start + (float(beat_times[n - 1]) - float(beat_times[n - 2]))
        else:
            end = start + 0.5
        if end <= start:
            continue

        if block_chords:
            for midi in chord_notes:
                harmony_inst.notes.append(pretty_midi.Note(
                    velocity=chord_velocity,
                    pitch=int(midi),
                    start=start,
                    end=end,
                ))
        else:
            harmony_inst.notes.extend(_render_arpeggio(
                chord_notes,
                start,
                end,
                velocity=chord_velocity,
                pattern=arpeggio_pattern,
            ))

    pm.instruments.append(melody_inst)
    pm.instruments.append(harmony_inst)
    pm.write(out_path)


def export_midi(
    melody: list[tuple[float, float]],
    times: np.ndarray,
    out_path: str,
    onsets: Optional[np.ndarray] = None,
    velocity: int = 80,
    min_note_duration: float = 0.05,
) -> None:
    """Export the melody as a MIDI file.

    If ``onsets`` is provided, notes are segmented via
    ``notes_from_melody`` (onset-driven).  Otherwise we fall back to the
    legacy "merge consecutive same-pitch frames" behaviour, which is
    useful as a baseline for comparison.

    Parameters
    ----------
    melody : list[tuple[float, float]]
    times : np.ndarray
    out_path : str
    onsets : np.ndarray, optional
        Onset times from ``onset.detect_onsets``.  If None, legacy mode.
    velocity : int
        MIDI note-on velocity (0-127).
    min_note_duration : float
        Minimum note duration in seconds.
    """
    pm = pretty_midi.PrettyMIDI()
    instrument = pretty_midi.Instrument(program=0)  # Acoustic Grand Piano

    if len(melody) == 0:
        pm.instruments.append(instrument)
        pm.write(out_path)
        return

    if onsets is not None and len(onsets) > 0:
        notes = notes_from_melody(
            melody, times, onsets, min_note_duration=min_note_duration
        )
        for start, end, midi_int, _ in notes:
            note = pretty_midi.Note(
                velocity=velocity,
                pitch=int(midi_int),
                start=float(start),
                end=float(end),
            )
            instrument.notes.append(note)
    else:
        # Legacy: merge consecutive same-pitch frames.
        frame_duration = times[1] - times[0] if len(times) > 1 else 0.01
        i = 0
        while i < len(melody):
            freq, score = melody[i]
            if freq == SILENCE_FREQ:
                i += 1
                continue
            start_time = times[i]
            j = i + 1
            while j < len(melody):
                f_next, _ = melody[j]
                if f_next == SILENCE_FREQ:
                    break
                if abs(12.0 * np.log2(max(freq, f_next) / min(freq, f_next))) < 0.25:
                    j += 1
                else:
                    break
            end_time = min(times[j - 1] + frame_duration, times[-1] + frame_duration)
            if end_time - start_time >= min_note_duration:
                midi_pitch = int(round(freq_to_midi(freq)))
                midi_pitch = max(0, min(127, midi_pitch))
                note = pretty_midi.Note(
                    velocity=velocity, pitch=midi_pitch,
                    start=float(start_time), end=float(end_time),
                )
                instrument.notes.append(note)
            i = j

    pm.instruments.append(instrument)
    pm.write(out_path)


# --- Text score export -------------------------------------------------------

def export_text(
    melody: list[tuple[float, float]],
    times: np.ndarray,
    out_path: str,
    onsets: Optional[np.ndarray] = None,
) -> None:
    """Export the melody to a human-readable text file.

    Two sections are written:
      1. Per-frame pitch trace (time, freq, MIDI, note, salience).
      2. Note list (start, end, MIDI, note, total_salience) if onsets
         are provided.

    Parameters
    ----------
    melody : list[tuple[float, float]]
    times : np.ndarray
    out_path : str
    onsets : np.ndarray, optional
    """
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Per-frame melody trace\n")
        f.write("# time(s)\tfreq(Hz)\tMIDI\tnote\tsalience\n")
        for t, (freq, score) in zip(times, melody):
            if freq == SILENCE_FREQ:
                f.write(f"{t:.3f}\t---\t---\t---\t{score:.1f}\n")
            else:
                midi = freq_to_midi(freq)
                name = midi_to_note_name(midi)
                f.write(f"{t:.3f}\t{freq:.1f}\t{midi:.1f}\t{name}\t{score:.1f}\n")

        if onsets is not None and len(onsets) > 0:
            notes = notes_from_melody(melody, times, onsets)
            f.write("\n# Note list (onset-driven segmentation)\n")
            f.write("# start(s)\tend(s)\tMIDI\tnote\tsalience_total\n")
            for start, end, midi_int, sal in notes:
                name = midi_to_note_name(float(midi_int))
                f.write(f"{start:.3f}\t{end:.3f}\t{midi_int}\t{name}\t{sal:.1f}\n")


# --- Visualization -----------------------------------------------------------

def plot_spectrogram_with_melody(
    spectrogram: np.ndarray,
    freqs: np.ndarray,
    times: np.ndarray,
    melody: list[tuple[float, float]],
    out_path: str,
    onsets: Optional[np.ndarray] = None,
    freq_max: float = 4000.0,
    figsize: tuple[float, float] = (14, 6),
    dpi: int = 150,
) -> None:
    """Plot the magnitude spectrogram with the extracted melody overlaid.

    If ``onsets`` is given, vertical dashed lines mark the detected
    note onsets.

    Parameters
    ----------
    spectrogram : np.ndarray, shape (n_frames, n_bins)
    freqs : np.ndarray, shape (n_bins,)
    times : np.ndarray, shape (n_frames,)
    melody : list[tuple[float, float]]
    out_path : str
    onsets : np.ndarray, optional
    freq_max : float
    figsize : tuple
    dpi : int
    """
    eps = 1e-10
    spec_db = 20.0 * np.log10(np.maximum(spectrogram.T, eps))

    fig, ax = plt.subplots(figsize=figsize)

    extent = [times[0], times[-1], freqs[0], min(freqs[-1], freq_max)]
    im = ax.imshow(
        spec_db,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="inferno",
        vmin=-80,
        vmax=0,
    )

    melody_freqs = np.array([f if f > 0 else np.nan for f, _ in melody])
    ax.plot(times, melody_freqs, color="lime", linewidth=1.5, label="Melody")

    if onsets is not None and len(onsets) > 0:
        for t in onsets:
            ax.axvline(float(t), color="cyan", linestyle="--", linewidth=0.8, alpha=0.7)
        ax.plot([], [], color="cyan", linestyle="--", label="Onsets")

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title("Spectrogram with Extracted Melody")
    ax.legend(loc="upper right")
    fig.colorbar(im, ax=ax, label="Magnitude (dB)")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Chord progression output
# ---------------------------------------------------------------------------

def export_chord_progression(
    chord_labels: list[str],
    beat_times: np.ndarray,
    out_path: str,
    key_label: str,
    min_duration_s: float = 0.5,
) -> None:
    """Write the chord progression to a text file.

    Consecutive identical chord labels are merged into a single segment
    (provided the gap is at least ``min_duration_s``); very short
    fragments are absorbed into the surrounding chord.

    Parameters
    ----------
    chord_labels : list[str]
        Chord label per beat (from ``chord_hmm.recognise_chords``).
    beat_times : np.ndarray
        Beat times (s) corresponding to ``chord_labels``.
    out_path : str
    key_label : str
        Estimated global key (e.g. "D:maj") — written as a header.
    min_duration_s : float
        Minimum segment duration; shorter segments are merged into
        the previous one (default 0.5 s).
    """
    n = len(chord_labels)
    # Build segments: (start_time, end_time, label).
    if n == 0:
        segments: list[tuple[float, float, str]] = []
    else:
        segments = [(float(beat_times[0]), float(beat_times[0]), chord_labels[0])]
        for i in range(1, n):
            t = float(beat_times[i])
            if chord_labels[i] == segments[-1][2]:
                # Extend current segment.
                segments[-1] = (segments[-1][0], t, segments[-1][2])
            else:
                # Close previous segment at this beat, start new one.
                segments[-1] = (segments[-1][0], t, segments[-1][2])
                segments.append((t, t, chord_labels[i]))
        # Extend the last segment to the end.
        if n >= 2:
            last_dur = float(beat_times[-1]) - float(beat_times[-2])
        else:
            last_dur = 0.5
        segments[-1] = (segments[-1][0], segments[-1][1] + last_dur, segments[-1][2])

    # Merge segments shorter than min_duration_s into the previous one.
    if len(segments) > 1:
        merged: list[tuple[float, float, str]] = [segments[0]]
        for start, end, label in segments[1:]:
            if end - start < min_duration_s:
                # Absorb into previous.
                merged[-1] = (merged[-1][0], end, merged[-1][2])
            else:
                merged.append((start, end, label))
        segments = merged

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Estimated key: {key_label}\n")
        f.write("# start(s)\tend(s)\tchord\n")
        for start, end, label in segments:
            f.write(f"{start:.3f}\t{end:.3f}\t{label}\n")


def plot_chroma_with_chords(
    chroma: np.ndarray,
    times: np.ndarray,
    chord_labels: list[str],
    beat_times: np.ndarray,
    key_label: str,
    out_path: str,
    figsize: tuple[float, float] = (14, 5),
    dpi: int = 150,
) -> None:
    """Plot the per-frame chroma matrix with chord labels overlaid.

    Top panel: chroma matrix (12 rows x T frames), colour = energy.
    Bottom strip: chord label per beat, shown as coloured blocks.

    Parameters
    ----------
    chroma : np.ndarray, shape (T, 12)
        Per-frame chroma.
    times : np.ndarray, shape (T,)
    chord_labels : list[str]
        Chord per beat.
    beat_times : np.ndarray
    key_label : str
    out_path : str
    """
    fig, (ax_chroma, ax_chord) = plt.subplots(
        2, 1, figsize=figsize, gridspec_kw={"height_ratios": [3, 1]},
        sharex=True,
    )

    # Chroma matrix.
    # Display chroma with C at the bottom.
    extent = [times[0], times[-1], -0.5, 11.5]
    im = ax_chroma.imshow(
        chroma.T,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap="magma",
        vmin=0.0,
        vmax=1.0,
    )
    ax_chroma.set_yticks(range(12))
    ax_chroma.set_yticklabels(["C", "C#", "D", "D#", "E", "F",
                                "F#", "G", "G#", "A", "A#", "B"])
    ax_chroma.set_ylabel("Pitch class")
    ax_chroma.set_title(f"Chroma with Chord Progression (key: {key_label})")
    fig.colorbar(im, ax=ax_chroma, label="Chroma energy")

    # Chord strip: one coloured block per beat, labelled with the chord.
    unique_labels = sorted(set(chord_labels)) if chord_labels else []
    colour_map = {label: plt.cm.tab20(i % 20) for i, label in enumerate(unique_labels)}

    for i, label in enumerate(chord_labels):
        t_start = float(beat_times[i])
        if i + 1 < len(beat_times):
            t_end = float(beat_times[i + 1])
        else:
            t_end = t_start + 0.5
        colour = colour_map.get(label, (0.5, 0.5, 0.5, 1.0))
        ax_chord.axvspan(t_start, t_end, color=colour, alpha=0.8)
        # Label only if the segment is wide enough.
        if t_end - t_start > 0.3:
            ax_chord.text(
                (t_start + t_end) / 2, 0.5, label,
                ha="center", va="center", fontsize=7,
                rotation=45,
            )

    ax_chord.set_yticks([])
    ax_chord.set_xlabel("Time (s)")
    ax_chord.set_ylim(0, 1)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)

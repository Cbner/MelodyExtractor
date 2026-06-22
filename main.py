#!/usr/bin/env python3
"""Melody Extractor — extract the main melody from an audio file.

Algorithm pipeline:
  audio → STFT → peak detection → harmonic salience scoring →
  DP melody tracking → MIDI + text score + visualization

All core algorithms (Hann window, peak detection, harmonic summation,
Viterbi-like DP tracking, frequency-to-note conversion) are implemented
from scratch.  Only numpy/scipy (FFT, resampling), soundfile (wav I/O),
matplotlib (plotting), and pretty_midi (MIDI export) are used as
infrastructure libraries.
"""

import argparse
import os
import sys
import time

import numpy as np

from src.audio import load_audio
from src.stft import compute_stft
from src.peaks import detect_peaks_per_frame
from src.salience import score_all_frames
from src.tracking import track_melody
from src.postprocess import selective_weighted_median_filter
from src.onset import detect_onsets, compute_spectral_flux
from src.beat import estimate_tempo, track_beats, smooth_envelope
from src.chroma import compute_chroma, aggregate_chroma_by_beats
from src.chord_hmm import recognise_chords
from src.polyphonic import (
    export_polyphonic_midi,
    export_polyphonic_score_text,
    plot_piano_roll,
    quantize_polyphonic_notes,
    transcribe_polyphonic,
)
from src.output import (
    export_full_score_midi, export_midi, export_midi_with_chords, export_text,
    plot_spectrogram_with_melody,
    export_chord_progression, plot_chroma_with_chords,
)
from src.transcribe import (
    infer_melody_register, transcribe_melody, format_score, format_full_score,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract melody from audio via STFT + DP tracking"
    )
    parser.add_argument("input", help="Input audio file (.wav)")
    parser.add_argument(
        "-o", "--output-dir", default="output",
        help="Output directory (default: output/)"
    )
    parser.add_argument(
        "--sr", type=int, default=22050,
        help="Target sample rate in Hz (default: 22050)"
    )
    parser.add_argument(
        "--window-size", type=int, default=2048,
        help="STFT window size (default: 2048)"
    )
    parser.add_argument(
        "--hop-size", type=int, default=512,
        help="STFT hop size (default: 512)"
    )
    parser.add_argument(
        "--top-k", type=int, default=15,
        help="Top-K candidates per frame for DP (default: 15)"
    )
    parser.add_argument(
        "--smoothness", type=float, default=5.0,
        help="Transition smoothness penalty weight (default: 5.0)"
    )
    parser.add_argument(
        "--octave-fix", action="store_true", default=True,
        help="Apply selective weighted-median octave-error filter (default: on)"
    )
    parser.add_argument(
        "--no-octave-fix", dest="octave_fix", action="store_false",
        help="Disable the octave-error post-filter"
    )
    parser.add_argument(
        "--no-onset", action="store_true",
        help="Skip onset-driven note segmentation (fall back to legacy merge)"
    )
    parser.add_argument(
        "--no-chord", action="store_true",
        help="Skip chord recognition stage"
    )
    parser.add_argument(
        "--no-arpeggiate", action="store_true",
        help="Use block chords instead of arpeggiated chords in MIDI"
    )
    parser.add_argument(
        "--arpeggio-pattern", type=str, default="alberti",
        choices=["alberti", "ascending", "rolling", "block"],
        help="Arpeggiation pattern for chord track (default: alberti)"
    )
    parser.add_argument(
        "--transcribe", dest="transcribe", action="store_true", default=True,
        help="Produce a clean melody transcription (扒谱) (default: on)"
    )
    parser.add_argument(
        "--no-transcribe", dest="transcribe", action="store_false",
        help="Skip clean melody transcription outputs"
    )
    parser.add_argument(
        "--melody-midi-min", type=int, default=None,
        help="Lowest MIDI note kept in the clean score (default: infer from audio)"
    )
    parser.add_argument(
        "--melody-midi-max", type=int, default=None,
        help="Highest MIDI note kept in the clean score (default: infer from audio)"
    )
    parser.add_argument(
        "--min-note-duration", type=float, default=0.10,
        help="Minimum note duration in seconds for the clean score (default: 0.10)"
    )
    parser.add_argument(
        "--polyphonic", dest="polyphonic", action="store_true", default=True,
        help="Extract a polyphonic piano score from the spectrum (default: on)"
    )
    parser.add_argument(
        "--no-polyphonic", dest="polyphonic", action="store_false",
        help="Skip polyphonic piano score outputs"
    )
    parser.add_argument(
        "--poly-midi-min", type=int, default=36,
        help="Lowest MIDI note for polyphonic piano transcription (default: 36/C2)"
    )
    parser.add_argument(
        "--poly-midi-max", type=int, default=96,
        help="Highest MIDI note for polyphonic piano transcription (default: 96/C7)"
    )
    parser.add_argument(
        "--max-polyphony", type=int, default=8,
        help="Maximum simultaneous notes kept per frame in polyphonic mode (default: 8)"
    )
    parser.add_argument(
        "--poly-threshold", type=float, default=0.42,
        help="Relative activation threshold for polyphonic note picking (default: 0.42)"
    )
    parser.add_argument(
        "--quantize", dest="quantize", action="store_true", default=True,
        help="Write strict rhythm-quantized piano outputs (default: on)"
    )
    parser.add_argument(
        "--no-quantize", dest="quantize", action="store_false",
        help="Skip strict rhythm-quantized piano outputs"
    )
    parser.add_argument(
        "--quantize-subdivisions", type=int, default=4,
        help="Grid subdivisions per beat for quantized piano output (default: 4 = 16th notes)"
    )
    parser.add_argument(
        "--beats-per-measure", type=int, default=4,
        help="Meter numerator for score grouping and MIDI time signature (default: 4)"
    )
    parser.add_argument(
        "--no-midi", action="store_true",
        help="Skip MIDI export"
    )
    parser.add_argument(
        "--no-plot", action="store_true",
        help="Skip spectrogram plot"
    )
    parser.add_argument(
        "--no-text", action="store_true",
        help="Skip text score export"
    )

    args = parser.parse_args()

    if not os.path.isfile(args.input):
        print(f"Error: input file not found: {args.input}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    basename = os.path.splitext(os.path.basename(args.input))[0]

    # Stage 1: Load audio
    print(f"[1/12] Loading audio: {args.input}")
    t0 = time.perf_counter()
    audio, sr = load_audio(args.input, target_sr=args.sr)
    print(f"       {len(audio)/sr:.1f} s, {sr} Hz, mono")

    # Stage 2: STFT
    print(f"[2/12] Computing STFT (window={args.window_size}, hop={args.hop_size})")
    spectrogram, freqs, times = compute_stft(
        audio, sr,
        window_size=args.window_size,
        hop_size=args.hop_size,
    )
    print(f"       {spectrogram.shape[0]} frames, {spectrogram.shape[1]} bins")

    # Stage 3: Peak detection
    print("[3/12] Detecting spectral peaks")
    candidates = detect_peaks_per_frame(spectrogram, freqs)

    # Stage 4: Harmonic salience scoring
    print("[4/12] Computing harmonic salience scores")
    scored = score_all_frames(spectrogram, freqs, candidates)

    # Stage 5: DP melody tracking (core)
    print(f"[5/12] DP melody tracking (top_k={args.top_k}, smoothness={args.smoothness})")
    melody = track_melody(scored, top_k=args.top_k, smoothness=args.smoothness)

    # Count non-silence frames
    n_pitched = sum(1 for f, _ in melody if f > 0)
    print(f"       {n_pitched}/{len(melody)} pitched frames")

    # Stage 6: Octave-error post-filter
    if args.octave_fix:
        print("[6/12] Octave-error correction (selective weighted median)")
        melody = selective_weighted_median_filter(melody)
        n_pitched_after = sum(1 for f, _ in melody if f > 0)
        print(f"       {n_pitched_after}/{len(melody)} pitched frames after filter")
    else:
        print("[6/12] Octave-error correction skipped")

    # Stage 7: Onset detection
    onsets = None
    if not args.no_onset:
        print("[7/12] Hybrid onset detection (flux + pitch-jump)")
        onsets = detect_onsets(spectrogram, melody, times, freqs=freqs)
        print(f"       {len(onsets)} onsets detected")

    # Stage 8: Melody output
    print(f"[8/12] Writing melody outputs to {args.output_dir}/")

    if not args.no_midi:
        midi_path = os.path.join(args.output_dir, f"{basename}_melody.mid")
        export_midi(melody, times, midi_path, onsets=onsets)
        print(f"       MIDI  → {midi_path}")

    # Stage 12 will write a combined MIDI (melody + chords) if chord
    # recognition ran successfully.

    if not args.no_text:
        txt_path = os.path.join(args.output_dir, f"{basename}_melody.txt")
        export_text(melody, times, txt_path, onsets=onsets)
        print(f"       Text  → {txt_path}")

    if not args.no_plot:
        png_path = os.path.join(args.output_dir, f"{basename}_melody.png")
        plot_spectrogram_with_melody(spectrogram, freqs, times, melody, png_path, onsets=onsets)
        print(f"       Plot  → {png_path}")

    # --- Optional: Clean melody transcription (扒谱) ---
    trans_notes = None
    if args.transcribe:
        print("       Transcribing clean melody (扒谱)...")
        inferred_min, inferred_max = infer_melody_register(melody)
        midi_min = args.melody_midi_min if args.melody_midi_min is not None else inferred_min
        midi_max = args.melody_midi_max if args.melody_midi_max is not None else inferred_max
        if midi_min > midi_max:
            print(
                f"Error: --melody-midi-min ({midi_min}) cannot be greater than "
                f"--melody-midi-max ({midi_max})",
                file=sys.stderr,
            )
            sys.exit(2)
        trans_notes = transcribe_melody(
            melody,
            times,
            midi_min=midi_min,
            midi_max=midi_max,
            min_duration_s=args.min_note_duration,
        )
        # Write text score.
        score_path = os.path.join(args.output_dir, f"{basename}_score.txt")
        score_text = format_score(
            trans_notes,
            midi_min=midi_min,
            midi_max=midi_max,
        )
        with open(score_path, "w", encoding="utf-8") as f:
            f.write(score_text)
        print(f"       Score → {score_path}  ({len(trans_notes)} notes)")

        # Write clean melody-only MIDI.
        import pretty_midi
        pm = pretty_midi.PrettyMIDI()
        inst = pretty_midi.Instrument(program=0, name="Melody")
        for start, end, midi_int in trans_notes:
            inst.notes.append(pretty_midi.Note(
                velocity=80, pitch=int(midi_int),
                start=float(start), end=float(end),
            ))
        pm.instruments.append(inst)
        clean_midi_path = os.path.join(args.output_dir, f"{basename}_score.mid")
        pm.write(clean_midi_path)
        print(f"       MIDI  → {clean_midi_path}")

    # --- Polyphonic piano transcription: multiple simultaneous notes ---
    poly_notes = None
    if args.polyphonic:
        print("       Transcribing polyphonic piano score (melody + harmony notes)...")
        poly_notes, _, _ = transcribe_polyphonic(
            spectrogram,
            freqs,
            times,
            midi_min=args.poly_midi_min,
            midi_max=args.poly_midi_max,
            min_duration_s=args.min_note_duration,
            relative_floor=args.poly_threshold,
            max_notes_per_frame=args.max_polyphony,
            split_times=onsets,
        )
        if not args.no_text:
            piano_txt = os.path.join(args.output_dir, f"{basename}_piano_score.txt")
            export_polyphonic_score_text(poly_notes, piano_txt)
            print(f"       Piano score → {piano_txt}  ({len(poly_notes)} notes)")
        if not args.no_midi:
            piano_midi = os.path.join(args.output_dir, f"{basename}_piano.mid")
            export_polyphonic_midi(
                poly_notes,
                piano_midi,
                beats_per_measure=args.beats_per_measure,
            )
            print(f"       Piano MIDI  → {piano_midi}")
        if not args.no_plot:
            piano_roll = os.path.join(args.output_dir, f"{basename}_piano_roll.png")
            plot_piano_roll(
                poly_notes,
                piano_roll,
                midi_min=args.poly_midi_min,
                midi_max=args.poly_midi_max,
            )
            print(f"       Piano roll  → {piano_roll}")

    # Stage 9: Beat tracking
    beats = None
    tempo = None
    need_beats = (not args.no_chord) or (args.polyphonic and args.quantize)
    if need_beats:
        print("[9/12] Beat tracking (autocorrelation tempo + DP alignment)")
        flux = compute_spectral_flux(spectrogram, freqs=freqs)
        onset_env = smooth_envelope(flux, window=5)
        frame_rate = float(sr) / float(args.hop_size)
        tempo = estimate_tempo(onset_env, frame_rate)
        beats = track_beats(onset_env, times, frame_rate, tempo)
        print(f"       tempo = {tempo:.1f} BPM, {len(beats)} beats")

    if args.polyphonic and args.quantize and poly_notes is not None and beats is not None and len(beats) > 0:
        print("       Quantizing polyphonic piano score to rhythmic grid...")
        quantized_notes = quantize_polyphonic_notes(
            poly_notes,
            beats,
            subdivisions_per_beat=args.quantize_subdivisions,
        )
        if not args.no_text:
            quant_txt = os.path.join(args.output_dir, f"{basename}_piano_quantized_score.txt")
            export_polyphonic_score_text(quantized_notes, quant_txt, beats=beats)
            export_polyphonic_score_text(
                quantized_notes,
                quant_txt,
                beats=beats,
                beats_per_measure=args.beats_per_measure,
            )
            print(f"       Quantized score → {quant_txt}  ({len(quantized_notes)} notes)")
        if not args.no_midi:
            quant_midi = os.path.join(args.output_dir, f"{basename}_piano_quantized.mid")
            export_polyphonic_midi(
                quantized_notes,
                quant_midi,
                tempo_bpm=tempo,
                beats_per_measure=args.beats_per_measure,
            )
            print(f"       Quantized MIDI  → {quant_midi}")
        if not args.no_plot:
            quant_roll = os.path.join(args.output_dir, f"{basename}_piano_quantized_roll.png")
            plot_piano_roll(
                quantized_notes,
                quant_roll,
                midi_min=args.poly_midi_min,
                midi_max=args.poly_midi_max,
            )
            print(f"       Quantized roll  → {quant_roll}")

    # Stage 10: Chroma extraction
    chroma = None
    beat_chroma = None
    if not args.no_chord and beats is not None and len(beats) > 0:
        print("[10/12] Chroma extraction + beat aggregation")
        chroma = compute_chroma(spectrogram, freqs)
        beat_chroma, beats = aggregate_chroma_by_beats(chroma, times, beats)
        print(f"       {beat_chroma.shape[0]} beat-chroma vectors")

    # Stage 11: Chord recognition
    chord_labels = None
    key_label = None
    if beat_chroma is not None:
        print("[11/12] Chord recognition (HMM with key constraint)")
        _, chord_labels, key_label = recognise_chords(beat_chroma)
        print(f"       key = {key_label}")
        n_unique = len(set(chord_labels))
        print(f"       {n_unique} distinct chords in sequence")

    # Stage 12: Chord output
    if chord_labels is not None and beats is not None:
        print(f"[12/12] Writing chord outputs to {args.output_dir}/")
        chord_txt = os.path.join(args.output_dir, f"{basename}_chords.txt")
        export_chord_progression(chord_labels, beats, chord_txt, key_label)
        print(f"       Chords → {chord_txt}")

        if not args.no_plot and chroma is not None:
            chord_png = os.path.join(args.output_dir, f"{basename}_chords.png")
            plot_chroma_with_chords(
                chroma, times, chord_labels, beats, key_label, chord_png,
            )
            print(f"       Plot  → {chord_png}")

        # Write combined MIDI (melody + arpeggiated chords).
        if not args.no_midi:
            combined_midi = os.path.join(args.output_dir, f"{basename}_full.mid")
            export_midi_with_chords(
                melody, times, combined_midi,
                onsets=onsets,
                chord_labels=chord_labels,
                beat_times=beats,
                arpeggiate=not args.no_arpeggiate,
                arpeggio_pattern=args.arpeggio_pattern,
            )
            arp_desc = args.arpeggio_pattern if not args.no_arpeggiate else "block"
            print(f"       Full MIDI (melody + {arp_desc} chords) → {combined_midi}")

        if args.transcribe and trans_notes is not None:
            full_score_txt = os.path.join(args.output_dir, f"{basename}_score_full.txt")
            full_score_text = format_full_score(
                trans_notes,
                chord_labels,
                beats,
                key_label=key_label,
                tempo_bpm=tempo,
            )
            with open(full_score_txt, "w", encoding="utf-8") as f:
                f.write(full_score_text)
            print(f"       Score → {full_score_txt}  (melody + harmony)")

            if not args.no_midi:
                full_score_midi = os.path.join(args.output_dir, f"{basename}_score_full.mid")
                export_full_score_midi(
                    trans_notes,
                    chord_labels,
                    beats,
                    full_score_midi,
                    block_chords=True,
                )
                print(f"       MIDI  → {full_score_midi}  (score playback)")

    elapsed = time.perf_counter() - t0
    print(f"\nDone in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()

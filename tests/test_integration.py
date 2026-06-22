"""Integration test: full pipeline with a synthetic sweep + harmonics."""

import os
import sys
import tempfile

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.audio import load_audio
from src.stft import compute_stft
from src.peaks import detect_peaks_per_frame
from src.salience import score_all_frames
from src.tracking import track_melody
from src.notes import freq_to_midi
from src.output import export_midi, export_text


def generate_sweep_with_harmonics(
    sr: int = 22050,
    duration: float = 4.0,
    f_start: float = 200.0,
    f_end: float = 800.0,
) -> np.ndarray:
    """Generate a linear frequency sweep with 2nd and 3rd harmonics.

    Returns a mono audio signal as float64.
    """
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Instantaneous frequency: linear sweep
    f_inst = f_start + (f_end - f_start) * t / duration
    # Phase = integral of instantaneous frequency
    phase = 2.0 * np.pi * (f_start * t + 0.5 * (f_end - f_start) * t**2 / duration)
    signal = np.sin(phase)
    # Add harmonics at lower amplitude
    signal += 0.5 * np.sin(2.0 * phase)
    signal += 0.25 * np.sin(3.0 * phase)
    # Normalise
    signal /= np.max(np.abs(signal)) + 1e-10
    return signal.astype(np.float64)


def test_full_pipeline():
    """End-to-end test: sweep → full pipeline → MIDI + text output."""
    sr = 22050
    signal = generate_sweep_with_harmonics(sr=sr, duration=3.0)

    # Write to temp wav
    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "sweep.wav")
        sf.write(wav_path, signal, sr)

        # Stage 1: Load
        audio, loaded_sr = load_audio(wav_path, target_sr=sr)
        assert loaded_sr == sr
        assert len(audio) > 0

        # Stage 2: STFT
        spec, freqs, times = compute_stft(audio, sr)
        assert spec.shape[0] > 0

        # Stage 3: Peaks
        candidates = detect_peaks_per_frame(spec, freqs)
        assert len(candidates) == spec.shape[0]

        # Stage 4: Salience
        scored = score_all_frames(spec, freqs, candidates)
        assert len(scored) == spec.shape[0]

        # Stage 5: DP tracking
        melody = track_melody(scored, top_k=15, smoothness=5.0)
        assert len(melody) == spec.shape[0]

        # Verify: extracted melody should be non-silent for most frames
        n_pitched = sum(1 for f, _ in melody if f > 0)
        assert n_pitched > len(melody) * 0.5, (
            f"Only {n_pitched}/{len(melody)} frames have pitch"
        )

        # Verify: melody frequencies should be within [f_start, f_end] range
        pitched_freqs = [f for f, _ in melody if f > 0]
        # Allow some margin beyond sweep range due to harmonics occasionally
        # being picked as f0
        median_freq = np.median(pitched_freqs)
        assert 150.0 < median_freq < 1000.0, (
            f"Median frequency {median_freq:.1f} outside expected range"
        )

        # Stage 6: Output
        midi_path = os.path.join(tmpdir, "test.mid")
        export_midi(melody, times, midi_path)
        assert os.path.isfile(midi_path)

        txt_path = os.path.join(tmpdir, "test.txt")
        export_text(melody, times, txt_path)
        assert os.path.isfile(txt_path)


def test_silence_file():
    """Pipeline should handle a silent file gracefully."""
    sr = 22050
    signal = np.zeros(int(sr * 0.5), dtype=np.float64)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "silence.wav")
        sf.write(wav_path, signal, sr)

        audio, _ = load_audio(wav_path)
        spec, freqs, times = compute_stft(audio, sr)
        candidates = detect_peaks_per_frame(spec, freqs)
        scored = score_all_frames(spec, freqs, candidates)
        melody = track_melody(scored)

        # All frames should be silence
        assert all(f == 0.0 for f, _ in melody)


def test_short_file():
    """Pipeline should handle very short audio."""
    sr = 22050
    signal = np.sin(2.0 * np.pi * 440.0 * np.linspace(0, 0.1, int(sr * 0.1), endpoint=False))
    signal = signal.astype(np.float64)

    with tempfile.TemporaryDirectory() as tmpdir:
        wav_path = os.path.join(tmpdir, "short.wav")
        sf.write(wav_path, signal, sr)

        audio, _ = load_audio(wav_path)
        spec, freqs, times = compute_stft(audio, sr)
        assert spec.shape[0] >= 1
        candidates = detect_peaks_per_frame(spec, freqs)
        scored = score_all_frames(spec, freqs, candidates)
        melody = track_melody(scored)
        assert len(melody) == spec.shape[0]

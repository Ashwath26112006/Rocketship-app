from __future__ import annotations

import os
import subprocess
import tempfile
import warnings
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

from rocketship.config import SAMPLE_RATE

# We extract features from 3 segments of each track (start, middle, end).
# This triples the effective training data without needing extra songs.
SEGMENT_DURATION = 10    # seconds per segment
SEGMENT_OFFSETS  = [5, 30, 60]  # start times in seconds — capped to track length

MFCC_COUNT     = 20
CHROMA_COUNT   = 12
CONTRAST_COUNT = 7
MEL_BANDS      = 40   # more mel bands = better timbral resolution


def _build_feature_names() -> list[str]:
    """132-feature vector per segment."""
    names: list[str] = []
    for prefix, count in (
        ("mfcc",     MFCC_COUNT),
        ("chroma",   CHROMA_COUNT),
        ("contrast", CONTRAST_COUNT),
    ):
        for stat in ("mean", "std"):
            names.extend(f"{prefix}_{i + 1}_{stat}" for i in range(count))
    for prefix in ("rms", "spectral_centroid", "spectral_bandwidth",
                   "spectral_rolloff", "zero_crossing_rate"):
        names.extend([f"{prefix}_mean", f"{prefix}_std"])
    names.append("tempo")
    for stat in ("mean", "std"):
        names.extend(f"mel_{i + 1}_{stat}" for i in range(MEL_BANDS))
    names += ["beat_strength_mean", "beat_strength_std", "onset_density"]
    return names


FEATURE_NAMES = _build_feature_names()


# ── ffmpeg loader ─────────────────────────────────────────────────────────────

def _get_ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None

_FFMPEG_EXE: str | None = _get_ffmpeg()


def _decode_via_ffmpeg(path: str, offset: float = 0.0,
                       duration: float = SEGMENT_DURATION) -> np.ndarray | None:
    if _FFMPEG_EXE is None:
        return None
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        cmd = [_FFMPEG_EXE, "-y", "-hide_banner", "-loglevel", "error"]
        if offset > 0:
            cmd += ["-ss", str(offset)]
        cmd += ["-t", str(duration), "-i", path,
                "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "wav", tmp_path]
        r = subprocess.run(cmd, capture_output=True, timeout=30, stdin=subprocess.DEVNULL)
        if r.returncode != 0:
            return None
        data, _ = sf.read(tmp_path, dtype="float32", always_2d=False)
        if len(data) < SAMPLE_RATE * 2:   # less than 2s = skip
            return None
        return data.astype(np.float32)
    except Exception:
        return None
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except Exception:
                pass


def _decode_via_soundfile(path: str, offset: float = 0.0,
                          duration: float = SEGMENT_DURATION) -> np.ndarray | None:
    try:
        data, sr_native = sf.read(path, dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        start = int(sr_native * offset)
        end   = int(sr_native * (offset + duration))
        data  = data[start:end]
        if len(data) < sr_native * 2:
            return None
        if sr_native != SAMPLE_RATE:
            data = librosa.resample(data, orig_sr=sr_native, target_sr=SAMPLE_RATE)
        return data.astype(np.float32)
    except Exception:
        return None


def load_audio_segment(source: str | Path,
                       offset: float = 0.0,
                       duration: float = SEGMENT_DURATION) -> np.ndarray | None:
    """Load a specific time segment. Returns None if the segment doesn't exist."""
    path = str(source)
    audio = _decode_via_ffmpeg(path, offset=offset, duration=duration)
    if audio is not None and len(audio) > 0:
        return audio
    audio = _decode_via_soundfile(path, offset=offset, duration=duration)
    if audio is not None and len(audio) > 0:
        return audio
    # librosa fallback for all segments (needed if soundfile fails on MP3s with large album art)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            audio, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True,
                                    offset=offset, duration=duration,
                                    res_type="kaiser_fast")
            if audio is not None and len(audio) > SAMPLE_RATE * 2:
                return audio.astype(np.float32)
        except Exception:
            pass
    return None


# ── helpers ───────────────────────────────────────────────────────────────────

def _stats(arr: np.ndarray) -> list[float]:
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 1:
        return [float(np.mean(arr)), float(np.std(arr))]
    return [*np.mean(arr, axis=1).tolist(), *np.std(arr, axis=1).tolist()]


def _extract_from_audio(audio: np.ndarray, sr: int) -> np.ndarray:
    """Compute the full feature vector from a raw audio array."""
    n_fft      = 2048
    hop_length = 512

    stft_mag = np.abs(librosa.stft(audio, n_fft=n_fft, hop_length=hop_length))

    mel_db = librosa.power_to_db(
        librosa.feature.melspectrogram(S=stft_mag ** 2, sr=sr, n_mels=MEL_BANDS)
    )

    mfcc      = librosa.feature.mfcc(S=mel_db, n_mfcc=MFCC_COUNT)
    chroma    = librosa.feature.chroma_stft(S=stft_mag, sr=sr,
                                            n_chroma=CHROMA_COUNT, n_fft=n_fft)
    contrast  = librosa.feature.spectral_contrast(S=stft_mag, sr=sr, n_bands=6)
    rms       = librosa.feature.rms(S=stft_mag)[0]
    centroid  = librosa.feature.spectral_centroid(S=stft_mag, sr=sr, n_fft=n_fft)[0]
    bandwidth = librosa.feature.spectral_bandwidth(S=stft_mag, sr=sr, n_fft=n_fft)[0]
    rolloff   = librosa.feature.spectral_rolloff(S=stft_mag, sr=sr, n_fft=n_fft)[0]
    zcr       = librosa.feature.zero_crossing_rate(audio)[0]

    try:
        tempo_val = float(np.atleast_1d(librosa.feature.tempo(y=audio, sr=sr))[0])
    except Exception:
        tempo_val = 0.0

    try:
        onset_env     = librosa.onset.onset_strength(y=audio, sr=sr,
                                                     hop_length=hop_length)
        beat_strength = onset_env
        onsets        = librosa.onset.onset_detect(onset_envelope=onset_env,
                                                   sr=sr, hop_length=hop_length)
        onset_density = float(len(onsets) / max(len(audio) / sr, 1.0))
    except Exception:
        beat_strength = np.array([0.0])
        onset_density = 0.0

    vector = np.array([
        *_stats(mfcc),
        *_stats(chroma),
        *_stats(contrast),
        *_stats(rms),
        *_stats(centroid),
        *_stats(bandwidth),
        *_stats(rolloff),
        *_stats(zcr),
        tempo_val,
        *_stats(mel_db),
        *_stats(beat_strength),
        onset_density,
    ], dtype=np.float32)

    return np.nan_to_num(vector, nan=0.0, posinf=0.0, neginf=0.0)


def extract_features(source: str | Path) -> np.ndarray:
    """Extract features from the first available segment of a track.
    Used at prediction time — single segment for speed.
    """
    for offset in SEGMENT_OFFSETS:
        audio = load_audio_segment(source, offset=offset,
                                   duration=SEGMENT_DURATION)
        if audio is not None:
            return _extract_from_audio(audio, SAMPLE_RATE)
    raise ValueError(f"Could not decode any segment of: {Path(source).name}")


def extract_all_segments(source: str | Path) -> list[np.ndarray]:
    """Extract features from all time segments of a track.
    Used at training time — multiple segments per song = more training data.
    """
    vectors = []
    for offset in SEGMENT_OFFSETS:
        audio = load_audio_segment(source, offset=offset,
                                   duration=SEGMENT_DURATION)
        if audio is not None:
            vectors.append(_extract_from_audio(audio, SAMPLE_RATE))
    return vectors

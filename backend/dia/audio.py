"""Utilitaires audio (lecture, rééchantillonnage, écriture WAV)."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import soundfile as sf


def load_wav(path: str | Path, target_sr: int = 16000) -> Tuple[np.ndarray, int, float]:
    """Charge un WAV en mono float32 rééchantillonné à `target_sr`.

    Retourne (samples, sr_cible, duree_secondes_source).
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier audio introuvable : {path}")

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    source_duration = len(data) / float(sr)

    if sr != target_sr:
        import librosa

        data = librosa.resample(data, orig_sr=sr, target_sr=target_sr)
        sr = target_sr

    return np.asarray(data, dtype=np.float32), sr, source_duration


def save_wav(path: str | Path, samples: np.ndarray, samplerate: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    # Normalisation douce si trop fort, sans déformer le signal normal
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.99:
        arr = arr * (0.99 / peak)
    sf.write(str(path), arr, int(samplerate))
    return path


def wav_stats(samples: np.ndarray, samplerate: int) -> dict:
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    duration = len(arr) / float(samplerate) if samplerate else 0.0
    rms = float(np.sqrt(np.mean(arr**2))) if arr.size else 0.0
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    return {
        "duration_s": round(duration, 3),
        "samplerate": int(samplerate),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "non_silent": bool(rms > 1e-4),
    }

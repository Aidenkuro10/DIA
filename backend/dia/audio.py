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


def prepare_asr_audio(samples: np.ndarray, samplerate: int = 16000) -> np.ndarray:
    """Prétraite un signal pour la reconnaissance vocale (MMS/Wav2Vec2).

    - conversion mono float32 et suppression de la composante continue (DC) ;
    - détection d'énergie par trames pour rogner les silences trop longs en
      début/fin (sans couper la parole) ;
    - normalisation douce du niveau (pic ~0,95) pour stabiliser le décodage ;
    - ajout d'une petite marge de silence de 80 ms au début et à la fin.
    """
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr

    arr = arr - float(np.mean(arr))

    # Rogner les silences en début/fin avec un seuil relatif au pic et au bruit.
    frame_len = max(1, int(0.02 * samplerate))
    n_frames = max(1, len(arr) // frame_len)
    frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    energies = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_energy = float(np.max(energies)) if energies.size else 0.0
    if peak_energy > 1e-5:
        noise_floor = float(np.percentile(energies, 10))
        threshold = max(peak_energy * 0.04, noise_floor * 2.0)
        voiced = np.where(energies > threshold)[0]
        if voiced.size:
            start = max(0, int(voiced[0]) * frame_len - int(0.12 * samplerate))
            end = min(len(arr), int(voiced[-1] + 1) * frame_len + int(0.15 * samplerate))
            arr = arr[start:end]

    # Normalisation du pic (garde la forme d'onde, évite saturation/faiblesse).
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1e-6:
        target_peak = 0.95
        if peak < target_peak:
            arr = arr * (target_peak / peak)
        elif peak > 0.99:
            arr = arr * (0.95 / peak)

    # Marge de silence (aide le CTC à ne pas coller les phonèmes aux bords).
    margin = np.zeros(int(0.08 * samplerate), dtype=np.float32)
    return np.concatenate([margin, arr.astype(np.float32), margin])


def split_on_silence(
    samples: np.ndarray,
    samplerate: int = 16000,
    max_segment_s: float = 14.0,
    min_silence_s: float = 0.35,
) -> list[np.ndarray]:
    """Découpe un long enregistrement en segments autour des silences.

    Les audios courts (< max_segment_s) sont renvoyés tels quels. Pour les
    audios longs, on évite de saturer l'attention du modèle et on limite les
    dérives de transcription.
    """
    arr = np.asarray(samples, dtype=np.float32).reshape(-1)
    if arr.size <= int(max_segment_s * samplerate):
        return [arr] if arr.size else []

    frame_len = max(1, int(0.03 * samplerate))
    n_frames = max(1, len(arr) // frame_len)
    frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    energies = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak = float(np.max(energies)) if energies.size else 0.0
    if peak <= 1e-5:
        return [arr]
    silence = energies < max(peak * 0.03, 1e-5)

    # Regrouper les trames de silence en intervalles assez longs.
    min_sil_frames = max(1, int(min_silence_s / 0.03))
    silence_points: list[int] = []
    run = 0
    for idx, is_sil in enumerate(silence):
        if is_sil:
            run += 1
        else:
            if run >= min_sil_frames:
                silence_points.append((idx - run + run // 2) * frame_len)
            run = 0
    if run >= min_sil_frames:
        silence_points.append((len(silence) - run // 2) * frame_len)

    max_samples = int(max_segment_s * samplerate)
    segments: list[np.ndarray] = []
    start = 0
    while len(arr) - start > max_samples:
        candidates = [p for p in silence_points if start + int(0.5 * samplerate) < p <= start + max_samples]
        cut = max(candidates) if candidates else start + max_samples
        seg = arr[start:cut]
        if seg.size:
            segments.append(seg)
        start = cut
        # Retire les points de silence déjà consommés.
        silence_points = [p for p in silence_points if p > start]
    tail = arr[start:]
    if tail.size:
        segments.append(tail)
    return segments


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

"""Handler RunPod Serverless pour DIA.

Le worker expose une synthèse vocale wolof (xTTS-v2, instance unique) et, si
besoin, le pipeline vocal complet (audio -> routeur ASR -> cerveau -> TTS).

Format de requête RunPod (`job["input"]`) :
  - Synthèse vocale : {"text": "...", "language": "wol", "speed": 1.0}
    (paramètres optionnels : temperature, top_k, top_p, repetition_penalty, do_sample)
  - ASR seul         : {"mode": "asr", "audio_base64": "...", "language": "wol"}
  - Boucle vocale    : {"mode": "voice", "audio_base64": "...", "language": "wol"}

La réponse contient `audio_base64` (WAV encodé en base64) et les métadonnées
de traitement. Les modèles sont lus depuis les chemins configurés par
l'environnement (par défaut `/runpod-volume/models` dans l'image Docker).
"""

from __future__ import annotations

import base64
import io
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

# Permet d'importer le package `dia` et le script de téléchargement du projet
_PROJECT_ROOT = Path(__file__).resolve().parent
_BACKEND_DIR = _PROJECT_ROOT / "backend"
for _p in (str(_BACKEND_DIR), str(_PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from dia.asr import AsrRouter, canonical_asr_language  # noqa: E402
from dia.audio import load_wav, wav_stats  # noqa: E402
from dia.config import SETTINGS  # noqa: E402
from dia.pipeline import VoiceLoop  # noqa: E402
from dia.tts import (  # noqa: E402
    XTTS_INFER_LOCK,
    XTTS_LANG_MAP,
    XttsWolofTts,
    get_shared_xtts,
    shared_xtts_load_seconds,
)


def _wav_to_base64(wav: np.ndarray, samplerate: int) -> tuple[str, dict[str, Any]]:
    """Encode un signal audio en WAV PCM 16 bits base64 (sans écriture disque)."""
    import soundfile as sf

    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.99:
        arr = arr * (0.99 / peak)
    buf = io.BytesIO()
    sf.write(buf, arr, int(samplerate), format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode("ascii"), wav_stats(arr, samplerate)


def _auto_download_enabled() -> bool:
    """Téléchargement automatique des modèles au premier besoin (activé par défaut)."""
    return os.environ.get("DIA_AUTO_DOWNLOAD", "1").lower() not in ("0", "false", "no", "off")


def _xtts_missing_files() -> list[str]:
    return [
        str(p)
        for p in (
            SETTINGS.xtts_model_config,
            SETTINGS.xtts_model_checkpoint,
            SETTINGS.xtts_vocab,
            SETTINGS.xtts_reference_audio,
        )
        if not Path(p).exists()
    ]


def _mms_missing_files(language: str) -> list[str]:
    model_dir = Path(SETTINGS.model_asr_mms)
    candidates = [
        model_dir / "model.safetensors",
        model_dir / "config.json",
        model_dir / f"adapter.{language}.safetensors",
    ]
    return [str(p) for p in candidates if not p.exists()]


def _ctc_dir_ready(model_dir: Path) -> bool:
    root = Path(model_dir)
    if not (root / "config.json").exists():
        return False
    if (root / "model.safetensors").exists() or (root / "pytorch_model.bin").exists():
        return True
    if (root / "model.safetensors.index.json").exists():
        return True
    return any(root.glob("model-*.safetensors"))


def _bootstrap_models(kind: str, language: str = "wol") -> str | None:
    """Tente de télécharger les modèles manquants sans jamais planter le handler."""
    if not _auto_download_enabled():
        return None
    try:
        from scripts.download_models import (
            ensure_mms_asr_model,
            ensure_pulaar_asr,
            ensure_wolof_300m_asr,
            ensure_xtts_model,
        )

        print(f"[handler] Modèles {kind} manquants -> tentative de téléchargement...", flush=True)
        if kind == "xtts":
            ok = ensure_xtts_model()
        elif kind == "mms":
            ok = ensure_mms_asr_model((language,))
        elif kind == "wolof_300m":
            ok = ensure_wolof_300m_asr()
        elif kind == "pulaar":
            ok = ensure_pulaar_asr()
        else:
            return f"type de modèle inconnu : {kind}"
        if not ok:
            return (
                f"téléchargement {kind} incomplet (réseau, dépôt indisponible ou "
                "archive Google Drive inaccessible)"
            )
        return None
    except Exception as exc:  # noqa: BLE001
        msg = f"{type(exc).__name__}: {str(exc)[:240]}"
        print(f"[handler] Échec du téléchargement automatique {kind}: {msg}", flush=True)
        return msg


def _bootstrap_asr(language: str) -> None:
    """Télécharge le spécialiste de la langue + le repli MMS si besoin."""
    lang = canonical_asr_language(language)
    if lang == "wol":
        if not _ctc_dir_ready(SETTINGS.model_asr_wolof_300m):
            _bootstrap_models("wolof_300m", lang)
        if _mms_missing_files("wol"):
            _bootstrap_models("mms", "wol")
        return
    if lang == "ful":
        if not _ctc_dir_ready(SETTINGS.model_asr_pulaar):
            _bootstrap_models("pulaar", lang)
        if _mms_missing_files("ful"):
            _bootstrap_models("mms", "ful")
        return
    if _mms_missing_files(lang):
        _bootstrap_models("mms", lang)


def _get_tts() -> XttsWolofTts:
    """Retourne l'instance xTTS unique partagée avec VoiceLoop."""
    missing = _xtts_missing_files()
    if missing:
        boot_err = _bootstrap_models("xtts")
        missing = _xtts_missing_files()
        if missing:
            details = (
                "Modèles xTTS Wolof introuvables. Montez le volume RunPod ou définissez "
                "MODEL_DIR / MODEL_TTS_XTTS_WOLOF, ou lancez `python scripts/download_models.py`. "
                "Fichiers manquants : " + ", ".join(missing)
            )
            if boot_err:
                details += f" | téléchargement auto : {boot_err}"
            raise FileNotFoundError(details)

    return get_shared_xtts()


def _decode_audio_to_file(raw: Any, dest: Path) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Le champ audio_base64 doit être une chaîne base64 non vide.")
    if raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    try:
        data = base64.b64decode(raw, validate=True)
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"audio_base64 invalide : {exc}") from exc
    if not data:
        raise ValueError("audio_base64 est vide.")
    dest.write_bytes(data)
    return dest


def _handle_tts(inp: dict[str, Any]) -> dict[str, Any]:
    text = str(inp.get("text") or "").strip()
    if not text:
        raise ValueError("Champ 'text' manquant pour la synthèse vocale.")
    if len(text) > 2000:
        raise ValueError("Le texte dépasse la limite de 2000 caractères.")

    language = str(inp.get("language") or "wol").lower().strip()
    if language not in XTTS_LANG_MAP:
        raise ValueError(
            f"Langue TTS non gérée : {language!r}. Langues disponibles : {sorted(XTTS_LANG_MAP)}"
        )
    def _opt_float(key: str, default: float, lo: float, hi: float) -> float:
        raw = inp.get(key, default)
        try:
            val = float(raw)
        except (TypeError, ValueError):
            val = default
        return max(lo, min(hi, val))

    def _opt_int(key: str, default: int, lo: int, hi: int) -> int:
        raw = inp.get(key, default)
        try:
            val = int(raw)
        except (TypeError, ValueError):
            val = default
        return max(lo, min(hi, val))

    def _opt_bool(key: str, default: bool) -> bool:
        raw = inp.get(key, default)
        if isinstance(raw, str):
            return raw.strip().lower() not in ("0", "false", "no", "off")
        return bool(raw)

    speed = _opt_float("speed", SETTINGS.xtts_speed, 0.5, 1.6)
    temperature = _opt_float("temperature", SETTINGS.xtts_temperature, 0.05, 1.5)
    top_k = _opt_int("top_k", SETTINGS.xtts_top_k, 1, 200)
    top_p = _opt_float("top_p", SETTINGS.xtts_top_p, 0.1, 1.0)
    repetition_penalty = _opt_float(
        "repetition_penalty", SETTINGS.xtts_repetition_penalty, 1.0, 20.0
    )
    do_sample = _opt_bool("do_sample", SETTINGS.xtts_do_sample)

    with XTTS_INFER_LOCK:
        tts = _get_tts()
        wav, sr, synth_s = tts.synthesize(
            text,
            language=language,
            speed=speed,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            do_sample=do_sample,
        )
        engine = tts.engine_name
        load_s = shared_xtts_load_seconds()

    audio_b64, stats = _wav_to_base64(wav, sr)
    return {
        "status": "success",
        "mode": "tts",
        "engine": engine,
        "text": text,
        "language": language,
        "sample_rate": int(sr),
        "audio_format": "wav",
        "audio_base64": audio_b64,
        "audio_stats": stats,
        "timings": {
            "tts_load_s": round(float(load_s), 2),
            "tts_synthesis_s": round(float(synth_s), 2),
        },
    }


def _handle_asr(inp: dict[str, Any], audio_file: Path) -> dict[str, Any]:
    language = canonical_asr_language(str(inp.get("language") or "wol"))
    _bootstrap_asr(language)
    asr = AsrRouter()
    t0 = time.time()
    samples, sr, source_duration = load_wav(audio_file, target_sr=16000)
    text, load_s, infer_s = asr.transcribe_turn(samples, language)
    print(
        f"[handler] ASR modèle={asr.engine_name} | brute={asr.last_raw_text!r} "
        f"| normalisée={text!r}"
        + (f" | {asr.last_fallback_reason}" if asr.last_fallback_reason else ""),
        flush=True,
    )
    return {
        "status": "success",
        "mode": "asr",
        "engine": asr.engine_name,
        "asr_engine": asr.engine_name,
        "language": language,
        "transcript": text,
        "asr_raw_text": asr.last_raw_text,
        "asr_alt_transcript": asr.last_alt_transcript,
        "asr_confidence": asr.last_confidence,
        "asr_clarity": asr.last_clarity,
        "asr_noisy": asr.last_noisy,
        "asr_fallback_reason": asr.last_fallback_reason,
        "input_duration_s": round(float(source_duration), 3),
        "sample_rate": int(sr),
        "timings": {
            "asr_load_s": round(float(load_s), 2),
            "asr_infer_s": round(float(infer_s), 2),
            "total_s": round(time.time() - t0, 2),
        },
    }


def _handle_voice(inp: dict[str, Any], audio_file: Path) -> dict[str, Any]:
    language = str(inp.get("language") or "wol").lower().strip()
    logs: list[str] = []

    language = canonical_asr_language(language)
    _bootstrap_asr(language)
    if _xtts_missing_files():
        _bootstrap_models("xtts")

    with tempfile.TemporaryDirectory(prefix="dia-runpod-") as tmpdir:
        loop = VoiceLoop(log=lambda msg: (logs.append(msg), print(msg, flush=True)))
        result = loop.run_turn(
            audio_file,
            input_language=language,
            output_dir=tmpdir,
        )
        out_path = Path(result.output_audio)
        wav, sr, _ = load_wav(out_path, target_sr=24000)
        audio_b64, _ = _wav_to_base64(wav, sr)

    return {
        "status": "success",
        "mode": "voice",
        "transcript": result.transcript,
        "asr_raw_text": result.asr_raw_text,
        "asr_alt_transcript": result.asr_alt_transcript,
        "response_text": result.brain.get("text"),
        "response_language": result.brain.get("language"),
        "asr_confidence": result.asr_confidence,
        "asr_clarity": result.asr_clarity,
        "asr_noisy": result.asr_noisy,
        "llm_called": result.brain.get("llm_called"),
        "llm_error": result.brain.get("online_error"),
        "llm_interpretation": result.brain.get("llm_interpretation"),
        "llm_uncertain": result.brain.get("llm_uncertain"),
        "llm_raw_response": result.brain.get("llm_raw_response"),
        "llm_translation": result.brain.get("llm_translation"),
        "brain": result.brain,
        "asr_engine": result.asr_engine,
        "asr_fallback_reason": result.asr_fallback_reason,
        "tts_engine": result.tts_engine,
        "audio_format": "wav",
        "sample_rate": int(sr),
        "audio_base64": audio_b64,
        "audio_stats": result.output_stats,
        "timings": {
            "asr_seconds": result.asr_seconds,
            "tts_seconds": result.tts_seconds,
            "total_s": result.total_seconds,
        },
    }


def handler(job: dict[str, Any]) -> dict[str, Any]:
    """Point d'entrée RunPod Serverless."""
    try:
        if not isinstance(job, dict) or not isinstance(job.get("input"), dict):
            raise ValueError("Requête invalide : champ 'input' (objet JSON) requis.")
        inp: dict[str, Any] = job["input"]

        mode = str(inp.get("mode") or "").lower().strip()
        has_text = bool(str(inp.get("text") or "").strip())
        audio_raw = inp.get("audio_base64") or inp.get("audio")
        has_audio = bool(audio_raw)

        if mode == "ping":
            return {
                "status": "success",
                "mode": "ping",
                "message": "pong",
                "model_root": str(SETTINGS.models_dir),
                "auto_download": _auto_download_enabled(),
                "models_present": {
                    "xtts_config": SETTINGS.xtts_model_config.exists(),
                    "xtts_checkpoint": SETTINGS.xtts_model_checkpoint.exists(),
                    "xtts_vocab": SETTINGS.xtts_vocab.exists(),
                    "xtts_reference_audio": SETTINGS.xtts_reference_audio.exists(),
                    "mms_asr_dir": SETTINGS.model_asr_mms.exists(),
                    "wolof_mms300": _ctc_dir_ready(SETTINGS.model_asr_wolof_300m),
                    "pulaar_omni": _ctc_dir_ready(SETTINGS.model_asr_pulaar),
                },
            }

        if mode == "tts" or (has_text and not mode):
            return _handle_tts(inp)

        if mode in ("asr", "voice", "conversation") or has_audio:
            if not has_audio:
                raise ValueError(
                    "Champ 'audio_base64' manquant pour les modes audio (asr / voice)."
                )
            with tempfile.TemporaryDirectory(prefix="dia-input-") as tmpdir:
                audio_file = _decode_audio_to_file(audio_raw, Path(tmpdir) / "input.wav")
                if mode == "asr":
                    return _handle_asr(inp, audio_file)
                return _handle_voice(inp, audio_file)

        raise ValueError(
            "Requête vide. Fournissez 'text' (TTS wolof) ou 'mode' parmi "
            "'tts', 'asr', 'voice', 'ping' avec 'audio_base64'."
        )
    except Exception as exc:  # noqa: BLE001 — réponse d'erreur structurée pour RunPod
        traceback.print_exc()
        return {
            "status": "error",
            "error_type": type(exc).__name__,
            "error": f"{type(exc).__name__}: {exc}",
            "model_root": str(SETTINGS.models_dir),
        }


if __name__ == "__main__":
    print(
        "[handler] Démarrage worker DIA RunPod Serverless | "
        f"MODEL_DIR={os.environ.get('MODEL_DIR', str(SETTINGS.models_dir))}",
        flush=True,
    )
    import runpod

    runpod.serverless.start({"handler": handler})

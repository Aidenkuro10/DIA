"""Boucle vocale complète DIA : audio entrant -> ASR -> réponse -> audio sortant.

Gestion mémoire GPU : un seul modèle ASR en VRAM à la fois, déchargé
(`unload` + `torch.cuda.empty_cache`) avant le TTS. xTTS est une instance
partagée (handler + VoiceLoop) et n'est pas déchargé entre les tours.
"""

from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import torch

from .asr import AsrRouter, OnlineAsr, canonical_asr_language
from .audio import load_wav, save_wav, wav_stats
from .brain import ConversationBrain, BrainResult
from .config import SETTINGS
from .tts import (
    MmsTts,
    XTTS_INFER_LOCK,
    get_shared_xtts,
    shared_xtts_is_loaded,
    shared_xtts_load_seconds,
)


@dataclass
class TurnResult:
    timestamp: str
    input_audio: str
    input_language: str
    transcript: str
    asr_engine: str
    asr_seconds: dict[str, float]
    brain: dict[str, Any]
    tts_engine: str
    tts_seconds: dict[str, float]
    output_audio: str
    output_stats: dict[str, Any]
    total_seconds: float
    online_asr_error: str | None = None
    asr_confidence: float | None = None
    asr_clarity: float | None = None
    asr_noisy: bool | None = None
    asr_raw_text: str | None = None
    asr_alt_transcript: str | None = None
    asr_trimmed_duration_s: float | None = None
    asr_fallback_reason: str | None = None


class VoiceLoop:
    def __init__(self, log: Callable[[str], None] = print) -> None:
        self.log = log
        self.brain = ConversationBrain()
        self.asr = AsrRouter()

    def run_turn(
        self,
        input_audio: str | Path,
        input_language: str = "wol",
        output_dir: str | Path | None = None,
    ) -> TurnResult:
        """Exécute un tour complet sur un fichier audio WAV réel."""
        t_start = time.time()
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        out_dir = Path(output_dir) if output_dir else (SETTINGS.outputs_dir / "turns")
        out_dir.mkdir(parents=True, exist_ok=True)

        # ------------------------------------------------------------------
        # 1) Entrée audio -> compréhension (ASR local)
        # ------------------------------------------------------------------
        self.log(f"\n[1/4] Entrée audio : {input_audio}")
        samples, sr, source_duration = load_wav(input_audio, target_sr=16000)
        self.log(
            f"      Audio chargé : {source_duration:.2f} s, rééchantillonné à {sr} Hz mono, "
            f"{len(samples)} échantillons"
        )
        asr_load_s = 0.0
        asr_infer_s = 0.0
        asr_confidence: float | None = None
        asr_clarity: float | None = None
        asr_noisy: bool | None = None
        asr_raw_text: str | None = None
        asr_alt_transcript: str | None = None
        asr_trimmed_duration_s: float | None = None
        asr_fallback_reason: str | None = None
        online_asr_error: str | None = None
        transcript = ""
        asr_engine = ""
        asr_lang = canonical_asr_language(input_language)

        if SETTINGS.asr_online_configured:
            online_asr = OnlineAsr()
            self.log(f"      Tentative ASR en ligne : {online_asr.engine_name}...")
            try:
                transcript, asr_infer_s = online_asr.transcribe_file(input_audio, input_language)
                asr_engine = online_asr.engine_name
                self.log(f"      ASR en ligne OK en {asr_infer_s:.1f} s")
            except Exception as exc:  # noqa: BLE001
                online_asr_error = f"{type(exc).__name__}: {str(exc)[:200]}"
                self.log(f"      ASR en ligne indisponible : {online_asr_error}")
                self.log("      → repli sur le routeur ASR local")

        if not transcript:
            self.log(
                f"      Routeur ASR : langue demandée={input_language!r} "
                f"(canonique={asr_lang!r}) — un seul modèle en VRAM"
            )
            self.log("      Transcription en cours...")
            transcript, asr_load_s, asr_infer_s = self.asr.transcribe_turn(
                samples, asr_lang
            )
            asr_confidence = self.asr.last_confidence
            asr_clarity = self.asr.last_clarity
            asr_noisy = self.asr.last_noisy
            asr_raw_text = self.asr.last_raw_text or transcript
            asr_alt_transcript = self.asr.last_alt_transcript
            asr_trimmed_duration_s = round(self.asr.last_trimmed_duration_s, 2)
            asr_fallback_reason = self.asr.last_fallback_reason
            asr_engine = self.asr.engine_name
            self.log(f"      Modèle ASR utilisé : {asr_engine}")
            if asr_fallback_reason:
                self.log(f"      Repli ASR : {asr_fallback_reason}")
            self.log(f"      ASR chargé en {asr_load_s:.1f} s")
            self.log(
                f"      Transcription obtenue en {asr_infer_s:.1f} s "
                f"(confiance hors-blancs≈{asr_confidence}, clarté={asr_clarity}, "
                f"bruitée={'OUI' if asr_noisy else 'non'}, segments={self.asr.last_segments}, "
                f"audio prétraité={asr_trimmed_duration_s} s, "
                f"langue décodée={self.asr.last_decode_language})"
            )
            self.log(f"      Transcription brute (CTC) : {asr_raw_text!r}")
            self.log(f"      Transcription normalisée : {transcript!r}")
            if asr_alt_transcript:
                self.log(
                    f"      Hypothèse alternative "
                    f"({self.asr.last_alt_language}) : {asr_alt_transcript!r}"
                )
            self.log("      ASR déchargé + torch.cuda.empty_cache() (VRAM libre pour le TTS)")

        self.log(
            f"      Résumé ASR : modèle={asr_engine or '—'} | "
            f"brute={(asr_raw_text or transcript)!r}"
        )
        self.log(f"\n[2/4] Texte compris ({asr_lang}) : {transcript!r}")

        # ------------------------------------------------------------------
        # 2) Génération de la réponse (règles locales ou DeepSeek)
        # ------------------------------------------------------------------
        self.log(f"      Transcription brute transmise au cerveau : {transcript!r}")
        if asr_confidence is not None:
            self.log(
                f"      Confiance ASR : {asr_confidence} | clarté={asr_clarity} | "
                f"bruitée={'OUI' if asr_noisy else 'non'} "
                "(DeepSeek appelé malgré tout ; sujet incertain → demande de répétition)"
            )
        brain_result: BrainResult = self.brain.respond(
            transcript,
            input_language=input_language,
            asr_confidence=asr_confidence,
            asr_clarity=asr_clarity,
            asr_noisy=asr_noisy,
        )
        self.log(
            f"      Langue de réponse détectée : {brain_result.language} | "
            f"intention : {brain_result.intent} | "
            f"source : {brain_result.source} | "
            f"transfert humain requis : {'OUI' if brain_result.needs_human else 'non'}"
        )
        self.log(
            f"      DeepSeek appelé : {'OUI' if brain_result.llm_called else 'non'}"
            + (f" | erreur : {brain_result.online_error}" if brain_result.online_error else "")
        )
        if brain_result.llm_called and brain_result.llm_interpretation:
            self.log(
                f"      Interprétation retenue : {brain_result.llm_interpretation!r}"
                f" | incertaine={'OUI' if brain_result.llm_uncertain else 'non'}"
            )
        if brain_result.llm_called and brain_result.llm_french_answer:
            self.log(f"      Réponse factuelle (FR) DeepSeek : {brain_result.llm_french_answer!r}")
        if brain_result.llm_called and brain_result.llm_translation:
            self.log(f"      Réponse wolof (traduite/formulée) DeepSeek : {brain_result.llm_translation!r}")
        if brain_result.llm_called and brain_result.llm_raw_response:
            raw_preview = brain_result.llm_raw_response.replace("\n", " ")
            self.log(f"      Réponse brute DeepSeek : {raw_preview[:600]!r}")
        if brain_result.matched_entry:
            self.log(f"      Entrée de connaissance utilisée : {brain_result.matched_entry}")
        if brain_result.online_error:
            self.log(f"      DeepSeek indisponible : {brain_result.online_error} → repli règles locales")
        if brain_result.source == "regles_locales" and brain_result.intent == "inconnu":
            self.log(
                "      Réponse de repli honnête : DeepSeek non exploitable, "
                "je demande de reformuler (pas de transfert automatique)"
            )
        if brain_result.intent == "transfert_humain":
            self.log("      Sujet sensible : transfert humain proposé")
        self.log(f"      Réponse texte : {brain_result.text!r}")

        # ------------------------------------------------------------------
        # 3) Sortie audio (TTS local)
        # ------------------------------------------------------------------
        self.log(
            f"\n[3/4] Synthèse vocale (langue de réponse='{brain_result.language}')..."
        )
        tts_engine, tts_load_s, wav, wav_sr, tts_infer_s = self._synthesize(brain_result)
        self.log(f"      TTS chargé en {tts_load_s:.1f} s ({tts_engine})")
        self.log(f"      Audio généré en {tts_infer_s:.1f} s")

        # ------------------------------------------------------------------
        # 4) Écriture + rapport
        # ------------------------------------------------------------------
        self.log(f"\n[4/4] Sauvegarde...")
        ts_tag = f"{timestamp}_{input_language}"
        output_audio = out_dir / f"{ts_tag}_response.wav"
        save_wav(output_audio, wav, wav_sr)
        stats = wav_stats(wav, wav_sr)
        transcript_file = out_dir / f"{ts_tag}_transcript.txt"
        transcript_file.write_text(
            f"Entrée audio : {input_audio}\n"
            f"Langue ASR : {asr_lang}\n"
            f"Modèle ASR : {asr_engine}\n"
            f"Repli ASR : {asr_fallback_reason}\n"
            f"Confiance ASR : {asr_confidence}\n"
            f"Clarté ASR : {asr_clarity}\n"
            f"ASR bruitée : {asr_noisy}\n"
            f"Transcription brute (CTC) : {asr_raw_text}\n"
            f"Hypothèse alternative : {asr_alt_transcript}\n"
            f"Transcription normalisée : {transcript}\n"
            f"DeepSeek appelé : {'OUI' if brain_result.llm_called else 'non'}\n"
            f"Erreur DeepSeek : {brain_result.online_error}\n"
            f"Interprétation DeepSeek : {brain_result.llm_interpretation}\n"
            f"Réponse factuelle (FR) : {brain_result.llm_french_answer}\n"
            f"Traduction wolof : {brain_result.llm_translation}\n"
            f"Réponse brute DeepSeek : {brain_result.llm_raw_response}\n"
            f"Réponse finale : {brain_result.text}\n"
            f"Intention : {brain_result.intent}\n"
            f"Source : {brain_result.source}\n"
            f"Transfert humain : {'OUI' if brain_result.needs_human else 'non'}\n",
            encoding="utf-8",
        )

        total_s = time.time() - t_start
        result = TurnResult(
            timestamp=timestamp,
            input_audio=str(Path(input_audio).resolve()),
            input_language=input_language,
            transcript=transcript,
            asr_engine=asr_engine,
            asr_seconds={"load": round(asr_load_s, 2), "infer": round(asr_infer_s, 2)},
            brain=brain_result.to_dict(),
            tts_engine=tts_engine,
            tts_seconds={"load": round(tts_load_s, 2), "infer": round(tts_infer_s, 2)},
            output_audio=str(output_audio.resolve()),
            output_stats=stats,
            total_seconds=round(total_s, 2),
            online_asr_error=online_asr_error,
            asr_confidence=asr_confidence,
            asr_clarity=asr_clarity,
            asr_noisy=asr_noisy,
            asr_raw_text=asr_raw_text,
            asr_alt_transcript=asr_alt_transcript,
            asr_trimmed_duration_s=asr_trimmed_duration_s,
            asr_fallback_reason=asr_fallback_reason,
        )

        result_file = out_dir / f"{ts_tag}_result.json"
        result_file.write_text(json.dumps(asdict(result), ensure_ascii=False, indent=2), encoding="utf-8")

        self.log(f"      Audio de réponse : {output_audio}")
        self.log(
            f"      Détails audio : {stats['duration_s']} s, {stats['samplerate']} Hz, "
            f"RMS={stats['rms']} pic={stats['peak']} (signal non silencieux : {stats['non_silent']})"
        )
        self.log(f"      Transcription texte : {transcript_file}")
        self.log(f"      Rapport JSON : {result_file}")
        self.log(f"\n✅ Tour terminé en {total_s:.1f} s")
        return result

    def _synthesize(self, brain_result: BrainResult):
        lang = brain_result.language
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        if lang in ("wol", "fra", "eng"):
            with XTTS_INFER_LOCK:
                already = shared_xtts_is_loaded()
                tts = get_shared_xtts()
                load_s = 0.0 if already else shared_xtts_load_seconds()
                wav, sr, infer_s = tts.synthesize(brain_result.text, language=lang)
            if already:
                self.log("      xTTS partagé déjà en VRAM (pas de second chargement)")
            else:
                self.log("      xTTS partagé chargé (instance unique handler + VoiceLoop)")
            return tts.engine_name, load_s, wav, sr, infer_s

        if lang in ("ful", "dyo"):
            model_dir = SETTINGS.model_tts_mms_ful if lang == "ful" else SETTINGS.model_tts_mms_dyo
            tts = MmsTts(model_dir, lang)
            load_s = tts.load()
            wav, sr, infer_s = tts.synthesize(brain_result.text)
            engine = tts.engine_name
            tts.unload()
            self.log("      TTS MMS déchargé (mémoire libérée)")
            return engine, load_s, wav, sr, infer_s

        raise ValueError(f"Aucun moteur TTS configuré pour la langue '{lang}'")


def run_once(input_audio: str | Path, input_language: str = "wol") -> TurnResult:
    """Fonction pratique pour un test unique."""
    loop = VoiceLoop()
    return loop.run_turn(input_audio, input_language=input_language)

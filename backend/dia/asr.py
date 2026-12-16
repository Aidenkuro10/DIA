"""Reconnaissance vocale locale avec MMS-1B-ALL (adaptateurs wol/ful/dyo/fra/eng...)."""

from __future__ import annotations

import gc
import re
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import torch

from .audio import prepare_asr_audio, split_on_silence
from .config import SETTINGS


@dataclass
class AsrResult:
    text: str
    language: str
    engine: str
    load_seconds: float
    infer_seconds: float


class OnlineAsr:
    """ASR en ligne optionnel via un endpoint /audio/transcriptions compatible OpenAI."""

    def __init__(self) -> None:
        self.engine_name = f"ASR en ligne ({SETTINGS.asr_model or 'non configuré'})"

    def transcribe_file(self, audio_path: str | Path, language: str = "wol") -> tuple[str, float]:
        t0 = time.time()
        data: dict[str, str] = {"model": SETTINGS.asr_model}
        if language:
            data["language"] = language
        with open(audio_path, "rb") as fh:
            r = httpx.post(
                SETTINGS.asr_base_url.rstrip("/") + "/audio/transcriptions",
                headers={"Authorization": f"Bearer {SETTINGS.asr_api_key}"},
                files={"file": (Path(audio_path).name, fh, "audio/wav")},
                data=data,
                timeout=SETTINGS.asr_timeout_s,
            )
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        payload = r.json()
        text = str(payload.get("text", "")).strip()
        if not text:
            raise RuntimeError(f"réponse vide : {payload}")
        return text, time.time() - t0


class MmsAsr:
    """MMS-1B-ALL : modèle multilingue avec adaptateurs de langue déjà téléchargés."""

    engine_name = "MMS-1B-ALL (facebook/mms-1b-all)"

    def __init__(self, model_dir: Path | None = None, beam_width: int = 6) -> None:
        self.model_dir = model_dir or SETTINGS.model_asr_mms
        self.processor = None
        self.model = None
        self.language: str | None = None
        self.beam_width = max(1, int(beam_width))
        # Dernières métadonnées de transcription (utiles pour le diagnostic/UI)
        self.last_confidence: float | None = None
        self.last_segments: int = 0
        self.last_raw_duration_s: float = 0.0
        self.last_trimmed_duration_s: float = 0.0

    def load(self, language: str) -> float:
        if language not in SETTINGS.mms_languages:
            raise ValueError(
                f"Langue '{language}' non supportée par les adaptateurs locaux. "
                f"Langues disponibles : {', '.join(SETTINGS.mms_languages)}"
            )
        adapter_file = self.model_dir / f"adapter.{language}.safetensors"
        if not adapter_file.exists():
            raise FileNotFoundError(f"Adaptateur MMS manquant : {adapter_file}")

        t0 = time.time()
        from transformers import AutoProcessor, Wav2Vec2ForCTC

        self.processor = AutoProcessor.from_pretrained(str(self.model_dir), local_files_only=True)
        self.processor.tokenizer.set_target_lang(language)
        self.model = Wav2Vec2ForCTC.from_pretrained(
            str(self.model_dir),
            local_files_only=True,
            low_cpu_mem_usage=True,
        )
        self.model.load_adapter(language)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        self.model.eval()
        self.language = language
        return time.time() - t0

    def _decode_ids(self, ids: list[int]) -> str:
        if not ids:
            return ""
        try:
            return self.processor.tokenizer.decode(list(ids), skip_special_tokens=True).strip()
        except Exception:  # noqa: BLE001
            return self.processor.tokenizer.decode(list(ids)).strip()

    @staticmethod
    def _ctc_prefix_beam_search(
        log_probs: np.ndarray,
        blank_id: int,
        beam_width: int = 6,
        top_k: int = 8,
    ) -> tuple[list[int], float]:
        """Recherche par faisceau CTC (sans modèle de langue externe).

        Améliore le décodage glouton sur les mots wolof allongés/ambigus, sans
        dépendance supplémentaire. Retourne (meilleurs ids, confiance moyenne).
        """
        neg_inf = -1e30
        # prefix -> (log_p_blank, log_p_non_blank)
        beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}
        t_steps, vocab = log_probs.shape
        if vocab == 0 or t_steps == 0:
            return [], 0.0

        # Top-k par trame, accélère fortement le faisceau.
        k = min(top_k, vocab)
        for t in range(t_steps):
            frame = log_probs[t]
            top_idx = np.argpartition(frame, -k)[-k:]
            top_idx = top_idx[np.argsort(frame[top_idx])[::-1]]
            top = [(int(i), float(frame[i])) for i in top_idx]

            new_beam: dict[tuple[int, ...], list[float]] = {}
            for prefix, (pb, pnb) in beam.items():
                total = float(np.logaddexp(pb, pnb))
                for tok, lp in top:
                    if tok == blank_id:
                        cur = new_beam.get(prefix)
                        if cur is None:
                            new_beam[prefix] = [float(np.logaddexp(pb + lp, pnb + lp)), neg_inf]
                        else:
                            cur[0] = float(np.logaddexp(cur[0], float(np.logaddexp(pb + lp, pnb + lp))))
                        continue
                    if prefix and prefix[-1] == tok:
                        # Même lettre que la précédente : sans blank reste identique,
                        # après blank on l'allonge d'une occurrence.
                        cur = new_beam.get(prefix)
                        if cur is None:
                            new_beam[prefix] = [pb + lp, pnb + lp]
                        else:
                            cur[0] = float(np.logaddexp(cur[0], pb + lp))
                            cur[1] = float(np.logaddexp(cur[1], pnb + lp))
                        extended = prefix + (tok,)
                        cur_ext = new_beam.get(extended)
                        val = pb + lp
                        if cur_ext is None:
                            new_beam[extended] = [neg_inf, val]
                        else:
                            cur_ext[1] = float(np.logaddexp(cur_ext[1], val))
                    else:
                        extended = prefix + (tok,)
                        val = total + lp
                        cur_ext = new_beam.get(extended)
                        if cur_ext is None:
                            new_beam[extended] = [neg_inf, val]
                        else:
                            cur_ext[1] = float(np.logaddexp(cur_ext[1], val))

            ranked = sorted(
                new_beam.items(),
                key=lambda kv: float(np.logaddexp(kv[1][0], kv[1][1])),
                reverse=True,
            )[: max(1, beam_width)]
            beam = {p: (v[0], v[1]) for p, v in ranked}
            if not beam:
                break

        best_prefix = max(
            beam.items(), key=lambda kv: float(np.logaddexp(kv[1][0], kv[1][1]))
        )[0]
        # Confiance : probabilité moyenne du meilleur token par trame.
        confidence = float(np.exp(log_probs.max(axis=1)).mean()) if t_steps else 0.0
        return list(best_prefix), confidence

    def transcribe(self, audio_16k: np.ndarray) -> tuple[str, float]:
        if self.model is None or self.processor is None:
            raise RuntimeError("Le modèle ASR n'est pas chargé.")
        t0 = time.time()

        raw = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        self.last_raw_duration_s = len(raw) / 16000.0
        prepared = prepare_asr_audio(raw, samplerate=16000)
        self.last_trimmed_duration_s = len(prepared) / 16000.0
        segments = split_on_silence(prepared, samplerate=16000, max_segment_s=14.0)
        self.last_segments = len(segments)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        blank_id = int(getattr(self.model.config, "pad_token_id", 0) or 0)
        pieces: list[str] = []
        confidences: list[float] = []

        for seg in segments:
            if seg.size < int(0.05 * 16000):
                continue
            inputs = self.processor(
                seg, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.model(**inputs).logits
            log_probs = torch.log_softmax(logits.float(), dim=-1)[0].cpu().numpy()

            if self.beam_width > 1:
                try:
                    ids, conf = self._ctc_prefix_beam_search(
                        log_probs, blank_id=blank_id, beam_width=self.beam_width
                    )
                    text = self._decode_ids(ids)
                except Exception:  # noqa: BLE001 — repli glouton sûr
                    ids = log_probs.argmax(axis=-1).tolist()
                    text = self._decode_ids(ids)
                    conf = float(np.exp(log_probs.max(axis=1)).mean())
            else:
                ids = log_probs.argmax(axis=-1).tolist()
                text = self._decode_ids(ids)
                conf = float(np.exp(log_probs.max(axis=1)).mean())

            if text:
                pieces.append(text)
                confidences.append(conf)

        full_text = " ".join(pieces)
        full_text = re.sub(r"\s+", " ", full_text).strip()
        self.last_confidence = round(float(np.mean(confidences)), 4) if confidences else 0.0
        return full_text, time.time() - t0

    def unload(self) -> None:
        self.processor = None
        self.model = None
        self.language = None
        self.last_confidence = None
        self.last_segments = 0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

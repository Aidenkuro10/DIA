"""Reconnaissance vocale locale avec MMS-1B-ALL (adaptateurs wol/ful/dyo/fra/eng...)."""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import torch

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

    def __init__(self, model_dir: Path | None = None) -> None:
        self.model_dir = model_dir or SETTINGS.model_asr_mms
        self.processor = None
        self.model = None
        self.language: str | None = None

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

    def transcribe(self, audio_16k: np.ndarray) -> tuple[str, float]:
        if self.model is None or self.processor is None:
            raise RuntimeError("Le modèle ASR n'est pas chargé.")
        t0 = time.time()
        inputs = self.processor(audio_16k, sampling_rate=16000, return_tensors="pt")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits
        ids = logits.argmax(dim=-1)
        text = self.processor.batch_decode(ids)[0].strip()
        return text, time.time() - t0

    def unload(self) -> None:
        self.processor = None
        self.model = None
        self.language = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

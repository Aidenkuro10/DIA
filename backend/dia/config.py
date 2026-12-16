"""Configuration locale de DIA (chemins des modèles déjà installés, réglages)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# backend/dia/config.py -> racine du projet = dia-core
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _env_path(name: str, default: str) -> Path:
    raw = os.environ.get(name, default)
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


def _model_path(name: str, subdir: str) -> Path:
    """Chemin d'un modèle : variable dédiée si définie, sinon MODEL_DIR/subdir."""
    raw = os.environ.get(name)
    if raw:
        p = Path(raw)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()
    base = Path(os.environ.get("MODEL_DIR", "./models"))
    if not base.is_absolute():
        base = PROJECT_ROOT / base
    return (base / subdir).resolve()


@dataclass
class Settings:
    models_dir: Path = field(default_factory=lambda: _env_path("MODEL_DIR", "./models"))
    model_asr_mms: Path = field(
        default_factory=lambda: _model_path("MODEL_ASR_MMS_ALL", "facebook__mms-1b-all")
    )
    model_asr_whisper_wo: Path = field(
        default_factory=lambda: _model_path(
            "MODEL_ASR_WHISPER_WOLOF", "galsenai__whisper-large-v3-wo"
        )
    )
    model_tts_xtts_wo: Path = field(
        default_factory=lambda: _model_path(
            "MODEL_TTS_XTTS_WOLOF", "galsenai__xTTS-v2-wolof"
        )
    )
    model_tts_mms_ful: Path = field(
        default_factory=lambda: _model_path("MODEL_TTS_MMS_FUL", "facebook__mms-tts-ful")
    )
    model_tts_mms_dyo: Path = field(
        default_factory=lambda: _model_path("MODEL_TTS_MMS_DYO", "facebook__mms-tts-dyo")
    )
    outputs_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs")

    # --- Services en ligne optionnels (compatible OpenAI) ---
    # Si LLM_BASE_URL et une clé sont renseignés, Dia utilise ce LLM en ligne
    # pour la réflexion ; sinon (ou en cas d'échec) il retombe sur le moteur local.
    llm_base_url: str = field(default_factory=lambda: os.environ.get("LLM_BASE_URL", ""))
    llm_model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", ""))
    llm_api_key: str = field(
        default_factory=lambda: os.environ.get("LLM_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("HF_TOKEN", "")
    )
    llm_timeout_s: float = field(
        default_factory=lambda: float(os.environ.get("LLM_TIMEOUT_S", "25"))
    )
    # ASR en ligne optionnel (endpoint /audio/transcriptions compatible OpenAI)
    asr_base_url: str = field(default_factory=lambda: os.environ.get("ASR_BASE_URL", ""))
    asr_model: str = field(default_factory=lambda: os.environ.get("ASR_MODEL", ""))
    asr_api_key: str = field(
        default_factory=lambda: os.environ.get("ASR_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("HF_TOKEN", "")
    )
    asr_timeout_s: float = field(
        default_factory=lambda: float(os.environ.get("ASR_TIMEOUT_S", "60"))
    )

    # Langues gérées par MMS-1B-ALL téléchargées localement
    mms_languages: tuple[str, ...] = ("wol", "ful", "dyo", "fra", "eng", "por", "bam", "ptu")

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_base_url.strip() and self.llm_api_key.strip())

    @property
    def asr_online_configured(self) -> bool:
        return bool(self.asr_base_url.strip() and self.asr_model.strip() and self.asr_api_key.strip())

    @property
    def xtts_checkpoint_dir(self) -> Path:
        return self.model_tts_xtts_wo / "galsenai-xtts-wo-checkpoints"

    @property
    def xtts_model_config(self) -> Path:
        return self.xtts_checkpoint_dir / "Anta_GPT_XTTS_Wo" / "config.json"

    @property
    def xtts_model_checkpoint(self) -> Path:
        return self.xtts_checkpoint_dir / "Anta_GPT_XTTS_Wo" / "best_model_89250.pth"

    @property
    def xtts_vocab(self) -> Path:
        return self.xtts_checkpoint_dir / "XTTS_v2.0_original_model_files" / "vocab.json"

    @property
    def xtts_reference_audio(self) -> Path:
        return self.xtts_checkpoint_dir / "anta_sample.wav"


SETTINGS = Settings()

"""
Télécharge et met en cache les modèles Hugging Face pour DIA.
Cible : dia-core/models/
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import snapshot_download

# Racine du projet (dia-core/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"

# Charge .env local (HF_TOKEN, HF_HUB_DISABLE_XET, …) sans l'écraser si déjà exporté
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Langues Ouest-Africaines / opérationnelles pour MMS-1B-ALL
# (Sérère / srr absent du dépôt MMS public)
MMS_LANGS = ("wol", "ful", "dyo", "por", "fra", "eng", "bam", "ptu")

# (repo_id, allow_patterns | None, ignore_patterns | None)
MODELS: list[tuple[str, list[str] | None, list[str] | None]] = [
    # ASR Wolof & Code-switching (gated — nécessite HF_TOKEN + accès approuvé)
    ("AIHubSN/Kiriku-Wolof-ASR", None, None),
    # Repo HF officiel : whisper-large-v3-wo (pas *-wolof)
    ("galsenai/whisper-large-v3-wo", None, None),
    # ASR Multilingue — poids + adaptateurs langues cibles uniquement (économie disque)
    (
        "facebook/mms-1b-all",
        [
            "*.json",
            "*.txt",
            "*.md",
            ".gitattributes",
            "model.safetensors",
            *[f"adapter.{lang}.*" for lang in MMS_LANGS],
            *[f"vocabs/{lang}.txt" for lang in MMS_LANGS],
        ],
        ["pytorch_model.bin"],  # doublon de model.safetensors
    ),
    # ASR Français / Anglais haute vitesse
    ("Systran/faster-whisper-large-v3", None, None),
    # Embeddings multilingues (RAG juridique/technique)
    ("BAAI/bge-m3", None, None),
    # Synthèse vocale (TTS) Wolof & langues locales
    ("galsenai/xTTS-v2-wolof", None, None),
    # Note: facebook/mms-tts-wol n'existe pas sur le Hub (404).
    # Pulaar/Fulfulde = mms-tts-ful (pas *-fuc).
    ("facebook/mms-tts-ful", None, None),
    ("facebook/mms-tts-dyo", None, None),
]


def repo_local_dir(repo_id: str) -> Path:
    """Convertit 'org/name' en chemin local models/org__name."""
    return MODELS_DIR / repo_id.replace("/", "__")


def download_all() -> int:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    print(f"Répertoire modèles : {MODELS_DIR}")
    print(f"Nombre de modèles  : {len(MODELS)}")
    print(f"HF auth            : {'oui' if token else 'non (rate-limit + modèles gated inaccessibles)'}\n")

    failures: list[tuple[str, str]] = []

    for i, (repo_id, allow_patterns, ignore_patterns) in enumerate(MODELS, start=1):
        local_dir = repo_local_dir(repo_id)
        print(f"[{i}/{len(MODELS)}] Téléchargement : {repo_id}")
        print(f"               → {local_dir}")
        try:
            kwargs: dict = {
                "repo_id": repo_id,
                "local_dir": str(local_dir),
            }
            if token:
                kwargs["token"] = token
            if allow_patterns:
                kwargs["allow_patterns"] = allow_patterns
            if ignore_patterns:
                kwargs["ignore_patterns"] = ignore_patterns

            path = snapshot_download(**kwargs)
            print(f"               OK : {path}\n")
        except Exception as exc:  # noqa: BLE001 — rapport explicite par modèle
            msg = str(exc)
            print(f"               ÉCHEC : {msg}\n")
            failures.append((repo_id, msg))

    print("=" * 60)
    if failures:
        print(f"Terminé avec {len(failures)} échec(s) sur {len(MODELS)} :")
        for repo_id, msg in failures:
            short = msg.split("\n")[0][:200]
            print(f"  - {repo_id}: {short}")
        return 1

    print(f"Tous les {len(MODELS)} modèles sont présents dans {MODELS_DIR}")
    for repo_id, _, _ in MODELS:
        print(f"  ✓ {repo_id} → {repo_local_dir(repo_id)}")
    return 0


if __name__ == "__main__":
    sys.exit(download_all())

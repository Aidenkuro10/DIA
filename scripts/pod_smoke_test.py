"""Test de fumée à lancer sur le Pod (ou tout hôte GPU) pour DIA.

Vérifie :
1. l'environnement (CUDA, MODEL_DIR, présence des modèles) ;
2. le téléchargement/téléprésence des modèles essentiels sans exiger HF_TOKEN ;
3. le mode ping du handler ;
4. une synthèse vocale wolof réelle via handler.py (si xTTS est disponible).

Usage :
    cd /DIA && python scripts/pod_smoke_test.py
"""

from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
for p in (str(PROJECT_ROOT / "backend"), str(PROJECT_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)


def main() -> int:
    print("=" * 72)
    print("DIA — smoke test Pod")
    print("=" * 72)
    print("MODEL_DIR :", os.environ.get("MODEL_DIR", str(PROJECT_ROOT / "models")))
    print("HF_TOKEN  :", "présent" if os.environ.get("HF_TOKEN") else "absent (OK pour les dépôts publics)")
    try:
        import torch

        print("torch     :", torch.__version__, "| CUDA:", torch.cuda.is_available())
        if torch.cuda.is_available():
            print("GPU       :", torch.cuda.get_device_name(0))
    except Exception as exc:  # noqa: BLE001
        print("torch     : ERREUR", exc)

    # 1) Téléchargement/téléprésence des modèles essentiels (sans bloquer)
    try:
        from scripts.download_models import ensure_models

        statuses = ensure_models(download_xtts=True, download_extras=False)
        print("download statuses :", json.dumps(statuses, ensure_ascii=False))
    except Exception as exc:  # noqa: BLE001
        print("download EXCEPTION (ignorée) :", type(exc).__name__, exc)
        statuses = {}

    # 2) Ping handler (chargement très léger)
    import handler as h

    ping = h.handler({"input": {"mode": "ping"}})
    print("PING :", json.dumps(ping, ensure_ascii=False))

    # 3) TTS réelle si les fichiers xTTS sont présents
    models_present = ping.get("models_present", {})
    xtts_ready = all(
        bool(models_present.get(k))
        for k in ("xtts_config", "xtts_checkpoint", "xtts_vocab", "xtts_reference_audio")
    )
    if not xtts_ready:
        print("TTS : non testé (fichiers xTTS manquants malgré le téléchargement)")
        return 1

    t0 = time.time()
    res = h.handler(
        {"input": {"mode": "tts", "text": "Nanga def?", "language": "wol"}}
    )
    elapsed = round(time.time() - t0, 2)
    print("TTS status :", res.get("status"), "| mode:", res.get("mode"), "| wall:", elapsed, "s")
    if res.get("status") != "success":
        print("TTS ERREUR :", res.get("error"))
        return 1
    audio = base64.b64decode(res.get("audio_base64", ""))
    print("TTS stats  :", res.get("audio_stats"))
    print("TTS timings:", res.get("timings"))
    print("TTS engine :", res.get("engine"))
    print("TTS bytes  :", len(audio), "| WAV header:", audio[:4])
    out = Path("/tmp/dia_pod_smoke.wav")
    try:
        out.write_bytes(audio)
        print("Audio écrit :", out)
    except Exception as exc:  # noqa: BLE001
        print("Écriture audio ignorée :", exc)
    print("SMOKE TEST OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())

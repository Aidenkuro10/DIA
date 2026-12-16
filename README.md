# DIA

Assistante vocale wolof (ASR MMS-1B-ALL, cerveau DeepSeek ou règles locales, TTS xTTS-v2 Wolof).

## Déploiement RunPod Serverless

- Image GPU construite depuis le `Dockerfile` à la racine.
- Handler : `handler.py` (`runpod.serverless.start`), modes `tts`, `asr`, `voice`, `ping`.
- Les modèles sont montés dans `/runpod-volume/models` (jamais inclus dans l'image).
- Le fichier `.env` n'est jamais versionné ni copié dans l'image.

## Interface web locale (`ui_voice.py`)

Interface FastAPI avec deux onglets : enregistrement micro / envoi audio (mode `voice`)
et TTS rapide wolof (mode `tts`).

```bash
python ui_voice.py
# puis ouvrir http://<hôte>:7860 (UI_HOST / UI_PORT pour changer)
```

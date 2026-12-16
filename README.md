# DIA

Assistante vocale wolof (ASR MMS-1B-ALL, cerveau DeepSeek ou règles locales, TTS xTTS-v2 Wolof).

## Déploiement RunPod Serverless

- Image GPU construite depuis le `Dockerfile` à la racine.
- Handler : `handler.py` (`runpod.serverless.start`), modes `tts`, `asr`, `voice`, `ping`.
- Les modèles sont montés dans `/runpod-volume/models` (jamais inclus dans l'image).
- Le fichier `.env` n'est jamais versionné ni copié dans l'image.

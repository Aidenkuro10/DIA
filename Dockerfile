# Image GPU Linux pour RunPod Serverless — DIA (Wolof TTS xTTS + pipeline vocal)
# Les modèles lourds et .env ne sont PAS copiés dans l'image :
# - .env / .env.* sont dans .dockerignore et jamais copiés ;
# - les modèles sont montés via un volume RunPod (/runpod-volume/models) ou
#   téléchargés/montés selon les variables d'environnement MODEL_*.

FROM nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_XET=1 \
    TOKENIZERS_PARALLELISM=false \
    MODEL_DIR=/runpod-volume/models

# Dépendances système : Python, ffmpeg/libsndfile pour l'audio, compilateurs pour wheels
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-dev \
        build-essential \
        git \
        ffmpeg \
        libsndfile1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && ln -sf /usr/bin/python3 /usr/local/bin/python

WORKDIR /app

# On ne copie que le code nécessaire (jamais .env, models/, .venv/, outputs/)
COPY requirements-serverless.txt /app/requirements-serverless.txt
COPY backend/ /app/backend/
COPY scripts/ /app/scripts/
COPY handler.py /app/handler.py

# PyTorch CUDA (wheel cu126) puis dépendances applicatives
RUN python3 -m pip install --no-cache-dir --upgrade pip \
    && python3 -m pip install --no-cache-dir \
        torch torchaudio --index-url https://download.pytorch.org/whl/cu126 \
    && python3 -m pip install --no-cache-dir -r /app/requirements-serverless.txt

# SDK RunPod : point d'entrée du worker
CMD ["python3", "-u", "/app/handler.py"]

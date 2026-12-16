"""
Télécharge et met en cache les modèles Hugging Face nécessaires à DIA.

Objectifs :
- Ne jamais bloquer si HF_TOKEN est absent (les dépôts publics se téléchargent
  sans authentification).
- Ne jamais échouer globalement sur un dépôt gated/indisponible : on journalise
  l'avertissement et on continue avec les autres modèles.
- Ne télécharger que les fichiers strictement utiles (pas de doublons .bin).
- Pour xTTS Wolof, le poids réel n'est pas sur le Hub (dépôt gated) : on le
  récupère via l'ID Google Drive du checkpoint (gdown ou repli HTTP), puis on
  n'extrait que les 4 fichiers nécessaires.

Utilisation :
    python scripts/download_models.py
    python scripts/download_models.py --no-xtts
    python scripts/download_models.py --no-extras
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Iterable

# Racine du projet (dia-core/ ou /DIA sur le Pod)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)
except Exception:  # python-dotenv facultatif
    pass

# MODEL_DIR permet de pointer vers un volume RunPod (ex. /runpod-volume/models)
MODELS_DIR = Path(os.environ.get("MODEL_DIR", str(PROJECT_ROOT / "models"))).resolve()

# Langues Ouest-Africaines / opérationnelles pour MMS-1B-ALL
MMS_LANGS = ("wol", "ful", "dyo", "por", "fra", "eng", "bam", "ptu")

# Checkpoint xTTS Wolof (Google Drive). Surchargeable par variable d'env.
DEFAULT_XTTS_DRIVE_ID = "1jsGAMBo354uRhwVKNnuJpLtq2uJYcVHN"

# Fichiers strictement nécessaires au chargement de xTTS Wolof dans Dia.
# Clés = suffixe du chemin dans l'archive zip, valeurs = chemin relatif cible
# sous models/galsenai__xTTS-v2-wolof/galsenai-xtts-wo-checkpoints/.
XTTS_REQUIRED_FILES = {
    "Anta_GPT_XTTS_Wo/best_model_89250.pth": "Anta_GPT_XTTS_Wo/best_model_89250.pth",
    "Anta_GPT_XTTS_Wo/config.json": "Anta_GPT_XTTS_Wo/config.json",
    "XTTS_v2.0_original_model_files/vocab.json": "XTTS_v2.0_original_model_files/vocab.json",
    "anta_sample.wav": "anta_sample.wav",
}

# Modèles Hugging Face utiles (dépôts publics principalement).
MMS_ASR_ALLOW_PATTERNS = [
    "*.json",
    "*.txt",
    "*.md",
    ".gitattributes",
    "model.safetensors",
    *[f"adapter.{lang}.safetensors" for lang in MMS_LANGS],
    *[f"vocabs/{lang}.txt" for lang in MMS_LANGS],
]

MMS_TTS_REPOS = {
    "ful": "facebook/mms-tts-ful",
    "dyo": "facebook/mms-tts-dyo",
}

MMS_TTS_ALLOW_PATTERNS = [
    "config.json",
    "model.safetensors",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
]

CTC_ASR_ALLOW_PATTERNS = [
    "*.json",
    "*.txt",
    "*.md",
    ".gitattributes",
    "*.safetensors",
    "pytorch_model.bin",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocab.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer_config.json",
    "alphabet.txt",
]


def repo_local_dir(repo_id: str) -> Path:
    """Convertit 'org/name' en chemin local models/org__name."""
    return MODELS_DIR / repo_id.replace("/", "__")


def _has_hf_token() -> bool:
    return bool(os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN"))


def _log(msg: str) -> None:
    print(msg, flush=True)


def _parse_hf_error(exc: Exception) -> str:
    text = str(exc).replace("\n", " ")
    if "401" in text or "403" in text or "restricted" in text.lower() or "gated" in text.lower():
        return "accès restreint / dépôt gated (token HF avec accès requis) — ignoré"
    if "404" in text or "Repository Not Found" in text:
        return "dépôt introuvable (404) — ignoré"
    return f"{type(exc).__name__}: {text[:180]}"


def download_hf_model(
    repo_id: str,
    allow_patterns: list[str] | None = None,
    ignore_patterns: list[str] | None = None,
) -> bool:
    """Tente un snapshot_download sans jamais faire échouer le script global."""
    local_dir = repo_local_dir(repo_id)
    _log(f"[HF] {repo_id} -> {local_dir}")
    try:
        from huggingface_hub import snapshot_download
    except Exception as exc:  # noqa: BLE001
        _log(f"     ÉCHEC import huggingface_hub : {exc} — ignoré")
        return False

    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    if token is None:
        _log("     (aucun HF_TOKEN : tentative publique sans authentification)")

    kwargs: dict = {"repo_id": repo_id, "local_dir": str(local_dir)}
    if token:
        kwargs["token"] = token
    if allow_patterns:
        kwargs["allow_patterns"] = allow_patterns
    if ignore_patterns:
        kwargs["ignore_patterns"] = ignore_patterns

    try:
        snapshot_download(**kwargs)
        _log("     OK")
        return True
    except Exception as exc:  # noqa: BLE001
        _log(f"     ÉCHEC : {_parse_hf_error(exc)}")
        return False


def ensure_mms_asr_model(languages: Iterable[str] = MMS_LANGS) -> bool:
    """Vérifie/télécharge MMS-1B-ALL (public, sans token requis)."""
    target = repo_local_dir("facebook/mms-1b-all")
    weight = target / "model.safetensors"
    needed_adapters = [target / f"adapter.{lang}.safetensors" for lang in languages]
    if weight.exists() and all(p.exists() and p.stat().st_size > 0 for p in needed_adapters):
        _log(f"[MMS-1B-ALL] déjà présent : {target}")
        return True

    ok = download_hf_model(
        "facebook/mms-1b-all",
        allow_patterns=MMS_ASR_ALLOW_PATTERNS,
        ignore_patterns=["pytorch_model.bin", "adapter.*.bin"],
    )
    if ok:
        missing = [
            p.name
            for p in [weight, *needed_adapters]
            if not (p.exists() and p.stat().st_size > 0)
        ]
        if missing:
            _log(f"     ATTENTION fichiers MMS manquants après téléchargement : {', '.join(missing)}")
            return False
    return ok


def _ctc_ready(target: Path) -> bool:
    if not (target / "config.json").exists():
        return False
    if (target / "model.safetensors").exists() and (target / "model.safetensors").stat().st_size > 0:
        return True
    if (target / "pytorch_model.bin").exists() and (target / "pytorch_model.bin").stat().st_size > 0:
        return True
    if (target / "model.safetensors.index.json").exists():
        return True
    return any(target.glob("model-*.safetensors"))


def ensure_standalone_ctc_asr(repo_id: str) -> bool:
    """Télécharge un CTC autonome (wol 300M, pulaar OmniASR)."""
    target = repo_local_dir(repo_id)
    if _ctc_ready(target):
        _log(f"[{repo_id}] déjà présent : {target}")
        return True
    ok = download_hf_model(
        repo_id,
        allow_patterns=CTC_ASR_ALLOW_PATTERNS,
        ignore_patterns=["pytorch_model.bin"],
    )
    if ok and _ctc_ready(target):
        return True
    return download_hf_model(repo_id, allow_patterns=CTC_ASR_ALLOW_PATTERNS)


def ensure_wolof_300m_asr() -> bool:
    """ASR wolof spécialisé : sokho2/mms-300m-wolof."""
    return ensure_standalone_ctc_asr("sokho2/mms-300m-wolof")


def ensure_pulaar_asr() -> bool:
    """ASR pulaar : guizme/pulaar-asr-omniasr-ctc-1b."""
    return ensure_standalone_ctc_asr("guizme/pulaar-asr-omniasr-ctc-1b")


def _read_xtts_drive_id() -> str:
    env_id = os.environ.get("XTTS_CHECKPOINT_ID", "").strip()
    if env_id:
        return env_id
    # Si le fichier checkpoint-id.yml a été téléchargé depuis le Hub, on essaie
    # d'en extraire l'ID (format YAML simple : id: ou checkpoint_id:).
    yml = repo_local_dir("galsenai/xTTS-v2-wolof") / "checkpoint-id.yml"
    if yml.exists():
        try:
            content = yml.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"[A-Za-z0-9_-]{20,}", content)
            if m:
                return m.group(0)
        except Exception:  # noqa: BLE001
            pass
    return DEFAULT_XTTS_DRIVE_ID


def _download_drive_file_gdown(file_id: str, dest: Path) -> bool:
    try:
        import gdown  # type: ignore
    except Exception:  # noqa: BLE001
        return False
    try:
        _log(f"     Téléchargement Google Drive via gdown (id={file_id}) -> {dest}")
        out = gdown.download(id=file_id, output=str(dest), quiet=False, fuzzy=True)
        return bool(out and dest.exists() and dest.stat().st_size > 0)
    except Exception as exc:  # noqa: BLE001
        _log(f"     gdown a échoué : {type(exc).__name__}: {str(exc)[:160]}")
        return False


def _resolve_drive_download(file_id: str) -> tuple[str, dict[str, str] | None]:
    """Résout la page de confirmation Google Drive pour les gros fichiers."""
    import httpx

    url = f"https://drive.google.com/uc?id={file_id}&export=download&confirm=t"
    r = httpx.get(url, follow_redirects=True, timeout=30)
    ctype = r.headers.get("content-type", "").lower()
    if "text/html" not in ctype:
        return url, None

    action_match = re.search(r'<form[^>]+action="([^"]+)"', r.text)
    if not action_match:
        return url, None
    action = action_match.group(1).replace("&amp;", "&")
    params: dict[str, str] = {}
    for tag in re.findall(r"<input[^>]*>", r.text):
        name_m = re.search(r'name="([^"]+)"', tag)
        val_m = re.search(r'value="([^"]*)"', tag)
        if name_m and val_m:
            params[name_m.group(1)] = val_m.group(1).replace("&amp;", "&")
    return action, params


def _download_drive_file_http(file_id: str, dest: Path) -> bool:
    """Repli sans gdown : téléchargement HTTP streaming (httpx ou urllib)."""
    try:
        import httpx
    except Exception:  # noqa: BLE001
        httpx = None

    tmp = dest.with_suffix(dest.suffix + ".part")
    _log(f"     Téléchargement Google Drive via HTTP -> {dest}")
    try:
        if httpx is not None:
            url, params = _resolve_drive_download(file_id)
            timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
            with httpx.stream("GET", url, params=params, follow_redirects=True, timeout=timeout) as r:
                r.raise_for_status()
                ctype = r.headers.get("content-type", "")
                if "text/html" in ctype.lower():
                    _log("     Réponse HTML reçue au lieu de l'archive (confirmation Google Drive requise)")
                    return False
                total = int(r.headers.get("content-length", "0") or 0)
                done = 0
                last_pct = -1
                with open(tmp, "wb") as f:
                    for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                        if total > 0:
                            pct = int(done * 100 / total)
                            if pct >= last_pct + 5:
                                last_pct = pct
                                _log(f"     {pct}% ({done / (1024**3):.2f} / {total / (1024**3):.2f} Go)")
        else:
            import urllib.request

            url = f"https://drive.google.com/uc?id={file_id}&export=download&confirm=t"
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as f:
                shutil.copyfileobj(resp, f, length=1024 * 1024)
        if tmp.exists() and tmp.stat().st_size > 0:
            os.replace(tmp, dest)
            return True
        return False
    except Exception as exc:  # noqa: BLE001
        _log(f"     Téléchargement HTTP échoué : {type(exc).__name__}: {str(exc)[:160]}")
        try:
            tmp.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass
        return False


def _extract_xtts_files(zip_path: Path, extract_dir: Path) -> bool:
    """Extrait uniquement les fichiers xTTS strictement nécessaires."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            members = zf.namelist()
            found = 0
            for suffix, rel_dest in XTTS_REQUIRED_FILES.items():
                target = extract_dir / rel_dest
                match = next((m for m in members if m.replace("\\", "/").endswith(suffix)), None)
                if match is None:
                    _log(f"     ATTENTION : {suffix} absent de l'archive")
                    continue
                if target.exists() and target.stat().st_size > 0:
                    found += 1
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp_target = target.with_suffix(target.suffix + ".tmp")
                with zf.open(match) as src, open(tmp_target, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
                os.replace(tmp_target, target)
                found += 1
                _log(f"     extrait : {rel_dest}")
            return found == len(XTTS_REQUIRED_FILES)
    except Exception as exc:  # noqa: BLE001
        _log(f"     Extraction zip échouée : {type(exc).__name__}: {str(exc)[:180]}")
        return False


def ensure_xtts_model() -> bool:
    """Vérifie/télécharge le checkpoint xTTS Wolof sans dépendre du Hub gated."""
    model_root = repo_local_dir("galsenai/xTTS-v2-wolof")
    checkpoint_dir = model_root / "galsenai-xtts-wo-checkpoints"
    required_paths = [checkpoint_dir / rel for rel in XTTS_REQUIRED_FILES.values()]
    if all(p.exists() and p.stat().st_size > 0 for p in required_paths):
        _log(f"[xTTS Wolof] déjà présent : {checkpoint_dir}")
        return True

    _log(f"[xTTS Wolof] fichiers manquants -> préparation dans {checkpoint_dir}")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # 1) On tente la petite partie Hub (README/checkpoint-id.yml) sans bloquer
    #    si le dépôt est gated ou inaccessible.
    download_hf_model(
        "galsenai/xTTS-v2-wolof",
        allow_patterns=["*.yml", "*.md", "*.json", "*.txt"],
    )

    drive_id = _read_xtts_drive_id()
    zip_path = model_root / "galsenai-xtts-wo-checkpoints.zip"

    if not zip_path.exists() or zip_path.stat().st_size == 0:
        ok = _download_drive_file_gdown(drive_id, zip_path)
        if not ok:
            ok = _download_drive_file_http(drive_id, zip_path)
        if not ok:
            _log(
                "[xTTS Wolof] téléchargement impossible (Google Drive inaccessible). "
                "Les autres modèles restent utilisables ; le TTS wolof renverra une erreur claire."
            )
            return False
    else:
        _log(f"     Archive xTTS déjà présente : {zip_path}")

    ok_extract = _extract_xtts_files(zip_path, checkpoint_dir)
    if ok_extract:
        try:
            zip_path.unlink()
            _log("     Archive temporaire supprimée")
        except Exception:  # noqa: BLE001
            pass
    return ok_extract


def ensure_mms_tts_models() -> dict[str, bool]:
    """Télécharge les petits modèles MMS-TTS pulaar/diola (optionnels)."""
    results: dict[str, bool] = {}
    for lang, repo_id in MMS_TTS_REPOS.items():
        target = repo_local_dir(repo_id)
        if (target / "config.json").exists() and (target / "model.safetensors").exists():
            _log(f"[MMS-TTS {lang}] déjà présent : {target}")
            results[lang] = True
            continue
        results[lang] = download_hf_model(
            repo_id,
            allow_patterns=MMS_TTS_ALLOW_PATTERNS,
            ignore_patterns=["pytorch_model.bin"],
        )
    return results


def ensure_models(download_xtts: bool = True, download_extras: bool = True) -> dict[str, bool]:
    """Télécharge l'ensemble des modèles utiles sans bloquer sur les échecs."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    statuses: dict[str, bool] = {}
    _log(f"Répertoire modèles : {MODELS_DIR}")
    _log(f"HF auth            : {'oui' if _has_hf_token() else 'non (dépôts publics uniquement)'}")
    _log("")

    statuses["wolof_mms300"] = ensure_wolof_300m_asr()
    statuses["pulaar_omni"] = ensure_pulaar_asr()
    statuses["mms_asr"] = ensure_mms_asr_model()
    if download_xtts:
        statuses["xtts_wolof"] = ensure_xtts_model()
    if download_extras:
        for lang, ok in ensure_mms_tts_models().items():
            statuses[f"mms_tts_{lang}"] = ok

    _log("")
    _log("=" * 60)
    _log("Résumé :")
    for name, ok in statuses.items():
        _log(f"  {'✓' if ok else '✗'} {name}")
    return statuses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Téléchargement des modèles DIA")
    parser.add_argument("--no-xtts", action="store_true", help="Ne pas télécharger xTTS Wolof")
    parser.add_argument("--no-extras", action="store_true", help="Ne pas télécharger MMS-TTS ful/dyo")
    args = parser.parse_args(argv)

    statuses = ensure_models(
        download_xtts=not args.no_xtts,
        download_extras=not args.no_extras,
    )
    essential_ok = (
        statuses.get("mms_asr", False)
        or statuses.get("wolof_mms300", False)
        or statuses.get("xtts_wolof", False)
    )
    if not essential_ok:
        _log("\nAucun modèle essentiel disponible (réseau ou dépôts indisponibles).")
        return 1
    _log("\nTéléchargement terminé (les dépôts indisponibles ont été ignorés).")
    return 0


if __name__ == "__main__":
    sys.exit(main())

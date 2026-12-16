"""Synthèse vocale locale : xTTS-v2 Wolof (voix clonée), MMS-TTS pulaar / diola."""

from __future__ import annotations

import gc
import re
import threading
import time
import unicodedata
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from .config import SETTINGS

# xTTS gère ces codes langue (le fine-tuning wolof hérite des langues de base)
XTTS_LANG_MAP = {"wol": "wo", "fra": "fr", "eng": "en"}

_XTTS_WOLOF_PATCHED = False

# ---------------------------------------------------------------------------
# Préparation du texte wolof pour xTTS
# ---------------------------------------------------------------------------

_WOLOF_ONES = [
    "tus", "benn", "ñaar", "ñett", "ñeent", "juróom",
    "juróom-benn", "juróom-ñaar", "juróom-ñett", "juróom-ñeent",
]
_WOLOF_TENS = {
    2: "ñaar-fukk", 3: "ñett-fukk", 4: "ñeent-fukk", 5: "juróom-fukk",
    6: "juróom-benn-fukk", 7: "juróom-ñaar-fukk", 8: "juróom-ñett-fukk",
    9: "juróom-ñeent-fukk",
}


def _number_to_wolof(n: int) -> str | None:
    """Convertit un entier raisonnable en wolof (0..999 999)."""
    if n < 0 or n > 999_999:
        return None
    if n < 10:
        return _WOLOF_ONES[n]
    if n == 10:
        return "fukk"
    if n < 20:
        return "fukk ak " + _WOLOF_ONES[n - 10]
    if n < 100:
        tens, unit = divmod(n, 10)
        base = _WOLOF_TENS[tens]
        return base if unit == 0 else f"{base} ak {_WOLOF_ONES[unit]}"
    if n < 1000:
        hundreds, rem = divmod(n, 100)
        head = "téeméer" if hundreds == 1 else f"{_WOLOF_ONES[hundreds]} téeméer"
        if rem == 0:
            return head
        tail = _number_to_wolof(rem)
        return f"{head} ak {tail}" if tail else head
    thousands, rem = divmod(n, 1000)
    head = "junni" if thousands == 1 else f"{_number_to_wolof(thousands)} junni"
    if rem == 0:
        return head
    tail = _number_to_wolof(rem)
    return f"{head} ak {tail}" if tail else head


# Variantes orthographiques / phonétiques fréquentes -> orthographe canonique
# attendue par le fine-tuning wolof de xTTS (vocabulaire BPE entraîné).
_WOLOF_CANONICAL_FORMS: list[tuple[str, str]] = [
    (r"\bj[eë]r[eë]\s+j[eë]f\b", "jërëjëf"),
    (r"\bj[eë]r[eë]j[eë]f\b", "jërëjëf"),
    (r"\bj[eë]r[eë]jef\b", "jërëjëf"),
    (r"\bjerejef\b", "jërëjëf"),
    (r"\bjerjef\b", "jërëjëf"),
    (r"\bnanga\s*def\b", "nanga def"),
    (r"\bnaka\s*nga\s*def\b", "naka nga def"),
    (r"\bnaka\s*mu\s*def\b", "naka mu def"),
    (r"\bmaa\s*ngi\b", "maa ngi"),
    (r"\bmaangi\b", "maa ngi"),
    (r"\blan\s*nga\b", "lan nga"),
    (r"\blannga\b", "lan nga"),
    (r"\bsalam\s+aleekum\b", "salaam aleekum"),
    (r"\bassalam\s+aleekum\b", "salaam aleekum"),
]

# Graphie de prononciation pour xTTS : le « j » wolof se prononce /dʒ/.
# Le token BPE unique « jërëjëf » est mal articulé par le checkpoint ; la graphie
# « djërëdjëf » guide mieux le modèle (validé par boucle TTS -> ASR MMS).
_WOLOF_TTS_PRONUNCIATION: list[tuple[str, str]] = [
    (r"\bjërëjëf\b", "djërëdjëf"),
]


def prepare_tts_text(text: str, language: str = "wol") -> str:
    """Nettoie et normalise le texte avant envoi à xTTS.

    - normalisation Unicode NFC, apostrophes/tirets/espaces insécables ;
    - suppression des symboles parasites (markdown, emojis) sans toucher aux
      caractères wolof (ë, à, ñ, ŋ, ó...) ;
    - remplacement des variantes orthographiques par la forme canonique
      (notamment « jërëjëf ») ;
    - expansion des nombres en mots wolof ;
    - ponctuation propre et point final pour aider l'articulation.
    """
    t = unicodedata.normalize("NFC", text or "")
    t = (
        t.replace("\u00a0", " ")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u02bc", "'")
        .replace("`", "'")
        .replace("—", " - ")
        .replace("–", " - ")
        .replace("…", "...")
    )
    # Symboles décoratifs / markdown / emojis -> espace
    cleaned_chars = []
    for ch in t:
        if ch.isalnum() or ch in " .,!?;:'-":
            cleaned_chars.append(ch)
        else:
            cleaned_chars.append(" ")
    t = "".join(cleaned_chars)

    # Apostrophes et ponctuation : espacements propres
    t = re.sub(r"\s*'\s*", "'", t)
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([,.;:!?])(?=[^\s\d])", r"\1 ", t)
    t = re.sub(r"\s+", " ", t).strip()

    if language == "wol":
        for pattern, repl in _WOLOF_CANONICAL_FORMS:
            t = re.sub(pattern, repl, t, flags=re.IGNORECASE)
        for pattern, repl in _WOLOF_TTS_PRONUNCIATION:
            t = re.sub(pattern, repl, t, flags=re.IGNORECASE)

        def _num_repl(match: re.Match[str]) -> str:
            words = _number_to_wolof(int(match.group(0)))
            return words if words else match.group(0)

        t = re.sub(r"\b\d{1,6}\b", _num_repl, t)

    t = re.sub(r"\s+", " ", t).strip()
    if t and t[-1] not in ".!?":
        t += "."
    return t


def split_tts_chunks(text: str, max_chars: int = 180) -> list[str]:
    """Découpe le texte en segments courts (phrases puis propositions).

    Des segments courts améliorent l'articulation et évitent les troncatures
    du conditionnement xTTS, tout en gardant la ponctuation naturelle.
    """
    max_chars = max(40, int(max_chars))
    text = (text or "").strip()
    if not text:
        return []
    # Réponse courte : on laisse xTTS gérer la prosodie d'un seul tenant.
    if len(text) <= max_chars:
        return [text]

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    chunks: list[str] = []
    cur = ""
    for sent in sentences:
        if len(sent) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            clauses = [c.strip() for c in re.split(r"(?<=[,;:])\s+", sent) if c.strip()]
            for clause in clauses:
                if len(clause) > max_chars:
                    if cur:
                        chunks.append(cur)
                        cur = ""
                    line = ""
                    for word in clause.split():
                        if line and len(line) + 1 + len(word) > max_chars:
                            chunks.append(line)
                            line = word
                        else:
                            line = f"{line} {word}".strip()
                    if line:
                        if cur and len(cur) + 1 + len(line) <= max_chars:
                            cur = f"{cur} {line}".strip()
                        else:
                            chunks.append(line)
                elif cur and len(cur) + 1 + len(clause) > max_chars:
                    chunks.append(cur)
                    cur = clause
                else:
                    cur = f"{cur} {clause}".strip()
        elif cur and len(cur) + 1 + len(sent) > max_chars:
            chunks.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        chunks.append(cur)
    return chunks or [text]


def _trim_silence_wav(wav: np.ndarray, sr: int, threshold_ratio: float = 0.02, margin_s: float = 0.05) -> np.ndarray:
    """Rogne les silences trop marqués au début/à la fin d'un segment audio."""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    frame = max(1, int(0.02 * sr))
    n_frames = max(1, arr.size // frame)
    frames = arr[: n_frames * frame].reshape(n_frames, frame)
    energies = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_e = float(np.max(energies)) if energies.size else 0.0
    if peak_e <= 1e-5:
        return arr
    voiced = np.where(energies > max(peak_e * threshold_ratio, 1e-4))[0]
    if voiced.size == 0:
        return arr
    margin = int(margin_s * sr)
    start = max(0, int(voiced[0]) * frame - int(0.04 * sr))
    end = min(arr.size, int(voiced[-1] + 1) * frame + margin)
    return arr[start:end]


def _finalize_wav(wav: np.ndarray, sr: int) -> np.ndarray:
    """Supprime la composante continue, lisse les bords et normalise le niveau."""
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return arr
    arr = arr - float(np.mean(arr))
    fade = min(int(0.008 * sr), arr.size // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        arr[:fade] *= ramp
        arr[-fade:] *= ramp[::-1]
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 1e-5:
        arr = arr * (0.92 / peak)
    return np.clip(arr, -0.99, 0.99).astype(np.float32)


def _patch_xtts_tokenizer_for_wolof() -> None:
    """Correctifs de compatibilité locaux pour faire tourner xTTS Wolof.

    1. Le fork `coqui-tts` installé ne déclare pas le code langue `wo` alors que
       le vocabulaire du checkpoint et le modèle connaissent `[wo]`. On ajoute
       la limite de caractères et le nettoyage de texte pour `wo`.
    2. `transformers` 5.x remplace `past_key_values` par l'API `cache`
       (DynamicCache), alors que `GPT2InferenceModel` de coqui-tts utilise
       encore l'ancienne interface. On adapte sa passe forward à l'API `cache`.
    """
    global _XTTS_WOLOF_PATCHED
    if _XTTS_WOLOF_PATCHED:
        return

    from TTS.tts.layers.xtts.tokenizer import VoiceBpeTokenizer
    from TTS.tts.utils.text.cleaners import multilingual_cleaners

    if not getattr(VoiceBpeTokenizer, "_wolof_patched", False):
        original_init = VoiceBpeTokenizer.__init__
        original_preprocess = VoiceBpeTokenizer.preprocess_text

        def __init__(self, *args, **kwargs):
            original_init(self, *args, **kwargs)
            self.char_limits.setdefault("wo", 250)

        def preprocess_text(self, txt, lang):
            if lang == "wo":
                return multilingual_cleaners(txt, lang)
            return original_preprocess(self, txt, lang)

        VoiceBpeTokenizer.__init__ = __init__
        VoiceBpeTokenizer.preprocess_text = preprocess_text
        VoiceBpeTokenizer._wolof_patched = True

    from TTS.tts.layers.xtts import gpt_inference as gi

    if not getattr(gi.GPT2InferenceModel, "_cache_api_patched", False):
        from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions

        def forward(
            self,
            input_ids=None,
            past_key_values=None,
            attention_mask=None,
            token_type_ids=None,
            position_ids=None,
            head_mask=None,
            inputs_embeds=None,
            encoder_hidden_states=None,
            encoder_attention_mask=None,
            labels=None,
            use_cache=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
            cache=None,
            **kwargs,
        ):
            assert self.cached_prefix_emb is not None
            assert inputs_embeds is None
            assert labels is None
            return_dict = return_dict if return_dict is not None else self.config.use_return_dict

            cache_obj = cache if cache is not None else past_key_values
            prefix_len = self.cached_prefix_emb.shape[1]
            if input_ids.shape[1] != 1:
                gen_inputs = input_ids[:, prefix_len:]
                gen_emb = self.embeddings(gen_inputs)
                gen_emb = gen_emb + self.pos_embedding(gen_emb)
                if self.cached_prefix_emb.shape[0] != gen_emb.shape[0]:
                    prefix_emb = self.cached_prefix_emb.repeat_interleave(
                        gen_emb.shape[0] // self.cached_prefix_emb.shape[0], 0
                    )
                else:
                    prefix_emb = self.cached_prefix_emb.to(gen_emb.dtype)
                emb = torch.cat([prefix_emb, gen_emb], dim=1)
            else:
                emb = self.embeddings(input_ids)
                # transformers >= 5.18 ne transmet plus attention_mask s'il est tout à 1
                emb = emb + self.pos_embedding.get_fixed_embedding(
                    cache_obj.get_seq_length() - prefix_len, input_ids.device
                )

            transformer_outputs = self.transformer(
                inputs_embeds=emb,
                cache=cache_obj,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                position_ids=position_ids,
                use_cache=use_cache,
                output_attentions=output_attentions,
                output_hidden_states=output_hidden_states,
                return_dict=True,
            )
            hidden_states = transformer_outputs.last_hidden_state
            lm_logits = self.lm_head(hidden_states)
            return CausalLMOutputWithCrossAttentions(
                loss=None,
                logits=lm_logits,
                cache=getattr(transformer_outputs, "cache", None),
                hidden_states=getattr(transformer_outputs, "hidden_states", None),
                attentions=getattr(transformer_outputs, "attentions", None),
                cross_attentions=getattr(transformer_outputs, "cross_attentions", None),
            )

        gi.GPT2InferenceModel.forward = forward
        gi.GPT2InferenceModel._cache_api_patched = True

    _XTTS_WOLOF_PATCHED = True


class XttsWolofTts:
    """Voix naturelle wolof (checkpoint GalsenAI xTTS-v2 fine-tuné)."""

    engine_name = "xTTS-v2 Wolof (galsenai/xTTS-v2-wolof, checkpoint best_model_89250)"

    def __init__(self, model_root: Path | None = None, reference_audio: Path | None = None) -> None:
        self.model_root = model_root or SETTINGS.model_tts_xtts_wo
        self.checkpoint_dir = self.model_root / "galsenai-xtts-wo-checkpoints"
        self.config_path = self.checkpoint_dir / "Anta_GPT_XTTS_Wo" / "config.json"
        self.checkpoint_path = self.checkpoint_dir / "Anta_GPT_XTTS_Wo" / "best_model_89250.pth"
        self.vocab_path = self.checkpoint_dir / "XTTS_v2.0_original_model_files" / "vocab.json"
        self.reference_audio = reference_audio or (self.checkpoint_dir / "anta_sample.wav")
        self.model = None
        self.sampling_rate = 24000
        self._gpt_cond_latent = None
        self._speaker_embedding = None
        self._reference_tensor = None
        self._reference_stats: dict[str, float] = {}
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> float:
        t0 = time.time()
        for p in (self.config_path, self.checkpoint_path, self.vocab_path, self.reference_audio):
            if not p.exists():
                raise FileNotFoundError(f"Fichier xTTS manquant : {p}")

        from TTS.tts.configs.xtts_config import XttsConfig
        import TTS.tts.models.xtts as xtts_mod
        from TTS.tts.models.xtts import Xtts

        _patch_xtts_tokenizer_for_wolof()

        cfg = XttsConfig()
        cfg.load_json(str(self.config_path))
        model = Xtts(cfg)

        # Le checkpoint d'origine est un checkpoint d'entraînement de 5,4 Go qui contient
        # aussi l'état de l'optimiseur (~3,5 Go inutiles à l'inférence). Sur cette machine
        # (7,8 Go de RAM), le charger en entier provoque un OOM. On mappe donc le fichier
        # en mémoire et on ne charge que les poids du modèle (~2,1 Go).
        original_loader = xtts_mod.load_fsspec

        def _weights_only_mmap(path, map_location=None, **kwargs):
            ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
            if isinstance(ck, dict) and "model" in ck:
                return {"model": ck["model"]}
            return {"model": ck}

        xtts_mod.load_fsspec = _weights_only_mmap
        try:
            model.load_checkpoint(
                cfg,
                checkpoint_path=str(self.checkpoint_path),
                vocab_path=str(self.vocab_path),
                use_deepspeed=False,
            )
        finally:
            xtts_mod.load_fsspec = original_loader
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(self.device)
        model.eval()
        self.model = model
        self.sampling_rate = int(getattr(cfg.audio, "output_sample_rate", 24000))
        return time.time() - t0

    def _build_reference_tensor(self, target_sr: int = 22050) -> torch.Tensor:
        """Charge, rogne et normalise l'audio de référence (speaker_wav).

        La référence d'origine (anta_sample.wav, 44,1 kHz) contient ~1,4 s de
        silence et un niveau faible ; on la nettoie pour obtenir des latents
        de locuteur plus stables et moins d'accent parasite.
        """
        import soundfile as sf
        import librosa

        data, sr = sf.read(str(self.reference_audio), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        data = np.asarray(data, dtype=np.float32).reshape(-1)
        if data.size == 0:
            raise RuntimeError("Audio de référence xTTS vide.")
        if sr != target_sr:
            data = librosa.resample(data, orig_sr=sr, target_sr=target_sr).astype(np.float32)
        data = data - float(np.mean(data))

        # Rogner les silences début/fin (seuil relatif à l'énergie de trame).
        trim_db = max(5.0, float(SETTINGS.xtts_reference_trim_db))
        try:
            data = librosa.effects.trim(data, top_db=trim_db)[0].astype(np.float32)
        except Exception:  # noqa: BLE001
            data = _trim_silence_wav(data, target_sr)

        # Normalisation douce du niveau de la référence.
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        if peak > 1e-5:
            data = data * (0.85 / peak)

        # Petite marge de silence pour stabiliser le début de la condition.
        margin = np.zeros(int(0.08 * target_sr), dtype=np.float32)
        data = np.concatenate([margin, data.astype(np.float32), margin])
        self._reference_stats = {
            "duration_s": round(float(data.size / target_sr), 2),
            "peak": round(float(np.max(np.abs(data))), 3),
        }
        tensor = torch.from_numpy(np.asarray(data, dtype=np.float32)).unsqueeze(0)
        return torch.clamp(tensor, -1.0, 1.0)

    def _ensure_latents(self) -> float:
        if self._gpt_cond_latent is not None and self._speaker_embedding is not None:
            return 0.0
        t0 = time.time()

        # torchaudio.load passe par torchcodec dont une DLL ne se charge pas ici.
        # On remplace temporairement le chargeur audio de xTTS par soundfile+librosa
        # en lui fournissant directement la référence prétraitée.
        import TTS.tts.models.xtts as xtts_mod

        reference = self._build_reference_tensor(target_sr=22050)

        def _load_audio_sf(audiopath, sampling_rate):
            return reference

        original_load_audio = xtts_mod.load_audio
        xtts_mod.load_audio = _load_audio_sf
        try:
            cond_len = max(3, int(SETTINGS.xtts_gpt_cond_len))
            gpt_cond_latent, speaker_embedding = self.model.get_conditioning_latents(
                audio_path=[str(self.reference_audio)],
                gpt_cond_len=cond_len,
                gpt_cond_chunk_len=cond_len,
                max_ref_length=int(getattr(self.model.config, "max_ref_len", 30) or 30),
                sound_norm_refs=True,
                librosa_trim_db=None,
            )
        finally:
            xtts_mod.load_audio = original_load_audio
        self._gpt_cond_latent = gpt_cond_latent
        self._speaker_embedding = speaker_embedding
        self._reference_tensor = reference.cpu()
        return time.time() - t0

    def synthesize(
        self,
        text: str,
        language: str = "wol",
        speed: float | None = None,
        temperature: float | None = None,
        top_k: int | None = None,
        top_p: float | None = None,
        repetition_penalty: float | None = None,
        do_sample: bool | None = None,
        split_sentences: bool = True,
    ) -> Tuple[np.ndarray, int, float]:
        if self.model is None:
            raise RuntimeError("Le modèle xTTS n'est pas chargé.")
        if language not in XTTS_LANG_MAP:
            raise ValueError(f"Langue xTTS non gérée : {language}")

        prepared = prepare_tts_text(text, language=language)
        if not prepared:
            raise ValueError("Texte vide après normalisation.")

        speed = float(SETTINGS.xtts_speed if speed is None else speed)
        speed = max(0.5, min(1.6, speed))
        temperature = float(SETTINGS.xtts_temperature if temperature is None else temperature)
        top_k = int(SETTINGS.xtts_top_k if top_k is None else top_k)
        top_p = float(SETTINGS.xtts_top_p if top_p is None else top_p)
        repetition_penalty = float(
            SETTINGS.xtts_repetition_penalty if repetition_penalty is None else repetition_penalty
        )
        do_sample = bool(SETTINGS.xtts_do_sample if do_sample is None else do_sample)

        if split_sentences:
            chunks = split_tts_chunks(prepared, max_chars=SETTINGS.xtts_max_chunk_chars)
        else:
            chunks = [prepared]

        self._ensure_latents()
        t0 = time.time()
        pieces: list[np.ndarray] = []
        sr = self.sampling_rate
        for chunk in chunks:
            result = self.model.inference(
                text=chunk.lower().strip(),
                gpt_cond_latent=self._gpt_cond_latent,
                speaker_embedding=self._speaker_embedding,
                temperature=temperature,
                length_penalty=1.0,
                repetition_penalty=repetition_penalty,
                top_k=top_k,
                top_p=top_p,
                do_sample=do_sample,
                num_beams=1,
                speed=speed,
                language=XTTS_LANG_MAP[language],
                enable_text_splitting=False,
            )
            piece = np.asarray(result["wav"], dtype=np.float32).reshape(-1)
            if piece.size:
                pieces.append(_trim_silence_wav(piece, sr))

        if not pieces:
            raise RuntimeError("xTTS n'a produit aucun audio.")

        if len(pieces) > 1:
            pause = np.zeros(int(0.14 * sr), dtype=np.float32)
            merged: list[np.ndarray] = []
            for idx, piece in enumerate(pieces):
                if idx:
                    merged.append(pause)
                merged.append(piece)
            wav = np.concatenate(merged)
        else:
            wav = pieces[0]

        wav = _finalize_wav(wav, sr)
        return wav, sr, time.time() - t0

    def unload(self) -> None:
        self.model = None
        self._gpt_cond_latent = None
        self._speaker_embedding = None
        self._reference_tensor = None
        self._reference_stats = {}
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# Une seule instance xTTS partagée (handler TTS + VoiceLoop). Ne pas décharger
# entre les tours : l'ASR est retiré de la VRAM avant la synthèse.
_SHARED_XTTS: XttsWolofTts | None = None
_SHARED_XTTS_LOCK = threading.Lock()
_SHARED_XTTS_LOAD_S: float = 0.0
XTTS_INFER_LOCK = threading.Lock()


def shared_xtts_is_loaded() -> bool:
    return _SHARED_XTTS is not None and _SHARED_XTTS.model is not None


def shared_xtts_load_seconds() -> float:
    return float(_SHARED_XTTS_LOAD_S)


def get_shared_xtts() -> XttsWolofTts:
    """Charge xTTS une seule fois par processus et le réutilise."""
    global _SHARED_XTTS, _SHARED_XTTS_LOAD_S
    with _SHARED_XTTS_LOCK:
        if _SHARED_XTTS is not None and _SHARED_XTTS.model is not None:
            return _SHARED_XTTS
        tts = XttsWolofTts()
        load_s = tts.load()
        _SHARED_XTTS = tts
        _SHARED_XTTS_LOAD_S = load_s
        print(
            f"[tts] xTTS partagé chargé en {load_s:.1f}s "
            f"sur {getattr(tts, 'device', 'cpu')} (instance unique handler + VoiceLoop)",
            flush=True,
        )
        return tts


class MmsTts:
    """MMS-TTS (VITS) pour langues locales : pulaar (ful), diola (dyo)."""

    def __init__(self, model_dir: Path, language: str) -> None:
        self.model_dir = model_dir
        self.language = language
        self.tokenizer = None
        self.model = None
        self.sampling_rate = 16000
        self.engine_name = f"MMS-TTS {language} ({model_dir.name})"

    def load(self) -> float:
        t0 = time.time()
        from transformers import AutoTokenizer, VitsModel

        if not (self.model_dir / "config.json").exists():
            raise FileNotFoundError(f"Modèle MMS-TTS introuvable : {self.model_dir}")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), local_files_only=True)
        self.model = VitsModel.from_pretrained(
            str(self.model_dir), local_files_only=True, low_cpu_mem_usage=True
        )
        self.model.eval()
        self.sampling_rate = int(getattr(self.model.config, "sampling_rate", 16000))
        return time.time() - t0

    def synthesize(self, text: str) -> Tuple[np.ndarray, int, float]:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Le modèle MMS-TTS n'est pas chargé.")
        t0 = time.time()
        inputs = self.tokenizer(text, return_tensors="pt")
        with torch.no_grad():
            waveform = self.model(**inputs).waveform
        wav = waveform.squeeze().cpu().numpy().astype(np.float32)
        return wav, self.sampling_rate, time.time() - t0

    def unload(self) -> None:
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

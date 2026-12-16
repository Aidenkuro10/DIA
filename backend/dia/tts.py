"""Synthèse vocale locale : xTTS-v2 Wolof (voix clonée), MMS-TTS pulaar / diola."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from .config import SETTINGS

# xTTS gère ces codes langue (le fine-tuning wolof hérite des langues de base)
XTTS_LANG_MAP = {"wol": "wo", "fra": "fr", "eng": "en"}

_XTTS_WOLOF_PATCHED = False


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

    def _ensure_latents(self) -> float:
        if self._gpt_cond_latent is not None and self._speaker_embedding is not None:
            return 0.0
        t0 = time.time()

        # torchaudio.load passe par torchcodec dont une DLL ne se charge pas ici.
        # On remplace temporairement le chargeur audio de xTTS par soundfile+librosa.
        import soundfile as sf
        import TTS.tts.models.xtts as xtts_mod

        def _load_audio_sf(audiopath, sampling_rate):
            data, sr = sf.read(str(audiopath), dtype="float32", always_2d=False)
            if data.ndim > 1:
                data = data.mean(axis=1)
            if sr != sampling_rate:
                import librosa

                data = librosa.resample(data, orig_sr=sr, target_sr=sampling_rate)
            tensor = torch.from_numpy(np.asarray(data, dtype=np.float32)).unsqueeze(0)
            return torch.clamp(tensor, -1.0, 1.0)

        original_load_audio = xtts_mod.load_audio
        xtts_mod.load_audio = _load_audio_sf
        try:
            gpt_cond_latent, speaker_embedding = self.model.get_conditioning_latents(
                audio_path=[str(self.reference_audio)],
                gpt_cond_len=self.model.config.gpt_cond_len,
                max_ref_length=self.model.config.max_ref_len,
                sound_norm_refs=self.model.config.sound_norm_refs,
            )
        finally:
            xtts_mod.load_audio = original_load_audio
        self._gpt_cond_latent = gpt_cond_latent
        self._speaker_embedding = speaker_embedding
        return time.time() - t0

    def synthesize(
        self,
        text: str,
        language: str = "wol",
        speed: float = 1.06,
        split_sentences: bool = True,
    ) -> Tuple[np.ndarray, int, float]:
        if self.model is None:
            raise RuntimeError("Le modèle xTTS n'est pas chargé.")
        if language not in XTTS_LANG_MAP:
            raise ValueError(f"Langue xTTS non gérée : {language}")

        self._ensure_latents()
        t0 = time.time()
        result = self.model.inference(
            text=text.lower().strip(),
            gpt_cond_latent=self._gpt_cond_latent,
            speaker_embedding=self._speaker_embedding,
            do_sample=False,
            speed=speed,
            language=XTTS_LANG_MAP[language],
            enable_text_splitting=split_sentences,
        )
        wav = np.asarray(result["wav"], dtype=np.float32).reshape(-1)
        return wav, self.sampling_rate, time.time() - t0

    def unload(self) -> None:
        self.model = None
        self._gpt_cond_latent = None
        self._speaker_embedding = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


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

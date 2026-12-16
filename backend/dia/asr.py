"""Reconnaissance vocale locale : routeur ASR (un modèle en VRAM à la fois)."""

from __future__ import annotations

import gc
import re
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np
import torch

from .audio import prepare_asr_audio, split_on_silence
from .config import SETTINGS

# Mots fréquents pour scorer une hypothèse wol / fra (choix d'adaptateur).
_WOLOF_HINTS = {
    "lan", "mooy", "moo", "nanga", "def", "naka", "nakamu", "waaw", "wao",
    "salaam", "aleekum", "mangi", "maa", "ngi", "yaw", "kan", "senegal",
    "senegaal", "dakar", "ceeb", "jën", "jen", "tog", "naam", "ñaam", "fukk",
    "benn", "ñaar", "jërëjëf", "jerejef", "dia", "wolof", "rekk", "loolu",
    "xam", "laaj", "wax", "dimbali",
}
_FRENCH_HINTS = {
    "quel", "quelle", "est", "le", "la", "les", "un", "une", "des", "du",
    "plat", "plus", "celebre", "célèbre", "senegal", "sénégal", "combien",
    "jours", "jour", "semaine", "capitale", "monnaie", "comment", "ca", "va",
    "president", "président", "qui", "quoi", "pourquoi", "dans", "une",
}

# Collages CTC fréquents → segmentation plus lisible pour le LLM.
_GLUED_WORD_FIXES: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\blanmoey\b", re.I), "lan mooy"),
    (re.compile(r"\blanmooy\b", re.I), "lan mooy"),
    (re.compile(r"\blanmoytog\b", re.I), "lan mooy tog"),
    (re.compile(r"\blanmooytog\b", re.I), "lan mooy tog"),
    (re.compile(r"\blanmoy\b", re.I), "lan mooy"),
    (re.compile(r"\blanla\b", re.I), "lan la"),
    (re.compile(r"\bnangadef\b", re.I), "nanga def"),
    (re.compile(r"\bnakamu\b", re.I), "naka mu"),
    (re.compile(r"\bnakangadef\b", re.I), "naka nga def"),
    (re.compile(r"\bmaangi\b", re.I), "maa ngi"),
    (re.compile(r"\bkannga\b", re.I), "kan nga"),
    (re.compile(r"\bbigene\b", re.I), "bu gën"),
    (re.compile(r"\bbugana\b", re.I), "bu gën a"),
    (re.compile(r"\bbugen\b", re.I), "bu gën"),
]


def normalize_asr_text(text: str) -> str:
    """Nettoie une hypothèse CTC : répétitions, collages, espaces."""
    t = unicodedata.normalize("NFC", text or "")
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    t = re.sub(r"\s+", " ", t).strip()
    for pat, repl in _GLUED_WORD_FIXES:
        t = pat.sub(repl, t)
    return re.sub(r"\s+", " ", t).strip()


def _lexicon_hit_ratio(text: str, language: str) -> float:
    tokens = re.findall(r"[a-zàâäéèêëïîôùûüçñŋëó]{2,}", (text or "").lower())
    if not tokens:
        return 0.0
    vocab = _FRENCH_HINTS if language == "fra" else _WOLOF_HINTS
    hits = 0
    for tok in tokens:
        if tok in vocab or any(len(v) >= 4 and v in tok for v in vocab):
            hits += 1
    return hits / len(tokens)


def _log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - np.max(x, axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True) + 1e-12)


def _frame_confidence(log_probs: np.ndarray, blank_id: int) -> tuple[float, float]:
    """Confiance hors-blancs CTC (les blancs sont trop « faciles » et faussent la moyenne)."""
    if log_probs.size == 0:
        return 0.0, 0.0
    max_ids = log_probs.argmax(axis=1)
    max_p = np.exp(log_probs.max(axis=1))
    non_blank = max_ids != int(blank_id)
    if not np.any(non_blank):
        return 0.0, 0.0
    conf = float(max_p[non_blank].mean())
    clarity = float((max_p[non_blank] >= 0.55).mean())
    return conf, clarity


def estimate_asr_noise(
    text: str,
    confidence: float | None,
    clarity: float | None,
) -> bool:
    """Heuristique : transcription trop tordue pour une réponse factuelle sûre."""
    tokens = [t for t in (text or "").split() if t]
    if not tokens:
        return True
    if confidence is not None and confidence < 0.50:
        return True
    if clarity is not None and clarity < 0.45:
        return True
    long_glued = sum(1 for t in tokens if len(t) >= 10 and " " not in t)
    wol_hits = _lexicon_hit_ratio(text, "wol")
    fra_hits = _lexicon_hit_ratio(text, "fra")
    best_hits = max(wol_hits, fra_hits)
    if best_hits <= 0.15 and len(tokens) >= 4:
        return True
    if long_glued >= 2 and best_hits < 0.35:
        return True
    return False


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

    engine_name = "facebook/mms-1b-all"
    uses_adapters = True

    def __init__(self, model_dir: Path | None = None, beam_width: int = 6) -> None:
        self.model_dir = model_dir or SETTINGS.model_asr_mms
        self.processor = None
        self.model = None
        self.language: str | None = None
        self.beam_width = max(1, int(beam_width))
        # Dernières métadonnées de transcription (utiles pour le diagnostic/UI)
        self.last_confidence: float | None = None
        self.last_clarity: float | None = None
        self.last_noisy: bool = False
        self.last_raw_text: str = ""
        self.last_alt_transcript: str | None = None
        self.last_alt_language: str | None = None
        self.last_decode_language: str | None = None
        self.last_segments: int = 0
        self.last_raw_duration_s: float = 0.0
        self.last_trimmed_duration_s: float = 0.0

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

    def _decode_ids(self, ids: list[int]) -> str:
        if not ids:
            return ""
        try:
            return self.processor.tokenizer.decode(list(ids), skip_special_tokens=True).strip()
        except Exception:  # noqa: BLE001
            return self.processor.tokenizer.decode(list(ids)).strip()

    @staticmethod
    def _ctc_prefix_beam_search(
        log_probs: np.ndarray,
        blank_id: int,
        beam_width: int = 6,
        top_k: int = 8,
    ) -> tuple[list[int], float]:
        """Recherche par faisceau CTC (sans modèle de langue externe).

        Améliore le décodage glouton sur les mots wolof allongés/ambigus, sans
        dépendance supplémentaire. Retourne (meilleurs ids, confiance moyenne).
        """
        neg_inf = -1e30
        # prefix -> (log_p_blank, log_p_non_blank)
        beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, neg_inf)}
        t_steps, vocab = log_probs.shape
        if vocab == 0 or t_steps == 0:
            return [], 0.0

        # Top-k par trame, accélère fortement le faisceau.
        k = min(top_k, vocab)
        for t in range(t_steps):
            frame = log_probs[t]
            top_idx = np.argpartition(frame, -k)[-k:]
            top_idx = top_idx[np.argsort(frame[top_idx])[::-1]]
            top = [(int(i), float(frame[i])) for i in top_idx]

            new_beam: dict[tuple[int, ...], list[float]] = {}
            for prefix, (pb, pnb) in beam.items():
                total = float(np.logaddexp(pb, pnb))
                for tok, lp in top:
                    if tok == blank_id:
                        cur = new_beam.get(prefix)
                        if cur is None:
                            new_beam[prefix] = [float(np.logaddexp(pb + lp, pnb + lp)), neg_inf]
                        else:
                            cur[0] = float(np.logaddexp(cur[0], float(np.logaddexp(pb + lp, pnb + lp))))
                        continue
                    if prefix and prefix[-1] == tok:
                        # Même lettre que la précédente : sans blank reste identique,
                        # après blank on l'allonge d'une occurrence.
                        cur = new_beam.get(prefix)
                        if cur is None:
                            new_beam[prefix] = [pb + lp, pnb + lp]
                        else:
                            cur[0] = float(np.logaddexp(cur[0], pb + lp))
                            cur[1] = float(np.logaddexp(cur[1], pnb + lp))
                        extended = prefix + (tok,)
                        cur_ext = new_beam.get(extended)
                        val = pb + lp
                        if cur_ext is None:
                            new_beam[extended] = [neg_inf, val]
                        else:
                            cur_ext[1] = float(np.logaddexp(cur_ext[1], val))
                    else:
                        extended = prefix + (tok,)
                        val = total + lp
                        cur_ext = new_beam.get(extended)
                        if cur_ext is None:
                            new_beam[extended] = [neg_inf, val]
                        else:
                            cur_ext[1] = float(np.logaddexp(cur_ext[1], val))

            ranked = sorted(
                new_beam.items(),
                key=lambda kv: float(np.logaddexp(kv[1][0], kv[1][1])),
                reverse=True,
            )[: max(1, beam_width)]
            beam = {p: (v[0], v[1]) for p, v in ranked}
            if not beam:
                break

        best_prefix = max(
            beam.items(), key=lambda kv: float(np.logaddexp(kv[1][0], kv[1][1]))
        )[0]
        conf, _clarity = _frame_confidence(log_probs, blank_id)
        return list(best_prefix), conf

    def _set_language_adapter(self, language: str) -> None:
        if not getattr(self, "uses_adapters", True):
            self.language = language
            return
        self.processor.tokenizer.set_target_lang(language)
        self.model.load_adapter(language)
        self.language = language

    def _decode_segments(
        self,
        segments: list[np.ndarray],
        language: str,
        blank_id: int,
        device: str,
        blank_bias: float = 0.35,
    ) -> tuple[str, float, float]:
        """Décode une liste de segments déjà prétraités avec un adaptateur donné."""
        self._set_language_adapter(language)
        pieces: list[str] = []
        confidences: list[float] = []
        clarities: list[float] = []

        for seg in segments:
            if seg.size < int(0.08 * 16000):
                continue
            inputs = self.processor(
                seg, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self.model(**inputs).logits
            log_probs = torch.log_softmax(logits.float(), dim=-1)[0].cpu().numpy()
            if blank_bias:
                biased = log_probs.copy()
                biased[:, blank_id] += float(blank_bias)
                log_probs = _log_softmax(biased)

            if self.beam_width > 1:
                try:
                    ids, _ = self._ctc_prefix_beam_search(
                        log_probs, blank_id=blank_id, beam_width=self.beam_width
                    )
                    text = self._decode_ids(ids)
                except Exception:  # noqa: BLE001 — repli glouton sûr
                    text = self._decode_ids(log_probs.argmax(axis=-1).tolist())
            else:
                text = self._decode_ids(log_probs.argmax(axis=-1).tolist())

            conf, clarity = _frame_confidence(log_probs, blank_id)
            if text:
                pieces.append(text)
                confidences.append(conf)
                clarities.append(clarity)

        raw = re.sub(r"\s+", " ", " ".join(pieces)).strip()
        mean_conf = float(np.mean(confidences)) if confidences else 0.0
        mean_clarity = float(np.mean(clarities)) if clarities else 0.0
        return raw, mean_conf, mean_clarity

    @staticmethod
    def _hypothesis_score(text: str, language: str, conf: float, clarity: float) -> float:
        lex = _lexicon_hit_ratio(text, language)
        return 0.45 * conf + 0.25 * clarity + 0.30 * lex

    def transcribe(self, audio_16k: np.ndarray) -> tuple[str, float]:
        if self.model is None or self.processor is None:
            raise RuntimeError("Le modèle ASR n'est pas chargé.")
        t0 = time.time()

        raw = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
        self.last_raw_duration_s = len(raw) / 16000.0
        prepared = prepare_asr_audio(raw, samplerate=16000)
        self.last_trimmed_duration_s = len(prepared) / 16000.0
        segments = split_on_silence(prepared, samplerate=16000, max_segment_s=12.0)
        self.last_segments = len(segments)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        blank_id = int(getattr(self.model.config, "pad_token_id", 0) or 0)
        original_lang = self.language or "wol"
        requested = original_lang

        primary_raw, p_conf, p_clarity = self._decode_segments(
            segments, requested, blank_id, device
        )
        primary_text = normalize_asr_text(primary_raw)
        self.last_raw_text = primary_raw

        alt_text = None
        alt_lang = None
        alt_adapter = "fra" if original_lang == "wol" else ("wol" if original_lang == "fra" else None)
        adapter_file = self.model_dir / f"adapter.{alt_adapter}.safetensors" if alt_adapter else None
        if (
            getattr(self, "allow_alt_language", True)
            and alt_adapter
            and adapter_file is not None
            and adapter_file.exists()
        ):
            try:
                alt_raw, a_conf, a_clarity = self._decode_segments(
                    segments, alt_adapter, blank_id, device
                )
                alt_norm = normalize_asr_text(alt_raw)
                p_score = self._hypothesis_score(primary_text, original_lang, p_conf, p_clarity)
                a_score = self._hypothesis_score(alt_norm, alt_adapter, a_conf, a_clarity)
                if alt_norm and a_score > p_score + 0.06:
                    alt_text, alt_lang = primary_text, original_lang
                    primary_text, requested, p_conf, p_clarity = (
                        alt_norm, alt_adapter, a_conf, a_clarity
                    )
                elif alt_norm:
                    alt_text, alt_lang = alt_norm, alt_adapter
            except Exception:  # noqa: BLE001
                alt_text, alt_lang = None, None
            finally:
                try:
                    self._set_language_adapter(original_lang)
                except Exception:  # noqa: BLE001
                    pass

        self.last_alt_transcript = alt_text
        self.last_alt_language = alt_lang
        self.last_decode_language = requested
        self.last_confidence = round(p_conf, 4)
        self.last_clarity = round(p_clarity, 4)
        self.last_noisy = estimate_asr_noise(primary_text, p_conf, p_clarity)
        return primary_text, time.time() - t0

    def unload(self) -> None:
        self.processor = None
        self.model = None
        self.language = None
        self.last_confidence = None
        self.last_clarity = None
        self.last_noisy = False
        self.last_raw_text = ""
        self.last_alt_transcript = None
        self.last_alt_language = None
        self.last_decode_language = None
        self.last_segments = 0
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def _ctc_weights_present(model_dir: Path) -> bool:
    """True si config + poids (safetensors, shards ou .bin) sont sur disque."""
    root = Path(model_dir)
    if not (root / "config.json").exists():
        return False
    if (root / "model.safetensors").exists() and (root / "model.safetensors").stat().st_size > 0:
        return True
    if (root / "pytorch_model.bin").exists() and (root / "pytorch_model.bin").stat().st_size > 0:
        return True
    if (root / "model.safetensors.index.json").exists():
        return True
    return any(root.glob("model-*.safetensors"))


ASR_LANG_ALIASES = {
    "wo": "wol",
    "wolof": "wol",
    "ff": "ful",
    "fuf": "ful",
    "fuc": "ful",
    "fula": "ful",
    "pulaar": "ful",
    "pular": "ful",
    "poular": "ful",
    "fr": "fra",
    "french": "fra",
    "francais": "fra",
    "français": "fra",
    "en": "eng",
    "english": "eng",
    "anglais": "eng",
    "diola": "dyo",
    "jola": "dyo",
}


def canonical_asr_language(language: str) -> str:
    raw = (language or "wol").lower().strip()
    return ASR_LANG_ALIASES.get(raw, raw)


class StandaloneCtcAsr(MmsAsr):
    """Wav2Vec2 / OmniASR CTC sans adaptateurs MMS (wol 300M, pulaar 1B)."""

    uses_adapters = False

    def __init__(
        self,
        model_dir: Path,
        engine_name: str,
        beam_width: int = 6,
    ) -> None:
        super().__init__(model_dir=model_dir, beam_width=beam_width)
        self.engine_name = engine_name
        self.allow_alt_language = False

    def load(self, language: str) -> float:
        if not _ctc_weights_present(self.model_dir):
            raise FileNotFoundError(f"Modèle CTC introuvable : {self.model_dir}")
        t0 = time.time()
        from transformers import AutoModelForCTC, AutoProcessor

        try:
            self.processor = AutoProcessor.from_pretrained(
                str(self.model_dir), local_files_only=True
            )
        except Exception:
            self.processor = AutoProcessor.from_pretrained(
                str(self.model_dir), local_files_only=True, trust_remote_code=True
            )
        try:
            self.model = AutoModelForCTC.from_pretrained(
                str(self.model_dir),
                local_files_only=True,
                low_cpu_mem_usage=True,
            )
        except Exception:
            try:
                self.model = AutoModelForCTC.from_pretrained(
                    str(self.model_dir),
                    local_files_only=True,
                    low_cpu_mem_usage=True,
                    trust_remote_code=True,
                )
            except Exception:
                from transformers import Wav2Vec2ForCTC

                self.model = Wav2Vec2ForCTC.from_pretrained(
                    str(self.model_dir),
                    local_files_only=True,
                    low_cpu_mem_usage=True,
                )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(device)
        self.model.eval()
        self.language = language
        return time.time() - t0


class AsrRouter:
    """Un seul modèle ASR en VRAM à la fois, déchargé avant le TTS.

    Routage :
      wol      → sokho2/mms-300m-wolof  (repli MMS-1B-ALL + adapter wol)
      dyo      → facebook/mms-1b-all + adapter dyo
      ful / ff → guizme/pulaar-asr-omniasr-ctc-1b
                 (repli MMS-1B-ALL + adapter ful si chargement / OOM)
      fra / eng → facebook/mms-1b-all + adapter correspondant
    """

    def __init__(self) -> None:
        self._engine: MmsAsr | None = None
        self.engine_name = "ASR routeur (aucun modèle chargé)"
        self.language: str | None = None
        self.last_load_seconds: float = 0.0
        self.last_fallback_reason: str | None = None
        self.last_confidence: float | None = None
        self.last_clarity: float | None = None
        self.last_noisy: bool = False
        self.last_raw_text: str = ""
        self.last_alt_transcript: str | None = None
        self.last_alt_language: str | None = None
        self.last_decode_language: str | None = None
        self.last_segments: int = 0
        self.last_raw_duration_s: float = 0.0
        self.last_trimmed_duration_s: float = 0.0

    def _copy_meta(self, engine: MmsAsr) -> None:
        self.engine_name = engine.engine_name
        self.language = engine.language
        self.last_confidence = engine.last_confidence
        self.last_clarity = engine.last_clarity
        self.last_noisy = engine.last_noisy
        self.last_raw_text = engine.last_raw_text
        self.last_alt_transcript = engine.last_alt_transcript
        self.last_alt_language = engine.last_alt_language
        self.last_decode_language = engine.last_decode_language
        self.last_segments = engine.last_segments
        self.last_raw_duration_s = engine.last_raw_duration_s
        self.last_trimmed_duration_s = engine.last_trimmed_duration_s

    def unload(self) -> None:
        if self._engine is not None:
            try:
                self._engine.unload()
            except Exception:  # noqa: BLE001
                pass
            self._engine = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _attempts_for(self, lang: str) -> list[dict]:
        if lang == "wol":
            return [
                {
                    "id": "wol_300m",
                    "kind": "standalone",
                    "dir": SETTINGS.model_asr_wolof_300m,
                    "name": "sokho2/mms-300m-wolof",
                },
                {"id": "mms_wol", "kind": "mms", "lang": "wol"},
            ]
        if lang == "ful":
            return [
                {
                    "id": "pulaar_omni",
                    "kind": "standalone",
                    "dir": SETTINGS.model_asr_pulaar,
                    "name": "guizme/pulaar-asr-omniasr-ctc-1b",
                },
                {"id": "mms_ful", "kind": "mms", "lang": "ful"},
            ]
        return [{"id": f"mms_{lang}", "kind": "mms", "lang": lang}]

    def _load_spec(self, spec: dict, request_lang: str) -> tuple[MmsAsr, float]:
        if spec["kind"] == "standalone":
            path = Path(spec["dir"])
            if not _ctc_weights_present(path):
                raise FileNotFoundError(f"poids absents : {path}")
            engine: MmsAsr = StandaloneCtcAsr(path, spec["name"])
            return engine, engine.load(request_lang)
        mms_lang = str(spec["lang"])
        engine = MmsAsr()
        engine.engine_name = f"facebook/mms-1b-all (adaptateur {mms_lang})"
        return engine, engine.load(mms_lang)

    def transcribe_turn(
        self, audio_16k: np.ndarray, language: str
    ) -> tuple[str, float, float]:
        """Charge un modèle, transcrit, puis décharge + empty_cache.

        Retourne (texte normalisé, load_s, infer_s). Les métadonnées restent
        sur l'instance du routeur après déchargement GPU.
        """
        lang = canonical_asr_language(language)
        attempts = self._attempts_for(lang)
        errors: list[str] = []
        self.last_fallback_reason = None

        for idx, spec in enumerate(attempts):
            self.unload()
            label = spec.get("name") or f"facebook/mms-1b-all + {spec.get('lang')}"
            print(f"[asr] tentative {spec['id']} → {label}", flush=True)
            try:
                engine, load_s = self._load_spec(spec, lang)
                self._engine = engine
                self.last_load_seconds = load_s
                text, infer_s = engine.transcribe(audio_16k)
                self._copy_meta(engine)
                if idx > 0:
                    self.last_fallback_reason = (
                        f"repli vers {engine.engine_name} après : {'; '.join(errors)}"
                    )
                self.unload()
                return text, load_s, infer_s
            except Exception as exc:  # noqa: BLE001 — OOM, fichier manquant, archi
                err = f"{spec['id']}: {type(exc).__name__}: {str(exc)[:240]}"
                errors.append(err)
                self.unload()
                continue

        raise RuntimeError(
            "Aucun modèle ASR n'a pu être chargé pour la langue "
            f"{lang!r}. Tentatives : {'; '.join(errors) or 'aucune'}"
        )

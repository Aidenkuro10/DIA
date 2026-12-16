"""Cerveau conversationnel de DIA (première version locale, sans invention).

Stratégie :
1. Si un LLM local compatible OpenAI est joignable (LLM_BASE_URL), on peut l'utiliser.
   Sinon (cas actuel : aucun LLM installé), on utilise un moteur déterministe :
   salutations, présentation, aide, petite base de connaissances locale,
   et transfert explicite vers un humain pour tout ce qui est inconnu ou sensible.
2. Ne jamais inventer : toute demande hors périmètre déclenche `needs_human=True`.
"""

from __future__ import annotations

import difflib
import json
import re
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import httpx

from .config import PROJECT_ROOT, SETTINGS

KB_PATH = PROJECT_ROOT / "backend" / "data" / "knowledge_base.json"

# Langues pour lesquelles nous avons des réponses rédigées et une voix utilisable.
RESPONSE_LANGS = ("wol", "fra", "eng")
TEMPLATE_LANG = {"wol": "wol", "ful": "fra", "dyo": "fra", "fra": "fra", "eng": "eng", "por": "fra", "bam": "fra", "ptu": "fra"}


@dataclass
class BrainResult:
    text: str
    language: str              # langue de sortie (wol / fra / eng)
    intent: str
    needs_human: bool
    source: str                # regles_locales | base_connaissances | llm_en_ligne
    matched_entry: str | None = None
    input_language: str = "wol"
    online_error: str | None = None
    llm_called: bool = False
    llm_raw_response: str | None = None
    llm_interpretation: str | None = None
    llm_french_answer: str | None = None
    llm_translation: str | None = None
    asr_noisy: bool = False
    llm_uncertain: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def _norm(text: str) -> str:
    t = _strip_accents(text.lower())
    t = re.sub(r"[^a-z0-9'\s-]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _contains_any(text: str, keywords: list[str]) -> bool:
    return any(k in text for k in keywords)


def _fuzzy_phrase_present(text: str, phrase: str, threshold: float = 0.78) -> bool:
    """Détecte une expression même si l'ASR l'a légèrement déformée.

    Compare les tokens (fenêtre glissante) avec `difflib.SequenceMatcher`.
    """
    p = _norm(phrase)
    if not p:
        return False
    if p in text:
        return True
    tokens = text.split()
    ptoks = p.split()
    if not tokens:
        return False
    if len(ptoks) == 1:
        target = ptoks[0]
        if len(target) < 3:
            return False
        for tok in tokens:
            if len(tok) >= 3 and difflib.SequenceMatcher(None, tok, target).ratio() >= threshold:
                return True
        return False
    if len(tokens) < len(ptoks):
        return difflib.SequenceMatcher(None, " ".join(tokens), p).ratio() >= threshold
    for i in range(len(tokens) - len(ptoks) + 1):
        window = " ".join(tokens[i : i + len(ptoks)])
        if difflib.SequenceMatcher(None, window, p).ratio() >= threshold:
            return True
    return False


def _match_keywords(text: str, keywords: list[str], threshold: float = 0.78) -> bool:
    return any(_fuzzy_phrase_present(text, k, threshold=threshold) for k in keywords)


def _exact_keywords(text: str, keywords: list[str]) -> bool:
    """Correspondance exacte au niveau des mots (évite les faux positifs type « hi »)."""
    padded = f" {text} "
    for k in keywords:
        p = _norm(k)
        if p and f" {p} " in padded:
            return True
    return False


def _exact_word(text: str, words: tuple[str, ...]) -> bool:
    tokens = set(text.split())
    return any(w in tokens for w in words)


def _contains_word(text: str, words: tuple[str, ...]) -> bool:
    tokens = text.split()
    return any(w in tokens for w in words)


_REPEAT_MARKERS = (
    "waxaat", "degguma", "dégguma", "repet", "répét", "repete", "répète",
    "baal ma", "pas compris", "reformul", "plus lentement",
    "trop brute", "trop bruit", "aucun sujet", "sujet illisible",
    "deux indices", "pas assez clair", "identifier avec certitude",
)


def _looks_like_repeat_request(text: str) -> bool:
    t = (text or "").lower()
    return any(m in t for m in _REPEAT_MARKERS)


GREETING_KEYWORDS = [
    "salaam", "salam", "assalam", "aleekum", "alekum", "bonjour", "salut",
    "bonsoir", "hello", "hi", "coucou", "salama", "wao", "waaw", "waw",
]

# "Nanga def" / comment vas-tu (et variantes phonétiques produites par l'ASR)
ETAT_KEYWORDS = [
    "nanga def", "na nga def", "nangadef", "naka nga def", "naka def",
    "naka nakamu", "nakamu", "naka mu def", "naka moo def", "naka mu",
    "naka moo", "comment ca va",
    "comment vas tu", "comment allez vous", "ca va", "tu vas bien",
    "how are you", "how is it going", "sama yaram", "yaw nanga def",
    "degg nga", "mangi fi rekk",
]

IDENTITY_KEYWORDS = [
    "qui es tu", "qui es-tu", "qui etes vous", "qui es vous", "ton nom",
    "tu t appelles", "comment tu t appelles", "qui est dia", "c est qui dia",
    "who are you", "your name", "who is dia", "tudd", "tuddu", "tuudu", "tudd nga",
    "naka nga tudd", "naka nga tuddu", "lan la tudd", "lan nga tudd",
    "kan nga", "kan nga la", "kan moo la", "kan la", "kan nga di",
    "yaw kan", "yaay kan", "yay kan", "yaykan", "yaw yaykan", "kan na",
    "presente toi", "presentation", "lan nga di def", "def naa ma",
]

HELP_KEYWORDS = [
    "aide", "aidez", "help", "que peux tu", "que peux-tu", "ques que tu peux",
    "what can you do", "lan nga men", "lan nga mën", "men nga lan",
    "lan la man", "lan moo man", "looy man", "loy man", "looy def", "loy def",
    "wax ma", "dieul", "jox ma", "conseil",
]

THANKS_KEYWORDS = [
    "merci", "thanks", "thank you", "jerejef", "jërëjëf", "jerjjef",
]

GOODBYE_KEYWORDS = [
    "au revoir", "goodbye", "bye", "a plus", "a bientot", "ba beneen",
    "beneen yoon", "wax na", "na nu ga",
]

# Sujets nécessitant impérativement un humain (santé, droit, argent, urgence...)
HUMAN_NEEDED_KEYWORDS = [
    "medecin", "docteur", "hopital", "sante", "malade", "maladie", "urgence", "secours",
    "avocat", "justice", "tribunal", "police", "gendarmerie", "plainte", "juge",
    "banque", "credit", "pret", "argent", "compte bancaire", "virement",
    "wergi yaram", "wer gi yaram", "febar", "doktoor", "lopitaan", "jirim",
    "transfert", "transferer", "transfere", "humain", "agent", "conseiller", "operateur",
    "parler a quelqu un", "parler a une personne",
]

LANG_MARKERS: dict[str, list[str]] = {
    "fra": ["bonjour", "merci", "aide", "qui es", "comment", "je ", "j ai", "pourquoi", "quel", "quelle", "est ce que", "s il vous plait", "s'il vous plait"],
    "eng": ["hello", "what", "how", "please", "thank", "who are", "help me", "can you", "i need"],
    "wol": ["nanga", "na nga", "naka", "nakamu", "nangadef", "mangi", "màngi", "jerejef", "jërëjëf", "lan", "loolu", "xam", "bëgg", "begg", "wolof", "ba beneen", "beneen", "waaye", "damay", "kan nga", "wao", "dia"],
}


class ConversationBrain:
    def __init__(self, kb_path: Path = KB_PATH, use_llm: bool = True) -> None:
        self.kb_path = kb_path
        self.entries = self._load_kb(kb_path)
        self.use_llm = use_llm
        self._llm_available = SETTINGS.llm_configured
        self._last_online_error: str | None = None
        self._last_llm_raw: str | None = None
        self._last_llm_interpretation: str | None = None
        self._last_llm_french_answer: str | None = None
        self._last_llm_translation: str | None = None
        self._llm_called: bool = False
        self._last_llm_uncertain: bool = False
        # Mémoire courte de conversation (évite de répéter le même échec en boucle)
        self._last_intent: str | None = None
        self._unknown_count: int = 0

    @staticmethod
    def _load_kb(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        return data.get("entries", [])

    # --- Détection de langue d'entrée / de sortie ---------------------------
    def detect_output_language(self, input_text: str, input_language: str) -> str:
        """Choisit la langue de réponse à partir de la langue ASR et de marqueurs textuels."""
        text = _norm(input_text)
        # Si l'ASR indique français/anglais et que le texte contient des marqueurs cohérents
        if input_language in ("fra", "eng"):
            scores = {lang: sum(1 for m in markers if m in text) for lang, markers in LANG_MARKERS.items()}
            best = max(scores, key=scores.get)
            if scores[best] > 0:
                return best
            return input_language
        # Sinon (wol ou autre langue locale) : français seulement si évident
        if input_language == "wol":
            fr_score = sum(1 for m in LANG_MARKERS["fra"] if m in text)
            en_score = sum(1 for m in LANG_MARKERS["eng"] if m in text)
            if fr_score >= 2 and fr_score > en_score:
                return "fra"
            if en_score >= 2 and en_score > fr_score:
                return "eng"
            return "wol"
        # ful / dyo / autres : pas encore de modèles de phrases -> français pour l'instant
        return TEMPLATE_LANG.get(input_language, "wol")

    # --- LLM en ligne : raisonnement + formulation wolof --------------------
    def _deepseek_chat(
        self,
        messages: list[dict[str, str]],
        max_tokens: int = 400,
        temperature: float = 0.2,
    ) -> str | None:
        """Appel brut chat/completions compatible OpenAI (DeepSeek)."""
        if not self.use_llm:
            self._last_online_error = "LLM désactivé (use_llm=False)"
            return None
        if not self._llm_available:
            if not self._last_online_error:
                self._last_online_error = (
                    "LLM non configuré (LLM_BASE_URL / LLM_API_KEY absents)"
                )
            return None
        try:
            r = httpx.post(
                SETTINGS.llm_base_url.rstrip("/") + "/chat/completions",
                headers={
                    "Authorization": f"Bearer {SETTINGS.llm_api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": SETTINGS.llm_model or "deepseek-chat",
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                },
                timeout=SETTINGS.llm_timeout_s,
            )
            if r.status_code == 200:
                payload = r.json()
                content = (
                    payload.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                if content:
                    return content
                self._last_online_error = "réponse vide du service en ligne"
            else:
                body = r.text[:300].replace("\n", " ")
                self._last_online_error = f"HTTP {r.status_code}: {body}"
        except Exception as exc:  # noqa: BLE001
            self._last_online_error = f"{type(exc).__name__}: {str(exc)[:200]}"

        # Un échec d'authentification/permission est généralement persistant :
        # on évite de réessayer en boucle et on reste en repli local.
        if self._last_online_error and (
            "HTTP 401" in self._last_online_error or "HTTP 403" in self._last_online_error
        ):
            self._llm_available = False
        return None

    @staticmethod
    def _extract_json_object(content: str) -> dict[str, Any] | None:
        """Extrait un objet JSON même si le modèle l'entoure de ```json ... ```."""
        if not content:
            return None
        text = content.strip()
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end == -1 or end <= start:
            return None
        candidate = text[start : end + 1]
        try:
            data = json.loads(candidate)
        except Exception:  # noqa: BLE001
            return None
        return data if isinstance(data, dict) else None

    def _query_llm(
        self,
        text: str,
        lang: str,
        input_language: str = "wol",
        asr_confidence: float | None = None,
        asr_clarity: float | None = None,
        asr_noisy: bool = False,
    ) -> str | None:
        """Analyse la transcription (même bruitée), raisonne et formule en wolof.

        Retourne la réponse finale (wolof par défaut) ou None en cas d'échec.
        Renseigne `_last_llm_raw`, `_last_llm_interpretation`,
        `_last_llm_french_answer`, `_last_llm_translation` et `_last_online_error`.
        """
        self._last_online_error = None
        self._last_llm_raw = None
        self._last_llm_interpretation = None
        self._last_llm_french_answer = None
        self._last_llm_translation = None
        self._last_llm_uncertain = False
        self._llm_called = True

        conf_note = ""
        if asr_confidence is not None:
            conf_note += f"\nConfiance ASR (hors blancs CTC) : {float(asr_confidence):.2f}."
        if asr_clarity is not None:
            conf_note += f"\nClarté des trames parlées : {float(asr_clarity):.2f}."
        if asr_noisy:
            conf_note += (
                "\nSignal interne : transcription ASR approximative. "
                "Si une intention plausible se dégage (plat, capitale, salutations, etc.), "
                "réponds directement. Ne demande de répéter que si aucun sens n'est exploitable."
            )

        target_label = {
            "wol": "wolof",
            "fra": "français",
            "eng": "anglais",
        }.get(lang, "wolof")

        system_prompt = (
            "Tu es Dia, assistante vocale pour le Sénégal. "
            "Tu reçois une transcription ASR brute (wolof ou français), souvent déformée : "
            "mots collés, lettres inventées, langue forcée par le mauvais adaptateur.\n"
            "Règles :\n"
            "1) Si tu peux raisonnablement deviner l'intention (même avec une ASR approximative), "
            "RÉPONDS directement, de façon concise. Exemples à accepter : "
            "« lanmoytog bugana … senégal » → plat le plus célèbre du Sénégal (ceebu jën) ; "
            "« lan mooy tog / bu gën / senegal » → cuisine ; "
            "« naka mu def » / « nakamu » → comment ça va ; "
            "capitale / péyu / Dakar ; jours / semaine / fukk. "
            "Un indice fort + le contexte Sénégal suffit. N'exige pas deux mots parfaitement clairs.\n"
            "2) Demande de répéter SEULEMENT si la transcription est vide, du vrai charabia, "
            "ou sans aucun sens exploitable (aucun sujet plausible). "
            "INTERDIT d'inventer un autre sujet (ex. président alors que ça parle de nourriture).\n"
            "3) Tu peux recoller/corriger l'ASR : lanmoy/lanmooy = lan mooy ; tog = plat/cuisiner ; "
            "bugana/bigene = bu gën ; nakamu = naka mu def.\n"
            f"4) Réponse finale en {target_label}, 1 à 2 phrases, pour synthèse vocale "
            "(pas de listes, pas d'emoji, pas de markdown). Wolof : orthographe propre "
            "(ë, à, ñ, ŋ), « jërëjëf », « Maa ngi fi rekk ».\n"
            "5) Pas de conseil médical, juridique ou financier détaillé.\n"
            "Réponds STRICTEMENT en JSON valide :\n"
            '{"interpretation": "ce que l\'utilisateur veut dire, en français '
            '(ou: sujet illisible)", '
            '"confiance_interpretation": 0.0, '
            '"incertain": false, '
            '"reponse_fr": "réponse factuelle OU demande de répétition en français", '
            '"reponse_wolof": "réponse naturelle en wolof (1-2 phrases)"}'
        )
        user_content = (
            f"Langue demandée à l'ASR : {input_language}.{conf_note}\n"
            f"Transcription brute de l'utilisateur :\n\"\"\"{text}\"\"\""
        )

        raw = self._deepseek_chat(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            max_tokens=450,
            temperature=0.25,
        )
        if not raw:
            return None

        self._last_llm_raw = raw
        data = self._extract_json_object(raw)
        if data:
            interp = str(data.get("interpretation") or "").strip()
            answer_fr = str(data.get("reponse_fr") or "").strip()
            answer_wol = str(data.get("reponse_wolof") or "").strip()
            try:
                interp_conf = float(data.get("confiance_interpretation", 1.0) or 1.0)
            except (TypeError, ValueError):
                interp_conf = 1.0
            incertain_flag = bool(data.get("incertain"))
            self._last_llm_interpretation = interp or None
            self._last_llm_french_answer = answer_fr or None
            self._last_llm_translation = answer_wol or None

            looks_like_repeat = _looks_like_repeat_request(answer_wol + " " + answer_fr)
            has_factual = bool(answer_wol or answer_fr) and not looks_like_repeat
            # On ne bloque que le vrai charabia : pas de réponse factuelle, ou
            # le modèle demande lui-même de répéter. Une intention plausible
            # (même si asr_noisy / incertain) doit passer.
            self._last_llm_uncertain = bool(
                looks_like_repeat
                or (incertain_flag and not has_factual)
                or (interp_conf < 0.30 and not has_factual)
            )
            if self._last_llm_uncertain and not looks_like_repeat:
                return None

            if lang == "wol":
                final = answer_wol or answer_fr
            elif lang == "eng":
                final = answer_fr or answer_wol
            else:
                final = answer_fr or answer_wol
            if final:
                return final
            self._last_online_error = "réponse JSON sans contenu exploitable"
            return None

        # Repli : le modèle a répondu hors JSON -> on utilise le texte brut.
        cleaned = re.sub(r"^```\w*\s*|\s*```$", "", raw).strip()
        if cleaned:
            self._last_llm_translation = cleaned
            return cleaned
        self._last_online_error = "réponse du LLM illisible"
        return None

    # --- Réponses par gabarits ---------------------------------------------
    def _templates(self, lang: str) -> dict[str, str]:
        tpl = {
            "greeting": {
                "wol": "Salaam aleekum, nanga def? Mangi tuddu Dia. Lannga bëgg?",
                "fra": "Bonjour, je suis Dia. Comment puis-je vous aider ?",
                "eng": "Hello, I am Dia. How can I help you?",
            },
            "etat": {
                "wol": "Maa ngi fi rekk, jërëjëf. Yaw nanga def?",
                "fra": "Je vais bien, merci. Et vous ?",
                "eng": "I am fine, thank you. How are you?",
            },
            "greeting_etat": {
                "wol": "Salaam! Maa ngi fi rekk, jërëjëf. Yaw nanga def?",
                "fra": "Bonjour ! Je vais bien, merci. Et vous ?",
                "eng": "Hello! I am fine, thank you. How are you?",
            },
            "identity": {
                "wol": "Mangi tuddu Dia. Defar naa ma ngir dimbali ñi di wax wolof, ci biir masin bi.",
                "fra": "Je m'appelle Dia, une assistante vocale locale qui comprend et répond en wolof.",
                "eng": "I am Dia, a local voice assistant that understands and answers in Wolof.",
            },
            "identity_etat": {
                "wol": "Maa ngi fi rekk, jërëjëf. Mangi tuddu Dia, di la dimbali ci wolof. Yaw nanga def?",
                "fra": "Je vais bien, merci. Je m'appelle Dia et je vous aide en wolof. Et vous ?",
                "eng": "I am fine, thank you. My name is Dia and I help you in Wolof. How are you?",
            },
            "thanks": {
                "wol": "Jërëjëf ci yaw! Am nga laaj bu ñu man a dimbali?",
                "fra": "Avec plaisir ! Puis-je vous aider pour autre chose ?",
                "eng": "You're welcome! Can I help you with anything else?",
            },
            "help": {
                "wol": "Man naa la dimbali ci laaj yu woyof. Wax ma lannga bëgg, walla laaj ma ci lu nekk ci biir masin bi.",
                "fra": "Je peux vous aider pour des demandes simples : me saluer, me demander qui je suis, ou poser une question sur mon fonctionnement. Pour tout le reste, je peux vous transférer vers un humain.",
                "eng": "I can help with simple requests: say hello, ask who I am, or ask how I work. For anything else, I can hand you over to a human.",
            },
            "goodbye": {
                "wol": "Ba beneen yoon, jërëjëf.",
                "fra": "Au revoir, merci.",
                "eng": "Goodbye, thank you.",
            },
            "transfer": {
                "wol": "Xibaar bii dafa am solo. Dinaa la jox ci nit bu xam loolu, ku mën la dimbali.",
                "fra": "Cette demande est importante et je ne peux pas y répondre de façon fiable. Je vous transfère vers une personne qui pourra vous aider.",
                "eng": "This request is important and I cannot answer it reliably. I am transferring you to a person who can help.",
            },
            "unknown": {
                "wol": "Baal ma, buma xam loolu. Mën nga ma waxaat walla laaj ma ci lu woyof?",
                "fra": "Désolée, je ne comprends pas bien. Pouvez-vous reformuler ou poser une question plus simple ?",
                "eng": "Sorry, I did not understand that well. Could you rephrase or ask something simpler?",
            },
            "unknown_repeat": {
                "wol": "Baal ma, dégguma bu baax. Wax ma ndax nanga def, kan nga, walla laaj ci biir masin bi.",
                "fra": "Désolée, je ne comprends toujours pas. Dites-moi par exemple « nanga def », « qui es-tu », ou posez une question simple.",
                "eng": "Sorry, I still cannot understand. Try saying hello, asking who I am, or a simple question.",
            },
            "repeat": {
                "wol": "Baal ma, dégguma sa laaj bu baax. Waxaat ma ndank ndank, ndax ma tontu la bu jub.",
                "fra": "Pardon, je n'ai pas bien compris la question. Pouvez-vous répéter plus lentement ?",
                "eng": "Sorry, I did not catch that clearly. Could you repeat a bit more slowly?",
            },
        }
        # Langues locales sans gabarits propres -> français en attendant la rédaction
        out_lang = lang if lang in RESPONSE_LANGS else "fra"
        return {k: v[out_lang] for k, v in tpl.items()}

    # --- Point d'entrée -----------------------------------------------------
    def respond(
        self,
        text: str,
        input_language: str = "wol",
        asr_confidence: float | None = None,
        asr_clarity: float | None = None,
        asr_noisy: bool | None = None,
    ) -> BrainResult:
        cleaned = (text or "").strip()
        out_lang = self.detect_output_language(cleaned, input_language)
        tpl = self._templates(out_lang)
        self._llm_called = False
        self._last_llm_uncertain = False
        if asr_noisy is None:
            from .asr import estimate_asr_noise

            asr_noisy = estimate_asr_noise(cleaned, asr_confidence, asr_clarity)
        asr_noisy = bool(asr_noisy)

        if not cleaned:
            return BrainResult(
                text=tpl["unknown"], language=out_lang, intent="empty",
                needs_human=True, source="regles_locales", input_language=input_language,
            )

        norm = _norm(cleaned)

        # 1) Sujets sensibles -> transfert humain immédiat
        if _contains_any(norm, HUMAN_NEEDED_KEYWORDS):
            return BrainResult(
                text=tpl["transfer"], language=out_lang, intent="transfert_humain",
                needs_human=True, source="regles_locales", input_language=input_language,
            )

        # 2) Détection des intentions courantes
        #    - correspondance EXACTE -> réponse locale rapide ;
        #    - correspondance FLOUE (ASR déformé) -> on tente DeepSeek d'abord,
        #      avec repli sur le gabarit local si DeepSeek échoue.
        exact_goodbye = _exact_keywords(norm, GOODBYE_KEYWORDS)
        exact_thanks = _exact_keywords(norm, THANKS_KEYWORDS)
        exact_help = _exact_keywords(norm, HELP_KEYWORDS)
        # « Dia » seul ou en apostrophe courte (« Dia, nanga def ? ») évoque
        # l'identité ; dans une phrase longue, on laisse DeepSeek comprendre.
        addresses_dia = _exact_word(norm, ("dia", "diya", "diiya", "jja")) and len(
            norm.split()
        ) <= 3
        exact_identity = addresses_dia or _exact_keywords(norm, IDENTITY_KEYWORDS)
        exact_etat = _exact_keywords(norm, ETAT_KEYWORDS)
        exact_greeting = _exact_keywords(norm, GREETING_KEYWORDS)

        fuzzy_help = _match_keywords(norm, HELP_KEYWORDS, threshold=0.8)
        fuzzy_identity = _match_keywords(norm, IDENTITY_KEYWORDS, threshold=0.8)
        fuzzy_etat = _match_keywords(norm, ETAT_KEYWORDS, threshold=0.8)
        fuzzy_goodbye = _match_keywords(norm, GOODBYE_KEYWORDS, threshold=0.82)
        fuzzy_thanks = _match_keywords(norm, THANKS_KEYWORDS, threshold=0.82)
        fuzzy_greeting = (
            _exact_word(norm, ("wao", "waaw", "waw"))
            or _match_keywords(norm, GREETING_KEYWORDS, threshold=0.8)
        )

        has_help = exact_help or fuzzy_help
        has_identity = exact_identity or (
            not has_help and fuzzy_identity
        )
        has_etat = exact_etat or (
            not has_identity and not has_help and fuzzy_etat
        )
        has_greeting = exact_greeting or fuzzy_greeting

        # Détermination de l'intention locale (exacte ou floue) par priorité
        local_intent: str | None = None
        local_key: str | None = None
        local_exact = False
        if exact_goodbye or (fuzzy_goodbye and not has_etat and not has_identity):
            local_intent, local_key, local_exact = "au_revoir", "goodbye", exact_goodbye
        elif has_identity and has_etat:
            local_intent = "identite_etat"
            local_key = "identity_etat"
            local_exact = exact_identity or exact_etat
        elif has_identity:
            local_intent, local_key, local_exact = "identite", "identity", exact_identity
        elif has_etat and has_greeting:
            local_intent = "salutation_etat"
            local_key = "greeting_etat"
            local_exact = exact_etat or exact_greeting
        elif has_etat:
            local_intent, local_key, local_exact = "etat", "etat", exact_etat
        elif has_greeting:
            local_intent = "salutation"
            local_key = "greeting"
            local_exact = exact_greeting
        elif has_help:
            local_intent, local_key, local_exact = "aide", "help", exact_help
        elif exact_thanks or fuzzy_thanks:
            local_intent, local_key, local_exact = "remerciement", "thanks", exact_thanks

        def _local_result(intent: str, text_key: str) -> BrainResult:
            self._last_intent = intent
            self._unknown_count = 0
            return BrainResult(
                text=tpl[text_key], language=out_lang, intent=intent,
                needs_human=False, source="regles_locales", input_language=input_language,
            )

        def _llm_fields() -> dict[str, Any]:
            return {
                "llm_called": True,
                "llm_raw_response": self._last_llm_raw,
                "llm_interpretation": self._last_llm_interpretation,
                "llm_french_answer": self._last_llm_french_answer,
                "llm_translation": self._last_llm_translation,
                "asr_noisy": asr_noisy,
                "llm_uncertain": self._last_llm_uncertain,
            }

        def _llm_result() -> BrainResult | None:
            llm_answer = self._query_llm(
                cleaned,
                out_lang,
                input_language=input_language,
                asr_confidence=asr_confidence,
                asr_clarity=asr_clarity,
                asr_noisy=asr_noisy,
            )
            if self._last_llm_uncertain:
                self._last_intent = "demande_repetition"
                self._unknown_count = 0
                return BrainResult(
                    text=llm_answer or tpl["repeat"],
                    language=out_lang,
                    intent="demande_repetition",
                    needs_human=False,
                    source="llm_en_ligne",
                    input_language=input_language,
                    **_llm_fields(),
                )
            if not llm_answer:
                return None
            self._last_intent = "question_ouverte"
            self._unknown_count = 0
            return BrainResult(
                text=llm_answer, language=out_lang, intent="question_ouverte",
                needs_human=False, source="llm_en_ligne", input_language=input_language,
                **_llm_fields(),
            )

        # 2a) Règle locale exacte -> réponse immédiate
        if local_intent and local_key and local_exact:
            return _local_result(local_intent, local_key)

        # 2b) Correspondance floue -> DeepSeek d'abord (compréhension de la phrase
        #     complète), puis repli local si l'appel échoue.
        if local_intent and local_key:
            llm_res = _llm_result()
            if llm_res:
                return llm_res
            return _local_result(local_intent, local_key)

        # 3) Base de connaissances locale (mots-clés exacts ou proches)
        best_entry = None
        best_score = 0
        for entry in self.entries:
            score = sum(
                1
                for kw in entry.get("keywords", [])
                if _norm(kw) and _fuzzy_phrase_present(norm, _norm(kw), threshold=0.84)
            )
            if score > best_score:
                best_score = score
                best_entry = entry
        if best_entry and best_score > 0:
            answers = best_entry.get("answers", {})
            ans_lang = out_lang if out_lang in answers else ("fra" if "fra" in answers else next(iter(answers), "fra"))
            answer = answers.get(ans_lang) or answers.get("fra") or ""
            if answer:
                self._last_intent = "connaissance"
                self._unknown_count = 0
                return BrainResult(
                    text=answer, language=ans_lang, intent="connaissance",
                    needs_human=False, source="base_connaissances",
                    matched_entry=best_entry.get("id"), input_language=input_language,
                )

        # 4) Questions ouvertes / hors-règles : DeepSeek est TOUJOURS tenté avant
        #    toute phrase d'échec, même avec une transcription ASR bruitée ou une
        #    confiance moyenne.
        llm_res = _llm_result()
        if llm_res:
            return llm_res

        # 5) Inconnu / échec DeepSeek -> honnêteté, sans boucle stérile ni transfert injustifié
        self._unknown_count = self._unknown_count + 1 if self._last_intent == "inconnu" else 1
        self._last_intent = "inconnu"
        key = "unknown_repeat" if self._unknown_count >= 2 else "unknown"
        return BrainResult(
            text=tpl[key], language=out_lang, intent="inconnu",
            needs_human=False, source="regles_locales", input_language=input_language,
            online_error=self._last_online_error,
            llm_called=self._llm_called,
            llm_raw_response=self._last_llm_raw,
            llm_interpretation=self._last_llm_interpretation,
            llm_french_answer=self._last_llm_french_answer,
            llm_translation=self._last_llm_translation,
            asr_noisy=asr_noisy,
            llm_uncertain=self._last_llm_uncertain,
        )

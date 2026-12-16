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


def _contains_word(text: str, words: tuple[str, ...]) -> bool:
    tokens = text.split()
    return any(w in tokens for w in words)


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

    # --- LLM en ligne optionnel (compatible OpenAI) -------------------------
    def _query_llm(self, text: str, lang: str) -> str | None:
        """Interroge un LLM en ligne si configuré. Retourne None en cas d'échec."""
        self._last_online_error = None
        if not self.use_llm or not self._llm_available:
            return None

        lang_instruction = {
            "wol": "Réponds uniquement en wolof, en 1 à 2 phrases simples et naturelles.",
            "fra": "Réponds uniquement en français, en 1 à 2 phrases claires.",
            "eng": "Answer only in English, in 1 to 2 clear sentences.",
        }.get(lang, "Réponds dans la langue demandée.")

        try:
            r = httpx.post(
                SETTINGS.llm_base_url.rstrip("/") + "/chat/completions",
                headers={"Authorization": f"Bearer {SETTINGS.llm_api_key}"},
                json={
                    "model": SETTINGS.llm_model or "llama3.1",
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "Tu es Dia, assistante vocale pour le Sénégal. "
                                + lang_instruction
                                + " Sois utile et honnête, sans inventer. Si la question est ambiguë, "
                                "donne ton interprétation la plus probable puis réponds brièvement. "
                                "Si tu ne sais vraiment pas ou si la demande est sensible "
                                "(santé, droit, argent, urgence), dis-le et propose un transfert vers un humain."
                            ),
                        },
                        {"role": "user", "content": text},
                    ],
                    "max_tokens": 140,
                    "temperature": 0.3,
                },
                timeout=SETTINGS.llm_timeout_s,
            )
            if r.status_code == 200:
                content = r.json()["choices"][0]["message"]["content"].strip()
                if content:
                    return content
                self._last_online_error = "réponse vide du service en ligne"
            else:
                body = r.text[:200].replace("\n", " ")
                self._last_online_error = f"HTTP {r.status_code}: {body}"
        except Exception as exc:  # noqa: BLE001
            self._last_online_error = f"{type(exc).__name__}: {str(exc)[:160]}"

        # Un échec d'authentification/permission est généralement persistant :
        # on évite de réessayer en boucle et on reste en repli local.
        if self._last_online_error and (
            "HTTP 401" in self._last_online_error or "HTTP 403" in self._last_online_error
        ):
            self._llm_available = False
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
        }
        # Langues locales sans gabarits propres -> français en attendant la rédaction
        out_lang = lang if lang in RESPONSE_LANGS else "fra"
        return {k: v[out_lang] for k, v in tpl.items()}

    # --- Point d'entrée -----------------------------------------------------
    def respond(self, text: str, input_language: str = "wol") -> BrainResult:
        cleaned = (text or "").strip()
        out_lang = self.detect_output_language(cleaned, input_language)
        tpl = self._templates(out_lang)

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

        # 2) Détection des intentions courantes (exact + tolérance aux déformations ASR)
        has_greeting = _contains_word(norm, ("wao", "waaw", "waw")) or _match_keywords(
            norm, GREETING_KEYWORDS, threshold=0.8
        )
        has_help = _match_keywords(norm, HELP_KEYWORDS, threshold=0.8)
        has_identity = (
            _contains_word(norm, ("dia", "diya", "diiya", "jja"))
            or _contains_any(norm, IDENTITY_KEYWORDS)
            or (not has_help and _match_keywords(norm, IDENTITY_KEYWORDS, threshold=0.8))
        )
        # L'état ("nanga def", "nakamu") l'emporte par correspondance exacte ;
        # si l'utilisateur demande l'identité, on n'accepte le flou que sans ambiguïté.
        has_etat = _contains_any(norm, ETAT_KEYWORDS) or (
            not has_identity and not has_help and _match_keywords(norm, ETAT_KEYWORDS, threshold=0.8)
        )

        def _done(intent: str, text_key: str, lang: str = out_lang) -> BrainResult:
            self._last_intent = intent
            self._unknown_count = 0
            return BrainResult(
                text=tpl[text_key], language=lang, intent=intent,
                needs_human=False, source="regles_locales", input_language=input_language,
            )

        # 2a) Au revoir
        if _match_keywords(norm, GOODBYE_KEYWORDS, threshold=0.82):
            return _done("au_revoir", "goodbye")

        # 2b) Identité + état combinés (ex. « Dia nanga def ? »)
        if has_identity and has_etat:
            return _done("identite_etat", "identity_etat")
        if has_identity:
            return _done("identite", "identity")
        if has_etat and has_greeting:
            return _done("salutation_etat", "greeting_etat")
        if has_etat:
            return _done("etat", "etat")

        # 3) Salutations
        if has_greeting:
            return _done("salutation", "greeting")

        # 4) Aide / capacités
        if has_help:
            return _done("aide", "help")

        # 5) Remerciements
        if _match_keywords(norm, THANKS_KEYWORDS, threshold=0.82):
            return _done("remerciement", "thanks")

        # 6) Base de connaissances locale (mots-clés exacts ou proches)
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
                return BrainResult(
                    text=answer, language=ans_lang, intent="connaissance",
                    needs_human=False, source="base_connaissances",
                    matched_entry=best_entry.get("id"), input_language=input_language,
                )

        # 7) LLM en ligne si disponible/configuré
        llm_answer = self._query_llm(cleaned, out_lang)
        if llm_answer:
            return BrainResult(
                text=llm_answer, language=out_lang, intent="question_ouverte",
                needs_human=False, source="llm_en_ligne", input_language=input_language,
            )

        # 8) Inconnu -> honnêteté sans boucle stérile ni transfert injustifié
        self._unknown_count = self._unknown_count + 1 if self._last_intent == "inconnu" else 1
        self._last_intent = "inconnu"
        key = "unknown_repeat" if self._unknown_count >= 2 else "unknown"
        return BrainResult(
            text=tpl[key], language=out_lang, intent="inconnu",
            needs_human=False, source="regles_locales", input_language=input_language,
            online_error=self._last_online_error,
        )

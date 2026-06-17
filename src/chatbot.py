from __future__ import annotations

import csv
import re
import unicodedata
from pathlib import Path
from typing import Any

import joblib

from src.pronunciation import kpele_to_spoken


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT_DIR / "models" / "chatbot_model.joblib"
DEFAULT_DICTIONARY = ROOT_DIR / "data" / "processed" / "dictionary_pairs.csv"

KPELE_CHARS = set(
    "\u0253\u025b\u0254\u0260\u0272\u014b\u0263\u0181\u0190\u0186\u0193\u019d\u014a\u01b4\u0241\u2193"
)

FR_STOPWORDS = {
    "a",
    "au",
    "aux",
    "avec",
    "ce",
    "ces",
    "cet",
    "cette",
    "dans",
    "de",
    "des",
    "du",
    "en",
    "est",
    "et",
    "la",
    "le",
    "les",
    "l",
    "ma",
    "me",
    "moi",
    "mon",
    "ne",
    "pas",
    "pour",
    "que",
    "qui",
    "suis",
    "sur",
    "ta",
    "te",
    "tes",
    "ton",
    "tu",
    "un",
    "une",
    "vous",
}

FR_LEMMA_HINTS = {
    "bois": "boire",
    "donne": "donner",
    "donnez": "donner",
    "ecris": "ecrire",
    "écris": "ecrire",
    "ferme": "fermer",
    "mange": "manger",
    "manges": "manger",
    "mangez": "manger",
    "parle": "parler",
    "parlez": "parler",
}

SERVICE_PREFIXES = [
    ("je veux ", "gɛ́ ŋé", "Phrase de service construite: je veux ..."),
    ("j ai besoin de ", "gɛ́ ŋé", "Phrase de service construite: j'ai besoin de ..."),
    ("donne moi ", "hwé", "Phrase de service construite: donne-moi ..."),
    ("donnez moi ", "hwé", "Phrase de service construite: donnez-moi ..."),
    ("ou est ", "mí", "Phrase de service construite: où est ..."),
    ("où est ", "mí", "Phrase de service construite: où est ..."),
]

PHRASEBOOK = {
    "bonjour": "\u00e9 y\u00edi \u2193kp\u025b\u0301li m\u00e1a\u030b",
    "merci": "m\u00e1ma",
    "pardon": "kp\u025b\u0300la",
    "oui": "\u011be; \u00f2ow\u025bi",
    "non": "kp\u01cea",
    "comment": "l\u00e9i",
}


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text).lower())
    text = re.sub(r"[?!.;,:\-\(\)\[\]\{\}\"'’«»]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def normalize_key(text: str) -> str:
    return unicodedata.normalize("NFC", normalize_text(text))


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def has_kpele_signature(text: str) -> bool:
    if any(char in KPELE_CHARS for char in text):
        return True
    decomposed = unicodedata.normalize("NFD", text)
    return "\u030c" in decomposed or "\u0304" in decomposed


def clean_query(text: str, direction: str) -> str:
    query = normalize_text(text)
    replacements = [
        r"^s il te plait\s+",
        r"^stp\s+",
        r"^svp\s+",
        r"^peux tu\s+",
        r"^je veux savoir\s+",
        r"^je cherche le mot\s+",
        r"^je cherche\s+",
        r"^cherche\s+",
        r"^le mot\s+",
        r"^mot\s+",
    ]
    if direction == "fr_to_kpele":
        replacements.extend(
            [
                r"^comment dit on\s+",
                r"^comment dire\s+",
                r"^traduis moi\s+",
                r"^traduis\s+",
                r"^traduire\s+",
                r"\s+en kpele$",
                r"\s+en kpelle$",
                r"\s+en guerze$",
            ]
        )
    else:
        replacements.extend(
            [
                r"^que veut dire\s+",
                r"^que signifie\s+",
                r"^traduis moi\s+",
                r"^traduis\s+",
                r"^traduire\s+",
                r"\s+en francais$",
                r"\s+en francais de france$",
            ]
        )
    for pattern in replacements:
        query = re.sub(pattern, " ", query)
    return re.sub(r"\s+", " ", query).strip()


def classify_intent(message: str) -> str | None:
    query = normalize_text(message)
    if re.search(r"\b(bonjour|salut|coucou|bonsoir)\b", query):
        return "greeting"
    if re.search(r"\b(merci|remerciement)\b", query):
        return "thanks"
    if re.search(r"\b(oui|d accord|ok)\b", query):
        return "yes"
    if re.search(r"\b(non|pas d accord)\b", query):
        return "no"
    if re.search(r"\b(aide|help|que peux tu faire|comment utiliser)\b", query):
        return "help"
    if re.search(r"\b(qui es tu|tu es qui|presente toi|presente-toi)\b", query):
        return "identity"
    if re.search(r"\b(exemple|examples|tester)\b", query):
        return "examples"
    return None


class KpeleFrenchChatbot:
    def __init__(self, model_path: Path | str = DEFAULT_MODEL):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Modele introuvable: {self.model_path}. Lancez d'abord: python src/build_dataset.py puis python src/train_model.py"
            )
        self.model: dict[str, Any] = joblib.load(self.model_path)
        self.known_inputs = {
            direction: {record["input_text"] for record in payload["examples"]}
            for direction, payload in self.model["directions"].items()
        }
        self.fr_index: dict[str, list[dict[str, Any]]] = {}
        self.kpele_index: dict[str, list[dict[str, Any]]] = {}
        self.pair_context: dict[int, str] = self._load_pair_context()
        self._build_exact_indexes()

    def _load_pair_context(self) -> dict[int, str]:
        if not DEFAULT_DICTIONARY.exists():
            return {}
        context: dict[int, str] = {}
        with DEFAULT_DICTIONARY.open("r", encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    pair_id = int(row.get("pair_id") or 0)
                except ValueError:
                    continue
                context[pair_id] = " ".join(
                    [
                        row.get("french", ""),
                        row.get("kpele", ""),
                        row.get("raw_entry", ""),
                        row.get("source_section", ""),
                    ]
                )
        return context

    def _build_exact_indexes(self) -> None:
        seen_pair_ids: set[int] = set()
        for payload in self.model["directions"].values():
            for record in payload["examples"]:
                pair_id = int(record.get("pair_id") or 0)
                if pair_id in seen_pair_ids:
                    continue
                seen_pair_ids.add(pair_id)
                row = {
                    "pair_id": pair_id,
                    "kpele": record["kpele"],
                    "french": record["french"],
                    "source_file": record.get("source_file", ""),
                    "source_page": record.get("source_page", ""),
                }
                self.fr_index.setdefault(normalize_key(record["french"]), []).append(row)
                self.kpele_index.setdefault(normalize_key(record["kpele"]), []).append(row)

        for index in (self.fr_index, self.kpele_index):
            for key, rows in index.items():
                rows.sort(key=lambda item: int(item.get("pair_id") or 0))

    def detect_direction(
        self, message: str, requested_direction: str = "auto", history: list[dict[str, str]] | None = None
    ) -> str:
        if requested_direction in {"fr_to_kpele", "kpele_to_fr"}:
            return requested_direction

        query = normalize_text(message)
        if query.startswith(("et ", "encore ", "aussi ")) and history:
            for turn in reversed(history[-6:]):
                previous = turn.get("direction")
                if previous in {"fr_to_kpele", "kpele_to_fr"}:
                    return previous

        in_kpele = query in self.known_inputs.get("kpele_to_fr", set()) or query in self.kpele_index
        in_french = query in self.known_inputs.get("fr_to_kpele", set()) or query in self.fr_index
        if in_kpele and not in_french:
            return "kpele_to_fr"
        if in_french and not in_kpele:
            return "fr_to_kpele"
        return "kpele_to_fr" if has_kpele_signature(message) else "fr_to_kpele"

    def search(self, query: str, direction: str, top_k: int = 5) -> list[dict[str, Any]]:
        direction_model = self.model["directions"][direction]
        vectorizer = direction_model["vectorizer"]
        nearest_neighbors = direction_model["nearest_neighbors"]
        examples = direction_model["examples"]

        query_matrix = vectorizer.transform([query])
        distances, indices = nearest_neighbors.kneighbors(query_matrix, n_neighbors=min(top_k * 3, len(examples)))

        seen: set[tuple[str, str]] = set()
        results: list[dict[str, Any]] = []
        for distance, index in zip(distances[0], indices[0], strict=False):
            record = examples[int(index)]
            key = (record["target_text"], record["source_text"])
            if key in seen:
                continue
            seen.add(key)
            results.append(
                {
                    "answer": record["target_text"],
                    "source_text": record["source_text"],
                    "kpele": record["kpele"],
                    "french": record["french"],
                    "pair_id": record.get("pair_id", 0),
                    "score": round(max(0.0, 1.0 - float(distance)), 4),
                    "source_file": record.get("source_file", ""),
                    "source_page": record.get("source_page", ""),
                }
            )
            if len(results) >= top_k:
                break
        return results

    def exact_lookup(self, query: str, direction: str) -> list[dict[str, Any]]:
        key = normalize_key(query)
        rows = self.fr_index.get(key, []) if direction == "fr_to_kpele" else self.kpele_index.get(key, [])
        target_field = "kpele" if direction == "fr_to_kpele" else "french"
        results = [
            {
                "answer": row[target_field],
                "source_text": row["french"] if direction == "fr_to_kpele" else row["kpele"],
                "kpele": row["kpele"],
                "french": row["french"],
                "pair_id": row.get("pair_id", 0),
                "score": 1.0,
                "source_file": row.get("source_file", ""),
                "source_page": row.get("source_page", ""),
            }
            for row in rows
        ]
        return results

    def exact_or_lemma_lookup(self, query: str, direction: str) -> list[dict[str, Any]]:
        results = self.exact_lookup(query, direction)
        if results or direction != "fr_to_kpele":
            return results
        tokens = normalize_text(query).split()
        if len(tokens) != 1:
            return []
        lemma = FR_LEMMA_HINTS.get(tokens[0])
        return self.exact_lookup(lemma, direction) if lemma else []

    def context_words(self, text: str, phrase: str = "") -> set[str]:
        phrase_words = set(normalize_text(phrase).split())
        words = set()
        for token in normalize_text(text).split():
            if len(token) <= 1 or token in FR_STOPWORDS or token in phrase_words:
                continue
            words.add(token)
        return words

    def select_contextual_candidate(
        self,
        candidates: list[dict[str, Any]],
        full_query: str,
        phrase: str,
    ) -> dict[str, Any] | None:
        if not candidates:
            return None
        query_words = self.context_words(full_query, phrase)
        if not query_words:
            return candidates[0]

        scored: list[tuple[float, int, dict[str, Any]]] = []
        for candidate in candidates:
            pair_id = int(candidate.get("pair_id") or 0)
            candidate_text = " ".join(
                [
                    str(candidate.get("french") or ""),
                    str(candidate.get("kpele") or ""),
                    self.pair_context.get(pair_id, ""),
                ]
            )
            candidate_words = self.context_words(candidate_text)
            overlap = len(query_words & candidate_words)
            score = float(candidate.get("score") or 0.0) + overlap * 0.15
            scored.append((score, -pair_id, candidate))
        scored.sort(key=lambda item: (-item[0], item[1]))
        return scored[0][2]

    def compact_answer(self, answer: str) -> str:
        return str(answer).split(";", 1)[0].strip()

    def strip_leading_stopwords(self, text: str) -> str:
        tokens = normalize_text(text).split()
        while tokens and tokens[0] in FR_STOPWORDS:
            tokens.pop(0)
        return " ".join(tokens)

    def translate_small_unit(self, query: str, direction: str) -> tuple[str, list[dict[str, Any]], float] | None:
        candidates = self.exact_or_lemma_lookup(query, direction)
        if candidates:
            best = self.select_contextual_candidate(candidates, query, query) or candidates[0]
            return self.compact_answer(best["answer"]), [best], best["score"]

        sentence = self.translate_sentence(query, direction)
        if sentence and sentence.get("answer"):
            return self.compact_answer(sentence["answer"]), sentence.get("sources", []), float(sentence.get("confidence") or 0.0)

        results = self.search(query, direction)
        if results and results[0]["score"] >= 0.62:
            best = results[0]
            return self.compact_answer(best["answer"]), [best], best["score"]
        return None

    def service_pattern_response(self, query: str, direction: str) -> dict[str, Any] | None:
        if direction != "fr_to_kpele":
            return None

        normalized = normalize_text(query)
        accentless = strip_accents(normalized)
        for prefix, kpele_prefix, note in SERVICE_PREFIXES:
            prefix_key = strip_accents(prefix)
            if not accentless.startswith(prefix_key):
                continue
            rest = normalized[len(prefix) :].strip()
            rest = self.strip_leading_stopwords(rest)
            if not rest:
                return None

            translated = self.translate_small_unit(rest, direction)
            if not translated:
                return None
            rest_answer, sources, confidence = translated
            return self._response(
                direction=direction,
                query=query,
                answer=f"{kpele_prefix} {rest_answer}".strip(),
                confidence=round(min(0.92, max(0.55, confidence)), 4),
                status="service_phrase",
                target_language="kpele",
                note=note + " La structure reste approximative car le corpus est un dictionnaire.",
                suggestions=self.default_suggestions(direction),
                sources=sources[:4],
            )
        return None

    def phrasebook_response(self, intent: str, direction: str) -> dict[str, Any] | None:
        if intent in {"help", "identity", "examples"}:
            answer = (
                "Je suis un assistant hybride francais-kpele. Je peux traduire les mots du dictionnaire, "
                "chercher des expressions proches, garder le contexte court et proposer une traduction mot a mot "
                "quand la phrase complete n'existe pas dans les donnees."
            )
            if intent == "examples":
                answer = "Essaie: 'eau', 'chien', 'comment dit-on bonjour en kpele', 'yilê', ou 'que signifie kpǎa'."
            return self._response(
                direction=direction,
                answer=answer,
                confidence=1.0,
                status="chat",
                target_language="francais",
                note="Message systeme: cette reponse explique le fonctionnement du chatbot.",
                suggestions=["comment dit-on eau en kpele", "chien", "yílê", "merci"],
            )

        if direction == "fr_to_kpele":
            mapping = {
                "greeting": PHRASEBOOK["bonjour"],
                "thanks": PHRASEBOOK["merci"],
                "yes": PHRASEBOOK["oui"],
                "no": PHRASEBOOK["non"],
            }
            if intent in mapping:
                return self._response(
                    direction=direction,
                    answer=mapping[intent],
                    confidence=1.0,
                    status="intent",
                    target_language="kpele",
                    note="Reponse conversationnelle issue du dictionnaire.",
                    suggestions=["merci", "oui", "non", "comment"],
                )

        if direction == "kpele_to_fr":
            mapping = {
                "greeting": "Bonjour.",
                "thanks": "Merci.",
                "yes": "Oui.",
                "no": "Non.",
            }
            if intent in mapping:
                return self._response(
                    direction=direction,
                    answer=mapping[intent],
                    confidence=1.0,
                    status="intent",
                    target_language="francais",
                    note="Reponse conversationnelle.",
                    suggestions=["yá", "yílê", "kpǎa", "léi"],
                )
        return None

    def translate_sentence(self, query: str, direction: str) -> dict[str, Any] | None:
        tokens = normalize_text(query).split()
        if len(tokens) < 2:
            return None

        translated: list[str] = []
        unknown: list[str] = []
        sources: list[dict[str, Any]] = []
        index = 0
        max_ngram = min(4, len(tokens))

        while index < len(tokens):
            found = None
            found_size = 0
            for size in range(max_ngram, 0, -1):
                phrase = " ".join(tokens[index : index + size])
                if not phrase:
                    continue
                if direction == "fr_to_kpele" and phrase in FR_STOPWORDS:
                    found = {"answer": "", "score": 1.0, "source_text": phrase}
                    found_size = size
                    break
                candidates = self.exact_or_lemma_lookup(phrase, direction)
                if candidates:
                    found = self.select_contextual_candidate(candidates, query, phrase) or candidates[0]
                    found_size = size
                    break
            if found:
                if found.get("answer"):
                    translated.append(found["answer"])
                    sources.append(found)
                index += found_size
            else:
                unknown.append(tokens[index])
                index += 1

        if not translated:
            return None

        target_language = "kpele" if direction == "fr_to_kpele" else "francais"
        note = "Traduction approximative mot a mot: le dictionnaire ne contient pas toujours la grammaire complete."
        if unknown:
            note += " Non trouve: " + ", ".join(unknown[:8]) + "."

        return self._response(
            direction=direction,
            answer=" ".join(translated),
            confidence=round(len(translated) / max(1, len(translated) + len(unknown)), 4),
            status="partial" if unknown else "composed",
            target_language=target_language,
            alternatives=sources[1:4],
            note=note,
            suggestions=self.default_suggestions(direction),
            sources=sources[:4],
        )

    def default_suggestions(self, direction: str) -> list[str]:
        if direction == "fr_to_kpele":
            return ["eau", "chien", "merci", "comment dit-on bonjour en kpele"]
        return ["yá", "yílê", "kpǎa", "léi"]

    def split_translation_units(self, message: str, direction: str) -> list[str]:
        raw = re.sub(r"^\s*(traduis|traduire|traduis moi|traduis-moi)\s*:?", " ", message, flags=re.IGNORECASE)
        parts = re.split(r"[\n.!?;]+", raw)
        units = []
        for part in parts:
            unit = clean_query(part, direction) or normalize_text(part)
            if unit:
                units.append(unit)
        return units

    def translate_discourse(self, message: str, direction: str) -> dict[str, Any] | None:
        units = self.split_translation_units(message, direction)
        if len(units) < 2:
            return None

        answers: list[str] = []
        sources: list[dict[str, Any]] = []
        confidences: list[float] = []
        unknown: list[str] = []
        for unit in units[:8]:
            response = self.reply(unit, direction, [])
            if response.get("status") in {"empty", "not_found"} or not response.get("answer"):
                unknown.append(unit)
                continue
            answers.append(str(response["answer"]))
            confidences.append(float(response.get("confidence") or 0.0))
            sources.extend(response.get("sources", [])[:2])

        if not answers:
            return None

        target_language = "kpele" if direction == "fr_to_kpele" else "francais"
        note = "Traduction phrase par phrase pour garder le sens de chaque morceau du message."
        if unknown:
            note += " Non trouve: " + ", ".join(unknown[:4]) + "."
        return self._response(
            direction=direction,
            query=" | ".join(units),
            answer="\n".join(answers),
            confidence=round(sum(confidences) / max(1, len(confidences)), 4),
            status="discussion",
            target_language=target_language,
            note=note,
            suggestions=self.default_suggestions(direction),
            sources=sources[:5],
        )

    def reply(
        self, message: str, direction: str = "auto", history: list[dict[str, str]] | None = None
    ) -> dict[str, Any]:
        if not message or not message.strip():
            return self._response(direction=direction, answer="", confidence=0.0, status="empty")

        detected_direction = self.detect_direction(message, direction, history)
        query = clean_query(message, detected_direction) or normalize_text(message)

        discourse_response = self.translate_discourse(message, detected_direction)
        if discourse_response:
            return discourse_response

        intent = classify_intent(message)
        if intent and not query.startswith(("traduis ", "traduire ")):
            response = self.phrasebook_response(intent, detected_direction)
            if response:
                response["query"] = query
                return response

        exact_results = self.exact_lookup(query, detected_direction)
        if exact_results:
            return self._best_match_response(query, detected_direction, exact_results, exact=True)

        service_response = self.service_pattern_response(query, detected_direction)
        if service_response:
            return service_response

        sentence_response = self.translate_sentence(query, detected_direction)
        if sentence_response:
            sentence_response["query"] = query
            return sentence_response

        results = self.search(query, detected_direction)
        if results and results[0]["score"] >= 0.62:
            return self._best_match_response(query, detected_direction, results, exact=False)

        if results and results[0]["score"] >= 0.24:
            response = self._best_match_response(query, detected_direction, results, exact=False)
            response["status"] = "weak_match"
            response["note"] = "Correspondance faible: le chatbot propose l'entree la plus proche du dictionnaire."
            return response

        fallback = (
            "Je n'ai pas trouve de correspondance fiable dans le dictionnaire."
            if detected_direction == "kpele_to_fr"
            else PHRASEBOOK["pardon"]
        )
        note = (
            "Le corpus actuel vient surtout d'un dictionnaire. Pour repondre comme ChatGPT sur des phrases libres, "
            "il faut ajouter un corpus de dialogues francais-kpele ou brancher un grand modele de langue."
        )
        return self._response(
            direction=detected_direction,
            query=query,
            answer=fallback,
            confidence=results[0]["score"] if results else 0.0,
            alternatives=results,
            status="not_found",
            target_language="francais" if detected_direction == "kpele_to_fr" else "kpele",
            note=note,
            suggestions=self.default_suggestions(detected_direction),
        )

    def _best_match_response(
        self, query: str, direction: str, results: list[dict[str, Any]], exact: bool
    ) -> dict[str, Any]:
        perfect_matches = [result for result in results if result["score"] >= 0.999]
        target_language = "francais" if direction == "kpele_to_fr" else "kpele"

        if len(perfect_matches) > 1:
            perfect_matches = sorted(perfect_matches, key=lambda result: int(result.get("pair_id") or 0))
            answer_parts: list[str] = []
            for result in perfect_matches:
                if result["answer"] not in answer_parts:
                    answer_parts.append(result["answer"])
            best = perfect_matches[0]
            if len(answer_parts) == 1:
                return self._response(
                    direction=direction,
                    query=query,
                    answer=answer_parts[0],
                    confidence=best["score"],
                    source_text=best["source_text"],
                    kpele=best["kpele"],
                    french=best["french"],
                    alternatives=results[len(perfect_matches) :],
                    status="exact" if exact else "ok",
                    target_language=target_language,
                    note="Correspondance exacte du dictionnaire.",
                    suggestions=self.default_suggestions(direction),
                    sources=perfect_matches[:5],
                )
            return self._response(
                direction=direction,
                query=query,
                answer="; ".join(answer_parts[:8]),
                confidence=best["score"],
                source_text=best["source_text"],
                kpele=best["kpele"],
                french=best["french"],
                alternatives=results[len(perfect_matches) :],
                status="exact" if exact else "ok",
                target_language=target_language,
                note="Plusieurs traductions existent; elles sont separees par des points-virgules.",
                suggestions=self.default_suggestions(direction),
                sources=perfect_matches[:5],
            )

        best = results[0]
        return self._response(
            direction=direction,
            query=query,
            answer=best["answer"],
            confidence=best["score"],
            source_text=best["source_text"],
            kpele=best["kpele"],
            french=best["french"],
            alternatives=results[1:],
            status="exact" if exact else "ok",
            target_language=target_language,
            note="Correspondance exacte du dictionnaire." if exact else "Correspondance proche trouvee par le modele.",
            suggestions=self.default_suggestions(direction),
            sources=[best],
        )

    def _response(self, **kwargs: Any) -> dict[str, Any]:
        base = {
            "direction": kwargs.pop("direction", "auto"),
            "query": kwargs.pop("query", ""),
            "answer": kwargs.pop("answer", ""),
            "confidence": kwargs.pop("confidence", 0.0),
            "alternatives": kwargs.pop("alternatives", []),
            "status": kwargs.pop("status", "ok"),
            "target_language": kwargs.pop("target_language", ""),
            "note": kwargs.pop("note", ""),
            "suggestions": kwargs.pop("suggestions", []),
            "sources": kwargs.pop("sources", []),
        }
        base.update(kwargs)
        if base.get("target_language") == "kpele" and base.get("answer"):
            base["spoken_answer"] = kpele_to_spoken(str(base["answer"]))
        return base

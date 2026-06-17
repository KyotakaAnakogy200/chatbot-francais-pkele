from __future__ import annotations

import argparse
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DICTIONARY = ROOT_DIR / "data" / "processed" / "dictionary_pairs.csv"
DEFAULT_SENTENCES = ROOT_DIR / "data" / "processed" / "sentence_pairs.csv"
DEFAULT_AUGMENTED = ROOT_DIR / "data" / "processed" / "training_pairs_augmented.csv"

FRENCH_STARTERS = {
    "a",
    "au",
    "aux",
    "avec",
    "c",
    "ce",
    "cela",
    "cet",
    "cette",
    "ces",
    "dans",
    "de",
    "des",
    "du",
    "elle",
    "elles",
    "en",
    "est",
    "il",
    "ils",
    "j",
    "je",
    "la",
    "le",
    "les",
    "lui",
    "ma",
    "mes",
    "mon",
    "nous",
    "on",
    "pour",
    "qu",
    "que",
    "quand",
    "sa",
    "se",
    "ses",
    "si",
    "son",
    "ta",
    "te",
    "tes",
    "ton",
    "tu",
    "un",
    "une",
    "voici",
    "vous",
}

FRENCH_HINTS = {
    "ai",
    "as",
    "a",
    "avons",
    "avez",
    "ont",
    "suis",
    "es",
    "est",
    "sommes",
    "etes",
    "sont",
    "vais",
    "vas",
    "va",
    "aller",
    "fait",
    "faire",
    "dans",
    "avec",
    "pour",
    "plus",
    "tres",
    "très",
    "pas",
    "ne",
    "mon",
    "ton",
    "son",
    "ma",
    "ta",
    "sa",
    "mes",
    "tes",
    "ses",
    "apporte",
    "apportez",
    "enleve",
    "enlève",
    "rembourse",
    "laisse",
    "prends",
    "prenez",
    "ouvre",
    "ouvrez",
    "tire",
    "arrete",
    "arrête",
    "viens",
    "venez",
    "va",
    "allez",
    "donne",
    "donnez",
    "regarde",
    "regardez",
    "ferme",
    "fermez",
    "lave",
    "lavez",
    "prepare",
    "prépare",
    "préparez",
}

FRENCH_LEFT_BLACKLIST = FRENCH_HINTS | {
    "homme",
    "femme",
    "enfant",
    "chien",
    "eau",
    "maison",
    "vérité",
    "verite",
    "corde",
    "porte",
    "cadeau",
    "feu",
    "grêle",
    "grele",
    "lune",
}

KPELE_CHARS = set(
    "\u0253\u025b\u0254\u0260\u0272\u014b\u0263\u0181\u0190\u0186\u0193\u019d\u014a\u01b4\u0241\u2193"
)


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text))
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def simple_key(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[^a-zA-Z0-9ɓɛɔɠɲŋɣƁƐƆƓƝŊƔ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def has_kpele_char(text: str) -> bool:
    return any(ch in KPELE_CHARS for ch in text) or "\u030c" in unicodedata.normalize("NFD", text)


def token_is_frenchish(token: str) -> bool:
    key = simple_key(token)
    if key in FRENCH_STARTERS or key in FRENCH_HINTS:
        return True
    if key.startswith(("j ", "l ", "d ", "qu ", "c ")):
        return True
    if re.fullmatch(r"[A-Z][a-zA-ZéèêàâîïôûùçÉÈÊÀÂÎÏÔÛÙÇ-]{2,}", token):
        return True
    return False


def french_score(tokens: list[str]) -> int:
    score = 0
    for token in tokens:
        key = simple_key(token)
        if key in FRENCH_STARTERS:
            score += 2
        if key in FRENCH_HINTS:
            score += 2
        if key.startswith(("j ", "l ", "d ", "qu ", "c ")):
            score += 2
        if re.search(r"[ç]", token.lower()):
            score += 1
        if re.fullmatch(r"[A-Z][a-zA-ZéèêàâîïôûùçÉÈÊÀÂÎÏÔÛÙÇ-]{2,}", token):
            score += 1
    return score


def split_example(segment: str, known_kpele: set[str]) -> tuple[str, str, float] | None:
    segment = normalize(segment)
    segment = re.split(r"\s+[•◘◊]\s+", segment, maxsplit=1)[0]
    segment = re.sub(r"\[[^\]]*\]|\([^)]*\)|<[^>]*>|\{[^}]*\}", " ", segment)
    segment = normalize(segment)
    tokens = segment.split()
    if len(tokens) < 4:
        return None

    best: tuple[int, int, int] | None = None
    for split in range(1, len(tokens) - 1):
        left = tokens[:split]
        right = tokens[split:]
        if len(left) < 2 or len(right) < 2:
            continue
        if simple_key(right[0]) in {"a", "à"} and (
            has_kpele_char(right[1]) or simple_key(right[1]) in known_kpele
        ):
            continue
        left_blacklist_hits = sum(1 for token in left if simple_key(token) in FRENCH_LEFT_BLACKLIST)
        if left_blacklist_hits:
            continue
        right_score = french_score(right[:10])
        left_key_hits = sum(1 for token in left if simple_key(token) in known_kpele)
        left_kpele_chars = sum(1 for token in left if has_kpele_char(token))
        if not token_is_frenchish(right[0]):
            continue
        score = right_score + left_key_hits + left_kpele_chars - split // 12
        if best is None or score > best[0]:
            best = (score, split, right_score)

    if not best or best[0] < 4 or best[2] < 2:
        return None

    _, split, right_score = best
    kpele = normalize(" ".join(tokens[:split])).replace("↓", "")
    french = normalize(" ".join(tokens[split:]))
    kpele_words = simple_key(kpele).split()
    if any(token in FRENCH_LEFT_BLACKLIST for token in kpele_words):
        return None
    if any(simple_key(token) in FRENCH_LEFT_BLACKLIST for token in kpele.split()):
        return None
    if has_kpele_char(french):
        return None
    if re.search(r"\b\d+\s+(?:vi|vt|vr|n|rn|pp|pm|part|qual)\b", french):
        return None
    if len(kpele) < 4 or len(french) < 4:
        return None
    confidence = min(1.0, 0.45 + best[0] / 16 + right_score / 20)
    return kpele, french, round(confidence, 4)


def extract_sentence_pairs(dictionary_path: Path) -> pd.DataFrame:
    dataframe = pd.read_csv(dictionary_path, encoding="utf-8").fillna("")
    known_kpele = {simple_key(value) for value in dataframe["kpele"].astype(str)}
    rows: list[dict[str, object]] = []

    seen_entries = dataframe.drop_duplicates(subset=["raw_entry"])
    for record in seen_entries.itertuples(index=False):
        raw_entry = str(record.raw_entry)
        if "▪" not in raw_entry:
            continue
        examples = re.split(r"\s*▪\s*", raw_entry)[1:]
        for example in examples:
            parsed = split_example(example, known_kpele)
            if not parsed:
                continue
            kpele, french, confidence = parsed
            rows.append(
                {
                    "kpele": kpele,
                    "french": french,
                    "confidence": confidence,
                    "source_file": record.source_file,
                    "source_page": record.source_page,
                    "raw_example": normalize(example),
                }
            )

    result = pd.DataFrame(rows)
    if result.empty:
        return result
    result = result.drop_duplicates(subset=["kpele", "french"]).reset_index(drop=True)
    result.insert(0, "sentence_id", range(1, len(result) + 1))
    return result


def build_augmented(dictionary_path: Path, sentence_path: Path, augmented_path: Path) -> dict[str, object]:
    dictionary = pd.read_csv(dictionary_path, encoding="utf-8").fillna("")
    sentences = pd.read_csv(sentence_path, encoding="utf-8").fillna("")

    base = dictionary.copy()
    max_pair_id = int(base["pair_id"].max()) if "pair_id" in base else 0
    sentence_rows = pd.DataFrame(
        {
            "pair_id": range(max_pair_id + 1, max_pair_id + 1 + len(sentences)),
            "kpele": sentences["kpele"],
            "french": sentences["french"],
            "source_file": sentences["source_file"],
            "source_page": sentences["source_page"],
            "source_section": "example_sentences",
            "raw_entry": sentences["raw_example"],
            "extraction_method": "dictionary_examples",
        }
    )
    augmented = pd.concat([base, sentence_rows], ignore_index=True)
    augmented = augmented.drop_duplicates(subset=["kpele", "french"]).reset_index(drop=True)
    augmented.to_csv(augmented_path, index=False, encoding="utf-8")
    return {
        "dictionary_rows": int(len(dictionary)),
        "sentence_rows": int(len(sentences)),
        "augmented_rows": int(len(augmented)),
        "output": str(augmented_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extrait les phrases exemples du dictionnaire.")
    parser.add_argument("--dictionary", type=Path, default=DEFAULT_DICTIONARY)
    parser.add_argument("--sentences", type=Path, default=DEFAULT_SENTENCES)
    parser.add_argument("--augmented", type=Path, default=DEFAULT_AUGMENTED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dictionary = args.dictionary if args.dictionary.is_absolute() else ROOT_DIR / args.dictionary
    sentences_path = args.sentences if args.sentences.is_absolute() else ROOT_DIR / args.sentences
    augmented_path = args.augmented if args.augmented.is_absolute() else ROOT_DIR / args.augmented
    sentences = extract_sentence_pairs(dictionary)
    sentences_path.parent.mkdir(parents=True, exist_ok=True)
    sentences.to_csv(sentences_path, index=False, encoding="utf-8")
    summary = build_augmented(dictionary, sentences_path, augmented_path)
    summary["sentence_output"] = str(sentences_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

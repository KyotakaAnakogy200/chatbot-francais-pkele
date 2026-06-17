from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from pypdf import PdfReader


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_PDFS = [
    ROOT_DIR / "62konoshenko.pdf",
    ROOT_DIR / "mandenkan-2091.pdf",
]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

POS_TAGS = (
    "prep",
    "part",
    "pron",
    "qual",
    "conj",
    "cop",
    "dtm",
    "num",
    "adv",
    "itj",
    "pm",
    "pp",
    "rn",
    "n",
    "v",
)
POS_RE = re.compile(rf"^(.{{1,140}}?)\s+({'|'.join(POS_TAGS)})\b")
GRAMMAR_TOKENS_RE = re.compile(
    r"\b(?:vt|vi|vr|rn|pl|sg|int|tr|subst|dyn|adv|qual|pm|pp|prep|part|pron|cop|dtm|num)\b",
    flags=re.IGNORECASE,
)
KPELE_CHARS = set("ɓɛɔɠɲŋɣƁƐƆƓƝŊƔɁ↓")
FRENCH_FUNCTION_WORDS = {
    "a",
    "à",
    "au",
    "aux",
    "avec",
    "ce",
    "ces",
    "cet",
    "cette",
    "comme",
    "d",
    "dans",
    "de",
    "des",
    "du",
    "en",
    "et",
    "est",
    "être",
    "f",
    "il",
    "la",
    "le",
    "les",
    "m",
    "ou",
    "où",
    "par",
    "pl",
    "pour",
    "qui",
    "s",
    "se",
    "ses",
    "son",
    "sous",
    "sur",
    "un",
    "une",
}


def clean_line(line: str) -> str:
    line = line.replace("\uf0a7", "▪").replace("\x95", "▪")
    line = line.replace("\u00a0", " ")
    line = re.sub(r"\s+", " ", line.strip())
    return line


def is_noise_line(line: str) -> bool:
    if not line:
        return True
    if line in {"Maria Konoshenko", "Dictionnaire kpele — français"}:
        return True
    if re.fullmatch(r"\d+", line):
        return True
    if re.fullmatch(r"[A-ZƁƐƆƓƝŊ][a-zɓɛɔɠɲŋ]?\s+[a-zɓɛɔɠɲŋ]", line):
        return True
    if re.fullmatch(r"[A-ZƁƐƆƓƝŊ][a-z]?", line):
        return True
    return False


def iter_section_lines(pdf_path: Path) -> Iterable[tuple[str, str, int]]:
    reader = PdfReader(str(pdf_path))
    section: str | None = None
    for page_no, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        for raw in text.splitlines():
            line = clean_line(raw)
            if "Dictionnaire kpele – français" in line:
                section = "kp_fr"
                continue
            if "Index français" in line and "kpele" in line:
                section = "fr_kp"
                continue
            if (
                "Guinean Kpelle" in line
                or "Cette publication est un dictionnaire" in line
                or "Кпелле-французский" in line
            ):
                section = None
            if section and not is_noise_line(line):
                yield section, line, page_no


def is_probable_kpele_token(token: str, known_terms: set[str] | None = None) -> bool:
    token = token.strip(" ,;:!?()[]{}<>«»'\"")
    if not token:
        return False
    lowered = token.lower()
    if lowered in FRENCH_FUNCTION_WORDS:
        return False
    if len(lowered) > 1 and known_terms and normalize_key(lowered) in known_terms:
        return True
    if any(ch in KPELE_CHARS for ch in token):
        return True
    decomposed = unicodedata.normalize("NFD", token)
    if "\u030c" in decomposed or "\u0304" in decomposed:
        return True
    return False


def normalize_key(text: str) -> str:
    text = unicodedata.normalize("NFC", text.lower())
    text = re.sub(r"\s+", " ", text)
    return text.strip(" ,;:!?()[]{}<>«»'\"")


def is_entry_start(line: str) -> bool:
    if line.startswith(("▪", "•", "◘", "◊")):
        return False
    if re.fullmatch(r"[A-ZƁƐƆƓƝŊ][a-zɓɛɔɠɲŋ]?\s+[a-zɓɛɔɠɲŋ]", line):
        return False
    arrow_index = line.find("→")
    if 0 < arrow_index < 80:
        return True
    match = POS_RE.search(line)
    return bool(match and match.start(2) < 100)


def strip_annotations(text: str) -> str:
    text = re.sub(r"<[^>]*>", " ", text)
    text = re.sub(r"\{[^}]*\}", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"\([^)]*\)", " ", text)
    text = text.replace("`", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_kpele_term(term: str) -> str | None:
    term = strip_annotations(term)
    term = re.sub(r"\b\d+(?:\.\d+)?\)?", " ", term)
    term = term.replace("↓", "")
    term = term.strip(" ,;:!?()[]{}<>«»'\"")
    term = re.sub(r"\s+", "", term)
    if not term or term in {"-", "ø", "~"}:
        return None
    if len(term) > 80:
        return None
    return unicodedata.normalize("NFC", term)


def split_kpele_terms(head: str) -> list[str]:
    head = re.sub(r"\s+→.*$", "", head)
    parts = re.split(r"\s*,\s*", head)
    terms: list[str] = []
    for part in parts:
        cleaned = clean_kpele_term(part)
        if cleaned and cleaned not in terms:
            terms.append(cleaned)
    return terms


def clean_french_term(term: str) -> str | None:
    term = strip_annotations(term)
    term = term.replace(" ,", ",")
    term = re.sub(r"\b(?:m|f|pl)\b\.?", " ", term)
    term = re.sub(r"\b\d+(?:\.\d+)?\)?", " ", term)
    term = re.sub(r"\s+", " ", term)
    term = term.strip(" ,;:!?()[]{}<>«»'\"")
    if not term or len(term) < 2 or len(term) > 120:
        return None
    if term.lower() in {"syn", "ant", "dist"}:
        return None
    return unicodedata.normalize("NFC", term)


def split_french_terms(text: str) -> list[str]:
    text = strip_annotations(text)
    text = text.split("▪", 1)[0]
    text = text.split("◘", 1)[0]
    text = text.split("◊", 1)[0]
    text = text.split("•", 1)[0]
    text = GRAMMAR_TOKENS_RE.sub(" ", text)
    text = re.sub(r"\b\d+(?:\.\d+)?\)?", " ", text)
    text = re.sub(r"\s+", " ", text)
    chunks = re.split(r"\s*(?:;|,|/)\s*", text)
    terms: list[str] = []
    for chunk in chunks:
        cleaned = clean_french_term(chunk)
        if cleaned and cleaned not in terms:
            terms.append(cleaned)
    return terms


def parse_arrow_entry(entry: str) -> tuple[list[str], list[str]]:
    head, rest = entry.split("→", 1)
    kpele_terms = split_kpele_terms(head)
    rest = clean_line(rest)
    rest = re.sub(r"^[^ ]+(?:\s+\([^)]*\))?(?:\s*,\s*[^ ]+(?:\s+\([^)]*\))?)*\s*", "", rest)
    rest = re.sub(r"^\d+(?:\.\d+)?\)?\s*", "", rest)
    french_terms = split_french_terms(rest)
    return kpele_terms, french_terms


def parse_kpele_entry(entry: str) -> list[dict[str, str]]:
    if "→" in entry and not POS_RE.search(entry):
        kpele_terms, french_terms = parse_arrow_entry(entry)
    else:
        match = POS_RE.search(entry)
        if not match:
            return []
        head = match.group(1)
        definition = entry[match.end(2) :]
        kpele_terms = split_kpele_terms(head)
        french_terms = split_french_terms(definition)

    rows: list[dict[str, str]] = []
    for kpele in kpele_terms:
        for french in french_terms:
            rows.append(
                {
                    "kpele": kpele,
                    "french": french,
                    "source_section": "kpele_fr",
                    "raw_entry": entry,
                }
            )
    return rows


def collect_kpele_entries(lines: list[tuple[str, str, int]], source_name: str) -> list[dict[str, str]]:
    entries: list[tuple[str, int]] = []
    current: list[str] = []
    current_page = 0
    for section, line, page_no in lines:
        if section != "kp_fr":
            continue
        if is_entry_start(line):
            if current:
                entries.append((" ".join(current), current_page))
            current = [line]
            current_page = page_no
        elif current:
            current.append(line)
    if current:
        entries.append((" ".join(current), current_page))

    rows: list[dict[str, str]] = []
    for entry, page_no in entries:
        for row in parse_kpele_entry(entry):
            row["source_file"] = source_name
            row["source_page"] = str(page_no)
            row["extraction_method"] = "kpele_dictionary"
            rows.append(row)
    return rows


def split_index_line(line: str, known_terms: set[str]) -> tuple[str, str] | None:
    if not line or line.startswith(("A ", "B ", "C ", "D ", "E ", "F ", "G ", "H ", "I ")):
        return None
    spans = list(re.finditer(r"\S+", line))
    if len(spans) < 2:
        return None
    first_token = spans[0].group(0)
    if is_probable_kpele_token(first_token, known_terms):
        return None

    candidate_indexes: list[int] = []
    for index in range(1, len(spans)):
        token = spans[index].group(0)
        if is_probable_kpele_token(token, known_terms):
            candidate_indexes.append(index)
    if not candidate_indexes:
        return None

    split_index = candidate_indexes[0]
    french = line[: spans[split_index].start()].strip()
    kpele = line[spans[split_index].start() :].strip()
    if not french or not kpele:
        return None
    return french, kpele


def split_index_kpele_terms(text: str) -> list[str]:
    text = strip_annotations(text)
    text = re.sub(r"\bsp\.", " ", text)
    pieces = re.split(r"\s*,\s*", text)
    terms: list[str] = []
    for piece in pieces:
        piece = re.sub(r"\b\d+(?:\.\d+)?\)?", " ", piece)
        piece = re.sub(r"\s+", " ", piece).strip(" ,;")
        cleaned = clean_kpele_term(piece)
        if cleaned and cleaned not in terms:
            terms.append(cleaned)
    return terms


def expand_index_french_terms(text: str) -> list[str]:
    text = re.sub(r"\b(?:m|f|pl)\b\.?", " ", text)
    text = re.sub(r"\s+", " ", text).strip(" ,;")
    parts = [text]
    if "," in text:
        parts = [part.strip() for part in text.split(",")]
    terms: list[str] = []
    for part in parts:
        cleaned = clean_french_term(part)
        if cleaned and cleaned not in terms:
            terms.append(cleaned)
    return terms


def collect_index_entries(
    lines: list[tuple[str, str, int]], source_name: str, known_terms: set[str]
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    pending: tuple[str, str, int] | None = None

    def flush() -> None:
        nonlocal pending
        if not pending:
            return
        french_part, kpele_part, page_no = pending
        for french in expand_index_french_terms(french_part):
            for kpele in split_index_kpele_terms(kpele_part):
                rows.append(
                    {
                        "kpele": kpele,
                        "french": french,
                        "source_file": source_name,
                        "source_page": str(page_no),
                        "source_section": "fr_kpele_index",
                        "raw_entry": f"{french_part} {kpele_part}",
                        "extraction_method": "french_index",
                    }
                )
        pending = None

    for section, line, page_no in lines:
        if section != "fr_kp":
            continue
        parsed = split_index_line(line, known_terms)
        if parsed:
            flush()
            french, kpele = parsed
            pending = (french, kpele, page_no)
        elif pending:
            french, kpele, original_page = pending
            pending = (french, f"{kpele} {line}", original_page)
    flush()
    return rows


def manual_pairs() -> list[dict[str, str]]:
    examples = [
        ("àúòo", "salutation"),
        ("é yíi ↓kpɛ́li máa̋", "bonjour"),
        ("kpɛ̀la", "pardon"),
        ("ěe", "oui"),
        ("kpǎa", "non"),
        ("léi", "comment"),
        ("mí", "où"),
        ("é wɛ́li káa mîi", "je t'aime"),
        ("é láa ɓáa à gbɛ̀ɛ̂", "comment tu t'appelles"),
        ("váai mà", "je suis d'accord"),
        ("kpɛ̀lɛɛmuŋ ɓàa à ɲáa", "je suis kpele"),
    ]
    return [
        {
            "kpele": kpele,
            "french": french,
            "source_file": "manual_from_dictionary_examples",
            "source_page": "",
            "source_section": "service_phrases",
            "raw_entry": f"{kpele} = {french}",
            "extraction_method": "manual_curated",
        }
        for kpele, french in examples
    ]


def build_dataset(pdf_paths: list[Path]) -> pd.DataFrame:
    all_rows: list[dict[str, str]] = []
    all_lines_by_source: dict[str, list[tuple[str, str, int]]] = {}

    for pdf_path in pdf_paths:
        lines = list(iter_section_lines(pdf_path))
        all_lines_by_source[pdf_path.name] = lines
        all_rows.extend(collect_kpele_entries(lines, pdf_path.name))

    known_terms = {normalize_key(row["kpele"]) for row in all_rows if len(row["kpele"]) > 1}

    for source_name, lines in all_lines_by_source.items():
        all_rows.extend(collect_index_entries(lines, source_name, known_terms))

    all_rows.extend(manual_pairs())

    dataframe = pd.DataFrame(all_rows)
    if dataframe.empty:
        raise RuntimeError("Aucune paire bilingue n'a pu etre extraite des PDF.")
    dataframe["kpele"] = dataframe["kpele"].map(lambda value: unicodedata.normalize("NFC", str(value)).strip())
    dataframe["french"] = dataframe["french"].map(lambda value: unicodedata.normalize("NFC", str(value)).strip())
    dataframe = dataframe[(dataframe["kpele"].str.len() > 0) & (dataframe["french"].str.len() > 0)]
    dataframe = dataframe.drop_duplicates(subset=["kpele", "french"]).reset_index(drop=True)
    dataframe.insert(0, "pair_id", range(1, len(dataframe) + 1))
    return dataframe


def save_outputs(dataframe: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_dir / "dictionary_pairs.csv", index=False, encoding="utf-8")
    dataframe[["pair_id", "french", "kpele"]].to_csv(
        output_dir / "fr_to_kpele.csv", index=False, encoding="utf-8"
    )
    dataframe[["pair_id", "kpele", "french"]].to_csv(
        output_dir / "kpele_to_fr.csv", index=False, encoding="utf-8"
    )
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(dataframe)),
        "unique_kpele_terms": int(dataframe["kpele"].nunique()),
        "unique_french_terms": int(dataframe["french"].nunique()),
        "sources": sorted(dataframe["source_file"].unique().tolist()),
        "methods": dataframe["extraction_method"].value_counts().to_dict(),
    }
    (output_dir / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Construit le dataset kpele-francais depuis les PDF.")
    parser.add_argument("--pdf", nargs="*", type=Path, default=DEFAULT_PDFS)
    parser.add_argument("--output-dir", type=Path, default=PROCESSED_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pdfs = [path if path.is_absolute() else ROOT_DIR / path for path in args.pdf]
    missing = [str(path) for path in pdfs if not path.exists()]
    if missing:
        raise FileNotFoundError(f"PDF introuvables: {missing}")
    dataframe = build_dataset(pdfs)
    save_outputs(dataframe, args.output_dir)
    print(f"Dataset cree: {len(dataframe)} paires -> {args.output_dir / 'dictionary_pairs.csv'}")


if __name__ == "__main__":
    main()

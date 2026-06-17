from __future__ import annotations

import argparse
import json
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors


ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_AUGMENTED_DATASET = ROOT_DIR / "data" / "processed" / "training_pairs_augmented.csv"
DEFAULT_DICTIONARY_DATASET = ROOT_DIR / "data" / "processed" / "dictionary_pairs.csv"
DEFAULT_DATASET = DEFAULT_AUGMENTED_DATASET if DEFAULT_AUGMENTED_DATASET.exists() else DEFAULT_DICTIONARY_DATASET
DEFAULT_MODEL = ROOT_DIR / "models" / "chatbot_model.joblib"
DEFAULT_REPORT = ROOT_DIR / "models" / "training_report.json"


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text).lower())
    text = text.replace("?", " ").replace("!", " ")
    text = re.sub(r"[\.,;:()\[\]{}\"'«»]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def fr_query_variants(french: str) -> list[str]:
    base = normalize_text(french)
    variants = {
        base,
        f"{base} en kpele",
        f"traduis {base}",
        f"traduis {base} en kpele",
        f"comment dit on {base}",
        f"comment dit on {base} en kpele",
        f"je veux dire {base} en kpele",
    }
    return [item for item in variants if item.strip()]


def kpele_query_variants(kpele: str) -> list[str]:
    base = normalize_text(kpele)
    variants = {
        base,
        f"{base} en francais",
        f"traduis {base}",
        f"traduis {base} en francais",
        f"que veut dire {base}",
        f"que signifie {base}",
    }
    return [item for item in variants if item.strip()]


def build_examples(dataframe: pd.DataFrame, directions: tuple[str, ...]) -> pd.DataFrame:
    records: list[dict[str, Any]] = []
    for row in dataframe.itertuples(index=False):
        if "fr_to_kpele" in directions:
            for variant in fr_query_variants(row.french):
                records.append(
                    {
                        "pair_id": int(row.pair_id),
                        "direction": "fr_to_kpele",
                        "input_text": variant,
                        "target_text": row.kpele,
                        "source_text": row.french,
                        "kpele": row.kpele,
                        "french": row.french,
                        "source_file": row.source_file,
                        "source_page": row.source_page,
                    }
                )
        if "kpele_to_fr" in directions:
            for variant in kpele_query_variants(row.kpele):
                records.append(
                    {
                        "pair_id": int(row.pair_id),
                        "direction": "kpele_to_fr",
                        "input_text": variant,
                        "target_text": row.french,
                        "source_text": row.kpele,
                        "kpele": row.kpele,
                        "french": row.french,
                        "source_file": row.source_file,
                        "source_page": row.source_page,
                    }
                )
    examples = pd.DataFrame(records).drop_duplicates(
        subset=["direction", "input_text", "target_text"]
    )
    return examples.reset_index(drop=True)


def train_retriever(examples: pd.DataFrame) -> dict[str, Any]:
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=1,
        lowercase=False,
        strip_accents=None,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(examples["input_text"])
    nearest_neighbors = NearestNeighbors(n_neighbors=min(8, len(examples)), metric="cosine")
    nearest_neighbors.fit(matrix)
    return {
        "vectorizer": vectorizer,
        "nearest_neighbors": nearest_neighbors,
        "examples": examples.to_dict(orient="records"),
    }


def score_queries(retriever: dict[str, Any], queries: list[str], expected: list[str]) -> dict[str, Any]:
    query_matrix = retriever["vectorizer"].transform(queries)
    n_neighbors = min(5, len(retriever["examples"]))
    distances, indices = retriever["nearest_neighbors"].kneighbors(query_matrix, n_neighbors=n_neighbors)
    examples = retriever["examples"]

    top1 = 0
    top3 = 0
    mean_best_score = 0.0
    for expected_value, row_distances, row_indices in zip(expected, distances, indices, strict=False):
        predictions = [examples[int(index)]["target_text"] for index in row_indices]
        if predictions and predictions[0] == expected_value:
            top1 += 1
        if expected_value in predictions[:3]:
            top3 += 1
        if len(row_distances):
            mean_best_score += 1.0 - float(row_distances[0])

    total = len(expected)
    return {
        "test_size": total,
        "top1_exact": round(top1 / total, 4) if total else 0.0,
        "top3_exact": round(top3 / total, 4) if total else 0.0,
        "mean_best_similarity": round(mean_best_score / total, 4) if total else 0.0,
    }


def evaluate_unseen_pair_holdout(dataframe: pd.DataFrame, direction: str) -> dict[str, Any]:
    if len(dataframe) < 20:
        return {"note": "dataset trop petit pour une evaluation separee"}

    train_df, test_df = train_test_split(
        dataframe,
        test_size=0.2,
        random_state=42,
        shuffle=True,
    )
    train_examples = build_examples(train_df, (direction,))
    retriever = train_retriever(train_examples)

    if direction == "fr_to_kpele":
        queries = [normalize_text(text) for text in test_df["french"]]
        expected = test_df["kpele"].tolist()
    else:
        queries = [normalize_text(text) for text in test_df["kpele"]]
        expected = test_df["french"].tolist()

    return score_queries(retriever, queries, expected)


def evaluate_known_lookup(dataframe: pd.DataFrame, direction: str) -> dict[str, Any]:
    sample = dataframe.sample(n=min(1000, len(dataframe)), random_state=7)
    examples = build_examples(dataframe, (direction,))
    retriever = train_retriever(examples)
    if direction == "fr_to_kpele":
        queries = [normalize_text(text) for text in sample["french"]]
        expected = sample["kpele"].tolist()
    else:
        queries = [normalize_text(text) for text in sample["kpele"]]
        expected = sample["french"].tolist()
    return score_queries(retriever, queries, expected)


def evaluate_template_holdout(dataframe: pd.DataFrame, direction: str) -> dict[str, Any]:
    base_records: list[dict[str, Any]] = []
    for row in dataframe.itertuples(index=False):
        if direction == "fr_to_kpele":
            base_records.append(
                {
                    "pair_id": int(row.pair_id),
                    "direction": direction,
                    "input_text": normalize_text(row.french),
                    "target_text": row.kpele,
                    "source_text": row.french,
                    "kpele": row.kpele,
                    "french": row.french,
                    "source_file": row.source_file,
                    "source_page": row.source_page,
                }
            )
        else:
            base_records.append(
                {
                    "pair_id": int(row.pair_id),
                    "direction": direction,
                    "input_text": normalize_text(row.kpele),
                    "target_text": row.french,
                    "source_text": row.kpele,
                    "kpele": row.kpele,
                    "french": row.french,
                    "source_file": row.source_file,
                    "source_page": row.source_page,
                }
            )
    retriever = train_retriever(pd.DataFrame(base_records))
    sample = dataframe.sample(n=min(1000, len(dataframe)), random_state=13)
    if direction == "fr_to_kpele":
        queries = [normalize_text(f"comment dit on {text} en kpele") for text in sample["french"]]
        expected = sample["kpele"].tolist()
    else:
        queries = [normalize_text(f"que signifie {text}") for text in sample["kpele"]]
        expected = sample["french"].tolist()
    return score_queries(retriever, queries, expected)


def evaluate_direction(dataframe: pd.DataFrame, direction: str) -> dict[str, Any]:
    return {
        "known_lookup": evaluate_known_lookup(dataframe, direction),
        "template_holdout": evaluate_template_holdout(dataframe, direction),
        "unseen_pair_holdout": evaluate_unseen_pair_holdout(dataframe, direction),
    }


def train_model(dataset_path: Path, model_path: Path, report_path: Path) -> dict[str, Any]:
    dataframe = pd.read_csv(dataset_path, encoding="utf-8").fillna("")
    dataframe = dataframe.drop_duplicates(subset=["kpele", "french"]).reset_index(drop=True)

    metrics = {
        "fr_to_kpele": evaluate_direction(dataframe, "fr_to_kpele"),
        "kpele_to_fr": evaluate_direction(dataframe, "kpele_to_fr"),
    }

    final_examples = build_examples(dataframe, ("fr_to_kpele", "kpele_to_fr"))
    model = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": str(dataset_path),
        "dataset_rows": int(len(dataframe)),
        "examples_rows": int(len(final_examples)),
        "directions": {},
        "metrics": metrics,
    }
    for direction in ("fr_to_kpele", "kpele_to_fr"):
        direction_examples = final_examples[final_examples["direction"] == direction].reset_index(drop=True)
        model["directions"][direction] = train_retriever(direction_examples)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path, compress=3)

    report = {
        "created_at": model["created_at"],
        "dataset_rows": model["dataset_rows"],
        "training_examples": model["examples_rows"],
        "metrics": metrics,
        "model_path": str(model_path),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entraine le chatbot kpele-francais.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = args.dataset if args.dataset.is_absolute() else ROOT_DIR / args.dataset
    model = args.model if args.model.is_absolute() else ROOT_DIR / args.model
    report = args.report if args.report.is_absolute() else ROOT_DIR / args.report
    output = train_model(dataset, model, report)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

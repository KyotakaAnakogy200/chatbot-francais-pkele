from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET = ROOT_DIR / "data" / "processed" / "training_pairs_augmented.csv"


SERVICE_PAIRS = [
    ("é yíi ↓kpɛ́li máa̋", "bonjour"),
    ("máma", "merci"),
    ("máma", "merci beaucoup"),
    ("léi", "comment"),
    ("é láa ɓáa à gbɛ̀ɛ̂", "comment tu t'appelles"),
    ("gɛ́ ŋé gbéle", "je veux boire"),
    ("hwé yá", "donne-moi de l'eau"),
    ("hwé yá", "donne moi de l eau"),
    ("gɛ́ ŋé mɛ̌ɛ", "je veux manger"),
    ("mí lɔ́ɠɔkpalâŋ", "où est le marché"),
    ("mí lɔ́ɠɔkpalâŋ", "ou est le marché"),
    ("zɛ̀ɓɛ́yìli láaɓo", "ouvre le livre"),
    ("zɛ̀ɓɛ́yìli láakpulu", "ferme le livre"),
    ("gáa lìí nɔ̀ɠɔ́kpalaŋ ɲá", "je vais au marché"),
    ("ŋǎ dà wólo ɓô", "je parle un peu"),
]


def main() -> None:
    dataframe = pd.read_csv(DATASET, encoding="utf-8").fillna("")
    existing = set(zip(dataframe["kpele"], dataframe["french"], strict=False))
    next_id = int(dataframe["pair_id"].max()) + 1 if len(dataframe) else 1

    rows = []
    for kpele, french in SERVICE_PAIRS:
        if (kpele, french) in existing:
            continue
        rows.append(
            {
                "pair_id": next_id,
                "kpele": kpele,
                "french": french,
                "source_section": "service_phrases",
                "raw_entry": f"{kpele} :: {french}",
                "source_file": "dictionary_rules_audio_reference",
                "source_page": "",
                "extraction_method": "service_phrase_rules",
            }
        )
        next_id += 1

    if rows:
        dataframe = pd.concat([dataframe, pd.DataFrame(rows)], ignore_index=True)
        dataframe.to_csv(DATASET, index=False, encoding="utf-8")
    print({"added_rows": len(rows), "dataset_rows": len(dataframe), "dataset": str(DATASET)})


if __name__ == "__main__":
    main()

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
OUTPUT = PROCESSED_DIR / "audio_reference_summary.json"


def summarize_regions(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    recognized = []
    probable_kpele = []
    for row in rows:
        text = (row.get("asr_fr_text") or "").strip()
        entry = {
            "region_id": int(row["region_id"]),
            "start": float(row["start"]),
            "end": float(row["end"]),
            "duration": float(row["duration"]),
        }
        if text:
            entry["asr_fr_text"] = text
            recognized.append(entry)
        else:
            probable_kpele.append(entry)

    return {
        "file": str(path.relative_to(ROOT_DIR)),
        "regions": len(rows),
        "recognized_french_regions": len(recognized),
        "probable_kpele_or_unrecognized_regions": len(probable_kpele),
        "recognized_french_samples": recognized[:30],
        "note": (
            "Ces audios servent de reference d'analyse et de prononciation. "
            "Ils ne sont pas servis dans l'interface et ne sont pas rejoues par le chatbot."
        ),
    }


def main() -> None:
    summaries = []
    for path in sorted(PROCESSED_DIR.glob("audio_regions*.csv")):
        summaries.append(summarize_regions(path))

    payload = {
        "audio_policy": "reference_only_not_served_to_users",
        "summary_count": len(summaries),
        "summaries": summaries,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

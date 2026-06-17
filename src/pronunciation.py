from __future__ import annotations

import re
import unicodedata


CHARACTER_PRONUNCIATION = {
    "ɓ": "b",
    "Ɓ": "B",
    "ɛ": "è",
    "Ɛ": "È",
    "ɔ": "o",
    "Ɔ": "O",
    "ɠ": "g",
    "Ɠ": "G",
    "ɣ": "gh",
    "Ɣ": "Gh",
    "ŋ": "ng",
    "Ŋ": "Ng",
    "ɲ": "gn",
    "Ɲ": "Gn",
    "↓": "",
}


def strip_tones(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")


def kpele_to_spoken(text: str) -> str:
    spoken = str(text or "")
    for source, target in CHARACTER_PRONUNCIATION.items():
        spoken = spoken.replace(source, target)
    spoken = strip_tones(spoken)
    spoken = spoken.replace(";", ". ")
    spoken = re.sub(r"[«»\"()]", " ", spoken)
    spoken = re.sub(r"\s+", " ", spoken)
    return spoken.strip()

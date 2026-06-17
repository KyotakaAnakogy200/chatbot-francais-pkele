from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_AUDIO = ROOT_DIR / "data" / "raw" / "audio" / "reference_audio_1.mp4"
DEFAULT_WORK_DIR = ROOT_DIR / "data" / "processed" / "audio_analysis"
DEFAULT_MANIFEST = ROOT_DIR / "data" / "processed" / "audio_turns.csv"
DEFAULT_REGIONS_MANIFEST = ROOT_DIR / "data" / "processed" / "audio_regions.csv"


@dataclass
class SpeechRegion:
    start: float
    end: float
    rms: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def require_ffmpeg() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        return ffmpeg
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on local install
        raise RuntimeError(
            "ffmpeg est introuvable. Installe ffmpeg ou autorise l'installation d'un outil de decodage audio."
        ) from exc


def convert_to_wav(audio_path: Path, wav_path: Path, sample_rate: int = 16000) -> None:
    ffmpeg = require_ffmpeg()
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(audio_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-vn",
        str(wav_path),
    ]
    subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as stream:
        sample_rate = stream.getframerate()
        frames = stream.readframes(stream.getnframes())
        sample_width = stream.getsampwidth()
    if sample_width != 2:
        raise RuntimeError("Le WAV doit etre encode en PCM 16 bits.")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sample_rate


def frame_rms(audio: np.ndarray, sample_rate: int, frame_ms: int = 30, hop_ms: int = 10) -> tuple[np.ndarray, float]:
    frame_size = max(1, int(sample_rate * frame_ms / 1000))
    hop_size = max(1, int(sample_rate * hop_ms / 1000))
    if len(audio) < frame_size:
        return np.array([], dtype=np.float32), hop_size / sample_rate
    values: list[float] = []
    for start in range(0, len(audio) - frame_size + 1, hop_size):
        frame = audio[start : start + frame_size]
        values.append(float(math.sqrt(float(np.mean(frame * frame)) + 1e-12)))
    return np.array(values, dtype=np.float32), hop_size / sample_rate


def detect_regions(
    audio: np.ndarray,
    sample_rate: int,
    min_speech_s: float = 0.18,
    min_silence_s: float = 0.22,
    pad_s: float = 0.04,
) -> list[SpeechRegion]:
    rms, hop_s = frame_rms(audio, sample_rate)
    if len(rms) == 0:
        return []

    noise_floor = float(np.percentile(rms, 20))
    speech_level = float(np.percentile(rms, 82))
    threshold = max(noise_floor * 2.4, speech_level * 0.18, 0.006)
    voiced = rms >= threshold

    min_silence_frames = max(1, int(min_silence_s / hop_s))
    min_speech_frames = max(1, int(min_speech_s / hop_s))
    regions: list[tuple[int, int]] = []
    start: int | None = None
    silence_count = 0

    for index, is_voiced in enumerate(voiced):
        if is_voiced:
            if start is None:
                start = index
            silence_count = 0
            continue
        if start is not None:
            silence_count += 1
            if silence_count >= min_silence_frames:
                end = index - silence_count + 1
                if end - start >= min_speech_frames:
                    regions.append((start, end))
                start = None
                silence_count = 0

    if start is not None and len(voiced) - start >= min_speech_frames:
        regions.append((start, len(voiced) - 1))

    duration = len(audio) / sample_rate
    output: list[SpeechRegion] = []
    for start_frame, end_frame in regions:
        start_s = max(0.0, start_frame * hop_s - pad_s)
        end_s = min(duration, end_frame * hop_s + pad_s)
        segment = audio[int(start_s * sample_rate) : int(end_s * sample_rate)]
        rms_value = float(math.sqrt(float(np.mean(segment * segment)) + 1e-12)) if len(segment) else 0.0
        output.append(SpeechRegion(round(start_s, 3), round(end_s, 3), round(rms_value, 6)))
    return merge_close_regions(output)


def merge_close_regions(regions: list[SpeechRegion], gap_s: float = 0.12) -> list[SpeechRegion]:
    if not regions:
        return []
    merged = [regions[0]]
    for region in regions[1:]:
        previous = merged[-1]
        if region.start - previous.end <= gap_s:
            merged[-1] = SpeechRegion(previous.start, region.end, max(previous.rms, region.rms))
        else:
            merged.append(region)
    return merged


def build_turns(regions: list[SpeechRegion]) -> list[dict[str, object]]:
    turns: list[dict[str, object]] = []
    pair_id = 1
    index = 0
    while index < len(regions):
        french_region = regions[index]
        kpele_region = regions[index + 1] if index + 1 < len(regions) else None
        turns.append(
            {
                "pair_id": pair_id,
                "french_start": french_region.start,
                "french_end": french_region.end,
                "kpele_start": kpele_region.start if kpele_region else "",
                "kpele_end": kpele_region.end if kpele_region else "",
                "french_text": "",
                "kpele_text": "",
                "context": "",
                "notes": "auto_detected_fr_then_kpele",
            }
        )
        pair_id += 1
        index += 2
    return turns


def write_manifest(turns: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "pair_id",
        "french_start",
        "french_end",
        "kpele_start",
        "kpele_end",
        "french_text",
        "kpele_text",
        "context",
        "notes",
    ]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(turns)


def write_regions_manifest(regions: list[SpeechRegion], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["region_id", "start", "end", "duration", "rms", "asr_fr_text", "notes"]
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for index, region in enumerate(regions, start=1):
            writer.writerow(
                {
                    "region_id": index,
                    "start": region.start,
                    "end": region.end,
                    "duration": round(region.duration, 3),
                    "rms": region.rms,
                    "asr_fr_text": "",
                    "notes": "auto_detected_speech_region",
                }
            )


def _recognize_french_segment(
    recognizer: object,
    sr_module: object,
    wav_path: Path,
    start: float,
    end: float,
    padding: float,
) -> str:
    padded_start = max(0.0, start - padding)
    padded_end = max(padded_start + 0.25, end + padding)
    with sr_module.AudioFile(str(wav_path)) as source:
        audio_data = recognizer.record(source, offset=padded_start, duration=padded_end - padded_start)
    return recognizer.recognize_google(audio_data, language="fr-FR")


def transcribe_french_turns(
    wav_path: Path,
    manifest_path: Path,
    limit: int | None = None,
    padding: float = 0.12,
) -> dict[str, object]:
    try:
        import speech_recognition as sr
    except ImportError as exc:
        raise RuntimeError("Installe SpeechRecognition pour utiliser --transcribe-french.") from exc

    with manifest_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 200
    recognizer.dynamic_energy_threshold = True

    done = 0
    failed = 0
    attempted = 0
    for row in rows:
        if limit is not None and attempted >= limit:
            break
        if (row.get("french_text") or "").strip():
            continue
        attempted += 1
        start = float(row["french_start"])
        end = float(row["french_end"])
        try:
            text = _recognize_french_segment(recognizer, sr, wav_path, start, end, padding)
            row["french_text"] = text
            done += 1
        except Exception as exc:
            row["notes"] = f"{row.get('notes') or ''}; fr_asr_failed:{type(exc).__name__}"
            failed += 1

    write_manifest(rows, manifest_path)
    return {"attempted": attempted, "transcribed": done, "failed": failed, "manifest": str(manifest_path)}


def transcribe_regions(
    wav_path: Path,
    regions_path: Path,
    limit: int | None = None,
    padding: float = 0.12,
) -> dict[str, object]:
    try:
        import speech_recognition as sr
    except ImportError as exc:
        raise RuntimeError("Installe SpeechRecognition pour utiliser --transcribe-regions.") from exc

    with regions_path.open("r", encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))

    recognizer = sr.Recognizer()
    recognizer.energy_threshold = 200
    recognizer.dynamic_energy_threshold = True

    attempted = 0
    done = 0
    failed = 0
    fields = ["region_id", "start", "end", "duration", "rms", "asr_fr_text", "notes"]
    for row in rows:
        if limit is not None and attempted >= limit:
            break
        if (row.get("asr_fr_text") or "").strip():
            continue
        attempted += 1
        try:
            text = _recognize_french_segment(
                recognizer,
                sr,
                wav_path,
                float(row["start"]),
                float(row["end"]),
                padding,
            )
            row["asr_fr_text"] = text
            done += 1
        except Exception as exc:
            row["notes"] = f"{row.get('notes') or ''}; fr_asr_failed:{type(exc).__name__}"
            failed += 1

    with regions_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return {"attempted": attempted, "transcribed": done, "failed": failed, "manifest": str(regions_path)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyse l'audio francais->kpele alterne.")
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO)
    parser.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--regions-manifest", type=Path, default=DEFAULT_REGIONS_MANIFEST)
    parser.add_argument("--write-regions", action="store_true")
    parser.add_argument("--transcribe-regions", action="store_true")
    parser.add_argument("--transcribe-french", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--padding", type=float, default=0.12)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audio_path = args.audio if args.audio.is_absolute() else ROOT_DIR / args.audio
    manifest_path = args.manifest if args.manifest.is_absolute() else ROOT_DIR / args.manifest
    regions_path = args.regions_manifest if args.regions_manifest.is_absolute() else ROOT_DIR / args.regions_manifest

    work_dir = args.work_dir if args.work_dir.is_absolute() else ROOT_DIR / args.work_dir
    wav_path = work_dir / "kpele_reference.wav"

    if args.transcribe_french:
        if not wav_path.exists():
            convert_to_wav(audio_path, wav_path)
        result = transcribe_french_turns(wav_path, manifest_path, args.limit, args.padding)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    if args.transcribe_regions:
        if not wav_path.exists():
            convert_to_wav(audio_path, wav_path)
        if not regions_path.exists():
            audio, sample_rate = read_wav(wav_path)
            write_regions_manifest(detect_regions(audio, sample_rate), regions_path)
        result = transcribe_regions(wav_path, regions_path, args.limit, args.padding)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return

    convert_to_wav(audio_path, wav_path)
    audio, sample_rate = read_wav(wav_path)
    regions = detect_regions(audio, sample_rate)
    if args.write_regions:
        write_regions_manifest(regions, regions_path)
        print(json.dumps({"speech_regions": len(regions), "manifest": str(regions_path)}, ensure_ascii=False, indent=2))
        return
    turns = build_turns(regions)
    write_manifest(turns, manifest_path)
    summary = {
        "audio": str(audio_path),
        "wav": str(wav_path),
        "speech_regions": len(regions),
        "fr_kpele_pairs": len(turns),
        "manifest": str(manifest_path),
        "next_step": "Use the CSV files as analysis references; the chatbot does not replay user audio.",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

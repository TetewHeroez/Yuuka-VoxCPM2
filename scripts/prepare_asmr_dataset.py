"""Cut candidate clips using the selected ASMR master's existing Japanese ASR draft."""

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import wave

from asmr_source import DEFAULT_ASMR_CONFIG, load_asmr_source
from prepare_game_dataset import (
    REVIEW_FIELDS,
    SAMPLE_RATE,
    normalize_text,
    read_csv,
    write_csv,
    write_text,
    write_wave,
)
from transcribe_asmr import has_word_outside_segment, read_window, write_json


INVENTORY_FIELDS = (
    "clip_id", "audio", "start_sample", "end_sample", "start", "end",
    "duration", "language", "text", "avg_logprob", "no_speech_prob",
    "sample_peak_dbfs", "flags", "status", "audio_sha256",
)


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_draft(profile):
    draft = profile.transcription_dir
    run = read_json(draft / "run.json")
    master = profile.working_master
    if (
        run.get("input") != master.relative_to(profile.root).as_posix()
        or run.get("input_bytes") != master.stat().st_size
        or run.get("sample_rate") != SAMPLE_RATE
        or run.get("language") != "ja"
        or run.get("vad_only")
    ):
        raise ValueError("ASR run does not identify the configured Japanese working master")
    start, end, step = (run[field] for field in ("start_sample", "end_sample", "window_samples"))
    if not (0 <= start < end and step > 0):
        raise ValueError("Invalid ASR run timing")
    seen = set()
    segments = []
    for index, begin in enumerate(range(start, end, step), 1):
        window = read_json(draft / f"window_{index:04d}.json")
        finish = min(begin + step, end)
        if (window["start"], window["end"]) != (round(begin / SAMPLE_RATE, 3), round(finish / SAMPLE_RATE, 3)):
            raise ValueError(f"ASR window {index} does not match its recorded interval")
        for segment in window["segments"]:
            clip_id = segment["segment_id"]
            if not re.fullmatch(r"asmr_[0-9]{4,}_[0-9]{3,}", clip_id) or clip_id in seen:
                raise ValueError(f"Duplicate or invalid ASR segment ID: {clip_id}")
            seen.add(clip_id)
            left = round(segment["start"] * SAMPLE_RATE)
            right = round(segment["end"] * SAMPLE_RATE)
            if not begin <= left < right <= finish or not segment["text"].strip():
                raise ValueError(f"{clip_id}: invalid segment interval or empty draft text")
            segments.append((segment, left, right))
    if not segments:
        raise ValueError("No ASR draft segments to cut")
    return run, segments


def check_previous_approvals(output, drafts, source_hash, master_hash):
    review = output / "review.csv"
    if not review.exists():
        return
    approved = {
        row["clip_id"].strip()
        for row in read_csv(review, REVIEW_FIELDS)
        if row["decision"].strip() in {"train", "val", "test"}
    }
    if not approved:
        return
    previous = read_json(output / "audit.json")
    if previous["primary_asmr_source_sha256"] != source_hash or previous["working_master_sha256"] != master_hash:
        raise ValueError("The source changed. Set the affected review decisions back to pending before segmenting.")
    before = {
        row["clip_id"]: (row["text"], int(row["start_sample"]), int(row["end_sample"]))
        for row in read_csv(output / "inventory.csv", INVENTORY_FIELDS)
    }
    after = {draft["segment_id"]: (draft["text"], start, end) for draft, start, end in drafts}
    changed = {clip for clip in approved if clip not in before or before[clip] != after.get(clip)}
    if changed:
        raise ValueError(f"{min(changed)}: approved audio boundaries or draft text changed. Review it again.")


def segment_audio(profile, output):
    import numpy as np

    run, drafts = read_draft(profile)
    source_hash = sha256(profile.primary_asmr_source)
    master_hash = sha256(profile.working_master)
    check_previous_approvals(output, drafts, source_hash, master_hash)
    wav_directory = output / "wav"
    if not wav_directory.resolve().is_relative_to(output):
        raise ValueError("Clip directory must stay under the processed ASMR directory")
    rows = []
    for draft, start, end in drafts:
        clip_id = draft["segment_id"]
        audio = read_window(profile.working_master, start, end, SAMPLE_RATE)
        if audio.size != end - start or not np.isfinite(audio).all():
            raise ValueError(f"{clip_id}: decoded samples do not match its ASR interval")
        clip = wav_directory / f"{clip_id}.wav"
        write_wave(clip, np.rint(audio * 32768).astype("<i2"))
        duration = (end - start) / SAMPLE_RATE
        flags = list(draft["flags"])
        if duration < 1:
            flags.append("under_1s")
        if duration > 30:
            flags.append("over_30s")
        if has_word_outside_segment(draft):
            flags.append("word_outside_segment")
        peak = float(np.max(np.abs(audio)))
        if peak >= 0.999:
            flags.append("near_full_scale")
        if not peak:
            flags.append("all_zero")
        rows.append({
            "clip_id": clip_id, "audio": clip.relative_to(output).as_posix(),
            "start_sample": start, "end_sample": end,
            "start": draft["start"], "end": draft["end"], "duration": duration,
            "language": run["language"], "text": draft["text"],
            "avg_logprob": draft["avg_logprob"], "no_speech_prob": draft["no_speech_prob"],
            "sample_peak_dbfs": round(20 * math.log10(peak), 2) if peak else None,
            "flags": " ".join(flags), "status": "needs_listening_review",
            "audio_sha256": sha256(clip),
        })
    write_csv(output / "inventory.csv", INVENTORY_FIELDS, rows)
    review = output / "review.csv"
    if not review.exists():
        write_csv(review, REVIEW_FIELDS, ({"clip_id": row["clip_id"]} for row in rows))
    summary = {
        "primary_asmr_source": profile.primary_asmr_source.relative_to(profile.root).as_posix(),
        "primary_asmr_source_sha256": source_hash,
        "working_master": profile.working_master.relative_to(profile.root).as_posix(),
        "working_master_sha256": master_hash,
        "transcription_dir": profile.transcription_dir.relative_to(profile.root).as_posix(),
        "asr_model": run["model"],
        "monophonic_sample_rate": SAMPLE_RATE,
        "candidates": len(rows),
        "total_clip_seconds": round(sum(row["duration"] for row in rows), 3),
        "flags": dict(Counter(flag for row in rows for flag in row["flags"].split())),
    }
    write_json(output / "audit.json", summary)
    print(json.dumps(summary, indent=2))


def export_manifests(profile, output, review_path):
    audit = read_json(output / "audit.json")
    for field in ("primary_asmr_source", "working_master"):
        path = getattr(profile, field)
        if audit[field] != path.relative_to(profile.root).as_posix() or audit[f"{field}_sha256"] != sha256(path):
            raise ValueError("Source identity changed after segmentation. Rebuild and review before exporting.")
    candidates = {row["clip_id"]: row for row in read_csv(output / "inventory.csv", INVENTORY_FIELDS)}
    splits = {"train": [], "val": [], "test": []}
    directory = output / "manifests"
    if not directory.resolve().is_relative_to(output):
        raise ValueError("Manifest directory must stay under the processed ASMR directory")
    seen_ids = set()
    seen_audio = set()
    text_splits = {}
    intervals = []
    for review in read_csv(review_path or output / "review.csv", REVIEW_FIELDS):
        clip_id = review["clip_id"].strip()
        decision = review["decision"].strip()
        if clip_id not in candidates or clip_id in seen_ids:
            raise ValueError(f"Unknown or duplicate clip ID in review: {clip_id!r}")
        seen_ids.add(clip_id)
        if decision in {"", "exclude"}:
            continue
        if decision not in splits:
            raise ValueError(f"{clip_id}: expected train, val, test, exclude, or a blank decision")
        row = candidates[clip_id]
        text = review["corrected_text"].strip() or row["text"]
        identity = normalize_text(text)
        if not identity:
            raise ValueError(f"{clip_id}: an approved transcript is required")
        if text_splits.setdefault(identity, decision) != decision:
            raise ValueError(f"{clip_id}: a repeated transcript spans training and holdout splits")
        audio = (output / row["audio"]).resolve()
        if not audio.is_relative_to(output / "wav") or sha256(audio) != row["audio_sha256"]:
            raise ValueError(f"{clip_id}: review refers to changed or invalid audio")
        if row["audio_sha256"] in seen_audio:
            raise ValueError(f"{clip_id}: another accepted clip has identical WAV bytes")
        seen_audio.add(row["audio_sha256"])
        start, end = int(row["start_sample"]), int(row["end_sample"])
        intervals.append((start, end, clip_id))
        with wave.open(str(audio), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, SAMPLE_RATE):
                raise ValueError(f"{clip_id}: expected mono PCM16 WAV at {SAMPLE_RATE} Hz")
            if wav.getnframes() != end - start:
                raise ValueError(f"{clip_id}: WAV length differs from its source interval")
        splits[decision].append({
            "audio": Path(os.path.relpath(audio, directory)).as_posix(),
            "text": text, "duration": (end - start) / SAMPLE_RATE,
        })
    if not splits["train"] or not splits["val"]:
        raise ValueError("Approve at least one train clip and one validation clip before exporting")
    intervals.sort()
    for previous, current in zip(intervals, intervals[1:]):
        if previous[1] > current[0]:
            raise ValueError(f"Overlapping source audio in accepted clips {previous[2]} and {current[2]}")
    for name, rows in splits.items():
        payload = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        write_text(directory / f"{name}.jsonl", lambda handle: handle.write(payload))
    print(json.dumps({name: len(rows) for name, rows in splits.items()}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=DEFAULT_ASMR_CONFIG)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("segment", help="Cut timestamp-aligned candidate clips for listening review")
    export = subcommands.add_parser("export", help="Create VoxCPM2 JSONL manifests from explicit review decisions")
    export.add_argument("--review", type=Path, help="Review CSV to use instead of processed/asmr/review.csv")
    args = parser.parse_args()
    try:
        profile = load_asmr_source(args.dataset_root, args.config)
        output = (profile.root / "processed" / "asmr").resolve()
        if not output.is_relative_to(profile.root / "processed"):
            raise ValueError("Processed ASMR output must stay under the dataset's processed directory")
        if args.command == "segment":
            segment_audio(profile, output)
        else:
            export_manifests(profile, output, args.review)
    except (EOFError, ImportError, KeyError, OSError, TypeError, ValueError, wave.Error) as error:
        parser.exit(1, f"ASMR preparation failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

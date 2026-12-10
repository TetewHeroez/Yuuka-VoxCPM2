"""Audit the game recordings and export VoxCPM2 manifests after listening review."""

import argparse
import csv
import hashlib
import json
import math
import os
from collections import Counter
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
import unicodedata
import wave


SAMPLE_RATE = 16_000
SILENCE_DBFS = -50
REVIEW_FIELDS = ("clip_id", "decision", "corrected_text", "notes")
INVENTORY_FIELDS = (
    "clip_id", "source", "outfit", "speaker", "language", "text", "source_sha256",
    "codec", "source_sample_rate", "source_channels", "duration", "peak_dbfs",
    "near_full_scale_pct", "frame_rms_p10_dbfs", "quiet_pct", "leading_quiet_s",
    "trailing_quiet_s", "processed_audio", "processed_duration", "flags", "status",
    "error",
)


def write_text(path, write):
    """Publish a complete CSV or JSON file even if a write is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, suffix=".tmp", encoding="utf-8", newline="", delete=False
    ) as handle:
        temp_path = Path(handle.name)
        try:
            write(handle)
            handle.close()
            temp_path.replace(path)
        finally:
            handle.close()
            temp_path.unlink(missing_ok=True)


def write_csv(path, fields, rows):
    def write(handle):
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    write_text(path, write)


def read_csv(path, required_fields):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(required_fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path} is missing required columns: {', '.join(required_fields)}")
        rows = []
        for row in reader:
            if None in row or any(row[field] is None for field in required_fields):
                raise ValueError(f"{path}:{reader.line_num}: malformed CSV row")
            rows.append(row)
        return rows


def read_transcripts(path):
    transcripts = {}
    with path.open(encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            fields = [field.strip() for field in line.split("|", 3)]
            if len(fields) != 4 or not all(fields):
                raise ValueError(f"{path}:{line_number}: expected audio|speaker|language|text")
            path_field, speaker, language, transcript = fields
            relative = PurePosixPath(path_field.replace("\\", "/"))
            if relative.parts[:1] != ("audios",) or ".." in relative.parts:
                raise ValueError(f"{path}:{line_number}: expected a path under audios/")
            clip_id = relative.as_posix()
            if clip_id in transcripts:
                raise ValueError(f"{path}:{line_number}: duplicate mapping for {clip_id}")
            transcripts[clip_id] = (speaker, language, transcript)
    return transcripts


def write_wave(path, mono):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temp_path = Path(handle.name)
    try:
        with wave.open(str(temp_path), "wb") as output:
            output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            output.writeframes(mono.astype("<i2", copy=False).tobytes())
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def scan_audio(path, destination):
    import av
    import numpy as np

    with av.open(str(path)) as container:
        if not container.streams.audio:
            raise ValueError("No audio stream")
        stream = container.streams.audio[0]
        rate = stream.sample_rate
        channels = stream.channels
        codec = stream.codec_context.name
        native_format = av.AudioResampler(format="fltp", layout=stream.layout.name, rate=rate)
        model_format = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        native_frames = []
        model_frames = []
        for decoded in container.decode(stream):
            native_frames.extend(frame.to_ndarray() for frame in native_format.resample(decoded))
            model_frames.extend(frame.to_ndarray().ravel() for frame in model_format.resample(decoded))
        native_frames.extend(frame.to_ndarray() for frame in native_format.resample(None))
        model_frames.extend(frame.to_ndarray().ravel() for frame in model_format.resample(None))
    if not native_frames or not model_frames:
        raise ValueError("Audio stream has no decoded samples")

    samples = np.concatenate(native_frames, axis=1)
    if not np.isfinite(samples).all():
        raise ValueError("Audio has non-finite samples")
    converted = np.concatenate(model_frames)
    duration = samples.shape[1] / rate
    power = np.mean(np.square(samples), axis=0)
    starts = np.arange(0, power.size, max(1, rate // 50))
    lengths = np.diff(starts, append=power.size)
    rms = np.sqrt(np.add.reduceat(power, starts) / lengths)
    quiet = rms < 10 ** (SILENCE_DBFS / 20)
    active = np.flatnonzero(~quiet)
    active_start = starts[active[0]] if active.size else power.size
    active_end = starts[active[-1]] + lengths[active[-1]] if active.size else 0
    near_full_scale = 100 * np.mean(np.abs(samples) >= 0.999)

    def dbfs(value):
        return round(20 * math.log10(max(1e-6, float(value))), 2)

    flags = []
    if duration < 1:
        flags.append("under_1s")
    if duration > 30:
        flags.append("over_30s")
    if not active.size:
        flags.append("all_quiet")
    elif (power.size - active_end) / rate > 0.5:
        flags.append("trailing_quiet_over_0.5s")
    if near_full_scale:
        flags.append("near_full_scale")

    write_wave(destination, converted)
    return {
        "codec": codec, "source_sample_rate": rate, "source_channels": channels,
        "duration": round(duration, 6), "peak_dbfs": dbfs(np.max(np.abs(samples))),
        "near_full_scale_pct": round(float(near_full_scale), 6),
        "frame_rms_p10_dbfs": dbfs(np.percentile(rms, 10)),
        "quiet_pct": round(100 * int(lengths[quiet].sum()) / power.size, 3),
        "leading_quiet_s": round(active_start / rate, 3),
        "trailing_quiet_s": round((power.size - active_end) / rate, 3),
        "processed_duration": round(converted.size / SAMPLE_RATE, 6),
        "flags": ";".join(flags),
    }


def audit(dataset):
    import av

    game = dataset / "raw" / "game"
    audio_root = game / "Hayase_Yuuka_JP"
    output = dataset / "processed" / "game"
    transcripts = read_transcripts(game / "Hayase_Yuuka_JP.list")
    audio_paths = sorted((audio_root / "audios").rglob("*.ogg"))
    if not audio_paths:
        raise ValueError(f"No OGG files found in {audio_root / 'audios'}")

    records = []
    for source in audio_paths:
        clip_id = source.relative_to(audio_root).as_posix()
        processed = output / "wav" / Path(clip_id).relative_to("audios").with_suffix(".wav")
        speaker, language, transcript = transcripts.get(clip_id, ("", "", ""))
        row = {
            "clip_id": clip_id, "source": source.relative_to(dataset).as_posix(),
            "outfit": PurePosixPath(clip_id).parts[1], "speaker": speaker,
            "language": language, "text": transcript,
        }
        try:
            with source.open("rb") as handle:
                row["source_sha256"] = hashlib.file_digest(handle, "sha256").hexdigest()
            row.update(scan_audio(source, processed))
            row["processed_audio"] = processed.relative_to(dataset).as_posix()
            if not transcript:
                row["status"] = "needs_transcript"
            elif row["flags"]:
                row["status"] = "needs_audio_review"
            else:
                row["status"] = "needs_listening_review"
        except (OSError, ValueError, av.FFmpegError) as error:
            row.update(status="decode_or_write_error", error=str(error))
        records.append(row)

    found = {row["clip_id"] for row in records}
    missing = sorted(transcripts.keys() - found)
    summary = {
        "recordings": len(records), "transcript_mappings": len(transcripts),
        "mapped_recordings": len(found & transcripts.keys()),
        "unmapped_recordings": len(found - transcripts.keys()), "mapped_paths_missing": missing,
        "processed_recordings": sum(bool(row.get("processed_audio")) for row in records),
        "source_audio_seconds": round(sum(row.get("duration", 0) for row in records), 3),
        "source_sample_rates": dict(Counter(row["source_sample_rate"] for row in records if "source_sample_rate" in row)),
        "processed_audio_sample_rate": SAMPLE_RATE, "quiet_threshold_dbfs": SILENCE_DBFS,
        "statuses": dict(Counter(row["status"] for row in records)),
        "flags": dict(Counter(flag for row in records for flag in row.get("flags", "").split(";") if flag)),
        "outfits": dict(Counter(row["outfit"] for row in records)),
    }
    write_csv(output / "inventory.csv", INVENTORY_FIELDS, records)
    write_text(output / "audit.json", lambda handle: json.dump(summary, handle, indent=2))
    review = output / "review.csv"
    if not review.exists():
        write_csv(review, REVIEW_FIELDS, ())
    print(json.dumps(summary, indent=2))
    return int(bool(missing) or bool(summary["statuses"].get("decode_or_write_error")))


def normalize_text(text):
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def reviewed_rows(dataset, output, review_path):
    inventory = {row["clip_id"]: row for row in read_csv(output / "inventory.csv", INVENTORY_FIELDS)}
    reviewed = {}
    seen_text = {}
    seen_audio = {}
    for review in read_csv(review_path, REVIEW_FIELDS):
        clip_id = review["clip_id"].strip()
        decision = review["decision"].strip()
        if clip_id not in inventory or clip_id in reviewed:
            raise ValueError(f"Unknown or duplicate reviewed clip: {clip_id!r}")
        if decision not in {"eligible", "reference", "evaluation", "exclude"}:
            raise ValueError(f"{clip_id}: expected eligible, reference, evaluation, or exclude")
        reviewed[clip_id] = (decision, None)
        if decision == "exclude":
            continue

        row = inventory[clip_id]
        text = review["corrected_text"].strip() or row["text"]
        normalized = normalize_text(text)
        if not normalized:
            raise ValueError(f"{clip_id}: a verified transcript is required")
        if row["language"] not in {"", "ja", "jp"}:
            raise ValueError(f"{clip_id}: unexpected language {row['language']!r} for game corpus")
        if not row["processed_audio"] or not row["source_sha256"]:
            raise ValueError(f"{clip_id}: has no successfully prepared audio")
        audio = dataset / row["processed_audio"]
        with wave.open(str(audio), "rb") as wav:
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, SAMPLE_RATE):
                raise ValueError(f"{clip_id}: expected mono PCM16 WAV at {SAMPLE_RATE} Hz")
            if not wav.getnframes():
                raise ValueError(f"{clip_id}: processed WAV is empty")
            duration = round(wav.getnframes() / SAMPLE_RATE, 6)

        earlier_clip = seen_audio.setdefault(row["source_sha256"], clip_id)
        if earlier_clip != clip_id:
            raise ValueError(f"Identical source bytes for {clip_id} and {earlier_clip}; approve one")
        earlier_decision = seen_text.setdefault(normalized, decision)
        if earlier_decision != decision:
            raise ValueError(f"{clip_id}: same normalized transcript has different review decisions")
        reviewed[clip_id] = (decision, {"audio": audio, "text": text, "duration": duration})
    return reviewed


def export(dataset, review_path, seed):
    output = dataset / "processed" / "game"
    directory = output / "manifests"
    reviewed = reviewed_rows(dataset, output, review_path or output / "review.csv")
    grouped = {}
    splits = {"train": [], "val": [], "test": []}
    references = []
    for decision, row in reviewed.values():
        if decision == "eligible":
            grouped.setdefault(normalize_text(row["text"]), []).append(row)
        elif decision == "evaluation":
            splits["test"].append(row)
        elif decision == "reference":
            references.append(row)

    # Hold out identical normalized transcripts as a group and use a seed-stable order.
    order = sorted(grouped, key=lambda text: (hashlib.sha256(f"{seed}:{text}".encode()).digest(), text))
    has_explicit_test = bool(splits["test"])
    minimum = 2 if has_explicit_test else 3
    if len(order) < minimum:
        raise ValueError(f"Need at least {minimum} distinct eligible transcripts for nonempty splits")
    holdout = max(1, len(order) // 10)
    for index, key in enumerate(order):
        if index < holdout:
            split = "val"
        elif not has_explicit_test and index < 2 * holdout:
            split = "test"
        else:
            split = "train"
        splits[split].extend(grouped[key])

    def portable(row):
        relative = Path(os.path.relpath(row["audio"], directory)).as_posix()
        return {**row, "audio": relative}

    for split, rows in splits.items():
        payload = "".join(json.dumps(portable(row), ensure_ascii=False) + "\n" for row in rows)
        write_text(directory / f"{split}.jsonl", lambda handle: handle.write(payload))
    write_text(directory / "references.json", lambda handle: json.dump(
        [portable(row) for row in references], handle, ensure_ascii=False, indent=2
    ))
    print(json.dumps({**{split: len(rows) for split, rows in splits.items()}, "references": len(references)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data"))
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("audit", help="Validate list paths, inspect audio, and write separate WAV copies")
    export_parser = subcommands.add_parser("export", help="Create manifests from explicit review decisions")
    export_parser.add_argument("--review", type=Path, help="CSV path (default: dataset processed/game/review.csv)")
    export_parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        if args.command == "audit":
            return audit(args.dataset_root)
        export(args.dataset_root, args.review, args.seed)
    except (EOFError, ImportError, OSError, ValueError, wave.Error) as error:
        parser.exit(1, f"Dataset preparation failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

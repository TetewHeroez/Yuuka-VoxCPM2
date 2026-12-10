"""Find matching dialogue windows in two versions of the Yuuka ASMR recording."""

import argparse
import csv
import hashlib
import json
import os
import unicodedata
from pathlib import Path

import av
import numpy as np


ALIGN_RATE = 16_000
CONTEXT_SECONDS = 0.25
ANCHOR_SECONDS = 1.25
MIN_CORRELATION = 0.90
MAX_LAG_SPREAD_SECONDS = 0.002


def audio_duration(path):
    with av.open(str(path)) as audio:
        stream = audio.streams.audio[0]
        if stream.start_time != 0 or stream.duration is None:
            raise ValueError(f"Expected a zero-based audio timeline with known duration in {path}.")
        return float(stream.duration * stream.time_base)


def read_native_audio(path, start, end):
    """Decode a bounded slice by timestamp, preserving sample rate and channels."""
    with av.open(str(path)) as audio:
        stream = audio.streams.audio[0]
        rate = stream.sample_rate
        layout = stream.layout.name
        first = round(start * rate)
        last = round(end * rate)
        cursor = first
        audio.seek(int(max(0, start - 0.35) / stream.time_base), stream=stream, backward=True)
        parts = []
        native_float = av.AudioResampler(format="fltp", layout=layout, rate=rate)
        for decoded in audio.decode(stream):
            for frame in native_float.resample(decoded):
                frame_start = round(frame.pts * frame.time_base * rate)
                frame_end = frame_start + frame.samples
                if frame_end <= cursor:
                    continue
                if frame_start > cursor:
                    raise ValueError(f"Timestamp gap in {path} at {cursor / rate:.6f} s.")
                copy_end = min(last, frame_end)
                parts.append(frame.to_ndarray()[:, cursor - frame_start : copy_end - frame_start])
                cursor = copy_end
                if cursor == last:
                    return np.concatenate(parts, axis=1), rate, layout
    raise ValueError(f"Audio in {path} ended before {end:.6f} s.")


def mono_for_alignment(path, start, end):
    samples, rate, layout = read_native_audio(path, start, end)
    frame = av.AudioFrame.from_ndarray(samples, format="fltp", layout=layout)
    frame.sample_rate = rate
    resampler = av.AudioResampler(format="fltp", layout="mono", rate=ALIGN_RATE)
    frames = [*resampler.resample(frame), *resampler.resample(None)]
    return np.concatenate([result.to_ndarray().ravel() for result in frames])


def strongest_match(reference, search):
    """Find the most similar reference-length interval by Pearson correlation."""
    reference = reference.astype(np.float64)
    reference -= reference.mean()
    reference_power = float(reference @ reference)
    search = search.astype(np.float64)
    length = reference.size
    if reference_power <= 1e-12 or search.size < length:
        raise ValueError("Alignment needs a non-silent reference and a longer search region.")
    cumulative = np.r_[0.0, np.cumsum(search)]
    squared = np.r_[0.0, np.cumsum(search * search)]
    means = (cumulative[length:] - cumulative[:-length]) / length
    power = squared[length:] - squared[:-length] - length * means**2
    fft_size = 1 << (length + search.size - 2).bit_length()
    dot = np.fft.irfft(
        np.fft.rfft(search, fft_size) * np.fft.rfft(reference[::-1], fft_size), fft_size
    )[length - 1 : search.size]
    correlation = dot / np.sqrt(np.maximum(power, 1e-12) * reference_power)
    index = int(np.argmax(correlation))
    return index, min(1.0, float(correlation[index]))


def check_candidate(old, new, review, search_radius):
    start = round(float(review["start"]) - CONTEXT_SECONDS, 6)
    end = round(float(review["end"]) + CONTEXT_SECONDS, 6)
    reference = mono_for_alignment(old, start, end)
    search_origin = start - search_radius
    search = mono_for_alignment(new, search_origin, end + search_radius)
    index, correlation = strongest_match(reference, search)
    if correlation < MIN_CORRELATION:
        return None

    # Confirm the beginning, middle, and end align at the same local offset.
    anchors = []
    anchor_samples = round(ANCHOR_SECONDS * ALIGN_RATE)
    for offset in (0, (reference.size - anchor_samples) // 2, reference.size - anchor_samples):
        anchor = reference[offset : offset + anchor_samples]
        peak, score = strongest_match(anchor, search[offset : offset + anchor_samples + search.size - reference.size])
        anchors.append({
            "at_old": round(start + offset / ALIGN_RATE, 6),
            "lag_ms": round(1000 * (peak / ALIGN_RATE - search_radius), 4),
            "correlation": round(score, 6),
        })
    lag_spread_ms = max(a["lag_ms"] for a in anchors) - min(a["lag_ms"] for a in anchors)
    if (
        min(a["correlation"] for a in anchors) < MIN_CORRELATION
        or lag_spread_ms > 1000 * MAX_LAG_SPREAD_SECONDS
    ):
        return None

    new_start = search_origin + index / ALIGN_RATE
    return {
        "old_start": start,
        "old_end": end,
        "new_start": round(new_start, 6),
        "new_end": round(new_start + end - start, 6),
        "duration": round(end - start, 6),
        "review_segment_id": review["segment_id"],
        "waveform_correlation": round(correlation, 6),
        "lag_ms": round(1000 * (new_start - start), 4),
        "anchor_lag_spread_ms": round(lag_spread_ms, 4),
        "anchors": anchors,
    }


def find_pairs(old, new, review_path, count, search_radius):
    durations = {"old": audio_duration(old), "new": audio_duration(new)}
    overlap = min(durations.values())
    with review_path.open(encoding="utf-8-sig", newline="") as file:
        reviews = [
            row for row in csv.DictReader(file)
            if not row["flags"]
            and len(row["text"]) >= 12
            and float(row["avg_logprob"]) > -0.50
            and 3.5 <= float(row["end"]) - float(row["start"]) <= 10.0
            and float(row["start"]) > search_radius + CONTEXT_SECONDS
            and float(row["end"]) < overlap - search_radius - CONTEXT_SECONDS
        ]

    pairs = []
    stratum = overlap / count
    for number in range(count):
        center = (number + 0.5) * stratum
        candidates = [
            row for row in reviews if number * stratum <= float(row["start"]) < (number + 1) * stratum
        ]
        for row in sorted(candidates, key=lambda item: abs(float(item["start"]) - center)):
            try:
                pair = check_candidate(old, new, row, search_radius)
            except ValueError:
                continue
            if pair is not None:
                pairs.append({"id": f"p{len(pairs) + 1:02d}", **pair})
                break
    if len(pairs) < 3:
        raise ValueError(f"Only {len(pairs)} dialogue windows passed waveform alignment.")
    return {
        "sources": {
            side: {"path": path.as_posix(), "duration": durations[side]}
            for side, path in (("old", old), ("new", new))
        },
        "review": review_path.as_posix(),
        "alignment_sample_rate": ALIGN_RATE,
        "context_seconds": CONTEXT_SECONDS,
        "anchor_seconds": ANCHOR_SECONDS,
        "minimum_correlation": MIN_CORRELATION,
        "maximum_anchor_lag_spread_ms": 1000 * MAX_LAG_SPREAD_SECONDS,
        "search_radius_seconds": search_radius,
        "pairs": pairs,
    }


def normalize_transcript(text):
    return "".join(
        char for char in unicodedata.normalize("NFKC", text)
        if not unicodedata.category(char).startswith(("P", "Z")) and not char.isspace()
    )


def edit_distance(left, right):
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        row = [i]
        for j, b in enumerate(right, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = row
    return previous[-1]


def source_hashes(sources):
    hashes = {}
    for side, path in sources.items():
        with path.open("rb") as file:
            hashes[side] = hashlib.file_digest(file, "sha256").hexdigest()
    return hashes


def verify_dialogue(result, model_name, threads):
    """Transcribe each side independently with a cached ASR model."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from detect_asmr_speech import detect_speech
    from faster_whisper import WhisperModel

    sources = {side: Path(info["path"]) for side, info in result["sources"].items()}
    hashes = source_hashes(sources)
    model = WhisperModel(model_name, device="cpu", compute_type="int8", cpu_threads=threads, local_files_only=True)
    checked = []
    for pair in result["pairs"]:
        transcripts = {}
        for side, path in sources.items():
            waveform = mono_for_alignment(path, pair[f"{side}_start"], pair[f"{side}_end"])
            segments, _ = model.transcribe(
                waveform, language="ja", task="transcribe", beam_size=3, temperature=0.0,
                condition_on_previous_text=False, vad_filter=False,
            )
            segments = list(segments)
            text = "".join(segment.text for segment in segments).strip()
            candidates = detect_speech(waveform)
            transcripts[side] = {
                "text": text,
                "normalized": normalize_transcript(text),
                "vad_speech_seconds": round(sum(item["end"] - item["start"] for item in candidates) / ALIGN_RATE, 3),
                "max_no_speech_prob": round(max((item.no_speech_prob for item in segments), default=1), 5),
                "min_avg_logprob": round(min((item.avg_logprob for item in segments), default=-8), 5),
            }
        left, right = (transcripts[side]["normalized"] for side in ("old", "new"))
        edits = edit_distance(left, right)
        similarity = round(1 - edits / max(1, len(left), len(right)), 6)
        checked.append({
            "id": pair["id"],
            "transcriptions": transcripts,
            "both_nonempty": bool(left and right),
            "normalized_exact_match": bool(left and right and left == right),
            "normalized_edit_distance": edits,
            "character_similarity": similarity,
        })
        print(f"{pair['id']}: ASR character similarity {similarity:.3f}", flush=True)
    if source_hashes(sources) != hashes:
        raise RuntimeError("Source hashes changed during dialogue verification.")
    return {
        "model": model_name,
        "device": "CPU int8",
        "language": "ja",
        "beam_size": 3,
        "sources_sha256": hashes,
        "normalization": "Unicode NFKC; remove punctuation, separators, and whitespace",
        "pairs": checked,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=Path("data/raw/asmr/Yuuka_ASMR.m4a"))
    parser.add_argument("--new", type=Path, default=Path("data/raw/asmr/Yuuka_ASMR_BV18_p1.m4a"))
    parser.add_argument("--review", type=Path, default=Path("data/transcripts/asmr/master_vad_asr/review.csv"))
    parser.add_argument("--output", type=Path, default=Path("experiments/audio_source_comparison/alignment.json"))
    parser.add_argument("--pairs", type=int, choices=(3, 4, 5), default=5)
    parser.add_argument("--search-radius", type=float, default=0.25)
    parser.add_argument("--verify-dialogue", action="store_true", help="Run offline CPU ASR and save dialogue_verification.json.")
    parser.add_argument("--asr-model", default="medium", help="Cached faster-whisper model name or local directory.")
    parser.add_argument("--asr-threads", type=int, default=6)
    args = parser.parse_args()
    if not 0 < args.search_radius <= 60:
        parser.error("--search-radius must be between 0 and 60 seconds.")
    if args.asr_threads < 1:
        parser.error("--asr-threads must be at least 1.")
    inputs = (args.old, args.new, args.review)
    evidence = args.output.with_name("dialogue_verification.json")
    outputs = (args.output, evidence) if args.verify_dialogue else (args.output,)
    if len({path.resolve() for path in (*inputs, *outputs)}) != len(inputs) + len(outputs):
        parser.error("The output must be separate from all input files.")
    for output in outputs:
        if output.exists() and any(output.samefile(path) for path in inputs):
            parser.error("The output must be separate from all input files.")
    result = find_pairs(args.old, args.new, args.review, args.pairs, args.search_radius)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for pair in result["pairs"]:
        print(f"{pair['id']}: {pair['old_start']:.3f} s, {pair['new_start']:.3f} s, r={pair['waveform_correlation']:.4f}")
    if args.verify_dialogue:
        verified = verify_dialogue(result, args.asr_model, args.asr_threads)
        evidence.write_text(json.dumps(verified, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

"""Create resumable CPU drafts on the master WAV timebase."""

import argparse
import csv
import json
import math
import os
import tempfile
from contextlib import contextmanager
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from yuuka.data.sources import DEFAULT_ASMR_CONFIG, load_asmr_source


REVIEW_VERSION = 2
SAMPLE_RATE = 16000


def get_vad_options():
    from faster_whisper.vad import VadOptions
    return VadOptions(threshold=0.35, min_speech_duration_ms=250,
                      min_silence_duration_ms=600, speech_pad_ms=300,
                      max_speech_duration_s=20)


def detect_speech(audio):
    from faster_whisper.vad import get_speech_timestamps
    return get_speech_timestamps(audio, vad_options=get_vad_options(), sampling_rate=16000)


def vad_main():
    parser = argparse.ArgumentParser(description="Detect speech in a local ASMR sample.")
    parser.add_argument('--input', type=Path, default=Path('data/samples/Yuuka_ASMR_test.wav'))
    parser.add_argument('--output', type=Path, default=Path('data/transcripts/asmr/vad_candidates.csv'))
    parser.add_argument('--offset', type=float, default=300.0)
    args = parser.parse_args()
    from faster_whisper.audio import decode_audio
    segments = detect_speech(decode_audio(str(args.input), sampling_rate=16000))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['segment_id','sample_start','sample_end','asmr_start','asmr_end','duration','status'])
        for i, seg in enumerate(segments, 1):
            start, end = seg['start']/16000, seg['end']/16000
            writer.writerow([f'asmr_{i:04d}', round(start,3), round(end,3), round(start+args.offset,3),
                             round(end+args.offset,3), round(end-start,3), 'needs_review'])
    print(f'Detected {len(segments)} candidate speech segments.')
    print(f'Saved to: {args.output}')


def __getattr__(name):
    if name == 'OPTIONS':
        return get_vad_options()
    raise AttributeError(name)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=Path("data"))
    parser.add_argument("--config", type=Path, default=DEFAULT_ASMR_CONFIG, help="ASMR source configuration")
    parser.add_argument("--input", type=Path, help="Override the working WAV from the ASMR configuration")
    parser.add_argument("--output-dir", type=Path, required=True, help="Draft directory under the dataset root")
    parser.add_argument("--start", type=float, default=0, help="Start in master WAV seconds")
    parser.add_argument("--end", type=float, help="End in master WAV seconds, defaults to EOF")
    parser.add_argument("--window-seconds", type=int, default=120)
    parser.add_argument("--model", default="medium", help="Cached model name or local model directory")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--beam-size", type=int, default=1)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--vad-only", action="store_true", help="Find speech candidates without loading an ASR model")
    modes.add_argument("--vad-filter", action="store_true", help="Only transcribe VAD-detected regions, which may miss whispers")
    return parser.parse_args()


def read_window(source, start, end, rate):
    import av
    import numpy as np

    audio = np.empty(end - start, dtype=np.int16)
    with av.open(str(source)) as container:
        stream = container.streams.audio[0]
        # Start before the window to let the resampling filter settle.
        seek_seconds = max(0, start / rate - 0.1)
        container.seek(int(seek_seconds / stream.time_base), stream=stream, backward=True)
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)

        def frames():
            for frame in container.decode(stream):
                yield from resampler.resample(frame)
            yield from resampler.resample(None)

        cursor = start
        for frame in frames():
            frame_start = round(frame.pts * frame.time_base * rate)
            frame_end = frame_start + frame.samples
            if frame_end <= cursor:
                continue
            if frame_start > cursor:
                raise ValueError(f"Gap decoding {source} at {cursor / rate:.3f} s")
            copy_end = min(end, frame_end)
            audio[cursor - start : copy_end - start] = frame.to_ndarray()[
                0, cursor - frame_start : copy_end - frame_start
            ]
            cursor = copy_end
            if cursor == end:
                return audio.astype(np.float32) / 32768
        raise ValueError(f"Audio ended early at {cursor / rate:.3f} s in {source}")


def draft_segments(model, audio, speech, origin, end, rate, options):
    if model is None or (options.vad_filter and not speech):
        return []

    from yuuka.data.transcription import get_vad_options
    OPTIONS = get_vad_options()

    segments, _ = model.transcribe(
        audio,
        language="ja",
        task="transcribe",
        beam_size=options.beam_size,
        temperature=0.0,
        vad_filter=options.vad_filter,
        vad_parameters=OPTIONS,
        condition_on_previous_text=False,
        word_timestamps=True,
    )

    def master_time(seconds):
        return round(min(end, max(origin, origin + seconds)), 3)

    drafts = []
    for segment in segments:
        start_seconds = master_time(segment.start)
        end_seconds = master_time(segment.end)
        if start_seconds >= end_seconds or not segment.text.strip():
            continue
        words = [
            {
                "text": word.word,
                "start": master_time(word.start),
                "end": master_time(word.end),
                "probability": round(word.probability, 4),
            }
            for word in segment.words or []
        ]
        overlaps_vad = any(
            origin + chunk["start"] / rate < end_seconds
            and start_seconds < origin + chunk["end"] / rate
            for chunk in speech
        )
        flags = []
        if not overlaps_vad:
            flags.append("no_vad_overlap")
        if start_seconds - origin < 0.5 or end - end_seconds < 0.5:
            flags.append("window_boundary")
        if end_seconds - start_seconds > 20:
            flags.append("long_segment")
        if segment.no_speech_prob >= 0.6:
            flags.append("high_no_speech_score")
        if not words or any(word["end"] <= word["start"] for word in words):
            flags.append("word_timing_needs_review")
        drafts.append({
            "start": start_seconds,
            "end": end_seconds,
            "text": segment.text.strip(),
            "avg_logprob": round(segment.avg_logprob, 4),
            "no_speech_prob": round(segment.no_speech_prob, 4),
            "words": words,
            "status": "needs_review",
            "flags": flags,
        })
    return drafts


@contextmanager
def atomic_text(path, encoding="utf-8"):
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, suffix=".tmp", encoding=encoding, newline="", delete=False
        ) as stream:
            temporary = Path(stream.name)
            yield stream
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, payload):
    with atomic_text(path) as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def has_word_outside_segment(segment):
    return any(
        word["start"] < segment["start"] or word["end"] > segment["end"]
        for word in segment["words"]
    )


def write_review(output, windows):
    with atomic_text(output / "review.csv", encoding="utf-8-sig") as stream:
        fields = ["segment_id", "start", "end", "status", "flags", "text", "avg_logprob", "no_speech_prob"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for window in windows:
            for segment in window["segments"]:
                row = {key: segment[key] for key in fields}
                flags = list(segment["flags"])
                if has_word_outside_segment(segment):
                    flags.append("word_outside_segment")
                if segment["no_speech_prob"] >= 0.6 and "high_no_speech_score" not in flags:
                    flags.append("high_no_speech_score")
                row["flags"] = " ".join(flags)
                writer.writerow(row)


def write_candidates(output, candidates):
    with atomic_text(output / "vad_candidates.csv", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["candidate_id", "start", "end", "duration", "status"])
        for number, candidate in enumerate(candidates, 1):
            start, end = candidate["start"], candidate["end"]
            writer.writerow([f"vad_{number:04d}", start, end, round(end - start, 3), "needs_review"])


def run(options):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import av
    from faster_whisper import WhisperModel
    OPTIONS = get_vad_options()

    root = options.dataset_root.resolve()
    if options.input is None:
        selection = load_asmr_source(root, options.config)
        if not selection.primary_asmr_source.is_file():
            raise FileNotFoundError(f"Missing configured ASMR source: {selection.primary_asmr_source}")
        source = selection.working_master
    else:
        source = (root / options.input).resolve()
    output = (root / options.output_dir).resolve()
    if not source.is_relative_to(root) or not output.is_relative_to(root):
        raise ValueError("Input and output must be inside the dataset root")
    if output.is_relative_to(root / "raw") or output == root:
        raise ValueError("Use a draft output directory outside raw data")
    if source.suffix.lower() != ".wav":
        raise ValueError("Use the working master WAV as the timestamp source")
    if min(options.window_seconds, options.threads, options.beam_size) < 1:
        raise ValueError("Window length, threads, and beam size must be positive")
    if not math.isfinite(options.start) or (options.end is not None and not math.isfinite(options.end)):
        raise ValueError("Start and end must be finite")

    with av.open(str(source)) as container:
        stream = container.streams.audio[0]
        if stream.duration is None or stream.start_time not in (0, None):
            raise ValueError("The master must have known duration and start at zero")
        duration = int(stream.duration * stream.time_base * SAMPLE_RATE)

    start = round(options.start * SAMPLE_RATE)
    end = duration if options.end is None else round(options.end * SAMPLE_RATE)
    if not 0 <= start < end <= duration:
        raise ValueError(f"Expected 0 <= start < end <= {duration / SAMPLE_RATE:.3f} s")
    step = options.window_seconds * SAMPLE_RATE
    output.mkdir(parents=True, exist_ok=True)
    source_info = source.stat()
    config = {
        "format_version": 1,
        "input": source.relative_to(root).as_posix(),
        "input_bytes": source_info.st_size,
        "input_mtime_ns": source_info.st_mtime_ns,
        "start_sample": start,
        "end_sample": end,
        "window_samples": step,
        "sample_rate": SAMPLE_RATE,
        "language": "ja",
        "faster_whisper": version("faster-whisper"),
        "vad_only": options.vad_only,
        "vad_filter": options.vad_filter,
        "vad_options": asdict(OPTIONS),
        "model": None if options.vad_only else options.model,
        "compute_type": "int8",
        "beam_size": options.beam_size,
    }
    config_path = output / "run.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Draft directory belongs to a different run. Choose another output directory.")
    else:
        if any(output.iterdir()):
            raise ValueError("Use an empty directory for a new draft")
        write_json(config_path, config)

    windows = []
    model = None
    new_windows = False
    for number, begin in enumerate(range(start, end, step), 1):
        finish = min(begin + step, end)
        window_file = output / f"window_{number:04d}.json"
        if window_file.exists():
            windows.append(json.loads(window_file.read_text(encoding="utf-8")))
            continue
        new_windows = True
        origin = begin / SAMPLE_RATE
        endpoint = finish / SAMPLE_RATE
        audio = read_window(source, begin, finish, SAMPLE_RATE)
        speech = detect_speech(audio)
        if model is None and not options.vad_only and (speech or not options.vad_filter):
            model = WhisperModel(
                options.model, device="cpu", compute_type="int8", local_files_only=True,
                cpu_threads=options.threads,
            )
        segments = draft_segments(model, audio, speech, origin, endpoint, SAMPLE_RATE, options)
        for index, segment in enumerate(segments, 1):
            segment["segment_id"] = f"asmr_{number:04d}_{index:03d}"
        window = {
            "start": round(origin, 3),
            "end": round(endpoint, 3),
            "vad_candidates": [
                {
                    "start": round((begin + candidate["start"]) / SAMPLE_RATE, 3),
                    "end": round((begin + candidate["end"]) / SAMPLE_RATE, 3),
                }
                for candidate in speech
            ],
            "segments": segments,
        }
        write_json(window_file, window)
        windows.append(window)
        print(f"{origin:.3f} to {endpoint:.3f} s: {len(speech)} VAD, {len(segments)} ASR", flush=True)

    candidates = [candidate for window in windows for candidate in window["vad_candidates"]]
    segments = [segment for window in windows for segment in window["segments"]]
    stats = {
        "review_version": REVIEW_VERSION,
        "windows": len(windows),
        "start": windows[0]["start"],
        "end": windows[-1]["end"],
        "vad_candidates": len(candidates),
        "vad_seconds": round(sum(candidate["end"] - candidate["start"] for candidate in candidates), 3),
        "segments_needing_review": len(segments),
        "segments_with_words_outside_boundaries": sum(has_word_outside_segment(segment) for segment in segments),
    }
    summary_path = output / "summary.json"
    previous_stats = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    if new_windows or previous_stats.get("review_version") != REVIEW_VERSION or not (output / "review.csv").exists():
        write_review(output, windows)
    if new_windows or not (output / "vad_candidates.csv").exists():
        write_candidates(output, candidates)
    if previous_stats != stats:
        write_json(summary_path, stats)
    print(f"Draft and review sheet saved to {output}")




def main():
    try:
        run(arguments())
    except (ImportError, OSError, ValueError) as error:
        raise SystemExit(str(error))

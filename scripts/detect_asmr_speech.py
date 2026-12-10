
from pathlib import Path
import csv

from faster_whisper.audio import decode_audio
from faster_whisper.vad import VadOptions, get_speech_timestamps

# Input sampel berasal dari menit 05:00 ASMR asli
INPUT = Path("data/samples/Yuuka_ASMR_test.wav")
OUTPUT = Path("data/transcripts/asmr/vad_candidates.csv")

SAMPLE_RATE = 16000
OFFSET_SECONDS = 300.0

OPTIONS = VadOptions(
    threshold=0.35,
    min_speech_duration_ms=250,
    min_silence_duration_ms=600,
    speech_pad_ms=300,
    max_speech_duration_s=20,
)

def detect_speech(audio):
    return get_speech_timestamps(audio, vad_options=OPTIONS, sampling_rate=SAMPLE_RATE)


def main():
    audio = decode_audio(str(INPUT), sampling_rate=SAMPLE_RATE)
    segments = detect_speech(audio)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "segment_id",
            "sample_start",
            "sample_end",
            "asmr_start",
            "asmr_end",
            "duration",
            "status",
        ])

        for i, seg in enumerate(segments, 1):
            start = seg["start"] / SAMPLE_RATE
            end = seg["end"] / SAMPLE_RATE
            writer.writerow([
                f"asmr_{i:04d}",
                round(start, 3),
                round(end, 3),
                round(start + OFFSET_SECONDS, 3),
                round(end + OFFSET_SECONDS, 3),
                round(end - start, 3),
                "needs_review",
            ])

    print(f"Detected {len(segments)} candidate speech segments.")
    print(f"Saved to: {OUTPUT}")


if __name__ == "__main__":
    main()

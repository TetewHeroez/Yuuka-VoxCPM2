"""Preview or generate JP/ID WAVs using a local VoxCPM2 model."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from voxcpm2_runtime import (
    VOXCPM2_SAMPLE_RATE,
    VOXCPM_VERSION,
    check_cuda_device,
    check_local_model,
    check_voxcpm_version,
    json_object,
    sha256_file,
)


STYLES = {
    "neutral": "",
    "calm_explanatory": "Calm and gentle explanatory speech at a moderate pace",
    "serious": "Serious and composed delivery with deliberate pacing",
    "curious": "Curious and interested tone with questioning intonation",
    "surprised": "Surprised reaction with expressive intonation",
    "embarrassed": "Slightly shy and embarrassed delivery",
    "tsundere": "Playfully annoyed delivery with a slightly embarrassed tone",
    "excited": "Excited and energetic delivery",
}
LANGUAGES = ("ja", "id")


@dataclass(frozen=True)
class Generation:
    language: str
    text: str
    style: str
    style_instruction: str
    seed: int
    output: Path
    id: str | None = None


def make_generation(
    *,
    language: str,
    text: str,
    style: str,
    seed: int,
    output: Path,
    sample_id: str | None = None,
    style_instruction: str | None = None,
) -> Generation:
    if language not in LANGUAGES:
        raise ValueError("language must be ja or id")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be nonempty")
    if not isinstance(style, str) or style not in STYLES:
        raise ValueError(f"unknown style preset: {style}")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer from 0 through 4294967295")
    if output.suffix.lower() != ".wav":
        raise ValueError("output must end in .wav")
    if style_instruction is None:
        style_instruction = STYLES[style]
    if not isinstance(style_instruction, str) or any(mark in style_instruction for mark in "()"):
        raise ValueError("style_instruction must be text without parentheses")
    return Generation(language, text.strip(), style, style_instruction.strip(), seed, output, sample_id)


def read_batch(args: argparse.Namespace) -> list[Generation]:
    requests = []
    seen = set()
    with args.batch.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                sample_id = row.get("id")
                if not isinstance(sample_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", sample_id):
                    raise ValueError("id must contain letters, digits, hyphens, or underscores")
                language = row.get("language")
                seed = row.get("seed", args.seed)
                request = make_generation(
                    language=language,
                    text=row.get("text"),
                    style=row.get("style", args.style),
                    style_instruction=row.get("style_instruction", args.style_instruction),
                    seed=seed,
                    output=args.output / f"{language}_{sample_id}_seed_{seed}.wav"
                    if "seed" in row else args.output / f"{language}_{sample_id}.wav",
                    sample_id=sample_id,
                )
                output_key = request.output.name.casefold()
                if output_key in seen:
                    raise ValueError(f"duplicate output file: {request.output.name}")
                seen.add(output_key)
                requests.append(request)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{args.batch}:{line_number}: {exc}") from exc
    if not requests:
        raise ValueError(f"No generation requests in {args.batch}")
    return requests


def check_output_paths(requests: list[Generation]) -> None:
    for request in requests:
        for path in (request.output, request.output.with_suffix(".json")):
            if path.exists() or path.is_symlink():
                raise ValueError(f"Output already exists: {path}")


def write_sample(path: Path, waveform, record: dict, soundfile) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = path.with_suffix(".json")
    created = []
    try:
        with path.open("xb") as wav:
            created.append(path)
            soundfile.write(wav, waveform, VOXCPM2_SAMPLE_RATE, format="WAV", subtype="PCM_16")
        with sidecar.open("x", encoding="utf-8") as metadata:
            created.append(sidecar)
            json.dump(record, metadata, indent=2, ensure_ascii=False)
            metadata.write("\n")
    except BaseException:
        for item in created:
            item.unlink(missing_ok=True)
        raise


def execute(args: argparse.Namespace, requests: list[Generation], settings: dict) -> None:
    check_output_paths(requests)
    check_local_model(args.model_dir)
    if args.reference_wav and not args.reference_wav.is_file():
        raise ValueError(f"Reference WAV is missing: {args.reference_wav}")
    adapter_config, adapter_weights = None, None
    if args.lora_dir:
        adapter_config = json_object(args.lora_dir / "lora_config.json").get("lora_config")
        if not isinstance(adapter_config, dict) or not adapter_config:
            raise ValueError("LoRA checkpoint must contain lora_config in lora_config.json")
        for name in ("lora_weights.safetensors", "lora_weights.ckpt"):
            path = args.lora_dir / name
            if path.is_file():
                adapter_weights = path
                break
        if adapter_weights is None:
            raise ValueError(f"LoRA weights are missing: {args.lora_dir}")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    check_voxcpm_version()

    import numpy
    import soundfile
    import torch
    from voxcpm import VoxCPM
    from voxcpm.model.voxcpm2 import LoRAConfig

    check_cuda_device(torch, args.gpu_index)
    reference_wav = str(args.reference_wav.resolve()) if args.reference_wav else None
    model = VoxCPM(
        voxcpm_model_path=str(args.model_dir.resolve()),
        enable_denoiser=False,
        optimize=False,
        device=f"cuda:{args.gpu_index}",
        lora_config=LoRAConfig(**adapter_config) if adapter_config else None,
    )
    if adapter_weights:
        loaded, skipped = model.load_lora(str(adapter_weights))
        if not loaded or skipped:
            raise ValueError(f"Incompatible LoRA weights: {len(loaded)} loaded and {len(skipped)} skipped")
    if model.tts_model.sample_rate != VOXCPM2_SAMPLE_RATE:
        raise ValueError(f"Expected 48 kHz from VoxCPM2, got {model.tts_model.sample_rate}")
    details = {
        "model_version": args.model_version,
        "model_directory": str(args.model_dir),
        "model_config_sha256": sha256_file(args.model_dir / "config.json"),
        "voxcpm_version": VOXCPM_VERSION,
        "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(args.gpu_index),
        "device": f"cuda:{args.gpu_index}",
        "adaptation": str(args.lora_dir) if args.lora_dir else None,
        "lora_weights_sha256": sha256_file(adapter_weights) if adapter_weights else None,
        "voice_profile": args.voice_profile or "none",
        "reference_audio": str(args.reference_wav) if args.reference_wav else None,
        "reference_sha256": sha256_file(args.reference_wav) if args.reference_wav else None,
        "sample_rate": VOXCPM2_SAMPLE_RATE,
        "settings": settings,
    }
    for request in requests:
        random.seed(request.seed)
        numpy.random.seed(request.seed)
        torch.manual_seed(request.seed)
        target = request.text
        if request.style_instruction:
            target = f"({request.style_instruction}){target}"
        with torch.inference_mode():
            waveform = model.generate(text=target, reference_wav_path=reference_wav, **settings)
        if waveform.ndim != 1 or waveform.size == 0 or not numpy.isfinite(waveform).all():
            raise ValueError(f"VoxCPM2 generated invalid audio for {request.output}")
        record = {**details, **asdict(request), "output": str(request.output), "model_input": target}
        write_sample(request.output, waveform, record, soundfile)
        print(request.output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--text")
    source.add_argument("--batch", type=Path, help="UTF-8 JSONL rows with id, language, text, and optional style or seed")
    parser.add_argument("--language", choices=LANGUAGES)
    parser.add_argument("--style", choices=STYLES, default="neutral")
    parser.add_argument("--style-instruction", help="English control instruction overriding the preset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True, help="Single WAV path or batch output directory")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-version", required=True)
    parser.add_argument("--lora-dir", type=Path)
    parser.add_argument("--reference-wav", type=Path)
    parser.add_argument("--voice-profile", help="Reference profile identifier, for example yuuka_original, vits_a0 or vits_a1")
    parser.add_argument("--gpu-index", type=int, default=0, help="Torch-visible CUDA device index")
    parser.add_argument("--cfg-value", type=float, default=2.0)
    parser.add_argument("--inference-timesteps", type=int, default=10)
    parser.add_argument("--max-len", type=int, default=4096)
    parser.add_argument("--execute", action="store_true", help="Generate WAVs on the selected GPU")
    args = parser.parse_args()
    try:
        if not args.model_version.strip():
            raise ValueError("--model-version must contain a model identifier")
        if bool(args.reference_wav) != bool(args.voice_profile):
            raise ValueError("--reference-wav and --voice-profile are used together")
        if args.reference_wav and args.reference_wav.suffix.lower() != ".wav":
            raise ValueError("--reference-wav must end in .wav")
        if args.batch and args.language:
            raise ValueError("Batch mode reads language from each row")
        if (
            args.gpu_index < 0
            or not math.isfinite(args.cfg_value)
            or args.cfg_value <= 0
            or args.inference_timesteps < 1
            or args.max_len <= 2
        ):
            raise ValueError("Generation settings are outside their supported range")
        requests = read_batch(args) if args.batch else [make_generation(
            language=args.language,
            text=args.text,
            style=args.style,
            style_instruction=args.style_instruction,
            seed=args.seed,
            output=args.output,
        )]
        settings = {
            "cfg_value": args.cfg_value,
            "inference_timesteps": args.inference_timesteps,
            "min_len": 2,
            "max_len": args.max_len,
            "normalize": False,
            "denoise": False,
            "retry_badcase": True,
            "retry_badcase_max_times": 3,
            "retry_badcase_ratio_threshold": 6.0,
        }
        if args.execute:
            execute(args, requests, settings)
        else:
            print(json.dumps({
                "status": "preview",
                "model_version": args.model_version,
                "model_directory": str(args.model_dir),
                "lora_directory": str(args.lora_dir) if args.lora_dir else None,
                "voice_profile": args.voice_profile or "none",
                "reference_audio": str(args.reference_wav) if args.reference_wav else None,
                "settings": settings,
                "requests": [{**asdict(request), "output": str(request.output)} for request in requests],
            }, indent=2))
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Preview or launch an approved single-GPU VoxCPM2 training run."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

from voxcpm2_runtime import (
    VOXCPM_REVISION,
    VOXCPM_VERSION,
    check_cuda_device,
    check_local_model,
    check_voxcpm_version,
    json_object,
    sha256_file,
)


REPO = Path(__file__).resolve().parents[1]
TRAINING_SEED = 42  # Default of Accelerator in the pinned OpenBMB trainer.


@dataclass
class Manifest:
    rows: list[dict]
    samples: set[Path]
    references: set[Path]


def check_manifest(path: Path) -> Manifest:
    rows = []
    samples, references = set(), set()
    validated_audio = set()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"].strip():
                    raise ValueError("each row must contain nonempty text")
                for field, collection in (("audio", samples), ("ref_audio", references)):
                    value = row.get(field)
                    if field == "ref_audio" and value is None:
                        continue
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"{field} must be an audio path")
                    audio = (path.parent / value).resolve()
                    row[field] = str(audio)
                    collection.add(audio)
                    if audio not in validated_audio:
                        with wave.open(str(audio), "rb") as wav:
                            if wav.getnframes() < 1 or wav.getframerate() < 1:
                                raise ValueError(f"empty or invalid WAV: {audio}")
                        validated_audio.add(audio)
                rows.append(row)
            except (EOFError, OSError, ValueError, wave.Error) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not samples:
        raise ValueError(f"No usable rows in {path}")
    return Manifest(rows, samples, references)


def build_config(args: argparse.Namespace) -> dict:
    preset = args.preset or REPO / "configs" / "voxcpm2" / f"{args.mode}.json"
    config = json_object(preset)
    if args.mode == "lora" and not config.get("lora"):
        raise ValueError("LoRA preset requires a nonempty lora mapping")
    if args.mode == "full" and "lora" in config:
        raise ValueError("Full training preset must omit the lora key")
    if config.get("sample_rate") != 16_000 or config.get("out_sample_rate") != 48_000:
        raise ValueError("VoxCPM2 requires sample_rate=16000 and out_sample_rate=48000")

    manifest_dir = args.dataset_root / "processed" / "game" / "manifests"
    train_manifest = args.train_manifest or manifest_dir / "train.jsonl"
    val_manifest = args.val_manifest or manifest_dir / "val.jsonl"
    run_dir = args.run_dir.resolve()
    config.update({
        "pretrained_path": str(args.model_dir.resolve()),
        "train_manifest": str(train_manifest.resolve()),
        "val_manifest": str(val_manifest.resolve()),
        "save_path": str(run_dir / "checkpoints"),
        "tensorboard": str(run_dir / "tensorboard"),
        "distribute": False,
    })
    return config


def verified_upstream_script(upstream: Path) -> tuple[Path, str]:
    upstream = upstream.resolve()
    result = subprocess.run(
        ["git", "-C", str(upstream), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    )
    revision = result.stdout.strip()
    if revision != VOXCPM_REVISION:
        raise ValueError(f"OpenBMB checkout must be VoxCPM {VOXCPM_VERSION} ({VOXCPM_REVISION})")
    script = upstream / "scripts" / "train_voxcpm_finetune.py"
    if not script.is_file():
        raise ValueError(f"Upstream training script is missing: {script}")
    return script, revision


def check_preflight(report: dict, torch) -> None:
    if (
        report.get("schema_version") != 1
        or report.get("host") != platform.node()
        or report.get("python_executable") != str(Path(sys.executable).resolve())
        or report.get("cuda_visible_devices") != os.getenv("CUDA_VISIBLE_DEVICES")
    ):
        raise ValueError("Re-run hardware_preflight.py --probe-torch on this host and Python environment")

    runtime = report.get("torch") or {}
    devices = runtime.get("devices") or []
    if (
        runtime.get("status") != "ok"
        or runtime.get("version") != torch.__version__
        or runtime.get("cuda_version") != torch.version.cuda
        or runtime.get("hip_version") != torch.version.hip
        or not devices
        or not devices[0].get("native_bfloat16")
    ):
        raise ValueError("Preflight must record the current PyTorch GPU runtime and native bfloat16 support")
    check_cuda_device(torch, 0, require_native_bfloat16=True)
    device = torch.cuda.get_device_properties(0)
    if devices[0].get("name") != device.name or devices[0].get("vram_total_bytes") != device.total_memory:
        raise ValueError("GPU differs from the preflight report. Re-run the hardware preflight")


def execute(args: argparse.Namespace, config: dict) -> int:
    if not args.upstream_dir or not args.preflight:
        raise ValueError("--execute requires --upstream-dir and --preflight")
    if os.getenv("WORLD_SIZE", "1") != "1" or os.getenv("LOCAL_RANK", "0") != "0":
        raise ValueError("This launcher expects a single process with the desired GPU visible as cuda:0")
    run_dir = args.run_dir.resolve()
    if run_dir.exists():
        raise ValueError(f"Choose a new run directory: {run_dir}")
    script, revision = verified_upstream_script(args.upstream_dir)
    preflight_report = json_object(args.preflight)
    model_dir = Path(config["pretrained_path"])
    check_local_model(model_dir)
    train_path, val_path = Path(config["train_manifest"]), Path(config["val_manifest"])
    train_data, val_data = check_manifest(train_path), check_manifest(val_path)
    overlap = (train_data.samples | train_data.references) & val_data.samples
    if overlap:
        raise ValueError(f"Training audio overlaps validation targets: {min(overlap)}")

    import torch
    import yaml

    check_voxcpm_version()
    check_preflight(preflight_report, torch)
    run_dir.mkdir(parents=True, exist_ok=False)
    # VoxCPM 2.0.3 delegates audio path resolution to datasets.Audio.
    # Keep the portable source manifests intact and give the trainer local paths.
    for field, data in (("train_manifest", train_data), ("val_manifest", val_data)):
        local_manifest = run_dir / f"{field}.jsonl"
        with local_manifest.open("w", encoding="utf-8") as target:
            for row in data.rows:
                target.write(json.dumps(row, ensure_ascii=False) + "\n")
        config[field] = str(local_manifest)
    config_path = run_dir / "training.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    record = {
        "mode": args.mode,
        "model_version": args.model_version,
        "model_config_sha256": sha256_file(model_dir / "config.json"),
        "voxcpm_version": VOXCPM_VERSION,
        "upstream_revision": revision,
        "seed": TRAINING_SEED,
        "dataset": {
            split: {"manifest": str(path), "sha256": sha256_file(path)}
            for split, path in (("train", train_path), ("validation", val_path))
        },
        "config": config_path.name,
        "checkpoint_directory": "checkpoints",
        "hardware": preflight_report,
    }
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.update({
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "PYTHONHASHSEED": str(TRAINING_SEED),
    })
    return subprocess.run(
        [sys.executable, str(script), "--config_path", str(config_path)],
        cwd=run_dir,
        env=env,
        check=False,
    ).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("lora", "full"), required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="Local VoxCPM2 snapshot or full checkpoint")
    parser.add_argument("--model-version", required=True, help="Model revision or checkpoint identifier")
    parser.add_argument("--dataset-root", type=Path, default=REPO / "data")
    parser.add_argument("--train-manifest", type=Path)
    parser.add_argument("--val-manifest", type=Path)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--preset", type=Path, help="Override the selected mode's JSON training settings")
    parser.add_argument("--upstream-dir", type=Path, help="Pinned OpenBMB/VoxCPM checkout")
    parser.add_argument("--preflight", type=Path, help="Hardware report from --probe-torch on the training machine")
    parser.add_argument("--execute", action="store_true", help="Launch only after the operator has approved training")
    args = parser.parse_args()
    try:
        if not args.model_version.strip():
            raise ValueError("--model-version must contain a model identifier")
        config = build_config(args)
        if args.execute:
            return execute(args, config)
        print(json.dumps({
            "status": "preview",
            "mode": args.mode,
            "model_version": args.model_version,
            "upstream_version": VOXCPM_VERSION,
            "seed": TRAINING_SEED,
            "config": config,
        }, indent=2))
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

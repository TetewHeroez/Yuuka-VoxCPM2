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

from yuuka.runtime import (
    VOXCPM_REVISION,
    VOXCPM_VERSION,
    check_cuda_device,
    check_local_model,
    check_voxcpm_version,
    json_object,
    sha256_file,
)


from yuuka.runtime import PROJECT_ROOT, resolve_config_path

REPO = PROJECT_ROOT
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
    preset = args.preset or REPO / "configs" / f"{args.mode}.json"
    preset = resolve_config_path(preset)
    args.recipe = None
    if preset.suffix.lower() in {'.yaml', '.yml'}:
        import yaml
        args.recipe = yaml.safe_load(preset.read_text(encoding='utf-8-sig'))
        config = dict(args.recipe['training'])
        if args.mode != 'lora':
            raise ValueError('Instrumented experiment recipes support LoRA only')
        policy = args.recipe['early_stop_policy']
        if (config['num_iters'] != config['max_steps'] or config['num_iters'] > policy['maximum_updates']
                or config['valid_interval'] != policy['validation_interval']
                or config['save_interval'] != config['valid_interval']
                or config['batch_size'] != 1 or config['num_workers'] != 0):
            raise ValueError('Recipe intervals, update limit, or single-process batch settings are inconsistent')
    else:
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
    recipe = getattr(args, 'recipe', None)
    if recipe:
        from yuuka.training.worker import prepare_snapshot
        snapshot = run_dir / 'trainer_snapshot.py'
        prepare_snapshot(script, snapshot)
        record.update(explicit_execution_flag=True, config=config, seed=recipe['seed'],
                      early_stop_policy=recipe['early_stop_policy'],
                      trainer_snapshot_sha256=sha256_file(snapshot),
                      initialization='Fresh foundation and adapter; no automatic resume',
                      manifest_sha256={'train_manifest': sha256_file(Path(config['train_manifest'])),
                                       'val_manifest': sha256_file(Path(config['val_manifest']))},
                      dataset={'train': {'clips': len(train_data.rows)}, 'val': {'clips': len(val_data.rows)}})
    (run_dir / "run.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env.update({
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "PYTHONHASHSEED": str(record['seed']),
    })
    command = [sys.executable, str(script), '--config_path', str(config_path)]
    if recipe:
        env['PYTHONPATH'] = str(PROJECT_ROOT) + os.pathsep + env.get('PYTHONPATH', '')
        command = [sys.executable, '-m', 'yuuka.training.worker', '--run-dir', str(run_dir), '--execute']
        from datetime import datetime, timezone
        record['started_at'] = datetime.now(timezone.utc).isoformat()
        (run_dir / 'run.json').write_text(json.dumps(record, indent=2, ensure_ascii=False)+'\n', encoding='utf8')
        with (run_dir / 'console.log').open('x', encoding='utf8') as log:
            result = subprocess.run(command, cwd=run_dir, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
        from yuuka.runs import write_json
        write_json(run_dir / 'execution-result.json', {'exit_code':result.returncode,
                   'finished_at':datetime.now(timezone.utc).isoformat()})
        return result.returncode
    return subprocess.run(
        command,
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
    parser.add_argument("--preset", type=Path, help="JSON preset or an explicit instrumented YAML experiment recipe")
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
            "seed": args.recipe['seed'] if args.recipe else TRAINING_SEED,
            "early_stop_policy": args.recipe['early_stop_policy'] if args.recipe else None,
            "config": config,
        }, indent=2))
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))
    return 0

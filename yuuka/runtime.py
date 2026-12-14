"""Shared, offline checks for the VoxCPM2 launchers."""

from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path


VOXCPM_VERSION = "2.0.3"
VOXCPM_REVISION = "19b6bf7590025418821a86dcb817504e0ad7e5df"
VOXCPM2_SAMPLE_RATE = 48_000
PROJECT_ROOT = Path(os.environ.get("YUUKA_ROOT", Path(__file__).resolve().parent.parent)).resolve()


def resolve_config_path(path: Path) -> Path:
    """Resolve only three retired config paths; explicit files always win."""
    path = Path(path)
    if path.exists():
        return path
    try:
        relative = path.resolve().relative_to(PROJECT_ROOT / "configs" / "voxcpm2")
    except ValueError:
        return path
    if relative.as_posix() in {"lora.json", "full.json", "benchmark.jsonl"}:
        return PROJECT_ROOT / "configs" / relative
    return path


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def json_object(path: Path) -> dict:
    with resolve_config_path(path).open(encoding="utf-8-sig") as source:
        data = json.load(source)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def check_local_model(path: Path) -> None:
    config = json_object(path / "config.json")
    if config.get("architecture", "").lower() != "voxcpm2":
        raise ValueError(f"Expected a local VoxCPM2 model directory: {path}")
    required = (
        ("tokenizer.json",),
        ("model.safetensors", "pytorch_model.bin"),
        ("audiovae.safetensors", "audiovae.pth"),
    )
    for alternatives in required:
        if not any((path / name).is_file() and (path / name).stat().st_size for name in alternatives):
            raise ValueError(f"Missing {' or '.join(alternatives)} in {path}")


def check_voxcpm_version() -> None:
    installed = version("voxcpm")
    if installed.split("+", 1)[0] != VOXCPM_VERSION:
        raise ValueError(f"Expected VoxCPM {VOXCPM_VERSION}, found {installed}")


def check_cuda_device(torch, index: int, *, require_native_bfloat16: bool = False) -> None:
    if not torch.cuda.is_available():
        raise ValueError("PyTorch must expose a GPU through torch.cuda")
    if not 0 <= index < torch.cuda.device_count():
        raise ValueError(f"GPU {index} is outside the visible device list")
    if require_native_bfloat16:
        with torch.cuda.device(index):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError(f"GPU {index} lacks native bfloat16 support")

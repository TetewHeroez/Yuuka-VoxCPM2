"""Report campus requirements without loading weights or launching training."""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


GIB = 1024**3


def host_ram_gib() -> float | None:
    if os.name == "nt":
        total_kib = ctypes.c_ulonglong()
        if ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(total_kib)):
            return round(total_kib.value / 1024**2, 2)
        return None
    try:
        total_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, OSError, ValueError):
        return None
    return round(total_bytes / GIB, 2) if total_bytes > 0 else None


def nvidia_info() -> dict:
    smi = shutil.which("nvidia-smi")
    if smi is None:
        wsl_smi = Path("/usr/lib/wsl/lib/nvidia-smi")
        if sys.platform.startswith("linux") and wsl_smi.is_file():
            smi = str(wsl_smi)
        else:
            return {"status": "nvidia-smi unavailable", "devices": []}
    command = [
        smi,
        "--query-gpu=index,uuid,name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15, check=True)
        devices = []
        for index, uuid, name, total, free, driver in csv.reader(result.stdout.splitlines()):
            devices.append({
                "index": int(index.strip()),
                "uuid": uuid.strip(),
                "name": name.strip(),
                "vram_total_mib": int(total.strip()) if total.strip().isdigit() else None,
                "vram_free_mib": int(free.strip()) if free.strip().isdigit() else None,
                "driver": driver.strip(),
            })
        return {"status": "ok", "devices": devices}
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        return {"status": f"NVIDIA inventory failed: {exc}", "devices": []}


def torch_info() -> dict:
    try:
        import torch
    except (ImportError, OSError) as exc:
        return {"status": f"PyTorch import failed: {exc}", "devices": []}

    runtime = {
        "status": "ok",
        "version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "hip_version": torch.version.hip,
        "devices": [],
    }
    try:
        if torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                properties = torch.cuda.get_device_properties(index)
                with torch.cuda.device(index):
                    native_bfloat16 = torch.cuda.is_bf16_supported(including_emulation=False)
                    free_bytes, _ = torch.cuda.mem_get_info()
                runtime["devices"].append({
                    "index": index,
                    "name": properties.name,
                    "compute_capability": [properties.major, properties.minor],
                    "vram_total_bytes": properties.total_memory,
                    "vram_free_bytes": free_bytes,
                    "native_bfloat16": native_bfloat16,
                })
    except (RuntimeError, TypeError, OSError) as exc:
        runtime["status"] = f"Device probe failed: {exc}"
    return runtime


def hardware_report(disk_path: Path, probe_torch: bool) -> dict:
    disk_path = disk_path.resolve()
    if not disk_path.exists():
        disk_path = next(parent for parent in disk_path.parents if parent.exists())
    disk = shutil.disk_usage(disk_path)
    return {
        "schema_version": 1,
        "reported_at_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "os": platform.platform(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "python_executable": str(Path(sys.executable).resolve()),
        "logical_cpus": os.cpu_count(),
        "ram_gib": host_ram_gib(),
        "disk": {
            "path": str(disk_path),
            "free_gib": round(disk.free / GIB, 2),
            "total_gib": round(disk.total / GIB, 2),
        },
        "cuda_visible_devices": os.getenv("CUDA_VISIBLE_DEVICES"),
        "nvidia_smi": nvidia_info(),
        "torch": torch_info() if probe_torch else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disk-path", type=Path, default=Path.cwd(), help="Disk hosting models and runs")
    parser.add_argument("--probe-torch", action="store_true", help="Inspect the active PyTorch CUDA runtime")
    parser.add_argument("--output", type=Path, help="Save the same JSON report to a file")
    args = parser.parse_args()
    report = json.dumps(hardware_report(args.disk_path, args.probe_torch), indent=2, ensure_ascii=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

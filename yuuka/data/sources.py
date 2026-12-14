"""Resolve the selected ASMR source and its local working assets."""

from dataclasses import dataclass
import json
from pathlib import Path


from yuuka.runtime import PROJECT_ROOT

DEFAULT_ASMR_CONFIG = PROJECT_ROOT / "configs" / "asmr.json"


@dataclass(frozen=True)
class AsmrSource:
    root: Path
    primary_asmr_source: Path
    working_master: Path
    transcription_dir: Path


def load_asmr_source(dataset_root: Path, config_path: Path = DEFAULT_ASMR_CONFIG) -> AsmrSource:
    root = dataset_root.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected an ASMR configuration object in {config_path}")
    paths = {}
    for field in ("primary_asmr_source", "working_master", "transcription_dir"):
        value = config.get(field)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{config_path}: {field} must be a relative dataset path")
        relative = Path(value)
        path = (root / relative).resolve()
        if relative.anchor or path == root or not path.is_relative_to(root):
            raise ValueError(f"{config_path}: {field} must stay inside the dataset root")
        paths[field] = path
    if paths["primary_asmr_source"] == paths["working_master"]:
        raise ValueError("Use a separate working master for the primary ASMR source")
    return AsmrSource(root=root, **paths)

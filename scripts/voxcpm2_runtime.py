"""Compatibility entry point; implementation lives in yuuka.runtime."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import yuuka.runtime as _implementation
sys.modules[__name__] = _implementation

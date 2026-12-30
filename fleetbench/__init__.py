"""Cooperative pathfinding systems and learning experiments."""

import sys
from pathlib import Path

# Pin the small, audited simulator subset in every interpreter, including actors.
_snapshot = Path(__file__).resolve().parents[1] / "snapshot"
if str(_snapshot) not in sys.path:
    sys.path.insert(0, str(_snapshot))
if "pogema" in sys.modules and not Path(sys.modules["pogema"].__file__).resolve().is_relative_to(
    _snapshot
):
    raise ImportError("Start a clean process. A different POGEMA was already imported.")

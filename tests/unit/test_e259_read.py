"""E259's reader (scripts/explore/e259_read.py) on designed frames and a fabricated run tree; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e259_read  # noqa: E402


def test_selftest() -> None:
    e259_read.selftest()

"""E236's reading script (scripts/explore/e236_read.py) on synthetic frames and a fabricated run tree; no real data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e236_read  # noqa: E402


def test_selftest() -> None:
    e236_read.selftest()

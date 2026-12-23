"""E241's reader (scripts/explore/e241_read.py) on a fabricated run tree and CSVs; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e241_read  # noqa: E402


def test_selftest() -> None:
    e241_read.selftest()

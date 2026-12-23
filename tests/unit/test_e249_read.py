"""E249's and E250's reader (scripts/explore/e249_read.py) on fabricated tables, runs and CSVs; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e249_read  # noqa: E402


def test_selftest() -> None:
    e249_read.selftest()

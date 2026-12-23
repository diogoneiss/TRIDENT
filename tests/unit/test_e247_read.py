"""E247's and E248's reader (scripts/explore/e247_read.py) on fabricated tables, runs and CSVs; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e247_read  # noqa: E402


def test_selftest() -> None:
    e247_read.selftest()

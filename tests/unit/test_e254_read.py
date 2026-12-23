"""E254-E257's reader (scripts/explore/e254_read.py) on fabricated runs, records and fills; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e254_read  # noqa: E402


def test_selftest() -> None:
    e254_read.selftest()

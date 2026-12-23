"""E246's reader (scripts/explore/e246_read.py) on fabricated runs, records, reports and tables; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e246_read  # noqa: E402


def test_selftest() -> None:
    e246_read.selftest()

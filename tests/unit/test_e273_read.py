"""E273's reader (scripts/explore/e273_read.py) on fabricated scores and files; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e273_read  # noqa: E402


def test_selftest() -> None:
    e273_read.selftest()

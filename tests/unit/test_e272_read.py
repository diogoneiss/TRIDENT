"""E272's reader (scripts/explore/e272_read.py) on fabricated scores and files; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e272_read  # noqa: E402


def test_selftest() -> None:
    e272_read.selftest()

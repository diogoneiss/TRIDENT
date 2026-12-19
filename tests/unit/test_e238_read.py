"""E238's Front 1 reader (scripts/explore/e238_read.py) on a fabricated run tree and CSVs; no E238 output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e238_read  # noqa: E402


def test_selftest() -> None:
    e238_read.selftest()

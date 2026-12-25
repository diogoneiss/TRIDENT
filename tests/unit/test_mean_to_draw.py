"""The fills between v3.5's mean and a draw (scripts/explore/mean_to_draw.py) on fabricated tables; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import mean_to_draw  # noqa: E402


def test_selftest() -> None:
    mean_to_draw.selftest()

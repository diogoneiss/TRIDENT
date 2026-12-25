"""E278's downstream runner and reader (scripts/explore/e278_downstream.py) on fabricated scores and files; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e278_downstream  # noqa: E402


def test_selftest() -> None:
    e278_downstream.selftest()

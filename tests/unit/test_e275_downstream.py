"""E275's downstream runner (scripts/explore/e275_downstream.py) on fabricated scores and files; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e275_downstream  # noqa: E402


def test_selftest() -> None:
    e275_downstream.selftest()

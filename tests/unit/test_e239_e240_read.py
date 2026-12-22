"""E239's and E240's reader (scripts/explore/e239_e240_read.py) on a fabricated run tree and CSVs; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e239_e240_read  # noqa: E402


def test_selftest() -> None:
    e239_e240_read.selftest()

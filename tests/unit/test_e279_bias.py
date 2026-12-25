"""E279's reader (scripts/explore/e279_bias.py) on fabricated biases; no real output."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e279_bias  # noqa: E402


def test_selftest() -> None:
    e279_bias.selftest()

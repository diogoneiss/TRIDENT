"""E238 Front 2's downstream script (scripts/explore/e238_downstream.py) on fabricated tables; no real data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e238_downstream  # noqa: E402


def test_selftest() -> None:
    e238_downstream.selftest()


def test_units() -> None:
    found = e238_downstream.units()
    assert len(set(found)) == 108 and found[0][0].startswith("splice") and found[-1][0].startswith("diabetes")
    assert sum(e238_downstream.block_of(v) == 3 for v, _ in found) == 12

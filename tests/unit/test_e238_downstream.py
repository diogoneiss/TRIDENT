"""E238 Front 2's downstream script (scripts/explore/e238_downstream.py) on fabricated tables; no real data."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e238_downstream  # noqa: E402
from scripts.explore.e236_read import level_of  # noqa: E402


def test_selftest() -> None:
    e238_downstream.selftest()


def test_units() -> None:
    found = e238_downstream.units()
    assert len(set(found)) == 108 and found[0][0].startswith("splice") and found[-1][0].startswith("diabetes")
    assert sum(e238_downstream.block_of(v) == 3 for v, _ in found) == 12


def test_units_e252() -> None:
    found = e238_downstream.units_e252()
    assert len(set(found)) == 117 and not set(found) & set(e238_downstream.units())
    groups = [e238_downstream.GROUPS[level_of(v)] for v, _ in found]
    assert groups[:12] == ["MAR"] * 12 and groups[12:21] == ["MIMIC"] * 9 and set(groups[21:]) == {"20nan", "40nan"}
    assert [found[i] for i in (0, 11, 12, 20, 21)] == [
        ("letter_marf_60nan", 7001), ("vehicle_marf_60nan", 7003), ("mimic-wide-donor_tmatch_20nan", 7001),
        ("mimic-cardio-donor_tmatch_20nan", 7003), ("letter_20nan", 7001)]
    assert [e238_downstream.block_of(v) for v, _ in found].count(3) == 12
    assert [e238_downstream.block_of(v) for v, _ in found].count(4) == 9


def test_units_e258() -> None:
    found = e238_downstream.units_e258()
    assert len(set(found)) == 225 and found[:117] == e238_downstream.units_e252()
    assert set(found[117:]) == set(e238_downstream.units())
    assert [found[i] for i in (117, 118, 120, -1)] == [
        ("letter_60nan", 7001), ("letter_60nan", 7002), ("letter_80nan", 7001), ("climate-model-simulation-crashes_80nan", 7003)]
    assert sum("gain" in e238_downstream.methods_of("e258", v) for v, _ in found) == 216


def test_units_e265() -> None:
    found = e238_downstream.units_e265()
    levels = [level_of(v) for v, _ in found]
    assert len(set(found)) == 120 and {level: levels.count(level) for level in set(levels)} == {
        "marf_20nan": 36, "marf_60nan": 36, "probit_60nan": 24, "censor_60nan": 24}
    assert found[0] == ("texture_censor_60nan", 7001) and found[-1] == ("climate-model-simulation-crashes_probit_60nan", 7003)
    held = [e238_downstream.methods_of("e265", v) for v, _ in found]
    assert sum("remasker" in m for m in held) == 72 and sum("notmiwae_mean" in m for m in held) == 48
    assert all({"gain", "hyperimpute", "macode", "tabpfn", "b2"} <= set(m) for m in held)

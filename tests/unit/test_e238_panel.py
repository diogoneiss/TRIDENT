"""E238's metrics panel reader (scripts/explore/e238_panel.py) on fabricated tables, runs, records and fills; no E238
output is read."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.experiments.sliced_run import directions, sliced  # noqa: E402
from scripts.explore import e238_panel  # noqa: E402


def _cells(rows: list[int], columns: list[str], kinds: list[str], actual: list[object]) -> pd.DataFrame:
    return pd.DataFrame({"row": rows, "column": columns, "kind": kinds, "actual": actual})


def test_selftest() -> None:
    e238_panel.selftest()


def test_unseen_slot_takes_a_category_the_training_fold_lacks() -> None:
    train = pd.DataFrame({"x": [0.0, 1.0, -1.0], "u": ["q", "p", "p"]})
    test = pd.DataFrame({"x": [np.nan, 2.0], "u": ["zz", np.nan]})
    cells = _cells([0, 1], ["x", "u"], ["numerical", "categorical"], [0.5, "p"])
    encoder = e238_panel.Encoder(train, test, ["x"], cells)
    assert encoder.vocab == [["p", "q"]] and encoder.width == 1 + 3
    rows = encoder.encode(cells["actual"].to_numpy(dtype=object))
    half = 1 / np.sqrt(2)
    assert np.allclose(rows, [[0.5, 0, 0, half], [2.0, half, 0, 0]])  # "zz" observed: the unseen slot
    filled = encoder.encode(np.array([0.5, "never"], dtype=object))
    assert np.allclose(filled[1], [2.0, 0, 0, half])  # a fill outside the vocabulary: the unseen slot too
    assert encoder.unseen(cells["actual"].to_numpy(dtype=object)) == 1


def test_real_gaps_are_the_same_placeholder_on_both_sides() -> None:
    train = pd.DataFrame({"x": [0.0, 1.0], "y": [1.0, 2.0], "u": ["p", "q"]})
    test = pd.DataFrame({"x": [0.3, 0.4], "y": [np.nan, 0.1], "u": ["p", np.nan]})  # y row 0 and u row 1: real gaps
    cells = _cells([0, 1], ["x", "x"], ["numerical", "numerical"], [0.3, 0.4])
    encoder = e238_panel.Encoder(train, test, ["x", "y"], cells)
    assert encoder.leftover == 2
    truth = encoder.encode(cells["actual"].to_numpy(dtype=object))
    fill = encoder.encode(np.array([9.0, -9.0], dtype=object))
    assert truth[0, 1] == fill[0, 1] == 0.0 and (truth[1, 2:] == 0).all() and (fill[1, 2:] == 0).all()
    assert (truth[:, 1:] == fill[:, 1:]).all() and not (truth[:, 0] == fill[:, 0]).any()


def test_sw_is_zero_on_identical_sets_and_matches_sliced() -> None:
    rng = np.random.default_rng(1)
    truth, other = rng.normal(size=(40, 5)), rng.normal(size=(40, 5))
    along = directions(7001, 3, 5)
    found = e238_panel.sw_distances({"same": truth.copy(), "other": other}, truth, along)
    assert found["same"] == 0.0
    assert found["other"] == pytest.approx(sliced(other, truth, along), rel=1e-12)


def test_gate_decisions() -> None:
    assert e238_panel.gate(0.7, 0.7) == ("ok", 0.0)
    assert e238_panel.gate(0.7 * (1 + 5e-7), 0.7)[0] == "ok"
    assert e238_panel.gate(0.7 + 0.001, 0.7)[0] == "flagged"
    assert e238_panel.gate(0.7 + 0.0049, 0.7)[0] == "flagged"
    assert e238_panel.gate(0.7 + 0.0051, 0.7)[0] == "excluded"
    assert e238_panel.gate(float("nan"), 0.7)[0] == "excluded" and e238_panel.gate(0.7, float("inf"))[0] == "excluded"


def test_check_one_refuses_a_fills_file_unlike_the_ledger() -> None:
    cells = _cells([0, 1, 2], ["x", "x", "u"], ["numerical", "numerical", "categorical"], [0.5, -0.25, "NA"])
    table = cells.assign(m=np.array([0.4, -0.2, "NA"], dtype=object)).iloc[::-1]
    values, why = e238_panel.aligned(cells, table, "m")
    assert why is None and values is not None and list(values) == [0.4, -0.2, "NA"]  # joined on (row, column)
    assert e238_panel.aligned(cells, table.iloc[1:], "m")[1] == "cells differ: 1 missing from the fills, 0 extra"
    moved = table.assign(actual=np.array(["NA", -0.25, 0.5 + 1e-6], dtype=object))
    assert e238_panel.aligned(cells, moved, "m")[1] == "actual differs from the ledger's"
    assert e238_panel.aligned(cells, table, "absent")[1] == "no column absent"
    assert e238_panel.aligned(cells, pd.concat([table, table.iloc[:1]]), "m")[1] == "a cell twice in the fills"
    assert e238_panel.aligned(cells, table.assign(kind="categorical"), "m")[1] == "a cell's kind differs"


def test_gap_is_the_mean_of_the_fold_ratios() -> None:
    arm = {"v_20nan": pd.DataFrame({"seed": [1, 1, 1], "fold": [1, 2, 3], "model/m": [1.0, 4.0, np.nan],
                                    "x/m": [2.0, 1.0, 5.0], "z/m": [1.0, 0.0, 1.0]})}
    assert e238_panel.fold_gaps(arm, "x", "m")["v_20nan"].gap == pytest.approx((-0.5 + 3.0) / 2)  # not (2.5 - 1.5) / 1.5
    with np.errstate(all="raise"):  # a method fold at 0: NaN, quietly
        zero = e238_panel.fold_gaps(arm, "z", "m")["v_20nan"]
    assert np.isnan(zero.gap) and zero.folds == 2


def test_loading_a_table_prints_nothing(capsys: pytest.CaptureFixture[str]) -> None:
    dataset = e238_panel.load("diabetes_20nan")  # a small tracked table; no score involved
    assert len(dataset.frame) and capsys.readouterr().out == ""


def test_read_refuses_an_uncommitted_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(e238_panel, "provenance", lambda argv: ("# h", "x differs"))
    with pytest.raises(SystemExit) as stop:
        e238_panel.main(["read", "--root", str(tmp_path)])
    assert "read refused" in str(stop.value.code)


def test_read_refuses_without_every_item(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                         capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(e238_panel, "provenance", lambda argv: ("# h", ""))
    with pytest.raises(SystemExit) as stop:  # an empty root, never the real one
        e238_panel.main(["read", "--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert stop.value.code == 3 and "NOT READ" in out and "## Block" not in out

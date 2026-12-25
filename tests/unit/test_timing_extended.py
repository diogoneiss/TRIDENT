"""The extended timing (scripts/explore/timing_extended.py) on a fake clock, a fake machine and stand-in imputers; no model is trained."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

if sys.platform == "win32":
    pytest.skip("the runner reads /proc and kills by session: medusa1 only", allow_module_level=True)

from scripts.explore import timing_cell
from scripts.explore import timing_extended as timing

FREE = timing.Occupancy([], 0.3, [])
BUSY = timing.Occupancy(["card 0 1174 MiB pid 7 someone python"], 12.0, ["11.9 pid 7 someone python"])


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    now = [0.0]
    monkeypatch.setattr(timing_cell, "_now", lambda: now[0])
    return now


def test_free_means_both_cards_and_one_core() -> None:
    assert FREE.free and not BUSY.free
    assert not timing.Occupancy([], 1.2, []).free
    assert not timing.Occupancy(["card 1"], 0.0, []).free
    assert not timing.Occupancy(None, 0.0, []).free  # nvidia-smi did not answer


def test_waits_until_free_and_names_the_occupant() -> None:
    reads, slept, lines = iter([FREE, *[BUSY] * 11, FREE]), list[float](), list[str]()
    timing.wait_until_free(lambda: next(reads), slept.append, lines.append)
    assert slept == [timing.SAMPLE_SECONDS] + [timing.WAIT_SECONDS] * 11
    assert len(lines) == 3 and lines[0].startswith("WAIT") and "pid 7 someone python" in lines[0] and lines[2] == "FREE again"
    slept.clear()
    timing.wait_until_free(lambda: FREE, slept.append, lines.append)
    assert slept == [timing.SAMPLE_SECONDS] and len(lines) == 3


def _burn(seconds: float) -> subprocess.Popen[bytes]:
    return subprocess.Popen([sys.executable, "-c", f"import time\nwhile time.process_time()<{seconds}: pass"])


def test_own_children_are_not_others(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing, "_compute_apps", lambda: {os.getpid(): "card 0", 1: "card 1"})
    busy = [100.0]
    monkeypatch.setattr(timing, "_busy_seconds", lambda: busy[0])
    machine = timing.Machine()
    before = machine._last[2]
    child = _burn(0.5)
    child.wait()  # reaped before the next read: its time is in our ``children``
    spent = machine._snapshot()[2] - before
    assert spent > 0.4
    busy[0] += spent
    now = machine.read()
    assert now.cores < 0.2
    assert now.cards is not None and len(now.cards) == 1 and now.cards[0].startswith("card 1")
    busy[0] += 1000
    assert machine.read().cores > 1


def test_a_name_that_is_not_utf8_is_read() -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time\nopen('/proc/self/comm', 'wb').write(b'dados_\\xc3')\nprint(flush=True)\n"
                              "time.sleep(60)", b"relat\xf3rio"], stdout=subprocess.PIPE)
    try:
        assert child.stdout is not None and child.stdout.readline()
        assert child.pid in timing._processes() and "python" in timing._describe(child.pid)
    finally:
        child.kill()
        child.communicate()


def test_a_short_window_does_not_make_ticks_a_core(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing, "_compute_apps", lambda: {})
    snapshots = iter(list[Any]([(0.0, 0.0, 0.0, {}, set()), (0.06, 0.12, 0.0, {}, set()), (10.06, 20.12, 0.0, {}, set())]))
    monkeypatch.setattr(timing.Machine, "_snapshot", staticmethod(lambda: next(snapshots)))
    machine = timing.Machine()
    assert machine.read().free  # 0.12 CPU seconds
    assert machine.read().cores == 2.0


def test_cap_kills_the_whole_session(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(timing, "SAMPLE_SECONDS", 0.05)
    pid_file = tmp_path / "pid"
    child = subprocess.Popen([sys.executable, "-c", "import subprocess,sys\np=subprocess.Popen(['sleep','60'])\n"
                              f"open({str(pid_file)!r},'w').write(str(p.pid))\np.wait()"], start_new_session=True)
    while not (pid_file.exists() and pid_file.read_text()):
        time.sleep(0.01)
    status, seen = timing.watch(child, lambda: FREE, cap=0.3)
    assert status == "capped" and len(seen) >= 3 and child.returncode == -signal.SIGKILL
    grandchild = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while grandchild in timing._processes() and time.monotonic() < deadline:  # until init reaps it
        time.sleep(0.02)
    assert grandchild not in timing._processes(), "the worker outlived the cap"
    assert timing.watch(subprocess.Popen(["false"], start_new_session=True), lambda: FREE, 5)[0] == "failed"
    assert timing.watch(subprocess.Popen(["true"], start_new_session=True), lambda: FREE, 5) == ("ok", [FREE, FREE])  # at its start and its end


def test_run_refuses_missing_folds_and_skips_what_is_done(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(timing, "FOLDS", (1, 2, 3, 4, 5))
    started: list[str] = []

    def popen(command: list[str], **kwargs: Any) -> None:
        method, variant, rows = command[4:7]
        started.append(method)
        Path(rows).write_text("".join(json.dumps({"fold": k, "fit_seconds": 1.0}) + "\n" for k in ((1, 2, 3, 4, 5) if method == "hgb" else (1, 2))))

    monkeypatch.setattr(timing, "Machine", lambda: SimpleNamespace(read=lambda: FREE))
    monkeypatch.setattr(timing.subprocess, "Popen", popen)  # type: ignore[attr-defined]
    monkeypatch.setattr(timing, "watch", lambda child, read, cap: ("ok", [FREE]))
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    assert timing.run(tmp_path, ["hgb", "macode"], ["cmc_60nan"], 4, "0", 9, smoke=True) == 1
    status = {m: pd.read_csv(tmp_path / f"{m}_cmc_60nan_s7001.csv")["status"].tolist() for m in ("hgb", "macode")}
    assert status == {"hgb": ["ok"] * 5, "macode": ["ok"] * 2 + ["failed"] * 3}
    assert timing.run(tmp_path, ["hgb", "macode"], ["cmc_60nan"], 4, "0", 9, smoke=True) == 0 and started == ["hgb", "macode"]


def test_assemble_keeps_finished_folds_and_marks_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing, "FOLDS", (1, 2, 3, 4, 5))
    done = [{"fold": 1, "fit_seconds": 5.0}, {"fold": 2, "fit_seconds": 6.0}]
    rows = timing.assemble("macode", "cmc_60nan", 8, False, "capped", "over 10 s", done, [FREE, BUSY], "now")
    assert [row["status"] for row in rows] == ["ok", "ok", "capped", "capped", "capped"]
    assert rows[0]["fit_seconds"] == 5.0 and "fit_seconds" not in rows[2] and rows[2]["error"] == "over 10 s"
    assert {row["exclusive"] for row in rows} == {"false"} and "pid 7" in rows[0]["others"] and rows[0]["other_cores_max"] == 12.0
    monkeypatch.setattr(timing, "FOLDS", (1,))
    single = timing.assemble("macode", "gas-drift_60nan", 8, False, "ok", "", done[:1], [FREE, FREE], "now")
    assert len(single) == 1 and single[0]["folds"] == "fold 1 only" and single[0]["exclusive"] == "true" and single[0]["others"] == ""
    assert timing.assemble("macode", "gas-drift_60nan", 8, False, "ok", "", done[:1], [], "now")[0]["exclusive"] == "false"


def test_items() -> None:
    pairs = timing.items(tuple(timing.LABEL), timing.VARIANTS)
    assert len(timing.VARIANTS) == 14 and len(pairs) == 14 * 9 + 9
    assert ("remasker", "gas-drift_60nan") in pairs and ("remasker", "mimic-wide_natural") not in pairs and ("remasker", "cmc_60nan") not in pairs


def test_fit_and_impute_are_split(clock: list[float]) -> None:
    test = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2.0]})

    class Imputer:
        def impute(self, frame: pd.DataFrame, hidden: Any) -> pd.DataFrame:
            assert (hidden == frame.isna().to_numpy()).all()
            clock[0] += 3
            return frame.fillna(0.0)

    def fit(ledger: dict[str, float]) -> Imputer:
        clock[0] += 10
        return Imputer()

    row, filled = timing.time_imputer(fit, test)
    assert row == {"n_cells": 2, "fit_seconds": 10.0, "impute_seconds": 3.0, "total_seconds": 13.0} and not filled.isna().any().any()

    class Lazy(Imputer):
        def impute(self, frame: pd.DataFrame, hidden: Any) -> pd.DataFrame:
            return frame

    with pytest.raises(ValueError, match="unfilled"):
        timing.time_imputer(lambda ledger: Lazy(), test)


def test_b2_keeps_the_folds_before_a_failure(clock: list[float], monkeypatch: pytest.MonkeyPatch) -> None:
    from src.training import decoding
    from src.training import runner as _runner
    from src.training.types import FoldSplit

    runner: Any = _runner

    def trident(*args: Any) -> None:
        row = timing_cell.TridentClock()
        for fold in (1, 2):
            row.folds[fold] = {"pretrain_seconds": 1.0, "decode_train_seconds": 9.0, "predict_seconds": 0.5} | ({"induced_seconds": 0.0} if fold == 2 else {})
            kwargs: dict[str, Any] = {"dataset": SimpleNamespace(frame=pd.DataFrame({"a": [1.0], "class": [0]}), label_column="class"),
                                      "fold": FoldSplit([0], [0], [0]), "fold_ordinal": fold, "device": None}
            runner.train_and_evaluate_decoder(**kwargs)
        raise RuntimeError("fold 3")

    def fill(model: Any, features: Any, fold: Any, device: Any) -> list[int]:
        assert not len(fold.train_indices) and not len(fold.validation_indices) and len(fold.test_indices) == 1
        clock[0] += 2
        return [0] * 7

    monkeypatch.setattr(timing_cell, "_trident", trident)
    monkeypatch.setattr(runner, "train_and_evaluate_decoder", lambda **kwargs: SimpleNamespace(model=None))
    monkeypatch.setattr(decoding, "_fill_gaps", fill)
    rows: list[dict[str, Any]] = []
    with pytest.raises(RuntimeError, match="fold 3"):
        timing._b2("cmc_60nan", (1, 2, 3), True, rows.append)
    assert [(r["fold"], r["n_cells"], r["fit_seconds"], r["impute_seconds"], r["total_seconds"], r["forward_seconds"]) for r in rows] == [
        (1, 7, 10.0, 2.0, 12.0, 0.5), (2, 7, 10.0, 2.0, 12.0, 0.25)]


def test_cached_tabpfn_holds_one_column_and_books_its_builds_as_fit(clock: list[float]) -> None:
    alive: list[int] = []

    class Estimator:
        def __init__(self) -> None:
            entry = SimpleNamespace(key=np.zeros(100, np.uint8), value=np.zeros(28, np.uint8))
            self.executor_ = SimpleNamespace(kv_caches=[SimpleNamespace(kv={0: entry})])
            alive.append(1)

        def __del__(self) -> None:
            alive.pop()

        def fit(self, features: Any, target: Any) -> None:
            assert len(alive) == 1  # the column before was evicted
            clock[0] += 7

        def predict(self, features: Any) -> Any:
            clock[0] += 1
            return np.zeros(len(features))

    class Imputer:  # three columns, the last with no gap to ask for
        def __init__(self, ledger: dict[str, float]) -> None:
            self._fitted = {k: SimpleNamespace(estimator=timing.CachedTabPFN(Estimator, ledger)) for k in "abc"}
            for column in self._fitted.values():
                column.estimator.fit(np.zeros((4, 2)), np.zeros(4))

        def impute(self, frame: pd.DataFrame, hidden: Any) -> pd.DataFrame:
            for k in "ab":
                self._fitted[k].estimator.predict(np.zeros((1, 2)))
                self._fitted[k].estimator.predict(np.zeros((1, 2)))  # a second block of rows: no second build
            clock[0] += 0.5
            return frame.fillna(0.0)

    row, _ = timing.time_imputer(Imputer, pd.DataFrame({"a": [np.nan], "b": [np.nan], "c": [1.0]}))
    assert row["fit_seconds"] == 21 and row["impute_seconds"] == 4.5 and row["total_seconds"] == 25.5
    assert timing.cache_bytes(SimpleNamespace(is_constant_target_=True)) == 0
    assert row["cache_mb"] == 3 * 128 / 2**20 and not alive and timing.CachedTabPFN.held is None


def _fake_pass(out: Path, smoke: bool = False) -> None:
    fits = dict(zip(timing.LABEL, (10.0, 1.0, 2.0, 3.0, 40.0, 50.0, 0.0, 15.0, 5.0, 20.0)))
    for method, variant in timing.items(tuple(timing.LABEL), timing.VARIANTS):
        done: list[dict[str, Any]] = []
        for fold in timing.FOLDS:
            fit = fits[method]
            done.append({"fold": fold, "versions": "{}", "device": "cpu", "peak_vram_mb": 1024.0, "total_seconds": 30.0}
                        | ({} if method == "hyperimpute" else {"fit_seconds": fit, "impute_seconds": 2.0, "total_seconds": fit + 2.0}))
        status = "ok"
        if (method, variant) == ("missforest", "gas-drift_60nan"):
            status, done = "capped", []
        seen = [BUSY if (method, variant) == ("hgb", "wdbc_60nan") else FREE]
        rows = timing.assemble(method, variant, 8, smoke, status, "over 9 s", done, seen, "2026-12-25 01:00:00 -0300")
        pd.DataFrame(rows, columns=list(timing.COLUMNS)).to_csv(out / f"{method}_{variant}_s7001.csv", index=False)


def test_render(tmp_path: Path) -> None:
    _fake_pass(tmp_path)
    (tmp_path / "fills").mkdir()
    for method, shift in (("tabpfn", 0.0), ("tabpfn_cached", 0.25)):
        frame = pd.DataFrame({"x": [np.nan, 1.0 + shift], "c": ["a" if shift else "b", None]})
        frame.to_pickle(tmp_path / "fills" / f"{method}_gas-drift_60nan_fold1.pkl")
    text = timing.render(tmp_path)
    assert "—" not in text
    assert "| B2 | cmc_60nan | 1 of 1 | 10.0 | 2.0 | 12.0 | n/a | n/a | 1.0 | true |  |" in text
    assert "| HyperImpute | cmc_60nan | 1 of 1 | n/a | n/a | 30.0 | n/a | n/a | 1.0 | true | transductive, no separate imputing step |" in text
    assert "nan×" not in text and "| gas-drift_60nan | 0.25× | 0.33× | 0.42× | 3.50× | 4.33× | 2.50× | 1.42× | 0.58× | n/a |" in text
    assert "| HGB | wdbc_60nan | 1 of 1 | 5.0 | 2.0 | 7.0 | n/a | n/a | 1.0 | false |  |" in text and "1 of 135 items were not exclusive" in text
    assert "| cmc_60nan | 0.25× | 0.33× | 0.42× | 3.50× | n/a | 2.50× | 1.42× | 0.58× | 1.83× |" in text  # total against B2's 12 s
    assert "| missForest | gas-drift_60nan | 1 | capped | over 9 s |" in text
    assert "| 2.5e-01 | 100.00% |" in text
    (tmp_path / "gain_cmc_60nan_s7001.csv").unlink()
    with pytest.raises(SystemExit, match="gain cmc_60nan"):
        timing.render(tmp_path)


def test_smoke_rows_make_no_report(tmp_path: Path) -> None:
    _fake_pass(tmp_path, smoke=True)
    with pytest.raises(SystemExit, match="smoke"):
        timing.render(tmp_path)

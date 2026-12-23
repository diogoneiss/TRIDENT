"""E261's reader (scripts/explore/e261_read.py) on fabricated tables, runs and fills; no real output."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e261_read  # noqa: E402


def test_selftest() -> None:
    e261_read.selftest()


def test_p_value_is_the_corrected_t() -> None:
    folds = pd.Series(np.arange(15.0) - 5.0)  # mean 2, variance 20
    statistic = 2 / np.sqrt(20 * (1 / 15 + 1 / 4))
    assert e261_read.p_value(folds) == pytest.approx(2 * e261_read.student.sf(statistic, 14))


def test_manifest_covers_the_study() -> None:
    manifest = json.loads(e261_read.MANIFEST.read_text())["variants"]
    assert {c: [k for k, e in manifest[c]["columns"].items() if e["tie_share"] > e261_read.TIED] for c in e261_read.PAIRS} == {
        c: {"letter_censor_60nan": ["xegvy", "yegvx"], "mimic-wide-donor_censor_20nan": ["spo2"]}.get(c, []) for c in e261_read.PAIRS}
    assert set(manifest["pendigits_censorq25_25nan"]["excluded"]) == {"input15", "input16"}


def test_read_refuses_uncommitted_code_and_missing_items(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["read", "--root", str(tmp_path)]  # an empty root, never the real one
    monkeypatch.setattr(e261_read.panel, "provenance", lambda argv: ("# t\n\nh", "x differs"))
    with pytest.raises(SystemExit, match="read refused: x differs"):
        e261_read.main(argv)
    monkeypatch.setattr(e261_read.panel, "provenance", lambda argv: ("# t\n\nh", ""))
    monkeypatch.setattr(e261_read.subprocess, "run", lambda *a, **k: type("Done", (), {"stdout": "?? e261_read.py"}))
    with pytest.raises(SystemExit, match="not committed"):
        e261_read.main(argv)
    monkeypatch.setattr(e261_read.subprocess, "run", lambda *a, **k: type("Done", (), {"stdout": ""}))
    for mode in ("read", "coverage"):
        with pytest.raises(SystemExit) as stop:
            e261_read.main([mode, *argv[1:]])
        out = capsys.readouterr().out
        assert stop.value.code == 3 and "0 / 57" in out and "Incomplete" in out and "## 1." not in out

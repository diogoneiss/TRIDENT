"""E245's reader (scripts/explore/e245_read.py) on fabricated tables, runs, records and fills; no real output is read."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e245_read  # noqa: E402


def test_selftest() -> None:
    e245_read.selftest()


def test_read_refuses_uncommitted_code_and_missing_items(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(e245_read, "provenance", lambda argv: ("# t\n\nh", "x differs"))
    with pytest.raises(SystemExit, match="read refused: x differs"):
        e245_read.main(["read", "--root", str(tmp_path)])  # an empty root, never the real one
    monkeypatch.setattr(e245_read, "provenance", lambda argv: ("# t\n\nh", ""))
    monkeypatch.setattr(e245_read, "REPO", tmp_path)
    monkeypatch.setattr(e245_read.subprocess, "run", lambda *a, **k: type("Done", (), {"stdout": "?? e245_read.py"}))
    with pytest.raises(SystemExit, match="this reader is not committed"):
        e245_read.main(["read", "--root", str(tmp_path)])
    monkeypatch.setattr(e245_read.subprocess, "run", lambda *a, **k: type("Done", (), {"stdout": ""}))
    with pytest.raises(SystemExit) as stop:
        e245_read.main(["read", "--root", str(tmp_path)])
    out = capsys.readouterr().out
    assert stop.value.code == 3 and "NOT READ" in out and "0 / 120" in out and "## Block" not in out

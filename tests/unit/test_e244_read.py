"""E244's and E251's reader (scripts/explore/e244_read.py) on fabricated tables, runs and fills; no real output."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e244_read  # noqa: E402


def test_selftest() -> None:
    e244_read.selftest()


@pytest.mark.parametrize(("study", "items"), [("s1", 24), ("s4", 45)])
def test_read_refuses_uncommitted_code_and_missing_items(study: str, items: int, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                                          capsys: pytest.CaptureFixture[str]) -> None:
    argv = [study, "read", "--root", str(tmp_path)]  # an empty root, never the real one
    monkeypatch.setattr(e244_read.panel, "provenance", lambda argv: ("# t\n\nh", "x differs"))
    with pytest.raises(SystemExit, match="read refused: x differs"):
        e244_read.main(argv)
    monkeypatch.setattr(e244_read.panel, "provenance", lambda argv: ("# t\n\nh", ""))
    monkeypatch.setattr(e244_read.subprocess, "run", lambda *a, **k: type("Done", (), {"stdout": "?? e244_read.py"}))
    with pytest.raises(SystemExit, match="this reader is not committed"):
        e244_read.main(argv)
    monkeypatch.setattr(e244_read.subprocess, "run", lambda *a, **k: type("Done", (), {"stdout": ""}))
    with pytest.raises(SystemExit) as stop:
        e244_read.main(argv)
    out = capsys.readouterr().out
    assert stop.value.code == 3 and "NOT READ" in out and f"0 / {items}" in out and "## 1." not in out

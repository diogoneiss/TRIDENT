"""E243's reader (scripts/explore/e243_read.py) on designed frames and fabricated runs and fills; no real output is read."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e243_read  # noqa: E402


def test_selftest() -> None:
    e243_read.selftest()


@pytest.mark.parametrize(("why", "code"), [("x differs", "read refused: x differs"), ("", 3)])
def test_read_refuses(why: str, code: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """An uncommitted reader, then an empty root (never the real one)."""
    monkeypatch.setattr(e243_read, "provenance", lambda argv: ("# h", why))
    with pytest.raises(SystemExit) as stop:
        e243_read.main(["read", "--root", str(tmp_path)])
    assert stop.value.code == code and "## 2." not in capsys.readouterr().out


@pytest.mark.parametrize(("status", "refuses"), [("?? scripts/explore/e243_read.py\n", True), ("", False)])
def test_provenance_covers_this_file(status: str, refuses: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """The panel's own check misses an untracked reader."""
    monkeypatch.setattr(e243_read.panel, "provenance", lambda argv: ("# E238\n\nRead now from commit `c`, command `a, b`, 4 processes.", ""))
    monkeypatch.setattr(e243_read.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, stdout=status))
    header, refused = e243_read.provenance(["a", "b"])
    assert bool(refused) == refuses and header.endswith(f"command `a, b`, {e243_read.PROCESSES} processes.") and "E238" not in header

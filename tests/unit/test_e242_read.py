"""E242's reader (scripts/explore/e242_read.py) on fabricated runs, results and CSVs; no real output."""

import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e242_read  # noqa: E402


def test_selftest() -> None:
    e242_read.selftest(processes=1)


@pytest.mark.parametrize(("why", "code"), [("x differs", "read refused: x differs"), ("", 3)])
def test_read_refuses(why: str, code: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """An uncommitted reader, then an empty root (never the real one)."""
    monkeypatch.setattr(e242_read, "header_of", lambda argv: ("# h", why))
    with pytest.raises(SystemExit) as stop:
        e242_read.main(["read", "--root", str(tmp_path)])
    assert stop.value.code == code and " call" not in capsys.readouterr().out


@pytest.mark.parametrize(("status", "refuses"), [("?? scripts/explore/e242_read.py\n", True), ("", False)])
def test_header_covers_this_file(status: str, refuses: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    """The panel's own check misses an untracked reader."""
    monkeypatch.setattr(e242_read, "provenance", lambda argv: ("# E238\n\nRead now.", ""))
    monkeypatch.setattr(e242_read.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, stdout=status))
    header, refused = e242_read.header_of(["a"])
    assert bool(refused) == refuses and header.endswith("\n\nRead now.") and "E242" in header and "E238" not in header

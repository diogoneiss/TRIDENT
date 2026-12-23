"""The reader of E253 and E260 (scripts/explore/e253_read.py) on fabricated runs, results and CSVs; no real output."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e253_read  # noqa: E402


def test_selftest() -> None:
    e253_read.selftest(processes=1)


@pytest.mark.parametrize("study", ["e253", "e260"])
@pytest.mark.parametrize(("why", "code"), [("x differs", "read refused: x differs"), ("", 3)])
def test_read_refuses(study: str, why: str, code: object, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    """An uncommitted reader, then an empty root (never the real one)."""
    monkeypatch.setattr(e253_read, "header_of", lambda study, argv: ("# h", why))
    with pytest.raises(SystemExit) as stop:
        e253_read.main([study, "read", "--root", str(tmp_path)])
    assert stop.value.code == code and " call" not in capsys.readouterr().out


@pytest.mark.parametrize("study", ["e253", "e260"])
def test_coverage_exits_3_while_incomplete(study: str, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as stop:
        e253_read.main([study, "coverage", "--root", str(tmp_path)])
    assert stop.value.code == 3

"""E263's and E264's reader (scripts/explore/e263_read.py) on fabricated tables, runs and fills; no real output."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import e263_read  # noqa: E402


def test_selftest() -> None:
    e263_read.selftest()


def test_manifest_covers_the_censored_tables() -> None:
    manifest = json.loads(e263_read.MANIFEST.read_text())["variants"]
    excluded = {t: len(manifest[f"{t}_censor_60nan"]["excluded"]) for t in e263_read.ORDERED}
    assert {t: n for t, n in excluded.items() if n} == {"segment": 3, "steel-plates-fault": 4}


def test_read_refuses_uncommitted_code_and_missing_items(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["read", "e263", "--root", str(tmp_path)]  # an empty root, never the real one
    monkeypatch.setattr(e263_read.panel, "provenance", lambda argv: ("# t\n\nh", "x differs"))
    with pytest.raises(SystemExit, match="read refused: x differs"):
        e263_read.main(argv)
    monkeypatch.setattr(e263_read.panel, "provenance", lambda argv: ("# t\n\nh", ""))
    monkeypatch.setattr(e263_read.subprocess, "run", lambda *a, **k: type("Done", (), {"stdout": "?? e263_read.py"}))
    with pytest.raises(SystemExit, match="not committed"):
        e263_read.main(argv)
    monkeypatch.setattr(e263_read.subprocess, "run", lambda *a, **k: type("Done", (), {"stdout": ""}))
    for args, items in ((argv, "0 / 36"), (["read", "e264", *argv[2:]], "0 / 24"), (["coverage", *argv[2:]], "0 / 24")):
        with pytest.raises(SystemExit) as stop:
            e263_read.main(args)
        out = capsys.readouterr().out
        assert stop.value.code == 3 and items in out and "Incomplete" in out and "## 1." not in out

"""The censoring generator (E261): exact counts, sides fixed across variants, a true boundary, nothing overwritten."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "datasets"))

import generate_censor as gen  # noqa: E402

ROWS = 400


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A table with continuous, tied and nearly constant columns, one categorical, and an MCAR variant to copy counts from."""
    draw = np.random.default_rng(0)
    frame = pd.DataFrame({
        "a": draw.normal(size=ROWS), "b": draw.exponential(size=ROWS), "steps": draw.integers(0, 4, ROWS),
        "c": draw.normal(size=ROWS), "zeros": np.where(np.arange(ROWS) < 380, 0.0, draw.normal(size=ROWS)),
        "kind": draw.choice(["x", "y"], ROWS), "class": draw.integers(0, 2, ROWS),
    })
    (tmp_path / "toy").mkdir()
    frame.to_csv(tmp_path / "toy" / "toy_00nan.csv", index=False)
    like = frame.copy()
    for rows, name in enumerate(["a", "b", "steps", "c", "zeros"], start=5):
        like.loc[:rows - 1, name] = np.nan
    like.to_csv(tmp_path / "toy" / "toy_mcar_20nan.csv", index=False)
    monkeypatch.setenv("TRIDENT_DATASETS_ROOT", str(tmp_path))
    monkeypatch.setattr(gen, "declared_column_types", lambda columns, target, base: (["kind"], [c for c in columns if c not in ("kind", target)]))
    return tmp_path / "toy"


def _pair(root: Path, variant: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_csv(root / "toy_00nan.csv"), pd.read_csv(root / f"{variant}.csv")


def test_counts_are_exact_and_every_other_cell_keeps_its_text(root: Path) -> None:
    entry = gen.generate("toy", "count", 0.4)["toy_censor_40nan"]
    text = [pd.read_csv(root / f"toy_{v}.csv", dtype=str, keep_default_na=False) for v in ("00nan", "censor_40nan")]
    hidden = text[1] == ""
    columns = entry["columns"]
    assert isinstance(columns, dict) and set(columns) | set(entry["excluded"]) == {"a", "b", "steps", "c", "zeros"}  # type: ignore[call-overload]
    for name in columns:
        assert int(hidden[name].sum()) == 160 == columns[name]["hidden"]
    assert not hidden[["kind", "class", *entry["excluded"]]].any().any()  # type: ignore[misc]
    assert text[1].where(~hidden, text[0]).equals(text[0])


def test_the_hidden_cells_are_the_extremes_of_the_columns_side(root: Path) -> None:
    for mode, pct, variant in (("count", 0.6, "toy_censor_60nan"), ("quantile", 0.0, "toy_censorq25_25nan")):
        entry = gen.generate("toy", mode, pct)[variant]
        complete, cut = _pair(root, variant)
        for name, column in entry["columns"].items():  # type: ignore[attr-defined]
            gone, seen = complete.loc[cut[name].isna(), name], complete.loc[cut[name].notna(), name]
            if mode == "quantile":  # strict: no tie is split
                assert gone.max() < seen.min() if column["side"] == "left" else gone.min() > seen.max()
            else:
                assert gone.max() <= seen.min() if column["side"] == "left" else gone.min() >= seen.max()
            assert (column["shift_sd"] < 0) == (column["side"] == "left")


def test_the_quantile_rule_matches_its_definition_and_the_control_its_counts(root: Path) -> None:
    out = gen.generate("toy", "quantile")
    complete, cut = _pair(root, "toy_censorq25_25nan")
    _, control = _pair(root, "toy_censorq25ctl_25nan")
    for name, column in out["toy_censorq25_25nan"]["columns"].items():  # type: ignore[attr-defined]
        x = complete[name]
        expected = x < np.quantile(x, 0.25) if column["side"] == "left" else x > np.quantile(x, 0.75)
        assert (cut[name].isna() == expected).all()
    assert cut.isna().sum().equals(control.isna().sum())
    assert not cut.isna().equals(control.isna())


def test_sides_are_balanced_and_the_same_in_every_variant_and_lower_rates_are_nested(root: Path) -> None:
    low, high = gen.generate("toy", "count", 0.4)["toy_censor_40nan"], gen.generate("toy", "count", 0.6)["toy_censor_60nan"]
    quantile = gen.generate("toy", "quantile")["toy_censorq25_25nan"]
    side = gen.sides("toy", ["a", "b", "steps", "c", "zeros"])
    assert list(side.values()).count("left") == 2
    assert side == gen.sides("toy", ["zeros", "c", "steps", "b", "a"])  # the file's column order does not matter
    for entry in (low, high, quantile):
        assert all(column["side"] == side[name] for name, column in entry["columns"].items())  # type: ignore[attr-defined]
    gaps = [pd.read_csv(root / f"toy_censor_{pp}nan.csv").isna() for pp in (40, 60)]
    shared = [c for c in gaps[0] if c in low["columns"] and c in high["columns"]]  # type: ignore[operator]
    assert "steps" in shared and (gaps[1][shared] | ~gaps[0][shared]).all().all()


def test_ties_at_the_boundary_are_counted_and_degenerate_cuts_are_excluded() -> None:
    values = np.array([0.0] * 6 + [1.0, 2.0, 3.0, 4.0])
    hidden = gen.extremes(values, 4, "left", np.arange(10))
    assert hidden.tolist() == [True] * 4 + [False] * 6
    assert gen.describe(values, hidden, "left")["tie_share"] == 1.0
    masks, entry = gen.censor("t", {"x": values, "y": np.arange(10.0)}, {"x": 6, "y": 6})
    side = gen.sides("t", ["x", "y"])
    if side["x"] == "right":  # six from the top leaves only zeros
        assert "x" in entry["excluded"] and "x" not in masks  # type: ignore[operator]
    assert not gen.beyond(np.array([0.0] * 9 + [1.0]), "left").any()  # strict: a quarter of ties hides nothing


def test_like_copies_the_siblings_counts_column_by_column(root: Path) -> None:
    gen.generate("toy", "like", like="mcar_20nan")
    _, cut = _pair(root, "toy_censor_20nan")
    assert cut.isna().sum()[lambda s: s > 0].to_dict() == {"a": 5, "b": 6, "steps": 7, "c": 8, "zeros": 9}


def test_an_intact_column_is_never_cut_and_does_not_enter_the_sides(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gen, "INTACT", {"toy": ("b",)})
    for mode, pct in (("count", 0.4), ("quantile", 0.0)):
        for variant, entry in gen.generate("toy", mode, pct).items():
            assert not _pair(root, variant)[1]["b"].isna().any()
            for name, column in entry.get("columns", {}).items():  # type: ignore[attr-defined]
                assert column["side"] == gen.sides("toy", ["a", "steps", "c", "zeros"])[name]
    with pytest.raises(SystemExit, match="not on exactly the columns"):
        gen.generate("toy", "like", like="mcar_20nan")


def test_a_rerun_is_identical_and_a_different_file_is_never_overwritten(root: Path, tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    command = ["count", "--bases", "toy", "--pct", "0.4", "--manifest", str(manifest)]
    gen.main(command)
    first = manifest.read_text()
    gen.main(command)
    assert manifest.read_text() == first and "toy_censor_40nan" in json.loads(first)["variants"]
    path = root / "toy_censor_40nan.csv"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        gen.main(command)

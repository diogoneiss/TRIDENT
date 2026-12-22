"""C15's seedable generators: matched counts, per-column streams, the outcome tilt, the noise control, the guard;
and the ``nsc`` family (MNAR with no self-censoring): the partner drives, the twin is MCAR, the pairs are checked."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "datasets"))

import mnar_family  # noqa: E402


def _complete(rows: int = 2000) -> pd.DataFrame:
    stream = np.random.default_rng(0)
    return pd.DataFrame({"a": stream.normal(size=rows), "b": stream.exponential(size=rows),
                         "class": np.where(stream.random(rows) < 0.4, "yes", "no")})


def test_outcome_hides_the_matched_count_and_tilts_toward_class_one() -> None:
    complete = _complete()
    variant = mnar_family.outcome(complete, 0.6, 3.0, seed=5)
    assert variant["class"].equals(complete["class"])
    y = mnar_family.labels(complete)  # "yes" sorts after "no", so it is class 1
    for column in ("a", "b"):
        gaps = variant[column].isna().to_numpy()
        assert gaps.sum() == round(len(complete) * 0.6)
        assert gaps[y == 1].mean() > gaps[y == 0].mean() + 0.1
        observed = ~gaps
        assert (variant.loc[observed, column] == complete.loc[observed, column]).all()


def test_each_column_has_its_own_stream() -> None:
    complete = _complete()
    both = mnar_family.outcome(complete, 0.6, 3.0, seed=5)
    alone = mnar_family.outcome(complete.drop(columns="b"), 0.6, 3.0, seed=5)
    assert both["a"].isna().equals(alone["a"].isna())
    assert not both["a"].isna().equals(mnar_family.outcome(complete, 0.6, 3.0, seed=6)["a"].isna())


def test_noise_adds_one_column_whose_gaps_follow_the_label_and_keeps_the_rest() -> None:
    mcar = _complete()
    mcar.loc[mcar.index[:300], "a"] = np.nan
    variant = mnar_family.noise(mcar, 0.6, 3.0, seed=5)
    assert list(variant.columns) == ["a", "b", mnar_family.NOISE, "class"]
    assert variant[["a", "b", "class"]].equals(mcar[["a", "b", "class"]])
    gaps = variant[mnar_family.NOISE].isna().to_numpy()
    y = mnar_family.labels(mcar)
    assert gaps.sum() == round(len(mcar) * 0.6) and gaps[y == 1].mean() > gaps[y == 0].mean() + 0.1


def test_a_multiclass_label_is_refused() -> None:
    complete = _complete()
    complete["class"] = np.arange(len(complete)) % 3
    with pytest.raises(ValueError):
        mnar_family.outcome(complete, 0.6, 3.0, seed=5)


def test_write_keeps_an_equal_file_and_refuses_a_different_one(tmp_path: Path) -> None:
    frame = _complete(50)
    path = tmp_path / "v.csv"
    mnar_family.write(frame, path)
    assert b"\r" not in path.read_bytes()  # LF on every system: the bytes the server writes
    mnar_family.write(frame, path)
    with pytest.raises(SystemExit):
        mnar_family.write(frame.assign(a=0.0), path)


def test_mcar_hides_the_matched_count_without_regard_to_class() -> None:
    complete = _complete(6000)
    variant = mnar_family.mcar(complete, 0.6, seed=5)
    y = mnar_family.labels(complete)
    for column in ("a", "b"):
        gaps = variant[column].isna().to_numpy()
        assert gaps.sum() == round(len(complete) * 0.6) and abs(gaps[y == 1].mean() - gaps[y == 0].mean()) < 0.05


def test_sign_hides_the_tail_that_raises_class_one_or_the_one_that_lowers_it() -> None:
    stream = np.random.default_rng(1)
    a = stream.normal(size=4000)
    complete = pd.DataFrame({"a": a, "class": np.where(a + stream.normal(size=4000) > 0, "yes", "no")})
    plus = mnar_family.sign(complete, 0.6, "plus", seed=5)["a"].isna().to_numpy()
    minus = mnar_family.sign(complete, 0.6, "minus", seed=5)["a"].isna().to_numpy()
    assert a[plus].mean() > a[~plus].mean() and a[minus].mean() < a[~minus].mean()


def _paired(rows: int = 6000) -> pd.DataFrame:
    """Four independent numerical columns, a string categorical between them, and an odd numerical one left over."""
    stream = np.random.default_rng(3)
    return pd.DataFrame({
        "a": stream.normal(size=rows), "b": stream.exponential(size=rows),
        "colour": stream.choice(["red", "green", "blue"], size=rows),
        "c": stream.normal(size=rows), "d": stream.normal(size=rows), "e": stream.normal(size=rows),
        "class": np.where(stream.random(rows) < 0.4, "yes", "no"),
    })


def test_nsc_pairs_the_numerical_columns_by_position_and_checks_pairs_given_by_hand() -> None:
    features = ["a", "b", "colour", "c", "d", "e"]
    assert mnar_family.partners(features, ["colour"]) == {"a": "b", "b": "a", "c": "d", "d": "c"}
    assert mnar_family.partners(features, ["colour"], [("a", "e")]) == {"a": "e", "e": "a"}
    for pairs in ([("a", "colour")], [("a", "missing")], [("a", "a")], [("a", "b"), ("b", "c")]):
        with pytest.raises(ValueError):
            mnar_family.partners(features, ["colour"], pairs)


def test_nsc_gaps_follow_the_partner_never_the_column_itself_and_every_column_loses_the_same_count() -> None:
    complete = _paired()
    variant = mnar_family.nsc(complete, 0.6, 2.0, seed=5, categorical=["colour"])
    assert variant["class"].equals(complete["class"])
    gaps = variant.drop(columns="class").isna()
    assert (gaps.sum() == round(len(complete) * 0.6)).all()  # the string categorical and the odd column too
    observed = ~gaps["colour"].to_numpy()
    assert (variant.loc[observed, "colour"] == complete.loc[observed, "colour"]).all()
    for column, partner in (("a", "b"), ("b", "a"), ("c", "d"), ("d", "c")):
        gap = gaps[column].to_numpy()
        own, driver = complete[column].to_numpy(), complete[partner].to_numpy()
        assert (driver[gap].mean() - driver[~gap].mean()) / driver.std() > 0.5
        assert abs(own[gap].mean() - own[~gap].mean()) / own.std() < 0.1  # independent columns: no self-censoring
    for column in ("e",):  # left over: outside the mechanism
        gap = gaps[column].to_numpy()
        assert all(abs(complete[other].to_numpy()[gap].mean() - complete[other].to_numpy()[~gap].mean()) < 0.1 for other in "abcd")


def test_nsc_at_slope_zero_is_the_mcar_family_cell_for_cell() -> None:
    complete = _paired().drop(columns="colour")
    twin = mnar_family.nsc(complete, 0.6, 0.0, seed=5)
    assert twin.isna().equals(mnar_family.mcar(complete, 0.6, seed=5).isna())
    assert not twin.isna().equals(mnar_family.nsc(complete, 0.6, 2.0, seed=5).isna())


def test_the_older_families_still_draw_the_cells_they_drew_before_hide_took_uniform_columns() -> None:
    complete = _complete()
    count, expected = round(len(complete) * 0.6), {}
    for position, column in enumerate(["a", "b"]):
        values = complete[column].to_numpy(dtype=float)
        w = mnar_family.norm.cdf(0.5 * (values - values.mean()) / values.std())
        stream = np.random.default_rng(np.random.SeedSequence([7, position]))
        expected[column] = np.sort(stream.choice(len(values), size=count, replace=False, p=w / w.sum()))
    variant = mnar_family.probit(complete, 0.6, 0.5, seed=7)
    for column in ("a", "b"):
        assert np.array_equal(np.flatnonzero(variant[column].isna().to_numpy()), expected[column])


def test_the_nsc_checks_tell_the_mechanism_from_its_twin_and_find_no_link_between_a_pair_s_indicators() -> None:
    stream = np.random.default_rng(4)
    shared = stream.normal(size=6000)
    complete = pd.DataFrame({"a": shared + stream.normal(size=6000), "b": shared + stream.normal(size=6000), "class": "no"})
    drivers = mnar_family.partners(["a", "b"])
    checks = mnar_family.nsc_checks(mnar_family.nsc(complete, 0.5, 2.0, seed=5), complete, drivers).set_index("column")
    twin = mnar_family.nsc_checks(mnar_family.nsc(complete, 0.5, 0.0, seed=5), complete, drivers).set_index("column")

    assert list(checks["driver"]) == ["b", "a"]
    assert (checks["auc"] > 0.8).all() and (abs(twin["auc"] - 0.5) < 0.03).all()
    assert (checks["driver_shift"] > 0.8).all() and (checks["own_shift"] > 0.2).all()  # correlated pair: inherited shift
    assert (checks["top_decile_observed"] < 0.2).all() and (abs(twin["top_decile_observed"] - 0.5) < 0.1).all()
    assert (abs(np.log(checks["pair_odds_ratio"])) < 0.15).all()
    assert (checks["r2"].between(0.15, 0.35)).all()  # the pair correlates at 0.5, so the partner explains a quarter

    linked = mnar_family.nsc(complete, 0.5, 0.0, seed=5)
    copied = np.where(np.random.default_rng(0).random(len(complete)) < 0.9, linked["a"].isna(), linked["b"].isna())
    linked["b"] = complete["b"].mask(copied)  # a colluder: b's indicator is a's in nine rows of ten
    assert (np.log(mnar_family.nsc_checks(linked, complete, drivers)["pair_odds_ratio"]) > 1).all()
    linked["b"] = complete["b"].mask(linked["a"].isna())  # the two indicators are one: no discordant pair to count
    assert mnar_family.nsc_checks(linked, complete, drivers)["pair_odds_ratio"].isna().all()


def test_the_cli_writes_the_nsc_table_and_its_drivers_with_the_declared_categoricals_left_uniform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "toy").mkdir()
    _paired(400).to_csv(tmp_path / "toy" / "toy_00nan.csv", index=False)
    (tmp_path / "declared").mkdir()
    (tmp_path / "declared" / "toy.txt").write_text("colour")
    monkeypatch.setattr(mnar_family, "CATEGORICAL_COLUMNS", tmp_path / "declared")

    arguments = ["nsc", "--bases", "toy", "--pct", "0.4", "--slope", "2", "--seed", "11", "--root", str(tmp_path)]
    assert mnar_family.main(arguments) == 0
    assert "pair_odds_ratio" in capsys.readouterr().out
    variant = pd.read_csv(tmp_path / "toy" / "toy_nsc2p0_s11_40nan.csv")
    assert (variant.drop(columns="class").isna().sum() == 160).all()
    sidecar = json.loads((tmp_path / "toy" / "toy_nsc2p0_s11_40nan.nsc.json").read_text())
    assert sidecar["drivers"] == {"a": "b", "b": "a", "c": "d", "d": "c"} and sidecar["uniform"] == ["colour", "e"]

    assert b"\r" not in (tmp_path / "toy" / "toy_nsc2p0_s11_40nan.nsc.json").read_bytes()

    assert mnar_family.main([*arguments, "--no-checks", "--pairs", "d:c", "b:a"]) == 0  # the same pairs, the same draw
    out = capsys.readouterr().out
    assert out.count("kept ") == 2 and "pair_odds_ratio" not in out
    with pytest.raises(SystemExit, match="nsc.json"):  # other pairs under the same name: refused before any write
        mnar_family.main([*arguments, "--no-checks", "--pairs", "a:c"])
    assert pd.read_csv(tmp_path / "toy" / "toy_nsc2p0_s11_40nan.csv").equals(variant)
    with pytest.raises(SystemExit):
        mnar_family.main([*arguments, "--pairs", "a"])
    assert mnar_family.main([*arguments[:6], "0", *arguments[7:], "--pairs", "a:e", "--no-checks"]) == 0
    twin = json.loads((tmp_path / "toy" / "toy_nsc0p0_s11_40nan.nsc.json").read_text())
    assert twin["drivers"] == {"a": "e", "e": "a"} and twin["uniform"] == ["b", "colour", "c", "d"]


def test_nsc_writes_the_cells_it_leaves_alone_as_the_complete_table_spells_them(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A float32 value stored as a double has 17 digits; the default parser may read it one ULP off, and the variant
    would then disagree with its complete sibling on a cell both hold, which the training loader refuses."""
    monkeypatch.setattr(mnar_family, "CATEGORICAL_COLUMNS", tmp_path / "declared")
    stream = np.random.default_rng(6)
    complete = pd.DataFrame({"a": stream.normal(size=400).astype(np.float32).astype(float),
                             "b": stream.normal(size=400).astype(np.float32).astype(float), "class": "no"})
    (tmp_path / "toy").mkdir()
    complete.to_csv(tmp_path / "toy" / "toy_00nan.csv", index=False)

    assert mnar_family.main(["nsc", "--bases", "toy", "--pct", "0.4", "--slope", "2", "--seed", "11", "--root", str(tmp_path), "--no-checks"]) == 0

    sibling = pd.read_csv(tmp_path / "toy" / "toy_00nan.csv", dtype=str)
    variant = pd.read_csv(tmp_path / "toy" / "toy_nsc2p0_s11_40nan.csv", dtype=str)
    seen = variant.notna()
    assert seen[["a", "b"]].to_numpy().sum() == 2 * 240 and variant.where(seen).equals(sibling.where(seen))

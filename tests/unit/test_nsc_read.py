"""The ``nsc`` reader (scripts/explore/nsc_read.py) on fabricated ledgers: the rule's metric, its pairing and its refusals."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import nsc_read  # noqa: E402
from src.training.imputation_metrics import score_cells  # noqa: E402

DRIVERS = {"a": "b", "b": "a"}
ROWS = 40


def _gaps(draw: int, fold: int) -> pd.DataFrame:
    """One fold's induced gaps: the paired columns ``a`` and ``b``, and ``c`` outside the mechanism, with truths."""
    stream = np.random.default_rng([draw, fold])
    parts = []
    for column in ("a", "b", "c"):
        rows = np.sort(stream.choice(ROWS, size=ROWS // 2, replace=False))
        parts.append(pd.DataFrame({"row": rows, "column": column, "kind": "numerical", "actual": stream.normal(size=len(rows))}))
    return pd.concat(parts, ignore_index=True)


def _partner_missing(gaps: pd.DataFrame) -> np.ndarray:
    scored = set(zip(gaps["row"], gaps["column"]))
    return np.array([(row, DRIVERS.get(column, column)) in scored and column in DRIVERS for row, column in zip(gaps["row"], gaps["column"])])


def _fills(gaps: pd.DataFrame, population: str, error: float, error_partner_missing: float | None = None, outside: float = 0.0) -> pd.DataFrame:
    """``gaps`` filled ``error`` above the truth, ``error_partner_missing`` where the driver is a gap too, and
    ``outside`` above it in the column outside the mechanism."""
    offsets = np.full(len(gaps), error)
    if error_partner_missing is not None:
        offsets[_partner_missing(gaps)] = error_partner_missing
    offsets[(gaps["column"] == "c").to_numpy()] = outside
    return gaps.assign(population=population, imputed=gaps["actual"] + offsets)


def _write_run(root: Path, experiment: str, variant: str, seed: int, cells_of: dict[int, pd.DataFrame]) -> Path:
    run = root / experiment / f"{variant}_s{seed}" / "results" / variant / "20261222_000000"
    (run / "metrics").mkdir(parents=True)
    (run / "imputation").mkdir()
    for fold, cells in cells_of.items():
        cells.to_csv(run / "imputation" / f"imputation_fold_{fold}_cells.csv", index=False)
    (run / "metrics" / "cv_summary.json").write_text("{}", encoding="utf-8")
    return run


def _record(data_root: Path, variant: str, drivers: dict[str, str] = DRIVERS) -> None:
    (data_root / "toy").mkdir(parents=True, exist_ok=True)
    (data_root / "toy" / f"{variant}.nsc.json").write_text(json.dumps({"family": "nsc", "drivers": drivers}), encoding="utf-8")


def _experiment(tmp_path: Path, *, twin_drivers: dict[str, str] = DRIVERS) -> None:
    """Two draws (seeds 11 and 12), five folds. On the ``nsc`` variant the reference is 0.4 high where the driver
    is a gap too and 0.1 high elsewhere, and the arm 0.1 high everywhere; on the twin both are 0.1 high. The arm's
    headline read, and its fills outside the mechanism, are far off and must never be read."""
    for seed in (11, 12):
        for slope in ("2p0", "0p0"):
            variant = f"toy_nsc{slope}_s{seed}_60nan"
            _record(tmp_path / "data", variant, DRIVERS if slope == "2p0" else twin_drivers)
            arm, reference = {}, {}
            for fold in range(1, 6):
                gaps = _gaps(seed, fold)
                high = 0.4 if slope == "2p0" else 0.1
                reference[fold] = _fills(gaps, "induced", 0.1, high)
                arm[fold] = pd.concat(
                    [_fills(gaps, "induced", 5.0), _fills(gaps, "induced_column_wise", 0.1, outside=9.0)], ignore_index=True
                )
            _write_run(tmp_path / "runs", "null", variant, seed, arm)
            _write_run(tmp_path / "runs", "b2", variant, seed, reference)


def test_the_pooled_errors_are_the_training_run_s_own_rmse_and_mae() -> None:
    gaps = _gaps(1, 1)
    cells = _fills(gaps, "induced", 0.3, 0.7).rename(columns={"imputed": "imputed_a"})
    logged = score_cells(cells.rename(columns={"imputed_a": "imputed"}), {"a": 0.0, "b": 0.0, "c": 0.0}).metrics

    measured = nsc_read.errors(cells, "a")

    assert measured["rmse"] == pytest.approx(logged["rmse_num_z"]) and measured["mae"] == pytest.approx(logged["mae_num_z"])
    assert measured["bias"] == pytest.approx(float((cells["imputed_a"] - cells["actual"]).mean()))
    assert nsc_read.errors(cells.assign(imputed_a=cells["actual"]), "a")["w1"] == 0.0


def test_w1_is_per_column_and_the_absolute_bias_does_not_let_two_columns_cancel() -> None:
    truths = np.arange(10.0)
    cells = pd.DataFrame({
        "column": ["a"] * 10 + ["b"] * 10, "actual": np.tile(truths, 2),
        "imputed_a": np.concatenate([truths[::-1] + 1, truths[::-1] - 1]),  # each column's fills are its truths shifted by one
    })

    measured = nsc_read.errors(cells, "a")

    assert measured["w1"] == pytest.approx(1.0)  # not the MAE (5.0), not one distance over the pooled cells (0.1)
    assert measured["mae"] == pytest.approx(5.0)
    assert measured["bias"] == pytest.approx(0.0) and measured["abs_bias"] == pytest.approx(1.0)


def test_a_cell_s_partner_is_missing_when_the_driver_is_a_scored_gap_of_the_same_row() -> None:
    a = pd.DataFrame({"row": [0, 0, 1, 2], "column": ["a", "b", "a", "b"], "actual": [1.0, 2.0, 3.0, 4.0], "imputed": [1.0, 2.0, 3.0, 4.0]})

    cells = nsc_read.paired_cells(a, a.iloc[::-1], DRIVERS)  # the other arm's ledger in another order

    assert dict(zip(zip(cells["row"], cells["column"]), cells["partner_missing"])) == {(0, "a"): True, (0, "b"): True, (1, "a"): False, (2, "b"): False}
    for one, other in ((a, a.iloc[:3]), (a.iloc[:3], a)):  # either arm short of the other
        with pytest.raises(ValueError, match="same cells"):
            nsc_read.paired_cells(one, other, DRIVERS)
    with pytest.raises(ValueError, match="different truths"):
        nsc_read.paired_cells(a, a.assign(actual=a["actual"] * 2), DRIVERS)


def test_names_parse_into_groups_that_pool_draws_and_point_at_the_slope_zero_twin() -> None:
    assert nsc_read.parse("mimic-sofa-donor_nsc2p0_s11_40nan") == ("mimic-sofa-donor", "2p0", "40nan", 11)
    assert nsc_read.parse("toy_nsc-2p0_s7_05nan") == ("toy", "-2p0", "05nan", 7)
    assert nsc_read.parse("electricity_60nan") is None and nsc_read.parse("kc2_probit2p0_s11_60nan") is None
    assert nsc_read.group_name("toy", "0p0", "60nan") == "toy_nsc0p0_60nan"


def test_only_the_mechanism_s_columns_are_read_each_arm_on_its_own_population(tmp_path: Path) -> None:
    _experiment(tmp_path)

    folds, columns, notes = nsc_read.read(tmp_path / "runs", "null", "b2", roots=[tmp_path / "data"])

    assert notes == [] and sorted(columns["column"].unique()) == ["a", "b"]
    whole = folds[(folds["subset"] == "all") & (folds["group"] == "toy_nsc2p0_60nan")]
    assert len(whole) == 10 and sorted(whole["draw"].unique()) == [11, 12]
    assert np.allclose(whole["rmse_a"], 0.1) and np.allclose(whole["bias_a"], 0.1)  # not the headline's 5.0, not c's 9.0
    missing = folds[(folds["subset"] == "partner_missing") & (folds["group"] == "toy_nsc2p0_60nan")]
    seen = folds[(folds["subset"] == "partner_seen") & (folds["group"] == "toy_nsc2p0_60nan")]
    assert np.allclose(missing["rmse_b"], 0.4) and np.allclose(seen["rmse_b"], 0.1)
    assert list(missing["cells"].to_numpy() + seen["cells"].to_numpy()) == list(whole["cells"])


def test_the_tables_give_the_relative_change_its_interval_and_the_rule_s_conditions(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _experiment(tmp_path)

    nsc_read.main(["null", "--against", "b2", "--root", str(tmp_path / "runs"), "--data-root", str(tmp_path / "data")])
    lines = capsys.readouterr().out.splitlines()

    folds, columns, _notes = nsc_read.read(tmp_path / "runs", "null", "b2", roots=[tmp_path / "data"])
    whole = folds[(folds["subset"] == "all") & (folds["group"] == "toy_nsc2p0_60nan")]
    mean, low, high = nsc_read.relative_interval(np.log(whole["rmse_a"] / whole["rmse_b"]))
    assert -0.75 < low < mean < high < -0.5  # 0.1 against a mix of 0.1 and 0.4
    by_column = columns[columns["group"] == "toy_nsc2p0_60nan"].assign(d=lambda c: np.log(c["rmse_a"] / c["rmse_b"])).groupby("column")["d"].mean()
    change = f"{mean:+.1%} [{low:+.1%}, {high:+.1%}]"
    absolute = next(line for line in lines if line.startswith("| toy_nsc2p0_60nan | 10 | 0.1000 |")).split(" | ")
    assert absolute[4] == change and absolute[5] == absolute[6] != change  # constant offsets: MAE and W1 move together
    assert absolute[7:11] == ["+0.100", f"{whole['bias_b'].mean():+.3f}", "0.100", f"{whole['abs_bias_b'].mean():.3f}"]
    assert 0.2 < whole["bias_b"].mean() < 0.3 and absolute[11] == f"{np.expm1(by_column.median()):+.1%}" and absolute[12] == "yes |"
    twin = next(line for line in lines if line.startswith("| toy_nsc0p0_60nan | 10 | 0.1000 | 0.1000 | +0.0% [+0.0%, +0.0%] |"))
    assert twin.endswith("| no |")
    seen = next(line for line in lines if line.startswith("| toy_nsc2p0_60nan | partner seen |")).split(" | ")
    missing = next(line for line in lines if line.startswith("| toy_nsc2p0_60nan | partner missing |")).split(" | ")
    assert seen[4:] == ["+0.0% [+0.0%, +0.0%]", "+0.0%", "+0.0%", "+0.100", "+0.100", "0.100", "0.100 |"]
    assert missing[4:] == ["-75.0% [-75.0%, -75.0%]", "-75.0%", "-75.0%", "+0.100", "+0.400", "0.100", "0.400 |"]
    assert int(seen[2].rstrip("%")) + int(missing[2].rstrip("%")) == 100
    net = next(line for line in lines if line.startswith("| toy_nsc2p0_60nan | toy_nsc0p0_60nan | 10 |"))
    assert net.endswith(f"| {change} | yes | no |")  # here the twin's change is zero, so the net is the group's


def _group(rmse_a: list[float], *, slope: str = "2p0", draw: int = 11) -> pd.DataFrame:
    return pd.DataFrame({
        "group": f"toy_nsc{slope}_60nan", "twin": "toy_nsc0p0_60nan", "slope": slope, "subset": "all", "pairs": "{}",
        "draw": draw, "seed": 11, "fold": range(1, 6), "rmse_a": rmse_a, "rmse_b": 1.0,
    })


def _net(group: pd.DataFrame, twin: pd.DataFrame) -> tuple[str, list[str]]:
    table, notes = nsc_read.net_of_twin(pd.concat([group, twin], ignore_index=True))
    return table.splitlines()[-1], notes


def test_the_twin_s_change_is_taken_off_the_group_s() -> None:
    small_gain = _group([0.995, 1.0, 0.99, 1.002, 0.993])
    costly_twin = _group([1.05, 1.06, 1.05, 1.04, 1.05], slope="0p0")

    line, notes = _net(small_gain, costly_twin)

    # 0.4% better on the pattern where the arm costs 5% without one: about 5% net, and not 0.4% or +4.6%.
    assert notes == [] and line.endswith("| -0.4% [-1.3%, +0.5%] | +5.0% [+3.7%, +6.3%] | -5.1% [-6.7%, -3.6%] | yes | no |")


def test_a_small_gain_is_neither_a_go_nor_a_no_go() -> None:
    flat_twin = _group([1.0] * 5, slope="0p0")

    # Zero inside the interval and a 2% gain inside it too: neither condition.
    assert _net(_group([0.99, 1.01, 0.98, 1.0, 0.97]), flat_twin)[0].endswith("| -1.0% [-3.9%, +2.0%] | no | no |")
    # A gain of 2% is excluded although zero is not: the No-Go's condition alone.
    assert _net(_group([0.995, 1.0, 0.99, 1.002, 0.993]), flat_twin)[0].endswith("| -0.4% [-1.3%, +0.5%] | no | yes |")
    assert _net(_group([1.05, 1.06, 1.05, 1.04, 1.05]), flat_twin)[0].endswith("| no | yes |")
    unpaired, notes = _net(_group([0.99, 1.01, 0.98, 1.0, 0.97]), flat_twin[flat_twin["fold"] < 3])
    assert "| 2 |" in unpaired and notes == ["- toy_nsc2p0_60nan: 3 of 5 folds have no twin fold on draw, seed and fold"]


def test_two_draws_under_one_training_seed_pair_with_their_own_twin_folds() -> None:
    group = pd.concat([_group([0.9] * 5, draw=11), _group([0.8] * 5, draw=12)])
    twin = pd.concat([_group([1.0] * 5, slope="0p0", draw=11), _group([0.8] * 5, slope="0p0", draw=12)])

    line, notes = _net(group, twin)

    assert notes == [] and "| 10 |" in line  # draw 12's gain is its twin's too: half of the pairs net to zero
    assert f"| {np.expm1(np.log(0.9) / 2):+.1%} [" in line


def test_a_missing_record_of_the_pairs_and_a_twin_paired_otherwise_are_refused(tmp_path: Path) -> None:
    _experiment(tmp_path, twin_drivers={"a": "c", "c": "a"})
    folds, columns, _notes = nsc_read.read(tmp_path / "runs", "null", "b2", roots=[tmp_path / "data"])
    with pytest.raises(ValueError, match="its twin: the variants were generated with different pairs"):
        nsc_read.net_of_twin(folds)
    one_group = folds.assign(group="toy_nsc2p0_60nan")  # as if two draws of one group had been paired differently
    with pytest.raises(ValueError, match="toy_nsc2p0_60nan: the variants were generated with different pairs"):
        nsc_read.absolute(one_group, columns)
    with pytest.raises(FileNotFoundError, match="--data-root"):
        nsc_read.read(tmp_path / "runs", "null", "b2", roots=[tmp_path / "elsewhere"])


def test_the_record_is_found_under_any_of_the_roots_the_external_one_by_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _record(tmp_path / "external", "toy_nsc2p0_s11_60nan")

    assert nsc_read.drivers_of([tmp_path / "checkout", tmp_path / "external"], "toy_nsc2p0_s11_60nan") == DRIVERS
    monkeypatch.setattr(nsc_read, "DATA_ROOT", tmp_path / "checkout")
    monkeypatch.delenv(nsc_read.EXTERNAL_ROOT, raising=False)
    assert nsc_read.data_roots() == [tmp_path / "checkout"]
    monkeypatch.setenv(nsc_read.EXTERNAL_ROOT, str(tmp_path / "external"))
    assert nsc_read.drivers_of(nsc_read.data_roots(), "toy_nsc2p0_s11_60nan") == DRIVERS


def test_arms_that_cannot_be_paired_are_refused_by_name(tmp_path: Path) -> None:
    variant = "toy_nsc2p0_s11_60nan"
    _record(tmp_path / "data", variant)
    gaps = {fold: _gaps(11, fold) for fold in (1, 2)}
    _write_run(tmp_path / "runs", "b2", variant, 11, {fold: _fills(gaps[fold], "induced", 0.1) for fold in (1, 2)})

    # The arm scored its gaps without score_column_wise: no cells of the read, said as such.
    _write_run(tmp_path / "runs", "plain", variant, 11, {fold: _fills(gaps[fold], "induced", 0.1) for fold in (1, 2)})
    with pytest.raises(ValueError, match="plain has no induced_column_wise cells.*score_column_wise"):
        nsc_read.read(tmp_path / "runs", "plain", "b2", roots=[tmp_path / "data"])
    # A fold's ledger is missing on one side.
    _write_run(tmp_path / "runs", "short", variant, 11, {1: _fills(gaps[1], "induced_column_wise", 0.1)})
    with pytest.raises(ValueError, match="different folds"):
        nsc_read.read(tmp_path / "runs", "short", "b2", roots=[tmp_path / "data"])
    # A fill that is not a number names its ledger.
    broken = _fills(gaps[2], "induced_column_wise", 0.1)
    broken.loc[0, "imputed"] = np.nan
    _write_run(tmp_path / "runs", "nan", variant, 11, {1: _fills(gaps[1], "induced_column_wise", 0.1), 2: broken})
    with pytest.raises(ValueError, match="imputation_fold_2_cells.csv: a induced_column_wise cell is not"):
        nsc_read.read(tmp_path / "runs", "nan", "b2", roots=[tmp_path / "data"])
    # Both runs finished and neither kept a ledger: left out, and said.
    _write_run(tmp_path / "runs", "bare", variant, 11, {})
    _write_run(tmp_path / "runs", "bare-ref", variant, 11, {})
    folds, _columns, notes = nsc_read.read(tmp_path / "runs", "bare", "bare-ref", roots=[tmp_path / "data"])
    assert not len(folds) and notes == [f"- {variant} seed 11: no cell ledger in either experiment"]


def test_a_variant_one_experiment_lacks_is_named_and_nothing_to_read_says_so(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _record(tmp_path / "data", "toy_nsc2p0_s11_60nan")
    _write_run(tmp_path / "runs", "null", "toy_nsc2p0_s11_60nan", 11, {1: _fills(_gaps(11, 1), "induced_column_wise", 0.1)})
    _write_run(tmp_path / "runs", "null", "toy_60nan", 11, {1: _fills(_gaps(11, 1), "induced", 0.1)})

    _folds, _columns, notes = nsc_read.read(tmp_path / "runs", "null", "b2", roots=[tmp_path / "data"])
    assert notes == ["- toy_nsc2p0_s11_60nan seed 11: in one experiment only"]
    nsc_read.main(["null", "--against", "b2", "--root", str(tmp_path / "runs"), "--data-root", str(tmp_path / "data")])
    assert "no nsc variant finished in both" in capsys.readouterr().out

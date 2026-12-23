"""The TRIDENT side of the external-imputer contract (scripts/experiments/external_imputer_run.py), with stdlib-only
fake workers on credit-g_20nan (mixed columns); no imputer is installed or run."""

import csv
import json
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT))

from scripts.experiments import external_imputer_run as external  # noqa: E402
from scripts.experiments.external_imputer_run import FOLDS, Fold, fold_directory, main  # noqa: E402
from scripts.experiments.fold_fills_export import read_fills  # noqa: E402
from scripts.explore import e238_panel  # noqa: E402
from src.embedder import as_category_strings  # noqa: E402
from src.training.data import build_folds, fold_scaled  # noqa: E402
from src.training.imputation_baselines import MeanModeImputer, score_baselines  # noqa: E402

VARIANT, SEED = "credit-g_20nan", 7001
ITEM = f"{VARIANT}_s{SEED}"
needs_table = pytest.mark.skipif(not (ROOT / f"datasets/processed_datasets/credit-g/{VARIANT}.csv").exists(), reason="the CSV is not tracked")

# A worker of the contract: {choose} turns a column's observed training strings into a fill.
WORKER = """
import collections, csv, json, os, random, statistics, sys
folder = sys.argv[1]
meta = json.load(open(f"{folder}/meta.json"))
def read(name):
    with open(f"{folder}/{name}", newline="") as stream:
        return list(csv.DictReader(stream))
train, test = read("train.csv"), read("test.csv")
draw = random.Random(0)
def fill(name):
    seen = [row[name] for row in train if row[name]]
    CHOOSE
    if name in meta["numerical"]:
        return repr(statistics.fmean(map(float, seen)))
    counts = collections.Counter(seen)
    return min(counts, key=lambda value: (-counts[value], value))
with open(f"{folder}/fills.csv", "w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["row", "column", "value"])
    writer.writerows([i, name, fill(name)] for i, row in enumerate(test) for name in meta["columns"] if not row[name])
json.dump({"contract": 1, "status": "ok", "error": None, "imputer": "fake", "transductive": True, "seconds_impute": 1.5,
           "peak_rss_mb": 10.0, "threads": int(os.environ["IMPUTER_THREADS"]), "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
           "wait": os.environ["OMP_WAIT_POLICY"]}, open(f"{folder}/result.json", "w"))
"""


def _project(path: Path, worker: str) -> Path:
    (path / ".venv" / "bin").mkdir(parents=True)
    (path / ".venv" / "bin" / "python").symlink_to(sys.executable)
    (path / "worker.py").write_text(worker)
    return path


def _scored(root: Path, choose: str) -> Path:
    project = _project(root / "project", WORKER.replace("CHOOSE", choose))
    assert main(["run", str(root / "work"), str(project), VARIANT, str(SEED), "--threads", "2"]) == 0
    assert main(["score", str(root / "work"), str(root / "out"), "fake", VARIANT, str(SEED)]) == 0
    return root


@pytest.fixture(scope="module")
def mean_mode(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _scored(tmp_path_factory.mktemp("mean_mode"), "pass")


@pytest.fixture(scope="module")
def draws(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _scored(tmp_path_factory.mktemp("draws"), "return draw.choice(seen)")


@needs_table
def test_a_mean_mode_black_box_scores_as_the_mean_mode(mean_mode: Path) -> None:
    rows = pd.read_csv(mean_mode / "out" / f"{ITEM}.csv")
    assert list(rows["fold"]) == list(FOLDS)
    black, naive = "impute/induced/baseline/fake", "impute/induced/baseline/mean_mode"
    for metric in ("impute_score", "rmse_num_z", "mae_num_z", "macro_f1_cat", "acc_cat"):  # fmean and pandas' mean: the last bit
        assert rows[f"{black}/{metric}"].to_numpy() == pytest.approx(rows[f"{naive}/{metric}"].to_numpy(), rel=1e-12)
    for metric in ("impute_score", "dist_score", "sw_score"):
        assert rows[f"{black}/{metric}"].to_numpy() == pytest.approx(1.0, rel=1e-9)
    for key, value in (("fold_preprocessing_fold", 1), ("transductive", 1), ("impute_seconds", 1.5), ("peak_rss_mb", 10)):
        assert (rows[f"{black}/{key}"] == value).all()
    assert "impute/masked/baseline/mean_mode/rmse_num_z" in rows and not any(c.startswith("impute/masked/baseline/fake") for c in map(str, rows.columns))
    assert sorted(p.name for p in (mean_mode / "out" / "fills").iterdir()) == [f"{ITEM}_fold{k}.csv" for k in FOLDS]
    result = json.loads((fold_directory(mean_mode / "work", VARIANT, SEED, 1) / "result.json").read_text())
    assert (result["threads"], result["gpu"], result["wait"]) == (2, "", "PASSIVE")


@needs_table
def test_the_exported_inputs_are_the_fold_and_nothing_else(mean_mode: Path) -> None:
    whole = e238_panel.load(VARIANT)
    for k, split in enumerate(build_folds(whole.frame, whole.label_column, 5, SEED), start=1):
        directory = fold_directory(mean_mode / "work", VARIANT, SEED, k)
        assert {p.name for p in directory.iterdir()} == {"train.csv", "test.csv", "meta.json", "worker.log", "fills.csv", "result.json"}
        meta = json.loads((directory / "meta.json").read_text())
        assert set(meta) == {"contract", "variant", "seed", "fold", "columns", "numerical", "categorical", "n_train", "n_test"}
        assert whole.label_column not in meta["columns"] and sorted(meta["columns"]) == sorted(meta["numerical"] + meta["categorical"])
        frame = fold_scaled(whole, split).frame
        # The training rows alone, so the validation rows are absent, and the variant's own cells, gaps empty: no truth.
        for name, rows in (("train", split.train_indices), ("test", split.test_indices)):
            table = pd.read_csv(directory / f"{name}.csv", dtype=str, keep_default_na=False)
            assert list(table.columns) == meta["columns"] and len(table) == len(rows) == meta[f"n_{name}"]
            for column in meta["columns"]:
                want, got = frame[column].iloc[np.asarray(rows)], table[column]
                seen = want.notna().to_numpy()
                assert (got[~seen] == "").all() and (got[seen] != "").all()
                if column in meta["numerical"]:
                    assert (got[seen].map(float).to_numpy() == want[seen].to_numpy(dtype=float)).all()
                else:
                    assert (got[seen].to_numpy() == [f"c:{value}" for value in as_category_strings(want[seen])]).all()


def test_categories_keep_tridents_spelling() -> None:
    frame = pd.DataFrame({"day": [3, 4, 3], "gap": [1.0, np.nan, 2.0], "word": ["NA", None, 'a,"b'], "x": [0.1 + 0.2, np.nan, -1e-17]})
    lines = list(csv.reader(external.table_bytes(frame, ["day", "gap", "word"]).decode().splitlines()))
    assert lines == [["day", "gap", "word", "x"], ["c:3", "c:1.0", "c:NA", "0.30000000000000004"], ["c:4", "", "", ""],
                     ["c:3", "c:2.0", 'c:a,"b', "-1e-17"]]


@pytest.fixture
def fold() -> Fold:
    train = pd.DataFrame({"x": [0.0, 1.0], "u": ["p", "q"]})
    return Fold(1, train, pd.DataFrame({"x": [np.nan, 2.0], "u": ["unseen", np.nan]}), ["x"], ["u"])


@pytest.mark.parametrize(("lines", "why"), [
    (["0,x,0.5"], "1 missing cells not filled, 0 extra"),
    (["0,x,0.5", "1,u,c:p", "1,u,c:p"], "twice"),
    (["0,x,0.5", "1,u,c:p", "1,x,0.5"], "0 missing cells not filled, 1 extra"),
    (["0,x,nan", "1,u,c:p"], "not finite"),
    (["0,x,inf", "1,u,c:p"], "not finite"),
    (["0,x,0.5", "1,u,c:unseen"], "not a category"),
    (["0,x,0.5", "1,u,p"], "not a category"),
])
def test_a_wrong_answer_is_refused(fold: Fold, lines: list[str], why: str, tmp_path: Path) -> None:
    path = tmp_path / "fills.csv"
    path.write_text("\n".join(["row,column,value", "0,x,0.5", "1,u,c:q"]) + "\n")
    assert external.read_answer(path, fold) == {(0, "x"): 0.5, (1, "u"): "q"}
    path.write_text("\n".join(["row,column,value", *lines]) + "\n")
    with pytest.raises(ValueError, match=why):
        external.read_answer(path, fold)


def test_a_cell_the_imputer_saw_is_never_scored(fold: Fold) -> None:
    imputer = external.ExternalImputer("fake", {(0, "x"): 0.5, (1, "u"): "q"}, ["u"])
    gaps = fold.test.isna().to_numpy()
    assert imputer.impute(fold.test, gaps).to_numpy(dtype=object).tolist() == [[0.5, "unseen"], [2.0, "q"]]
    with pytest.raises(ValueError, match="value of a scored cell"):
        imputer.impute(fold.test, ~gaps)


@needs_table
def test_naive_scores_the_mean_mode_only_and_catches_a_tampered_input(mean_mode: Path, tmp_path: Path) -> None:
    work = tmp_path / "work"
    shutil.copytree(mean_mode / "work", work)
    assert main(["naive", str(work), str(tmp_path / "naive"), VARIANT, str(SEED)]) == 0
    rows, scored = pd.read_csv(tmp_path / "naive" / f"{ITEM}.csv"), pd.read_csv(mean_mode / "out" / f"{ITEM}.csv")
    keys = [c for c in map(str, scored.columns) if "/mean_mode/" in c]
    assert list(rows.columns) == ["variant", "seed", "fold", *keys] and rows[keys].equals(scored[keys])
    assert main(["naive", "none", str(tmp_path / "unchecked"), VARIANT, str(SEED)]) == 0
    with pytest.raises(SystemExit, match="no exported fold"):
        main(["naive", str(tmp_path / "typo"), str(tmp_path / "again"), VARIANT, str(SEED)])
    path = fold_directory(work, VARIANT, SEED, 3) / "test.csv"
    header, first, second, *rest = path.read_text().splitlines()
    path.write_text("\n".join([header, second, first, *rest]) + "\n")
    with pytest.raises(ValueError, match="test.csv is not fold 3"):
        main(["naive", str(work), str(tmp_path / "again"), VARIANT, str(SEED)])
    with pytest.raises(ValueError, match="test.csv is not fold 3"):
        main(["score", str(work), str(tmp_path / "scored"), "fake", VARIANT, str(SEED)])
    assert not (tmp_path / "again").exists() and not list((tmp_path / "scored").glob("*.csv"))


@needs_table
def test_a_result_of_another_contract_is_not_scored(mean_mode: Path, tmp_path: Path) -> None:
    work = tmp_path / "work"
    shutil.copytree(mean_mode / "work", work)
    path = fold_directory(work, VARIANT, SEED, 2) / "result.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "contract": 2}))
    with pytest.raises(SystemExit, match=r"folds \[2\] have no ok result of fake under contract 1"):
        main(["score", str(work), str(tmp_path / "out"), "fake", VARIANT, str(SEED)])
    assert not (tmp_path / "out").exists()


@needs_table
def test_partial_scores_the_ok_folds_only(draws: Path, tmp_path: Path) -> None:
    work, out = tmp_path / "work", tmp_path / "out"
    shutil.copytree(draws / "work", work)
    command = ["score", str(work), str(out), "fake", VARIANT, str(SEED)]
    second, fourth = (fold_directory(work, VARIANT, SEED, k) for k in (2, 4))
    (second / "result.json").write_text(json.dumps({"status": "failed", "error": "over 3600 s"}) + "\n")  # as run writes it
    (fourth / "result.json").unlink()  # a killed worker leaves its log alone
    with pytest.raises(SystemExit, match=r"folds \[2, 4\] have no ok result"):
        main(command)
    ok = (fourth / "worker.log").read_bytes()
    (fourth / "worker.log").unlink()
    with pytest.raises(SystemExit, match=r"folds \[4\] have no ok result"):  # never run is not failed
        main([*command, "--partial"])
    (fourth / "worker.log").write_bytes(ok)
    third = fold_directory(work, VARIANT, SEED, 3) / "result.json"
    kept = third.read_text()
    third.write_text(json.dumps({**json.loads(kept), "contract": 2}))
    with pytest.raises(SystemExit, match=r"folds \[3\] have no ok result"):
        main([*command, "--partial"])
    third.write_text(kept)
    assert not out.exists()
    assert main([*command, "--partial"]) == 0
    whole = pd.read_csv(draws / "out" / f"{ITEM}.csv")
    pd.testing.assert_frame_equal(pd.read_csv(out / f"{ITEM}.csv"), whole[whole["fold"].isin([1, 3, 5])].reset_index(drop=True))
    assert sorted(p.name for p in (out / "fills").iterdir()) == [f"{ITEM}_fold{k}.csv" for k in (1, 3, 5)]
    for k in (1, 3, 5):
        (fold_directory(work, VARIANT, SEED, k) / "result.json").unlink()
    with pytest.raises(SystemExit, match="no ok fold"):
        main([*command[:2], str(tmp_path / "none"), *command[3:], "--partial"])
    assert not (tmp_path / "none").exists()


@needs_table
def test_a_failed_fold_is_reported_and_only_it_is_run_again(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work, run = tmp_path / "work", ["run", str(tmp_path / "work"), str(tmp_path / "project"), VARIANT, str(SEED), "--folds", "1,2"]
    good = WORKER.replace("CHOOSE", "pass")
    project = _project(tmp_path / "project", "import sys\nif sys.argv[1].endswith('fold2'):\n    sys.exit('boom')\n" + good)
    assert main(run) == 1
    assert "FAILED " + f"{ITEM}_fold2" in capsys.readouterr().out
    assert "boom" in (fold_directory(work, VARIANT, SEED, 2) / "worker.log").read_text()
    with pytest.raises(SystemExit, match=r"folds \[2, 3, 4, 5\] have no ok result"):
        main(["score", str(work), str(tmp_path / "out"), "fake", VARIANT, str(SEED)])
    (project / "worker.py").write_text(good)
    assert main(run) == 0
    out = capsys.readouterr().out
    assert f"SKIP {ITEM}_fold1" in out and f"DONE {ITEM}_fold2" in out


@needs_table
def test_dist_and_sw_scores_are_the_panels_own(draws: Path, tmp_path: Path) -> None:
    """The panel's ``item_unit`` on a run directory made of these folds, reading the fills file ``score`` wrote."""
    run = tmp_path / "run"
    (run / "metrics").mkdir(parents=True)
    (run / "imputation").mkdir()
    raw: list[dict[str, float]] = []
    per_column: list[pd.DataFrame] = []

    def ledger(fold: Fold, cells: pd.DataFrame, naive: Mapping[str, float | str]) -> Mapping[str, float]:
        if (cells["population"] == "induced").all():
            imputer = MeanModeImputer(fold.numerical, fold.categorical)
            imputer.fit(fold.train)
            scored = score_baselines([imputer], fold.test, cells, naive)
            raw.append({"fold": fold.number, **{f"impute/induced/{key}": value for key, value in scored.metrics.items()}})
            per_column.append(scored.per_column.assign(fold=fold.number, population="induced"))
            cells.to_csv(run / "imputation" / f"imputation_fold_{fold.number}_cells.csv", index=False)
        return {}

    external.visit(VARIANT, SEED, FOLDS, ledger)
    pd.DataFrame(raw).to_csv(run / "metrics" / "raw_fold_metrics.csv", index=False)
    pd.concat(per_column).to_csv(run / "metrics" / "per_column_imputation.csv", index=False)
    panel = e238_panel.item_unit(e238_panel.Task(e238_panel.Item(VARIANT, SEED, 1), run, {"fake": draws / "out" / "fills"}))
    assert not panel.problems
    theirs = {row.fold: row for row in panel.rows if row.method == "fake"}
    rows = pd.read_csv(draws / "out" / f"{ITEM}.csv").set_index("fold")
    assert len(read_fills(draws / "out" / "fills" / f"{ITEM}_fold1.csv"))
    for k in FOLDS:
        mine = rows.loc[k]
        assert theirs[k].check1 is None
        assert mine["impute/induced/baseline/fake/impute_score"] == pytest.approx(theirs[k].rescored, rel=1e-9)
        assert mine["impute/induced/baseline/fake/dist_score"] == pytest.approx(theirs[k].dist_score, rel=1e-9)
        assert mine["impute/induced/baseline/fake/sw_score"] == pytest.approx(theirs[k].sw_score, rel=1e-9)
        assert mine["impute/induced/baseline/fake/dist_score"] < 0.9  # draws are not the mean/mode's 1.0


def test_a_worker_over_the_limit_is_stopped_and_recorded_as_failed(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project = _project(tmp_path / "project", "import time\ntime.sleep(60)\n")
    assert main(["run", str(tmp_path / "work"), str(project), VARIANT, str(SEED), "--folds", "1", "--limit", "0.5"]) == 1
    assert "over 0.5 s" in capsys.readouterr().out

"""E275's downstream half (P3, ticket imputation-protocol/141): TabPFN v3.5's draws against its mean, read by E268's procedure. CPU only.

    uv run --python 3.11 python -B scripts/explore/e275_downstream.py units                 # E268's 192 "variant seed" units, dearest first
    uv run --python 3.11 python -B scripts/explore/e275_downstream.py run <variant> <seed>  # one CSV; prints seconds, never a score
    uv run --python 3.11 python -B scripts/explore/e275_downstream.py coverage | summary [<FAILED unit>...] | selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set. ``e268_downstream.run_unit`` does the join, its checks and the fits,
with the four arms as its methods: each classifier trains and tests on one arm's fills (``train`` = ``filled``). The complete table, B2 and
mean/mode are refitted beside, and must read as E268 stored them, or the unit stops. ``POOLED`` is multiple imputation: per classifier,
the probabilities averaged over the three draws, then scored. It stays in the unit CSVs (``csv/``). ``summary`` writes ``summary.csv``, a row a
(variant, seed, fold, arm), over the four classifiers and, for ``draw``, the three draws' scores. It prints no score, and exits 3 while a
unit is open, or FAILED and not named on the command line (``<variant>_s<seed>``; naming it says its failure was explained). It also refuses
while scripts, src or the tickets hold uncommitted changes.
"""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.explore import e268_downstream as e268  # noqa: E402, I001  # first: it sets one BLAS thread before numpy loads

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from scripts.experiments.fold_fills_export import KEYS as CELL  # noqa: E402
from scripts.experiments.imputer_utility import _pr_auc  # noqa: E402
from scripts.explore import e238_downstream as d, e238_panel as panel  # noqa: E402
from scripts.explore.e236_read import SEEDS, last_status  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.report import finished_runs  # noqa: E402

DRAWS = Path(os.environ.get("E275_DRAWS", "/scratch/diogoneiss/explore/e275-draws"))
OUT = Path(os.environ.get("E275_OUT", "/scratch/diogoneiss/explore/e275-downstream"))
STORED = e268.OUT / "csv"
MEAN, POOLED = "e8_alone_mean", "e8_alone_draw_pooled"
DRAW = tuple(f"e8_alone_draw_{i}" for i in (1, 2, 3))
KEYS = ["fold", "train", "method", "learner"]
RUN_UNIT, SOURCES = e268.run_unit, e268.sources  # the real ones: ``run`` and ``unit`` replace them


def unit(variant: str, seed: int) -> tuple[pd.DataFrame, dict[str, str]]:
    record = DRAWS / f"{variant}_s{seed}.csv"
    if not record.exists():
        raise SystemExit(f"{variant} {seed}: no {record}")
    b2 = SOURCES(variant, seed)[0]
    asked: list[tuple[Any, Any, pd.Series, float]] = []  # one per row of run_unit's table, in its order

    def noted(model: Any, x: pd.DataFrame, y: pd.Series) -> float:
        value = _pr_auc(model, x, y)
        asked.append((model.classes_, model.predict_proba(x), y, value))
        return value

    files = {arm: (record.parent / "fills", record) for arm in (MEAN, *DRAW)}
    with patch.multiple(e268, sources=lambda *_: (b2, files, {}), _pr_auc=noted, OWN_SEED=None):
        frame, absent = RUN_UNIT(variant, seed)
    assert frame["prauc"].tolist() == [value for *_, value in asked], "a row and its probabilities came apart"
    stored = STORED / f"{variant}_s{seed}.csv"
    if stored.exists():  # every unit of ``units`` has one
        ours = frame[~frame["method"].isin(files)].set_index(KEYS)[["f1", "prauc"]]
        gap = float((ours - pd.read_csv(stored).set_index(KEYS)[["f1", "prauc"]].reindex(ours.index)).abs().to_numpy().max())
        if not gap <= d.SAME:
            raise ValueError(f"{variant} {seed}: B2, mean/mode or the complete table reads unlike E268's CSV, by up to {gap:.2e}")
    pooled = []
    for (fold, train, learner), rows in frame[frame["method"].isin(DRAW)].groupby(["fold", "train", "learner"], sort=False):
        assert len(rows) == len(DRAW)
        classes, _, y, _ = asked[rows.index[0]]
        assert all(np.array_equal(classes, asked[i][0]) for i in rows.index)
        chances = np.mean([asked[i][1] for i in rows.index], axis=0)
        model = SimpleNamespace(classes_=classes, predict_proba=lambda _, chances=chances: chances)
        pooled.append({"variant": variant, "seed": seed, "fold": fold, "train": train, "method": POOLED, "learner": learner,
                       "f1": float(f1_score(y, classes[chances.argmax(axis=1)], average="macro")), "prauc": _pr_auc(model, y.to_frame(), y)})
    return pd.concat([frame, pd.DataFrame(pooled)], ignore_index=True), absent


def run(variant: str, seed: int) -> None:
    with patch.multiple(e268, OUT=OUT, run_unit=unit):
        e268.run(variant, seed)


def lost() -> tuple[list[str], list[str]]:
    """Units without a CSV: those still open, and those whose last word in ``progress.log`` is FAILED."""
    with patch.object(e268, "OUT", OUT):
        missing = e268.missing()
    last = last_status(OUT.parent, OUT.name)
    failed = [name for name in missing if last.get(name) == "FAILED"]
    return [name for name in missing if name not in failed], failed


def averaged(frame: pd.DataFrame) -> pd.DataFrame:
    """The mean of the classifiers' scores, and of the draws' for ``draw``. Never of their fills or probabilities."""
    arms = {MEAN: "mean", **dict.fromkeys(DRAW, "draw")}
    rows = frame[(frame["train"] == "filled") & frame["method"].isin(arms)]
    rows = rows.assign(arm=rows["method"].map(arms))
    groups = rows.groupby(["variant", "seed", "fold", "arm"])
    out = groups[["prauc", "f1"]].mean().reset_index()
    whole = {"mean": len(e268.LEARNERS), "draw": len(e268.LEARNERS) * len(DRAW)}
    if (len(out) != frame[["variant", "seed"]].drop_duplicates().shape[0] * 5 * 2 or not np.isfinite(rows[["prauc", "f1"]]).all(axis=None)
            or (groups.size().to_numpy() != out["arm"].map(whole).to_numpy()).any()):
        raise ValueError("a unit's CSV lacks a fold, an arm, a classifier or a value")
    return out


def summary(named: Sequence[str]) -> int:
    still, failed = lost()
    if still:
        print(f"NOT READ: {len(still)} units open, e.g. {still[:3]}", file=sys.stderr)
        return 3
    if set(failed) != set(named):
        print(f"NOT READ: FAILED units {sorted(failed)}; explain them, then name them on the command line", file=sys.stderr)
        return 3
    names = [name for v, s in e268.units() if (name := f"{v}_s{s}") not in failed]
    out = averaged(pd.concat([pd.read_csv(OUT / "csv" / f"{name}.csv") for name in names], ignore_index=True))
    partial = OUT / "summary.partial"
    out.to_csv(partial, index=False)
    partial.rename(OUT / "summary.csv")
    print(f"DONE {OUT / 'summary.csv'}: {len(names)} units, {len(out)} rows, FAILED {failed}")
    return 0


def selftest() -> None:
    """Three fabricated units (``e238_panel``) through the real join, checks and classifiers. The arms are four classics' fills renamed, so they
    must read as E268's own run of those classics does."""
    here, variant = sys.modules[__name__], "cmc_20nan"
    twins = dict(zip((MEAN, *DRAW), ("knn10", "hgb", "missforest", "ice")))
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        prepared, complete = panel._fabricate(root, {1: [variant]})[variant], panel._fake_tables(np.random.default_rng(0))[variant][1]
        whole = replace(prepared, scaler=StandardScaler().fit(prepared.frame[list(prepared.numerical_columns)]))  # undone by run_unit
        runs, fills = finished_runs(root, B2_ARMS[1]), root / "e238-panel" / "classics" / "fills"
        (root / "draws" / "fills").mkdir(parents=True)
        (root / "stored").mkdir()
        names = {seed: f"{variant}_s{seed}" for seed in SEEDS}
        for seed, name in names.items():
            record = pd.read_csv(runs[variant, seed] / "metrics" / "raw_fold_metrics.csv")
            record[["fold"]].assign(**{f"{d.P}/baseline/{arm}/impute_score": record[f"{d.P}/baseline/{twin}/impute_score"] for arm, twin in twins.items()}
                                    ).to_csv(root / "draws" / f"{name}.csv", index=False)
            for k in panel.FOLDS:
                table = pd.read_csv(fills / f"{name}_fold{k}.csv", dtype=str, keep_default_na=False)
                table[["fold", *CELL]].assign(**{arm: table[twin] for arm, twin in twins.items()}).to_csv(root / "draws" / "fills" / f"{name}_fold{k}.csv", index=False)
        with (patch.multiple(here, DRAWS=root / "draws", OUT=root / "out", STORED=root / "stored", SOURCES=lambda v, s: (runs[v, s], {}, {})),
              patch.multiple(e268, prepare_dataset=lambda _: whole, load_complete_sibling=lambda _: complete, units=lambda: [(variant, s) for s in names]),
              patch.object(d, "_model", d._small_model), contextlib.redirect_stdout(io.StringIO()) as said, contextlib.redirect_stderr(said)):
            for seed, name in names.items():
                record_path = runs[variant, seed] / "metrics" / "raw_fold_metrics.csv"
                with patch.multiple(e268, sources=lambda v, s: (runs[v, s], {t: (fills, record_path) for t in twins.values()}, {}), OWN_SEED=None):
                    reference = RUN_UNIT(variant, seed)[0]
                reference.to_csv(root / "stored" / f"{name}.csv", index=False)
                assert summary([]) == 3 and not (root / "out" / "summary.csv").exists()
                run(variant, seed)
                got = pd.read_csv(root / "out" / "csv" / f"{name}.csv")
                assert set(got["method"]) == {"truth", "b2", "mean_mode", "none", *twins, POOLED} and set(got["variant"]) == {variant}
                for arm, twin in twins.items():
                    a, b = (f[f["method"] == m].set_index(["fold", "train", "learner"])[["f1", "prauc"]] for f, m in ((got, arm), (reference, twin)))
                    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-12)
            assert not any(word in said.getvalue() for word in ("prauc", "f1")), said.getvalue()
            assert lost() == ([], []) and summary(["x_s1"]) == 3 and summary([]) == 0
            table = pd.read_csv(root / "out" / "summary.csv")
            assert list(table.columns) == ["variant", "seed", "fold", "arm", "prauc", "f1"] and len(table) == 3 * 5 * 2
            by_hand = got[(got["train"] == "filled") & (got["fold"] == 2)]
            for measure in ("prauc", "f1"):
                last = table[(table["seed"] == seed) & (table["fold"] == 2)].set_index("arm")[measure]
                assert np.isclose(last["mean"], by_hand.loc[by_hand["method"] == MEAN, measure].mean())
                assert np.isclose(last["draw"], by_hand.loc[by_hand["method"].isin(DRAW), measure].mean()) and last["mean"] != last["draw"]
            rows_of = [set(got.loc[got["method"] == m, ["fold", "train", "learner"]].itertuples(index=False, name=None)) for m in (POOLED, MEAN)]
            assert rows_of[0] == rows_of[1], "the averaged probabilities keep their training regime"
            done = root / "out" / "csv" / f"{name}.csv"
            for spoilt in (got.iloc[1:].loc[lambda f: ~((f["method"] == DRAW[1]) & (f["fold"] == 3))], got.assign(prauc=np.nan)):
                try:
                    averaged(spoilt)
                except ValueError as stop:
                    assert "lacks" in str(stop)
                else:
                    raise AssertionError("a unit short of rows was averaged")
            done.write_text("kept")
            run(variant, seed)
            assert done.read_text() == "kept", "a finished unit is skipped"
            done.unlink()
            assert lost() == ([name], []) and summary([name]) == 3, "naming an open unit does not close it"
            (root / "out" / "progress.log").write_text(f"2026-12-25 03:00:00 -0300 FAILED {name}\n")
            assert lost() == ([], [name]) and summary([]) == 3 and summary([name]) == 0
            assert len(pd.read_csv(root / "out" / "summary.csv")) == 2 * 5 * 2

            def stops(path: Path, text: str, why: str) -> None:
                kept = path.read_text()
                path.write_text(text)
                try:
                    run(variant, seed)
                except (ValueError, KeyError) as stop:
                    assert why in str(stop) and not done.exists(), stop
                else:
                    raise AssertionError(f"not stopped: {why}")
                path.write_text(kept)

            stored, record_file, fold_file = root / "stored" / f"{name}.csv", root / "draws" / f"{name}.csv", root / "draws" / "fills" / f"{name}_fold4.csv"
            stops(stored, reference.assign(f1=reference["f1"] + 1e-6 * (reference["method"] == "b2")).to_csv(index=False), "reads unlike E268's CSV, by up to 1.00e-06")
            moved = pd.read_csv(record_file)
            moved[f"{d.P}/baseline/{DRAW[2]}/impute_score"] *= 1.001
            stops(record_file, moved.to_csv(index=False), f"{DRAW[2]}: rescored impute_score off its logged value")
            short = pd.read_csv(fold_file, dtype=str, keep_default_na=False)
            stops(fold_file, short.iloc[1:].to_csv(index=False), "fill file and ledger differ on 1 cells")
            stops(fold_file, short.drop(columns=DRAW[0]).to_csv(index=False), DRAW[0])
            run(variant, seed)
            assert done.exists()
    chances = [np.array(p) for p in ([[.9, .1], [.6, .4], [.1, .9]], [[.2, .8], [.3, .7], [.3, .7]], [[.7, .3], [.2, .8], [.55, .45]])]

    def drawn(v: str, s: int) -> tuple[pd.DataFrame, dict[str, str]]:
        """Three draws, each wrong on another row: only their mean probabilities are right on all three."""
        rows, y = [], pd.Series([0, 1, 1])
        for method, p in zip(DRAW, chances):
            model = SimpleNamespace(classes_=np.array([0, 1]), predict_proba=lambda _, p=p: p)
            rows.append({"variant": v, "seed": s, "fold": 1, "train": "filled", "method": method, "learner": "mlp", "f1": 0.0,
                         "prauc": getattr(e268, "_pr_auc")(model, y.to_frame(), y)})
        return pd.DataFrame(rows), {}

    with tempfile.TemporaryDirectory() as folder:
        Path(folder, "v_s1.csv").touch()
        with patch.multiple(here, DRAWS=Path(folder), STORED=Path(folder, "none"), SOURCES=lambda *_: (Path(), {}, {}), RUN_UNIT=drawn):
            last_row = unit("v", 1)[0].iloc[-1]
    assert (last_row["method"], last_row["f1"], last_row["prauc"]) == (POOLED, 1.0, 1.0)
    print("selftest ok")


def main(argv: list[str]) -> int:
    if argv == ["units"]:
        print("\n".join(f"{v} {s}" for v, s in e268.units()))
    elif len(argv) == 3 and argv[0] == "run":
        run(argv[1], int(argv[2]))
    elif argv == ["coverage"]:
        still, failed = lost()
        print(f"{len(e268.units()) - len(still) - len(failed)} of {len(e268.units())} units, {len(failed)} FAILED {failed}, {len(still)} open")
    elif argv[:1] == ["summary"]:
        if subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src", "docs/tickets"], capture_output=True, text=True, check=True, cwd=REPO).stdout:
            sys.exit("NOT READ: scripts, src or the tickets hold uncommitted changes")
        return summary(argv[1:])
    elif argv == ["selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

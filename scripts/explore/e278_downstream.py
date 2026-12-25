"""E278 (ticket 144): E268's downstream reading at MCAR 40 and 80nan and on the MIMIC transplants, and what the gaps cost against the
choice of imputer. Descriptive, CPU only, no imputer is trained.

    uv run --python 3.11 python -B scripts/explore/e278_downstream.py units                 # the 81 "variant seed" units, dearest first
    uv run --python 3.11 python -B scripts/explore/e278_downstream.py run <variant> <seed>  # one CSV; prints seconds, never a score
    uv run --python 3.11 python -B scripts/explore/e278_downstream.py coverage              # stored fills and units, counts only
    uv run --python 3.11 python -B scripts/explore/e278_downstream.py tally [<FAILED unit>...] | selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set. ``e268_downstream.run_unit`` does the join, its checks and the fits; only
its sources change. TabPFN v3.5's mean is a method here (``e8_alone_mean``): E275's fills on Block 1, E270's on MIMIC, whose column is
renamed in a copy. A method without five folds of stored fills is absent from the unit, and named. E268's ``own`` check fits imputers, so it is not
repeated. ``tally`` reads E268's levels too, from its CSVs and, for v3.5, from E275's. It prints Markdown, and exits 3 without a score while a
unit is open, or FAILED and not named on the command line (``<variant>_s<seed>``; naming it says its failure was explained, and takes its
variant out). It also refuses while scripts, src or the tickets hold uncommitted changes.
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
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.explore import e268_downstream as e268  # noqa: E402, I001  # first: it sets one BLAS thread before numpy loads

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from scripts.experiments.fold_fills_export import KEYS, NAIVE  # noqa: E402
from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.explore import e238_downstream as d, e238_panel as panel, e275_downstream as e275  # noqa: E402
from scripts.explore.e236_read import PRIMARY, SEEDS, level_of, numerical_only  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.e275_downstream import MEAN  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown  # noqa: E402

ROOT = DEFAULT_ROOT
OUT = Path(os.environ.get("E278_OUT", "/scratch/diogoneiss/explore/e278-downstream"))
NEW = {"40nan": "MCAR, 40nan", "80nan": "MCAR, 80nan", "tmatch_20nan": "MIMIC, transplanted gaps"}
LEVELS = {"20nan": "MCAR, 20nan", "40nan": NEW["40nan"], "60nan": "MCAR, 60nan", "80nan": NEW["80nan"], **d.MECHANISMS, "tmatch_20nan": NEW["tmatch_20nan"]}
STRONG = ("b2", "tabpfn", "missforest", "hyperimpute", "hgb")  # the article's "strong five" (its scripts/rankings.py, STRONG5)
NAMES = {**e268.NAMES, MEAN: "TabPFN v3.5"}
RUN_UNIT = e268.run_unit  # the real one: ``run`` replaces it


def units() -> list[tuple[str, int]]:
    variants = [*(f"{table}_{level}" for level in ("40nan", "80nan") for table in PRIMARY), *(f"{table}_tmatch_20nan" for table in d.DONORS)]
    return sorted(((v, s) for v in variants for s in SEEDS), key=lambda unit: (d.DEAREST_READERS.index(table_of(unit[0])), unit))


def whole(directory: Path, record: Path, name: str, column: str) -> bool:
    """Five folds in the record and in the fills, both with the method's column. Reads folds and headers, never a score."""
    paths = [directory / f"{name}_fold{k}.csv" for k in panel.FOLDS]
    return panel._folds_complete(record, f"{d.P}/baseline/{column}/impute_score") and all(
        path.exists() and column in pd.read_csv(path, nrows=0).columns for path in paths)


def sources(variant: str, seed: int) -> tuple[Path, dict[str, tuple[Path, Path]], dict[str, str]]:
    """The B2 run, each other method's fills and record, and the methods absent. v3.5's MIMIC files still hold the column ``tabpfn``."""
    item = panel.Item(variant, seed, d.block_of(variant))
    run = finished_runs(ROOT, B2_ARMS[item.block]).get((variant, seed))
    if run is None or not panel.b2_complete(run, item):
        raise SystemExit(f"{variant} {seed}: no B2 run")
    files: dict[str, tuple[Path, Path]] = {}
    absent: dict[str, str] = {}
    for method in (m for m in d.methods_of("e265", variant) if m not in ("truth", "b2", NAIVE, "notmiwae_mean")):  # not-MIWAE ran under MNAR only
        try:
            found = d.e258_files(item, [method], ROOT) if method in d.EXTERNAL else d.e252_files(item, [method], run, ROOT)
        except FileNotFoundError:
            found = {}
        if method in found and whole(*found[method], item.name, method):
            files |= found
        else:
            absent[method] = "missing"
    home, column = (ROOT / "e270-tabpfn35-slurm" / "tabpfn", "tabpfn") if item.block == 4 else (ROOT / "e275-draws", MEAN)
    if whole(home / "fills", home / f"{item.name}.csv", item.name, column):
        files[MEAN] = home / "fills", home / f"{item.name}.csv"
    else:
        absent[MEAN] = "missing"
    return run, files, absent


def renamed(files: tuple[Path, Path], name: str, folder: Path) -> tuple[Path, Path]:
    """v3.5's MIMIC fills and record, copied with ``tabpfn`` called ``e8_alone_mean`` in the header: that column is v2's elsewhere."""
    for path in (files[1], *(files[0] / f"{name}_fold{k}.csv" for k in panel.FOLDS)):
        header, _, body = path.read_text().partition("\n")
        (folder / path.name).write_text(header.replace("tabpfn", MEAN) + "\n" + body)
    return folder, folder / files[1].name


def unit(variant: str, seed: int, learners: Sequence[str] = e268.LEARNERS) -> tuple[pd.DataFrame, dict[str, str]]:
    run_dir, files, absent = sources(variant, seed)
    with tempfile.TemporaryDirectory() as folder:
        if d.block_of(variant) == 4 and MEAN in files:
            files[MEAN] = renamed(files[MEAN], f"{variant}_s{seed}", Path(folder))
        with patch.multiple(e268, sources=lambda *_: (run_dir, files, absent), OWN_SEED=None):
            return RUN_UNIT(variant, seed, learners)


def run(variant: str, seed: int) -> None:
    with patch.multiple(e268, OUT=OUT, run_unit=unit):
        e268.run(variant, seed)


def lost() -> tuple[list[str], list[str]]:
    """Units without a CSV: those still open, and those whose last word in ``progress.log`` is FAILED."""
    with patch.object(e275, "OUT", OUT), patch.object(e268, "units", units):
        return e275.lost()


def coverage() -> str:
    """Per level and method, the units whose stored fills are whole, and what is missing. Counts only."""
    found = {(v, s): sources(v, s) for v, s in units()}
    methods = list(dict.fromkeys(m for _, files, absent in found.values() for m in (*files, *absent)))
    rows = [[title, str(len(here)), *("—" if not any(m in (*files, *absent) for _, files, absent in here) else str(sum(m in files for _, files, _ in here)) for m in methods)]
            for level, title in NEW.items() for here in [[found[u] for u in found if level_of(u[0]) == level]]]
    missing = [f"{m} {v}_s{s}" for (v, s), (_, _, absent) in found.items() for m in absent]
    still, failed = lost()
    return "\n".join([markdown(["level", "B2 runs", *(NAMES[m] for m in methods)], rows), "",
                      f"Missing: {', '.join(missing) or 'none'}. A dash: the method was never run there.",
                      f"{len(units()) - len(still) - len(failed)} of {len(units())} units, {len(failed)} FAILED {failed}, {len(still)} open"])


def gathered(failed: Sequence[str]) -> pd.DataFrame:
    """Every level's readings: this experiment's, E268's, and v3.5's on E268's units from E275. A FAILED unit takes its variant out."""
    out = {name.rsplit("_s", 1)[0] for name in failed}
    parts = [pd.read_csv(OUT / "csv" / f"{v}_s{s}.csv") for v, s in units() if v not in out]
    for v, s in e268.units():
        parts.append(pd.read_csv(e268.OUT / "csv" / f"{v}_s{s}.csv"))
        parts.append(pd.read_csv(e275.OUT / "csv" / f"{v}_s{s}.csv").query("method == @MEAN"))
    return pd.concat(parts, ignore_index=True)


def costs(frame: pd.DataFrame, learner: str, measure: str, newer: bool = False, train: str = "filled") -> pd.DataFrame:
    """Per variant, over its 15 folds, the article's three differences (its ``rankings.py``) and the whole field's. ``gaps``: trained and tested on the
    complete table, minus the best imputer trained and tested on its own fills; ``choice``: best minus worst of the strong; ``mean_mode``: best
    minus mean/mode; ``field``: best minus worst of all. The field is the imputers present on every variant of the frame; ``newer`` lets v3.5
    into it. ``train="truth"`` trains every classifier on the complete table, as the article does."""
    kept = (frame["learner"] == learner) & ((frame["train"] == train) | (frame["train"] == "truth") & (frame["method"] == "truth"))
    left_out = [e268.NATIVE, *(() if newer else (MEAN,))]
    side = frame[kept & ~frame["method"].isin(left_out)].pivot(index=["variant", "seed", "fold"], columns="method", values=measure).dropna(axis=1)
    if not (side.groupby(level="variant").size() == 15).all() or not {"truth", NAIVE, *STRONG} <= set(side.columns):
        raise ValueError("a variant lacks a fold, or the level lacks the truth, mean/mode or one of the strong five")
    means = side.groupby(level="variant").mean()
    imputers = means.drop(columns="truth")
    strong = imputers[[m for m in (*STRONG, MEAN) if m in imputers]]
    best = imputers.max(axis=1)
    return pd.DataFrame({"gaps": means["truth"] - best, "choice": strong.max(axis=1) - strong.min(axis=1),
                         "mean_mode": best - imputers[NAIVE], "field": best - imputers.min(axis=1)})


def ratio(table: pd.DataFrame) -> str:
    """The median cost of the gaps over the median cost of the choice, and its 95% percentile interval over resampled tables (one variant each)."""
    gaps, choice = table["gaps"].to_numpy(), table["choice"].to_numpy()
    text = f"{np.median(gaps) / np.median(choice):.2f}"  # two decimals: the ticket rounds it to a whole number
    if len(table) <= 3:  # MIMIC's three tables: nothing to resample
        return text
    picks = np.random.default_rng(278).integers(len(table), size=(10_000, len(table)))
    low, high = np.percentile(np.median(gaps[picks], axis=1) / np.median(choice[picks], axis=1), [2.5, 97.5])
    return f"{text} [{low:.1f}, {high:.1f}]"


def render(frame: pd.DataFrame, header: str, failed: Sequence[str]) -> str:
    scenarios = [(title, frame[frame["variant"].map(level_of) == level]) for level, title in LEVELS.items()]
    scenarios += [(f"{title}, the 8 numerical tables", one[one["variant"].map(lambda v: numerical_only(table_of(v)))]) for title, one in scenarios[:4]]
    grid = [(learner, measure) for learner in e268.LEARNERS for measure in ("f1", "prauc")]
    heads = [f"{learner} {measure}" for learner, measure in grid]

    def table(newer: bool = False, train: str = "filled") -> str:
        rows = []
        for title, one in scenarios:
            cost = costs(one, "logistic", "prauc", newer, train)
            rows.append([title, str(len(cost)), *(f"{cost[c].median():.3f}" for c in cost), ratio(cost), f"{int((cost['gaps'] > cost['choice']).sum())} / {len(cost)}"])
        return markdown(["scenario", "tables", "gaps", "choice among the strong", "best − mean/mode", "best − worst of all", "gaps / choice", "tables where gaps > choice"], rows)

    out = ["# E278: what the gaps cost against the choice of imputer, with imputed training rows", "",
           f"{header} Descriptive (ticket 144), no call. Differences in score points, medians over tables; each table's score is its mean over 15 folds.", "",
           "## Logistic regression, PR-AUC, the article's field", "",
           "Strong five: B2, TabPFN v2, missForest, HyperImpute, HGB. In brackets, the 95% interval of the ratio over resampled tables.", "", table(), "",
           "## The same with TabPFN v3.5 in the field and among the strong", "", table(newer=True), "",
           "## The same as the first, the classifiers trained on the complete table, as the article reads it", "", table(train="truth"), "",
           "## The other classifiers and macro-F1: gaps / choice / ratio of the medians, the article's field", "",
           markdown(["scenario", *heads], [[title, *(f"{c['gaps'].median():.3f} / {c['choice'].median():.3f} / {c['gaps'].median() / c['choice'].median():.1f}"
                                                     for c in (costs(one, *g) for g in grid))] for title, one in scenarios]), ""]
    for level, title in NEW.items():
        one = frame[frame["variant"].map(level_of) == level]
        rivals = [m for m in dict.fromkeys(one["method"]) if m not in ("b2", "truth", e268.NATIVE)]
        out += [f"## {title} ({one['variant'].nunique()} variants): E268's tables", "",
                "B2 minus each, training and test rows filled: median over variants, then better / none / worse for B2 by Nadeau–Bengio at 1/4:", "",
                markdown(["B2 against", *heads], [[NAMES[m], *(e268.cell(one, ("filled", "b2"), ("truth" if m == "truth" else "filled", m), *g) for g in grid)] for m in ("truth", *rivals, e268.NATIVE)]), "",
                "Each method, trained on its fills minus trained on complete rows, the test rows filled alike:", "",
                markdown(["method", *heads], [[NAMES[m], *(e268.cell(one, ("filled", m), ("truth", m), *g) for g in grid)] for m in ("b2", *rivals)]), ""]
    absent = frame.loc[frame["absent"].fillna("") != "", ["variant", "seed", "absent"]].drop_duplicates()
    return "\n".join([*out, f"ReMasker runs on the 8 numerical tables only. FAILED units, whose variants are left out: {', '.join(failed) or 'none'}. Methods left out of a unit for want of a fold: {absent.to_numpy().tolist() or 'none'}."]) + "\n"


def tally(named: Sequence[str], header: str) -> int:
    still, failed = lost()
    if still:
        print(f"NOT READ: {len(still)} units open, e.g. {still[:3]}", file=sys.stderr)
        return 3
    if set(failed) != set(named):
        print(f"NOT READ: FAILED units {sorted(failed)}; explain them, then name them on the command line", file=sys.stderr)
        return 3
    print(render(gathered(failed), header, failed), end="")
    return 0


def _selftest_units(root: Path) -> None:
    """A Block 1 and a MIMIC variant through the real sources, join, checks and classifiers. v3.5, HyperImpute and GAIN are given other methods'
    fills, renamed, so they must read as those do."""
    here, real_tables, block1, donor = sys.modules[__name__], panel._fake_tables, "cmc_80nan", "mimic-sofa-donor_tmatch_20nan"

    def tables(rng: np.random.Generator) -> dict[str, tuple[pd.DataFrame, pd.DataFrame | None, list[str], list[str]]]:
        made = real_tables(rng)
        return made | {block1: made["cmc_20nan"], donor: made["cmc_20nan"]}

    with patch.object(panel, "_fake_tables", tables):
        prepared = {v: replace(p, scaler=StandardScaler().fit(p.frame[list(p.numerical_columns)])) for v, p in panel._fabricate(root, {1: [block1], 4: [donor]}).items()}
    complete = {v: t[1] for v, t in tables(np.random.default_rng(0)).items()}
    twins = {MEAN: "hgb", "hyperimpute": "macode", "gain": "knn10"}
    pairs = [(block1, 7001), (donor, 7001), (donor, 7002)]
    for variant, seed in pairs:
        item = panel.Item(variant, seed, d.block_of(variant))
        run_dir = finished_runs(root, B2_ARMS[item.block])[variant, seed]
        found = d.e252_files(item, ["tabpfn", "macode", "hgb", "knn10"], run_dir, root)
        for method in ("tabpfn", "macode"):  # the panel's records lie apart from its fills
            if not found[method][1].exists():
                found[method][1].write_bytes(panel.record_path(method, item, root).read_bytes())
        homes = {MEAN: "e270-tabpfn35-slurm/tabpfn" if item.block == 4 else "e275-draws", "gain": "e253-gain/csv",
                 "hyperimpute": "e260-hyperimpute-mimic/csv" if item.block == 4 else "e242-hyperimpute/csv"}
        for method, home in homes.items():
            twin, column = twins[method], "tabpfn" if method == MEAN and item.block == 4 else method
            (root / home / "fills").mkdir(parents=True, exist_ok=True)
            scores = pd.read_csv(found[twin][1])
            scores[["fold"]].assign(**{f"{d.P}/baseline/{column}/impute_score": scores[f"{d.P}/baseline/{twin}/impute_score"]}).to_csv(root / home / f"{item.name}.csv", index=False)
            for k in panel.FOLDS:
                cells = pd.read_csv(found[twin][0] / f"{item.name}_fold{k}.csv", dtype=str, keep_default_na=False)
                cells[["fold", *KEYS]].assign(**{column: cells[twin]}).to_csv(root / home / "fills" / f"{item.name}_fold{k}.csv", index=False)
    (root / "e238-panel" / "macode" / "fills" / f"{donor}_s7002_fold3.csv").unlink()
    with (patch.multiple(here, ROOT=root, OUT=root / "out", units=lambda: pairs), patch.object(d, "_model", d._small_model),
          patch.multiple(e268, prepare_dataset=lambda spec: prepared[spec.dataset_name], load_complete_sibling=lambda spec: complete[spec.dataset_name]),
          contextlib.redirect_stdout(io.StringIO()) as said):
        for variant, seed in pairs:
            run(variant, seed)
            got = pd.read_csv(root / "out" / "csv" / f"{variant}_s{seed}.csv")
            short = seed == 7002
            assert set(got["method"]) == {"truth", "none", "b2", *d.CLASSICS, "tabpfn", *(() if short else ("macode",)), "hyperimpute", MEAN, *(("gain",) if variant == block1 else ())}
            assert set(got["train"]) == {"truth", "filled"} and set(got["absent"].fillna("")) == {"macode" if short else ""}
            sides = {m: side.set_index(["fold", "train", "learner"])[["f1", "prauc"]] for m, side in got.groupby("method")}
            for method, twin in twins.items():
                if method in sides and twin in sides:
                    pd.testing.assert_frame_equal(sides[method], sides[twin])
            assert not sides[MEAN].equals(sides["tabpfn"]), "on MIMIC the two versions share a column name"
        text = coverage()
        assert f"Missing: macode {donor}_s7002." in text and "3 of 3 units" in text and "| MIMIC, transplanted gaps | 2 | 2 | 2 | 2 | 2 | 2 | 1 | 2 | — | 2 |" in text, text
        done = root / "out" / "csv" / f"{block1}_s7001.csv"
        done.write_text("kept")
        run(block1, 7001)
        assert done.read_text() == "kept", "a finished unit is skipped"
        assert not any(word in said.getvalue() for word in ("prauc", "f1")), said.getvalue()
        next(iter(finished_runs(root, B2_ARMS[1])[block1, 7001].glob("imputation/*_fold_2_cells.csv"))).unlink()
        try:
            sources(block1, 7001)
        except SystemExit as stop:
            assert "no B2 run" in str(stop)
        else:
            raise AssertionError("a B2 run without its ledgers was taken")


def _selftest_tally(root: Path) -> None:
    """Every unit of the three experiments with known scores: the complete table 0.90, the best of the article's field 0.80, the worst of the strong
    0.76, mean/mode 0.60; v3.5 0.85, no imputation 0.99 and ReMasker (numerical tables only) 0.84 must each stay out where they do not belong."""
    here = sys.modules[__name__]
    level = {"truth": .90, "b2": .78, "tabpfn": .80, "missforest": .77, "hyperimpute": .79, "hgb": .76, NAIVE: .60, "gain": .50, "remasker": .84, MEAN: .85, e268.NATIVE: .99}
    homes = {name: root / name for name in ("e268", "e275", "e278")}

    def write(home: Path, variant: str, seed: int, methods: Sequence[str]) -> None:
        shift = (sum(map(ord, table_of(variant))) % 7) / 100  # a table's own level cancels in every difference
        rows = [{"variant": variant, "seed": seed, "fold": k, "train": train, "method": m, "learner": learner, "absent": "",
                 "f1": value + shift, "prauc": value + shift - (0.06 if train == "truth" and m not in ("truth", NAIVE) else 0)}
                for m in methods for train in ("truth", "filled") if (m, train) not in (("truth", "filled"), (e268.NATIVE, "truth"))
                for learner in e268.LEARNERS if m != e268.NATIVE or learner == "hgbc" for k in panel.FOLDS for value in [level[m]]]
        (home / "csv").mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(home / "csv" / f"{variant}_s{seed}.csv", index=False)

    def methods(variant: str) -> list[str]:
        return [m for m in level if m != MEAN and (m != "remasker" or numerical_only(table_of(variant))) and (m != "gain" or d.block_of(variant) != 4)]

    for v, s in units():
        write(homes["e278"], v, s, [*methods(v), MEAN])
    for v, s in e268.units():
        write(homes["e268"], v, s, methods(v))
        write(homes["e275"], v, s, ["truth", "b2", MEAN])

    def told(*named: str) -> tuple[int, str, str]:
        with contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = tally(named, "Reader at `test`.")
        return code, out.getvalue(), err.getvalue()

    with patch.object(e268, "OUT", homes["e268"]), patch.object(e275, "OUT", homes["e275"]), patch.object(here, "OUT", homes["e278"]):
        code, text, _ = told()
        first, newer, clean = (part.split("\n## ")[0] for part in text.split("PR-AUC, the article's field")[1].split("\n## The same")[:3])
        assert code == 0
        assert "| MCAR, 80nan | 12 | 0.100 | 0.040 | 0.200 | 0.300 | 2.50 [2.5, 2.5] | 12 / 12 |" in first, first
        assert "| MCAR, 80nan, the 8 numerical tables | 8 | 0.060 | 0.040 | 0.240 | 0.340 | 1.50 [1.5, 1.5] | 8 / 8 |" in first, first
        assert "| MIMIC, transplanted gaps | 3 | 0.100 | 0.040 | 0.200 | 0.200 | 2.50 | 3 / 3 |" in first, first
        assert "| MCAR, 20nan | 12 | 0.050 | 0.090 | 0.250 | 0.350 | 0.56 [0.6, 0.6] | 0 / 12 |" in newer, newer
        assert "| MCAR, 40nan | 12 | 0.160 | 0.040 | 0.140 | 0.300 | 4.00 [4.0, 4.0] | 12 / 12 |" in clean, clean
        assert "| TabPFN v3.5 | -0.0700 (0/0/12)" in text and "| complete table | -0.1200 (0/0/12)" in text and "own" not in text.split("## MCAR, 40nan")[1]
        gone = homes["e278"] / "csv" / "splice_80nan_s7002.csv"
        gone.unlink()
        code, text, why = told("splice_80nan_s7002")
        assert (code, text) == (3, "") and "1 units open" in why, "naming an open unit does not close it"
        (homes["e278"] / "progress.log").write_text("2026-12-25 03:00:00 -0300 FAILED splice_80nan_s7002\n")
        code, text, why = told()
        assert (code, text) == (3, "") and "FAILED units ['splice_80nan_s7002']" in why
        code, text, _ = told("splice_80nan_s7002")
        assert code == 0 and "| MCAR, 80nan | 11 |" in text and "variants are left out: splice_80nan_s7002." in text
        seven = gathered(["splice_80nan_s7002", "wdbc_80nan_s7002"])
        seven = costs(seven[seven["variant"].map(lambda v: level_of(v) == "80nan" and numerical_only(table_of(v)))], "logistic", "prauc")
        assert (len(seven), ratio(seven)) == (7, "1.50 [1.5, 1.5]"), "a FAILED numerical table does not take the interval away"
        frame = gathered(["splice_80nan_s7002"]).query("variant == 'cmc_80nan'")
        for spoilt in (frame[(frame["method"] != "hgb") | (frame["fold"] != 3)], frame[frame["fold"] != 3]):
            try:
                costs(spoilt, "logistic", "prauc")
            except ValueError as stop:
                assert "lacks" in str(stop)
            else:
                raise AssertionError("a level short of a strong imputer, or of a fold, was read")


def selftest() -> None:
    for part in (_selftest_units, _selftest_tally):
        with tempfile.TemporaryDirectory() as folder:
            part(Path(folder))
    print("selftest ok")


def main(argv: list[str]) -> int:
    if argv == ["units"]:
        print("\n".join(f"{v} {s}" for v, s in units()))
    elif len(argv) == 3 and argv[0] == "run":
        run(argv[1], int(argv[2]))
    elif argv == ["coverage"]:
        print(coverage())
    elif argv[:1] == ["tally"]:
        if subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src", "docs/tickets"], capture_output=True, text=True, check=True, cwd=REPO).stdout:
            sys.exit("NOT READ: scripts, src or the tickets hold uncommitted changes")
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
        return tally(argv[1:], f"Reader at `{commit}`.")
    elif argv == ["selftest"]:
        selftest()
    else:
        sys.exit(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""E254-E257's reads (ticket imputation-protocol/127), all descriptive, no call: B2's sensitivity to its hyperparameters
(e254), B2 trained on 10,000 rows of ``mimic-wide`` (e255), not-MIWAE on more MNAR variants (e256), and B2's epoch kept by
``sw_score`` on Block 3 (e257).

    uv run --no-sync --python 3.11 python -B scripts/explore/e254_read.py <e254|e255|e256|e257> coverage [--root DIR]
    uv run --no-sync --python 3.11 python -B scripts/explore/e254_read.py <e254|e255|e256|e257> read [--root DIR] > docs/reports/<study>-read.md
    uv run --no-sync --python 3.11 python -B scripts/explore/e254_read.py --selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set. ``coverage`` looks at names, headers, fold columns, last
statuses and configurations, never at a score, and exits 3 while anything of the study is missing; ``read`` then prints that
coverage alone. A run counts only if its ``hyperparameters.json`` is B2's whole configuration (``configs/b2.json`` over the
task defaults) with exactly the change its arm names. ``read`` also refuses while this file or the tracked code differs
from the commit, and prints no score (exit 1) when a check fails: a rebuilt fold or a mean/mode that is not the run's or
the rival's, a fill off its record, a measure that is not finite. ``PANEL_PROCESSES`` (default 4) workers.

E254's seconds are the decoder's training loop, read off the bar that closes it in each fold of the cell's log: the runs'
``total_seconds`` also holds the live baselines' fits, which the first run on a fold pays and the next take from the cache.
``impute_score`` and MAE come from the records; ``sw_score`` and a rival's ``dist_score`` from
``e238_panel.item_unit`` on the ledgers and fills, on the cells the variant is read on (induced; masked for ``natural``).
Every measure is lower-is-better, over 15 (seed, fold) pairs. Not-MIWAE has no run on ``biodeg_60nan``, so E256 shows E244's
signed bias on each MNAR variant itself, not the shift from the MCAR one.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import read_fills  # noqa: E402
from scripts.explore import e238_panel as panel  # noqa: E402
from scripts.explore.e236_read import SECONDARY, SEEDS, Arm, _num, _pct, attach, last_status, load_arm, tabpfn_mismatches  # noqa: E402
from scripts.explore.e238_panel import FOLDS, LABEL, PROCESSES, Item, Task, population  # noqa: E402
from scripts.explore.e238_read import _protocol  # noqa: E402
from scripts.explore.e241_read import RULES  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.training.config import complete_configuration  # noqa: E402
from src.training.data import build_folds, fold_scaled, load_complete_sibling  # noqa: E402
from src.training.types import DatasetSpec, Hyperparameters, PreparedDataset, task_defaults  # noqa: E402

B2_CONFIG = REPO / "configs" / "b2.json"
SW_SELECTOR = {"DECODE_CHECKPOINT": "masked", "DECODE_METRIC": "sw_score"}
Tables = Mapping[str, tuple[PreparedDataset, pd.DataFrame]]  # the selftest's: variant -> (variant, complete table)


@dataclass(frozen=True)
class Source:
    """B2 runs: the experiment that holds each variant, and what their configuration changes in B2's."""

    runs: Mapping[str, str]
    changes: Mapping[str, object] = field(default_factory=dict)
    seeds: tuple[int, ...] = SEEDS
    timed: bool = False  # its training seconds are shown, on the first seed


@dataclass(frozen=True)
class Study:
    title: str
    notes: str
    measures: tuple[str, ...]
    sources: Mapping[str, Source]
    pairs: tuple[tuple[str, str], ...]  # A against B, each a source or a rival
    groups: Mapping[str, tuple[str, ...]]  # the first holds every variant compared
    rivals: tuple[str, ...] = ()  # joined to the first source


HP_VARIANTS = tuple(f"{t}_60nan" for t in SECONDARY)
HP_ARMS: dict[str, dict[str, object]] = {
    "layers1": {"LAYERS": 1}, "layers4": {"LAYERS": 4}, "dim64": {"DIM": 64}, "dim256": {"DIM": 256},
    "masklow": {"MASK_RATE_MIN": 0.10, "MASK_RATE_MAX": 0.50}, "maskhigh": {"MASK_RATE_MIN": 0.30, "MASK_RATE_MAX": 0.85},
    "ep300": {"EPOCHS_DECODE": 300}, "ep1200": {"EPOCHS_DECODE": 1200}}
REF = "B2, cluster"
WIDE = ("mimic-wide_natural", "mimic-wide-donor_tmatch_20nan")
AT_80 = tuple(f"{t}_probit_80nan" for t in SECONDARY)
SLOPES = {0.25: "biodeg_probit0p25_60nan", 0.5: "biodeg_probit_60nan", 1.0: "biodeg_probit1p0_60nan", 2.0: "biodeg_probit2p0_60nan"}
NEW_SLOPES = tuple(v for slope, v in SLOPES.items() if slope != 0.5)
MAR, MNAR = (tuple(f"{t}_{family}_60nan" for t in SECONDARY) for family in ("marf", "probit"))

STUDIES = {
    "e254": Study(
        "E254: sensitivity of B2 to its hyperparameters",
        "A is B2 with the one change named, B is B2 (`e236-b2-b2`). These tables and seeds were read for B2 in E236: an arm that wins here was "
        "picked on read data and would need its own confirmation. B2's configuration does not change on this page.",
        ("impute_score", "dist_score", "sw_score"),
        {**{name: Source(dict.fromkeys(HP_VARIANTS, f"e254-{name}"), changes, timed=True) for name, changes in HP_ARMS.items()},
         "B2": Source(dict.fromkeys(HP_VARIANTS, "e236-b2-b2")), REF: Source(dict.fromkeys(HP_VARIANTS, "e254-ref"), seeds=SEEDS[:1], timed=True)},
        tuple((name, "B2") for name in HP_ARMS), {"all": HP_VARIANTS}),
    "e255": Study(
        "E255: B2 trained on 10,000 rows of mimic-wide (B-22)",
        "A is B2 with `TRAIN_ROWS=10000`. The epochs stay at 750, so the capped run also takes about a fifth of the optimiser steps: rows and steps "
        "change together. The sample is the repository's fixed one (`training_rows`), not the rows TabPFN draws, and the fold's scaler still sees "
        "every training row. PM: TabPFN v2 with 20% of its context hidden. `natural` is read on its masked cells, `tmatch` on its induced ones.",
        ("impute_score", "mae_num_z", "dist_score"),
        {"B2, 10,000 rows": Source(dict.fromkeys(WIDE, "e255-b2-10k"), {"TRAIN_ROWS": 10000}), "B2": Source(dict.fromkeys(WIDE, "e236-b4-b2"))},
        tuple(("B2, 10,000 rows", b) for b in ("B2", "tabpfn", "tabpfn_pm")), {"both": WIDE}, ("tabpfn", "tabpfn_pm")),
    "e256": Study(
        "E256: not-MIWAE on seven more MNAR variants",
        "A is B2 (E250's and E251's runs), B is not-MIWAE's mean fill, as in E238.",
        ("impute_score", "mae_num_z", "dist_score"),
        {"B2": Source({**dict.fromkeys(AT_80, "e250-b2"), **dict.fromkeys(NEW_SLOPES, "e251-b2"), SLOPES[0.5]: "e237-b3-b2"})},
        (("B2", "notmiwae_mean"),), {"all": (*AT_80, *NEW_SLOPES), "80nan": AT_80, "biodeg's slopes": NEW_SLOPES}, ("notmiwae_mean",)),
    "e257": Study(
        "E257: B2's epoch kept by sw_score on Block 3 (X35)",
        "A is B2 with the epoch kept by `sw_score` on masked observed cells, B is B2 with the epoch of the lowest loss (`e237-b3-b2`). E248 carries "
        "X35's call, on Block 1.",
        ("sw_score", "dist_score", "impute_score"),
        {"epoch by sw_score": Source(dict.fromkeys((*MAR, *MNAR), "e257-sw"), SW_SELECTOR), "B2": Source(dict.fromkeys((*MAR, *MNAR), "e237-b3-b2"))},
        (("epoch by sw_score", "B2"),), {"all": (*MAR, *MNAR), "MAR": MAR, "MNAR": MNAR}),
}


def _name(key: str) -> str:
    return LABEL.get(key, key)


# ---------------------------------------------------------------- coverage

def b2_configuration() -> dict[str, object]:
    """Every key an imputation run records, at B2's values."""
    values = {**task_defaults("imputation"), **json.loads(B2_CONFIG.read_text())}
    return complete_configuration(Hyperparameters.from_mapping(values), "imputation")


def configuration_fault(run: Path, changes: Mapping[str, object]) -> str | None:
    path = run / "hyperparameters.json"
    if not path.exists():
        return "no hyperparameters.json"
    expected, found = {**b2_configuration(), **changes}, json.loads(path.read_text())
    off = sorted(k for k in {*expected, *found} if k not in expected or k not in found or expected[k] != found[k])
    return f"configuration not its arm's in {', '.join(off)}" if off else None


def loop_seconds(root: Path, experiment: str, name: str) -> tuple[list[int], list[int]]:
    """Per fold, the epochs and the whole seconds of the decoder's training loop, from the bars in the cell's log."""
    log = root / experiment / "logs" / f"{name}.log"
    epochs, seconds = [], []
    for fold in re.split(r"Decode epochs:\s+0%\|\s*\| 0/", log.read_text(errors="replace"))[1:] if log.exists() else []:
        if closed := re.findall(r"Decode epochs: 100%\|\D*(\d+)/\1 \[([\d:]+)<", fold):
            clock = [int(part) for part in closed[-1][1].split(":")]
            epochs.append(int(closed[-1][0]))
            seconds.append(sum(part * 60 ** power for power, part in enumerate(reversed(clock))))
    return epochs, seconds


def rival_files(method: str, item: Item, root: Path) -> tuple[Path, Path]:
    """A rival's record and the directory of its fills."""
    if method == "notmiwae_mean" and item.variant != SLOPES[0.5]:
        new = root / "e256-notmiwae" / "csv"
    elif method == "tabpfn_pm" and population(item.variant) == "induced":
        new = root / "e247-tabpfn" / "tabpfn"
    else:
        candidates = panel.fills_candidates(method, item, root)
        return panel.record_path(method, item, root), panel.fills_dir(method, item, root) or candidates[0]
    return new / f"{panel.stem(method, item)}.csv", new / "fills"


# Trained and wrote every score, then lost the MLflow server while logging its child runs (ticket 127, amendment of 2026-12-23 15:23 GMT-3).
ACCEPTED_FAILED = {("e255-b2-10k", "mimic-wide_natural_s7001")}


def _run_fault(run: Path | None, item: Item, status: str | None, source: Source, root: Path) -> str | None:
    if run is None or not panel.b2_complete(run, item):
        return "FAILED" if status == "FAILED" else "missing"
    if status == "FAILED" and (source.runs[item.variant], item.name) in ACCEPTED_FAILED:
        status = "done"
    if status not in (None, "done"):  # a rerun in progress or FAILED beside a complete run
        return f"a complete run, but last status {status}"
    if fault := configuration_fault(run, source.changes):
        return fault
    wanted = [source.changes.get("EPOCHS_DECODE", b2_configuration()["EPOCHS_DECODE"])] * len(FOLDS)
    if source.timed and item.seed == SEEDS[0] and loop_seconds(root, source.runs[item.variant], item.name)[0] != wanted:
        return "its log does not close five training loops of its epochs"
    return None


def _rival_fault(method: str, item: Item, root: Path) -> str | None:
    record, fills = rival_files(method, item, root)
    if not panel._folds_complete(record, f"impute/{population(item.variant)}/baseline/{panel.column(method)}/impute_score"):
        return "no record of five folds"
    if not all((fills / f"{record.stem}_fold{k}.csv").exists() for k in FOLDS):
        return "fills missing"
    log = {name.rpartition(":")[2]: last for name, last in last_status(root, record.relative_to(root).parts[0]).items()}  # the cluster writes "tabpfn_cell:<item>"
    return None if (status := log.get(item.name, "done")) == "done" else f"last status {status}"


def coverage(study: Study, root: Path) -> tuple[str, bool]:
    rows, whole = [], True

    def add(name: str, items: Sequence[Item], why: Callable[[Item], str | None]) -> None:
        nonlocal whole
        faults = [f"{item.name} ({fault})" for item in items if (fault := why(item))]
        whole = whole and not faults
        rows.append([name, f"{len(items) - len(faults)} / {len(items)}", ", ".join(faults) or "none"])

    for label, source in study.sources.items():
        for experiment in dict.fromkeys(source.runs.values()):
            runs, status = finished_runs(root, experiment), last_status(root, experiment)
            add(f"{label} (`{experiment}`)", [Item(v, s, 0) for v, e in source.runs.items() if e == experiment for s in source.seeds],
                lambda item: _run_fault(runs.get((item.variant, item.seed)), item, status.get(item.name), source, root))
    first = next(iter(study.sources.values()))
    for method in study.rivals:
        add(LABEL[method], [Item(v, s, 0) for v in first.runs for s in SEEDS], lambda item: _rival_fault(method, item, root))
    return markdown(["source", "found / expected", "missing or refused"], rows), whole


# ---------------------------------------------------------------- the measures

def measured(study: Study, label: str, root: Path, processes: int, tables: Tables | None) -> tuple[Arm, list[str], list[str]]:
    """A source's folds with ``model/<measure>`` and, on the first source, ``<rival>/<measure>``; every failed check; and the
    fills flagged by E238's gate (used, but not exactly their record's). No score in either list."""
    source, rivals = study.sources[label], study.rivals if label == next(iter(study.sources)) else ()
    arm: Arm = {}
    runs: dict[tuple[str, int], Path] = {}
    for experiment in dict.fromkeys(source.runs.values()):
        mine = [v for v, e in source.runs.items() if e == experiment]
        arm |= load_arm(root, experiment, mine)
        runs |= {key: run for key, run in finished_runs(root, experiment).items() if key[0] in mine}
    problems: list[str] = []
    flagged: list[str] = []
    for method in rivals:
        csvs = {v: pd.concat([pd.read_csv(rival_files(method, Item(v, s, 0), root)[0]) for s in SEEDS], ignore_index=True) for v in arm}
        problems += [f"{v}, {LABEL[method]}: {why.split(': run')[0]} differs" for v, why in tabpfn_mismatches({"B2": arm}, csvs).items()]
        if method == "notmiwae_mean":
            problems += [f"{v}, {LABEL[method]}: {why}" for v, csv in csvs.items() if (why := _protocol(csv, "notmiwae"))]
        arm = attach(arm, csvs, method, source=panel.column(method))
    diverged = [f"{label}: {v}, {LABEL[m]}: a recorded impute_score is not finite" for m in rivals for v in arm
                if not np.isfinite(arm[v][f"{m}/impute_score"].to_numpy(dtype=float)).all()]
    if diverged:  # a diverged fit exports blank fills, which read_fills cannot parse
        return arm, problems + diverged, flagged
    tasks = [Task(item, runs[item.variant, item.seed], {m: rival_files(m, item, root)[1] for m in rivals}, tables[item.variant][0] if tables else None)
             for item in (Item(v, s, 0) for v in source.runs for s in SEEDS)]
    results = panel.run_items(tasks, processes)
    problems += [f"{label}: {why}" for result in results for why in result.problems]
    names = {"b2": "model", **{m: m for m in rivals}}
    for variant, frame in arm.items():
        recorded = frame.set_index(["seed", "fold"])
        computed: dict[str, dict[tuple[int, int], float]] = {}
        for item, row in ((r.item, row) for r in results if r.item.variant == variant for row in r.rows if row.method in names):
            key, where = names[row.method], (item.seed, row.fold)
            verdict = panel.gate(row.rescored, float(recorded[f"{key}/impute_score"].loc[where]))[0]
            if verdict == "flagged":
                flagged.append(f"{label}: {item.name} fold {row.fold}, {LABEL[row.method]}")
            if row.check1 or verdict == "excluded":
                problems.append(f"{label}: {item.name} fold {row.fold}, {LABEL[row.method]}: {row.check1 or 'the fills do not give the recorded impute_score'}")
            computed.setdefault(f"{key}/sw_score", {})[where] = row.sw_score
            computed.setdefault(f"{key}/dist_score", {})[where] = row.dist_score
        arm[variant] = recorded.assign(**{column: pd.Series(values) for column, values in computed.items()}).reset_index()
        columns = [f"{key}/{m}" for key in names.values() for m in study.measures]
        bad = [c for c in columns if c not in arm[variant] or len(arm[variant]) != 15 or not np.isfinite(arm[variant][c].to_numpy(dtype=float)).all()]
        problems += [f"{label}: {variant}, {c.replace('model/', '')} is not finite on 15 folds" for c in bad]
    return arm, problems, flagged


def same_cells(study: Study, arms: Mapping[str, Arm]) -> list[str]:
    """Compared runs whose mean/mode differ on a fold (rel 1e-6): not the same folds and cells."""
    found = []
    for a, b in (pair for pair in study.pairs if pair[1] in arms):
        for v, frame in arms[a].items():
            mine, theirs = (f.set_index(["seed", "fold"]).sort_index().filter(like="mean_mode/") for f in (frame, arms[b][v]))
            if not np.allclose(mine, theirs, rtol=1e-6, atol=0.0, equal_nan=True):
                found.append(f"{a} and {b}: {v}, the mean/mode differs between the two runs")
    return found


def biases(study: Study, root: Path, tables: Tables | None) -> tuple[dict[tuple[float, str], list[float]], list[str]]:
    """E244's signed bias (fill minus truth, averaged within a column, then over columns) on the slope's variants, in the
    standard deviations of the complete table's training rows: 15 folds per (slope, method); and every failed check."""
    out: dict[tuple[float, str], list[float]] = {}
    problems: list[str] = []
    for slope, variant in SLOPES.items():
        if tables is not None:
            whole, complete = tables[variant]
        else:
            sibling = load_complete_sibling(DatasetSpec.from_name(variant, None))
            if sibling is None:
                raise FileNotFoundError(f"{variant} has no complete table")
            whole, complete = panel.load(variant), sibling
        names = list(whole.numerical_columns)
        for seed in SEEDS:
            item = Item(variant, seed, 0)
            run = finished_runs(root, study.sources["B2"].runs[variant])[variant, seed]
            for k, split in enumerate(build_folds(whole.frame, whole.label_column, len(FOLDS), seed), start=1):
                spread = complete[names].iloc[np.asarray(split.train_indices)].std(ddof=0)
                if not (spread > 0).all():
                    problems.append(f"{item.name} fold {k}: a column without spread in the complete training rows")
                    continue
                unit = pd.Series(np.asarray(fold_scaled(whole, split).scaler.scale_, dtype=float), index=names) / spread  # fold z to complete-table units
                cells = panel.read_ledger(run, k, "induced")
                theirs, why = panel.aligned(cells, read_fills(rival_files("notmiwae_mean", item, root)[1] / f"{item.name}_fold{k}.csv"), "notmiwae_mean")
                if theirs is None:
                    problems.append(f"{item.name} fold {k}, bias: {why}")
                    continue
                for method, values in (("b2", cells["imputed"].to_numpy(dtype=object)), ("notmiwae_mean", theirs)):
                    error = pd.Series((values - cells["actual"].to_numpy(dtype=object)).astype(float)).groupby(cells["column"].to_numpy()).mean()
                    out.setdefault((slope, method), []).append(float((error * unit.loc[error.index]).mean()))
    problems += [f"slope {slope:g}, {LABEL[method]}: a bias is not finite" for (slope, method), folds in out.items() if not np.isfinite(folds).all()]
    return out, problems


# ---------------------------------------------------------------- Markdown

@dataclass(frozen=True)
class Compared:
    a: float
    b: float
    gap: float
    interval: tuple[float, float, float]  # of a - b, at 1/4
    calls: tuple[str, ...]  # better / none / worse for A, by each of RULES


def compared(a: pd.DataFrame, left: str, b: pd.DataFrame, right: str) -> Compared:
    folds = a[["seed", "fold", left]].rename(columns={left: "a"}).merge(
        b[["seed", "fold", right]].rename(columns={right: "b"}), on=["seed", "fold"], validate="one_to_one")
    assert len(folds) == len(a) == len(b)
    folds = folds.assign(diff=folds["a"] - folds["b"])
    mean_a, mean_b = float(folds["a"].mean()), float(folds["b"].mean())
    return Compared(mean_a, mean_b, (mean_a - mean_b) / mean_b if mean_b else float("nan"), nadeau_bengio_interval(folds["diff"]),
                    tuple(judge(folds) for judge in RULES.values()))


def _interval(interval: tuple[float, float, float]) -> str:
    return "{:+.4f} [{:+.4f}, {:+.4f}]".format(*interval)


def tables_of(study: Study, arms: Mapping[str, Arm]) -> list[str]:
    first = next(iter(study.sources))

    def side(label: str, variant: str) -> tuple[pd.DataFrame, str]:
        return (arms[label][variant], "model") if label in arms else (arms[first][variant], label)

    everyone = next(iter(study.groups.values()))
    summary, detail = [], []
    for measure in study.measures:
        for a, b in study.pairs:
            by = {}
            for v in everyone:
                (left, x), (right, y) = side(a, v), side(b, v)
                by[v] = compared(left, f"{x}/{measure}", right, f"{y}/{measure}")
            for group, members in study.groups.items():
                tallies = [" / ".join(str([by[v].calls[i] for v in members].count(word)) for word in ("better", "none", "worse")) for i in range(len(RULES))]
                summary.append([_name(measure), _name(a), _name(b), f"{group} ({len(members)})", _pct(float(np.median([by[v].gap for v in members]))), *tallies])
            detail += [[_name(measure), _name(a), _name(b), v, _num(c.a), _num(c.b), _pct(c.gap), _interval(c.interval), *c.calls] for v, c in by.items()]
    return ["## 1. Median gap, and variants better / none / worse for A", markdown(["measure", "A", "B", "variants", "median gap", *RULES], summary),
            "## 2. Per variant", markdown(["measure", "A", "B", "variant", "A mean", "B mean", "gap", "A − B [NB 1/4]", *RULES], detail)]


def seconds_table(study: Study, root: Path) -> list[str]:
    """Each timed source's median fold of the reference's seed, and its ratio to the reference's."""
    medians = {label: [float(np.median(loop_seconds(root, source.runs[v], f"{v}_s{SEEDS[0]}")[1])) for v in HP_VARIANTS]
               for label, source in study.sources.items() if source.timed}
    rows = [[label, *(f"{x:.0f} (×{x / ref:.2f})" for x, ref in zip(mine, medians[REF])), f"×{np.median(np.divide(mine, medians[REF])):.2f}"]
            for label, mine in medians.items()]
    return ["## 3. Training seconds, indicative",
            f"The median over the five folds of the decoder's training loop (B2 has no pre-training), seed {SEEDS[0]} on both sides, and its ratio to B2's own run "
            "on the cluster (`e254-ref`). From the logs' progress bars, in whole seconds: the runs' `total_seconds` also holds the baselines' fits, which only the first "
            "run on a fold pays. `e236-b2-b2` ran on another machine and is not here. Jobs share a GPU.",
            markdown(["arm", *HP_VARIANTS, "median ratio"], rows)]


def bias_table(found: Mapping[tuple[float, str], Sequence[float]]) -> list[str]:
    return ["## 3. Beside: the signed bias along the slope of `biodeg_60nan`",
            "Fill minus truth, averaged within a column and then over columns, in the standard deviations of the complete table's training rows (E244's "
            "unit); negative is below the truth. Mean over the 15 folds [NB 1/4]. It is the bias on the MNAR variant itself: not-MIWAE has no run on the MCAR "
            "partner, so E244's shift cannot be formed. Slope 0.5 is E237's and E238's `biodeg_probit_60nan`.",
            markdown(["slope", "B2", LABEL["notmiwae_mean"]],
                     [[f"{slope:g}", *(_interval(nadeau_bengio_interval(found[slope, m])) for m in ("b2", "notmiwae_mean"))] for slope in SLOPES])]


def read(name: str, root: Path, header: str, processes: int, tables: Tables | None = None) -> tuple[str, int]:
    """The page and its exit code: 3 while the coverage is incomplete, 1 when a check fails (no score either way), 0 read."""
    study = STUDIES[name]
    text, whole = coverage(study, root)
    if not whole:
        return f"{header}\n\n## Coverage: NOT READ\n\n{text}\n", 3
    arms: dict[str, Arm] = {}
    problems: list[str] = []
    flagged: list[str] = []
    for label in study.sources:
        if label == REF:  # read for its seconds alone
            continue
        arms[label], found, off = measured(study, label, root, processes, tables)
        problems += found
        flagged += off
    problems += same_cells(study, arms)
    beside: list[str] = []
    if name == "e256" and not problems:
        signed, found = biases(study, root, tables)
        problems += found
        beside = [] if problems else bias_table(signed)
    if problems:
        return f"{header}\n\n## NOT READ: {len(problems)} failed checks\n\n" + "\n".join(f"- {why}" for why in problems) + "\n", 1
    if name == "e254":
        beside = seconds_table(study, root)
    return "\n\n".join([
        header, "Descriptive, **no call**. " + study.notes,
        "Gap = (A − B) / B of the paired means, negative when A is ahead; every measure is lower-is-better. NB: Nadeau–Bengio 95% interval over the 15 (seed, "
        "fold) pairs at that test/train ratio; old t: the plain t interval with every seed agreeing.",
        "Fills used whose rescored `impute_score` is off the record by more than 1e-6 relative, within 0.005: " + ("; ".join(flagged) or "none") + ".",
        "## Coverage", text, *tables_of(study, arms), *beside]) + "\n", 0


def header_of(name: str, argv: Sequence[str]) -> tuple[str, str]:
    """``e238_panel.provenance`` under this read's title and ticket, its refusal extended to this file, tracked or not, and B2's
    configuration."""
    head, refused = panel.provenance(argv)
    own = subprocess.run(["git", "status", "--porcelain", "--", str(Path(__file__).resolve()), str(B2_CONFIG)], cwd=REPO, capture_output=True, text=True, check=True)
    return (f"# {STUDIES[name].title} (ticket 127)\n\n{head.split(chr(10) * 2, 1)[1]}",
            refused.replace("ticket 120", "ticket 127") or ("e254_read.py or configs/b2.json is not committed as it stands" if own.stdout.strip() else ""))


# ---------------------------------------------------------------- selftest: fabricated tables, runs, records and fills

def _selftest_tables() -> None:
    """The registered grid, the interval by hand, and the page's direction and tallies."""
    assert {name: sum(len(s.runs) * len(s.seeds) for s in study.sources.values() if set(s.runs.values()) & {
        "e254-ref", "e255-b2-10k", "e257-sw", *(f"e254-{a}" for a in HP_ARMS)}) for name, study in STUDIES.items()} == {"e254": 100, "e255": 6, "e256": 0, "e257": 24}
    assert len(STUDIES["e256"].groups["all"]) * len(SEEDS) == 21 and len(HP_ARMS) == 8
    b2 = b2_configuration()
    assert (b2["LAYERS"], b2["DIM"], b2["HEADS"], b2["MASK_RATE_MIN"], b2["MASK_RATE_MAX"], b2["EPOCHS_DECODE"], b2["TRAIN_ROWS"]) == (2, 128, 16, 0.15, 0.75, 750, 0)
    for source in (s for study in STUDIES.values() for s in study.sources.values()):  # a change moves no key it does not name
        assert complete_configuration(Hyperparameters.from_mapping({**b2, **source.changes}), "imputation") == {**b2, **source.changes}
        assert all(b2[key] != value for key, value in source.changes.items())
    # Variance 12/14, t(0.975, 14) = 2.1447867: margins 1.1174 at 1/4, 1.1787 at 2/7 and 0.5127 for the old t.
    keys = pd.DataFrame({"seed": np.repeat(SEEDS, 5), "fold": list(FOLDS) * 3})
    noise = np.tile([-1.0, 1.0, -1.0, 1.0, 0.0], 3)
    flat = keys.assign(y=2.0)
    for shift, words, shown in ((-1.15, ("better", "none", "better"), "-1.1500 [-2.2674, -0.0326]"), (1.15, ("worse", "none", "worse"), "+1.1500 [+0.0326, +2.2674]"),
                                (-1.0, ("none", "none", "better"), "-1.0000 [-2.1174, +0.1174]"), (0.0, ("none",) * 3, "+0.0000 [-1.1174, +1.1174]")):
        one = compared(keys.assign(x=2.0 + shift + noise).sample(frac=1, random_state=1), "x", flat, "y")  # pairs on (seed, fold), not on order
        assert one.calls == words and _interval(one.interval) == shown and np.isclose(one.gap, shift / 2), one
        # On the page, each rule under its own column, in the tallies and per variant.
        toy = Study("", "", ("impute_score",), {"A": Source({}), "B": Source({})}, (("A", "B"),), {"all": ("v",)})
        text = "\n".join(tables_of(toy, {"A": {"v": keys.assign(**{"model/impute_score": 2.0 + shift + noise})}, "B": {"v": flat.rename(columns={"y": "model/impute_score"})}}))
        tallies = [" / ".join(str(int(word == side)) for side in ("better", "none", "worse")) for word in words]
        assert _row(text, "impute_score", "A", "B", "all (1)")[1:] == tallies and _row(text, "impute_score", "A", "B", "v")[3:] == [shown, *words], text


def _constant(run_or_fills: Mapping[int, Path], record: Path, stem: str, name: str, shift: float) -> dict[int, tuple[float, float]]:
    """Every fill of five folds set to the truth plus ``shift``, and the record to match, by hand: the error is ``shift`` in each
    cell and the fold's mean/mode is 0 in its own scaled units. Returns each fold's impute_score and dist_score."""
    raw, scores = pd.read_csv(record).set_index("fold"), {}
    for k, path in run_or_fills.items():
        cells = pd.read_csv(path)
        cells.assign(**{name: cells["actual"] + shift}).to_csv(path, index=False)
        truth, size = cells["actual"], abs(shift)
        scores[k] = size / float(np.sqrt((truth ** 2).mean())), size / float(truth.abs().groupby(cells["column"]).mean().mean())
        for metric, value in (("impute_score", scores[k][0]), ("mae_num_z", size), ("rmse_num_z", size)):
            raw.loc[k, f"{stem}/{metric}"] = value
    raw.reset_index().to_csv(record, index=False)
    return scores


def _shift_run(root: Path, experiment: str, variant: str, seed: int, shift: float) -> dict[int, tuple[float, float]]:
    run = finished_runs(root, experiment)[variant, seed]
    return _constant({k: run / "imputation" / f"imputation_fold_{k}_cells.csv" for k in FOLDS}, run / "metrics" / "raw_fold_metrics.csv",
                     f"impute/{population(variant)}", "imputed", shift)


def _shift_rival(root: Path, method: str, variant: str, seed: int, shift: float) -> dict[int, tuple[float, float]]:
    record, fills = rival_files(method, Item(variant, seed, 0), root)
    return _constant({k: fills / f"{record.stem}_fold{k}.csv" for k in FOLDS}, record, f"impute/{population(variant)}/baseline/{panel.column(method)}",
                     panel.column(method), shift)


def _copy_run(root: Path, old: str, new: str, seeds: Sequence[int], variant: str, renamed: str | None = None) -> None:
    for seed in seeds:
        name = renamed or variant
        source = finished_runs(root, old)[variant, seed]
        shutil.copytree(source, root / new / f"{name}_s{seed}" / "results" / name / source.name)


def _trimmed(*names: str) -> Study:
    """E254 on these arms only: every arm takes the same path, and all eight would cost the selftest its minute."""
    study = STUDIES["e254"]
    return replace(study, sources={k: s for k, s in study.sources.items() if k in (*names, "B2", REF)}, pairs=tuple(p for p in study.pairs if p[0] in names))


def _fabricate(root: Path) -> dict[str, tuple[PreparedDataset, pd.DataFrame]]:
    """Every file of the four studies, every fill the truth plus a constant: B2 at 0.5, and per study the constants below."""
    prepared, complete, numerical, categorical = panel._fake_tables(np.random.default_rng(0))["vehicle_probit_60nan"]
    assert complete is not None
    layout = {2: HP_VARIANTS, 3: (*MAR, *MNAR), 4: WIDE}
    fake = {v: (prepared, None if v == WIDE[0] else complete, numerical, categorical) for vs in layout.values() for v in vs}
    with mock.patch.object(panel, "_fake_tables", lambda rng: fake):
        whole = panel._fabricate(root, layout)[HP_VARIANTS[0]]
    for source in STUDIES["e254"].sources.values():
        for v, experiment in source.runs.items():
            if experiment != "e236-b2-b2":
                _copy_run(root, "e236-b2-b2", experiment, source.seeds, v)
    for v in WIDE:
        _copy_run(root, "e236-b4-b2", "e255-b2-10k", SEEDS, v)
    for v in (*MAR, *MNAR):
        _copy_run(root, "e237-b3-b2", "e257-sw", SEEDS, v)
    for v in STUDIES["e256"].groups["all"]:
        _copy_run(root, "e237-b3-b2", STUDIES["e256"].sources["B2"].runs[v], SEEDS, SLOPES[0.5], v)

    def copy_rival(old: tuple[Path, Path], new: tuple[Path, Path]) -> None:
        new[1].mkdir(parents=True, exist_ok=True)
        shutil.copy(old[0], new[0])
        for k in FOLDS:
            shutil.copy(old[1] / f"{old[0].stem}_fold{k}.csv", new[1] / f"{new[0].stem}_fold{k}.csv")

    for seed in SEEDS:
        old = rival_files("notmiwae_mean", Item(SLOPES[0.5], seed, 0), root)
        pd.read_csv(old[0]).assign(**{"impute/masked/baseline/notmiwae_mean/fold_preprocessing_fold": 1.0}).to_csv(old[0], index=False)
        for v in STUDIES["e256"].groups["all"]:
            copy_rival(old, rival_files("notmiwae_mean", Item(v, seed, 0), root))
        item = Item(WIDE[1], seed, 0)
        copy_rival(rival_files("tabpfn", item, root), rival_files("tabpfn_pm", item, root))
        # The mean/mode the rivals' CSVs log, which the fabrication leaves out.
        for method, v in (("tabpfn", WIDE[0]), ("tabpfn", WIDE[1]), ("tabpfn_pm", WIDE[0]), ("tabpfn_pm", WIDE[1]),
                          *(("notmiwae_mean", v) for v in STUDIES["e256"].sources["B2"].runs)):
            record = rival_files(method, Item(v, seed, 0), root)[0]
            experiment = STUDIES["e255" if v in WIDE else "e256"].sources["B2"].runs[v]
            naive = f"impute/{population(v)}/baseline/mean_mode/rmse_num_z"
            logged = pd.read_csv(finished_runs(root, experiment)[v, seed] / "metrics" / "raw_fold_metrics.csv").set_index("fold")[naive]
            csv = pd.read_csv(record)
            csv.assign(**{naive: csv["fold"].map(logged)}).to_csv(record, index=False)
    for study in STUDIES.values():
        for source in study.sources.values():
            for experiment in set(source.runs.values()):
                for run in finished_runs(root, experiment).values():
                    (run / "hyperparameters.json").write_text(json.dumps({**b2_configuration(), **source.changes}))
    return {v: (whole, complete) for study in STUDIES.values() for s in study.sources.values() for v in s.runs}


def _row(text: str, *starts: str) -> list[str]:
    """The one table row whose first cells are these, its other cells."""
    found = [line for line in text.splitlines() if line.startswith("| " + " | ".join(starts) + " | ")]
    assert len(found) == 1, (starts, text)
    return found[0].strip("| ").split(" | ")[len(starts):]


def _mean(scores: Sequence[Mapping[int, tuple[float, float]]], which: int) -> str:
    return f"{np.mean([one[which] for by_fold in scores for one in by_fold.values()]):.4f}"


def _write_logs(root: Path) -> None:
    """The cells' logs as tqdm leaves them, with loops of 1850 s in the median fold of the reference (×2 with 4 layers, ×0.4 with 300 epochs)."""
    for arm, epochs, factor in (("ref", 750, 1.0), ("layers4", 750, 2.0), ("dim64", 750, 1.0), ("ep300", 300, 0.4)):
        (root / f"e254-{arm}" / "logs").mkdir()
        for v in HP_VARIANTS:
            text = ""
            for whole in (int(factor * x) for x in (9000, 10, 20, 1850, 2000)):
                clock = f"{whole // 3600}:{whole // 60 % 60:02d}:{whole % 60:02d}" if whole >= 3600 else f"{whole // 60:02d}:{whole % 60:02d}"
                text += (f"Pre train epochs: 0it [00:00, ?it/s]\n\rDecode epochs:   0%|          | 0/{epochs} [00:00<?, ?it/s]"
                         f"\rDecode epochs: 100%|█████████▉| {epochs - 1}/{epochs} [00:01<00:00, 9.99it/s]"
                         f"\rDecode epochs: 100%|██████████| {epochs}/{epochs} [{clock}<00:00, 38.31it/s]\n")
            (root / f"e254-{arm}" / "logs" / f"{v}_s7001.log").write_text(text)


BETTER, NONE, WORSE = ("4 / 0 / 0",) * 3, ("0 / 4 / 0",) * 3, ("0 / 0 / 4",) * 3


def _selftest_pages(root: Path, tables: Tables, processes: int) -> None:
    def page(name: str) -> str:
        text, code = read(name, root, "# selftest", processes, tables)
        assert code == 0 and "no call" in text and not re.search("supported|refuted|mixed", text, re.IGNORECASE), text
        return text

    for experiment, variants in (("e236-b2-b2", HP_VARIANTS), ("e236-b4-b2", WIDE), ("e237-b3-b2", (*MAR, *MNAR))):
        for v in variants:
            for s in SEEDS:
                _shift_run(root, experiment, v, s, 0.5)

    # E254: one arm at 0.4 (better by 20%), one at 0.6 (worse by 20%), one at B2's 0.5. A shift's Wasserstein distance is the shift.
    shifts = {"layers4": 0.4, "dim64": 0.6, "ep300": 0.5}
    by_hand = {(arm, v): [_shift_run(root, f"e254-{arm}", v, s, shift) for s in SEEDS] for arm, shift in shifts.items() for v in HP_VARIANTS}
    _write_logs(root)
    text = page("e254")
    for measure in STUDIES["e254"].measures:
        for arm in shifts:
            gap, *tallies = _row(text, measure, arm, "B2", "all (4)")
            assert tuple(tallies) == (BETTER if arm == "layers4" else WORSE if arm == "dim64" else NONE), (measure, arm, text)
            if measure != "sw_score":
                assert gap == {"layers4": "-20.0%", "dim64": "+20.0%"}.get(arm, "+0.0%"), (measure, arm, gap)
    for which, measure in enumerate(("impute_score", "dist_score")):
        assert _row(text, measure, "layers4", "B2", "letter_60nan")[0] == _mean(by_hand["layers4", "letter_60nan"], which), text
    assert _row(text, "layers4") == ["3700 (×2.00)"] * 4 + ["×2.00"] and _row(text, "ep300") == ["740 (×0.40)"] * 4 + ["×0.40"], text
    assert _row(text, REF) == ["1850 (×1.00)"] * 4 + ["×1.00"] and "within 0.005: none." in text, text

    # E255: the capped run at 0.6 against B2's 0.5, TabPFN's 0.4 and PM's 0.8.
    for v in WIDE:
        for s in SEEDS:
            _shift_run(root, "e255-b2-10k", v, s, 0.6)
        plain = [_shift_rival(root, "tabpfn", v, s, 0.4) for s in SEEDS]
        masked = [_shift_rival(root, "tabpfn_pm", v, s, 0.8) for s in SEEDS]
    panel._edit_csv(rival_files("tabpfn_pm", Item(WIDE[0], 7001, 0), root)[0], 4, "impute/masked/baseline/tabpfn/impute_score", 0.001)
    text = page("e255")
    assert f"within 0.005: B2, 10,000 rows: {WIDE[0]}_s7001 fold 4, TabPFN v2 PM." in text, text
    for measure in ("impute_score", "MAE (z)", "dist_score"):
        for b, gap, tally in (("B2", "+20.0%", "0 / 0 / 2"), ("TabPFN v2", "+50.0%", "0 / 0 / 2"), ("TabPFN v2 PM", "-25.0%", "2 / 0 / 0")):
            assert _row(text, measure, "B2, 10,000 rows", b, "both (2)") == [gap, *[tally] * 3], (measure, b, text)
    assert _row(text, "MAE (z)", "B2, 10,000 rows", "TabPFN v2 PM", WIDE[0])[:3] == ["0.6000", "0.8000", "-25.0%"], text
    for b, scores in (("TabPFN v2", plain), ("TabPFN v2 PM", masked)):
        for which, measure in enumerate(("impute_score", "dist_score")):
            assert _row(text, measure, "B2, 10,000 rows", b, WIDE[1])[1] == _mean(scores, which), (b, measure, text)

    # E256: at 80nan B2 at 0.4 against 0.5; on the new slopes B2 fills 0.2 below the truth and not-MIWAE 0.4 above it.
    below = {v: 0.4 if v in AT_80 else -0.2 for v in STUDIES["e256"].groups["all"]}
    for v, shift in below.items():
        for s in SEEDS:
            _shift_run(root, STUDIES["e256"].sources["B2"].runs[v], v, s, shift)
            _shift_rival(root, "notmiwae_mean", v, s, 0.5 if v in AT_80 else 0.4)
    for s in SEEDS:
        _shift_rival(root, "notmiwae_mean", SLOPES[0.5], s, -0.3)
    text = page("e256")
    for measure in ("impute_score", "MAE (z)", "dist_score"):
        for group, gap, n in (("all (7)", "-20.0%", 7), ("80nan (4)", "-20.0%", 4), ("biodeg's slopes (3)", "-50.0%", 3)):
            assert _row(text, measure, "B2", "not-MIWAE", group) == [gap, *[f"{n} / 0 / 0"] * 3], (measure, group, text)
    assert f"| {SLOPES[0.5]} |" not in text, text  # read in E238: its bias alone is here
    whole, complete = tables[SLOPES[0.5]]
    unit = []
    for s in SEEDS:
        for split in build_folds(whole.frame, "class", 5, s):
            rows = np.asarray(split.train_indices)
            unit.append(float(np.mean(np.nanstd(whole.frame[["a", "b"]].to_numpy()[rows], axis=0) / np.std(complete[["a", "b"]].to_numpy()[rows], axis=0))))
    assert not np.isclose(np.mean(unit), 1.0, atol=1e-3)  # the fold's own unit would show
    for slope in SLOPES:
        ours, theirs = (0.5, -0.3) if slope == 0.5 else (-0.2, 0.4)
        assert [cell.split(" ")[0] for cell in _row(text, f"{slope:g}")] == [f"{x * np.mean(unit):+.4f}" for x in (ours, theirs)], (slope, text)

    # E257: better on MAR (0.4), worse on MNAR (0.6), against 0.5.
    for v in (*MAR, *MNAR):
        for s in SEEDS:
            _shift_run(root, "e257-sw", v, s, 0.4 if v in MAR else 0.6)
    text = page("e257")
    for measure in STUDIES["e257"].measures:
        cells = {group: _row(text, measure, "epoch by sw_score", "B2", group) for group in ("all (8)", "MAR (4)", "MNAR (4)")}
        assert cells["all (8)"][1:] == ["4 / 0 / 4"] * 3 and tuple(cells["MAR (4)"][1:]) == BETTER and tuple(cells["MNAR (4)"][1:]) == WORSE, text
        # sw_score by hand: SW over the mean/mode fill's SW, not the raw distance.
        for experiment, column in (("e257-sw", 0), ("e237-b3-b2", 1)) if measure == "sw_score" else ():
            ratios = []
            for s in SEEDS:
                scored = panel.item_unit(Task(Item(MAR[0], s, 0), finished_runs(root, experiment)[MAR[0], s], {}, tables[MAR[0]][0])).rows
                distance = {(one.method, one.fold): one.sw for one in scored}
                ratios += [distance["b2", k] / distance["mean_mode", k] for k in FOLDS]
            assert _row(text, measure, "epoch by sw_score", "B2", MAR[0])[column] == f"{np.mean(ratios):.4f}", text
        assert measure == "sw_score" or [c[0].replace("-0.0%", "+0.0%") for c in cells.values()] == ["+0.0%", "-20.0%", "+20.0%"], text  # -20% and +20% average to a signed 0


def _selftest_bias_checks(root: Path, tables: Tables) -> None:
    whole, complete = tables[SLOPES[2.0]]
    found, problems = biases(STUDIES["e256"], root, {**tables, SLOPES[2.0]: (whole, complete.assign(a=1.0))})
    assert len(problems) == 15 and f"{SLOPES[2.0]}_s7001 fold 1: a column without spread in the complete training rows" in problems, problems
    assert (2.0, "b2") not in found and len(found[1.0, "b2"]) == 15
    fills = rival_files("notmiwae_mean", Item(SLOPES[2.0], 7001, 0), root)[1] / f"{SLOPES[2.0]}_s7001_fold1.csv"
    kept, whole_fills = fills.read_bytes(), pd.read_csv(fills)
    for change, needle in ((whole_fills.iloc[1:], f"{SLOPES[2.0]}_s7001 fold 1, bias: cells differ: 1 missing from the fills, 0 extra"),
                           (whole_fills.assign(notmiwae_mean=np.inf), "slope 2, not-MIWAE: a bias is not finite")):
        change.to_csv(fills, index=False)
        assert biases(STUDIES["e256"], root, tables)[1] == [needle]
    fills.write_bytes(kept)
    with mock.patch(f"{__name__}.biases", lambda *_: ({}, ["a failed check"])):  # the read stops on it
        text, code = read("e256", root, "# selftest", 1, tables)
    assert code == 1 and "- a failed check" in text and "## 1." not in text, text


def _selftest_refusals(root: Path, tables: Tables, processes: int) -> None:
    def refused(name: str, code: int, *needles: str) -> None:
        text, got = read(name, root, "# selftest", processes, tables)
        assert got == code and "NOT READ" in text and all(needle in text for needle in needles), (needles, text)
        assert "## 1." not in text and "%" not in text and not re.search(r"\d\.\d{4}", text), text

    def broken(path: Path, change: Callable[[Path], object], name: str, code: int, needle: str) -> None:
        kept = path.read_bytes()
        change(path)
        refused(name, code, needle)
        path.write_bytes(kept)

    def config(**changes: object) -> Callable[[Path], object]:
        return lambda p: p.write_text(json.dumps({**json.loads(p.read_text()), **changes}))

    def edit(fold: int, key: str, by: float) -> Callable[[Path], object]:
        return lambda p: panel._edit_csv(p, fold, key, by)

    def run_of(experiment: str, variant: str) -> Path:
        return finished_runs(root, experiment)[variant, 7001]

    settings = "hyperparameters.json"
    broken(run_of("e254-layers4", "letter_60nan") / settings, config(LAYERS=2), "e254", 3, "letter_60nan_s7001 (configuration not its arm's in LAYERS)")
    broken(run_of("e254-ep300", "letter_60nan") / settings, config(DIM=64), "e254", 3, "letter_60nan_s7001 (configuration not its arm's in DIM)")
    broken(run_of("e254-ref", "biodeg_60nan") / settings, config(NEW_KEY=None), "e254", 3, "| B2, cluster (`e254-ref`) | 3 / 4 | biodeg_60nan_s7001 (configuration not")
    broken(run_of("e236-b2-b2", "biodeg_60nan") / settings, config(EPOCHS_DECODE=300), "e254", 3, "| B2 (`e236-b2-b2`) | 11 / 12 |")
    broken(run_of("e255-b2-10k", WIDE[0]) / settings, config(TRAIN_ROWS=0), "e255", 3, "in TRAIN_ROWS)")
    broken(run_of("e257-sw", MAR[0]) / settings, config(DECODE_METRIC="impute_score"), "e257", 3, "in DECODE_METRIC)")
    broken(run_of("e250-b2", AT_80[0]) / settings, Path.unlink, "e256", 3, "(no hyperparameters.json)")
    summary = run_of("e254-ref", "biodeg_60nan") / "metrics" / "cv_summary.json"
    broken(summary, Path.unlink, "e254", 3, "biodeg_60nan_s7001 (missing)")
    (root / "e254-ref" / "progress.log").write_text("2026-12-23 03:00:00 -0300 FAILED biodeg_60nan_s7001\n")
    broken(summary, Path.unlink, "e254", 3, "biodeg_60nan_s7001 (FAILED)")
    (root / "e254-ref" / "progress.log").unlink()
    broken(run_of("e257-sw", MAR[0]) / "imputation" / "imputation_fold_3_cells.csv", Path.unlink, "e257", 3, f"{MAR[0]}_s7001 (missing)")
    raw = Path("metrics") / "raw_fold_metrics.csv"
    broken(run_of("e257-sw", MAR[0]) / raw, lambda p: pd.read_csv(p).iloc[1:].to_csv(p, index=False), "e257", 3, f"{MAR[0]}_s7001 (missing)")
    for experiment, name, item in (("e257-sw", "e257", f"{MAR[0]}_s7001"), ("e256-notmiwae", "e256", f"{AT_80[0]}_s7001")):
        for last in ("start", "FAILED"):
            (root / experiment / "progress.log").write_text(f"2026-12-23 03:00:00 -0300 {last} {item}\n")
            refused(name, 3, f"last status {last})")
        (root / experiment / "progress.log").write_text(f"2026-12-23 03:00:00 -0300 FAILED {item}\n2026-12-23 04:00:00 -0300 done {item}\n")
        assert coverage(STUDIES[name], root)[1]
    capped_log = root / "e255-b2-10k" / "progress.log"
    capped_log.write_text("2026-12-23 14:39:13 -0300 FAILED mimic-wide_natural_s7001\n")
    assert coverage(STUDIES["e255"], root)[1]  # the one accepted cell
    broken(run_of("e255-b2-10k", "mimic-wide_natural") / raw, Path.unlink, "e255", 3, "mimic-wide_natural_s7001 (FAILED)")  # only with its scores on disk
    capped_log.write_text("2026-12-23 14:39:13 -0300 FAILED mimic-wide_natural_s7002\n")
    refused("e255", 3, "mimic-wide_natural_s7002 (a complete run, but last status FAILED)")
    capped_log.unlink()
    slurm = root / "e247-tabpfn" / "progress.log"
    slurm.write_text(f"2026-12-23 03:00:00 -0300 FAILED tabpfn_cell:{WIDE[1]}_s7002 (slurm 1 medusa6)\n")
    refused("e255", 3, f"{WIDE[1]}_s7002 (last status FAILED)")
    slurm.unlink()
    for arm in ("ref", "ep300"):
        log = root / f"e254-{arm}" / "logs" / "biodeg_60nan_s7001.log"
        for change in (Path.unlink, lambda p: p.write_text(p.read_text().rpartition("\r")[0]),  # no log; the fifth loop not closed
                       lambda p: p.write_text(p.read_text().replace("300", "200").replace("750", "200"))):
            broken(log, change, "e254", 3, "biodeg_60nan_s7001 (its log does not close five training loops of its epochs)")
    (root / "e254-ref").rename(root / "away")
    refused("e254", 3, "| B2, cluster (`e254-ref`) | 0 / 4 |")
    (root / "away").rename(root / "e254-ref")

    masked, fills = rival_files("tabpfn_pm", Item(WIDE[1], 7001, 0), root)
    assert masked == root / "e247-tabpfn" / "tabpfn" / f"{WIDE[1]}_s7001_ctx20.csv"
    plain = rival_files("tabpfn", Item(WIDE[0], 7001, 0), root)[0]
    miwae, miwae_fills = rival_files("notmiwae_mean", Item(NEW_SLOPES[0], 7001, 0), root)
    broken(masked, Path.unlink, "e255", 3, f"| TabPFN v2 PM | 5 / 6 | {WIDE[1]}_s7001 (no record of five folds)")
    broken(fills / f"{WIDE[1]}_s7001_ctx20_fold4.csv", Path.unlink, "e255", 3, f"{WIDE[1]}_s7001 (fills missing)")
    broken(miwae, lambda p: pd.read_csv(p).iloc[1:].to_csv(p, index=False), "e256", 3, f"| not-MIWAE | 23 / 24 | {NEW_SLOPES[0]}_s7001 (no record")

    # Failed checks, one of each kind, all named by one read per study.
    naive, tmatch = "baseline/mean_mode/rmse_num_z", WIDE[1]
    capped = [finished_runs(root, "e255-b2-10k")[tmatch, seed] / raw for seed in SEEDS]
    breaks: dict[str, list[tuple[Path, Callable[[Path], object], str]]] = {
        "e255": [(capped[0], edit(2, "impute/induced/impute_score", 0.01), f"{tmatch}_s7001 fold 2, B2: the fills do not give the recorded impute_score"),
                 (capped[1], edit(2, f"impute/induced/{naive}", 0.01), f"{tmatch}_s7002 fold 2: mean/mode rmse_num_z off the run's"),
                 (capped[1], lambda p: None, f"B2, 10,000 rows and B2: {tmatch}, the mean/mode differs between the two runs"),
                 (capped[2], edit(2, "impute/induced/mae_num_z", float("nan")), f"{tmatch}, mae_num_z is not finite on 15 folds"),
                 (masked, edit(3, "impute/induced/baseline/tabpfn/impute_score", 0.01), f"{tmatch}_s7001 fold 3, TabPFN v2 PM: the fills do not give"),
                 (plain, edit(3, f"impute/masked/{naive}", 0.01), f"{WIDE[0]}, TabPFN v2: B2 seed 7001 fold 3 mean_mode/rmse_num_z differs")],
        "e256": [(miwae, edit(1, "impute/masked/baseline/notmiwae_mean/fold_preprocessing_fold", -1.0), "not-MIWAE: not fold_preprocessing_fold"),
                 (miwae_fills / f"{NEW_SLOPES[0]}_s7001_fold2.csv", lambda p: pd.read_csv(p).iloc[1:].to_csv(p, index=False), "cells differ: 1 missing from the fills")]}
    blank = miwae_fills / f"{NEW_SLOPES[0]}_s7001_fold2.csv"
    breaks["e256 "] = [(miwae, edit(2, "impute/induced/baseline/notmiwae_mean/impute_score", float("nan")), f"{NEW_SLOPES[0]}, not-MIWAE: a recorded impute_score is not finite"),
                       (blank, lambda p: pd.read_csv(p).assign(notmiwae_mean=np.nan).to_csv(p, index=False), "NOT READ: 1 failed checks")]
    for name, listed in breaks.items():
        kept = {path: path.read_bytes() for path, _, _ in listed}
        for path, change, _ in listed:
            change(path)
        refused(name.strip(), 1, *(needle for _, _, needle in listed))
        for path, content in kept.items():
            path.write_bytes(content)


def selftest(processes: int = 2) -> None:
    _selftest_tables()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in STUDIES:
            text, code = read(name, root, "# empty", 1)
            assert code == 3 and "NOT READ" in text and "| 0 / " in text and "## 1." not in text, text
        with mock.patch.dict(STUDIES, {"e254": _trimmed("layers4", "dim64", "ep300")}):
            tables = _fabricate(root)
            _selftest_pages(root, tables, processes)
            _selftest_bias_checks(root, tables)
            _selftest_refusals(root, tables, processes)
    print("selftest ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", nargs="?", choices=tuple(STUDIES))
    parser.add_argument("action", nargs="?", choices=("coverage", "read"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--selftest", action="store_true")
    options = parser.parse_args()
    if options.selftest:
        selftest()
        return
    if options.action is None:
        parser.error("a study (e254, e255, e256 or e257) and an action (coverage or read) are required")
    if options.action == "coverage":
        text, whole = coverage(STUDIES[options.study], options.root)
        print(text)
        sys.exit(0 if whole else 3)
    header, refused = header_of(options.study, sys.argv)
    if refused:
        sys.exit(f"read refused: {refused}")
    text, code = read(options.study, options.root, header, PROCESSES)
    print(text, end="")
    sys.exit(code)


if __name__ == "__main__":
    main()

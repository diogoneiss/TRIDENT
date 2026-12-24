"""E261's single read (ticket imputation-protocol/130, as amended on 2026-12-23): B2 under Censor-MNAR on five large tables.

    uv run --no-sync --python 3.11 python -B scripts/explore/e261_read.py coverage [--root DIR]
    uv run --no-sync --python 3.11 python -B scripts/explore/e261_read.py read [--root DIR] > docs/reports/e261-read.md
    uv run --no-sync --python 3.11 python -B scripts/explore/e261_read.py --selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set. ``coverage`` counts files and folds, never a score, and exits 3
while an item is missing. ``read`` prints Markdown: it refuses (coverage only, exit 3) while an item is missing, refuses while
this file or the tracked code under ``scripts/`` and ``src/`` differs from the commit, and prints no score (exit 1) when a gate
fails. ``PANEL_PROCESSES`` (default 6) workers, one BLAS thread each.

The rules are the ticket's; what each table shows, and its sign, is written above it. In short: aligned bias is fill minus
truth, averaged within a column, over the column's standard deviation in the complete table's training rows, times +1 where the
lowest values were hidden (left) and -1 where the highest were (right), then averaged over the censored columns. Above 0 the
fills were pulled toward the observed side. The sides come from ``datasets/censor_manifest.json``; an MCAR partner (and
``probit_60nan``, P5) is read on its Censor variant's columns and sides. ``sw_score`` and ``dist_score`` are
``e238_panel.item_unit``'s. ``bar`` is the best of report_common's ``WEAK`` per run on the five-fold mean of the score being
read, so separately in each variant. The LOD reference is told the side: it is never in ``bar`` nor in a call.

A new B2 cell comes from ``e261-b2``; ``e261-b2-medusa1`` is used only for one the cluster never finished: not started there, or
started and cancelled. A cell that FAILED there stays missing until its cause is settled.

Gates: five finite folds everywhere; every offline file's mean/mode equal to the B2 run's (rel 1e-6); every fill, B2's own
ledger included, rescoring to its record (E238's gate: beyond 0.005 the read stops, beyond rel 1e-6 the item is listed); each
ledger exactly the gaps of its rebuilt test fold, with the complete table's values; the two sides of a pair with the same
training rows, test rows and divisor; every hidden value of a Censor variant on the manifest's side of the cut.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # before numpy and e238_panel load; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")
    os.environ.setdefault("PANEL_PROCESSES", "6")

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass, field, replace  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import t as student  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import KEYS, read_fills  # noqa: E402
from scripts.experiments.report_common import WEAK, holm, table_of  # noqa: E402
from scripts.explore import e238_panel as panel  # noqa: E402
from scripts.explore.e236_read import SECONDARY, SEEDS, last_status, tally_call  # noqa: E402
from scripts.explore.e238_panel import CLASSICS, FOLDS, Item  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.e241_read import PRIMARY_RULE, RULES  # noqa: E402
from scripts.explore.e244_read import Result as Split, Study, pair_problems  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.training.data import build_folds, fold_scaled, load_complete_sibling  # noqa: E402
from src.training.imputation_metrics import mean_mode_baselines  # noqa: E402
from src.training.types import DatasetSpec, PreparedDataset  # noqa: E402

TABLES, WIDE = ("letter", "pendigits", "texture", "wall-robot-navigation"), "mimic-wide-donor"  # gas-drift waits (amendment)
PRIMARY = {f"{t}_censor_{p}nan": f"{t}_{p}nan" for t in TABLES for p in (40, 60)}  # Censor variant -> its MCAR partner
MIMIC = {f"{WIDE}_censor_20nan": f"{WIDE}_mcar_20nan"}
QUANTILE = {f"{t}_censorq25_25nan": f"{t}_censorq25ctl_25nan" for t in (*TABLES, WIDE)}
PAIRS = {**PRIMARY, **MIMIC, **QUANTILE}
PROBIT = {f"{t}_censor_60nan": f"{t}_probit_60nan" for t in ("letter", "pendigits")}  # P5
# Every variant read -> the Censor variant whose columns and sides it is read on.
SIDED = {**{c: c for c in PAIRS}, **{other: c for pairs in (PAIRS, PROBIT) for c, other in pairs.items()}}
ITEMS = [Item(v, s, 0) for v in SIDED for s in SEEDS]

VAE = ("miwae", "notmiwae_mean")
SOURCES = {"classics": CLASSICS, "tabpfn": ("tabpfn",), "vae": VAE}  # offline file -> the methods it holds
METHODS = ("b2", *CLASSICS, "tabpfn", *VAE)
RIVALS = ("bar", "tabpfn")  # P2's two opponents
LABEL = {**panel.LABEL, "miwae": "MIWAE", "bar": "`bar`", "lod": "LOD (told the side)"}
SCORES = ("impute_score", "sw_score", "dist_score")
UNITS = {"std": "the complete table's training-row standard deviations", "own": "the variant's own fold-scaler units"}
STEM = "impute/induced/baseline"
RATIO, ALPHA = 0.25, 0.05
NEW, SPARE = "e261-b2", "e261-b2-medusa1"  # B2's new cells; the second only for a cell the first never finished (ticket, 10:25)
TIED = 0.5  # a column whose tie share is above this is left out of the "without ties" reading
EDGE = 1e-6  # scaled units: a fill this close to the observed extreme (an average of equal values) is on it, not beyond
MANIFEST = REPO / "datasets" / "censor_manifest.json"
SIGN = {"better": "below 0", "none": "spans 0", "worse": "above 0"}  # RULES' words for a difference, said of a bias

Tables = Mapping[str, tuple[PreparedDataset, pd.DataFrame]]  # the selftest's: variant -> (variant, complete table)
Manifest = Mapping[str, Any]  # variant -> its entry in censor_manifest.json
Folds = pd.Series  # one value per (seed, fold)


# ---------------------------------------------------------------- where the files are

def arm_of(variant: str) -> str:
    if "_censor" in variant:
        return NEW
    if variant in MIMIC.values():
        return "e247-b2"
    return B2_ARMS[3 if "_probit_" in variant else 2 if table_of(variant) in SECONDARY else 1]


def raw_path(run: Path) -> Path:
    return run / "metrics" / "raw_fold_metrics.csv"


def offline(source: str, item: Item, root: Path) -> tuple[Path, Path]:
    """The source's CSV and fills directory for the item; whether they are complete is ``coverage``'s to say."""
    new, wide = "_censor" in item.variant, item.variant in MIMIC.values()
    if source == "tabpfn" and not (new or wide):
        return panel.record_path("tabpfn", item, root), panel.fills_dir("tabpfn", item, root) or panel.fills_candidates("tabpfn", item, root)[0]
    directory = root / {"tabpfn": "e261-tabpfn/tabpfn" if new else "e247-tabpfn/tabpfn", "vae": "e261-vae",
                        "classics": "e261-classics" if new or wide else "e238-panel/classics"}[source]
    return directory / f"{item.name}.csv", directory / "fills"


def holds(csv: Path, methods: Sequence[str]) -> bool:
    """The CSV has folds 1-5 and every method's ``impute_score``; no score is read."""
    keys = [f"{STEM}/{m}/impute_score" for m in methods]
    return panel._folds_complete(csv, keys[0]) and set(keys) <= set(pd.read_csv(csv, nrows=0).columns)


def sources_of(variant: str) -> list[str]:
    """MIWAE and not-MIWAE were not run as a pair on ``probit_60nan``."""
    return [s for s in SOURCES if s != "vae" or variant not in PROBIT.values()]


@dataclass(frozen=True)
class Task:
    item: Item
    run: Path
    files: Mapping[str, tuple[Path, Path]]  # source -> its CSV and its fills directory
    entry: Mapping[str, Any]  # the manifest's entry of the variant's Censor side
    tables: tuple[PreparedDataset, pd.DataFrame] | None = None  # the selftest's; None: read from the datasets root


def coverage(root: Path, manifest: Manifest, tables: Tables | None = None) -> tuple[str, list[Task]]:
    """Items expected and found per source, counts only, and the tasks: empty while anything is missing."""
    arms = {arm: (finished_runs(root, arm), last_status(root, arm)) for arm in {SPARE, *(arm_of(i.variant) for i in ITEMS)}}
    counts: dict[tuple[str, str], list[bool]] = {}
    missing, tasks = [], []

    def count(source: str, directory: Path | str, item: Item, found: bool) -> None:
        counts.setdefault((source, str(directory)), []).append(found)
        if not found:
            missing.append(f"{source} {item.name}")

    for item in ITEMS:
        arm = arm_of(item.variant)
        cluster = arms[NEW][1].get(item.name, "done" if (root / NEW / item.name).exists() else "start")
        if arm == NEW and cluster == "start" and (root / SPARE / item.name).exists():
            arm = SPARE
        runs, status = arms[arm]
        run = runs.get((item.variant, item.seed), Path("absent"))
        count("B2, its ledgers and nine live baselines", arm, item,
              status.get(item.name, "done") == "done" and panel.b2_complete(run, item) and holds(raw_path(run), CLASSICS))
        files = {source: offline(source, item, root) for source in sources_of(item.variant)}
        for source, (csv, fills) in files.items():
            where = csv.parent.relative_to(root)
            count(f"{source} records", where, item, holds(csv, SOURCES[source]))
            count(f"{source} fills", fills.relative_to(root), item, all((fills / f"{item.name}_fold{k}.csv").exists() for k in FOLDS))
        tasks.append(Task(item, run, files, manifest[SIDED[item.variant]], None if tables is None else tables[item.variant]))
    text = markdown(["source", "directory", "items with five folds (found / expected)"],
                    [[source, f"`{where}`", f"{sum(found)} / {len(found)}"] for (source, where), found in sorted(counts.items())])
    if missing:
        return f"{text}\n\n**Incomplete: {len(missing)} missing.** First of them: {', '.join(missing[:20])}{', …' if len(missing) > 20 else ''}.", []
    return text, tasks


# ---------------------------------------------------------------- one (variant, seed)

@dataclass
class Result:
    split: Split  # the rows and divisors e244's ``pair_problems`` compares
    rows: list[dict[str, object]] = field(default_factory=list)  # one per (method, fold)
    flagged: list[tuple[str, str, float]] = field(default_factory=list)  # method, item, largest drift
    problems: list[str] = field(default_factory=list)
    empty: int = 0  # rows of the table without any observed feature


def item_unit(task: Task) -> Result:
    """Every fold rebuilt as the run built it and checked, every method's biases and scores, and every fill gated."""
    item, columns = task.item, task.entry["columns"]
    censored = item.variant in PAIRS
    if task.tables is not None:
        whole, complete = task.tables
    else:
        sibling = load_complete_sibling(DatasetSpec.from_name(item.variant, None))
        assert sibling is not None and sibling.columns.is_unique
        whole, complete = panel.load(item.variant), sibling
    assert whole.raw_numerical is not None
    sign = pd.Series({c: 1.0 if e["side"] == "left" else -1.0 for c, e in columns.items()})
    names = list(sign.index)
    subsets = {"": names, "_untied": [c for c in names if columns[c]["tie_share"] <= TIED], "_right": [c for c in names if sign[c] < 0]}
    features = whole.frame.drop(columns=[whole.label_column])
    result = Result(Split(item), empty=int(features.isna().all(axis=1).sum()))

    def edge(values: pd.DataFrame) -> pd.Series[float]:
        """Each censored column's most extreme observed value on its cut side."""
        return values[names].min().where(sign > 0, values[names].max())

    hidden = whole.raw_numerical[names].isna()
    if set(features.columns[features.isna().any()]) != set(names):
        result.problems.append(f"{item.name}: the columns with gaps are not the ones the manifest censors")
    elif censored and bool(((complete[names] - edge(whole.raw_numerical)) * sign > 0).where(hidden, False).any(axis=None)):
        result.problems.append(f"{item.name}: a hidden value is not on the manifest's side of the cut")
    if censored and result.empty != task.entry["empty_rows"]:
        result.problems.append(f"{item.name}: the rows without an observed feature are not as many as the manifest's")

    raw = pd.read_csv(raw_path(task.run)).set_index("fold")
    csvs = {source: pd.read_csv(csv).set_index("fold") for source, (csv, _) in task.files.items()}
    for source, frame in csvs.items():
        keys = [f"{STEM}/mean_mode/{metric}" for metric in ("rmse_num_z", "mae_num_z")]
        ours, theirs = (f.reindex(index=list(FOLDS), columns=keys).to_numpy(dtype=float) for f in (raw, frame))
        if not np.isclose(theirs, ours, rtol=1e-6, atol=0.0).all():
            result.problems.append(f"{item.name}: mean/mode of the {source} file is not the B2 run's")
    if result.problems:
        return result

    biases: dict[tuple[str, int], dict[str, float]] = {}
    with tempfile.TemporaryDirectory() as lod:  # LOD's fills, written as an export so the panel scores them like any other
        for k, split in enumerate(build_folds(whole.frame, whole.label_column, len(FOLDS), item.seed), start=1):
            dataset = fold_scaled(whole, split)
            assert dataset.scaler is not None
            scaled = dataset.frame.drop(columns=[dataset.label_column])
            train, test = np.asarray(split.train_indices), np.asarray(split.test_indices)
            spread = complete[names].iloc[train].std(ddof=0)
            numerical = list(whole.numerical_columns)
            mean, scale = (pd.Series(np.asarray(x, dtype=float), index=numerical)[names] for x in (dataset.scaler.mean_, dataset.scaler.scale_))
            cells = panel.read_ledger(task.run, k, "induced")
            column = cells["column"]
            where = np.column_stack([cells["row"], features.columns.get_indexer(pd.Index(column))])
            problem = None
            if not np.array_equal(np.argwhere(scaled.iloc[test].isna().to_numpy()), where[np.lexsort((where[:, 1], where[:, 0]))]):
                problem = "the ledger is not the gaps of the rebuilt test fold"
            elif set(column) != set(names) or not (spread > 0).all():
                problem = "a censored column without a scored cell or without spread in the complete training rows"
            else:
                truth = ((complete[names].iloc[test] - mean) / scale).to_numpy()[where[:, 0], sign.index.get_indexer(pd.Index(column))]
                if not np.isclose(truth, cells["actual"].to_numpy(dtype=float), rtol=1e-6, atol=1e-6).all():  # actual went through float32
                    problem = "a cell's actual is not the complete table's value under this variant's fold scaler"
            if problem is not None:
                result.problems.append(f"{item.name} fold {k}: {problem}")
                continue
            result.split.split[k] = train, test, spread.to_numpy(dtype=float)
            fills = {"b2": cells["imputed"], "mean_mode": column.map(mean_mode_baselines(scaled.iloc[train], numerical, list(whole.categorical_columns))),
                     "lod": column.map(edge(scaled.iloc[train]))}
            cells[KEYS].assign(fold=k, lod=fills["lod"]).to_csv(Path(lod) / f"{item.name}_fold{k}.csv", index=False)
            for source, (_, directory) in task.files.items():
                exported = read_fills(directory / f"{item.name}_fold{k}.csv")
                for method in SOURCES[source]:
                    if method == "mean_mode":
                        continue
                    values, why = panel.aligned(cells, exported, method)
                    if values is None:
                        result.problems.append(f"{item.name} fold {k}: {LABEL[method]}'s fills, {why}")
                    else:
                        fills[method] = pd.Series(values, index=cells.index)
            filled = pd.DataFrame(fills).astype(float)
            means = filled.sub(cells["actual"].astype(float), axis=0).groupby(column.to_numpy()).mean().loc[names]
            aligned = {"own": means.mul(sign, axis=0), "std": means.mul(sign * scale / spread, axis=0)}
            side = column.map(sign)
            beyond = filled.rsub(column.map(edge(scaled)), axis=0).mul(side, axis=0) > EDGE
            measures = {f"{unit}{name}": by.loc[kept].mean() for unit, by in aligned.items() for name, kept in subsets.items()}
            measures |= {f"{unit}_abs": by.abs().mean() for unit, by in aligned.items()} | {"beyond": beyond.mean()}
            biases |= {(m, k): {name: float(by_method[m]) for name, by_method in measures.items()} for m in fills}
        if result.problems:
            return result
        directories = {m: d for source, (_, d) in task.files.items() for m in SOURCES[source] if m != "mean_mode"}
        scored = panel.item_unit(panel.Task(item, task.run, {**directories, "lod": Path(lod)}, whole))
    result.problems += scored.problems
    signs = csvs["vae"].reindex(columns=[f"{STEM}/notmiwae_mean/w/{c}" for c in names]) * sign.to_numpy() if "vae" in csvs else None
    if signs is not None and not np.isfinite(signs.to_numpy(dtype=float)).all():
        result.problems.append(f"{item.name}: a censored column's learnt w is missing or not finite")
    drifts: dict[str, float] = {}
    for row in (r for r in scored.rows if r.method != "shuffled"):
        method, k = row.method, row.fold
        own = next((frame for s, frame in csvs.items() if s != "classics" and method in SOURCES[s]), raw)  # a classic's record is the B2 run's
        key = "impute/induced/impute_score" if method == "b2" else f"{STEM}/{method}/impute_score"
        record = row.rescored if method == "lod" else float(own[key].loc[k])
        verdict, drift = panel.gate(row.rescored, record)
        if verdict == "excluded" or not np.isfinite([row.dist_score, row.sw_score]).all():
            result.problems.append(f"{item.name} fold {k}: {LABEL[method]}'s fills do not rescore to the record, or a score is not finite")
        elif verdict == "flagged":
            drifts[method] = max(drift, drifts.get(method, 0.0))
        result.rows.append({"variant": item.variant, "method": method, "seed": item.seed, "fold": k, "impute_score": record,
                            "sw_score": row.sw_score, "dist_score": row.dist_score, **biases[method, k],
                            # left is +1 and expects w < 0, right is -1 and expects w > 0
                            "w_right": float((signs.loc[k] < 0).mean()) if signs is not None and method == "notmiwae_mean" else np.nan})
    result.flagged = [(method, item.name, drift) for method, drift in drifts.items()]
    return result


def run_tasks(tasks: Sequence[Task], processes: int) -> list[Result]:
    if processes <= 1:
        return [item_unit(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        return list(pool.map(item_unit, tasks, chunksize=1))


# ---------------------------------------------------------------- the rules, on a frame indexed by (variant, method, seed, fold)

def indexed(rows: Sequence[Mapping[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows).set_index(["variant", "method", "seed", "fold"]).sort_index()


def members(frame: pd.DataFrame, variant: str, measure: str) -> dict[int, str]:
    """Seed -> ``bar``'s member: the best five-fold mean of ``measure`` on that run, ties by name."""
    means = {m: value(frame, variant, m, measure).groupby(level="seed").mean() for m in WEAK}
    return {s: min(WEAK, key=lambda m: (float(means[m].loc[s]), m)) for s in SEEDS}


def value(frame: pd.DataFrame, variant: str, method: str, measure: str) -> Folds:
    if method == "bar":
        chosen: Folds = pd.concat([value(frame, variant, m, measure).loc[[s]] for s, m in members(frame, variant, measure).items()])
        return chosen
    folds = pd.Series(frame[measure].loc[(variant, method)])
    assert len(folds) == len(SEEDS) * len(FOLDS) and np.isfinite(folds).all(), (variant, method, measure)
    return folds


def gap(frame: pd.DataFrame, variant: str, a: str, b: str, measure: str) -> Folds:
    return value(frame, variant, a, measure) - value(frame, variant, b, measure)


def shift(frame: pd.DataFrame, a: str, b: str, method: str, measure: str) -> Folds:
    """The method's ``measure`` on variant ``a`` minus on ``b``, paired by (seed, fold)."""
    return value(frame, a, method, measure) - value(frame, b, method, measure)


def judged(folds: Folds) -> list[str]:
    """NB 1/4, NB 2/7 and the old t: better when the folds lie below 0, worse above, none otherwise."""
    table = folds.rename("diff").reset_index()
    return [judge(table) for judge in RULES.values()]


def primary(folds: Folds) -> str:
    return dict(zip(RULES, judged(folds)))[PRIMARY_RULE]


def p_value(folds: Folds) -> float:
    """Two-sided p of the Nadeau-Bengio statistic at 1/4, n - 1 degrees of freedom."""
    mean, sd, n = float(folds.mean()), float(folds.std(ddof=1)), len(folds)
    if sd == 0:
        return float(mean == 0)
    return float(2 * student.sf(abs(mean) / (sd * np.sqrt(1 / n + RATIO)), n - 1))


def holm_verdicts(diffs: Mapping[str, Folds]) -> dict[str, tuple[float, float, str]]:
    """Opponent -> p, Holm's p over the opponents given, and better / none / worse for B2 on it."""
    raw = {name: p_value(folds) for name, folds in diffs.items()}
    adjusted = holm(raw)
    return {name: (raw[name], adjusted[name], "none" if adjusted[name] >= ALPHA else "better" if folds.mean() < 0 else "worse")
            for name, folds in diffs.items()}


def tallied(verdicts: Sequence[str]) -> tuple[int, int, int]:
    return verdicts.count("better"), verdicts.count("none"), verdicts.count("worse")


def _count(tally: tuple[int, int, int]) -> str:
    return " / ".join(map(str, tally))


def sign_interval(folds: Folds) -> tuple[float, float, float]:
    """P1's: Bonferroni over the Censor variants."""
    return nadeau_bengio_interval(folds, RATIO, 1 - ALPHA / len(PAIRS))


def sign_call(biases: Sequence[Folds]) -> str:
    intervals = [sign_interval(folds) for folds in biases]
    if any(high < 0 for _, _, high in intervals):
        return "refuted"
    return "supported" if all(mean > 0 for mean, _, _ in intervals) else "mixed"


def added_bias(frame: pd.DataFrame, variant: str, unit: str) -> Folds:
    """P3: (not-MIWAE - MIWAE) on the mean over columns of |bias|, on Censor minus on MCAR."""
    on, off = (gap(frame, v, "notmiwae_mean", "miwae", f"{unit}_abs") for v in (variant, PAIRS[variant]))
    return on - off


def vae_scores(frame: pd.DataFrame, variant: str) -> list[float]:
    """MIWAE and not-MIWAE on Censor, then on MCAR: P3's filter wants all four under 1.0."""
    return [float(value(frame, v, m, "impute_score").mean()) for v in (variant, PAIRS[variant]) for m in VAE]


def mechanism_call(verdicts: Sequence[str]) -> str:
    """P2's tally over the variants that pass; no call on fewer than 4."""
    better, _, worse = tallied(verdicts)
    return "no call" if len(verdicts) < 4 else tally_call(better, worse, len(verdicts))


# ---------------------------------------------------------------- Markdown

def _interval(folds: Folds, interval: Callable[[Folds], tuple[float, float, float]] = nadeau_bengio_interval) -> str:
    return "{:+.4f} [{:+.4f}, {:+.4f}]".format(*interval(folds))


def _pm(folds: Folds) -> str:
    mean, low, _ = nadeau_bengio_interval(folds)
    return f"{mean:+.3f} ± {mean - low:.3f}"


def score_table(frame: pd.DataFrame, variants: Sequence[str], measure: str) -> tuple[str, dict[str, tuple[int, int, int]]]:
    """B2 against both rivals per variant, and per rival the variants better / none / worse on the Holm-adjusted p."""
    rows, verdicts = [], {rival: list[str]() for rival in RIVALS}
    for variant in variants:
        diffs = {rival: gap(frame, variant, "b2", rival, measure) for rival in RIVALS}
        ours = float(value(frame, variant, "b2", measure).mean())
        for rival, (p, adjusted, said) in holm_verdicts(diffs).items():
            theirs = float(value(frame, variant, rival, measure).mean())
            chosen = f" ({', '.join(members(frame, variant, measure).values())})" if rival == "bar" else ""
            verdicts[rival].append(said)
            rows.append([variant, LABEL[rival] + chosen, f"{ours:.4f}", f"{theirs:.4f}", f"{ours / theirs - 1:+.1%}", _interval(diffs[rival]),
                         f"{p:.3g}", f"{adjusted:.3g}", said, *judged(diffs[rival])])
    return (markdown(["variant", "opponent (`bar`'s member on seeds 7001, 7002, 7003)", "B2", "opponent", "gap", "B2 − opponent [NB 1/4]", "p", "Holm p",
                      "**on Holm p**", *(f"unadjusted {rule}" for rule in RULES)], rows), {rival: tallied(said) for rival, said in verdicts.items()})


def method_table(variants: Sequence[str], methods: Sequence[str], cell: Callable[[str, str], str]) -> str:
    return markdown(["method", *variants], [[LABEL[m], *(cell(v, m) for v in variants)] for m in methods])


def shift_table(frame: pd.DataFrame, unit: str) -> str:
    """P4: each method's shift and its rank by size on each pair, and the mean rank over the primary pairs."""
    means = pd.DataFrame({c: {m: float(shift(frame, c, p, m, unit).mean()) for m in METHODS} for c, p in PAIRS.items()})
    ranks = means.abs().rank(method="min")
    order = ranks[list(PRIMARY)].mean(axis=1).sort_values(kind="stable")
    return markdown(["method", *PAIRS, "mean rank, 8 primary"],
                    [[LABEL[m], *(f"{means.loc[m, c]:+.3f} ({ranks.loc[m, c]:.0f})" for c in PAIRS), f"{order[m]:.1f}"] for m in order.index])


def report(frame: pd.DataFrame, manifest: Manifest, empty: Mapping[str, int]) -> str:
    tables = {(measure, group): score_table(frame, list(variants), measure) for measure in SCORES
              for group, variants in (("primary", PRIMARY), ("apart", {**MIMIC, **QUANTILE}))}
    bias = {(unit, c): value(frame, c, "b2", unit) for unit in (*UNITS, *(f"{u}_untied" for u in UNITS)) for c in PAIRS}
    scores = {c: vae_scores(frame, c) for c in PAIRS}
    passing = [c for c in PRIMARY if max(scores[c]) < 1.0]
    added = [primary(added_bias(frame, c, "std")) for c in passing]
    tied = {c: [name for name, e in manifest[c]["columns"].items() if e["tie_share"] > TIED] for c in PAIRS}
    counts = {name: tables["impute_score", "primary"][1][name] for name in RIVALS}
    better, _, worse = tallied(added)
    out = [
        "## 1. Calls",
        f"- **P1, sign (low severity): {sign_call([bias['std', c] for c in PAIRS]).upper()}.** B2's mean aligned bias is above 0 on "
        f"{sum(bias['std', c].mean() > 0 for c in PAIRS)} of {len(PAIRS)} Censor variants, and its interval at 1 − 0.05/{len(PAIRS)} lies below 0 on "
        f"{sum(sign_interval(bias['std', c])[2] < 0 for c in PAIRS)}. Supported if above 0 in all; refuted if any interval lies below 0; mixed otherwise. "
        f"Without the columns of tie share over 0.5, no call: {sign_call([bias['std_untied', c] for c in PAIRS])}.\n"
        + "\n".join(f"- **P2, B2 against {LABEL[name]} on `impute_score`: {tally_call(n[0], n[2], len(PRIMARY)).upper()}, variants better / none / "
                    f"worse {_count(n)} of {len(PRIMARY)}.**" for name, n in counts.items())
        + "\n- P2's rule: supported if better on at least 4 and worse on at most 1; refuted if worse on more than it is better; mixed otherwise. "
        "Better or worse is a p under 0.05, two-sided from the Nadeau–Bengio statistic at 1/4 (14 degrees of freedom), Holm-adjusted over the two "
        f"opponents within the variant.\n- **P3, does modelling the mechanism shrink the bias it adds: {mechanism_call(added).upper()}, variants better / "
        f"none / worse {_count(tallied(added))} of the {len(passing)} primary variants that pass the filter.** No call if fewer than 4 pass; supported if better "
        "on at least half of them and worse on at most 1; refuted if worse on more than better; mixed otherwise."
        + (f" With a fixed 4 in place of half: {tally_call(better, worse, len(PRIMARY))}." if len(passing) >= 4 else ""),
        "Every interval is Nadeau–Bengio's over the 15 (seed, fold) pairs, 95% at 1/4 unless said otherwise. NB 2/7 and the old t (plain interval, every seed "
        "agreeing) stand beside and carry no call. The LOD reference fills each gap with the column's most extreme observed value of the training fold on "
        "the censored side; it is told the side, so it is no opponent.",
        "## 2. The variants",
        "Rows without any observed feature are scored like every other row. Tied: the columns where over half of the hidden cells equal the most extreme "
        "observed value, so that a draw and not the mechanism chose them.",
        markdown(["Censor variant", "partner", "censored left / right", "tied", "left complete", "rows without an observed feature", "same, partner"],
                 [[c, p, " / ".join(str([e["side"] for e in manifest[c]["columns"].values()].count(s)) for s in ("left", "right")), ", ".join(tied[c]) or "—",
                   ", ".join(manifest[c]["excluded"]) or "—", str(empty[c]), str(empty[p])] for c, p in PAIRS.items()]),
        "## 3. P1: B2's aligned bias",
        "Above 0: the fills were pulled toward the observed side. Below 0: they overshoot the hidden values. Unit: " + UNITS["std"]
        + ", beside it " + UNITS["own"] + ". The readings are the 95% ones.",
        markdown(["variant", f"mean [1 − 0.05/{len(PAIRS)}]", *(f"95%, {rule}" for rule in RULES), "own scaler [95%]", f"without tied columns [1 − 0.05/{len(PAIRS)}]",
                  "same, own scaler [95%]"],
                 [[c, _interval(bias["std", c], sign_interval), *(SIGN[x] for x in judged(bias["std", c])), _interval(bias["own", c]),
                   _interval(bias["std_untied", c], sign_interval), _interval(bias["own_untied", c])] for c in PAIRS]),
    ]
    for unit, said in UNITS.items():
        out += [f"### Every method, no call, in {said}", "Mean ± half of the 95% interval; above 0, pulled toward the observed side.",
                method_table(list(PAIRS), (*METHODS, "lod"), lambda v, m: _pm(value(frame, v, m, unit)))]
        with_ties = [c for c in PAIRS if tied[c]]
        if with_ties:
            out += ["Without the tied columns, on the variants that have one:",
                    method_table(with_ties, (*METHODS, "lod"), lambda v, m: _pm(value(frame, v, m, f"{unit}_untied")))]
    out += ["### Fills beyond the cut", "Share of all fills past the column's most extreme observed value in the whole variant, on the cut side, where almost every hidden "
            "value lies (a tied one lies on it). Mean over the folds; 0% for a method that never leaves the observed range.",
            method_table(list(PAIRS), (*METHODS, "lod"), lambda v, m: f"{value(frame, v, m, 'beyond').mean():.1%}")]
    out += ["## 4. P2: B2 against `bar` and TabPFN v2", "Lower is better on the three scores; gap = (B2 − opponent) / opponent of the means, and B2 − opponent, below 0 "
            "with B2 ahead. `bar` is the best of mean/mode, kNN-5, kNN-10, HGB and LightGBM per run, on the five-fold mean of the score shown."]
    for measure in SCORES:
        table, counted = tables[measure, "primary"]
        role = "the registered call (section 1)" if measure == "impute_score" else "co-primary, beside the call"
        out += [f"### `{measure}`, the 8 primary variants: {role}", table, "\n".join(
            f"- Against {LABEL[r]}: better / none / worse {_count(n)}; the rule reads {tally_call(n[0], n[2], len(PRIMARY))}." for r, n in counted.items())]
    for measure in SCORES:
        table, counted = tables[measure, "apart"]
        out += [f"### `{measure}`, apart and outside the call: MIMIC at its partner's counts, and the paper's rule at q = 0.25", table,
                "Better / none / worse: " + ", ".join(f"{_count(n)} against {LABEL[r]}" for r, n in counted.items()) + "."]
    out += ["### The mechanism's effect", "(B2 − opponent) on the Censor variant minus the same on its MCAR partner, paired by fold, no call. Below 0 (better): B2 "
            "stands better against the opponent under Censor than under MCAR. Above 0 (worse): it loses ground. `bar` is chosen in each variant apart.",
            *(f"`{measure}`\n\n" + markdown(["variant", *(LABEL[r] for r in RIVALS)], [[c, *(
                f"{_interval(d)} {' / '.join(judged(d))}" for d in (gap(frame, c, "b2", r, measure) - gap(frame, p, "b2", r, measure) for r in RIVALS))]
                for c, p in PAIRS.items()]) for measure in SCORES), f"Readings in the order {', '.join(RULES)}."]
    out += ["## 5. P3: does modelling the mechanism shrink the bias it adds?",
            "(not-MIWAE − MIWAE) on the mean over the censored columns of |bias|, on Censor minus on MCAR. Below 0 (better): the mechanism adds less bias to "
            "not-MIWAE than to MIWAE. The filter wants the mean `impute_score` of both under 1.0 on both sides. w sign: the share of censored columns whose learnt "
            "w has the right sign (negative on the left, positive on the right), mean over the folds; 50% is chance.",
            markdown(["variant", "in the call", "`impute_score` on Censor: MIWAE, not-MIWAE", "on MCAR: MIWAE, not-MIWAE", "difference of differences [NB 1/4]", *RULES,
                      "own scaler", "w sign"],
                     [[c, "yes" if c in passing else "filtered out" if c in PRIMARY else "apart" + ("" if max(scores[c]) < 1.0 else ", would be filtered out"),
                       "{:.4f}, {:.4f}".format(*scores[c][:2]), "{:.4f}, {:.4f}".format(*scores[c][2:]), _interval(added_bias(frame, c, "std")),
                       *judged(added_bias(frame, c, "std")), _interval(added_bias(frame, c, "own")), f"{value(frame, c, 'notmiwae_mean', 'w_right').mean():.0%}"] for c in PAIRS]),
            "## 6. P4, descriptive: who moves least",
            "Aligned bias on Censor minus on its MCAR partner, the partner read on the same columns and sides; above 0, the mechanism pulls the fills toward the "
            "observed side. In brackets the rank by the size of the mean shift, 1 moves least; methods ordered by their mean rank over the 8 primary pairs."]
    out += [part for unit, said in UNITS.items() for part in (f"In {said}:", shift_table(frame, unit))]
    out += ["## 7. P5, descriptive: Censor against `probit_60nan` on the right-censored columns",
            "The aligned bias's shift from the MCAR partner over the right-censored columns only; `probit` also hides mostly high values. Above 0: pulled below the "
            "truth, toward the observed side. Censor − probit above 0: the deterministic cut adds more bias than `probit` does. MIWAE and not-MIWAE were not run as "
            "a pair on `probit_60nan`."]
    for unit, said in UNITS.items():
        rows = [[LABEL[m], *(_pm(folds) for c, other in PROBIT.items() for folds in (
            shift(frame, c, PAIRS[c], m, f"{unit}_right"), shift(frame, other, PAIRS[c], m, f"{unit}_right"), shift(frame, c, other, m, f"{unit}_right")))]
            for m in METHODS if m not in VAE]
        out += [f"In {said}:", markdown(["method", *(f"{table_of(c)}: {x}" for c in PROBIT for x in ("Censor", "probit", "Censor − probit"))], rows)]
    out += ["## 8. P6, descriptive: B2 against the LOD reference", "B2 − LOD, below 0 with B2 ahead; lower is better on the three scores."]
    out += [part for measure in SCORES for part in (f"`{measure}`", markdown(["variant", "B2", "LOD", "B2 − LOD [NB 1/4]", *RULES], [
        [c, f"{value(frame, c, 'b2', measure).mean():.4f}", f"{value(frame, c, 'lod', measure).mean():.4f}", _interval(gap(frame, c, "b2", "lod", measure)),
         *judged(gap(frame, c, "b2", "lod", measure))] for c in PAIRS]))]
    return "\n\n".join(out)


# ---------------------------------------------------------------- the read

def read(root: Path, manifest: Manifest, header: str, processes: int, tables: Tables | None = None) -> tuple[str, int]:
    """The report and its exit code: 3 while coverage is incomplete, 1 when a gate fails (no score either way), 0 read."""
    text, tasks = coverage(root, manifest, tables)
    if not tasks:
        return f"{header}\n\n## Coverage: NOT READ\n\n{text}\n", 3
    return assemble(run_tasks(tasks, processes), manifest, f"## Coverage and gates\n\n{text}", header)


def assemble(results: Sequence[Result], manifest: Manifest, coverage_text: str, header: str) -> tuple[str, int]:
    pairs = (*PAIRS.items(), *((other, PAIRS[c]) for c, other in PROBIT.items()))
    problems = [p for r in results for p in r.problems] or pair_problems(Study("", pairs, 0, ()), [r.split for r in results])
    if problems:
        return f"{header}\n\n## NOT READ: {len(problems)} failed gates\n\n" + "\n".join(f"- {p}" for p in problems) + "\n", 1
    flagged = [[LABEL[m], name, f"{drift:.2e}"] for r in results for m, name, drift in r.flagged]
    empty = {r.split.item.variant: r.empty for r in results}
    return "\n\n".join([
        header, "Seeds and tables were read before (E236, E237, E240, E247), a declared deviation from ADR 0026; the gaps are new.", coverage_text,
        "Every gate passed: finite folds; mean/mode of every offline file equal to the B2 run's; the same rows and divisor on both sides of each pair; every fill "
        "rescoring to its record within 0.005." + (" Beyond rel 1e-6, so read but listed:" if flagged else " None is beyond rel 1e-6."),
        *([markdown(["method", "item", "largest fold drift of `impute_score`"], flagged)] if flagged else []),
        report(indexed([row for r in results for row in r.rows]), manifest, empty)]) + "\n", 0


# ---------------------------------------------------------------- selftest: hand-made frames, then fabricated tables, runs, records and fills

WAVE = 0.01 * np.array([-1.0, 1.0, -1.0, 1.0, 0.0])  # one seed's five folds, the same on every seed
FACTOR = {"a": 1.0, "b": 1.5, "c": 0.5, "d": 1.0}  # how much of a fabricated bias each column takes; their mean is 1
FAKE_SIDE = {"a": "left", "b": "right", "c": "left", "d": "right"}
FAKE_W = {"a": -1.0, "b": 1.0, "c": 1.0, "d": 1.0}  # c's sign is wrong; d's too on fold 5
TIED_IN = ("letter_censor_60nan", f"{WIDE}_censor_20nan")  # c's tie share is over 0.5 here


def _folds(values: float | Sequence[float]) -> Folds:
    return pd.Series(np.tile(WAVE, 3) + values, index=pd.MultiIndex.from_product([SEEDS, FOLDS], names=["seed", "fold"]))


def _off(p: float, ratio: float = 0.25) -> float:
    """How far from 0 the mean of WAVE's folds must be for a two-sided p at this ratio."""
    return float(student.isf(p / 2, 14) * np.tile(WAVE, 3).std(ddof=1) * np.sqrt(1 / 15 + ratio))


def _flat() -> pd.DataFrame:
    """Every variant and method at plain values: B2 0.5 and level with TabPFN v2, HGB the bar at 0.5, the LOD far ahead of all."""
    level = dict.fromkeys((*METHODS, "lod"), 0.9) | {"b2": 0.5, "tabpfn": 0.5, "hgb": 0.5, "lod": 0.01, "ice": 0.1}
    index = pd.MultiIndex.from_product([list(SIDED), list(level), SEEDS, FOLDS], names=["variant", "method", "seed", "fold"])
    frame = pd.DataFrame({name: index.get_level_values("method").map(level) for name in SCORES}, index=index)
    noise = np.tile(WAVE, len(index) // 5)
    biases = {f"{unit}{name}": 0.2 + noise for unit in UNITS for name in ("", "_untied", "_right", "_abs")}
    return frame.assign(**biases, beyond=0.25, w_right=0.75).sort_index()


def _set(frame: pd.DataFrame, variant: str, method: str, measure: str, values: float | Folds) -> None:
    frame.loc[(variant, method), measure] = values if isinstance(values, float) else values.to_numpy()


def _shape_checks() -> None:
    """The real study's grid, without a file."""
    manifest = json.loads(MANIFEST.read_text())["variants"]
    new = {v for v in SIDED if "_censor" in v}
    assert new == {v for v in manifest if table_of(v) in {table_of(n) for n in new}} and len(new) == 19  # E264 added its tables to the manifest
    assert (len(PRIMARY), len(MIMIC), len(QUANTILE), len(PAIRS), len(SIDED)) == (8, 1, 5, 14, 30)
    assert not any("gas-drift" in v for v in SIDED) and all(SIDED[p] == c for c, p in PAIRS.items())
    assert len([i for i in ITEMS if i.variant in new]) == 57 and len([i for i in ITEMS if "vae" in sources_of(i.variant)]) == 84
    root = Path("/r")
    assert len([i for i in ITEMS if offline("classics", i, root)[1] == root / "e261-classics" / "fills"]) == 60
    assert {v: arm_of(v) for v in SIDED if v not in new} == {
        **{f"{t}_{p}nan": arm for t, arm in zip(TABLES, ("e236-b2-b2", "e236-b2-b2", "e237-b1-b2", "e237-b1-b2")) for p in (40, 60)},
        f"{WIDE}_mcar_20nan": "e247-b2", "letter_probit_60nan": "e237-b3-b2", "pendigits_probit_60nan": "e237-b3-b2"}
    assert offline("tabpfn", Item("texture_censor_40nan", 7002, 0), root) == (root / "e261-tabpfn/tabpfn/texture_censor_40nan_s7002.csv", root / "e261-tabpfn/tabpfn/fills")
    assert offline("tabpfn", Item(f"{WIDE}_mcar_20nan", 7001, 0), root)[1] == root / "e247-tabpfn/tabpfn/fills"
    assert offline("vae", Item("letter_60nan", 7001, 0), root)[0] == root / "e261-vae/letter_60nan_s7001.csv"


def _rule_checks() -> None:
    # P1: the mean's sign on all 14, and an interval at 1 - 0.05/14 (0.00357) below 0.
    up = [_folds(1e-4)] * 13
    for last, said in ((1e-4, "supported"), (-1e-4, "mixed"), (-_off(0.02), "mixed"), (-_off(0.0037), "mixed"), (-_off(0.0034), "refuted")):
        assert sign_call([*up, _folds(last)]) == said, (last, said)
    # P2: p at 1/4 with 14 df, Holm over the two opponents, the direction from the mean.
    assert np.isclose(p_value(_folds(-_off(0.03))), 0.03) and np.isclose(p_value(_folds(_off(0.03))), 0.03)
    assert p_value(0 * _folds(0.0)) == 1.0 and p_value(0 * _folds(0.0) - 1.0) == 0.0
    for (bar, tabpfn), calls in {(0.03, 0.5): ("none", "none"), (0.03, 0.04): ("none", "none"), (0.03, 0.001): ("better", "better"), (0.02, 0.02): ("better", "better"),
                                (0.02, 0.06): ("better", "none"), (0.024, 0.9): ("better", "none"), (0.026, 0.9): ("none", "none")}.items():
        for side, word in ((-1, "better"), (1, "worse")):
            got = holm_verdicts({"bar": _folds(side * _off(bar)), "tabpfn": _folds(side * _off(tabpfn))})
            assert tuple(v[2] for v in got.values()) == tuple(x.replace("better", word) for x in calls), (bar, tabpfn, got)
    assert judged(_folds(-_off(0.03))) == ["better", "better", "better"] and judged(_folds(-_off(0.05, 0.27))) == ["better", "none", "better"]
    assert judged(_folds(_off(0.05, 0.1))) == ["none", "none", "worse"]
    # P3: P2's tally over the variants that pass, none on fewer than 4.
    cases = {(3, 0, 0): "no call", (0, 0, 3): "no call", (2, 2, 0): "supported", (4, 0, 0): "supported", (3, 0, 1): "supported", (1, 3, 0): "mixed", (3, 0, 2): "mixed",
             (1, 1, 2): "refuted", (4, 3, 1): "supported", (3, 5, 0): "mixed", (4, 2, 2): "mixed"}
    assert {c: mechanism_call(["better"] * c[0] + ["none"] * c[1] + ["worse"] * c[2]) for c in cases} == cases


def _frame_checks(manifest: Manifest) -> None:
    frame, empty = _flat(), dict.fromkeys(SIDED, 0)
    first, *_ = names = list(PRIMARY)
    # bar: chosen per run, per score and per variant, among its five members only (ICE and the LOD are far ahead of them).
    for seed, best in zip(SEEDS, ("knn5", "lgbm", "hgb")):
        for k in FOLDS:
            frame.loc[(first, best, seed, k), "impute_score"] = 0.4 if k > 1 else 0.6  # the mean decides, not a fold
    _set(frame, first, "knn10", "sw_score", 0.3)
    assert members(frame, first, "impute_score") == dict(zip(SEEDS, ("knn5", "lgbm", "hgb"))), members(frame, first, "impute_score")
    assert set(members(frame, first, "sw_score").values()) == {"knn10"} and set(members(frame, first, "dist_score").values()) == {"hgb"}
    assert set(members(frame, PRIMARY[first], "impute_score").values()) == {"hgb"}
    assert value(frame, first, "bar", "impute_score").tolist() == [0.6, 0.4, 0.4, 0.4, 0.4] * 3 and set(value(frame, first, "bar", "sw_score")) == {0.3}
    # Holm on the page: unadjusted better at 1/4, none on the adjusted p.
    frame = _flat()
    _set(frame, first, "hgb", "impute_score", 0.5 - _folds(-_off(0.03)))
    line = next(x for x in score_table(frame, [first], "impute_score")[0].splitlines() if "`bar`" in x and first in x)
    assert "| 0.03 | 0.06 | none | better | better | better |" in line, line

    def page(against: Mapping[str, tuple[int, int]], added: Sequence[float], bias: float = 0.1, on: str = list(PAIRS)[-1]) -> str:
        """The report with B2 better, then worse, on that many primary variants per opponent, not-MIWAE's extra |bias| on each
        primary variant, and B2's aligned bias on one Censor variant."""
        frame = _flat()
        for method, (better, worse) in against.items():
            for i, variant in enumerate(names):
                _set(frame, variant, method, "impute_score", 0.5 + (0.2 if i < better else -0.2 if i >= 8 - worse else 0.0) + _folds(0.0))
        for variant, by in zip(names, added):
            _set(frame, variant, "notmiwae_mean", "std_abs", _folds(0.2 + by) + _folds(0.0))
        _set(frame, on, "b2", "std", _folds(bias))
        for i, (method, partner) in enumerate((m, p) for m in VAE for p in (False, True)):  # each of the filter's four scores at its limit
            if len(added) > i + 4:
                _set(frame, PRIMARY[names[7 - i]] if partner else names[7 - i], method, "impute_score", 1.0)
        return report(frame, manifest, empty)

    text = page({"hgb": (4, 1), "tabpfn": (3, 0)}, [-0.1, -0.1, 0.0, 0.0, -0.1, -0.1, -0.1, -0.1])
    for needle in ("P1, sign (low severity): SUPPORTED.** B2's mean aligned bias is above 0 on 14 of 14", "against `bar` on `impute_score`: SUPPORTED, variants better / none / worse 4 / 3 / 1 of 8",
                   "against TabPFN v2 on `impute_score`: MIXED, variants better / none / worse 3 / 5 / 0 of 8",
                   "adds: SUPPORTED, variants better / none / worse 2 / 2 / 0 of the 4 primary variants that pass", "With a fixed 4 in place of half: mixed."):
        assert needle in text, (needle, text[:3000])
    assert text.count("| filtered out |") == 4 and text.count("| yes |") == 4
    text = page({"hgb": (4, 2), "tabpfn": (1, 2)}, [0.1, 0.1, -0.1, 0.0], bias=-0.1)
    for needle in ("P1, sign (low severity): REFUTED.** B2's mean aligned bias is above 0 on 13 of 14", "against `bar` on `impute_score`: MIXED, variants better / none / worse 4 / 2 / 2 of 8",
                   "against TabPFN v2 on `impute_score`: REFUTED, variants better / none / worse 1 / 5 / 2 of 8",
                   "adds: REFUTED, variants better / none / worse 1 / 5 / 2 of the 8 primary variants that pass"):
        assert needle in text, (needle, text[:3000])
    for on in (first, *MIMIC):  # P1's call takes in every group of variants (the last page's was a q = 0.25 one)
        assert "P1, sign (low severity): REFUTED.** B2's mean aligned bias is above 0 on 13 of 14" in page({}, [], bias=-0.1, on=on), on
    # Each score's table and tally are its own.
    frame = _flat()
    for measure, ahead in zip(SCORES, (6, 5, 3)):
        for variant in names[:ahead]:
            _set(frame, variant, "tabpfn", measure, 0.7 + _folds(0.0))
        _set(frame, list(PAIRS)[-1], "tabpfn", measure, 0.6 + ahead / 100)
    text = report(frame, manifest, empty)
    for measure, ahead, said in zip(SCORES, (6, 5, 3), ("supported", "supported", "mixed")):
        shown = _section(text, f"### `{measure}`, the 8 primary variants", "###")
        assert shown.count("| 0.7000 |") == ahead and f"Against TabPFN v2: better / none / worse {ahead} / {8 - ahead} / 0; the rule reads {said}." in shown, shown
        assert f"| 0.5000 | {0.6 + ahead / 100:.4f} |" in _section(text, f"### `{measure}`, apart", "###"), (measure, text)
    # P4: ranked by the size of the shift, over the 8 primary pairs only; the LOD, which does not move here, is not ranked.
    frame = _flat()
    for j, method in enumerate(METHODS):
        for c in PAIRS:
            size = len(METHODS) - j if c in PRIMARY else j + 1  # on the pairs apart the order is the reverse
            for unit, by in (("std", 0.01), ("own", 0.02)):
                _set(frame, c, method, unit, value(frame, PAIRS[c], method, unit) + (-1) ** j * by * size)
    text = report(frame, manifest, empty)
    for unit, by in (("std", 0.01), ("own", 0.02)):
        shown = _section(text, "## 6.", "## 7.").split(f"In {UNITS[unit]}:")[1].split("In ")[0]
        lines = [line for line in shown.splitlines() if line.startswith("| ")][1:]
        assert [line.split(" | ")[0] for line in lines if "---" not in line] == [f"| {LABEL[m]}" for m in reversed(METHODS)], shown
        for j, method in enumerate(METHODS):
            row, n = _line(shown, LABEL[method]).split(" | "), len(METHODS)
            assert row[1] == f"{(-1) ** j * by * (n - j):+.3f} ({n - j})" and row[-2].endswith(f"({j + 1})") and row[-1] == f"{n - j:.1f} |", row
    # The mechanism's effect: B2 ahead of TabPFN v2 by 0.2 on both sides is no effect; on Censor alone it is.
    frame = _flat()
    for variant in (first, PRIMARY[first], names[1]):
        _set(frame, variant, "tabpfn", "dist_score", 0.7 + _folds(0.0))
    effect = _section(report(frame, manifest, empty), "### The mechanism's effect", "## 5.").split("`dist_score`")[1]
    assert _line(effect, first).endswith("| +0.0000 [+0.0000, +0.0000] none / none / none |") and _line(effect, names[1]).endswith("better / better / better |"), effect
    # P3's contrast is the bias the mechanism adds: a bias not-MIWAE lacks on both sides alike is none.
    for variant in (first, PRIMARY[first]):
        _set(frame, variant, "notmiwae_mean", "std_abs", _folds(0.1))
    assert np.allclose(added_bias(frame, first, "std"), 0) and np.allclose(vae_scores(frame, first), 0.9)


def _section(text: str, start: str, end: str) -> str:
    return text.split(start)[1].split(end)[0]


def _line(text: str, label: str) -> str:
    return next(x for x in text.splitlines() if x.startswith(f"| {label} |"))


def _fake_tables() -> tuple[dict[str, tuple[PreparedDataset, pd.DataFrame]], dict[str, Any]]:
    """Four censored columns on different scales, c with ties; two tables add a column never touched, MIMIC a category too."""
    tables: dict[str, tuple[PreparedDataset, pd.DataFrame]] = {}
    manifest: dict[str, Any] = {}
    n = 200
    for i, (variant, censor) in enumerate(SIDED.items()):
        table = table_of(variant)
        rng = np.random.default_rng([*TABLES, WIDE].index(table))
        z = rng.normal(size=(n, 5))
        complete = pd.DataFrame({"a": 1000 + 100 * z[:, 0], "b": 0.01 * z[:, 1], "c": np.round(2 * z[:, 2]), "d": 5 + z[:, 3]})
        numerical = [*complete, "e"] if table in ("texture", WIDE) else [*complete]
        if "e" in numerical:
            complete.insert(1, "e", z[:, 4])
            numerical = [*complete]
        if table == WIDE:
            complete.insert(0, "g", np.where(z[:, 4] > 0, "p", "q"))
        count = round(n * int(variant.rsplit("_", 1)[1][:2]) / 100)
        frame, draw = complete.copy(), np.random.default_rng(100 + i)
        for c, side in FAKE_SIDE.items():
            extreme = complete[c].to_numpy() * (1 if side == "left" else -1) if variant in PAIRS else np.zeros(n)
            frame[c] = complete[c].mask(np.isin(np.arange(n), np.lexsort((draw.permutation(n), extreme))[:count]))
        if variant in PAIRS:
            manifest[variant] = {"columns": {c: {"side": s, "tie_share": 0.6 if c == "c" and variant in TIED_IN else 0.5} for c, s in FAKE_SIDE.items()},
                                 "excluded": {"e": "x"} if "e" in numerical and variant in QUANTILE else {},
                                 "empty_rows": int((frame.isna().sum(axis=1) == 4).sum()) if len(complete.columns) == 4 else 0}
        labels = pd.Series(np.arange(n) % 2, name="class")
        tables[variant] = panel._prepared(frame.join(labels), numerical, ["g"] if table == WIDE else []), complete.join(labels)
    return tables, manifest


def _delta(method: str, variant: str, seed: int, fold: int) -> float:
    """The aligned bias of a fabricated fill, in the complete table's units: more on Censor, more still on probit, and TabPFN v2
    perfect on Censor, so that a fill on the cut is told from one beyond it."""
    size = 0.1 + 0.05 * METHODS.index(method)
    if variant in PAIRS:
        return 0.0 if method == "tabpfn" else size + WAVE[fold - 1] + (seed - 7002) * 1e-3
    return -0.03 if variant in PAIRS.values() else 2 * size


def _fabricate(root: Path, tables: Tables) -> dict[tuple[str, str, int, int], dict[str, float]]:
    """Every file of the study, and each measure worked out here from raw units, by (variant, method, seed, fold)."""
    expected: dict[tuple[str, str, int, int], dict[str, float]] = {}
    sign, factor = np.array([1.0 if side == "left" else -1.0 for side in FAKE_SIDE.values()]), np.array([FACTOR[c] for c in FAKE_SIDE])
    for item in ITEMS:
        variant, seed = item.variant, item.seed
        prepared, complete = tables[variant]
        run = root / arm_of(variant) / item.name / "results" / variant / "20261223_000000"
        (run / "metrics").mkdir(parents=True)
        (run / "imputation").mkdir()
        (run / "metrics" / "cv_summary.json").write_text("{}")
        raw: list[dict[str, float]] = []
        naive_rows = []
        records: dict[str, list[dict[str, object]]] = {source: [] for source in sources_of(variant)}
        table, whole = prepared.frame[list(FAKE_SIDE)].to_numpy(), complete[list(FAKE_SIDE)].to_numpy()
        edge = np.where(sign > 0, np.nanmin(table, axis=0), np.nanmax(table, axis=0))
        for k, split in enumerate(build_folds(prepared.frame, "class", 5, seed), start=1):
            train, test = np.asarray(split.train_indices), np.asarray(split.test_indices)
            mean, sd, unit = np.nanmean(table[train], axis=0), np.nanstd(table[train], axis=0), np.std(whole[train], axis=0)
            rows, cols = np.nonzero(np.isnan(table[test]))
            truth = whole[test][rows, cols]
            actual = ((truth - mean[cols]) / sd[cols]).astype(np.float32).astype(float)
            cells = pd.DataFrame({"row": rows, "column": np.array(list(FAKE_SIDE))[cols], "kind": "numerical", "actual": actual})
            filled = {m: truth + _delta(m, variant, seed, k) * (sign * factor * unit)[cols] for m in METHODS if m != "mean_mode" and (m not in VAE or "vae" in records)}
            filled["mean_mode"] = mean[cols]
            filled["lod"] = np.where(sign > 0, np.nanmin(table[train], axis=0), np.nanmax(table[train], axis=0))[cols]
            scaled = {m: (x - mean[cols]) / sd[cols] for m, x in filled.items()}
            rmse = {m: float(np.sqrt(np.mean((x - actual) ** 2))) for m, x in scaled.items()}
            mae = {m: float(np.mean(np.abs(x - actual))) for m, x in scaled.items()}
            naive = np.array([np.mean(np.abs(actual[cols == c])) for c in range(4)])
            for m, x in filled.items():
                off = np.array([np.mean((x - truth)[cols == c]) for c in range(4)]) * sign
                past = sign[cols] * (edge[cols] - x) > 1e-6 * sd[cols]
                expected[variant, m, seed, k] = {
                    "impute_score": rmse[m] / rmse["mean_mode"], "beyond": float(past.mean()),
                    **{f"{name}{which}": float(v) for name, by in (("std", off / unit), ("own", off / sd)) for which, v in (
                        ("", by.mean()), ("_untied", by[[0, 1, 3]].mean() if SIDED[variant] in TIED_IN else by.mean()), ("_right", by[[1, 3]].mean()),
                        ("_abs", np.abs(by).mean()))}}
            shifted = np.abs(_delta("b2", variant, seed, k) * factor * unit / sd)  # a constant shift's Wasserstein distance is its size
            expected[variant, "b2", seed, k]["dist_score"] = float(shifted.mean() / naive.mean())
            cells.assign(population="induced", imputed=scaled["b2"]).sample(frac=1.0, random_state=k).to_csv(run / "imputation" / f"imputation_fold_{k}_cells.csv", index=False)
            naive_rows += [{"fold": k, "population": "induced", "column": c, "metric": "baseline/mean_mode/mae_num_z", "value": v} for c, v in zip(FAKE_SIDE, naive)]

            def keys(methods: Sequence[str]) -> dict[str, float]:
                return {f"{STEM}/{m}/{name}": v for m in methods for name, v in (("impute_score", rmse[m] / rmse["mean_mode"]), ("rmse_num_z", rmse[m]), ("mae_num_z", mae[m]))}

            raw.append({"fold": k, "impute/induced/impute_score": rmse["b2"] / rmse["mean_mode"], **keys(CLASSICS)})
            for source, lines in records.items():
                held = [m for m in SOURCES[source] if m != "mean_mode"]
                lines.append({"variant": variant, "seed": seed, "fold": k, **keys(("mean_mode", *held))})
                if source == "vae":
                    lines[-1] |= {f"{STEM}/notmiwae_mean/w/{c}": -w if c == "d" and k == 5 else w for c, w in FAKE_W.items()}
                fills = offline(source, item, root)[1]
                fills.mkdir(parents=True, exist_ok=True)
                cells.assign(fold=k, **{m: scaled[m] for m in held}).to_csv(fills / f"{item.name}_fold{k}.csv", index=False)
        pd.DataFrame(raw).to_csv(raw_path(run), index=False)
        pd.DataFrame(naive_rows).to_csv(run / "metrics" / "per_column_imputation.csv", index=False)
        for source, lines in records.items():
            csv = offline(source, item, root)[0]
            csv.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(lines).to_csv(csv, index=False)
    return expected


def _study_checks(processes: int) -> None:
    tables, manifest = _fake_tables()
    _frame_checks(manifest)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        text, code = read(root, manifest, "# empty", processes, tables)
        assert code == 3 and "NOT READ" in text and "0 / 57" in text and "## 1." not in text, text
        expected = _fabricate(root, tables)
        covered, tasks = coverage(root, manifest, tables)
        assert len(tasks) == 90, covered
        results = run_tasks(tasks, processes)
        text, code = assemble(results, manifest, covered, "# selftest")
        assert code == 0 and "None is beyond rel 1e-6" in text, text[:3000]
        frame = indexed([row for r in results for row in r.rows])
        assert len(frame) == len(expected) == 15 * (14 * 28 + 12 * 2)
        for name in ("impute_score", "beyond", *(f"{u}{w}" for u in UNITS for w in ("", "_untied", "_right", "_abs"))):
            by_hand = np.array([expected[key][name] for key in frame.index])
            assert np.allclose(frame[name].to_numpy(dtype=float), by_hand, atol=1e-6), name
        dist = frame.loc[(slice(None), "b2"), "dist_score"]
        assert np.allclose(dist, [expected[key]["dist_score"] for key in dist.index], atol=1e-6)
        assert np.allclose(frame.loc[(slice(None), "mean_mode"), "sw_score"], 1.0) and not np.allclose(dist, frame.loc[(slice(None), "b2"), "sw_score"])
        assert np.isclose(value(frame, "letter_censor_60nan", "notmiwae_mean", "w_right").mean(), 0.7)  # 3 of 4 right on four folds, 2 of 4 on the fifth
        # A perfect fill of a tied cell is on the cut, not beyond it; the LOD never is beyond.
        assert 0.7 < value(frame, "letter_censor_60nan", "tabpfn", "beyond").mean() < 1.0 and (frame.loc[(list(PAIRS), "lod"), "beyond"] == 0).all()
        # The page against the numbers worked out by hand: P2's means, P4's shift, P5's three columns, P6.
        hand = pd.DataFrame.from_dict(expected, orient="index").rename_axis(["variant", "method", "seed", "fold"]).sort_index()
        c, p = "letter_censor_60nan", "letter_60nan"
        shown = _section(text, "### `impute_score`, the 8 primary variants", "### `sw_score`")
        weak = value(hand, c, "bar", "impute_score").mean()
        ours = value(hand, c, "b2", "impute_score").mean()
        assert f"| {ours:.4f} | {weak:.4f} | {ours / weak - 1:+.1%} |" in shown, shown
        moved = value(hand, c, "b2", "std").mean() - value(hand, p, "b2", "std").mean()
        assert f"| {moved:+.3f} (" in _line(_section(text, "## 6.", "In the variant's"), "B2"), text
        right = [value(hand, v, "b2", "std_right").mean() for v in (c, p, "letter_probit_60nan")]
        row = _line(_section(text, "## 7.", "In the variant's"), "B2").split(" | ")
        assert np.allclose([float(x.split(" ±")[0]) for x in row[1:4]], (right[0] - right[1], right[2] - right[1], right[0] - right[2]), atol=6e-4), row
        for unit, said in UNITS.items():
            shown = _section(text, f"### Every method, no call, in {said}", "###")
            for table, suffix, shows in zip(shown.split("Without the tied columns"), ("", "_untied"), (list(PAIRS), list(TIED_IN))):
                for m in (*METHODS, "lod"):
                    got = [float(x.split(" ±")[0]) for x in _line(table, LABEL[m]).split(" | ")[1:]]
                    assert np.allclose(got, [value(hand, v, m, unit + suffix).mean() for v in shows], atol=6e-4), (m, unit, suffix, got)
        lod = value(hand, c, "lod", "impute_score").mean()
        assert f"| {c} | {ours:.4f} | {lod:.4f} | {ours - lod:+.4f} [" in _section(text, "## 8.", "`sw_score`"), text
        assert _line(_section(text, "## 2.", "## 3."), c).endswith(f"| 2 / 2 | c | — | {manifest[c]['empty_rows']} | {results[[i.name for i in ITEMS].index(f'{p}_s7001')].empty} |")
        assert manifest[c]["empty_rows"] > 0
        _gate_checks(root, manifest, tables, tasks, results)


def _gate_checks(root: Path, manifest: Manifest, tables: Tables, tasks: Sequence[Task], results: list[Result]) -> None:
    def changed(path: Path, change: Callable[[pd.DataFrame], pd.DataFrame], look: Callable[[], Any]) -> Any:
        kept = path.read_bytes()
        change(pd.read_csv(path)).to_csv(path, index=False)
        seen = look()
        path.write_bytes(kept)
        return seen

    task = next(t for t in tasks if t.item.name == "letter_censor_60nan_s7002")
    name, ledger = task.item.name, task.run / "imputation" / "imputation_fold_3_cells.csv"
    # Coverage: any missing file, a fold short of five, a FAILED or restarted run.
    cases = [(ledger, f"ledgers and nine live baselines {name}"), *((task.files[s][1] / f"{name}_fold5.csv", f"{s} fills {name}") for s in SOURCES),
             *((task.files[s][0], f"{s} records {name}") for s in SOURCES)]
    with mock.patch.dict(globals(), ITEMS=[task.item]):  # one item, for speed
        assert coverage(root, manifest, tables)[1] == [task]
        for path, needle in cases:
            kept = path.read_bytes()
            path.unlink()
            text, code = read(root, manifest, "# selftest", 1, tables)
            path.write_bytes(kept)
            assert code == 3 and needle in text and "Incomplete: 1 missing" in text and "## 1." not in text and "0." not in text, (needle, text)
        for change in (lambda f: f.iloc[:4], lambda f: f.drop(columns=f"{STEM}/miwae/impute_score")):
            assert "Incomplete: 1 missing" in changed(task.files["vae"][0], change, lambda: read(root, manifest, "#", 1, tables))[0]
        without = changed(raw_path(task.run), lambda f: f.drop(columns=f"{STEM}/ice/impute_score"), lambda: read(root, manifest, "#", 1, tables))[0]
        assert "Incomplete: 1 missing" in without and f"nine live baselines {name}" in without, without
        log, spare_log = (root / arm / "progress.log" for arm in (NEW, SPARE))
        cell, spare = (root / arm / name for arm in (NEW, SPARE))

        def taken(status: str = "", spare_status: str = "") -> list[Path]:
            """The run ``coverage`` takes under these last lines of the two logs; empty: the cell counts as missing."""
            for path, word in ((log, status), (spare_log, spare_status)):
                path.write_text(f"2026-12-23 10:00:00 -0300 {word} {name}\n" if word else "")
            return [t.run for t in coverage(root, manifest, tables)[1]]

        shutil.copytree(cell, spare)
        spare_run = spare / task.run.relative_to(cell)
        # In both places e261-b2 is taken once done there, whatever the other log says; its failure is not made good by the other copy.
        assert taken() == taken("done", "FAILED") == [task.run] and taken("FAILED", "done") == []
        assert taken("start", "done") == [spare_run]  # cancelled on the cluster halfway
        cell.rename(root / "aside")
        assert taken() == taken("", "done") == [spare_run] and f"| `{SPARE}` | 1 / 1 |" in coverage(root, manifest, tables)[0]
        assert taken("start", "done") == [spare_run]  # cancelled on the cluster
        assert taken("", "FAILED") == taken("", "start") == taken("FAILED", "done") == []
        (root / "aside").rename(cell)
        shutil.rmtree(root / SPARE)
        log.unlink()

    def lift(column: str, by: float, row: int = 1) -> Callable[[pd.DataFrame], pd.DataFrame]:
        return lambda frame: frame.assign(**{column: frame[column] + by * (np.arange(len(frame)) == row)})

    def fails(path: Path, change: Callable[[pd.DataFrame], pd.DataFrame], needle: str, look: Callable[[], Result] = lambda: item_unit(task)) -> None:
        result = changed(path, change, look)
        assert result.problems and all(needle in p for p in result.problems), (needle, result.problems)
        text, code = assemble([result], manifest, "", "# selftest")
        assert code == 1 and "NOT READ" in text and "## 1." not in text and "0." not in text, text

    assert not item_unit(task).problems
    for source in SOURCES:
        for metric in ("rmse_num_z", "mae_num_z"):
            fails(task.files[source][0], lift(f"{STEM}/mean_mode/{metric}", 1e-3), f"mean/mode of the {source} file is not the B2 run's")
        fails(task.files[source][1] / f"{name}_fold2.csv", lambda f: f.iloc[1:], "fold 2: ")
    raw = raw_path(task.run)
    for path, method in ((raw, "ice"), (task.files["tabpfn"][0], "tabpfn"), (task.files["vae"][0], "miwae"), (task.files["vae"][0], "notmiwae_mean")):
        for by in (0.01, float("nan")):
            fails(path, lift(f"{STEM}/{method}/impute_score", by), f"{LABEL[method]}'s fills do not rescore")
    fails(raw, lift("impute/induced/impute_score", 0.01), "fold 2: B2's fills do not rescore")
    fails(task.files["vae"][0], lift(f"{STEM}/notmiwae_mean/w/b", float("nan")), "learnt w is missing")
    fails(task.files["vae"][0], lambda f: f.loc[:, ~f.columns.str.contains("/w/")], "learnt w is missing")
    fails(ledger, lambda f: f.iloc[1:], "fold 3: the ledger is not the gaps")
    fails(ledger, lift("row", 1), "fold 3: the ledger is not the gaps")
    fails(ledger, lift("actual", 1e-3), "fold 3: a cell's actual is not the complete table's")
    # A mean/mode RMSE wrong alike in every file agrees file against file: only the panel's rebuild sees it.
    look: Callable[[], Any] = lambda: item_unit(task)
    lifted = lift(f"{STEM}/mean_mode/rmse_num_z", 0.01)
    for source in SOURCES:
        look = partial(changed, task.files[source][0], lifted, look)
    fails(raw, lifted, "fold 2: mean/mode rmse_num_z off the run's", look)
    # dist_score and sw_score must be finite.
    scored = panel.item_unit
    spoils: tuple[Callable[[panel.FoldRow], panel.FoldRow], ...] = (lambda r: replace(r, dist_score=float("nan")), lambda r: replace(r, sw_score=float("nan")))
    for spoil in spoils:
        def spoilt(given: panel.Task, spoil: Callable[[panel.FoldRow], panel.FoldRow] = spoil) -> panel.ItemResult:
            found = scored(given)
            return replace(found, rows=[spoil(r) if (r.method, r.fold) == ("ice", 2) else r for r in found.rows])
        with mock.patch.object(panel, "item_unit", spoilt):
            assert item_unit(task).problems == [f"{name} fold 2: ICE's fills do not rescore to the record, or a score is not finite"]
    # A censored column constant in the complete table, or without a gap in one test fold, has no aligned bias.
    whole, complete = tables[task.item.variant]
    constant = item_unit(replace(task, tables=(whole, complete.assign(a=0.0)))).problems
    assert len(constant) == 5 and all("a censored column without a scored cell or without spread" in p for p in constant), constant
    test = np.asarray(build_folds(whole.frame, "class", 5, task.item.seed)[2].test_indices)
    filled = whole.frame.copy()
    filled.loc[filled.index[test], "d"] = complete["d"].iloc[test]
    shown = replace(whole, frame=filled, raw_numerical=filled[whole.numerical_columns].copy())
    with mock.patch.dict(globals(), PAIRS={}):  # the gap-free fold moves the cut, which is not the gate asked about
        unscored = changed(ledger, lambda f: f[f["column"] != "d"], lambda: item_unit(replace(task, tables=(shown, complete)))).problems
    assert any("fold 3: a censored column without a scored cell" in p for p in unscored), unscored
    # A classic's record is the B2 run's: its own CSV's score is never read. A small drift is listed and read.
    assert not changed(task.files["classics"][0], lift(f"{STEM}/ice/impute_score", 0.5), lambda: item_unit(task)).problems
    flagged = changed(raw, lift(f"{STEM}/ice/impute_score", 1e-4), lambda: item_unit(task))
    assert not flagged.problems and [(m, n) for m, n, _ in flagged.flagged] == [("ice", name)]
    before, after = (next(row["impute_score"] for row in r.rows if (row["method"], row["fold"]) == ("ice", 2)) for r in (item_unit(task), flagged))
    assert np.isclose(float(str(after)) - float(str(before)), 1e-4, rtol=1e-3), (before, after)  # the record is read, not the rescoring
    # The manifest must describe the table: its sides, its columns, its empty rows.
    columns = task.entry["columns"]
    for entry, needle in (({**columns, "a": {"side": "right", "tie_share": 0.0}}, "not on the manifest's side"), ({c: columns[c] for c in "abc"}, "not the ones the manifest censors")):
        assert needle in item_unit(replace(task, entry={**task.entry, "columns": entry})).problems[0]
    assert "not as many" in item_unit(replace(task, entry={**task.entry, "empty_rows": 999})).problems[0]
    # The two sides of a pair share their rows and divisor, P5's too.
    for variant, pair in (("letter_60nan", "letter_censor_60nan and letter_60nan"), ("letter_probit_60nan", "letter_probit_60nan and letter_60nan")):
        split = next(r.split.split for r in results if r.split.item.name == f"{variant}_s7001")
        for i in range(3):
            rows, tests, spread = split[4]
            split[4] = np.roll(rows, int(i == 0)), np.roll(tests, int(i == 1)), np.roll(spread, int(i == 2))
            text, code = assemble(results, manifest, "", "# selftest")
            split[4] = rows, tests, spread
            assert code == 1 and f"{pair}, s7001 fold 4: the training rows, the test rows or the divisor differ" in text and "## 1." not in text, text


def selftest(processes: int = 6) -> None:
    _shape_checks()
    _rule_checks()
    _study_checks(processes)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=("coverage", "read"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the explore directory (B2 arms, records, fills)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    if args.mode is None:
        parser.error("coverage, read or --selftest")
    manifest = json.loads(MANIFEST.read_text())["variants"]
    if args.mode == "coverage":
        text, tasks = coverage(args.root, manifest)
        print(text)
        sys.exit(0 if tasks else 3)
    head, refused = panel.provenance(sys.argv if argv is None else ["e261_read.py", *argv])
    if not refused and subprocess.run(["git", "status", "--porcelain", "--", __file__, str(MANIFEST)], cwd=REPO, capture_output=True, text=True, check=True).stdout:
        refused = "this reader or the manifest is not committed"  # the panel's check does not see a new, untracked file
    if refused:
        sys.exit(f"read refused: {refused}")
    title = "# E261: Censor-MNAR on five large tables (ticket 130)"
    text, code = read(args.root, manifest, f"{title}\n\n{head.split(chr(10) * 2, 1)[1]}", panel.PROCESSES)
    print(text, end="")
    sys.exit(code)


if __name__ == "__main__":
    main()

"""The signed bias shift under MNAR: E244 (X26 / S1, ticket imputation-protocol/124) and E251 (X31 / S4, ticket 125).

    uv run --python 3.11 python -B scripts/explore/e244_read.py s1 coverage|read [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e244_read.py s4 coverage|read [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e244_read.py --selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set. ``coverage`` counts files and folds, no score, and exits 3
while an item is missing. ``read`` prints Markdown: it refuses (coverage only, exit 3) while an item is missing, refuses
while this file or the tracked code under ``scripts/`` and ``src/`` differs from the commit, and prints no score (exit 1)
when a rebuilt fold does not reproduce its run. ``PANEL_PROCESSES`` (default 8) workers, one BLAS thread each.

Quantity: per (seed, fold), the bias of a fill is fill minus truth, averaged within a column and then over the numerical
columns, on the test fold's induced cells; the shift is the bias on the MNAR variant minus the bias on its MCAR partner.
Unit, primary: the fills are brought back to raw units with their own variant's fold scaler, then each column is divided by
its standard deviation (ddof 0, as the scaler's) in the complete ``_00nan`` table over the fold's training rows, the same
divisor on both sides; the partners' training rows are checked to be the same. Beside: each variant's own fold scaler
(E45, E46). Negative bias: the fills fall below the truth.

Rules (ticket 124 as amended on 2026-12-23): methods are ranked by the absolute value of their mean shift, the first moves
least. Each method's fold shifts are multiplied by the sign of its own mean, never made absolute one by one, and paired by
fold, B2 minus the classic (the ticket's classic minus B2, negated). B2 is "separated" when it ranks first and the
Nadeau-Bengio 95% interval (1/4) against the second-ranked method lies below 0, and "behind" when some classic that ranks
ahead of it has an interval above 0. S1, 4 tables: supported if first on at least 3 and separated on at least 2; refuted if
behind on at least 2; mixed otherwise. S4, 5 pairs: the same with first on at least 4. When both conditions hold the call is
refuted (the tickets do not say). S4 adds B2 against ``bar`` on ``impute_score`` over the 5 ``probit`` variants (tally rule),
TabPFN v2 beside, and the shift along the slope on ``biodeg_60nan``; no call on those two.

Gate (E238's panel): each fill's cells are B2's ledger's, with equal truth, and its rescored ``impute_score`` equals the
frozen record's (rel 1e-6 ok, absolute 0.005 flagged, beyond excluded). An excluded (method, variant, seed) leaves that
method's shifts; B2's own ledger is rescored too, and its exclusion stops the read.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # before numpy and e238_panel load; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")
    os.environ.setdefault("PANEL_PROCESSES", "8")

import argparse  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import KEYS, read_fills  # noqa: E402
from scripts.experiments.report_common import WEAK, table_of  # noqa: E402
from scripts.explore import e238_panel as panel  # noqa: E402
from scripts.explore.e236_read import SEEDS, run_rows, tally_call  # noqa: E402
from scripts.explore.e238_panel import CLASSICS, FOLDS, LABEL, GateRow, Item, ObjectArray  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.e241_read import PRIMARY_RULE, RULES, folds_against  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.training.data import build_folds, fold_scaled, load_complete_sibling  # noqa: E402
from src.training.imputation_metrics import NUMERICAL, mean_mode_baselines, score_cells  # noqa: E402
from src.training.types import DatasetSpec, PreparedDataset  # noqa: E402

PairOf = tuple[str, str]  # (MNAR variant, its MCAR partner)
Tables = Mapping[str, tuple[PreparedDataset, pd.DataFrame]]  # the selftest's: variant -> (variant, complete table)
SCORE = "impute/induced/impute_score"
NB = "NB 1/4"
assert NB == PRIMARY_RULE


@dataclass(frozen=True)
class Study:
    title: str
    pairs: tuple[PairOf, ...]
    first_needed: int
    rivals: tuple[str, ...]  # the second ranking's
    slopes: tuple[tuple[float, PairOf], ...] = ()
    probit: tuple[str, ...] = ()  # the secondary call's variants
    notes: str = ""

    @property
    def variants(self) -> list[str]:
        return list(dict.fromkeys(v for pair in (*self.pairs, *(p for _, p in self.slopes)) for v in pair))


STUDIES = {
    "s1": Study("E244 · X26 (S1): signed bias shift under MNAR (ticket 124)",
                tuple((f"{t}_probit_60nan", f"{t}_60nan") for t in ("biodeg", "vehicle", "pendigits", "letter")), 3,
                ("tabpfn", "remasker", "macode"),
                notes="No table or seed is fresh: every score behind these fills was read in E236–E238; the shift was not computed for B2."),
    "s4": Study("E251 · X31 (S4): the MNAR bias on five more pairs, and the slope (ticket 125)",
                (*((f"{t}_probit_20nan", f"{t}_20nan") for t in ("biodeg", "vehicle", "kc2")),
                 *((f"{t}_probit_60nan", f"{t}_60nan") for t in ("kc2", "spambase"))), 4, ("tabpfn",),
                slopes=tuple((slope, (f"biodeg_probit{name}_60nan", "biodeg_60nan"))
                             for slope, name in ((0.25, "0p25"), (0.5, ""), (1.0, "1p0"), (2.0, "2p0"))),
                probit=("biodeg_probit_20nan", "vehicle_probit_20nan", "kc2_probit_20nan", "kc2_probit_60nan", "spambase_probit_60nan"),
                notes="`kc2` and `spambase` are exploration tables (B2's parts were chosen on them): three of the five pairs are not "
                      "held out. ReMasker and MaCoDE were not run on the new variants, so the second ranking adds TabPFN v2 only. The "
                      "slope's 0.5 point is E244's `biodeg` pair."),
}
E251 = frozenset({*(f"{t}_probit_20nan" for t in ("biodeg", "vehicle", "kc2")), "kc2_20nan", "kc2_probit_60nan", "kc2_60nan",
                  "spambase_probit_60nan", "spambase_60nan", *(f"biodeg_probit{s}_60nan" for s in ("0p25", "1p0", "2p0"))})


# ---------------------------------------------------------------- where the files are

def block_of(variant: str) -> int:
    """E236's block of a variant already run; 0 for E251's own."""
    return 0 if variant in E251 else 3 if "_probit_" in variant else 2


def arm_of(variant: str) -> str:
    return "e251-b2" if variant in E251 else B2_ARMS[block_of(variant)]


def fills_dir(method: str, item: Item, root: Path) -> Path | None:
    if item.variant not in E251:
        return panel.fills_dir(method, item, root)
    directory = root / ("e251-tabpfn/tabpfn/fills" if method == "tabpfn" else "e251-classics/fills")
    return directory if all((directory / f"{item.name}_fold{k}.csv").exists() for k in FOLDS) else None


def record_path(method: str, item: Item, root: Path) -> Path:
    """A rival's frozen offline CSV; the classics' record is the B2 run's own."""
    return root / "e251-tabpfn" / "tabpfn" / f"{item.name}.csv" if item.variant in E251 else panel.record_path(method, item, root)


def raw_path(run: Path) -> Path:
    return run / "metrics" / "raw_fold_metrics.csv"


@dataclass(frozen=True)
class Task:
    item: Item
    run: Path
    fills: Mapping[str, Path]  # method -> its item's fills directory
    records: Mapping[str, Path]  # rival -> its frozen CSV
    tables: tuple[PreparedDataset, pd.DataFrame] | None = None  # the selftest's; None: read from the datasets root


def coverage(study: Study, root: Path, tables: Tables | None = None) -> tuple[str, list[Task]]:
    """Items expected and found per method, counts only, and the tasks: empty while anything is missing."""
    runs = {arm: finished_runs(root, arm) for arm in {arm_of(v) for v in study.variants}}
    items = [Item(v, s, block_of(v)) for v in study.variants for s in SEEDS]
    absent = [i.name for i in items if not panel.b2_complete(runs[arm_of(i.variant)].get((i.variant, i.seed)), i)]
    arms = ", ".join(f"`{arm}`" for arm in sorted(runs))
    rows = [[f"B2 ({arms})", f"{len(items) - len(absent)} / {len(items)}", "ledgers"]]
    missing = [f"B2 {name}" for name in absent]
    fills: dict[Item, dict[str, Path]] = {i: {} for i in items}
    for method in (*CLASSICS, *study.rivals):
        no_record, no_fills = [], []
        for item in items:
            key = f"impute/induced/baseline/{method}/impute_score"
            if method in study.rivals:
                recorded = panel._folds_complete(record_path(method, item, root), key)
            else:
                recorded = item.name not in absent and panel._folds_complete(raw_path(runs[arm_of(item.variant)][(item.variant, item.seed)]), key)
            if not recorded:
                no_record.append(item.name)
            directory = None if method == "mean_mode" else fills_dir(method, item, root)
            if directory is not None:
                fills[item][method] = directory
            elif method != "mean_mode":
                no_fills.append(item.name)
        rows.append([LABEL[method], f"{len(items) - len(no_record)} / {len(items)}",
                     "computed" if method == "mean_mode" else f"{len(items) - len(no_fills)} / {len(items)}"])
        missing += [f"{LABEL[method]} record {name}" for name in no_record] + [f"{LABEL[method]} fills {name}" for name in no_fills]
    text = markdown(["method", "records (items found / expected)", "fills (items with 5 folds / expected)"], rows)
    if missing:
        return text + (f"\n\n**Incomplete: {len(missing)} missing.** First of them: " + ", ".join(missing[:20])
                       + (", …" if len(missing) > 20 else "") + "."), []
    return text, [Task(i, runs[arm_of(i.variant)][(i.variant, i.seed)], fills[i], {m: record_path(m, i, root) for m in study.rivals},
                       None if tables is None else tables[i.variant]) for i in items]


# ---------------------------------------------------------------- one (variant, seed)

@dataclass
class Result:
    item: Item
    rows: list[dict[str, object]] = field(default_factory=list)  # one per (method, fold): variant, seed, fold, method, std, old, under
    gates: list[GateRow] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    split: dict[int, tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]] = field(default_factory=dict)  # train, test, divisor


def signed_bias(cells: pd.DataFrame, values: ObjectArray, scale: pd.Series, spread: pd.Series) -> tuple[float, float, float]:
    """The fold's bias in the complete table's units, in the variant's own scaled units, and the share of columns whose
    fills average below the truth. The scaler's mean cancels in fill minus truth, so raw units are its scale alone."""
    numeric = (cells["kind"] == NUMERICAL).to_numpy()
    columns = cells["column"].to_numpy()[numeric]
    scaled = values[numeric].astype(float) - cells["actual"].to_numpy(dtype=object)[numeric].astype(float)
    by_column = pd.Series(scaled).groupby(columns).mean()
    ours = by_column * scale.loc[by_column.index] / spread.loc[by_column.index]
    return float(ours.mean()), float(by_column.mean()), float((by_column < 0).mean())


def item_unit(task: Task) -> Result:
    """Every fold rebuilt as the run built it and checked, every method's fills gated and their biases taken."""
    item, result = task.item, Result(task.item)
    if task.tables is not None:
        whole, complete = task.tables
    else:
        whole, sibling = panel.load(item.variant), load_complete_sibling(DatasetSpec.from_name(item.variant, None))
        if sibling is None:
            raise FileNotFoundError(f"{item.variant} has no complete table")
        complete = sibling
    numerical, categorical = list(whole.numerical_columns), list(whole.categorical_columns)
    raw = pd.read_csv(raw_path(task.run)).set_index("fold")
    recorded = {"b2": raw[SCORE], **{m: raw[f"impute/induced/baseline/{m}/impute_score"] for m in CLASSICS},
                **{m: pd.read_csv(path).set_index("fold")[f"impute/induced/baseline/{m}/impute_score"] for m, path in task.records.items()}}
    verdicts: dict[str, list[str]] = {m: [] for m in recorded}
    reasons: dict[str, list[str]] = {m: [] for m in recorded}
    drifts: dict[str, list[float]] = {m: [] for m in recorded}
    for k, split in enumerate(build_folds(whole.frame, whole.label_column, len(FOLDS), item.seed), start=1):
        dataset = fold_scaled(whole, split)
        assert dataset.scaler is not None  # every table of both studies is numerical
        features = dataset.frame.drop(columns=[dataset.label_column])
        train = features.iloc[np.asarray(split.train_indices)].reset_index(drop=True)
        test = features.iloc[np.asarray(split.test_indices)].reset_index(drop=True)
        cells = panel.read_ledger(task.run, k, "induced")
        naive = mean_mode_baselines(train, numerical, categorical)
        spread = complete[numerical].iloc[np.asarray(split.train_indices)].std(ddof=0)
        mean, scale = (pd.Series(np.asarray(x, dtype=float), index=numerical) for x in (dataset.scaler.mean_, dataset.scaler.scale_))
        fills: dict[str, ObjectArray] = {"b2": cells["imputed"].to_numpy(dtype=object),
                                         "mean_mode": cells["column"].map(naive).to_numpy(dtype=object)}
        problem = panel.rebuild_problem(test, cells, "induced", numerical)
        if problem is None and len(cells) != int(test.isna().to_numpy().sum()):
            problem = "the ledger does not hold every gap of the test fold"
        if problem is None and (not (spread > 0).all() or not set(numerical) <= set(cells["column"])):
            problem = "a numerical column without spread in the complete training rows, or without a scored cell"
        if problem is None:
            numbers = cells[cells["kind"] == NUMERICAL]
            own = complete[numerical].iloc[np.asarray(split.test_indices)].to_numpy(dtype=float)
            truth = own[numbers["row"].to_numpy(dtype=int), pd.Index(numerical).get_indexer(pd.Index(numbers["column"]))]
            expected = (truth - mean.loc[numbers["column"]].to_numpy()) / scale.loc[numbers["column"]].to_numpy()
            if not np.isclose(expected, numbers["actual"].to_numpy(dtype=float), rtol=1e-6, atol=1e-6).all():  # actual went through float32
                problem = "a cell's actual is not the complete table's value under this variant's fold scaler"
        if problem is None:
            mine = score_cells(cells[KEYS].assign(imputed=fills["mean_mode"]), naive).metrics["rmse_num_z"]
            if not np.isclose(mine, raw["impute/induced/baseline/mean_mode/rmse_num_z"].loc[k], rtol=1e-6, atol=0.0):
                problem = "the mean/mode's RMSE is not the run's"
        if problem is not None:
            result.problems.append(f"{item.name} fold {k}: {problem}")
            continue
        result.split[k] = np.asarray(split.train_indices), np.asarray(split.test_indices), spread.to_numpy(dtype=float)
        read: dict[Path, pd.DataFrame] = {}  # the classics share one file
        for method, directory in task.fills.items():
            path = directory / f"{item.name}_fold{k}.csv"
            if path not in read:
                read[path] = read_fills(path)
            values, why = panel.aligned(cells, read[path], method)
            if values is None:
                verdicts[method].append("excluded")
                reasons[method].append(f"fold {k}: check 1, {why}")
            else:
                fills[method] = values
        for method, values in fills.items():
            rescored = score_cells(cells[KEYS].assign(imputed=values), naive).metrics["impute_score"]
            verdict, drift = panel.gate(rescored, float(recorded[method].loc[k]))
            verdicts[method].append(verdict)
            if np.isfinite(drift):
                drifts[method].append(drift)
            if verdict == "excluded":
                reasons[method].append(f"fold {k}: check 2")
            std, old, under = signed_bias(cells, values, scale, spread)
            result.rows.append({"variant": item.variant, "seed": item.seed, "fold": k, "method": method, "std": std, "old": old, "under": under})
    for method, seen in verdicts.items():
        worst = next((v for v in ("excluded", "flagged") if v in seen), "ok")
        result.gates.append(GateRow(method, item.block, item.name, worst, "; ".join(reasons[method]), max(drifts[method], default=float("nan"))))
    out = {g.method for g in result.gates if g.verdict == "excluded"}
    if "b2" in out:
        result.problems.append(f"{item.name}: B2's own ledger does not rescore to its record")
    result.rows = [row for row in result.rows if row["method"] not in out]
    return result


def run_tasks(tasks: Sequence[Task], processes: int) -> list[Result]:
    if processes <= 1:
        return [item_unit(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        return list(pool.map(item_unit, tasks, chunksize=1))


def pair_problems(study: Study, results: Sequence[Result]) -> list[str]:
    """Partners whose folds are not the same rows, or whose divisors differ."""
    splits = {(r.item.variant, r.item.seed): r.split for r in results}
    out = []
    for mnar, mcar in dict.fromkeys((*study.pairs, *(p for _, p in study.slopes))):
        for seed in SEEDS:
            a, b = splits[(mnar, seed)], splits[(mcar, seed)]
            out += [f"{mnar} and {mcar}, s{seed} fold {k}: the training rows, the test rows or the divisor differ" for k in sorted(set(a) & set(b))
                    if not all(np.array_equal(x, y) for x, y in zip(a[k], b[k]))]
    return out


# ---------------------------------------------------------------- the rules

def shifts(biases: pd.DataFrame, pair: PairOf) -> pd.DataFrame:
    """One row per (method, seed, fold) both variants have: ``std`` and ``old`` are the shifts in the two units."""
    mnar, mcar = (biases[biases["variant"] == v].drop(columns="variant") for v in pair)
    moved = mnar.merge(mcar, on=["method", "seed", "fold"], suffixes=("_mnar", "_mcar"), validate="one_to_one")
    return moved.assign(std=moved["std_mnar"] - moved["std_mcar"], old=moved["old_mnar"] - moved["old_mcar"])


def sizes(moved: pd.DataFrame, methods: Sequence[str], unit: str) -> dict[str, float]:
    """Method -> absolute value of its mean shift, the one that moves least first."""
    means = moved.groupby("method")[unit].mean().abs()
    return dict(sorted(((m, float(means.loc[m])) for m in methods if m in means.index), key=lambda pair: pair[1]))


def excess(moved: pd.DataFrame, other: str, unit: str) -> pd.DataFrame:
    """Per (seed, fold) both have, ``diff``: B2's shift minus the other's, each times the sign of its own method's mean."""
    a, b = (moved.loc[moved["method"] == m, ["seed", "fold", unit]] for m in ("b2", other))
    both = a.merge(b, on=["seed", "fold"], suffixes=("_b2", "_other"), validate="one_to_one")
    own_b2, own_other = (float(np.sign(frame[unit].mean())) for frame in (a, b))
    return both.assign(diff=own_b2 * both[f"{unit}_b2"] - own_other * both[f"{unit}_other"])


@dataclass(frozen=True)
class Standing:
    best: str  # the opponent that moves least: the second-ranked method when B2 is first
    rank: int  # B2's place among B2 and the opponents; a tie is not first
    b2: float  # absolute mean shifts
    other: float
    interval: tuple[float, float, float]
    calls: dict[str, str]  # interval rule -> separated / neither / behind
    ahead: tuple[str, ...]  # the opponents B2 is behind on the primary interval


def standing(moved: pd.DataFrame, opponents: Sequence[str], unit: str = "std") -> Standing:
    size = sizes(moved, ("b2", *opponents), unit)
    b2 = size.pop("b2")
    best = next(iter(size))
    diff = excess(moved, best, unit)
    rank = 1 + sum(other <= b2 for other in size.values())
    behind = {rule: tuple(m for m, other in size.items() if other < b2 and judge(excess(moved, m, unit)) == "worse") for rule, judge in RULES.items()}
    calls = {rule: "behind" if behind[rule] else "separated" if rank == 1 and judge(diff) == "better" else "neither" for rule, judge in RULES.items()}
    return Standing(best, rank, b2, size[best], nadeau_bengio_interval(diff["diff"]), calls, behind[NB])


def shift_call(first: int, separated: int, behind: int, first_needed: int) -> str:
    """Refuted is looked at first: when both conditions hold, the reading is the one against B2."""
    if behind >= 2:
        return "refuted"
    return "supported" if first >= first_needed and separated >= 2 else "mixed"


def verdict_of(study: Study, standings: Sequence[Standing]) -> tuple[str, str]:
    """The call and its counts, on the primary interval."""
    first = sum(s.rank == 1 for s in standings)
    separated, behind = ([s.calls[NB] for s in standings].count(name) for name in ("separated", "behind"))
    return (shift_call(first, separated, behind, study.first_needed),
            f"first on {first}, separated on {separated}, behind on {behind} of {len(standings)}")


# ---------------------------------------------------------------- Markdown

def _signed(x: float) -> str:
    return f"{x:+.4f}"


def _interval(interval: tuple[float, float, float]) -> str:
    return "{:+.4f} [{:+.4f}, {:+.4f}]".format(*interval)


def standings_table(pairs: Sequence[PairOf], standings: Sequence[Standing], others: str) -> str:
    return markdown(["MNAR − MCAR", f"best of {others}", "B2's rank", "B2 abs. mean shift", "best's", "B2 − best, sign-oriented folds [NB 1/4]", *RULES, "behind which (NB 1/4)"],
                    [[f"{a} − {b}", LABEL[s.best], str(s.rank), f"{s.b2:.4f}", f"{s.other:.4f}", _interval(s.interval), *(s.calls[r] for r in RULES),
                      ", ".join(LABEL[m] for m in s.ahead) or "—"]
                     for (a, b), s in zip(pairs, standings)])


def pair_table(moved: pd.DataFrame, methods: Sequence[str]) -> str:
    """Every method of one pair, the one that moves least first."""
    old_rank = {m: i for i, m in enumerate(sizes(moved, methods, "old"), start=1)}
    rows = []
    for rank, (method, size) in enumerate(sizes(moved, methods, "std").items(), start=1):
        mine = moved[moved["method"] == method].drop(columns="method").mean()
        diff = excess(moved, method, "std")
        rows.append([str(rank), LABEL[method], str(int((moved["method"] == method).sum())), _signed(mine["std"]), f"{size:.4f}", _signed(mine["std_mcar"]),
                     _signed(mine["std_mnar"]), "—" if method == "b2" else f"{_interval(nadeau_bengio_interval(diff['diff']))}",
                     f"{_signed(mine['old'])} ({old_rank[method]})", f"{mine['under_mcar']:.0%}", f"{mine['under_mnar']:.0%}"])
    return markdown(["rank", "method", "fold pairs", "mean shift", "abs.", "bias, MCAR", "bias, MNAR", "B2 − method, sign-oriented folds [NB 1/4]",
                     "older unit: shift (rank)", "columns below the truth, MCAR", "same, MNAR"], rows)


def report(study: Study, biases: pd.DataFrame) -> str:
    """The primary call, the readings beside it, and every pair's table."""
    moved = {pair: shifts(biases, pair) for pair in dict.fromkeys((*study.pairs, *(p for _, p in study.slopes)))}
    everyone = ("b2", *CLASSICS, *study.rivals)
    named = " and ".join(filter(None, [", ".join(LABEL[m] for m in study.rivals[:-1]), LABEL[study.rivals[-1]]]))
    primary = [standing(moved[p], CLASSICS) for p in study.pairs]
    older = [standing(moved[p], CLASSICS, "old") for p in study.pairs]
    second = [standing(moved[p], (*CLASSICS, *study.rivals)) for p in study.pairs]
    call, counted = verdict_of(study, primary)
    out = [f"## 1. Primary: B2 and the nine classics, {len(study.pairs)} pairs",
           "Shift in the complete table's training-row standard deviations; rank 1 moves least. Each method's fold shifts are "
           "multiplied by the sign of its own mean. Separated: B2 is first and its interval against the second-ranked method lies below 0. Behind: some "
           "opponent ranked ahead of B2 has an interval above 0. The calls use NB 1/4; NB 2/7 and the older t rule carry none.",
           standings_table(study.pairs, primary, "classics"),
           f"- **Call ({NB}): {call.upper()}, {counted}**\n- Rule: supported if first on at least {study.first_needed} and separated on at "
           "least 2; refuted if behind on at least 2; mixed otherwise.",
           "### 1.1 Beside, no call: the older unit (each variant's own fold scaler; E45, E46)",
           standings_table(study.pairs, older, "classics"), f"No call: {verdict_of(study, older)[1]}.",
           f"### 1.2 Beside, no call: the ranking with {named} added",
           standings_table(study.pairs, second, "all"), f"No call: {verdict_of(study, second)[1]}.",
           "## 2. Every method, per pair",
           "Bias = fill − truth, negative below the truth. Columns below the truth: the share of columns whose fills average below it, mean over folds."]
    for pair in study.pairs:
        out += [f"### {pair[0]} − {pair[1]}", pair_table(moved[pair], everyone)]
    if study.slopes:
        ranks = [standing(moved[p], CLASSICS) for _, p in study.slopes]
        means = [moved[p].groupby("method")["std"].mean() for _, p in study.slopes]
        out += ["## 3. Beside, no call: the shift along the slope on `biodeg_60nan`",
                markdown(["mean shift", *(f"slope {slope:g}" for slope, _ in study.slopes)],
                         [*([LABEL[m], *(_signed(float(x.loc[m])) if m in x.index else "—" for x in means)] for m in everyone),
                          ["B2's rank with the nine classics", *(str(s.rank) for s in ranks)],
                          ["B2 against the best classic", *(f"{LABEL[s.best]}, {s.calls[NB]}" for s in ranks)]])]
        for slope, pair in study.slopes:
            out += [f"### Slope {slope:g}: {pair[0]} − {pair[1]}", pair_table(moved[pair], everyone)]
    return "\n\n".join(out)


def secondary(study: Study, tasks: Sequence[Task]) -> tuple[str, list[str]]:
    """S4's secondary: B2 against ``bar`` and, descriptive, TabPFN v2 on ``impute_score`` over the probit variants, and why
    it cannot be read. Both come from the frozen records."""
    b2: dict[str, pd.DataFrame] = {}
    opponents: dict[str, dict[str, pd.DataFrame]] = {"bar": {}, "tabpfn": {}}
    problems = []
    for variant in study.probit:
        mine = [t for t in tasks if t.item.variant == variant]
        b2[variant] = pd.concat([run_rows(pd.read_csv(raw_path(t.run)), t.item.seed, {}) for t in mine], ignore_index=True)
        opponents["bar"][variant] = b2[variant].rename(columns={"bar/impute_score": "bar"})
        opponents["tabpfn"][variant] = pd.concat([pd.read_csv(t.records["tabpfn"]).assign(seed=t.item.seed) for t in mine], ignore_index=True).rename(
            columns={"impute/induced/baseline/tabpfn/impute_score": "bar"})
        if not np.isfinite(folds_against(b2[variant], opponents["bar"][variant])["diff"]).all():
            problems.append(f"{variant}: an impute_score of B2 or bar is not finite")
    if problems:
        return "", problems
    out = ["## 4. Secondary: B2 on `impute_score`, the 5 `probit` variants",
           "Lower is better; gap = (B2 − opponent) / opponent of the means, negative means B2 ahead. `bar`: the best of mean/mode, kNN-5, kNN-10, HGB "
           "and LightGBM per run on its five-fold mean."]
    for name, label in (("bar", "bar"), ("tabpfn", "TabPFN v2")):
        rows, calls = [], []
        for variant in study.probit:
            folds = folds_against(b2[variant], opponents[name][variant]).dropna()
            verdicts = [judge(folds) if len(folds) else "none" for judge in RULES.values()]
            calls.append(dict(zip(RULES, verdicts))[NB])
            rows.append([variant, str(len(folds)), f"{folds['b2'].mean():.4f}", f"{folds['bar'].mean():.4f}", f"{folds['b2'].mean() / folds['bar'].mean() - 1:+.1%}",
                         _interval(nadeau_bengio_interval(folds["diff"])), *verdicts])
        better, none, worse = (calls.count(x) for x in ("better", "none", "worse"))
        out += [f"### B2 against {label}", markdown(["variant", "folds", "B2", label, "gap", "B2 − opponent [NB 1/4]", *RULES], rows),
                f"- **Call, B2 against bar ({NB}): {tally_call(better, worse, len(calls)).upper()}, better / none / worse {better} / {none} / {worse}**\n"
                "- Rule: supported with better on at least half the variants and worse on at most 1; refuted with more worse than better; mixed otherwise."
                if name == "bar" else f"Descriptive, no call: better / none / worse {better} / {none} / {worse}."]
    return "\n\n".join(out), []


def gate_section(gates: Sequence[GateRow]) -> str:
    rows = [[LABEL[m], *(str([g.verdict for g in gates if g.method == m].count(v)) for v in ("ok", "flagged", "excluded"))]
            for m in dict.fromkeys(g.method for g in gates)]
    listed = [[LABEL[g.method], g.item, g.verdict, f"{g.drift:.2e}" if np.isfinite(g.drift) else "—", g.reason or "—"] for g in gates if g.verdict != "ok"]
    return "\n\n".join(["## Gate: fills against B2's ledger and the frozen records",
                        "Items: (method, variant, seed). Excluded items leave that method's shifts, which then rest on fewer fold pairs.",
                        markdown(["method", "ok", "flagged", "excluded"], rows),
                        markdown(["method", "item", "verdict", "max drift", "reason"], listed) if listed else "None flagged or excluded."])


def read(study: Study, root: Path, header: str, processes: int, tables: Tables | None = None) -> tuple[str, int]:
    """The report and its exit code: 3 while coverage is incomplete, 1 when a check fails (no score either way), 0 read."""
    text, tasks = coverage(study, root, tables)
    if not tasks:
        return f"{header}\n\n## Coverage: NOT READ\n\n{text}\n", 3
    return assemble(study, tasks, run_tasks(tasks, processes), f"## Coverage\n\n{text}", header)


def assemble(study: Study, tasks: Sequence[Task], results: Sequence[Result], coverage_text: str, header: str) -> tuple[str, int]:
    beside, problems = secondary(study, tasks) if study.probit else ("", [])
    problems += [p for r in results for p in r.problems] + pair_problems(study, results)
    if problems:
        return f"{header}\n\n## NOT READ: {len(problems)} failed checks\n\n" + "\n".join(f"- {p}" for p in problems) + "\n", 1
    biases = pd.DataFrame([row for r in results for row in r.rows])
    return "\n\n".join(filter(None, [
        header, study.notes, coverage_text, gate_section([g for r in results for g in r.gates]),
        "Folds: each MNAR variant and its MCAR partner have the same training and test rows and the same divisor on every seed and fold.",
        report(study, biases), beside])) + "\n", 0


# ---------------------------------------------------------------- selftest: fabricated tables, runs, records and fills

Delta = Callable[[str, str, int, int], float]  # (method, variant, seed, fold) -> bias, in the complete table's units
BASE = 0.3  # every fabricated fill's bias under MCAR


def _fake_tables(study: Study) -> dict[str, tuple[PreparedDataset, pd.DataFrame]]:
    """Two columns on very different scales; the MNAR variants hide the upper half far more often."""
    out: dict[str, tuple[PreparedDataset, pd.DataFrame]] = {}
    whole: dict[str, pd.DataFrame] = {}
    for i, variant in enumerate(study.variants):
        table = table_of(variant)
        if table not in whole:
            rng = np.random.default_rng(len(whole))
            z = rng.normal(size=(80, 2))
            whole[table] = pd.DataFrame({"a": 1000 + 100 * z[:, 0], "b": 0.01 * z[:, 1], "class": np.arange(80) % 2})
        complete = whole[table]
        values = complete[["a", "b"]]
        chance = np.where(values > values.median(), 0.8, 0.2) if "probit" in variant else 0.5
        frame = complete.copy()
        frame[["a", "b"]] = values.mask(np.random.default_rng(100 + i).random((80, 2)) < chance)
        out[variant] = panel._prepared(frame, ["a", "b"], []), complete
    return out


def _fabricate(study: Study, root: Path, delta: Delta) -> tuple[dict[str, tuple[PreparedDataset, pd.DataFrame]], dict[tuple[str, str, int, int], tuple[float, float]]]:
    """Every file of the study, each fill the truth plus ``delta`` complete-table standard deviations; and the biases in
    both units worked out here by hand, mean/mode's included."""
    tables, expected = _fake_tables(study), {}
    names = ("b2", *(m for m in CLASSICS if m != "mean_mode"), *study.rivals)
    for variant, (prepared, complete) in tables.items():
        for seed in SEEDS:
            item = Item(variant, seed, block_of(variant))
            run = root / arm_of(variant) / item.name / "results" / variant / "20261223_000000"
            (run / "metrics").mkdir(parents=True)
            (run / "imputation").mkdir()
            (run / "metrics" / "cv_summary.json").write_text("{}")
            (run / "metrics" / "per_column_imputation.csv").write_text("fold,column,population,metric,value\n")
            raw: list[dict[str, float]] = []
            records: dict[str, list[dict[str, object]]] = {m: [] for m in study.rivals}
            for k, split in enumerate(build_folds(prepared.frame, "class", 5, seed), start=1):
                train, test = (prepared.frame[["a", "b"]].to_numpy()[np.asarray(i)] for i in (split.train_indices, split.test_indices))
                whole_train, whole_test = (complete[["a", "b"]].to_numpy()[np.asarray(i)] for i in (split.train_indices, split.test_indices))
                mean, sd, unit = np.nanmean(train, axis=0), np.nanstd(train, axis=0), np.std(whole_train, axis=0)
                rows, cols = np.nonzero(np.isnan(test))
                cells = pd.DataFrame({"row": rows, "column": np.array(["a", "b"])[cols], "kind": NUMERICAL,
                                      "actual": ((whole_test[rows, cols] - mean[cols]) / sd[cols]).astype(np.float32).astype(float)})
                naive: dict[str, float | str] = {"a": 0.0, "b": 0.0}
                fills = {m: (whole_test[rows, cols] + delta(m, variant, seed, k) * unit[cols] - mean[cols]) / sd[cols] for m in names}
                for m in names:
                    d = delta(m, variant, seed, k)
                    expected[m, variant, seed, k] = d, d * float(np.mean(unit / sd))
                below = np.array([mean[c] - whole_test[rows[cols == c], c].mean() for c in (0, 1)])
                expected["mean_mode", variant, seed, k] = float(np.mean(below / unit)), float(np.mean(below / sd))
                fills["mean_mode"] = np.zeros(len(cells))
                scores = {m: score_cells(cells.assign(imputed=f), naive).metrics for m, f in fills.items()}
                cells.assign(population="induced", imputed=fills["b2"]).to_csv(run / "imputation" / f"imputation_fold_{k}_cells.csv", index=False)
                raw.append({"fold": k, **{f"impute/induced/{x}": v for x, v in scores["b2"].items()},
                            **{f"impute/induced/baseline/{m}/{x}": v for m in CLASSICS for x, v in scores[m].items()}})
                new = variant in E251
                for methods, directory in ((names[1:len(CLASSICS)], root / ("e251-classics/fills" if new else "e238-panel/classics/fills")),
                                           *(((m,), root / "e251-tabpfn/tabpfn/fills" if new else panel.fills_candidates(m, item, root)[0]) for m in study.rivals)):
                    directory.mkdir(parents=True, exist_ok=True)
                    cells.assign(fold=k, **{m: fills[m] for m in methods}).sample(frac=1.0, random_state=k).to_csv(
                        directory / f"{item.name}_fold{k}.csv", index=False)
                for m in study.rivals:
                    records[m].append({"variant": variant, "seed": seed, "fold": k, f"impute/induced/baseline/{m}/impute_score": scores[m]["impute_score"]})
            pd.DataFrame(raw).to_csv(raw_path(run), index=False)
            for m, lines in records.items():
                path = record_path(m, item, root)
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(lines).to_csv(path, index=False)
    return tables, expected


def _moved(b2: Sequence[float], **others: Sequence[float]) -> pd.DataFrame:
    """A hand-made ``shifts`` frame of 15 fold pairs."""
    return pd.concat([pd.DataFrame({"method": m, "seed": np.repeat(SEEDS, 5), "fold": np.tile(FOLDS, 3), "std": values, "old": values})
                      for m, values in {"b2": b2, **others}.items()], ignore_index=True)


WAVE = 0.01 * np.array([-1.0, 1.0, -1.0, 1.0, 0.0])  # one seed's five folds, the same on every seed


def _between(narrow: float, wide: float) -> float:
    """A mean difference between the 95% margins, at these two ratios, of WAVE over three seeds (t 0.975 at 14 df = 2.1448)."""
    return float(np.tile(WAVE, 3).std(ddof=1) * 2.1448 * (np.sqrt(1 / 15 + narrow) + np.sqrt(1 / 15 + wide)) / 2)


def _rule_checks() -> None:
    cases = {(3, 2, 0, 3): "supported", (4, 4, 0, 3): "supported", (3, 2, 1, 3): "supported", (2, 2, 0, 3): "mixed", (3, 1, 0, 3): "mixed",
             (0, 0, 1, 3): "mixed", (0, 0, 2, 3): "refuted", (3, 2, 2, 3): "refuted", (4, 2, 1, 4): "supported", (3, 3, 0, 4): "mixed",
             (5, 1, 0, 4): "mixed", (0, 0, 2, 4): "refuted"}
    assert {c: shift_call(*c) for c in cases} == cases
    assert [STUDIES[s].first_needed for s in ("s1", "s4")] == [3, 4] and [len(STUDIES[s].pairs) for s in ("s1", "s4")] == [4, 5]
    assert set(STUDIES["s4"].variants) - E251 == {"biodeg_20nan", "vehicle_20nan", "biodeg_60nan", "biodeg_probit_60nan"} and len(E251) == 11
    assert not E251 & set(STUDIES["s1"].variants) and E251 < set(STUDIES["s4"].variants)
    wave = np.tile(WAVE, 3)
    ones = np.ones(15)
    # Absolute values: +0.1 moves less than -0.2; the rival at +0.05 less than both. B2's 0.1 - 0.2 lies below 0.
    s = standing(_moved(list(0.1 * ones), ice=list(-0.2 * ones), hgb=list(0.3 * ones)), ("hgb", "ice"))
    assert (s.best, s.rank, set(s.calls.values())) == ("ice", 1, {"separated"}) and np.allclose(s.interval, -0.1), s
    s = standing(_moved(list(-0.4 * ones), ice=list(-0.2 * ones), hgb=list(0.3 * ones)), ("hgb", "ice"))
    assert (s.best, s.rank, set(s.calls.values())) == ("ice", 3, {"behind"}) and np.allclose(s.interval, 0.2), s
    assert standing(_moved(list(0.2 * ones), ice=list(-0.2 * ones)), ("ice",)).rank == 2  # a tie is not first
    # Folds that cross zero: the difference follows the means (0.06 - 0.2), not the fold-by-fold absolute shifts (0.46 - 0.2).
    s = standing(_moved(list(np.tile([-0.5, 0.5, -0.5, 0.5, -0.3], 3)), ice=list(-0.2 * ones)), ("ice",))
    assert s.rank == 1 and s.calls[NB] == "neither" and np.isclose(s.b2, 0.06) and np.isclose(s.interval[0], 0.06 - 0.2), s
    # Behind a classic that is not the best one: the best is too noisy to tell from B2, the second is not.
    noisy = 0.05 + 10 * wave / wave.std(ddof=1)
    s = standing(_moved(list(-0.3 * ones), ice=list(noisy), hgb=list(0.1 * ones), knn5=list(0.4 * ones)), ("knn5", "hgb", "ice"))
    assert (s.best, s.rank, s.calls[NB], s.ahead) == ("ice", 3, "behind", ("hgb",)) and np.isclose(s.interval[0], 0.25), s
    # First, clear of the last but not of the second: not separated.
    s = standing(_moved(list(0.01 * ones), ice=list(noisy), hgb=list(0.1 * ones)), ("hgb", "ice"))
    assert (s.best, s.rank, s.calls[NB], s.ahead) == ("ice", 1, "neither", ()), s
    # A difference between the 1/4 and the 2/7 margins: separated by the first only; the call follows it.
    gap = _between(1 / 4, 2 / 7)
    s = standing(_moved(list(1 - gap + wave), ice=list(ones)), ("ice",))
    assert verdict_of(STUDIES["s1"], [s] * 4) == ("supported", "first on 4, separated on 4, behind on 0 of 4")
    assert list(s.calls.values()) == ["separated", "neither", "separated"] and list(s.calls) == ["NB 1/4", "NB 2/7", "old t"], s
    assert np.isclose(s.interval[2], -gap + wave.std(ddof=1) * 2.1448 * np.sqrt(1 / 15 + 1 / 4), atol=1e-6), s
    s = standing(_moved(list(1 + gap + wave), ice=list(ones)), ("ice",))
    assert list(s.calls.values()) == ["behind", "neither", "behind"], s
    assert verdict_of(STUDIES["s1"], [s] * 4) == ("refuted", "first on 0, separated on 0, behind on 4 of 4")
    # Between the older t's margin and the 1/4 one: only the older rule separates, and it carries no call.
    s = standing(_moved(list(1 - _between(0, 1 / 4) + wave), ice=list(ones)), ("ice",))
    assert list(s.calls.values()) == ["neither", "neither", "separated"], s
    assert verdict_of(STUDIES["s1"], [s] * 4) == ("mixed", "first on 4, separated on 0, behind on 0 of 4")


SHIFT = {"b2": -0.1, "knn5": -0.2, "knn10": -0.35, "hgb": -0.4, "lgbm": 0.45, "missforest": -0.5, "ice": -0.55, "softimpute": 0.6, "condexp": -0.7,
         "tabpfn": 0.05, "remasker": -0.15, "macode": -0.25}
STEEPER = {"0p25": 0.1, "1p0": -0.1, "2p0": -0.2}  # what condexp's shift gains at the slopes other than 0.5


def _delta(method: str, variant: str, seed: int, fold: int) -> float:
    """B2 moves by -0.1 (separated from kNN-5's -0.2), except on two tables: noisily on pendigits and kc2, and most on letter."""
    if "probit" not in variant:
        return BASE
    if method == "condexp":
        return BASE + SHIFT[method] + next((by for slope, by in STEEPER.items() if f"probit{slope}_" in variant), 0.0)
    if method == "b2" and table_of(variant) in ("pendigits", "kc2"):
        return BASE - 0.12 + (0.17 if (seed + fold) % 2 == 0 else -0.17)
    return float(BASE + (-0.9 if method == "b2" and table_of(variant) in ("letter", "spambase") else SHIFT[method] - (0.001 * fold if method == "b2" else 0.0)))


def _biases(results: Sequence[Result]) -> pd.DataFrame:
    return pd.DataFrame([row for r in results for row in r.rows])


def _section(text: str, start: str, end: str) -> str:
    return text.split(start)[1].split(end)[0]


def _study_checks(study: Study, processes: int) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        text, code = read(study, root, "# empty", processes)
        assert code == 3 and "NOT READ" in text and "## 1." not in text and f"| 0 / {3 * len(study.variants)} |" in text, text
        tables, expected = _fabricate(study, root, _delta)
        covered, tasks = coverage(study, root, tables)
        results = run_tasks(tasks, processes)
        text, code = assemble(study, tasks, results, covered, "# selftest")
        assert code == 0, text
        if not study.probit:  # the whole path once, on the smaller study
            assert read(study, root, "# selftest", processes, tables) == (text.replace(covered, f"## Coverage\n\n{covered}"), 0)
        biases = _biases(results)
        # Both units against the biases worked out by hand in _fabricate, for every method, variant, seed and fold.
        assert len(biases) == len(expected) == 15 * len(study.variants) * (len(CLASSICS) + 1 + len(study.rivals))
        by_hand = np.array([expected[m, v, s, f] for m, v, s, f in zip(biases["method"], biases["variant"], biases["seed"], biases["fold"])])
        assert np.allclose(biases[["std", "old"]].to_numpy(dtype=float), by_hand, atol=1e-6)
        assert not np.allclose(by_hand[:, 0], by_hand[:, 1], atol=1e-2)  # the two units do differ here
        naive = biases[(biases["method"] == "mean_mode") & biases["variant"].str.contains("probit")]
        assert (naive["std"] < 0).mean() > 0.9  # MNAR hides large values, so the mean falls below them
        call, counted = verdict_of(study, [standing(shifts(biases, p), CLASSICS) for p in study.pairs])
        if study.probit:  # 5 pairs: first on biodeg, vehicle and kc2 twice; spambase behind
            assert (call, counted) == ("supported", "first on 4, separated on 2, behind on 1 of 5"), (call, counted)
        else:  # first on biodeg, vehicle and pendigits; letter behind
            assert (call, counted) == ("supported", "first on 3, separated on 2, behind on 1 of 4"), (call, counted)
        assert f"**Call (NB 1/4): SUPPORTED, {counted}**" in text, text
        head = _section(text, f"### {study.pairs[0][0]} − ", "\n### ") if len(study.pairs) > 1 else ""
        # B2: the mean of -0.1 - 0.001 k over k = 1..5 is -0.103; TabPFN v2 at +0.05 moves less; all below 0.3 under MCAR.
        assert "| 1 | TabPFN v2 | 15 | +0.0500 | 0.0500 | +0.3000 | +0.3500 | +0.0530 [" in head, head
        assert "| 2 | B2 | 15 | -0.1030 | 0.1030 | +0.3000 | +0.1970 | — |" in head and "| kNN-5 | 15 | -0.2000 | 0.2000 | +0.3000 | +0.1000 | -0.0970 [" in head, head
        assert f"| {study.pairs[0][0]} − {study.pairs[0][1]} | TabPFN v2 | 2 | 0.1030 | 0.0500 | +0.0530 [" in _section(text, "### 1.2", "## 2."), text
        # The share of columns: condexp's MNAR bias is 0.3 - 0.7 on both columns, all below; its MCAR bias is above.
        assert next(line for line in head.splitlines() if "| condexp |" in line).endswith("| 0% | 100% |"), head
        # The same biases with B2's and condexp's names swapped: B2 is behind the best everywhere.
        swapped = report(study, biases.assign(method=biases["method"].replace({"b2": "condexp", "condexp": "b2"})))
        assert f"**Call (NB 1/4): REFUTED, first on 0, separated on 0, behind on {len(study.pairs)} of {len(study.pairs)}**" in swapped, swapped
        # The older unit's first pair, from the biases worked out by hand.
        a, b = study.pairs[0]
        old = {m: np.array([expected[m, a, s, k][1] - expected[m, b, s, k][1] for s in SEEDS for k in FOLDS]) for m in ("b2", *CLASSICS)}
        best = min(CLASSICS, key=lambda m: abs(old[m].mean()))
        assert (f"| {LABEL[best]} | 1 | {abs(old['b2'].mean()):.4f} | {abs(old[best].mean()):.4f} | {abs(old['b2'].mean()) - abs(old[best].mean()):+.4f} ["
                in _section(text, "### 1.1", "### 1.2").splitlines()[4]), text
        # Mean/mode is one of the nine: with kNN-5's biases it is the best classic.
        renamed = report(study, biases.assign(method=biases["method"].replace({"knn5": "mean_mode", "mean_mode": "knn5"})))
        assert f"| {a} − {b} | mean/mode | 1 |" in _section(renamed, "## 1.", "### 1.1"), renamed
        # Only one table separated: mixed.
        damped = biases.copy()
        target = (damped["method"] == "knn5") & (damped["variant"] == study.pairs[1][0])
        damped.loc[target, "std"] = BASE + 0.103 * (-1) ** np.arange(int(target.sum()))
        assert "**Call (NB 1/4): MIXED" in report(study, damped)
        if study.slopes:
            table = _section(text, "## 3.", "### Slope")
            assert "| condexp | -0.6000 | -0.7000 | -0.8000 | -0.9000 |" in table and "| B2's rank with the nine classics | 1 | 1 | 1 | 1 |" in table, table
            assert "slope 0.25 | slope 0.5 | slope 1 | slope 2" in table and table.count("kNN-5, separated") == 4, table
        if study.probit:
            _secondary_checks(study, tasks, text)
        _refusal_checks(study, root, tables, tasks, results, processes)


def _secondary_checks(study: Study, tasks: Sequence[Task], text: str) -> None:
    # B2's MNAR bias is about 0.2 against kNN-5's 0.1 and LightGBM's 0.75: worse than bar on impute_score where it moves least.
    shown = _section(text, "### B2 against bar", "### B2 against TabPFN v2")
    for variant in study.probit:
        raws = [pd.read_csv(raw_path(t.run)) for t in tasks if t.item.variant == variant]
        ours = np.mean([raw[SCORE].mean() for raw in raws])
        bar = np.mean([min(raw[f"impute/induced/baseline/{m}/impute_score"].mean() for m in WEAK) for raw in raws])
        assert f"| {variant} | 15 | {ours:.4f} | {bar:.4f} | {ours / bar - 1:+.1%} |" in shown, (variant, shown)
    assert "Call, B2 against bar (NB 1/4): REFUTED" in shown and "Descriptive, no call: better / none / worse" in text, shown
    kept = {t.run: raw_path(t.run).read_bytes() for t in tasks}
    weak = [f"impute/induced/baseline/{m}/impute_score" for m in WEAK]
    # B2 minus the bar's five members on the first ``lifted`` variants, and 10 on the others. The last two sit between two
    # rules' margins: the call follows NB 1/4, not NB 2/7 and not the older t.
    for lifted, minus, expected in ((5, -20.0, "SUPPORTED, better / none / worse 5 / 0 / 0"), (3, -20.0, "MIXED, better / none / worse 3 / 0 / 2"),
                                    (5, WAVE - _between(1 / 4, 2 / 7), "SUPPORTED, better / none / worse 5 / 0 / 0"),
                                    (5, WAVE - _between(0, 1 / 4), "MIXED, better / none / worse 0 / 5 / 0")):
        for t in tasks:
            raw = pd.read_csv(raw_path(t.run))
            raw = raw.assign(**dict.fromkeys(weak, raw[SCORE] - (minus if t.item.variant in study.probit[:lifted] else 10.0)))
            raw.to_csv(raw_path(t.run), index=False)
        beside, problems = secondary(study, tasks)
        assert not problems and f"Call, B2 against bar (NB 1/4): {expected}" in beside, beside
    raw.assign(**{SCORE: np.nan}).to_csv(raw_path(next(t.run for t in tasks if t.item.variant == study.probit[0])), index=False)
    assert secondary(study, tasks) == ("", [f"{study.probit[0]}: an impute_score of B2 or bar is not finite"])
    for run, content in kept.items():
        raw_path(run).write_bytes(content)


def _refusal_checks(study: Study, root: Path, tables: Tables, tasks: Sequence[Task], results: list[Result], processes: int) -> None:
    last = tasks[-1]
    classics = last.fills["knn5"] / f"{last.item.name}_fold2.csv"
    ledger = last.run / "imputation" / "imputation_fold_3_cells.csv"
    partner = next(t for t in tasks if t.item.variant == study.pairs[0][1])
    rival = study.rivals[-1]
    for path, needle in ((classics, f"kNN-5 fills {last.item.name}"), (ledger, f"B2 {last.item.name}"), (last.records[rival], f"{LABEL[rival]} record {last.item.name}"),
                         (last.fills[rival] / f"{last.item.name}_fold5.csv", f"{LABEL[rival]} fills {last.item.name}"),
                         (partner.run / "metrics" / "cv_summary.json", f"B2 {partner.item.name}")):
        kept = path.read_bytes()
        path.unlink()
        text, code = read(study, root, "# selftest", processes, tables)
        path.write_bytes(kept)
        assert code == 3 and needle in text and "## 1." not in text and "0.1" not in text, (needle, text)

    def changed(path: Path, change: Callable[[pd.DataFrame], pd.DataFrame]) -> Result:
        kept = path.read_bytes()
        change(pd.read_csv(path)).to_csv(path, index=False)
        result = item_unit(last)
        path.write_bytes(kept)
        return result

    def lift(column: str, by: float) -> Callable[[pd.DataFrame], pd.DataFrame]:
        return lambda frame: frame.assign(**{column: frame[column] + by * (np.arange(len(frame)) == 1)})

    assert changed(ledger, lift("actual", 1e-3)).problems == [
        f"{last.item.name} fold 3: a cell's actual is not the complete table's value under this variant's fold scaler"]
    assert changed(ledger, lambda f: f.iloc[1:]).problems == [f"{last.item.name} fold 3: the ledger does not hold every gap of the test fold"]
    raw = raw_path(last.run)
    assert changed(raw, lift("impute/induced/baseline/mean_mode/rmse_num_z", 1e-3)).problems == [f"{last.item.name} fold 2: the mean/mode's RMSE is not the run's"]
    assert changed(raw, lift(SCORE, 0.1)).problems == [f"{last.item.name}: B2's own ledger does not rescore to its record"]
    flagged = changed(raw, lift("impute/induced/baseline/ice/impute_score", 1e-4))
    assert {g.method: g.verdict for g in flagged.gates if g.verdict != "ok"} == {"ice": "flagged"} and not flagged.problems
    assert sum(r["method"] == "ice" for r in flagged.rows) == 5
    # An excluded fill (either check, any fold) leaves its method's shifts on that seed only, on both sides of the pair.
    for result in (changed(raw, lift("impute/induced/baseline/ice/impute_score", 0.1)), changed(classics, lift("actual", 1e-3))):
        gone = {g.method for g in result.gates if g.verdict == "excluded"}
        assert gone == ({"ice"} if len(gone) == 1 else set(CLASSICS) - {"mean_mode"}) and not result.problems, gone
        assert not gone & {str(r["method"]) for r in result.rows}
        pair = next(p for p in (*study.pairs, *(q for _, q in study.slopes)) if last.item.variant in p)
        moved = shifts(_biases([*(r for r in results if r.item != last.item), result]), pair)
        assert (moved["method"] == "ice").sum() == 10 and (moved["method"] == "b2").sum() == 15
        assert len(excess(moved, "ice", "std")) == 10
    # Partners must share their training rows.
    assert pair_problems(study, results) == []
    first = next(r for r in results if r.item.variant == study.pairs[0][0])
    train, test, spread = first.split[4]
    first.split[4] = np.roll(train, 1), test, spread
    assert pair_problems(study, results) == [f"{study.pairs[0][0]} and {study.pairs[0][1]}, s{first.item.seed} fold 4: the training rows, the test rows or the divisor differ"]
    last_result = next(r for r in results if r.item == last.item)
    last_result.problems.append("a fold off its run")
    text, code = assemble(study, tasks, results, "", "# selftest")
    assert code == 1 and "NOT READ: 2 failed checks" in text and "- a fold off its run" in text and "## 1." not in text, text


def selftest(processes: int = 2) -> None:
    _rule_checks()
    for study in STUDIES.values():
        _study_checks(study, processes)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", nargs="?", choices=tuple(STUDIES))
    parser.add_argument("mode", nargs="?", choices=("coverage", "read"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the explore directory (B2 arms, records, fills)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    if args.study is None or args.mode is None:
        parser.error("s1 or s4, then coverage or read; or --selftest")
    study = STUDIES[args.study]
    if args.mode == "coverage":
        text, tasks = coverage(study, args.root)
        print(text)
        sys.exit(0 if tasks else 3)
    head, refused = panel.provenance(sys.argv if argv is None else ["e244_read.py", *argv])
    if not refused and subprocess.run(["git", "status", "--porcelain", "--", __file__], cwd=REPO, capture_output=True, text=True, check=True).stdout:
        refused = "this reader is not committed"  # the panel's check does not see a new, untracked file
    if refused:
        sys.exit(f"read refused: {refused}")
    text, code = read(study, args.root, f"# {study.title}\n\n{head.split(chr(10) * 2, 1)[1]}", panel.PROCESSES)
    print(text, end="")
    sys.exit(code)


if __name__ == "__main__":
    main()

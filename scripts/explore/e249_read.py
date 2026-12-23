"""B2 off MCAR (ticket imputation-protocol/125 and its amendment of 2026-12-23): E249 (X30 / S5) and E250 (X32).

    uv run --python 3.11 python -B scripts/explore/e249_read.py e249 coverage|read [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e249_read.py e250 coverage|read [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e249_read.py --selftest

Run from the checkout root. ``coverage`` counts files, folds and headers, no score, and exits 3 while anything the study
needs is missing, or while a B2 cell's last status is a start or a FAILED. ``read`` prints Markdown, the same coverage first and nothing else while incomplete (exit 3). It refuses
to run while this file or the tracked code under ``scripts/`` and ``src/`` differs from the commit, and prints no score
(exit 1) when a check fails: a non-finite score, mean/mode of an offline CSV off the B2 run's (rel 1e-6), a tuned file off
E241's checks, or, in E249, test folds that are not the same rows on both variants of a table (rebuilt from the tables,
and each run's ledger must hold exactly the gaps of its rebuilt fold). ``PANEL_PROCESSES`` (default 8) workers rebuild
the folds, one BLAS thread each.

E249, per table, paired on (seed, fold): (B2 - opponent) on ``marf_60nan`` minus the same on ``marfctl_60nan``, in
``impute_score``; above 0, B2's standing is worse under MAR. Opponents are ``report_common``'s, chosen per run (variant,
seed) on the five-fold mean, so separately in each variant. Primary ``strong`` (missForest, condexp, SoftImpute, ICE,
TabPFN v2), secondary ``bar``: supported (MAR costs ground) if worse on at least 2 tables and better on none; no cost
detected (low power) if worse on none; mixed otherwise; never "refuted". Beside, no call: ``strong_live``, TabPFN v2 and
the tuned bars of E241 (oracle, masked).

E250, B2 against ``bar``, ``strong_live`` and TabPFN v2 on the four ``probit_80nan``: E236's tally rule on
``impute_score``, one call per opponent; MAE beside.

Nadeau-Bengio 95% at 1/4 carries every call; 2/7 and the older t rule stand beside. Lower is better everywhere.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # before numpy and e238_panel load; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")
    os.environ.setdefault("PANEL_PROCESSES", "8")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.report_common import opponent, table_of  # noqa: E402
from scripts.explore import e238_panel as panel  # noqa: E402
from scripts.explore.e236_read import SECONDARY, SEEDS, last_status, level_of, read_offline, run_rows, tabpfn_mismatches, tally_call  # noqa: E402
from scripts.explore.e238_panel import CLASSICS, FOLDS, Item  # noqa: E402
from scripts.explore.e241_read import FAMILIES, FLAG, PRIMARY_RULE, RULES, STEM, TUNED, tuned_bar  # noqa: E402
from scripts.explore.e241_read import problems as tuned_problems  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.training.data import build_folds  # noqa: E402
from src.training.types import PreparedDataset  # noqa: E402

MAR, CONTROL, MNAR = "marf_60nan", "marfctl_60nan", "probit_80nan"
LEVELS = {"e249": (MAR, CONTROL), "e250": (MNAR,)}
TITLE = {"e249": "E249 · X30 (S5): is the MAR result the mechanism or the columns? (ticket 125)",
         "e250": "E250 · X32: B2 under MNAR at 80nan (ticket 125)"}
B2_ARM = {MAR: "e237-b3-b2", CONTROL: "e249-b2", MNAR: "e250-b2"}
TUNED_ARM = {MAR: "e241-tuned", CONTROL: "e249-tuned"}
OPPONENTS = {"e249": ("strong", "bar", "strong_live", "tabpfn", "oracle", "masked"), "e250": ("bar", "strong_live", "tabpfn")}
LABEL = {"strong": "`strong`", "bar": "`bar`", "strong_live": "`strong_live`", "tabpfn": "TabPFN v2", "oracle": "tuned bar (oracle)",
         "masked": "tuned bar (masked)"}
METRICS = ("impute_score", "mae_num_z")
RUN = "impute/induced"
Frames = dict[str, pd.DataFrame]  # variant -> one row per (seed, fold)
Runs = Mapping[tuple[str, int], Path]  # (variant, seed) -> its B2 run
Tables = Mapping[str, PreparedDataset]  # the selftest's


def variants_of(study: str) -> list[str]:
    return [f"{table}_{level}" for level in LEVELS[study] for table in SECONDARY]


def tabpfn_directory(variant: str, root: Path) -> Path:
    if level_of(variant) == MAR:
        return panel.record_path("tabpfn", Item(variant, SEEDS[0], 3), root).parent
    return root / B2_ARM[level_of(variant)].replace("-b2", "-tabpfn") / "tabpfn"


def tuned_directory(variant: str, root: Path) -> Path:
    return root / TUNED_ARM[level_of(variant)] / "csv"


def coverage(study: str, root: Path) -> tuple[str, Runs | None]:
    """Items expected and found per source, and the runs; None while anything is missing. Reads no score."""
    rows, missing = [], []
    runs: dict[tuple[str, int], Path] = {}
    for level in LEVELS[study]:
        items = [Item(f"{table}_{level}", seed, 3) for table in SECONDARY for seed in SEEDS]
        found, status = finished_runs(root, B2_ARM[level]), last_status(root, B2_ARM[level])
        runs |= {(i.variant, i.seed): found[(i.variant, i.seed)] for i in items if (i.variant, i.seed) in found}

        def has_run(item: Item) -> bool:
            run = runs.get((item.variant, item.seed))
            return run is not None and status.get(item.name, "done") == "done" and panel.b2_complete(run, item) and all(panel._folds_complete(
                run / "metrics" / "raw_fold_metrics.csv", f"{STEM}/{name}/impute_score") for name in CLASSICS)

        def has_tabpfn(item: Item) -> bool:
            return panel._folds_complete(tabpfn_directory(item.variant, root) / f"{item.name}.csv", f"{STEM}/tabpfn/impute_score")

        def has_tuned(item: Item) -> bool:
            return panel._folds_complete(tuned_directory(item.variant, root) / f"{item.name}.csv", f"{STEM}/tuned_bar/impute_score")

        first = items[0].variant
        sources: list[tuple[str, Path, Callable[[Item], bool]]] = [
            ("B2 and the nine live baselines", root / B2_ARM[level], has_run), ("TabPFN v2", tabpfn_directory(first, root), has_tabpfn)]
        if study == "e249":
            sources.append(("tuned bars", tuned_directory(first, root), has_tuned))
        for name, directory, complete in sources:
            absent = [f"{name} {item.name}" for item in items if not complete(item)]
            rows.append([level, name, f"`{directory.relative_to(root)}`", f"{len(items) - len(absent)} / {len(items)}"])
            missing += absent
    text = markdown(["level", "source", "directory", "items with five folds (found / expected)"], rows)
    if missing:
        return f"{text}\n\n**Incomplete: {len(missing)} missing.** " + ", ".join(missing) + ".", None
    return text, runs


def fold_problems(table: str, seed: int, runs: tuple[Path, Path], tables: Tables | None) -> list[str]:
    """Why the two variants' runs cannot be paired by fold; empty when every test fold is the same rows on both."""
    names = [f"{table}_{level}" for level in LEVELS["e249"]]
    a, b = (panel.load(name) if tables is None else tables[name] for name in names)
    assert a.raw_numerical is not None and b.raw_numerical is not None and not a.categorical_columns  # the four tables are numerical
    x, y = a.raw_numerical, b.raw_numerical
    same = (list(x) == list(y) and len(x) == len(y) and np.array_equal(a.frame[a.label_column], b.frame[b.label_column])
            and bool(((x == y) | x.isna() | y.isna()).to_numpy().all()))
    if not same:
        return [f"{table} s{seed}: the two variants do not hold the same rows in the same order"]
    found = []
    splits = [build_folds(one.frame, one.label_column, len(FOLDS), seed) for one in (a, b)]
    for k, pair in enumerate(zip(*splits), start=1):
        if not np.array_equal(pair[0].test_indices, pair[1].test_indices):
            found.append(f"{table} s{seed} fold {k}: the test rows differ between the variants")
        for name, one, split, run in zip(names, (a, b), pair, runs):
            test = one.frame.drop(columns=[one.label_column]).iloc[np.asarray(split.test_indices)].reset_index(drop=True)
            cells = panel.read_ledger(run, k, "induced")
            why = panel.rebuild_problem(test, cells, "induced", one.numerical_columns)
            if why is None and (len(cells) != int(test.isna().to_numpy().sum()) or cells.duplicated(["row", "column"]).any()):
                why = "the ledger does not hold every gap of the rebuilt test fold once"
            if why is not None:
                found.append(f"{name}_s{seed} fold {k}: {why}")
    return found


def pairing_problems(runs: Runs, processes: int, tables: Tables | None) -> list[str]:
    work = [(t, s, (runs[(f"{t}_{MAR}", s)], runs[(f"{t}_{CONTROL}", s)]), tables) for t in SECONDARY for s in SEEDS]
    if processes <= 1:
        return [line for one in work for line in fold_problems(*one)]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        return [line for lines in pool.map(fold_problems, *zip(*work)) for line in lines]


def variant_frame(variant: str, runs: Runs, offline: pd.DataFrame, tuned: pd.DataFrame | None) -> pd.DataFrame:
    """One row per (seed, fold): ``<source>/<metric>`` for B2 (``model``), its mean/mode and every opponent, and
    ``<opponent>/member``, the baseline it chose on that run."""
    parts = []
    for seed in SEEDS:
        raw = pd.read_csv(runs[(variant, seed)] / "metrics" / "raw_fold_metrics.csv").astype({"fold": int})
        theirs = offline.loc[offline["seed"] == seed, ["fold", *(f"{STEM}/tabpfn/{metric}" for metric in METRICS)]]
        raw = raw.merge(theirs, on="fold", validate="one_to_one")  # what report_common's strong is defined on
        rows = run_rows(raw, seed, {})
        for name in ("strong", "bar", "strong_live", "tabpfn"):
            member = opponent(raw, name)[0]
            rows[f"{name}/member"] = member
            for metric in METRICS:
                rows[f"{name}/{metric}"] = raw[f"{STEM}/{member}/{metric}"].to_numpy(dtype=float)
        parts.append(rows)
    frame = pd.concat(parts, ignore_index=True)
    for mode in TUNED if tuned is not None else ():
        assert tuned is not None  # narrows the type
        bar = tuned_bar(tuned, mode).rename(columns={"bar": f"{mode}/impute_score", "winner": f"{mode}/member"})
        frame = frame.merge(bar, on=["seed", "fold"], validate="one_to_one")
    return frame


def gather(study: str, root: Path, runs: Runs) -> tuple[Frames, list[str]]:
    """The frames, and every reason they may not be read."""
    variants, frames, found = variants_of(study), Frames(), []
    offline = {v: read_offline(tabpfn_directory(v, root), [v])[v] for v in variants}
    tuned = {v: read_offline(tuned_directory(v, root), [v])[v] for v in variants} if study == "e249" else {}
    grid = [(seed, fold) for seed in SEEDS for fold in FOLDS]
    for v in variants:
        for name, csv in (("TabPFN v2", offline[v]), *((("tuned bars", tuned[v]),) if v in tuned else ())):
            if sorted(zip(csv["seed"], csv["fold"])) != grid or (csv["variant"] != v).any():
                found.append(f"{v}: the {name} files do not hold their own variant, seeds and folds")
        scores = [pd.read_csv(runs[(v, seed)] / "metrics" / "raw_fold_metrics.csv") for seed in SEEDS]
        keys = [f"{stem}/{metric}" for stem in (RUN, *(f"{STEM}/{name}" for name in CLASSICS)) for metric in METRICS]
        # Before any choice: a mean that skips a NaN fold would pick the opponent on fewer folds.
        if not all(np.isfinite(raw.reindex(columns=keys).to_numpy(dtype=float)).all() for raw in scores):
            found.append(f"{v}: a B2 or live baseline score is missing or not finite")
        if not np.isfinite(offline[v].reindex(columns=[f"{STEM}/tabpfn/{metric}" for metric in METRICS]).to_numpy(dtype=float)).all():
            found.append(f"{v}: a TabPFN v2 score is missing or not finite")
    if found:
        return {}, found
    frames.update({v: variant_frame(v, runs, offline[v], None) for v in variants})
    found += [f"{v}, TabPFN v2's mean/mode: {why}" for v, why in tabpfn_mismatches({"B2": frames}, offline).items()]
    # Coverage counted the files, so E241's daemon status has nothing to add here.
    ended = {f"{v}_s{seed}": "done" for v in variants for seed in SEEDS}
    found += [f"{v}, tuned bars: {why}" for v, why in tuned_problems(list(tuned), frames, tuned, ended).items()] if tuned else []
    if found:
        return {}, found
    return (frames if not tuned else {v: variant_frame(v, runs, offline[v], tuned[v]) for v in variants}), []


# ---------------------------------------------------------------- the rules

def differences(frame: pd.DataFrame, against: str, metric: str = "impute_score") -> pd.DataFrame:
    """Per (seed, fold), ``diff``: B2 minus the opponent; below 0, B2 is better."""
    return frame[["seed", "fold"]].assign(diff=frame[f"model/{metric}"] - frame[f"{against}/{metric}"])


def contrast(frames: Frames, table: str, against: str) -> pd.DataFrame:
    """Per (seed, fold), ``diff``: B2 minus the opponent under MAR, minus the same under the control."""
    mar, control = (differences(frames[f"{table}_{level}"], against) for level in LEVELS["e249"])
    both = mar.merge(control, on=["seed", "fold"], suffixes=("_mar", "_control"), validate="one_to_one")
    assert len(both) == len(mar) == len(control)
    return both.assign(diff=both["diff_mar"] - both["diff_control"])


def mar_call(worse: int, better: int) -> str:
    """The amendment's rule for E249; there is no "refuted"."""
    if worse == 0:
        return "no cost detected (low power)"
    return "supported" if worse >= 2 and better == 0 else "mixed"


def tallies(folds: Sequence[pd.DataFrame]) -> dict[str, tuple[int, int, int]]:
    """Interval rule -> tables better / none / worse for B2."""
    calls = {rule: [judge(one) for one in folds] for rule, judge in RULES.items()}
    return {rule: (said.count("better"), said.count("none"), said.count("worse")) for rule, said in calls.items()}


def _count(tally: tuple[int, int, int]) -> str:
    return " / ".join(map(str, tally))


def _shown(folds: pd.DataFrame) -> str:
    mean, low, high = nadeau_bengio_interval(folds["diff"])
    return f"{mean:+.4f} [{low:+.4f}, {high:+.4f}] {RULES[PRIMARY_RULE](folds)}"


def levels_table(study: str, frames: Frames, metric: str) -> str:
    """Means over the 15 folds; on ``impute_score``, the member each opponent chose on seeds 7001, 7002, 7003."""
    rows = []
    for variant, frame in frames.items():
        cells = []
        for name in OPPONENTS[study]:
            members = "" if name == "tabpfn" else f" ({', '.join(frame.groupby('seed')[f'{name}/member'].first())})"
            cells.append(f"{frame[f'{name}/{metric}'].mean():.4f}" + (members if metric == "impute_score" else ""))
        rows.append([variant, f"{frame[f'model/{metric}'].mean():.4f}", *cells])
    return markdown(["variant", "B2", *(LABEL[name] for name in OPPONENTS[study])], rows)


def render_e249(frames: Frames) -> str:
    folds = {name: {table: contrast(frames, table, name) for table in SECONDARY} for name in OPPONENTS["e249"]}
    counted = {name: tallies(list(by.values())) for name, by in folds.items()}
    said = {}
    for name in ("strong", "bar"):
        better, none, worse = counted[name][PRIMARY_RULE]
        said[name] = f"{mar_call(worse, better).upper()}, tables worse / none / better {worse} / {none} / {better}"
    return "\n\n".join([
        "## 1. Calls",
        f"- **Primary, B2 − `strong`: {said['strong']}**\n- **Secondary, B2 − `bar`: {said['bar']}**\n"
        f"- Quantity: (B2 − opponent) on `{MAR}` minus the same on `{CONTROL}`, `impute_score`, paired on (seed, fold); above 0 "
        "(worse), MAR costs B2 ground.\n- Rule (amendment of 2026-12-23 02:07 GMT-3): supported, MAR costs ground, if worse on at least 2 tables "
        "and better on none; no cost detected (low power) if worse on none; mixed otherwise; there is no refuted.",
        f"## 2. The difference of differences per table (mean, Nadeau–Bengio 95% interval, {PRIMARY_RULE})",
        markdown(["opponent", *SECONDARY], [[LABEL[name], *(_shown(one) for one in by.values())] for name, by in folds.items()]),
        "## 3. Tables better / none / worse for B2 under MAR, by interval rule",
        f"Only {PRIMARY_RULE} on `strong` and `bar` carries a call.",
        markdown(["opponent", *RULES], [[LABEL[name], *map(_count, by.values())] for name, by in counted.items()]),
        "## 4. `impute_score` on each side, with the member chosen per seed", levels_table("e249", frames, "impute_score"),
    ])


def render_e250(frames: Frames) -> str:
    out = ["## 1. Calls"]
    folds = {(name, metric): [differences(frame, name, metric) for frame in frames.values()] for name in OPPONENTS["e250"] for metric in METRICS}
    counted = {key: tallies(by) for key, by in folds.items()}
    lines = []
    for name in OPPONENTS["e250"]:
        better, none, worse = counted[name, "impute_score"][PRIMARY_RULE]
        lines.append(f"- **B2 against {LABEL[name]}: {tally_call(better, worse, len(frames)).upper()}, tables better / none / worse "
                     f"{better} / {none} / {worse}**")
    out += ["\n".join([*lines, "- Rule: supported if better on at least half the variants and worse on at most 1; refuted if worse on more than it is "
                       "better on; mixed otherwise."])]
    for number, (metric, title) in enumerate(zip(METRICS, ("`impute_score`", "MAE (z), beside, no call")), start=2):
        rows = []
        for name in OPPONENTS["e250"]:
            gaps = [float(f[f"model/{metric}"].mean() / f[f"{name}/{metric}"].mean() - 1) for f in frames.values()]
            rows.append([LABEL[name], *map(_shown, folds[name, metric]), f"{np.median(gaps):+.1%}", *map(_count, counted[name, metric].values())])
        out += [f"## {number}. {title}", f"B2 − opponent per table (mean, Nadeau–Bengio 95% interval, {PRIMARY_RULE}); median over the tables of "
                "(B2 − opponent) / opponent; tables better / none / worse by interval rule.",
                markdown(["opponent", *map(table_of, frames), "median gap", *RULES], rows), levels_table("e250", frames, metric)]
    return "\n\n".join(out)


# ---------------------------------------------------------------- the read

def read(study: str, root: Path, header: str, processes: int, tables: Tables | None = None) -> tuple[str, int]:
    """The report and its exit code: 3 while a file is missing, 1 when a check fails (no score either way), 0 read."""
    text, runs = coverage(study, root)
    out = f"{header}\n\n## Coverage and checks\n\n{text}\n"
    if runs is None:
        return f"{out}\n**NOT READ:** no score is shown until every file is here.\n", 3
    frames, found = gather(study, root, runs)
    if study == "e249":
        found += pairing_problems(runs, processes, tables)
    if found:
        return f"{out}\n**NOT READ: {len(found)} checks failed.**\n\n" + "\n".join(f"- {line}" for line in found) + "\n", 1
    passed = "Every check passed: finite scores on 3 seeds by 5 folds; mean/mode equal to the B2 runs' (rel 1e-6)"
    passed += "; both variants of a table have the same test rows in every fold." if study == "e249" else "."
    return f"{out}\n{passed}\n\n{render_e249(frames) if study == 'e249' else render_e250(frames)}\n", 0


def refusal() -> tuple[str, str]:
    """``e238_panel.provenance``, which does not see this file while it is untracked, and that check."""
    head, refused = panel.provenance(sys.argv)
    status = subprocess.run(["git", "status", "--porcelain", "--", __file__], cwd=REPO, capture_output=True, text=True, check=True).stdout
    return head.split("\n\n", 1)[1], refused.replace("ticket 120", "ticket 125") or ("this reader is not committed" if status else "")


# ---------------------------------------------------------------- selftest: fabricated tables, runs and CSVs

# 12 of 15 folds at ±0.01: sd² = 12e-4 / 14, so the half-widths are 0.01117 (1/4), 0.01179 (2/7) and 0.00513 (old t).
WAVE = np.array([-0.01, 0.01, -0.01, 0.01, 0.0])
EDGE = 0.0115  # a mean that 1/4 separates from zero and 2/7 does not
SHIFT = {"vehicle": EDGE, "letter": 0.05, "biodeg": 0.0, "pendigits": 0.008}  # B2's loss under MAR
BAR_SHIFT = {"vehicle": 0.0615}  # the bar's, so (B2 - bar) moves by -0.05 on vehicle


def _designed(variant: str, seed: int) -> dict[str, float]:
    """Each method's mean ``impute_score``. Under the control missForest is the best strong member; under MAR TabPFN v2 is,
    and the best live one is ICE on seed 7002, missForest on the others."""
    table, level = table_of(variant), level_of(variant)
    live = {"mean_mode": 1.0, "knn5": 0.9, "knn10": 0.95, "hgb": 0.92, "lgbm": 0.93, "condexp": 0.8, "softimpute": 0.85}
    if level == CONTROL:
        return {**live, "b2": 0.5, "missforest": 0.6, "ice": 0.7, "tabpfn": 0.7, "masked": 0.7, "oracle": 0.5}
    if level == MAR:
        ice, forest = (0.65, 0.75) if seed == 7002 else (0.75, 0.65)
        return {**live, "knn5": 0.9 + BAR_SHIFT.get(table, 0.0), "knn10": 0.99, "hgb": 0.98, "lgbm": 0.99, "b2": 0.5 + SHIFT[table],
                "missforest": forest, "ice": ice, "tabpfn": 0.6, "masked": 0.7, "oracle": 0.56}
    # E250: against the bar 2 better, 1 worse; against strong_live 1 better, 0 worse; against TabPFN v2 1 better, 2 worse.
    b2 = {"vehicle": 0.7, "biodeg": 0.8, "pendigits": 0.9, "letter": 0.95}[table]
    return {**live, "b2": b2, "missforest": b2 + (0.05 if table == "vehicle" else 0.0), "ice": 0.99, "condexp": 0.99, "softimpute": 0.99,
            "tabpfn": b2 + {"vehicle": 0.1, "biodeg": -0.1, "pendigits": -EDGE, "letter": 0.0}[table]}


def _fabricate(root: Path) -> dict[str, PreparedDataset]:
    """Every file of both studies, and the E249 tables. MAE is 1.5 minus ``impute_score``, so it tells the reverse."""
    rng, tables = np.random.default_rng(0), {}
    for table in SECONDARY:
        complete = pd.DataFrame(rng.normal(size=(60, 2)), columns=["a", "b"])
        for level in (MAR, CONTROL, MNAR):
            numbers = complete.mask(rng.random((60, 2)) < 0.5)
            frame = numbers.assign(**{"class": np.arange(60) % 2})
            tables[f"{table}_{level}"] = panel._prepared(frame, ["a", "b"], [])
    for variant, prepared in tables.items():
        for seed in SEEDS:
            score = _designed(variant, seed)
            rows: dict[str, list[dict[str, object]]] = {name: [] for name in ("run", "tabpfn", "tuned")}
            run = root / B2_ARM[level_of(variant)] / f"{variant}_s{seed}" / "results" / variant / "20261223_000000"
            for part in ("metrics", "imputation"):
                (run / part).mkdir(parents=True)
            for name in ("cv_summary.json", "per_column_imputation.csv"):
                (run / "metrics" / name).write_text("{}")
            for k, split in enumerate(build_folds(prepared.frame, "class", 5, seed), start=1):
                gaps = prepared.frame[["a", "b"]].iloc[np.asarray(split.test_indices)].isna().to_numpy()
                row, col = np.nonzero(gaps)
                offset = k / 100 + (seed - 7002) / 50
                pd.DataFrame({"row": row, "column": np.array(["a", "b"])[col], "kind": "numerical", "population": "induced", "actual": 0.0,
                              "imputed": 0.0}).to_csv(run / "imputation" / f"imputation_fold_{k}_cells.csv", index=False)

                def keys(stem: str, value: float) -> dict[str, object]:
                    moved = value + offset  # each seed's and fold's own, which every difference cancels when paired on both
                    return {f"{stem}/impute_score": moved, f"{stem}/mae_num_z": 1.5 - moved}

                naive: dict[str, object] = {**keys(f"{STEM}/mean_mode", 1.0), f"{STEM}/mean_mode/rmse_num_z": 1 + k / 100 + seed / 1e6}
                noise = 0.0 if level_of(variant) == CONTROL else float(WAVE[k - 1])
                own: dict[str, object] = {"fold": k, **keys(RUN, score["b2"] + noise), **naive}
                for name in CLASSICS[1:]:
                    own |= keys(f"{STEM}/{name}", score[name])
                rows["run"].append(own)
                index: dict[str, object] = {"variant": variant, "seed": seed, "fold": k}
                rows["tabpfn"].append({**index, **naive, **keys(f"{STEM}/tabpfn", score["tabpfn"])})
                if "masked" in score:
                    tuned = {**index, **naive, FLAG: 1.0, f"{STEM}/tuned_bar/impute_score": score["oracle"] + offset}
                    for family, extra in zip(FAMILIES, (0.1, 0.0, 0.2)):
                        tuned |= {**keys(f"{STEM}/{family}_tuned", score["oracle"] + extra), **keys(f"{STEM}/{family}_tuned_masked", score["masked"] + extra)}
                    rows["tuned"].append(tuned)
            pd.DataFrame(rows["run"][::-1]).to_csv(run / "metrics" / "raw_fold_metrics.csv", index=False)  # folds out of order
            written = [(tabpfn_directory(variant, root), rows["tabpfn"])]
            if rows["tuned"]:
                written.append((tuned_directory(variant, root), rows["tuned"]))
            for directory, lines in written:
                directory.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(lines).to_csv(directory / f"{variant}_s{seed}.csv", index=False)
    return tables


def _rule_checks() -> None:
    wanted = {(0, 0): "no cost detected (low power)", (0, 4): "no cost detected (low power)", (1, 0): "mixed", (1, 3): "mixed", (2, 0): "supported",
              (2, 1): "mixed", (2, 2): "mixed", (3, 0): "supported", (3, 1): "mixed", (4, 0): "supported"}
    assert {pair: mar_call(*pair) for pair in wanted} == wanted
    tally = {(2, 0): "supported", (2, 1): "supported", (2, 2): "mixed", (1, 0): "mixed", (1, 1): "mixed", (0, 0): "mixed", (1, 2): "refuted",
             (0, 1): "refuted"}
    assert {pair: tally_call(*pair, 4) for pair in tally} == tally
    folds = pd.DataFrame({"seed": np.repeat(SEEDS, 5), "diff": np.tile(WAVE, 3)})
    said = {shift: [judge(folds.assign(diff=folds["diff"] + shift)) for judge in RULES.values()] for shift in (EDGE, -EDGE, 0.011, 0.005)}
    assert said == {EDGE: ["worse", "none", "worse"], -EDGE: ["better", "none", "better"], 0.011: ["none", "none", "worse"],
                    0.005: ["none", "none", "none"]}, said


def _has(text: str, *needles: str) -> None:
    for needle in needles:
        assert needle in text, (needle, text)


def _value_checks(root: Path, tables: Tables, processes: int) -> None:
    text, code = read("e249", root, "# t", processes, tables)
    assert code == 0, text
    assert text.index("## Coverage") < text.index("## 1. Calls")
    _has(text, "**Primary, B2 − `strong`: SUPPORTED, tables worse / none / better 2 / 2 / 0**",
         "**Secondary, B2 − `bar`: MIXED, tables worse / none / better 1 / 2 / 1**",
         # Columns pendigits, letter, vehicle, biodeg. strong is 0.6 on both sides, TabPFN v2 under MAR and missForest under the control.
         "| `strong` | +0.0080 [-0.0032, +0.0192] none | +0.0500 [+0.0388, +0.0612] worse | +0.0115 [+0.0003, +0.0227] worse | +0.0000 [-0.0112, +0.0112] none |",
         "| `bar` | +0.0080 [-0.0032, +0.0192] none | +0.0500 [+0.0388, +0.0612] worse | -0.0500 [-0.0612, -0.0388] better |",
         "| `strong_live` | -0.0420 [-0.0532, -0.0308] better | +0.0000 [-0.0112, +0.0112] none |",  # its level moves by +0.05
         "| TabPFN v2 | +0.1080 [", "| tuned bar (oracle) | -0.0520 [", "| tuned bar (masked) | +0.0080 [",
         "| `strong` | 0 / 2 / 2 | 0 / 3 / 1 | 0 / 1 / 3 |",
         # Fold levels average 0.03; the members per seed.
         "| vehicle_marf_60nan | 0.5415 | 0.6300 (tabpfn, tabpfn, tabpfn) | 0.9915 (knn5, knn5, knn5) | 0.6800 (missforest, ice, missforest) | 0.6300 |"
         " 0.5900 (hgb_tuned, hgb_tuned, hgb_tuned) | 0.7300 (hgb_tuned_masked, hgb_tuned_masked, hgb_tuned_masked) |",
         "| vehicle_marfctl_60nan | 0.5300 | 0.6300 (missforest, missforest, missforest) |")
    assert "REFUTED" not in text

    # The other branches, on the same frames with B2 moved under MAR.
    _, runs = coverage("e249", root)
    assert runs is not None
    frames, found = gather("e249", root, runs)
    assert not found
    for moves, call in (({"letter": -0.1, "vehicle": -0.1}, "NO COST DETECTED (LOW POWER), tables worse / none / better 0 / 2 / 2"),
                        ({"vehicle": -EDGE}, "MIXED, tables worse / none / better 1 / 3 / 0"),
                        ({"biodeg": -0.05}, "MIXED, tables worse / none / better 2 / 1 / 1")):
        moved = dict(frames)
        for table, by in moves.items():
            name = f"{table}_{MAR}"
            moved[name] = frames[name].assign(**{"model/impute_score": frames[name]["model/impute_score"] + by})
        _has(render_e249(moved), f"**Primary, B2 − `strong`: {call}**")
    # Pairs by (seed, fold), not by position.
    shuffled = {v: f.sample(frac=1.0, random_state=1) if v.endswith(CONTROL) else f for v, f in frames.items()}
    for table in SECONDARY:
        assert np.allclose(contrast(shuffled, table, "bar")["diff"], contrast(frames, table, "bar")["diff"], rtol=0, atol=1e-15)

    text, code = read("e250", root, "# t", processes)
    assert code == 0, text
    # bar is kNN-5 at 0.9 everywhere: B2 at 0.90, 0.95, 0.70, 0.80; median relative gap of 0, +5.4%, -21.5%, -10.8% (levels + 0.03).
    _has(text, "**B2 against `bar`: SUPPORTED, tables better / none / worse 2 / 1 / 1**",
         "**B2 against `strong_live`: MIXED, tables better / none / worse 1 / 3 / 0**",
         "**B2 against TabPFN v2: REFUTED, tables better / none / worse 1 / 1 / 2**",
         "| opponent | pendigits | letter | vehicle | biodeg | median gap |",
         "| TabPFN v2 | +0.0115 [+0.0003, +0.0227] worse | +0.0000 [-0.0112, +0.0112] none | -0.1000 [-0.1112, -0.0888] better | +0.1000 [+0.0888, +0.1112] worse |",
         "| -5.4% | 2 / 1 / 1 | 2 / 1 / 1 | 2 / 1 / 1 |", "| 1 / 1 / 2 | 1 / 2 / 1 | 1 / 1 / 2 |")
    beside = text[text.index("## 3. MAE"):]
    _has(beside, "| TabPFN v2 | -0.0115 [-0.0227, -0.0003] better |", "| 2 / 1 / 1 | 1 / 2 / 1 | 2 / 1 / 1 |", "| 1 / 1 / 2 | 1 / 1 / 2 | 1 / 1 / 2 |")


def _refusal_checks(root: Path, tables: dict[str, PreparedDataset], processes: int) -> None:
    def refused(study: str, code: int, *needles: str, using: Tables | None = None) -> None:
        text, got = read(study, root, "# t", processes, using or tables)
        assert got == code and "## 1." not in text and "B2 −" not in text and "impute_score" not in text, text
        _has(text, "NOT READ", *needles)

    def untouched(study: str) -> None:
        assert read(study, root, "# t", 1, tables)[1] == 0

    run = next((root / "e249-b2" / "letter_marfctl_60nan_s7002").glob("results/*/*"))
    raw = run / "metrics" / "raw_fold_metrics.csv"
    ledger = run / "imputation" / "imputation_fold_4_cells.csv"
    tabpfn = root / "e249-tabpfn" / "tabpfn" / "letter_marfctl_60nan_s7002.csv"
    tuned = root / "e249-tuned" / "csv" / "letter_marfctl_60nan_s7002.csv"
    old = root / "e236-offline" / "tabpfn" / "biodeg_marf_60nan_s7003.csv"
    old_tuned = root / "e241-tuned" / "csv" / "biodeg_marf_60nan_s7003.csv"
    newest = root / "e250-tabpfn" / "tabpfn" / "vehicle_probit_80nan_s7001.csv"
    newest_run = next((root / "e250-b2" / "vehicle_probit_80nan_s7001").glob("results/*/*/metrics/cv_summary.json"))

    # Missing: exit 3, and the other study is not held up by it.
    for study, path, needle in (("e249", raw.with_name("cv_summary.json"), "B2 and the nine live baselines letter_marfctl_60nan_s7002"),
                                ("e249", ledger, "B2 and the nine live baselines letter_marfctl_60nan_s7002"),
                                ("e249", tabpfn, "TabPFN v2 letter_marfctl_60nan_s7002"), ("e249", tuned, "tuned bars letter_marfctl_60nan_s7002"),
                                ("e249", old, "TabPFN v2 biodeg_marf_60nan_s7003"), ("e249", old_tuned, "tuned bars biodeg_marf_60nan_s7003"),
                                ("e250", newest, "TabPFN v2 vehicle_probit_80nan_s7001"),
                                ("e250", newest_run, "B2 and the nine live baselines vehicle_probit_80nan_s7001")):
        kept = path.read_bytes()
        path.unlink()
        refused(study, 3, "Incomplete: 1 missing", needle, "| 11 / 12 |")
        assert coverage("e250" if study == "e249" else "e249", root)[1] is not None
        path.write_bytes(kept)

    def edited(study: str, path: Path, change: Callable[[pd.DataFrame], pd.DataFrame], code: int, needle: str) -> None:
        kept = path.read_bytes()
        change(pd.read_csv(path)).to_csv(path, index=False)
        refused(study, code, needle)
        path.write_bytes(kept)

    def scaled(column: str, by: float) -> Callable[[pd.DataFrame], pd.DataFrame]:
        return lambda frame: frame.assign(**{column: frame[column].where(frame["fold"] != 3, frame[column] * by)})

    edited("e249", tabpfn, lambda f: f.iloc[:4], 3, "TabPFN v2 letter_marfctl_60nan_s7002")
    edited("e249", raw, lambda f: f.drop(columns=f"{STEM}/ice/impute_score"), 3, "live baselines letter_marfctl_60nan_s7002")
    naive = f"{STEM}/mean_mode/rmse_num_z"
    for study, path, label in (("e249", tabpfn, "TabPFN v2's mean/mode"), ("e249", old, "TabPFN v2's mean/mode"),
                               ("e250", newest, "TabPFN v2's mean/mode"), ("e249", tuned, "tuned bars: mean/mode")):
        edited(study, path, scaled(naive, 1 + 3e-6), 1, label)
    kept = newest.read_bytes()
    scaled(naive, 1 + 3e-7)(pd.read_csv(newest)).to_csv(newest, index=False)  # inside the tolerance
    untouched("e250")
    newest.write_bytes(kept)
    edited("e249", raw, scaled(f"{STEM}/ice/impute_score", np.nan), 1, "letter_marfctl_60nan: a B2 or live baseline score is missing or not finite")
    edited("e250", newest, scaled(f"{STEM}/tabpfn/mae_num_z", np.nan), 1, "vehicle_probit_80nan: a TabPFN v2 score is missing or not finite")
    edited("e249", tuned, lambda f: f.assign(**{FLAG: 0.0}), 1, "tuned bars: not fold_preprocessing_fold")
    edited("e249", tabpfn, lambda f: f.assign(seed=7001), 1, "do not hold their own variant, seeds and folds")
    edited("e249", tabpfn, lambda f: f.assign(variant="letter_marf_60nan"), 1, "do not hold their own variant, seeds and folds")

    for last in ("start", "FAILED"):  # a rerun beside the complete run
        progress = root / "e249-b2" / "progress.log"
        progress.write_text(f"2026-12-23 03:00:00 -0300 done letter_marfctl_60nan_s7001\n2026-12-23 03:00:00 -0300 {last} letter_marfctl_60nan_s7002\n")
        refused("e249", 3, "Incomplete: 1 missing", "B2 and the nine live baselines letter_marfctl_60nan_s7002")
        progress.unlink()

    # The folds: a ledger off its fold; a table with other labels, or another number in a cell both variants observe; a split that differs.
    edited("e249", ledger, lambda f: f.iloc[1:], 1, "letter_marfctl_60nan_s7002 fold 4: the ledger does not hold every gap")
    edited("e249", ledger, lambda f: f.assign(row=f["row"].to_numpy()[::-1]), 1, "letter_marfctl_60nan_s7002 fold 4:")
    name = f"letter_{CONTROL}"
    frame = tables[name].frame
    seen = frame["a"].notna() & tables[f"letter_{MAR}"].frame["a"].notna()
    for other in (frame.assign(**{"class": 1 - frame["class"]}), frame.assign(a=frame["a"].where(~seen, frame["a"] + 1e-9))):
        refused("e249", 1, "letter s7001: the two variants do not hold the same rows in the same order",
                using={**tables, name: panel._prepared(other, ["a", "b"], [])})
    real, calls = build_folds, 0

    def second_reversed(*args: object) -> object:
        nonlocal calls
        calls += 1
        folds = real(*args)  # type: ignore[arg-type]
        return folds[::-1] if calls % 2 == 0 else folds

    runs = coverage("e249", root)[1]
    assert runs is not None
    with mock.patch(f"{__name__}.build_folds", second_reversed):
        found = fold_problems("letter", 7001, (runs[(f"letter_{MAR}", 7001)], runs[(name, 7001)]), tables)
    assert "letter s7001 fold 1: the test rows differ between the variants" in found, found
    untouched("e249")

    # The command line: provenance refuses before anything is read.
    def command(*argv: str) -> tuple[str, object]:
        shown = io.StringIO()
        with contextlib.redirect_stdout(shown):
            try:
                main([*argv, "--root", str(root)])
            except SystemExit as stop:
                return shown.getvalue(), stop.code
        raise AssertionError("main did not exit")

    with mock.patch.object(panel, "provenance", return_value=("# x\n\nRead now.", "code differs")):
        assert command("e250", "read") == ("", "read refused: code differs")
    for status, code in (("?? e249_read.py", "read refused: this reader is not committed"), ("", 0)):
        done = subprocess.CompletedProcess([], 0, stdout=status)
        with mock.patch.object(panel, "provenance", return_value=("# x\n\nRead now.", "")), mock.patch.object(subprocess, "run", return_value=done):
            shown, got = command("e250", "read")
        assert got == code and ("## 1. Calls" in shown) == (code == 0), (shown, got)
    shown, got = command("e249", "coverage")
    assert got == 0 and "12 / 12" in shown and "## 1." not in shown, shown


def selftest(processes: int = 2) -> None:
    _rule_checks()
    with tempfile.TemporaryDirectory() as tmp:
        tables = _fabricate(Path(tmp))
        _value_checks(Path(tmp), tables, processes)
        _refusal_checks(Path(tmp), tables, 1)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", nargs="?", choices=tuple(LEVELS))
    parser.add_argument("mode", nargs="?", choices=("coverage", "read"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the explore directory")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    if args.study is None or args.mode is None:
        parser.error("e249 or e250, then coverage or read; or --selftest")
    if args.mode == "coverage":
        text, runs = coverage(args.study, args.root)
        print(text)
        sys.exit(0 if runs is not None else 3)
    head, refused = refusal()
    if refused:
        sys.exit(f"read refused: {refused}")
    text, code = read(args.study, args.root, f"# {TITLE[args.study]}\n\n{head}", panel.PROCESSES)
    print(text, end="")
    sys.exit(code)


if __name__ == "__main__":
    main()

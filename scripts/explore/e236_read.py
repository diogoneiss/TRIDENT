"""E236's single read (ticket imputation-protocol/118 and its 2026-12-17 clarification), one block at a time, as Markdown.

    uv run --python 3.11 python -B scripts/explore/e236_read.py <1|2|3|4> [--root DIR] [--offline DIR] [--offline-closed]
    uv run --python 3.11 python -B scripts/explore/e236_read.py <1|3> --e237 [...]
    uv run --python 3.11 python -B scripts/explore/e236_read.py 2 --ablation-by-rate [...]
    uv run --python 3.11 python -B scripts/explore/e236_read.py --selftest

Block 4 (MIMIC-IV, amended 2026-12-18) is descriptive: v2 and B2 against each source, tallies and median gaps, no
test and no call; TabPFN v2 plain beside TabPFN v2 PM (20% NaN in its context, the ``_ctx20`` CSVs, natural variants).
``--e237`` reads E237 (ticket 119): B2 (``e237-b<n>-b2``) as the first arm, E236's v1 and v2 runs as opponents; Block 1
makes two primary calls (B2 against v1 and against v2) on the Holm-adjusted p over those two; either block prints
coverage only until the other block's B2 cells are done or FAILED too (read once after all 168 runs). ``--ablation-by-rate``
prints the post-hoc Block 2 addendum (ablation by rate, B2 against TabPFN v2), not the pre-registered read.

Runs are found as scripts/explore/report.py finds them and read on their population (induced where scored). The bar,
missForest and strong_live are chosen per run on its impute_score CV mean (report_common.opponent), and their panel
metrics come from that same baseline; TabPFN v2 and ReMasker come from the offline CSVs. Folds pair on (seed, fold).
Per variant: a Nadeau-Bengio 95% interval on the fold differences (better / none / worse). Across tables: the
per-table mean over levels of (A - B) / B of paired means, a two-sided Wilcoxon over tables, Holm over the opponents.
Read once: while any cell is neither done nor FAILED, or an offline CSV is missing, it prints coverage only and exits
3. lane.sh logs offline failures by line, not by variant, so `--offline-closed` (a human call, once every offline lane
has ended) reads the missing CSVs as failed passes; passing it while a lane still runs would spend the single read.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
import tempfile
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import rankdata, wilcoxon

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.report_common import holm, opponent, table_of  # noqa: E402
from scripts.explore.report import (  # noqa: E402
    DEFAULT_ROOT,
    HIGHER_IS_BETTER,
    METRICS,
    finished_runs,
    fold_dist_scores,
    markdown,
    nadeau_bengio_interval,
)

SEEDS = (7001, 7002, 7003)
MCAR = ("20nan", "40nan", "60nan", "80nan")
PRIMARY = (
    "climate-model-simulation-crashes", "wall-robot-navigation", "tic-tac-toe", "mfeat-zernike", "segment", "cmc",
    "steel-plates-fault", "wdbc", "texture", "churn", "diabetes", "splice",
)
SECONDARY = ("pendigits", "letter", "vehicle", "biodeg")
Spec = tuple[dict[str, str], tuple[str, ...], tuple[str, ...]]  # arm -> experiment, tables, levels
BLOCKS: dict[int, Spec] = {
    1: ({"v2": "e236-b1-v2", "v1": "e236-b1-v1"}, PRIMARY, MCAR),
    2: ({"v2": "e236-b2-v2", "v1": "e236-b2-v1", "v1+row": "e236-b2-v1row", "B2": "e236-b2-b2"}, SECONDARY, MCAR),
    3: ({"v2": "e236-b3-v2", "v1": "e236-b3-v1"}, SECONDARY, ("marf_60nan", "probit_60nan")),
    # table_of splits on the first "_": the tmatch variants are level tmatch_20nan of the -donor tables (see grid).
    4: ({"v2": "e236-b4-v2", "v1": "e236-b4-v1", "B2": "e236-b4-b2"},
        ("mimic-sofa", "mimic-cardio", "mimic-wide", "mimic-sofa-donor", "mimic-cardio-donor", "mimic-wide-donor"),
        ("natural", "tmatch_20nan")),
}
MIMIC_GRID = ("mimic-sofa_natural", "mimic-cardio_natural", "mimic-wide_natural", "mimic-sofa-donor_tmatch_20nan",
              "mimic-cardio-donor_tmatch_20nan", "mimic-wide-donor_tmatch_20nan")
E237 = {1: {"B2": "e237-b1-b2", "v1": "e236-b1-v1", "v2": "e236-b1-v2"},  # ticket 119: the first arm is A
        3: {"B2": "e237-b3-b2", "v1": "e236-b3-v1", "v2": "e236-b3-v2"}}
LIVE = ("bar", "missforest", "strong_live")
NAMES = {"missforest": "missForest", "tabpfn": "TabPFN v2", "tabpfn_pm": "TabPFN v2 PM", "remasker": "ReMasker",
         "impute_score": "impute_score",
         "rmse_num_z": "RMSE (z)", "mae_num_z": "MAE (z)", "macro_f1_cat": "macro-F1", "dist_score": "dist_score"}
MEAN_MODE = ("impute_score", "rmse_num_z", "mae_num_z", "acc_cat", "macro_f1_cat")
CATEGORICAL_LISTS = REPO / "datasets" / "categorical_columns"
DASH = "—"
_STATUS = re.compile(r"\s(start|done|FAILED) (\S+_s\d+)")
Arm = dict[str, pd.DataFrame]  # variant -> one row per (seed, fold)


def _name(key: str) -> str:
    return NAMES.get(key, key)


def level_of(variant: str) -> str:
    return variant[len(table_of(variant)) + 1:]


def numerical_only(table: str) -> bool:
    return not (CATEGORICAL_LISTS / f"{table}.txt").exists()


def grid(block: int, spec: Spec) -> list[str]:
    """The block's variants: tables × levels, except Block 4, whose natural and tmatch variants sit on different tables."""
    return list(MIMIC_GRID) if block == 4 else [f"{table}_{level}" for table in spec[1] for level in spec[2]]


def offline_wanted(name: str, variant: str) -> bool:
    """Where an offline source runs: ReMasker on numerical-only tables, TabPFN PM on natural variants, TabPFN on all."""
    if name == "remasker":
        return numerical_only(table_of(variant))
    return name != "tabpfn_pm" or level_of(variant) == "natural"


def _numerical_variant(variant: str) -> bool:
    return numerical_only(table_of(variant))


def population_of(raw: pd.DataFrame) -> str:
    return "induced" if "impute/induced/impute_score" in raw.columns else "masked"


def _values(raw: pd.DataFrame, key: str) -> NDArray[np.float64]:
    """A column as floats; NaN where the run never logged it (a single-kind table has no column for the other kind)."""
    return raw[key].to_numpy(dtype=float) if key in raw.columns else np.full(len(raw), np.nan)


def run_rows(raw: pd.DataFrame, seed: int, dist: Mapping[int, float]) -> pd.DataFrame:
    """One row per fold: seed, fold, population, seconds and ``<source>/<metric>`` for the model, its mean/mode and
    each live opponent, the latter all read from the baseline the opponent chose on this run."""
    population = population_of(raw)
    stem = f"impute/{population}"
    folds = raw["fold"].astype(int).to_numpy()
    rows = pd.DataFrame({"seed": seed, "fold": folds, "population": population, "seconds": _values(raw, "total_seconds")})
    for metric in METRICS:
        rows[f"model/{metric}"] = _values(raw, f"{stem}/{metric}")
    rows["model/dist_score"] = [dist.get(int(fold), np.nan) for fold in folds]
    for metric in MEAN_MODE:
        rows[f"mean_mode/{metric}"] = _values(raw, f"{stem}/baseline/mean_mode/{metric}")
    for which in LIVE:
        chosen = opponent(raw, which, population)[0]  # raises on a run without that tier: never read it as absent
        for metric in METRICS:
            rows[f"{which}/{metric}"] = _values(raw, f"{stem}/baseline/{chosen}/{metric}")
    return rows


def load_arm(root: Path, experiment: str, variants: Collection[str]) -> Arm:
    """The finished runs on the grid (``variants`` × SEEDS) only; anything else is counted in coverage, never read."""
    parts: dict[str, list[pd.DataFrame]] = {}
    for (variant, seed), run in sorted(finished_runs(root, experiment).items()):
        if variant not in variants or seed not in SEEDS:
            continue
        raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv")
        parts.setdefault(variant, []).append(run_rows(raw, seed, fold_dist_scores(run, population_of(raw))))
    arm = {variant: pd.concat(frames, ignore_index=True) for variant, frames in parts.items()}
    for variant, frame in arm.items():
        if frame["population"].nunique() > 1:
            raise ValueError(f"{experiment}/{variant}: seeds read on different populations")
    return arm


def last_status(root: Path, experiment: str) -> dict[str, str]:
    """Each cell's last start/done/FAILED line in the daemon's progress.log."""
    path = root / experiment / "progress.log"
    status: dict[str, str] = {}
    for line in path.read_text().splitlines() if path.exists() else []:
        if match := _STATUS.search(line):
            status[match[2]] = match[1]
    return status


def runs_with_spare(root: Path, experiment: str, spare: str) -> tuple[dict[tuple[str, int], Path], dict[str, str]]:
    """``finished_runs`` and ``last_status`` of a lot run on two machines: the spare's cell counts only where the first one's
    last word is not ``done`` and the spare's is, so no score decides which copy is read."""
    runs, status = finished_runs(root, experiment), last_status(root, experiment)
    others, words = finished_runs(root, spare), last_status(root, spare)
    for key, run in others.items():
        name = f"{key[0]}_s{key[1]}"
        if words.get(name) == "done" and status.get(name, "done" if key in runs else "") != "done":
            runs[key], status[name] = run, "done"
    return runs, status


def read_offline(directory: Path, variants: list[str], suffix: str = "") -> dict[str, pd.DataFrame]:
    """``<variant>_s<seed><suffix>.csv`` for the study's seeds only (never ``.partial``; ``_ctx20`` only when it is the
    suffix asked for), seeds concatenated."""
    found: dict[str, pd.DataFrame] = {}
    for variant in variants:
        paths = [directory / f"{variant}_s{seed}{suffix}.csv" for seed in SEEDS]
        parts = [pd.read_csv(path) for path in paths if path.exists()]
        if parts:
            frame = pd.concat(parts, ignore_index=True)
            found[variant] = frame.astype({"seed": int, "fold": int})
    return found


def tabpfn_mismatches(arms: Mapping[str, Arm], csvs: Mapping[str, pd.DataFrame]) -> dict[str, str]:
    """Variants whose TabPFN CSV's mean/mode differs from a run's own on any shared (seed, fold) and metric (rel tol
    1e-6), or that no arm could check: no metric other than impute_score finite on both sides of a shared fold
    (mean/mode's impute_score is 1 by construction, so it would match any folds)."""
    bad: dict[str, str] = {}
    checked: set[str] = set()
    for arm_name, arm in arms.items():
        for variant, frame in arm.items():
            if variant not in csvs or variant in bad:
                continue
            population = str(frame["population"].iloc[0])
            merged = frame.merge(csvs[variant], on=["seed", "fold"])
            for metric in MEAN_MODE:
                theirs = f"impute/{population}/baseline/mean_mode/{metric}"
                if theirs not in merged.columns:
                    continue
                mine, other = merged[f"mean_mode/{metric}"].to_numpy(dtype=float), merged[theirs].to_numpy(dtype=float)
                if metric != "impute_score" and (np.isfinite(mine) & np.isfinite(other)).any():
                    checked.add(variant)
                off = ~np.isclose(mine, other, rtol=1e-6, atol=0.0, equal_nan=True)
                if off.any():
                    first = int(np.flatnonzero(off)[0])
                    bad[variant] = (f"{arm_name} seed {int(merged['seed'].iloc[first])} fold {int(merged['fold'].iloc[first])}"
                                    f" mean_mode/{metric}: run {mine[first]:.6g}, TabPFN CSV {other[first]:.6g}")
                    break
    for variant in sorted({v for arm in arms.values() for v in arm} & set(csvs) - set(bad) - checked):
        bad[variant] = "unchecked, no mean/mode metric shared with a run on any (seed, fold)"
    return bad


def attach(arm: Arm, csvs: Mapping[str, pd.DataFrame], name: str, skip: frozenset[str] = frozenset(),
           source: str | None = None) -> Arm:
    """The arm with ``<name>/<metric>`` columns from an offline CSV's ``baseline/<source>`` keys (``source`` defaults
    to ``name``; the PM CSVs log as ``tabpfn``), joined on (seed, fold), on the run's population."""
    out = dict(arm)
    for variant, frame in arm.items():
        if variant not in csvs or variant in skip:
            continue
        stem = f"impute/{frame['population'].iloc[0]}/baseline/{source or name}"
        columns = {f"{stem}/{metric}": f"{name}/{metric}" for metric in METRICS if f"{stem}/{metric}" in csvs[variant].columns}
        part = csvs[variant][["seed", "fold", *columns]].rename(columns=columns)
        out[variant] = frame.merge(part, on=["seed", "fold"], how="left", validate="one_to_one")
    return out


@dataclass(frozen=True)
class Pair:
    a: float  # A's mean over the paired folds
    b: float
    gap: float  # (a - b) / b
    call: str  # "better", "none" or "worse" for A, in the metric's own direction
    folds: int
    seeds: tuple[int, ...]


def compare(a: Arm, a_source: str, b: Arm, b_source: str, metric: str) -> dict[str, Pair]:
    """Per variant both sides have, A against B on ``metric``, folds paired on (seed, fold) with NaN pairs dropped (an
    all-categorical table has no RMSE, so it drops out of RMSE instead of counting as zero)."""
    left, right = f"{a_source}/{metric}", f"{b_source}/{metric}"
    out: dict[str, Pair] = {}
    for variant in sorted(set(a) & set(b)):
        if left not in a[variant].columns or right not in b[variant].columns:
            continue
        x = a[variant][["seed", "fold", left]].rename(columns={left: "a"})
        y = b[variant][["seed", "fold", right]].rename(columns={right: "b"})
        paired = x.merge(y, on=["seed", "fold"], validate="one_to_one").dropna()
        if not len(paired):
            continue
        mean_a, mean_b = float(paired["a"].mean()), float(paired["b"].mean())
        _, low, high = nadeau_bengio_interval(paired["a"] - paired["b"])
        if metric in HIGHER_IS_BETTER:
            low, high = -high, -low
        call = "better" if high < 0 else "worse" if low > 0 else "none"
        gap = (mean_a - mean_b) / mean_b if mean_b else float("nan")
        out[variant] = Pair(mean_a, mean_b, gap, call, len(paired), tuple(sorted(int(s) for s in paired["seed"].unique())))
    return out


@dataclass(frozen=True)
class Across:
    tables: int
    median: float  # of the per-table mean gaps
    p: float
    a_ahead: bool | None  # the sign of the Wilcoxon signed-rank sum, in the metric's direction; None on a tie


def across(pairs: Mapping[str, Pair], metric: str) -> Across:
    by_table: dict[str, list[float]] = {}
    for variant, pair in pairs.items():
        if np.isfinite(pair.gap):
            by_table.setdefault(table_of(variant), []).append(pair.gap)
    means = np.array([np.mean(gaps) for gaps in by_table.values()])
    nonzero = means[means != 0]
    if len(means) < 2:
        return Across(len(means), float(np.median(means)) if len(means) else float("nan"), float("nan"), None)
    if not len(nonzero):  # identical on every table: no difference, as report_common.across_tables reads it
        return Across(len(means), 0.0, 1.0, None)
    p = float(wilcoxon(means).pvalue)
    signed = float(np.sum(np.sign(nonzero) * rankdata(np.abs(nonzero))))
    ahead = None if signed == 0 else (signed > 0) == (metric in HIGHER_IS_BETTER)
    return Across(len(means), float(np.median(means)), p, ahead)


def counts(pairs: Mapping[str, Pair]) -> tuple[int, int, int]:
    calls = [pair.call for pair in pairs.values()]
    return calls.count("better"), calls.count("none"), calls.count("worse")


def not_worse(result: Across) -> bool | None:
    """The primary call's MAE/dist_score gate: True when not significantly worse, None when it cannot be tested."""
    if not np.isfinite(result.p):
        return None
    return result.p >= 0.05 or result.a_ahead is True


def primary_call(score: Across, mae: Across, dist: Across, worse: int) -> str:
    """Block 1, v2 against v1, the ticket's rule (thresholds of 3 and 12 worse variants out of 48)."""
    if not np.isfinite(score.p):
        return "not evaluable"
    significant = score.p < 0.05
    if (significant and score.a_ahead is False) or worse > 12:
        return "refuted"
    if significant and score.a_ahead is True and not_worse(mae) is True and not_worse(dist) is True and worse <= 3:
        return "supported"
    return "mixed"


def holm_calls(tests: Mapping[str, tuple[Across, Across, Across, int]]) -> dict[str, tuple[str, float]]:
    """E237 Block 1: the primary rule per opponent (impute_score, MAE, dist_score tests and the worse count) on the
    impute_score p Holm-adjusted over the calls; the gates keep their own p. Returns each call and its adjusted p."""
    adjusted = holm({b: t[0].p if np.isfinite(t[0].p) else 1.0 for b, t in tests.items()})
    out: dict[str, tuple[str, float]] = {}
    for b, (score, mae, dist, worse) in tests.items():
        p = adjusted[b] if np.isfinite(score.p) else float("nan")
        out[b] = primary_call(replace(score, p=p), mae, dist, worse), p
    return out


def tally_call(better: int, worse: int, n: int) -> str:
    """Blocks 2 and 3: supported on better >= half the variants with worse <= 1; refuted on worse > better."""
    if not n:
        return "no variant"
    if worse > better:
        return "refuted"
    return "supported" if better >= n / 2 and worse <= 1 else "mixed"


def opponent_call(holm_p: float, ahead: bool | None, name: str, a: str = "v2") -> str:
    if not (np.isfinite(holm_p) and holm_p < 0.05) or ahead is None:
        return "no call"
    return f"{a} ahead of {name}" if ahead else f"{a} behind {name}"


def _pct(x: float) -> str:
    return f"{x:+.1%}" if np.isfinite(x) else DASH


def _p(x: float) -> str:
    return f"{x:.3g}" if np.isfinite(x) else DASH


def _num(x: float) -> str:
    return f"{x:.4f}" if np.isfinite(x) else DASH


def _tally(pairs: Mapping[str, Pair]) -> str:
    return " / ".join(map(str, counts(pairs))) if pairs else DASH


def _subset(pairs: Mapping[str, Pair], key: Callable[[str], object], value: object) -> dict[str, Pair]:
    return {variant: pair for variant, pair in pairs.items() if key(variant) == value}


def _group(pairs: Mapping[str, Pair], key: Callable[[str], object], value: object) -> str:
    """Median gap over the variants with ``key(variant) == value`` and their better / none / worse tally (descriptive)."""
    kept = _subset(pairs, key, value)
    if not kept:
        return DASH
    return f"{_pct(float(np.median([pair.gap for pair in kept.values()])))} · {_tally(kept)}"


def _every(variant: str) -> bool:
    return True


def _mean(arm: Arm, variant: str, column: str) -> float:
    frame = arm.get(variant)
    return float(frame[column].mean()) if frame is not None and column in frame.columns else float("nan")


def _table_cell(pairs: Mapping[str, Pair], table: str, levels: tuple[str, ...], side: str) -> str:
    """Mean over levels of one side's paired means; starred when read on fewer levels or fewer than 15 fold pairs."""
    kept = [pairs[v] for v in (f"{table}_{level}" for level in levels) if v in pairs]
    if not kept:
        return DASH
    short = len(kept) < len(levels) or any(p.folds < 5 * len(SEEDS) for p in kept)
    return _num(float(np.mean([p.a if side == "a" else p.b for p in kept]))) + ("*" if short else "")


GAPS = ("Gap = (A − B) / B of paired fold means (negative is A ahead, but positive for macro-F1); tally = variants "
        "whose Nadeau–Bengio 95% interval says better / none / worse for A")


def coverage(block: int, spec: Spec, arms: Mapping[str, Arm], status: Mapping[str, Mapping[str, str]],
             offline: Mapping[str, Mapping[str, pd.DataFrame]], extras: Mapping[str, int],
             offline_closed: bool, held: str = "") -> tuple[list[str], bool]:
    """The coverage bullets, and whether the block may be read: no cell neither done nor FAILED, no offline CSV
    missing (unless the lanes were declared closed), and no ``held`` line (E237's other block still open)."""
    experiments = spec[0]
    expected = {(variant, seed) for variant in grid(block, spec) for seed in SEEDS}
    lines, still_open, offline_missing = [], 0, 0
    for arm_name, experiment in experiments.items():
        have = {(variant, int(seed)) for variant, frame in arms[arm_name].items() for seed in frame["seed"].unique()}
        cells = {f"{v}_s{s}": (v, s) in have for v, s in sorted(expected)}
        failed = [cell + (" (run present, read)" if present else "") for cell, present in cells.items()
                  if status[arm_name].get(cell) == "FAILED"]
        unfinished = [cell for cell, present in cells.items() if not present and status[arm_name].get(cell) != "FAILED"]
        still_open += len(unfinished)
        short = [f"{v} (seeds {', '.join(str(s) for s in sorted(f['seed'].unique()))})"
                 for v, f in sorted(arms[arm_name].items()) if f["seed"].nunique() < len(SEEDS)]
        hours = sum(float(f["seconds"].sum()) for f in arms[arm_name].values()) / 3600
        lines.append(f"- **{arm_name}** (`{experiment}`): {len(have)} / {len(expected)} runs. "
                     f"FAILED: {', '.join(failed) or 'none'}. Missing, not finished: {', '.join(unfinished) or 'none'}. "
                     f"Read on fewer seeds: {', '.join(short) or 'none'}. Runs outside the grid, not read: "
                     f"{extras[arm_name]}. Summed fold total_seconds {hours:.1f} h (indicative, shared cards).")
    for name, csvs in offline.items():
        wanted = {(v, s) for v, s in expected if offline_wanted(name, v)}
        have = {(v, int(s)) for v, frame in csvs.items() for s in frame["seed"].unique()}
        missing_offline = sorted(f"{v}_s{s}" for v, s in wanted - have)
        offline_missing += len(missing_offline)
        lines.append(f"- **{_name(name)}** offline CSVs: {len(wanted & have)} / {len(wanted)}. Missing: {', '.join(missing_offline) or 'none'}.")
        if name == "remasker":
            off_rule = sorted(v for v, f in csvs.items() if "impute/induced/baseline/remasker/remask_paper" in f.columns
                              and (f["impute/induced/baseline/remasker/remask_paper"] != 1).any())
            lines.append(f"  - **Not the paper's re-mask rule (REMASKER_REMASK=paper):** {', '.join(off_rule)}" if off_rule
                         else "  - every ReMasker CSV records the paper's re-mask rule (or does not say).")
    # Read once (ticket 118): no score, nor a mean/mode value, before every cell is done or FAILED.
    still_open += 0 if offline_closed else offline_missing
    if still_open:
        lines.append(f"- **NOT READ: {still_open} cells or offline CSVs still open.** No score is shown until every cell is "
                     "done or FAILED and every offline CSV is written; pass `--offline-closed` once the offline lanes have "
                     "ended, to read the missing CSVs as failed passes.")
    if still_open or held:
        return [*lines, *([held] if held else [])], False
    if offline_closed and offline_missing:
        lines.append(f"- **Offline lanes declared closed (`--offline-closed`):** the {offline_missing} missing CSVs above "
                     "are read as failed passes, to be reported.")
    return lines, True


def _check_line(label: str, mismatches: Mapping[str, str]) -> str:
    return (f"- **{label} mean/mode check** (CSV against each run's own, every mean/mode metric, rel tol 1e-6): "
            + (f"**MISMATCH or UNCHECKED, variant excluded from {label} pairing:** "
               + "; ".join(f"{v}: {why}" for v, why in sorted(mismatches.items()))
               if mismatches else "every shared fold matches."))


def _thin_line(pairs: Mapping[str, Pair], a: str, b: str) -> str:
    thin = [f"{v} ({p.folds})" for v, p in sorted(pairs.items()) if p.folds < 5 * len(SEEDS)]
    return (f"- Read on fewer than {5 * len(SEEDS)} fold pairs ({a} against {b}, impute_score, NaN folds dropped): "
            f"{', '.join(thin) or 'none'}.")


def _against(arms: Mapping[str, Arm], a: str, b: str, metric: str) -> dict[str, Pair]:
    """A's model against another arm's model, or against a source joined onto A's own rows."""
    return compare(arms[a], "model", arms[b] if b in arms else arms[a], "model" if b in arms else b, metric)


def render(block: int, spec: Spec, arms: Mapping[str, Arm], status: Mapping[str, Mapping[str, str]],
           offline: Mapping[str, Mapping[str, pd.DataFrame]], mismatches: Mapping[str, Mapping[str, str]],
           extras: Mapping[str, int], offline_closed: bool = False, held: str = "") -> tuple[str, bool]:
    """Blocks 1-3 as Markdown, and whether it was rendered; with any cell or offline CSV still open, coverage only. The
    first arm of the spec is A (v2 for E236, B2 for E237); v1 and v2, where not A, are the arm opponents."""
    experiments, tables, levels = spec
    n_variants = len(tables) * len(levels)
    a = next(iter(experiments))
    arm_opps = tuple(x for x in ("v1", "v2") if x in experiments and x != a)
    first = arm_opps[0]
    e237 = a == "B2"
    opponents = (*arm_opps, *LIVE, "tabpfn", *(("remasker",) if block == 1 else ()))

    def against(x: str, b: str, metric: str) -> dict[str, Pair]:
        return _against(arms, x, b, metric)

    res = {(x, b, m): against(x, b, m) for x in (a, *arm_opps) for b in opponents if b != x for m in METRICS}
    primary = res[(a, first, "impute_score")]
    title = (f"# E237 block {block} (ticket 119, B2 as A; a replication on tables already read, not a held-out test "
             f"for B2): {', '.join(experiments.values())}" if e237 else f"# E236 block {block}: {', '.join(experiments.values())}")
    out = [title, GAPS + "; \"ahead\" in a test = the sign of the Wilcoxon signed-rank sum over the per-table mean gaps."]

    # 1. Coverage
    lines, readable = coverage(block, spec, arms, status, offline, extras, offline_closed, held)
    if not readable:
        return "\n\n".join([*out, "## 1. Coverage", "\n".join(lines)]) + "\n", False
    lines.append(_check_line("TabPFN", mismatches["tabpfn"]))
    lines.append(_thin_line(primary, a, first))
    # shortcut: row counts from datasets/datasets_raw at writing (2026-12-17); recount if a table changes.
    lines.append("- TabPFN's context is capped at 10,000 observed rows per column (`CONTEXT_ROWS`, src/training/tabpfn_baseline.py). "
                 "A training fold is 4/5 of a table, so the cap can bind only on `letter` (20,000 rows, about 16,000 per fold), "
                 "and there only at low rates (about 12,800 observed at 20nan, under 10,000 from 40nan on); `pendigits` "
                 "(10,992 rows, about 8,800 per fold) and every block 1 table stay under it.")
    out += ["## 1. Coverage", "\n".join(lines)]

    # 2. Calls
    if block == 1:
        gate = {True: "passes", False: "fails", None: "not evaluable"}
        tests: dict[str, tuple[Across, Across, Across, int]] = {
            b: (across(res[(a, b, "impute_score")], "impute_score"), across(res[(a, b, "mae_num_z")], "mae_num_z"),
                across(res[(a, b, "dist_score")], "dist_score"), counts(res[(a, b, "impute_score")])[2]) for b in arm_opps}
        # E236: one call on the unadjusted p; E237: Holm over its two calls (ticket 119).
        calls = holm_calls(tests) if e237 else {b: (primary_call(*tests[b]), tests[b][0].p) for b in arm_opps}
        lines = []
        for b in arm_opps:
            score, mae, dist, _ = tests[b]
            better, none, worse = counts(res[(a, b, "impute_score")])
            held = f", Holm p over the two calls = {_p(calls[b][1])}" if e237 else ""
            lines += [
                f"- **{'Call' if e237 else 'Primary call'}, {a} against {b}: {calls[b][0].upper()}**",
                f"- impute_score: {score.tables} tables, median gap {_pct(score.median)}, Wilcoxon p = {_p(score.p)} "
                f"(unadjusted){held}, {a} ahead: {score.a_ahead}",
                f"- MAE gate over {mae.tables} tables with numerical cells: p = {_p(mae.p)}, {a} ahead: {mae.a_ahead}, {gate[not_worse(mae)]}",
                f"- dist_score gate over {dist.tables} tables: p = {_p(dist.p)}, {a} ahead: {dist.a_ahead}, {gate[not_worse(dist)]}",
                f"- variants: better {better} / none {none} / worse {worse} of {len(res[(a, b, 'impute_score')])} "
                f"(supported needs worse ≤ 3, refuted on worse > 12, of 48)",
            ]
        lines.append(
            "- Rule (ticket 119, E236's primary rule per call): supported if the Holm-adjusted p over the two calls is "
            "< 0.05 with B2 ahead, MAE and dist_score not significantly worse (their own p), worse ≤ 3; refuted if the "
            "adjusted p is < 0.05 with the other arm ahead or worse > 12; mixed otherwise." if e237 else
            "- Rule: supported if p < 0.05 with v2 ahead, MAE and dist_score not significantly worse, worse ≤ 3; refuted if "
            "p < 0.05 with v1 ahead or worse > 12; mixed otherwise.")
    else:
        lines = []
        for b in opponents:
            pairs = res[(a, b, "impute_score")]
            b_better, _, b_worse = counts(pairs)
            beside = ""
            if block == 3:
                beside = "; " + ", ".join(f"{level}: {_tally(_subset(pairs, level_of, level))}" for level in levels)
            lines.append(f"- {a} against {_name(b)}: **{tally_call(b_better, b_worse, n_variants if pairs else 0)}**, "
                         f"better / none / worse {_tally(pairs)} of {len(pairs)} paired ({n_variants} in the block){beside}")
        lines.append("- Rule: supported if better on at least half the variants and worse on at most one; refuted if "
                     "worse > better; mixed otherwise." + (" Pooled over MAR and MNAR, each family's tally beside." if block == 3 else ""))
    out += ["## 2. Calls", "\n".join(lines)]

    # 3. Opponents
    rows = []
    for x in (a, *arm_opps):  # the arm opponents' own rows (E236's), beside and without a call
        across_b = {b: across(res[(x, b, "impute_score")], "impute_score") for b in opponents
                    if b != x and (x == a or b not in arm_opps)}
        adjusted = holm({b: t.p if np.isfinite(t.p) else 1.0 for b, t in across_b.items() if b not in arm_opps})
        for b, test in across_b.items():
            pairs = res[(x, b, "impute_score")]
            if x != a:
                call = DASH
            elif b in arm_opps:
                call = "primary, above" if block == 1 else "tally, above"
            elif block == 1:
                call = opponent_call(adjusted[b], test.a_ahead, _name(b), a)
            else:
                call = tally_call(counts(pairs)[0], counts(pairs)[2], n_variants if pairs else 0)
            rows.append([x, _name(b), str(test.tables), str(len(pairs)), _pct(test.median), _p(test.p),
                         DASH if b in arm_opps else _p(adjusted[b]), call, _tally(pairs)])
    out += ["## 3. Opponents (impute_score)", markdown(
        ["A", "B", "tables", "variants", "median gap", "Wilcoxon p", "Holm p", "call", "better / none / worse"], rows),
        "Holm runs over the opponents other than v1 and v2, per A; the v1 and v2 rows (E236's) carry no call." if e237
        else "Holm runs over the opponents other than v1, per A; v1's rows carry no call."]

    # 4. Panel
    rows = []
    for metric in ("rmse_num_z", "mae_num_z", "dist_score", "macro_f1_cat"):
        for b in opponents:
            pairs = res[(a, b, metric)]
            if not pairs:
                rows.append([_name(metric), _name(b), DASH, DASH, DASH, DASH, DASH])
                continue
            test = across(pairs, metric)
            p = DASH if metric == "macro_f1_cat" else _p(test.p)
            rows.append([_name(metric), _name(b), str(test.tables), str(len(pairs)), _pct(test.median), p, _tally(pairs)])
    out += [f"## 4. Panel, {a} against each", markdown(
        ["metric", "B", "tables", "variants", "median gap", "Wilcoxon p", "better / none / worse"], rows),
        "macro-F1 is higher-is-better and reported by tally only; an em dash means no source logs the metric."]

    # 5. Per table
    out += ["## 5. Per table (descriptive)",
            f"Mean over levels of paired means: {a} and {first} on the folds they share, each other source on the folds it "
            f"shares with {a}. `*` = read on fewer levels, or fewer than 15 fold pairs on a level."]
    for metric in METRICS:
        rows = []
        for table in tables:
            pairs = _subset(res[(a, first, metric)], table_of, table)
            rows.append([table, _table_cell(pairs, table, levels, "a"), _table_cell(pairs, table, levels, "b"),
                         *(_table_cell(res[(a, b, metric)], table, levels, "b") for b in opponents if b != first),
                         _pct(float(np.mean([p.gap for p in pairs.values()])) if pairs else float("nan"))])
        out += [f"{_name(metric)}:", markdown(
            ["table", a, first, *(_name(b) for b in opponents if b != first), f"{a} vs {first} gap"], rows)]

    # 6. Per level (block 3: MAR and MNAR)
    rows = [[f"{a} vs {_name(b)}", *(_group(res[(a, b, "impute_score")], level_of, level)
                                     for level in levels)] for b in opponents]
    heading = "MAR (marf_60nan) and MNAR (probit_60nan)" if block == 3 else "Per missingness rate"
    out += [f"## 6. {heading}: median gap · better / none / worse (descriptive)", markdown(["", *levels], rows)]

    # 7. Table type (block 1)
    if block == 1:
        rows = [[f"{a} vs {_name(b)}", *(_group(res[(a, b, "impute_score")], _numerical_variant, flag)
                                        for flag in (True, False))] for b in opponents]
        out += ["## 7. By table type: median gap · better / none / worse (descriptive)",
                markdown(["", "numerical only", "mixed / categorical"], rows)]

    # 8. Large tables and the ablation (block 2)
    if block == 2:
        sides = {"v1": against("v2", "v1", "impute_score"), "TabPFN v2": against("v2", "tabpfn", "impute_score"),
                 "B2": against("v2", "B2", "impute_score")}
        rows = []
        for variant in (f"{table}_{level}" for table in ("pendigits", "letter") for level in levels):
            means = [_mean(arms["v2"], variant, "model/impute_score"), _mean(arms["v1"], variant, "model/impute_score"),
                     _mean(arms["v2"], variant, "tabpfn/impute_score"), _mean(arms["B2"], variant, "model/impute_score")]
            found = [side.get(variant) for side in sides.values()]
            rows.append([variant, *map(_num, means), *(f"{_pct(f.gap)} ({f.call})" if f else DASH for f in found)])
        out += ["## 8. pendigits and letter", markdown(
            ["variant", "v2", "v1", "TabPFN v2", "B2", "v2 vs v1", "v2 vs TabPFN v2", "v2 vs B2"], rows)]
        rows = [["v1", DASH, DASH, f"{sum(float(f['seconds'].sum()) for f in arms['v1'].values()) / 3600:.1f}"]]
        for step, before in (("v1+row", "v1"), ("B2", "v1+row"), ("v2", "B2")):
            pairs = against(step, before, "impute_score")
            median = float(np.median([p.gap for p in pairs.values()])) if pairs else float("nan")
            rows.append([f"{step} vs {before}", _pct(median), _tally(pairs),
                         f"{sum(float(f['seconds'].sum()) for f in arms[step].values()) / 3600:.1f}"])
        out += ["Ablation, each row against the one before (time on shared cards, indicative; the dedicated pass is separate):",
                markdown(["step", "median gap", "better / none / worse", "summed hours"], rows)]
    return "\n\n".join(out) + "\n", True


def gather(block: int, spec: Spec, root: Path, offline_root: Path) -> tuple[
        dict[str, Arm], dict[str, dict[str, str]], dict[str, dict[str, pd.DataFrame]], dict[str, dict[str, str]],
        dict[str, int]]:
    """The grid's arms with the offline columns joined (TabPFN, and Block 4's PM, only where its mean/mode matched),
    cell statuses, the offline CSVs, the mean/mode mismatches per TabPFN source and each arm's count of finished runs
    outside the grid."""
    experiments = spec[0]
    variants = grid(block, spec)
    loaded = {arm: load_arm(root, experiment, variants) for arm, experiment in experiments.items()}
    extras = {arm: sum(v not in variants or s not in SEEDS for v, s in finished_runs(root, experiment))
              for arm, experiment in experiments.items()}
    status = {arm: last_status(root, experiment) for arm, experiment in experiments.items()}
    offline = {"tabpfn": read_offline(offline_root / "tabpfn", variants)}
    if block == 1:
        offline["remasker"] = read_offline(offline_root / "remasker", [v for v in variants if offline_wanted("remasker", v)])
    if block == 4:  # tabpfn_cell.py <variant> <seed> 0.2 writes <variant>_s<seed>_ctx20.csv beside the plain CSVs
        offline["tabpfn_pm"] = read_offline(offline_root / "tabpfn", [v for v in variants if offline_wanted("tabpfn_pm", v)],
                                            "_ctx20")
    # The PM CSV's mean/mode is fitted on the unmasked training fold (tabpfn_cell.py), so it must equal the run's too.
    mismatches: dict[str, dict[str, str]] = {
        name: tabpfn_mismatches(loaded, offline[name]) for name in ("tabpfn", "tabpfn_pm") if name in offline}
    arms = loaded
    for name in mismatches:
        arms = {arm: attach(frames, offline[name], name, frozenset(mismatches[name]), "tabpfn") for arm, frames in arms.items()}
    if "remasker" in offline:
        arms = {arm: attach(frames, offline["remasker"], "remasker") for arm, frames in arms.items()}
    return arms, status, offline, mismatches, extras


def render_block4(spec: Spec, arms: Mapping[str, Arm], status: Mapping[str, Mapping[str, str]],
                  offline: Mapping[str, Mapping[str, pd.DataFrame]], mismatches: Mapping[str, Mapping[str, str]],
                  extras: Mapping[str, int], offline_closed: bool = False) -> tuple[str, bool]:
    """Block 4 (MIMIC-IV, amended 2026-12-18), descriptive only: v2 and B2 against each source, per-variant tallies
    and median gaps, no test and no call."""
    experiments = spec[0]
    sources = ("v2", "v1", "B2", *LIVE, "tabpfn", "tabpfn_pm")
    against = {(a, b, m): _against(arms, a, b, m) for a in ("v2", "B2") for b in sources if b != a for m in METRICS}
    out = [f"# E236 block 4 (MIMIC-IV, descriptive, no call): {', '.join(experiments.values())}",
           GAPS + ". TabPFN v2 PM = TabPFN v2 with 20% of its context's cells hidden at random (natural variants only)."]
    lines, readable = coverage(4, spec, arms, status, offline, extras, offline_closed)
    if not readable:
        return "\n\n".join([*out, "## 1. Coverage", "\n".join(lines)]) + "\n", False
    lines += [_check_line("TabPFN", mismatches["tabpfn"]), _check_line("TabPFN PM", mismatches["tabpfn_pm"]),
              "  - The PM CSV's mean/mode is fitted on the whole training fold before its context is masked "
              "(`tabpfn_cell.py`), so it must equal the run's own as the plain CSV's does; checked the same way.",
              _thin_line(against[("v2", "v1", "impute_score")], "v2", "v1"),
              "- **Limitation, declared before the run (ticket 118, 2026-12-18):** these tables clip each variable to its "
              "0.5th and 99.5th percentiles over the whole cohort (`datasets/build_mimic.py`, `CLIP_PERCENTILES`), before "
              "any fold exists; scaling, PLE bins and category vocabularies are fitted per training fold.",
              "- Natural variants are scored on the cells each run masked itself (population `masked`, where the run "
              "logged no `induced` one); every source is read on the run's own population.",
              # shortcut: row counts from $TRIDENT_DATASETS_ROOT at writing (2026-12-18); recount if a table changes.
              "- TabPFN's context is capped at 10,000 observed rows per column (`CONTEXT_ROWS`). It binds on "
              "`mimic-wide_natural` (65,366 rows, about 52,300 per training fold) and `mimic-wide-donor_tmatch_20nan` "
              "(46,501, about 37,200) wherever a column has more observed rows than the cap; `mimic-sofa` and "
              "`mimic-cardio` (11,082 rows, about 8,900 per fold) and their donor tables (2,143 and 1,292) stay under it."]
    out += ["## 1. Coverage", "\n".join(lines)]

    rows = [[f"{a} vs {_name(b)}", *(_group(against[(a, b, m)], _every, True) for m in METRICS)]
            for a in ("v2", "B2") for b in sources if b != a]
    out += ["## 2. Against each source: median gap · better / none / worse over the variants (descriptive)",
            markdown(["", *(_name(m) for m in METRICS)], rows),
            "No test across tables: the six variants are three cohorts twice (natural and tmatch). The TabPFN v2 PM rows "
            "cover the 3 natural variants only, the other rows all 6; plain against PM like for like is section 3's "
            "natural column. macro-F1 is higher-is-better; an em dash means no source logs the metric."]
    rows = [[f"{a} vs {_name(b)}", *(_group(against[(a, b, "impute_score")], level_of, level) for level in spec[2])]
            for a in ("v2", "B2") for b in sources if b != a]
    out += ["## 3. Natural and tmatch: impute_score median gap · better / none / worse (descriptive)",
            markdown(["", *spec[2]], rows)]

    out += ["## 4. Per variant, side by side (descriptive)",
            "Mean over folds: v2 on its own folds, each other source on the folds it shares with v2. `*` = fewer than 15 "
            "folds or fold pairs. TabPFN v2 PM ran on the natural variants only (em dash on tmatch)."]
    for metric in METRICS:
        rows = []
        for variant in MIMIC_GRID:
            own = arms["v2"].get(variant)
            folds = int(own[f"model/{metric}"].notna().sum()) if own is not None and f"model/{metric}" in own.columns else 0
            cells = [_num(_mean(arms["v2"], variant, f"model/{metric}")) + ("*" if 0 < folds < 5 * len(SEEDS) else "")]
            for b in sources[1:]:
                pair = against[("v2", b, metric)].get(variant)
                cells.append(DASH if pair is None else _num(pair.b) + ("*" if pair.folds < 5 * len(SEEDS) else ""))
            rows.append([variant, *cells])
        out += [f"{_name(metric)}:", markdown(["variant", *(_name(s) for s in sources)], rows)]

    out += ["## 5. Per variant, impute_score gap (Nadeau–Bengio call per variant, descriptive)"]
    for a in ("v2", "B2"):
        others = [b for b in sources if b != a]
        rows = [[variant, *(f"{_pct(p.gap)} ({p.call})" if (p := against[(a, b, "impute_score")].get(variant)) else DASH
                            for b in others)] for variant in MIMIC_GRID]
        out += [markdown(["variant", *(f"{a} vs {_name(b)}" for b in others)], rows)]
    return "\n\n".join(out) + "\n", True


ADDENDUM = ("Post-hoc, descriptive addendum to E236 Block 2, computed 2026-12-18 after Block 2's single read "
            "(docs/reports/e236-block2.md), requested by the user; not part of the pre-registered read, no call "
            "(`scripts/explore/e236_read.py 2 --ablation-by-rate`).")


def render_ablation(block: int, spec: Spec, arms: Mapping[str, Arm], status: Mapping[str, Mapping[str, str]],
                    offline: Mapping[str, Mapping[str, pd.DataFrame]], mismatches: Mapping[str, Mapping[str, str]],
                    extras: Mapping[str, int], offline_closed: bool = False) -> tuple[str, bool]:
    """Block 2's ablation (each row against the one before) by missingness rate, and B2 against TabPFN v2."""
    levels = spec[2]
    out = [ADDENDUM, "# E236 block 2: the ablation by missingness rate, and B2 against TabPFN v2", GAPS + "."]
    lines, readable = coverage(block, spec, arms, status, offline, extras, offline_closed)
    if not readable:
        return "\n\n".join([*out, "## Coverage", "\n".join(lines)]) + "\n", False
    lines.append(_check_line("TabPFN", mismatches["tabpfn"]))
    out += ["## Coverage", "\n".join(lines)]

    rows = []
    for step, before in (("v1+row", "v1"), ("B2", "v1+row"), ("v2", "B2")):
        pairs = _against(arms, step, before, "impute_score")
        rows.append([f"{step} vs {before}", *(_group(pairs, level_of, level) for level in levels), _group(pairs, _every, True)])
    pfn = _against(arms, "B2", "tabpfn", "impute_score")
    rows.append(["B2 vs TabPFN v2", *(_group(pfn, level_of, level) for level in levels), _group(pfn, _every, True)])
    out += ["## Ablation by rate: impute_score median gap · better / none / worse",
            markdown(["", *levels, "all"], rows),
            "Each ablation row against the one before, on the same folds; the last row is B2 against TabPFN v2 (not a step)."]

    large = ("pendigits", "letter")
    rows = [[v, _num(p.a), _num(p.b), f"{_pct(p.gap)} ({p.call})"] for v, p in pfn.items() if table_of(v) in large]
    order = {f"{table}_{level}": i for i, (table, level) in enumerate((t, lv) for t in large for lv in levels)}
    rows.sort(key=lambda row: order.get(row[0], len(order)))
    big = {v: p for v, p in pfn.items() if table_of(v) in large}
    out += ["## B2 against TabPFN v2 on pendigits and letter (impute_score, means over the paired folds)",
            markdown(["variant", "B2", "TabPFN v2", "B2 vs TabPFN v2"], rows),
            f"- pendigits and letter: median gap {_pct(float(np.median([p.gap for p in big.values()])) if big else float('nan'))}, "
            f"better / none / worse {_tally(big)} of {len(big)}.\n"
            f"- All {len(pfn)} Block 2 variants paired: median gap "
            f"{_pct(float(np.median([p.gap for p in pfn.values()])) if pfn else float('nan'))}, better / none / worse {_tally(pfn)}."]
    return "\n\n".join(out) + "\n", True


def read(block: int, root: Path, offline_root: Path, offline_closed: bool = False, spec: Spec | None = None,
         e237: bool = False, ablation: bool = False) -> tuple[str, bool]:
    spec = spec or ((E237[block], BLOCKS[block][1], BLOCKS[block][2]) if e237 else BLOCKS[block])
    gathered = gather(block, spec, root, offline_root)
    if ablation:
        return render_ablation(block, spec, *gathered, offline_closed=offline_closed)
    if block == 4:
        return render_block4(spec, *gathered, offline_closed=offline_closed)
    held = ""
    if e237:  # ticket 119: E237 is read once, after all 168 runs, so Block 1 waits for Block 3's B2 cells and back
        other = E237[4 - block]["B2"]
        done, status = finished_runs(root, other), last_status(root, other)
        still = sum((v, s) not in done and status.get(f"{v}_s{s}") != "FAILED" for v in grid(4 - block, BLOCKS[4 - block])
                    for s in SEEDS)
        if still:
            held = f"- **NOT READ: E237 is read once after all 168 runs: {still} cells of `{other}` still open.**"
    return render(block, spec, *gathered, offline_closed=offline_closed, held=held)


def _fake_run(root: Path, experiment: str, variant: str, seed: int, quality: float, ledgers: bool = False,
              population: str = "induced") -> None:
    """A run directory as cell.py leaves it, folds written out of order; mean/mode depends on (seed, fold) only. The
    noise depends on the seed only, so two arms' model folds differ by exactly their quality gap; the model's MAE
    runs against its quality, so a better impute_score comes with a worse MAE."""
    table = table_of(variant)
    numerical = table not in ("tic-tac-toe", "splice")
    categorical = not numerical_only(table)
    run = root / experiment / f"{variant}_s{seed}" / "results" / variant / "20261217_000000"
    (run / "metrics").mkdir(parents=True)
    (run / "metrics" / "cv_summary.json").write_text("{}")
    rng = np.random.default_rng(seed)
    rows = []
    for fold in (5, 3, 1, 4, 2):
        row: dict[str, float] = {"fold": fold, "total_seconds": 60.0}
        for source, level in (("", quality), ("/baseline/mean_mode", 1.0), ("/baseline/knn5", 0.9), ("/baseline/missforest", 0.8),
                              ("/baseline/condexp", 0.85)):
            stem = f"impute/{population}{source}"
            noise = 0.0 if source == "/baseline/mean_mode" else float(rng.normal(0, 0.01))
            row[f"{stem}/impute_score"] = level + noise
            if numerical:
                row[f"{stem}/rmse_num_z"] = level * (1 + fold / 100 + seed / 1e6) + noise
                row[f"{stem}/mae_num_z"] = 0.8 * (1.45 - level if not source else level) + noise
            if categorical:
                row[f"{stem}/acc_cat"] = 1 - level / 2 + noise
                row[f"{stem}/macro_f1_cat"] = 0.9 - level / 2 + noise
        rows.append(row)
    pd.DataFrame(rows).to_csv(run / "metrics" / "raw_fold_metrics.csv", index=False)
    if ledgers:
        (run / "imputation").mkdir()
        pd.DataFrame([{"fold": f, "column": "x", "population": population, "metric": "baseline/mean_mode/mae_num_z", "value": 1.0}
                      for f in range(1, 6)]).to_csv(run / "metrics" / "per_column_imputation.csv", index=False)
        for fold in range(1, 6):
            actual = np.linspace(-1, 1, 8)
            pd.DataFrame({"column": "x", "kind": "numerical", "population": population, "actual": actual,
                          "imputed": actual * quality}).to_csv(run / "imputation" / f"imputation_fold_{fold}_cells.csv", index=False)


def _fake_offline(path: Path, variant: str, seed: int, name: str, score: float, mean_mode_rmse_shift: float = 0.0,
                  mean_mode: bool = True, population: str = "induced", suffix: str = "") -> None:
    path.mkdir(parents=True, exist_ok=True)
    stem = f"impute/{population}/baseline"
    rows = []
    for fold in range(1, 6):
        row: dict[str, object] = {"variant": variant, "seed": seed, "fold": fold,
                                  f"{stem}/{name}/impute_score": score + fold / 1000,
                                  f"{stem}/{name}/rmse_num_z": score}
        if name == "tabpfn":
            row[f"{stem}/mean_mode/impute_score"] = 1.0
            if mean_mode and table_of(variant) not in ("tic-tac-toe", "splice"):
                row[f"{stem}/mean_mode/rmse_num_z"] = (1 + fold / 100 + seed / 1e6) * (1 + (mean_mode_rmse_shift if fold == 3 else 0))
            if mean_mode and not numerical_only(table_of(variant)):
                row[f"{stem}/mean_mode/acc_cat"] = 0.5
        else:
            row[f"{stem}/remasker/remask_paper"] = 1.0
        rows.append(row)
    pd.DataFrame(rows).to_csv(path / f"{variant}_s{seed}{suffix}.csv", index=False)


def selftest() -> None:
    # Pairing on (seed, fold), not position: B is written in another fold order.
    a = {"t_20nan": pd.DataFrame({"seed": 7001, "fold": [1, 2, 3, 4, 5], "model/impute_score": [0.1, 0.2, 0.3, 0.4, 0.5],
                                  "model/macro_f1_cat": [0.6, 0.7, 0.8, 0.9, 1.0]})}
    b = {"t_20nan": pd.DataFrame({"seed": 7001, "fold": [4, 1, 5, 2, 3], "model/impute_score": [0.45, 0.15, 0.55, 0.25, 0.35],
                                  "model/macro_f1_cat": [0.85, 0.55, 0.95, 0.65, 0.75]})}
    pair = compare(a, "model", b, "model", "impute_score")["t_20nan"]
    assert pair.call == "better" and pair.folds == 5 and abs(pair.gap - (-0.05 / 0.35)) < 1e-12, pair
    assert compare(a, "model", b, "model", "macro_f1_cat")["t_20nan"].call == "better"  # higher macro-F1 is better
    assert compare(b, "model", a, "model", "macro_f1_cat")["t_20nan"].call == "worse"
    # Holm on a known example, and the ticket's ReMasker arithmetic: 8 tables one way, exact p 2/256, times 5.
    assert holm({"x": 0.01, "y": 0.04, "z": 0.03}) == {"x": 0.03, "z": 0.06, "y": 0.06}
    eight = {f"t{i}_20nan": Pair(1.0, 1.0, -0.01 * (i + 1), "none", 5, (7001,)) for i in range(8)}
    result = across(eight, "impute_score")
    assert result.tables == 8 and result.p == 2 / 256 and result.a_ahead is True, result
    assert holm({"remasker": result.p, "a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0})["remasker"] == 0.0390625
    flipped = across({k: Pair(1, 1, -p.gap, "none", 5, (7001,)) for k, p in eight.items()}, "macro_f1_cat")
    assert flipped.a_ahead is True  # a positive macro-F1 gap is A ahead
    # The block 1 verdict.
    ahead, behind, flat, untested = Across(12, -0.05, 0.001, True), Across(12, 0.05, 0.001, False), Across(12, 0, 0.5, None), Across(0, np.nan, np.nan, None)
    assert primary_call(ahead, flat, ahead, 3) == "supported"
    assert primary_call(ahead, behind, ahead, 0) == "mixed"  # MAE significantly worse
    assert primary_call(ahead, untested, ahead, 0) == "mixed"  # a gate that cannot run does not pass
    assert primary_call(ahead, flat, flat, 4) == "mixed"
    assert primary_call(behind, flat, flat, 0) == "refuted"
    assert primary_call(ahead, flat, flat, 13) == "refuted"
    assert primary_call(flat, flat, flat, 0) == "mixed"
    assert primary_call(ahead, flat, behind, 0) == "mixed"  # the dist_score gate alone fails
    assert primary_call(ahead, flat, flat, 12) == "mixed"  # 12 worse is not yet refuted
    assert primary_call(untested, flat, flat, 0) == "not evaluable"
    zero = across({f"t{i}_20nan": Pair(1.0, 1.0, 0.0, "none", 15, SEEDS) for i in range(3)}, "mae_num_z")
    assert zero.p == 1.0 and not_worse(zero) is True, zero  # identical on every table is not worse
    # Blocks 2 and 3.
    assert tally_call(8, 1, 16) == "supported" and tally_call(7, 0, 16) == "mixed" and tally_call(8, 2, 16) == "mixed"
    assert tally_call(2, 3, 8) == "refuted" and tally_call(0, 0, 0) == "no variant"
    # E237, Block 1: Holm over the two calls turns a lone p = 0.03 from supported into mixed; gates keep their own p.
    near = Across(12, -0.05, 0.03, True)
    tests = {"v1": (near, flat, flat, 0), "v2": (Across(12, -0.01, 0.5, True), flat, flat, 0)}
    assert primary_call(*tests["v1"]) == "supported"
    calls = holm_calls(tests)
    assert calls["v1"][0] == "mixed" and abs(calls["v1"][1] - 0.06) < 1e-12 and calls["v2"] == ("mixed", 0.5), calls
    tests["v2"] = (Across(12, -0.05, 0.001, True), flat, flat, 0)  # Holm: 0.002, then max(0.002, 0.03)
    assert {b: c[0] for b, c in holm_calls(tests).items()} == {"v1": "supported", "v2": "supported"}
    tests["v1"] = (Across(12, 0.05, 0.03, False), flat, flat, 0)
    assert holm_calls(tests)["v1"][0] == "refuted"  # 0.03 < 0.05 after Holm, with the other arm ahead
    tests["v1"] = (near, flat, behind, 13)
    assert holm_calls(tests)["v1"][0] == "refuted"  # worse > 12 refutes whatever the p
    tests["v1"] = (untested, flat, flat, 0)
    lone = holm_calls(tests)["v1"]
    assert lone[0] == "not evaluable" and np.isnan(lone[1]), lone
    # Block 4's names, as report_common.table_of splits them.
    assert grid(4, BLOCKS[4]) == list(MIMIC_GRID)
    assert [(table_of(v), level_of(v)) for v in ("mimic-wide_natural", "mimic-wide-donor_tmatch_20nan")] == [
        ("mimic-wide", "natural"), ("mimic-wide-donor", "tmatch_20nan")]
    assert {table_of(v) for v in MIMIC_GRID} == set(BLOCKS[4][1]) and {level_of(v) for v in MIMIC_GRID} == set(BLOCKS[4][2])
    assert [offline_wanted("tabpfn_pm", v) for v in MIMIC_GRID] == [True] * 3 + [False] * 3
    assert all(offline_wanted("tabpfn", v) for v in MIMIC_GRID)

    with tempfile.TemporaryDirectory() as tmp:
        root, offline = Path(tmp), Path(tmp) / "e236-offline"
        # Six numerical tables, so that a Wilcoxon one way reaches p < 0.05 on MAE and Holm over five differs from six.
        tables = ("wdbc", "segment", "texture", "diabetes", "wall-robot-navigation", "climate-model-simulation-crashes",
                  "tic-tac-toe", "cmc")
        spec1: Spec = (BLOCKS[1][0], tables, ("20nan", "40nan"))
        variants1 = [f"{table}_{level}" for table in tables for level in spec1[2]]
        for variant in variants1:
            for seed in SEEDS:
                _fake_run(root, "e236-b1-v2", variant, seed, 0.70, ledgers=variant == "wdbc_20nan")
                if (variant, seed) not in (("wdbc_40nan", 7003), ("cmc_40nan", 7003)):  # FAILED; still running
                    _fake_run(root, "e236-b1-v1", variant, seed, 0.70 if variant == "texture_20nan" else 0.75,
                              ledgers=variant == "wdbc_20nan")
                _fake_offline(offline / "tabpfn", variant, seed, "tabpfn", 0.72,
                              0.01 if (variant, seed) == ("cmc_20nan", 7002) else 0.0, mean_mode=variant != "diabetes_40nan")
                if numerical_only(table_of(variant)):
                    _fake_offline(offline / "remasker", variant, seed, "remasker", 0.9)
        for arm in ("v2", "v1"):  # off the grid: another seed, another table
            _fake_run(root, f"e236-b1-{arm}", "wdbc_20nan", 11, 0.5)
            _fake_run(root, f"e236-b1-{arm}", "churn_20nan", 7001, 0.5)
        (root / "e236-b1-v1" / "progress.log").write_text(
            "2026-12-17 10:00:00 -0300 start wdbc_40nan_s7003 (card 0)\n2026-12-17 10:05:00 -0300 FAILED wdbc_40nan_s7003\n")
        (root / "e236-b1-v2" / "progress.log").write_text("2026-12-17 11:00:00 -0300 FAILED wdbc_20nan_s7001\n")
        text, complete = read(1, root, offline, spec=spec1)
        assert not complete and "NOT READ: 1 cells" in text and "## 2. Calls" not in text and "mean/mode check" not in text, text
        _fake_run(root, "e236-b1-v1", "cmc_40nan", 7003, 0.75)

        arms, _, _, mismatches, extras = gather(1, spec1, root, offline)
        assert extras == {"v2": 2, "v1": 2} and "churn_20nan" not in arms["v2"] and len(arms["v2"]["wdbc_20nan"]) == 15
        rmse = compare(arms["v2"], "model", arms["v1"], "model", "rmse_num_z")
        assert "tic-tac-toe_20nan" not in rmse and "cmc_20nan" in rmse, rmse  # all-categorical tic-tac-toe dropped
        assert rmse["wdbc_40nan"].seeds == (7001, 7002) and rmse["wdbc_40nan"].folds == 10
        assert set(compare(arms["v2"], "model", arms["v1"], "model", "macro_f1_cat")) == {
            f"{table}_{level}" for table in ("tic-tac-toe", "cmc") for level in spec1[2]}
        assert set(compare(arms["v2"], "model", arms["v1"], "model", "dist_score")) == {"wdbc_20nan"}
        assert not compare(arms["v2"], "model", arms["v2"], "bar", "dist_score")  # baselines log no dist_score
        assert set(mismatches) == {"tabpfn"}, mismatches  # no PM outside block 4
        bad = mismatches["tabpfn"]
        assert set(bad) == {"cmc_20nan", "diabetes_40nan"} and "seed 7002 fold 3" in bad["cmc_20nan"]
        assert bad["diabetes_40nan"].startswith("unchecked"), bad
        assert set(compare(arms["v2"], "model", arms["v2"], "tabpfn", "impute_score")) == set(variants1) - set(bad)
        tally = counts(compare(arms["v2"], "model", arms["v1"], "model", "impute_score"))
        assert tally == (15, 1, 0)  # texture_20nan ties; against the bar it would be 16 / 0 / 0

        text, complete = read(1, root, offline, spec=spec1)
        assert complete
        for needle in (
            "FAILED: wdbc_20nan_s7001 (run present, read).", "FAILED: wdbc_40nan_s7003.", "wdbc_40nan (seeds 7001, 7002)",
            "Runs outside the grid, not read: 2.", "diabetes_40nan: unchecked", "NaN folds dropped): wdbc_40nan (10).",
            "**ReMasker** offline CSVs: 36 / 36", "**Primary call, v2 against v1: MIXED**",
            "variants: better {} / none {} / worse {} of 16".format(*tally),
            "- MAE gate over 7 tables with numerical cells: p = 0.0156, v2 ahead: False, fails",
            "- dist_score gate over 1 tables: p = —, v2 ahead: None, not evaluable",
            "| 0.00781 | 0.0391 | v2 ahead of bar |",  # Holm over the five opponents: 5 × 2/256 (over six, 0.0469)
            "| table | v2 | v1 | bar | missForest | strong_live | TabPFN v2 | ReMasker | v2 vs v1 gap |",
            "RMSE (z):", "MAE (z):", "macro-F1:", "dist_score:", "## 7. By table type",
        ):
            assert needle in text, needle
        impute_table = text.split("## 5.")[1].split("RMSE (z):")[0]
        rows = {line.split(" | ")[0]: line for line in impute_table.splitlines() if line.startswith("| ")}
        assert rows["| wdbc"].count("*") == 2 and rows["| cmc"].count("*") == 1, rows  # v1 short a seed; TabPFN a level

        for block, block_tables, levels in ((2, ("pendigits", "letter"), ("20nan", "60nan")), (3, ("vehicle", "biodeg"), BLOCKS[3][2])):
            spec: Spec = (BLOCKS[block][0], block_tables, levels)
            for variant in (f"{table}_{level}" for table in block_tables for level in levels):
                for seed in SEEDS:
                    for arm, experiment in spec[0].items():
                        _fake_run(root, experiment, variant, seed, {"v2": 0.7, "B2": 0.72, "v1+row": 0.74}.get(arm, 0.76))
                    if block == 2 or variant == "vehicle_marf_60nan":  # block 3: TabPFN on 1 of 4 variants
                        _fake_offline(offline / "tabpfn", variant, seed, "tabpfn", 0.76)
            text, complete = read(block, root, offline, spec=spec)
            assert complete == (block == 2), text  # block 3 waits on its missing TabPFN CSVs
            if block == 3:
                text, complete = read(block, root, offline, offline_closed=True, spec=spec)
                assert complete and "Offline lanes declared closed" in text
                assert "v2 against TabPFN v2: **mixed**, better / none / worse 1 / 0 / 0 of 1 paired (4 in the block)" in text, text
                assert "| v2 | TabPFN v2 | 1 | 1 | " in text and "| mixed | 1 / 0 / 0 |" in text, text  # section 3, same n
                assert "v2 against v1: **supported**" in text and "MAR (marf_60nan)" in text and "marf_60nan: " in text
            assert ("## 8. pendigits and letter" in text) == (block == 2), text
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                main(["3", "--root", str(root)])  # the full block 3 grid: still open here
            except SystemExit as stop:
                assert stop.code == 3
            else:
                raise AssertionError("an open block must exit non-zero")

        # Block 2's post-hoc addendum: the ablation by rate and B2 against TabPFN v2.
        spec2: Spec = (BLOCKS[2][0], ("pendigits", "letter"), ("20nan", "60nan"))
        text, complete = read(2, root, offline, spec=(spec2[0], spec2[1], ("20nan", "80nan")), ablation=True)
        assert not complete and "NOT READ" in text and "| B2 vs v1+row |" not in text, text  # 80nan never ran
        text, complete = read(2, root, offline, spec=spec2, ablation=True)
        assert complete and text.splitlines()[0] == ADDENDUM, text
        for needle in ("|  | 20nan | 60nan | all |", "| v1+row vs v1 | -2.6% · 2 / 0 / 0 | -2.6% · 2 / 0 / 0 | -2.6% · 4 / 0 / 0 |",
                       "| B2 vs v1+row | ", "| v2 vs B2 | ", "| B2 vs TabPFN v2 | ", "| pendigits_20nan | 0.7260 | 0.7630 | -4.8% (better) |",
                       "- pendigits and letter: median gap", "better / none / worse 4 / 0 / 0 of 4.", "- All 4 Block 2 variants paired"):
            assert needle in text, needle
        assert read(2, root, offline, spec=spec2)[0].count("\n") > 20  # the pre-registered read is untouched

        # E237: B2 as A on Blocks 1 and 3, E236's v1 and v2 runs as opponents.
        for variant in variants1:
            for seed in SEEDS:
                _fake_run(root, "e237-b1-b2", variant, seed, 0.68)
        text, complete = read(1, root, offline, spec=(E237[1], tables, spec1[2]))
        assert complete and text.startswith("# E237 block 1 (ticket 119"), text
        for needle in ("**Call, B2 against v1: ", "**Call, B2 against v2: ", "Holm p over the two calls = ", "B2 ahead: ",
                       "**B2** (`e237-b1-b2`): 48 / 48 runs", "| B2 | bar | ", "| v1 | bar | ", "| v2 | bar | ",
                       "| table | B2 | v1 | v2 | bar | missForest | strong_live | TabPFN v2 | ReMasker | B2 vs v1 gap |",
                       "Holm runs over the opponents other than v1 and v2", "## 4. Panel, B2 against each", "| B2 vs v2 | "):
            assert needle in text, needle
        section3 = text.split("## 3.")[1].split("## 4.")[0]
        assert "Primary call" not in text and "| v1 | v2 |" not in section3 and "| v2 | v1 |" not in section3, section3
        opponents_rows = [line for line in section3.splitlines() if line.startswith("| B2 |")]
        assert len(opponents_rows) == 7 and sum("v1" in r or "| v2 |" in r for r in opponents_rows) == 2, opponents_rows
        # Read once after all 168 runs (ticket 119): Block 1 complete, Block 3's B2 absent, so no score yet.
        text, complete = read(1, root, offline, spec=(E237[1], tables, spec1[2]), e237=True)
        assert not complete and "24 cells of `e237-b3-b2` still open" in text and "**Call" not in text, text
        for variant in (f"{table}_{level}" for table in ("vehicle", "biodeg") for level in BLOCKS[3][2]):
            for seed in SEEDS:
                _fake_run(root, "e237-b3-b2", variant, seed, 0.72)
        assert "12 cells of `e237-b3-b2` still open" in read(1, root, offline, spec=(E237[1], tables, spec1[2]), e237=True)[0]
        (root / "e237-b3-b2" / "progress.log").write_text(
            "".join(f"x FAILED {t}_{lv}_s{s}\n" for t in ("pendigits", "letter") for lv in BLOCKS[3][2] for s in SEEDS))
        text, complete = read(1, root, offline, spec=(E237[1], tables, spec1[2]), e237=True)
        assert complete and "**Call, B2 against v1: " in text, text
        text, complete = read(3, root, offline, offline_closed=True, spec=(E237[3], ("vehicle", "biodeg"), BLOCKS[3][2]))
        assert complete and text.startswith("# E237 block 3"), text
        for needle in ("- B2 against v1: **supported**, better / none / worse 4 / 0 / 0", "- B2 against v2: **refuted**",
                       "- B2 against TabPFN v2: ", "marf_60nan: ", "| B2 | v2 | 2 | 4 | "):
            assert needle in text, needle
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            for argv in (["2", "--e237"], ["4", "--e237"], ["1", "--ablation-by-rate"], ["3", "--e237", "--ablation-by-rate"]):
                try:
                    main([*argv, "--root", str(root)])
                except SystemExit as stop:
                    assert stop.code == 2, argv
                else:
                    raise AssertionError(f"{argv} must be refused")

        # Block 4: natural variants scored on the masked population, PM CSVs (_ctx20) on the natural ones only.
        for variant in MIMIC_GRID:
            population = "masked" if level_of(variant) == "natural" else "induced"
            for seed in SEEDS:
                for arm, experiment in BLOCKS[4][0].items():
                    _fake_run(root, experiment, variant, seed, {"v2": 0.70, "v1": 0.75, "B2": 0.72}[arm],
                              ledgers=variant == "mimic-sofa_natural", population=population)
                _fake_offline(offline / "tabpfn", variant, seed, "tabpfn", 0.74, population=population)
                if (variant, seed) != ("mimic-wide_natural", 7003):  # the last PM CSV, still running
                    _fake_offline(offline / "tabpfn", variant, seed, "tabpfn", 0.78, population=population, suffix="_ctx20",
                                  mean_mode_rmse_shift=0.01 if (variant, seed) == ("mimic-cardio_natural", 7002) else 0.0)
        text, complete = read(4, root, offline)
        assert not complete and "NOT READ: 1 cells" in text and "**TabPFN v2 PM** offline CSVs: 8 / 9" in text, text
        assert "**TabPFN v2** offline CSVs: 18 / 18" in text and "mean/mode check" not in text, text
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                main(["4", "--root", str(root)])
            except SystemExit as stop:
                assert stop.code == 3
            else:
                raise AssertionError("an open block 4 must exit 3")
        _fake_offline(offline / "tabpfn", "mimic-wide_natural", 7003, "tabpfn", 0.78, population="masked", suffix="_ctx20")
        pm = read_offline(offline / "tabpfn", ["mimic-sofa_natural"], "_ctx20")["mimic-sofa_natural"]
        plain = read_offline(offline / "tabpfn", ["mimic-sofa_natural"])["mimic-sofa_natural"]
        assert len(pm) == len(plain) == 15 and (pm["impute/masked/baseline/tabpfn/rmse_num_z"] == 0.78).all()
        assert (plain["impute/masked/baseline/tabpfn/rmse_num_z"] == 0.74).all()  # the plain lookup skips _ctx20
        _fake_offline(offline / "tabpfn", "mimic-sofa-donor_tmatch_20nan", 7001, "tabpfn", 0.5, suffix="_ctx20")  # never read
        arms, _, offline_csvs, mismatches, _ = gather(4, BLOCKS[4], root, offline)
        assert arms["v2"]["mimic-sofa_natural"]["population"].iloc[0] == "masked"
        assert arms["B2"]["mimic-sofa-donor_tmatch_20nan"]["population"].iloc[0] == "induced"
        assert set(compare(arms["v2"], "model", arms["v1"], "model", "dist_score")) == {"mimic-sofa_natural"}  # masked ledgers
        assert set(offline_csvs["tabpfn_pm"]) == set(MIMIC_GRID[:3]) and mismatches["tabpfn"] == {}, mismatches
        assert set(mismatches["tabpfn_pm"]) == {"mimic-cardio_natural"}, mismatches  # excluded from PM only
        text, complete = read(4, root, offline)
        assert complete and text.startswith("# E236 block 4 (MIMIC-IV"), text
        for word in ("## 2. Calls", "Holm", "Wilcoxon", "supported", "refuted", "mixed", "ahead of", "behind", "Primary"):
            assert word not in text, word  # descriptive only
        for needle in ("**TabPFN mean/mode check** (CSV against each run's own, every mean/mode metric, rel tol 1e-6): every shared",
                       "**TabPFN PM mean/mode check**", "mimic-cardio_natural: v2 seed 7002 fold 3", "0.5th and 99.5th percentiles",
                       "| variant | v2 | v1 | B2 | bar | missForest | strong_live | TabPFN v2 | TabPFN v2 PM |",
                       "| v2 vs TabPFN v2 PM | ", "| B2 vs v2 | ", "|  | natural | tmatch_20nan |"):
            assert needle in text, needle
        impute_table = text.split("## 4.")[1].split("RMSE (z):")[0]
        cells = {line.split(" | ")[0][2:]: line.split(" | ") for line in impute_table.splitlines() if line.startswith("| mimic")}
        assert cells["mimic-sofa-donor_tmatch_20nan"][-1] == "— |" and cells["mimic-sofa-donor_tmatch_20nan"][-2] != DASH, cells
        assert cells["mimic-cardio_natural"][-1] == "— |" and cells["mimic-cardio_natural"][-2] != DASH  # PM mismatch only
        assert cells["mimic-sofa_natural"][-1] == "0.7830 |" and cells["mimic-sofa_natural"][3] == "0.7260", cells
        levels_table = text.split("## 3.")[1].split("## 4.")[0]
        pm_row = next(line for line in levels_table.splitlines() if line.startswith("| v2 vs TabPFN v2 PM |"))
        assert pm_row.endswith("| — |") and "2 / 0 / 0" in pm_row, pm_row  # sofa and wide natural; cardio excluded


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("block", nargs="?", type=int, choices=sorted(BLOCKS))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--offline", type=Path, help="default <root>/e236-offline")
    parser.add_argument("--offline-closed", action="store_true",
                        help="the offline lanes have ended: read missing offline CSVs as failed passes, not open ones")
    parser.add_argument("--e237", action="store_true", help="E237 (ticket 119): B2 as A on block 1 or 3")
    parser.add_argument("--ablation-by-rate", action="store_true",
                        help="block 2's post-hoc addendum: the ablation by rate and B2 against TabPFN v2")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    if args.block is None:
        parser.error("a block (1 to 4) or --selftest")
    if args.e237 and args.block not in E237:
        parser.error("--e237 reads block 1 or 3")
    if args.ablation_by_rate and (args.block != 2 or args.e237):
        parser.error("--ablation-by-rate reads E236's block 2 only")
    text, complete = read(args.block, args.root, args.offline or args.root / "e236-offline", args.offline_closed,
                          e237=args.e237, ablation=args.ablation_by_rate)
    print(text, end="")
    if not complete:
        sys.exit(3)  # coverage only: the block is still open (argparse errors exit 2)


if __name__ == "__main__":
    main()

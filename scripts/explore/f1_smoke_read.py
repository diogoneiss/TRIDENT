"""Exploration (CLAUDE.md, "Two modes"): two arms of the 18-variant mini-benchmark read against each other and against
TabPFN v2, from the files scripts/explore/cell.py leaves, never from the store. Written for F1 (row attention):
A = ``f1-ra``, B = ``f1-b2``.

    TRIDENT_DATASETS_ROOT=... uv run --python 3.11 python -B scripts/explore/f1_smoke_read.py <A> <B> [--tabpfn DIR] [--seed 11]

``<A>``/``<B>``: experiment directories (/scratch/diogoneiss/explore/<experiment>). Variants: the 18 of
``v2-ref/list.txt``, one seed; a missing one is listed, never refused. Each variant is read on ``induced``, ``masked``
for mimic-sofa_natural (``report.fold_metrics``).

Measures: the recorded ``impute_score``, ``rmse_num_z``, ``mae_num_z``, ``macro_f1_cat``; ``dist_score`` from the
ledgers (``report.fold_dist_scores``); ``sw_score`` = SW / SW(mean/mode) on the fold rebuild of ``e238_panel.item_unit``
(the arm's own ledger as the fills, training-fold vocabulary one-hot + unseen slot / sqrt 2, 2048 directions
``rng[seed, fold]``); ``seconds``, the fold's ``total_seconds`` (pre-training + decode training). Gap = (A − B) / B of the
paired fold means (``e236_read.compare``); only macro-F1 is higher-is-better. Tally = better / none / worse by the
Nadeau-Bengio 95% interval per variant; Wilcoxon two-sided over variants. ``F1_READ_PROCESSES`` (default 4) SW workers.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per SW worker, before numpy loads
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import sys  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.explore.e236_read import (  # noqa: E402
    DASH, MEAN_MODE, Arm, Pair, _group, _pct, _tally, _values, attach, compare, level_of, tabpfn_mismatches)
from scripts.explore.e238_panel import Item, Task, run_items  # noqa: E402
from scripts.explore.e238_panel import population as panel_population  # noqa: E402
from scripts.explore.offline_mean_mode_check import read_csvs  # noqa: E402
from scripts.explore.report import finished_runs, fold_metrics, markdown, summarise  # noqa: E402

LIST = Path("/scratch/diogoneiss/explore/v2-ref/list.txt")
RECORDED = ("impute_score", "rmse_num_z", "mae_num_z", "macro_f1_cat")
MEASURES = (*RECORDED, "dist_score", "sw_score", "seconds")
PROCESSES = int(os.environ.get("F1_READ_PROCESSES", "4"))


def expected_variants(seed: int, path: Path = LIST) -> list[str]:
    return [v for v, s in (line.split() for line in path.read_text().splitlines() if line.strip()) if int(s) == seed]


def load(arm: Path, variants: Sequence[str], seed: int, notes: list[str], sw: bool = True) -> tuple[Arm, dict[str, float]]:
    """Per finished variant, one row per fold (``population``, ``model/<measure>``, ``mean_mode/<metric>``), and the
    cell's wall time in seconds (run directory's start stamp to ``cv_summary.json``)."""
    arm_rows: Arm = {}
    wall: dict[str, float] = {}
    runs = {v: run for (v, s), run in finished_runs(arm.parent, arm.name).items() if s == seed and v in variants}
    for variant, run in sorted(runs.items()):
        population, frame = fold_metrics(run, seed)
        raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv")
        frame["population"] = population
        frame["model/seconds"] = _values(raw, "total_seconds")
        for metric in MEAN_MODE:
            frame[f"mean_mode/{metric}"] = _values(raw, f"impute/{population}/baseline/mean_mode/{metric}")
        arm_rows[variant] = frame
        if len(frame) != 5 or not np.isfinite(frame["model/impute_score"]).all():
            notes.append(f"- {arm.name}/{variant}: {len(frame)} folds, impute_score {frame['model/impute_score'].tolist()}")
        # The stamp is the cell process's local time; read as ours (same TZ on medusa1's shells).
        started = datetime.strptime(run.name, "%Y%m%d_%H%M%S").timestamp()
        wall[variant] = (run / "metrics" / "cv_summary.json").stat().st_mtime - started
    if not sw:
        return arm_rows, wall
    tasks = []
    for variant, run in sorted(runs.items()):
        if arm_rows[variant]["population"].iloc[0] != panel_population(variant):
            notes.append(f"- {arm.name}/{variant}: read on {arm_rows[variant]['population'].iloc[0]}, the SW rebuild expects "
                         f"{panel_population(variant)}; no sw_score")
            continue
        tasks.append(Task(Item(variant, seed, 0), run, {}))
    for result in run_items(tasks, min(PROCESSES, len(tasks)) if tasks else 1):
        notes += [f"- {arm.name}: SW not computed, {problem}" for problem in result.problems]
        scores = {row.fold: row.sw_score for row in result.rows if row.method == "b2"}
        frame = arm_rows[result.item.variant]
        frame["model/sw_score"] = frame["fold"].map(scores).astype(float)
    return arm_rows, wall


def coverage(name: str, arm: Path, rows: Arm, variants: Sequence[str], seed: int) -> str:
    missing = [v for v in variants if v not in rows]
    started = [v for v in missing if (arm / f"{v}_s{seed}").exists()]
    text = f"- {name} (`{arm}`): {len(rows)} of {len(variants)} finished"
    if missing:
        text += f"; missing {', '.join(missing)}" + (f" (started, not finished: {', '.join(started)})" if started else "")
    return text


def summary_line(measure: str, pairs: Mapping[str, Pair]) -> str:
    """``report.summarise`` (median gap, >1% each way, Wilcoxon over variants) and the Nadeau-Bengio tally."""
    gaps = [p.gap for p in pairs.values()]
    return summarise(measure, gaps) + f", NB 95% better / none / worse {_tally(pairs)}"


def _arrow(pair: Pair) -> str:
    return {"better": " ↑", "worse": " ↓"}.get(pair.call, "")


def section(title: str, a: Arm, b: Arm, b_source: str, measures: Sequence[str], groups: bool = True) -> tuple[str, dict[str, dict[str, Pair]]]:
    pairs = {m: compare(a, "model", b, b_source, m) for m in measures}
    variants = sorted({v for p in pairs.values() for v in p})
    rows = [[v, *(_pct(pairs[m][v].gap) + _arrow(pairs[m][v]) if v in pairs[m] else DASH for m in measures)] for v in variants]
    parts = [f"## {title}",
             "Gap (A − B) / B of paired fold means; ↑/↓ the Nadeau-Bengio 95% interval excludes 0 (A better/worse, in "
             "the measure's own direction; only macro-F1 is higher-is-better).",
             markdown(["variant", *measures], rows),
             "\n".join(summary_line(m, pairs[m]) for m in measures)]
    if groups:
        for label, key in (("table", table_of), ("rate group", level_of)):
            values = list(dict.fromkeys(key(v) for v in variants))
            parts.append(f"Median gap · better / none / worse, by {label}:\n\n"
                         + markdown([label, *measures], [[g, *(_group(pairs[m], key, g) for m in measures)] for g in values]))
    return "\n\n".join(parts), pairs


def keep_rule(pairs: Mapping[str, Mapping[str, Pair]]) -> str:
    """docs/exploration/README.md: median impute_score gain >= 1%, no variant > 3% worse, MAE and dist_score not worse
    (read as: median gap <= 0 over the variants that have the measure)."""
    def gaps(measure: str) -> dict[str, float]:
        return {v: p.gap for v, p in pairs.get(measure, {}).items() if np.isfinite(p.gap)}
    score, mae, dist = gaps("impute_score"), gaps("mae_num_z"), gaps("dist_score")
    if not score or not mae or not dist:
        return "**Keep rule:** not evaluable (no paired impute_score, MAE or dist_score)."
    median = float(np.median(list(score.values())))
    worst = max(score, key=lambda v: score[v])
    mae_median, dist_median = float(np.median(list(mae.values()))), float(np.median(list(dist.values())))
    checks = [(f"impute_score median {_pct(median)} (≤ −1.0%)", median <= -0.01),
              (f"worst variant {worst} {_pct(score[worst])} (≤ +3.0%)", score[worst] <= 0.03),
              (f"MAE median {_pct(mae_median)} (≤ 0)", mae_median <= 0),
              (f"dist_score median {_pct(dist_median)} (≤ 0)", dist_median <= 0)]
    verdict = "KEEP" if all(ok for _, ok in checks) else "DROP"
    return (f"**Keep rule (README, A vs B, {len(score)} variants): {verdict}** — "
            + "; ".join(f"{text} {'ok' if ok else 'FAILS'}" for text, ok in checks) + ".")


def timing(names: tuple[str, str], arms: tuple[Arm, Arm], walls: tuple[Mapping[str, float], Mapping[str, float]]) -> str:
    def minutes(arm: Arm, variant: str) -> float:
        return float(arm[variant]["model/seconds"].sum()) / 60 if variant in arm else float("nan")
    variants = sorted(set(arms[0]) | set(arms[1]))
    rows = []
    for v in [*variants, "total (paired)"]:
        both = [x for x in variants if x in arms[0] and x in arms[1]] if v.startswith("total") else [v]
        values = [sum(minutes(arm, x) for x in both) for arm in arms] + [sum(wall.get(x, np.nan) for x in both) / 60 for wall in walls]
        ratio = values[0] / values[1] if both and values[1] else float("nan")
        rows.append([v, *(f"{x:.1f}" if both and np.isfinite(x) else DASH for x in values),
                     f"{ratio:.2f}×" if np.isfinite(ratio) else DASH])
    return ("## Time per cell (minutes)\n\nTraining = sum over the 5 folds of `total_seconds` (the `seconds` row "
            "above, per fold); wall = run directory's start stamp (local time) to `cv_summary.json`'s mtime, a "
            "cross-check: the two agreed within about 1% on v2-ref, so whatever lies outside `total_seconds` was small "
            "there; a wider gap under row attention would be its evaluation-time bank. "
            "Cells sharing a GPU at P=3–4 make both contention-dependent.\n\n"
            + markdown(["variant", f"{names[0]} training", f"{names[1]} training", f"{names[0]} wall", f"{names[1]} wall",
                        "training A/B"], rows))


def against_tabpfn(names: tuple[str, str], arms: tuple[Arm, Arm], tabpfn: Path, seed: int) -> str:
    variants = set(arms[0]) | set(arms[1])
    csvs = {v: f[f["seed"] == seed] for v, f in read_csvs(tabpfn).items() if v in variants}
    csvs = {v: f for v, f in csvs.items() if len(f)}
    bad = tabpfn_mismatches(dict(zip(names, arms)), csvs)
    unchecked = sum(why.startswith("unchecked") for why in bad.values())
    lines = [f"Mean/mode check (`e236_read.tabpfn_mismatches`: the CSV's mean/mode against each arm's own, every fold, "
             f"rel 1e-6): {len(csvs)} TabPFN CSVs for seed {seed}, {len(bad) - unchecked} mismatched, {unchecked} unchecked."]
    lines += [f"- excluded {v}: {why}" for v, why in sorted(bad.items())]
    if no_csv := sorted(variants - set(csvs)):
        lines.append(f"- no TabPFN CSV for seed {seed}: {', '.join(no_csv)}")
    parts = ["## Against TabPFN v2 (recorded measures; A = the arm, B = TabPFN v2)", "\n".join(lines)]
    for name, arm in zip(names, arms):
        joined = attach(arm, csvs, "tabpfn", skip=frozenset(bad))
        text, _ = section(f"{name} vs TabPFN v2", joined, joined, "tabpfn", RECORDED)
        parts.append(text.replace("## ", "### ", 1))
    return "\n\n".join(parts)


def read(a: Path, b: Path, tabpfn: Path | None, seed: int, variants: Sequence[str], sw: bool = True) -> str:
    notes: list[str] = []
    arm_a, wall_a = load(a, variants, seed, notes, sw)
    arm_b, wall_b = load(b, variants, seed, notes, sw)
    names = (a.name, b.name)
    incomplete = [n for n in notes if "folds, impute_score" in n]
    parts = [f"# {names[0]} (A) vs {names[1]} (B), seed {seed}",
             "## Coverage\n\n" + "\n".join([coverage(names[0], a, arm_a, variants, seed), coverage(names[1], b, arm_b, variants, seed),
                                               *(["Runs with a missing or non-finite fold (their other folds are paired):", *incomplete]
                                                 if incomplete else [])])]
    measures = MEASURES if sw else tuple(m for m in MEASURES if m != "sw_score")
    text, pairs = section(f"{names[0]} vs {names[1]}", arm_a, arm_b, "model", measures)
    parts += [text, keep_rule(pairs), timing(names, (arm_a, arm_b), (wall_a, wall_b))]
    if tabpfn is not None:
        parts.append(against_tabpfn(names, (arm_a, arm_b), tabpfn, seed))
    if rest := [n for n in notes if n not in incomplete]:
        parts.append("## Not computed\n\n" + "\n".join(rest))
    return "\n\n".join(parts) + "\n"


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    parser.add_argument("--tabpfn", type=Path)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args(argv)
    for arm in (args.a, args.b):
        if not arm.is_dir():
            sys.exit(f"no experiment directory {arm}")
    print(read(args.a, args.b, args.tabpfn, args.seed, expected_variants(args.seed)), end="")


if __name__ == "__main__":
    main()

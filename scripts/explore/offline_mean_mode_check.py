"""Exploration (CLAUDE.md, "Two modes"): do an offline pass's CSVs score the same folds and cells as the TRIDENT runs?

    uv run --python 3.11 python -B scripts/explore/offline_mean_mode_check.py <offline_dir> <arm_dir> [<arm_dir> ...]

``<offline_dir>`` holds ``<variant>_s<seed>.csv`` from an offline runner (macode_run, remasker_run, notmiwae_run,
tabpfn_cell); ``<arm_dir>`` is an experiment directory of runs (e.g. /scratch/diogoneiss/explore/e237-b1-b2), found as
scripts/explore/report.py finds them. On every (variant, seed, fold) both sides have, each population the run scored,
the CSV's ``impute/<population>/baseline/mean_mode/*`` must equal the run's own at rel tol 1e-6
(``e236_read.tabpfn_mismatches``, which compares on the run's population, applied once per population).

Prints mismatches, then what could not be checked (no run, a seed or fold without its pair, no mean/mode metric).
Exit 1 on any mismatch, 2 when nothing mismatched but something could not be checked, 0 otherwise.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.explore.e236_read import MEAN_MODE, Arm, _values, tabpfn_mismatches  # noqa: E402
from scripts.explore.report import finished_runs  # noqa: E402

_CSV = re.compile(r"(.+)_s(\d+)\.csv")
POPULATIONS = ("induced", "masked")


def read_csvs(directory: Path) -> dict[str, pd.DataFrame]:
    """Every ``<variant>_s<seed>.csv`` (no ``.partial``, no ``_ctx`` suffix), seeds concatenated."""
    parts: dict[str, list[pd.DataFrame]] = {}
    for path in sorted(directory.glob("*.csv")):
        if match := _CSV.fullmatch(path.name):
            parts.setdefault(match[1], []).append(pd.read_csv(path))
    return {variant: pd.concat(frames, ignore_index=True).astype({"seed": int, "fold": int}) for variant, frames in parts.items()}


def read_arm(arm_dir: Path, population: str) -> Arm:
    """Per variant, one row per (seed, fold) of each run that scored ``population``: its mean/mode metrics on it."""
    parts: dict[str, list[pd.DataFrame]] = {}
    for (variant, seed), run in sorted(finished_runs(arm_dir.parent, arm_dir.name).items()):
        raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv")
        if f"impute/{population}/impute_score" not in raw.columns:
            continue
        rows = pd.DataFrame({"seed": seed, "fold": raw["fold"].astype(int), "population": population})
        for metric in MEAN_MODE:
            rows[f"mean_mode/{metric}"] = _values(raw, f"impute/{population}/baseline/mean_mode/{metric}")
        parts.setdefault(variant, []).append(rows)
    return {variant: pd.concat(frames, ignore_index=True) for variant, frames in parts.items()}


def check(offline_dir: Path, arm_dirs: Sequence[Path]) -> tuple[dict[str, str], dict[str, str]]:
    """(mismatches, unchecked), each variant -> why."""
    csvs = read_csvs(offline_dir)
    arms = {f"{arm.name}/{population}": read_arm(arm, population) for arm in arm_dirs for population in POPULATIONS}
    found = tabpfn_mismatches(arms, csvs)
    mismatches = {v: why.replace("TabPFN CSV", "offline CSV") for v, why in found.items() if not why.startswith("unchecked")}
    unchecked = {v: why for v, why in found.items() if why.startswith("unchecked")}
    for variant, frame in sorted(csvs.items()):
        if variant in mismatches:
            continue
        runs = [arm[variant] for arm in arms.values() if variant in arm]
        if not runs:
            unchecked[variant] = "no finished run in any arm"
            continue
        ours = set(zip(frame["seed"], frame["fold"]))
        theirs = {pair for run in runs for pair in zip(run["seed"], run["fold"])}
        if missing := sorted(ours - theirs):
            unchecked.setdefault(variant, f"(seed, fold) without a run: {missing}")
    return mismatches, unchecked


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        sys.exit(__doc__)
    offline_dir, arm_dirs = Path(argv[0]), [Path(arg) for arg in argv[1:]]
    for arm in arm_dirs:
        if not arm.is_dir():
            sys.exit(f"no arm directory {arm}")
    if not read_csvs(offline_dir):
        sys.exit(f"no <variant>_s<seed>.csv in {offline_dir}")
    mismatches, unchecked = check(offline_dir, arm_dirs)
    for variant, why in sorted(mismatches.items()):
        print(f"MISMATCH {variant}: {why}")
    for variant, why in sorted(unchecked.items()):
        print(f"UNCHECKED {variant}: {why}")
    print(f"{len(read_csvs(offline_dir))} variants, {len(mismatches)} mismatched, {len(unchecked)} not fully checked")
    return 1 if mismatches else 2 if unchecked else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

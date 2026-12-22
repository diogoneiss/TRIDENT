"""Compact report of an exploration experiment (CLAUDE.md, "Two modes"), read from the files scripts/explore/cell.py
leaves, never from the store.

    uv run --python 3.11 python -B scripts/explore/report.py <experiment> [--against <reference>] [--root DIR]
        [--read column_wise] [--against-read column_wise]

Per (variant, seed) the newest run directory holding ``metrics/cv_summary.json``. Each variant is read on ``induced``
(its real gaps) when the run scored them, else on ``masked``. The table holds the fold means of the model (the run's
headline, H for a cell) and of the mean/mode, HGB and missForest baselines. ``dist_score`` is the model's
distributional score (src/training/distribution_metrics.py), recomputed from the cell ledgers.

``--against``: per variant, the relative change (A - B) / B of the paired means, pairing folds by seed and fold; per
metric, the median change over variants, how many moved by more than 1% either way, and a two-sided Wilcoxon
signed-rank p over variants; per variant, a Nadeau-Bengio corrected 95% interval on the impute_score differences.

``--read column_wise`` (``--against-read`` for the reference): the model's scores on the induced gaps are the
column-wise ones (``impute/induced/column_wise/*`` and the ledger's ``induced_column_wise`` cells, the run's
``score_column_wise``): each column's gaps asked as ``[MASK]`` with every other gap left ``[NULL]``, the row shape a
``DECODE_GAP_TOKEN null`` model trains on, where its headline shows every gap as ``[MASK]`` at once. The cells are
the headline's, so the baselines stay the induced ones and the two reads pair. A run that scored induced gaps
without ``score_column_wise`` is refused, and so is a calibrated one (``DECODE_CALIBRATION gaps``), whose headline
and baselines are on calibrated fills while this read is not; a variant with no induced gaps is read on ``masked``
either way. Variants are keyed by name: a draw named in the variant (``_s11_``) is its own row.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import t, wasserstein_distance, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.training.imputation_metrics import CATEGORICAL, NUMERICAL, _ratio  # noqa: E402

DEFAULT_ROOT = Path("/scratch/diogoneiss/explore")
METRICS = ("impute_score", "rmse_num_z", "mae_num_z", "macro_f1_cat", "dist_score")
HIGHER_IS_BETTER = frozenset({"macro_f1_cat"})
BASELINES = ("mean_mode", "hgb", "missforest")
SOURCES = ("model", *BASELINES)
HEADLINE, COLUMN_WISE = "headline", "column_wise"
READS = (HEADLINE, COLUMN_WISE)
_CELL = re.compile(r"^(.+)_s(\d+)$")
_LEDGER = re.compile(r"_fold_(\d+)_cells\.csv$")


def finished_runs(root: Path, experiment: str) -> dict[tuple[str, int], Path]:
    """The newest finished run directory per (variant, seed), from ``<variant>_s<seed>/results/<variant>/<ts>``."""
    found: dict[tuple[str, int], Path] = {}
    for summary in (root / experiment).glob("*/results/*/*/metrics/cv_summary.json"):
        run = summary.parents[1]
        match = _CELL.match(run.parents[2].name)
        if match is None:
            continue
        key = (match[1], int(match[2]))
        if key not in found or run.name > found[key].name:
            found[key] = run
    return found


def dist_score(cells: pd.DataFrame, naive: Mapping[str, float]) -> float:
    """``distribution_scores``'s ``dist_score`` with the mean/mode fill's per-column distances given, not its fills:
    for a constant fill the Wasserstein distance is the mean/mode baseline's per-column MAE and the total variation
    its per-column error rate, both of which per_column_imputation.csv carries."""
    numerical = cells[cells["kind"] == NUMERICAL]
    categorical = cells[cells["kind"] == CATEGORICAL]
    total = len(numerical) + len(categorical)
    if not total:
        return float("nan")
    score = 0.0
    if len(numerical):
        distances, naives = [], []
        for column, group in numerical.groupby("column", sort=True):
            distances.append(wasserstein_distance(group["imputed"].to_numpy(dtype=float), group["actual"].to_numpy(dtype=float)))
            naives.append(naive[str(column)])
        score += (len(numerical) / total) * _ratio(float(np.mean(distances)), float(np.mean(naives)))
    if len(categorical):
        variations, naives = [], []
        for column, group in categorical.groupby("column", sort=True):
            actual = group["actual"].astype(str).to_numpy()
            imputed = group["imputed"].astype(str).to_numpy()
            labels = np.union1d(actual, imputed)
            variations.append(0.5 * float(sum(abs(np.mean(imputed == label) - np.mean(actual == label)) for label in labels)))
            naives.append(naive[str(column)])
        score += (len(categorical) / total) * _ratio(float(np.mean(variations)), float(np.mean(naives)))
    return score


def per_column_table(run: Path, population: str) -> pd.DataFrame | None:
    """The run's ``per_column_imputation.csv`` rows on ``population``; None when the run kept none."""
    path = run / "metrics" / "per_column_imputation.csv"
    if not path.exists():
        return None
    per_column = pd.read_csv(path, dtype={"column": str, "population": str}, keep_default_na=False)
    return per_column[per_column["population"] == population]


def cells_dist_score(cells: pd.DataFrame, per_column: pd.DataFrame, fold: int) -> float | None:
    """``dist_score`` of one fold's cells (``column``, ``kind``, ``actual``, ``imputed``), the mean/mode distances read
    from that fold's per-column rows; None when a column has no mean/mode row."""
    rows = per_column[per_column["fold"] == fold].set_index(["column", "metric"])["value"]
    naive: dict[str, float] = {}
    try:
        for column, kind in cells[["column", "kind"]].drop_duplicates().itertuples(index=False):
            if kind == NUMERICAL:
                naive[str(column)] = float(rows[(column, "baseline/mean_mode/mae_num_z")])
            else:
                naive[str(column)] = 1.0 - float(rows[(column, "baseline/mean_mode/acc_cat")])
    except KeyError:
        return None
    return dist_score(cells, naive)


def fold_dist_scores(run: Path, population: str, *, cells_population: str | None = None) -> dict[int, float]:
    """``dist_score`` per fold from the cell ledgers; empty when the run kept no ledger or per-column table.
    ``cells_population`` names another read of ``population``'s cells (``induced_column_wise``): the fills are
    its ledger rows, the mean/mode distances ``population``'s, the only ones the per-column table carries."""
    per_column = per_column_table(run, population)
    ledgers = sorted((run / "imputation").glob("imputation_fold_*_cells.csv"))
    if per_column is None or not ledgers:
        return {}
    scores: dict[int, float] = {}
    for ledger in ledgers:
        match = _LEDGER.search(ledger.name)
        if match is None:
            continue
        fold = int(match[1])
        # As strings, NA spellings included: a category named "NA" or "None" must stay a category.
        cells = pd.read_csv(ledger, usecols=["column", "kind", "population", "actual", "imputed"], dtype=str, keep_default_na=False)
        score = cells_dist_score(cells[cells["population"] == (cells_population or population)], per_column, fold)
        if score is not None:  # no mean/mode row for a column: leave this fold's dist_score blank, keep the table
            scores[fold] = score
    return scores


def fold_metrics(run: Path, seed: int, *, read: str = HEADLINE) -> tuple[str, pd.DataFrame]:
    """The run's population and one row per fold: ``seed``, ``fold`` and ``<source>/<metric>`` where logged. With
    ``read`` column-wise the model's scores on induced gaps are the column-wise read's (module docstring)."""
    raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv")
    population = "induced" if "impute/induced/impute_score" in raw.columns else "masked"
    column_wise = read == COLUMN_WISE and population == "induced"
    if column_wise and "impute/induced/column_wise/impute_score" not in raw.columns:
        raise ValueError(f"{run}: no column-wise scores; the run was not given score_column_wise")
    if column_wise and "impute/induced/uncalibrated/impute_score" in raw.columns:
        raise ValueError(f"{run}: the headline is calibrated and the column-wise read is not, so the two do not pair")
    frame = pd.DataFrame({"seed": seed, "fold": raw["fold"].astype(int)})
    for source in SOURCES:
        stem = f"impute/{population}" + (("/column_wise" if column_wise else "") if source == "model" else f"/baseline/{source}")
        for metric in METRICS:
            if f"{stem}/{metric}" in raw.columns:
                frame[f"{source}/{metric}"] = raw[f"{stem}/{metric}"].astype(float)
    dist = fold_dist_scores(run, population, cells_population="induced_column_wise" if column_wise else None)
    if dist:
        frame["model/dist_score"] = frame["fold"].map(dist).astype(float)
    return population, frame


def load(root: Path, experiment: str, *, read: str = HEADLINE) -> dict[str, tuple[str, pd.DataFrame]]:
    """Per variant, its population and the fold rows of every seed. A variant read on two populations is refused."""
    by_variant: dict[str, list[tuple[str, pd.DataFrame]]] = {}
    for (variant, seed), run in sorted(finished_runs(root, experiment).items()):
        by_variant.setdefault(variant, []).append(fold_metrics(run, seed, read=read))
    loaded: dict[str, tuple[str, pd.DataFrame]] = {}
    for variant, parts in by_variant.items():
        populations = {population for population, _ in parts}
        if len(populations) > 1:
            raise ValueError(f"{experiment}/{variant}: seeds read on different populations {sorted(populations)}")
        loaded[variant] = (populations.pop(), pd.concat([frame for _, frame in parts], ignore_index=True))
    return loaded


def relative_changes(a: pd.DataFrame, b: pd.DataFrame) -> tuple[dict[str, float], np.ndarray]:
    """(A - B) / B of the paired means per model metric (folds paired on seed and fold; a metric either side lacks
    is absent), and the per-fold impute_score differences A - B."""
    paired = a.merge(b, on=["seed", "fold"], suffixes=("_a", "_b"))
    changes: dict[str, float] = {}
    for metric in METRICS:
        left, right = f"model/{metric}_a", f"model/{metric}_b"
        if left in paired.columns and right in paired.columns:
            both = paired[[left, right]].dropna()
            if len(both):
                reference = float(both[right].mean())
                changes[metric] = (float(both[left].mean()) - reference) / reference if reference else float("nan")
    diffs = np.asarray(paired["model/impute_score_a"] - paired["model/impute_score_b"], dtype=float) if len(paired) else np.array([])
    return changes, diffs


def nadeau_bengio_interval(diffs: ArrayLike, test_train_ratio: float = 0.25, confidence: float = 0.95) -> tuple[float, float, float]:
    """Mean and corrected t interval of CV fold differences (Nadeau & Bengio 2003): the variance is inflated by
    1/n + n_test/n_train, 1/4 for 5-fold CV. NaN bounds for fewer than two differences."""
    values = np.asarray(diffs, dtype=float)
    n = len(values)
    mean = float(values.mean()) if n else float("nan")
    if n < 2:
        return mean, float("nan"), float("nan")
    margin = float(t.ppf(0.5 + confidence / 2, n - 1) * np.sqrt((1 / n + test_train_ratio) * values.var(ddof=1)))
    return mean, mean - margin, mean + margin


def summarise(metric: str, changes: Sequence[float]) -> str:
    """Median change, how many variants moved by more than 1% each way, and the Wilcoxon p across variants."""
    values = np.array([c for c in changes if np.isfinite(c)])
    if not len(values):
        return f"- {metric}: no paired variant"
    gains = values if metric in HIGHER_IS_BETTER else -values
    p = float(wilcoxon(values).pvalue) if np.any(values != 0) else 1.0
    return (
        f"- {metric}: median {np.median(values):+.2%}, better {int((gains > 0.01).sum())} / worse {int((gains < -0.01).sum())}"
        f" of {len(values)} (>1%), Wilcoxon p = {p:.3g}"
    )


def markdown(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(row) + " |" for row in rows])


def _number(value: float) -> str:
    return "" if not np.isfinite(value) else f"{value:.4f}"


def _mean(frame: pd.DataFrame, column: str) -> float:
    return float(frame[column].mean()) if column in frame.columns else float("nan")


def _read_note(read: str) -> str:
    return " (induced gaps read column-wise)" if read == COLUMN_WISE else ""


def report(experiment: str, loaded: Mapping[str, tuple[str, pd.DataFrame]], *, read: str = HEADLINE) -> str:
    rows = []
    for variant, (population, frame) in sorted(loaded.items()):
        for source in SOURCES:
            values = [_mean(frame, f"{source}/{metric}") for metric in METRICS]
            if source != "model" and not np.isfinite(values[0]):
                continue
            rows.append([variant, population, str(frame["seed"].nunique()), str(len(frame)), source, *map(_number, values)])
    return f"## {experiment}{_read_note(read)}: fold means\n\n" + markdown(["variant", "population", "seeds", "folds", "source", *METRICS], rows)


def comparison(
    experiment: str, reference: str, a: Mapping[str, tuple[str, pd.DataFrame]], b: Mapping[str, tuple[str, pd.DataFrame]],
    *, reads: tuple[str, str] = (HEADLINE, HEADLINE),
) -> str:
    rows, notes = [], []
    by_metric: dict[str, list[float]] = {metric: [] for metric in METRICS}
    for variant in sorted(set(a) & set(b)):
        (population, left), (other, right) = a[variant], b[variant]
        if population != other:
            notes.append(f"- {variant}: skipped, read on {population} here and on {other} in {reference}")
            continue
        changes, diffs = relative_changes(left, right)
        if not len(diffs):
            notes.append(f"- {variant}: skipped, no fold pairs on seed and fold")
            continue
        for metric, change in changes.items():
            by_metric[metric].append(change)
        mean, low, high = nadeau_bengio_interval(diffs)
        cells = ["" if metric not in changes or not np.isfinite(changes[metric]) else f"{changes[metric]:+.1%}" for metric in METRICS]
        rows.append([variant, str(len(diffs)), *cells, f"{mean:+.4f} [{_number(low)}, {_number(high)}]"])
    unpaired = sorted(set(a) ^ set(b))
    if unpaired:
        notes.append(f"- in one experiment only: {', '.join(unpaired)}")
    header = ["variant", "fold pairs", *(f"Δ {metric}" for metric in METRICS), "impute_score A−B, NB 95%"]
    return "\n\n".join(
        [
            f"## {experiment}{_read_note(reads[0])} against {reference}{_read_note(reads[1])}: (A − B) / B of paired means",
            markdown(header, rows),
            "\n".join(summarise(metric, by_metric[metric]) for metric in METRICS),
            *(["\n".join(notes)] if notes else []),
        ]
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment")
    parser.add_argument("--against", help="reference experiment, the B of (A - B) / B")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--read", choices=READS, default=HEADLINE, help="how the experiment's induced gaps are read")
    parser.add_argument("--against-read", choices=READS, default=HEADLINE, help="the same for the reference")
    args = parser.parse_args(argv)
    loaded = load(args.root, args.experiment, read=args.read)
    if not loaded:
        print(f"no finished runs under {args.root / args.experiment}")
        return
    print(report(args.experiment, loaded, read=args.read))
    if args.against:
        reference = load(args.root, args.against, read=args.against_read)
        if not reference:
            print(f"\nno finished runs under {args.root / args.against}")
            return
        print("\n" + comparison(args.experiment, args.against, loaded, reference, reads=(args.read, args.against_read)))


if __name__ == "__main__":
    main()

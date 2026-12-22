"""The rule's metric for the ``nsc`` exploration (MNAR with no self-censoring;
docs/reviews/2026-12-22-auditoria-null-mask-propensao.md, 5.5), read from the cell ledgers scripts/explore/cell.py
leaves, never from the store.

    uv run --python 3.11 python -B scripts/explore/nsc_read.py <arm> --against <reference> [--read column_wise]
        [--against-read headline] [--root DIR] [--data-root DIR ...]

Two experiments on the same ``nsc`` variants (``datasets/mnar_family.py nsc``): ``<arm>``, by default read
column-wise (the ledger's ``induced_column_wise`` cells), against ``<reference>``, by default on its headline
(``induced``). The logged metrics pool every column; the rule is about the columns inside the mechanism, the
paired ones in the generator's ``<variant>.nsc.json``, so everything here is recomputed from those columns' cells,
in the fold's standardised units. The two arms must have scored the same cells with the same truths, or the read
is refused. The record is looked for under each ``--data-root``: by default the checkout's tables and, when
``TRIDENT_DATASETS_ROOT`` is set, that root (where the MIMIC tables live).

Variants that differ only in their draw (``_s<draw>_``) are one group, and its pairs are (draw, training seed,
fold). Per pair the contrast is the log of the arm's error over the reference's; a table shows exp(mean) - 1 with
a Nadeau-Bengio corrected 95% interval, also in relative units, so the rule's 2% is read off the interval. That is
the geometric mean of the folds' ratios, not the ratio of the two mean RMSEs printed beside it.

- **Absolute**: the arm against the reference on the group's variants: RMSE, MAE, W1 (the mean over columns of the
  Wasserstein distance between fills and truths, ``dist_score``'s numerator), each arm's bias, and the median over
  columns of the per-column RMSE change. ``bias`` is the signed mean error over the cells, in which columns biased
  in opposite directions cancel; ``abs bias`` is the mean over columns of each column's absolute bias, which is
  the one to read for "a smaller bias".
- **By the partner's state**: the same on the cells whose driver was seen in that row, and on those whose driver
  is a gap too (it is one when its own cell is among the fold's scored gaps).
- **Net of the twin** (the primary contrast): the group's log-ratio minus its slope-0 twin's, paired on draw, seed
  and fold. It separates reading the pattern from what the arm costs or gains with no pattern to read.

The last column of the absolute and net tables spells the rule's conditions; the outcome of 5.5 joins them with
the 40% and slope-1.0 replicas and the guards, which ``report.py`` reads (per variant name, so there each draw is
its own row of five folds). The column-wise read costs one pass per column with a gap; its seconds are not logged.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray
from scipy.stats import wasserstein_distance

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.explore.report import (  # noqa: E402
    COLUMN_WISE,
    DEFAULT_ROOT,
    HEADLINE,
    READS,
    finished_runs,
    markdown,
    nadeau_bengio_interval,
)
from src.training.imputation_metrics import NUMERICAL  # noqa: E402

DATA_ROOT = REPO / "datasets" / "processed_datasets"
EXTERNAL_ROOT = "TRIDENT_DATASETS_ROOT"  # src/training/data.py's second root, outside the checkout
POPULATIONS = {HEADLINE: "induced", COLUMN_WISE: "induced_column_wise"}
SUBSETS = ("all", "partner_seen", "partner_missing")
GAIN = 0.02  # the rule's threshold, a relative fall in RMSE
PAIR = ["draw", "seed", "fold"]
_VARIANT = re.compile(r"^(?P<base>.+?)_nsc(?P<slope>-?\d+p\d+)_s(?P<draw>\d+)_(?P<level>\d+nan)$")
_LEDGER = re.compile(r"_fold_(\d+)_cells\.csv$")
TWIN_SLOPE = "0p0"


def parse(variant: str) -> tuple[str, str, str, int] | None:
    """(base, slope, level, draw) of an ``nsc`` variant's name; None for any other variant."""
    match = _VARIANT.match(variant)
    return None if match is None else (match["base"], match["slope"], match["level"], int(match["draw"]))


def group_name(base: str, slope: str, level: str) -> str:
    return f"{base}_nsc{slope}_{level}"


def data_roots() -> list[Path]:
    """Where variants live: the checkout's tables and, when set, the external root."""
    external = os.environ.get(EXTERNAL_ROOT)
    return [DATA_ROOT, *([Path(external)] if external else [])]


def drivers_of(roots: Sequence[Path], variant: str) -> dict[str, str]:
    """Each paired column's driver, from the record the generator left beside the variant, under the first of
    ``roots`` that holds it."""
    paths = [root / variant.split("_", 1)[0] / f"{variant}.nsc.json" for root in roots]
    for path in paths:
        if path.exists():
            drivers = json.loads(path.read_text(encoding="utf-8"))["drivers"]
            return {str(column): str(driver) for column, driver in drivers.items()}
    raise FileNotFoundError(f"the generator's record of the pairs is missing (see --data-root): {', '.join(map(str, paths))}")


def fold_cells(run: Path, population: str, columns: Sequence[str]) -> dict[int, pd.DataFrame]:
    """Per fold, ``population``'s numerical cells of ``columns``: ``row``, ``column``, ``actual``, ``imputed``."""
    folds: dict[int, pd.DataFrame] = {}
    for ledger in sorted((run / "imputation").glob("imputation_fold_*_cells.csv")):
        match = _LEDGER.search(ledger.name)
        if match is None:
            continue
        cells = pd.read_csv(ledger, usecols=["row", "column", "kind", "population", "actual", "imputed"], dtype=str, keep_default_na=False)
        cells = cells[(cells["population"] == population) & (cells["kind"] == NUMERICAL) & cells["column"].isin(list(columns))]
        try:
            frame = pd.DataFrame(
                {
                    "row": cells["row"].astype(int),
                    "column": cells["column"],
                    "actual": cells["actual"].astype(float),
                    "imputed": cells["imputed"].astype(float),
                }
            ).reset_index(drop=True)
        except ValueError as error:  # an empty field: a fold that filled a cell with NaN
            raise ValueError(f"{ledger}: a {population} cell is not a number ({error})") from error
        if not bool(np.isfinite(frame[["actual", "imputed"]].to_numpy(dtype=float)).all()):
            raise ValueError(f"{ledger}: a {population} cell is not finite")
        folds[int(match[1])] = frame
    return folds


def paired_cells(a: pd.DataFrame, b: pd.DataFrame, drivers: Mapping[str, str]) -> pd.DataFrame:
    """The two arms' fills of the same cells: ``row``, ``column``, ``actual``, ``imputed_a``, ``imputed_b`` and
    ``partner_missing``, whether the column's driver is a scored gap in that row too. Refused when the arms scored
    different cells, or the same cells against different truths (another scaler, another split)."""
    merged = a.merge(b, on=["row", "column"], how="outer", suffixes=("_a", "_b"), indicator=True, validate="one_to_one")
    if not len(merged) or not bool((merged["_merge"] == "both").all()):
        raise ValueError("the two arms did not score the same cells")
    if not np.allclose(merged["actual_a"].to_numpy(dtype=float), merged["actual_b"].to_numpy(dtype=float), atol=1e-6):
        raise ValueError("the two arms scored the same cells against different truths")
    scored = set(zip(merged["row"], merged["column"]))
    return pd.DataFrame(
        {
            "row": merged["row"],
            "column": merged["column"],
            "actual": merged["actual_a"],
            "imputed_a": merged["imputed_a"],
            "imputed_b": merged["imputed_b"],
            "partner_missing": [(row, drivers[column]) in scored for row, column in zip(merged["row"], merged["column"])],
        }
    )


def errors(cells: pd.DataFrame, arm: str) -> dict[str, float]:
    """One arm's pooled errors on ``cells``: ``score_cells``'s RMSE and MAE, the signed bias, and W1."""
    actual = cells["actual"].to_numpy(dtype=float)
    imputed = cells[f"imputed_{arm}"].to_numpy(dtype=float)
    error = imputed - actual
    distances, biases = [], []
    for _, group in cells.groupby("column", sort=True):
        fills, truths = group[f"imputed_{arm}"].to_numpy(dtype=float), group["actual"].to_numpy(dtype=float)
        distances.append(wasserstein_distance(fills, truths))
        biases.append(abs(float(np.mean(fills - truths))))
    return {
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": float(np.mean(error)),
        "abs_bias": float(np.mean(biases)),
        "w1": float(np.mean(distances)),
    }


def read(
    root: Path, arm: str, reference: str, *, reads: tuple[str, str] = (COLUMN_WISE, HEADLINE), roots: Sequence[Path] | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Every fold of every ``nsc`` variant both experiments finished: one row per (variant, seed, fold, subset)
    with both arms' errors; one per (variant, seed, fold, column) with both RMSEs; and what was left out."""
    a_runs, b_runs = finished_runs(root, arm), finished_runs(root, reference)
    fold_rows: list[dict[str, object]] = []
    column_rows: list[dict[str, object]] = []
    notes = [f"- {variant} seed {seed}: in one experiment only" for variant, seed in sorted(set(a_runs) ^ set(b_runs)) if parse(variant)]
    for variant, seed in sorted(set(a_runs) & set(b_runs)):
        parsed = parse(variant)
        if parsed is None:
            continue
        base, slope, level, draw = parsed
        drivers = drivers_of(data_roots() if roots is None else roots, variant)
        a_folds = fold_cells(a_runs[(variant, seed)], POPULATIONS[reads[0]], list(drivers))
        b_folds = fold_cells(b_runs[(variant, seed)], POPULATIONS[reads[1]], list(drivers))
        if set(a_folds) != set(b_folds):
            raise ValueError(f"{variant} seed {seed}: the two arms kept ledgers of different folds")
        if not a_folds:
            notes.append(f"- {variant} seed {seed}: no cell ledger in either experiment")
        for fold in sorted(a_folds):
            for experiment, cells_of, how in ((arm, a_folds, reads[0]), (reference, b_folds, reads[1])):
                if not len(cells_of[fold]):
                    raise ValueError(
                        f"{variant} seed {seed} fold {fold}: {experiment} has no {POPULATIONS[how]} cells in the paired columns"
                        + ("; was the run given score_column_wise?" if how == COLUMN_WISE else "")
                    )
            try:
                cells = paired_cells(a_folds[fold], b_folds[fold], drivers)
            except ValueError as error:
                raise ValueError(f"{variant} seed {seed} fold {fold}: {error}") from error
            key: dict[str, object] = {
                "group": group_name(base, slope, level), "twin": group_name(base, TWIN_SLOPE, level), "slope": slope,
                "variant": variant, "draw": draw, "seed": seed, "fold": fold, "pairs": json.dumps(drivers, sort_keys=True),
            }
            subsets = {"all": cells, "partner_seen": cells[~cells["partner_missing"]], "partner_missing": cells[cells["partner_missing"]]}
            for subset, part in subsets.items():
                if not len(part):
                    continue
                row = {**key, "subset": subset, "cells": len(part)}
                for side in ("a", "b"):
                    row |= {f"{name}_{side}": value for name, value in errors(part, side).items()}
                fold_rows.append(row)
            for column, part in cells.groupby("column", sort=True):
                column_rows.append({**key, "column": str(column), "rmse_a": errors(part, "a")["rmse"], "rmse_b": errors(part, "b")["rmse"]})
    return pd.DataFrame(fold_rows), pd.DataFrame(column_rows), notes


def relative_interval(log_ratios: ArrayLike) -> tuple[float, float, float]:
    """exp(.) - 1 of the mean log-ratio and of its Nadeau-Bengio bounds: a relative change and its interval."""
    mean, low, high = nadeau_bengio_interval(log_ratios)
    return float(np.expm1(mean)), float(np.expm1(low)), float(np.expm1(high))


def _log_ratio(frame: pd.DataFrame, measure: str) -> NDArray[np.float64]:
    return np.asarray(np.log(frame[f"{measure}_a"].to_numpy(dtype=float) / frame[f"{measure}_b"].to_numpy(dtype=float)), dtype=float)


def _percent(value: float) -> str:
    return "" if not np.isfinite(value) else f"{value:+.1%}"


def _interval(log_ratios: ArrayLike) -> str:
    mean, low, high = relative_interval(log_ratios)
    return f"{_percent(mean)} [{_percent(low)}, {_percent(high)}]"


def _yes(condition: bool) -> str:
    return "yes" if condition else "no"


BIASES = ["bias arm", "bias ref", "abs bias arm", "abs bias ref"]


def _biases(part: pd.DataFrame) -> list[str]:
    return [f"{part[f'bias_{side}'].mean():+.3f}" for side in "ab"] + [f"{part[f'abs_bias_{side}'].mean():.3f}" for side in "ab"]


def _same_pairs(folds: pd.DataFrame, what: str) -> None:
    """A group pools draws, and a twin is its control, only when the generator paired the same columns in each."""
    if folds["pairs"].nunique() > 1:
        raise ValueError(f"{what}: the variants were generated with different pairs")


def absolute(folds: pd.DataFrame, columns: pd.DataFrame) -> str:
    rows = []
    for group, part in folds[folds["subset"] == "all"].groupby("group", sort=True):
        _same_pairs(part, str(group))
        mean, _low, high = relative_interval(_log_ratio(part, "rmse"))
        per_column = columns[columns["group"] == group].groupby("column")[["rmse_a", "rmse_b"]].apply(
            lambda c: float(np.expm1(np.mean(np.log(c["rmse_a"] / c["rmse_b"]))))
        )
        rows.append([
            str(group), str(len(part)), f"{part['rmse_a'].mean():.4f}", f"{part['rmse_b'].mean():.4f}", _interval(_log_ratio(part, "rmse")),
            _interval(_log_ratio(part, "mae")), _interval(_log_ratio(part, "w1")), *_biases(part), _percent(float(per_column.median())),
            _yes(mean <= -GAIN and high < 0),
        ])
    header = ["variants", "fold pairs", "RMSE arm", "RMSE ref", "Δ RMSE, NB 95%", "Δ MAE, NB 95%", "Δ W1, NB 95%", *BIASES,
              "median Δ RMSE per column", f"gain of {GAIN:.0%}, zero excluded"]
    return "## Absolute: the arm against the reference, columns inside the mechanism\n\n" + markdown(header, rows)


def by_partner(folds: pd.DataFrame) -> str:
    rows = []
    totals = {str(group): int(cells) for group, cells in folds[folds["subset"] == "all"].groupby("group")["cells"].sum().items()}
    for (group, subset), part in folds[folds["subset"] != "all"].groupby(["group", "subset"], sort=True):
        rows.append([
            str(group), str(subset).replace("_", " "), f"{part['cells'].sum() / totals[str(group)]:.0%}", str(len(part)),
            _interval(_log_ratio(part, "rmse")), _percent(relative_interval(_log_ratio(part, "mae"))[0]),
            _percent(relative_interval(_log_ratio(part, "w1"))[0]), *_biases(part),
        ])
    header = ["variants", "cells", "share", "fold pairs", "Δ RMSE, NB 95%", "Δ MAE", "Δ W1", *BIASES]
    return "## By the partner's state\n\n" + markdown(header, rows)


def net_of_twin(folds: pd.DataFrame) -> tuple[str, list[str]]:
    rows, notes = [], []
    whole = folds[folds["subset"] == "all"].assign(d=lambda f: _log_ratio(f, "rmse"))
    for group, part in whole[whole["slope"] != TWIN_SLOPE].groupby("group", sort=True):
        twin = whole[whole["group"] == part["twin"].iloc[0]]
        _same_pairs(pd.concat([part, twin]), f"{group} and its twin")
        paired = part.merge(twin, on=PAIR, suffixes=("", "_twin"), validate="one_to_one")
        if len(paired) < len(part):
            notes.append(f"- {group}: {len(part) - len(paired)} of {len(part)} folds have no twin fold on draw, seed and fold")
        if not len(paired):
            continue
        net = paired["d"] - paired["d_twin"]
        _mean, low, high = relative_interval(net)
        rows.append([
            str(group), str(part["twin"].iloc[0]), str(len(paired)), _interval(paired["d"]), _interval(paired["d_twin"]), _interval(net),
            _yes(high < 0), _yes(low > -GAIN),
        ])
    header = ["variants", "twin", "fold pairs", "Δ RMSE", "Δ RMSE on the twin", "net of the twin, NB 95%",
              "zero excluded, in favour", f"a gain of {GAIN:.0%} excluded"]
    return "## Net of the twin (the primary contrast)\n\n" + markdown(header, rows), notes


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("arm")
    parser.add_argument("--against", required=True, help="the reference experiment")
    parser.add_argument("--read", choices=READS, default=COLUMN_WISE, help="how the arm's induced gaps are read")
    parser.add_argument("--against-read", choices=READS, default=HEADLINE, help="the same for the reference")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--data-root", type=Path, nargs="+", default=None,
        help="where the variants and their .nsc.json live (default: the checkout's tables, then $TRIDENT_DATASETS_ROOT)",
    )
    args = parser.parse_args(argv)
    folds, columns, notes = read(args.root, args.arm, args.against, reads=(args.read, args.against_read), roots=args.data_root)
    if not len(folds):
        print(f"no nsc variant finished in both {args.arm} and {args.against} under {args.root}")
        return
    net, net_notes = net_of_twin(folds)
    print(f"# {args.arm} ({args.read}) against {args.against} ({args.against_read})\n")
    print("\n\n".join([absolute(folds, columns), by_partner(folds), net, *(["\n".join(notes + net_notes)] if notes + net_notes else [])]))


if __name__ == "__main__":
    main()

"""E197's one read (docs/tickets/imputation-protocol/86-new-tables-confirmation.md); with ``NEW_TABLES_PICK=1``,
E198's (docs/tickets/imputation-protocol/87-new-tables-second-set.md), the same rule on the next tables; with
``NEW_TABLES_PICK=2``, E200's (docs/tickets/imputation-protocol/89-new-tables-remaining.md), on the six tables left,
E44's thresholds scaled to 24 variants.

    uv run --python 3.11 python -B scripts/experiments/new_tables_report.py              # the read; refuses a missing run or tuned-bar file
    uv run --python 3.11 python -B scripts/experiments/new_tables_report.py --selftest   # the calls on fabricated folds

Per variant: the default output's induced ``impute_score`` minus the bar's best baseline's, minus the tuned bar's
(``baseline_budget_run.py``'s file for the same variant and seed, checked to be on the run's folds by the mean
fill's scores) and, beside, minus the logged strong tier's best; 15 fold pairs each, by ``report_common.verdict``
with a margin of 1% of the opponent's mean. A win is "better" against both the bar and the tuned bar, a loss is
"worse" against either. The study-level call counts wins and losses over the study's variants. Run from the
checkout root.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import new_tables_run as run  # noqa: E402
from scripts.experiments import report_common  # noqa: E402

P = "impute/induced"
TUNED = f"{P}/baseline/tuned_bar/impute_score"
Folds = list[NDArray[np.float64]]


def outcome(bar: str, tuned: str) -> str:
    """E44's: a win is better than both, a loss is worse than either."""
    if "worse" in (bar, tuned):
        return "loss"
    return "win" if bar == tuned == "better" else "neither"


def study(outcomes: list[str]) -> str:
    """E44's thresholds (8, 2, 5 and 4 of 15) scaled to the study's variants: 12 (E197, E198) or 24 (E200)."""
    enough, few, many, scarce = {12: (7, 1, 4, 3), 24: (13, 3, 8, 6)}[len(outcomes)]
    wins, losses = outcomes.count("win"), outcomes.count("loss")
    if wins >= enough and losses <= few:
        return "supported"
    return "refuted" if losses >= many or wins <= scarce else "mixed"


def counts(outcomes: Iterable[str]) -> str:
    """The outcomes' tally: ``report_common.tally`` counts verdict labels, not these."""
    listed = list(outcomes)
    return " / ".join(f"{name} {listed.count(name)}" for name in ("win", "neither", "loss"))


def against(own: Folds, theirs: Folds, name: str) -> str:
    mean = float(np.concatenate(theirs).mean())
    v = report_common.verdict([a - b for a, b in zip(own, theirs)], 0.01 * mean)
    print(f"  decoder - {name} ({mean:.4f}): {v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}], by seed "
          + ", ".join(f"{s:+.4f}" for s in v.seeds) + f" -> {v.call}")
    return v.call


def fold_table(directory: Path) -> pd.DataFrame:
    frame = pd.read_csv(directory / "metrics" / "raw_fold_metrics.csv").sort_values("fold").reset_index(drop=True)
    assert len(frame) == 5, directory
    return frame


def tuned_bar(variant: str, seed: int, frame: pd.DataFrame) -> NDArray[np.float64]:
    path = run.TUNED / "csv" / f"{variant}_s{seed}.csv"
    if not path.exists():
        sys.exit(f"{variant} seed {seed}: no tuned-bar file; the ticket reads only a complete study")
    tuned = pd.read_csv(path).sort_values("fold").reset_index(drop=True)
    shared = [c for c in tuned.columns if c.startswith(f"{P}/baseline/mean_mode/") and c in frame.columns]
    assert len(tuned) == 5 and shared, (path, shared)
    for column in shared:  # the mean fill's scores on the same cells: the offline pass rebuilt the run's folds and mask
        assert np.allclose(tuned[column], frame[column], rtol=0, atol=1e-6, equal_nan=True), (path.name, column)
    return np.asarray(tuned[TUNED], dtype=float)


def block(variant: str, frames: list[pd.DataFrame], tuned: Folds) -> str:
    own = [np.asarray(frame[f"{P}/impute_score"], dtype=float) for frame in frames]  # the run's headline
    print(f"{variant}: decoder {np.concatenate(own).mean():.4f} over {sum(len(o) for o in own)} folds")
    bars = [report_common.opponent(frame, "bar", "induced") for frame in frames]
    bar = against(own, [values for _, values in bars], f"bar, best by run {sorted({name for name, _ in bars})}")
    tun = against(own, tuned, "tuned bar")
    strong = [report_common.opponent(frame, "strong_live", "induced") for frame in frames]
    against(own, [values for _, values in strong], f"strong tier (beside), best by run {sorted({name for name, _ in strong})}")
    pooled = pd.concat(frames)
    for metric in ("impute_score", "rmse_num_z", "mae_num_z", "acc_cat", "macro_f1_cat"):
        every = pooled.filter(regex=rf"^{P}/(baseline/[^/]+/)?{metric}$").mean()
        if every.empty:
            continue
        every.index = pd.Index([name.split("/")[-2].replace("induced", "decoder") for name in every.index])
        print(f"  mean {metric}: " + ", ".join(f"{name} {value:.4f}" for name, value in every.sort_values().items()))
    result = outcome(bar, tun)
    print(f"  -> {result}")
    return result


def wall_times() -> None:
    stamps: dict[str, dict[str, datetime]] = {}
    for line in (run.STATE / "progress.log").read_text().splitlines():
        if m := re.match(r"(\S+ \S+) \S+ queue \d+: cell (start|done) (\S+)", line):
            stamps.setdefault(m.group(3), {})[m.group(2)] = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")
    minutes = {cell: (s["done"] - s["start"]).total_seconds() / 60 for cell, s in stamps.items() if len(s) == 2}
    print("wall time per cell, minutes (from progress.log): " + ", ".join(f"{c} {m:.0f}" for c, m in minutes.items()))


def main() -> None:
    frames: dict[str, list[pd.DataFrame]] = {}
    tuned: dict[str, Folds] = {}
    for variant in run.VARIANTS:
        for seed in run.SEEDS:
            runs = run.finished(variant, seed)
            if len(runs) != 1:
                sys.exit(f"{variant} seed {seed}: {len(runs)} finished runs; the ticket reads only a complete study")
            frame = fold_table(runs[0])
            frames.setdefault(variant, []).append(frame)
            tuned.setdefault(variant, []).append(tuned_bar(variant, seed, frame))
    summary({variant: block(variant, frames[variant], tuned[variant]) for variant in run.VARIANTS})
    wall_times()


def summary(outcomes: dict[str, str]) -> str:
    """The study-level lines; returns the call."""
    call = study(list(outcomes.values()))
    print(f"\nOVER {len(outcomes)} VARIANTS: {counts(outcomes.values())} -> {call}")
    for table in run.TABLES:
        print(f"  {table}: {counts(o for v, o in outcomes.items() if v.startswith(table + '_'))}")
    print(f"  80nan: {counts(o for v, o in outcomes.items() if v.endswith('_80nan'))}")
    return call


def selftest() -> None:
    assert [outcome(*pair) for pair in (("better", "better"), ("better", "none"), ("better", "worse"), ("worse", "better"), ("equivalent", "equivalent"))] \
        == ["win", "neither", "loss", "loss", "neither"]
    for wins, losses, expected in ((7, 1, "supported"), (7, 2, "mixed"), (6, 0, "mixed"), (12, 0, "supported"), (8, 4, "refuted"), (3, 0, "refuted"), (4, 3, "mixed")):
        assert study(["win"] * wins + ["loss"] * losses + ["neither"] * (12 - wins - losses)) == expected, (wins, losses)
    assert counts(["win", "loss", "win", "neither"]) == "win 2 / neither 1 / loss 1"
    for wins, losses, expected in ((13, 3, "supported"), (13, 4, "mixed"), (12, 0, "mixed"), (24, 0, "supported"), (16, 8, "refuted"), (6, 0, "refuted"), (7, 7, "mixed")):
        assert study(["win"] * wins + ["loss"] * losses + ["neither"] * (24 - wins - losses)) == expected, (wins, losses)
    assert summary({variant: "win" if variant.endswith("_20nan") else "neither" for variant in run.VARIANTS}) == "refuted"  # the read's own lines
    rng = np.random.default_rng(0)
    theirs = [0.8 + rng.normal(0, 0.01, 5) for _ in range(3)]
    for shift, expected in ((-0.05, "better"), (0.05, "worse"), (0.0, "equivalent")):
        got = against([t + shift + rng.normal(0, 0.001, 5) for t in theirs], theirs, "fabricated")
        assert got == expected, (shift, got)
    print("selftest passed: the variant outcomes, the study thresholds and the three calls")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    elif len(sys.argv) == 1:
        main()
    else:
        sys.exit(__doc__)

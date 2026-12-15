"""E216's one read (docs/tickets/imputation-protocol/103-new-tables-h.md): the default decoder at H on the twelve new
OpenML tables, from E201's 144 runs (seeds 7311, 8039, 7969; loss checkpoint, no calibration), against the bar and the
tuned bar by E197, E198 and E200's win and loss rule, one block per table set, never pooled into one call.

    uv run --python 3.11 python -B scripts/experiments/new_tables_h_report.py --units    # "variant seed seed seed" lines for baseline_budget_run.py
    uv run --python 3.11 python -B scripts/experiments/new_tables_h_report.py --checks   # no score
    uv run --python 3.11 python -B scripts/experiments/new_tables_h_report.py --selftest
    uv run --python 3.11 python -B scripts/experiments/new_tables_h_report.py            # the read; refuses a missing run or tuned-bar file

The runs are E201's own (``new_tables_hybrid.STATE``); the tuned-bar files are ``baseline_budget_run.py``'s for the same
variants and seeds, under ``NEW_TABLES_H_TUNED``, checked to be on each run's folds by the mean fill's scores. The
blocks and the calls are ``new_tables_report``'s, whose "decoder" is the run's headline: here H. Beside each block, with
no call: H against the weak tier tuned on the fixed validation mask (``masked_bar``), the tuning a deployed model could
do. Run from the checkout root.
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import new_tables_hybrid as hybrid  # noqa: E402
from scripts.experiments import new_tables_report as rep  # noqa: E402
from scripts.experiments import new_tables_run as run  # noqa: E402
from scripts.experiments import report_common  # noqa: E402

TUNED = Path(os.environ.get("NEW_TABLES_H_TUNED") or "/scratch2/diogoneiss/trident-2026-12-09-new-tables-h/tuned_bar")
run.TUNED = TUNED  # ``new_tables_report.tuned_bar`` reads its runner's directory
SETS = ("E197", "E198", "E200")  # the K studies whose tables each block holds
K_STATE = {"E197": "trident-2026-11-30-new-tables", "E198": "trident-2026-12-01-new-tables-2", "E200": "trident-2026-12-01-new-tables-3"}
READOUT = ("DECODE_CHECKPOINT", "DECODE_CALIBRATION")  # all an H run may differ in from the K study's run of its variant


def frames_of(variant: str) -> list[pd.DataFrame]:
    """The variant's three runs, by seed; each checked to be H before anything reads it."""
    frames = []
    for seed in hybrid.SEEDS:
        found = hybrid.finished(variant, seed)
        if len(found) != 1:
            sys.exit(f"{variant} seed {seed}: {len(found)} finished runs")
        resolved = json.loads((found[0] / "hyperparameters.json").read_text())
        assert (resolved["DECODE_CHECKPOINT"], resolved["DECODE_CALIBRATION"]) == ("loss", "none"), (variant, seed)
        frames.append(rep.fold_table(found[0]))
    return frames


def masked_bar(variant: str, seed: int) -> NDArray[np.float64]:
    """The weak tier tuned on the fixed validation mask, the signal a deployed model has: its best member by the
    file's mean, as ``baseline_budget_run.py`` chooses ``tuned_bar`` among the settings tuned on the gaps' truth."""
    tuned = pd.read_csv(TUNED / "csv" / f"{variant}_s{seed}.csv").sort_values("fold").reset_index(drop=True)
    columns = [f"{rep.P}/baseline/{name}/impute_score" for name in ("mean_mode", "knn_tuned_masked", "hgb_tuned_masked", "lgbm_tuned_masked")]
    return np.asarray(tuned[min(columns, key=lambda c: (float(tuned[c].mean()), c))], dtype=float)


def selftest() -> None:
    """``masked_bar`` on a fabricated file: the mask-tuned member with the lowest mean, in fold order."""
    global TUNED
    kept, base = TUNED, f"{rep.P}/baseline"
    with tempfile.TemporaryDirectory() as directory:
        TUNED = Path(directory)
        (TUNED / "csv").mkdir()
        pd.DataFrame({"fold": [4, 3, 2, 1, 0], f"{base}/mean_mode/impute_score": [1.0] * 5, f"{base}/knn_tuned_masked/impute_score": [0.5, 0.6, 0.7, 0.8, 0.9],
                      f"{base}/hgb_tuned_masked/impute_score": [0.9] * 5, f"{base}/lgbm_tuned_masked/impute_score": [0.71] * 5,
                      f"{base}/knn_tuned/impute_score": [0.1] * 5}).to_csv(TUNED / "csv" / "fake_20nan_s1.csv", index=False)
        assert np.allclose(masked_bar("fake_20nan", 1), [0.9, 0.8, 0.7, 0.6, 0.5])  # 0.70 beats 0.71; the gap-tuned column is no candidate
    TUNED = kept
    print("selftest passed: the bar tuned on the validation mask")


def checks() -> None:
    """No score: the runs, their readout, the opponents each holds, and the tuned-bar files there so far."""
    present = 0
    for variant in hybrid.VARIANTS:
        k_runs = sorted(Path("/scratch2/diogoneiss", K_STATE[hybrid.SETS[variant.rsplit("_", 1)[0]]], "results").glob(f"{variant}_s*_K/{variant}/*/hyperparameters.json"))
        assert len(k_runs) >= 3, (variant, len(k_runs))
        default = {key: value for key, value in json.loads(k_runs[0].read_text()).items() if key not in READOUT}
        for seed in hybrid.SEEDS:  # "the default decoder": the K study's resolved configuration but for the readout
            mine = json.loads((hybrid.finished(variant, seed)[0] / "hyperparameters.json").read_text())
            assert {key: value for key, value in mine.items() if key not in READOUT} == default, (variant, seed)
        for seed, frame in zip(hybrid.SEEDS, frames_of(variant)):
            for which in ("bar", "strong_live"):
                report_common.opponent(frame, which, "induced")
            if (TUNED / "csv" / f"{variant}_s{seed}.csv").exists():
                rep.tuned_bar(variant, seed, frame)  # asserts five folds and the mean fill's scores equal to the run's
                assert len(masked_bar(variant, seed)) == 5, (variant, seed)
                present += 1
    sizes = {name: sum(hybrid.SETS[v.rsplit("_", 1)[0]] == name for v in hybrid.VARIANTS) for name in SETS}
    print(f"checks passed: {len(hybrid.VARIANTS)} variants by {len(hybrid.SEEDS)} seeds, one finished run each, five folds, "
          f"loss checkpoint and no calibration in every run, every other resolved hyperparameter equal to the K study's run of "
          f"the variant, a bar and a strong tier in every run; variants by set {sizes}; "
          f"tuned-bar files on the runs' folds: {present} of {len(hybrid.VARIANTS) * len(hybrid.SEEDS)}")


def main() -> None:
    checks()
    every: list[str] = []
    for name in SETS:
        variants = [v for v in hybrid.VARIANTS if hybrid.SETS[v.rsplit("_", 1)[0]] == name]
        print(f"\n=== the tables of {name} at H, E201's seeds {sorted(hybrid.SEEDS)}: {len(variants)} variants ===")
        outcomes = []
        for variant in variants:
            frames = frames_of(variant)
            outcomes.append(rep.block(variant, frames, [rep.tuned_bar(variant, seed, frame) for seed, frame in zip(hybrid.SEEDS, frames)]))
            print("  beside, no call:", end="")
            rep.against([np.asarray(frame[f"{rep.P}/impute_score"], dtype=float) for frame in frames],
                        [masked_bar(variant, seed) for seed in hybrid.SEEDS], "the bar tuned on the validation mask")
        print(f"H ON THE TABLES OF {name}: {rep.counts(outcomes)} of {len(outcomes)} -> {rep.study(outcomes)}")
        every += outcomes
    print(f"\nbeside, no call: over the {len(every)} variants {rep.counts(every)}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--units"]:
        for _, variant in sorted({(-hybrid.COST[v.rsplit("_", 1)[0]], v) for v in hybrid.VARIANTS}):
            print(variant, *hybrid.SEEDS)
    elif sys.argv[1:] == ["--checks"]:
        checks()
    elif sys.argv[1:] == ["--selftest"]:
        selftest()
    elif len(sys.argv) == 1:
        main()
    else:
        sys.exit(__doc__)

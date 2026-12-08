"""E212's one read (docs/tickets/imputation-protocol/99-wide-huber.md), from the run directories of the study's state.

    QUEUE_STATE=<gorgona8 state> uv run --python 3.11 python -B scripts/experiments/wide_huber_report.py --checks
    QUEUE_STATE=<gorgona8 state> uv run --python 3.11 python -B scripts/experiments/wide_huber_report.py

Reads ``<state>/results`` and ``<state>/medusa1/results`` (medusa1's units, copied there). ``--checks`` prints no score:
one finished run per arm, variant and seed, five folds each, the delta each arm's ``hyperparameters.json`` holds, the
host of each pair. Without it: the checks, then per variant HU − K on ``mae_num_z`` and ``impute_score`` (the primary)
by ``report_common.verdict`` with a margin of 1% of K's mean, the things beside, and the study call. Refuses to read
with a cell missing or a check failing. Run from the checkout root.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import report_common  # noqa: E402
from scripts.experiments import wide_huber_run as run  # noqa: E402

STATE = Path(os.environ["QUEUE_STATE"])
ROOTS = (STATE / "results", STATE / "medusa1" / "results")


def call(better: int, worse_score: int) -> str:
    """The study's rule over the three variants (ticket 99)."""
    if better == 0:
        return "refuted"
    if better == 1:
        return "mixed"
    return "supported" if worse_score == 0 else "trades"


def runs() -> dict[tuple[str, int, str], tuple[Path, str]]:
    """Each cell's one finished run directory and the machine it came from."""
    found: dict[tuple[str, int, str], tuple[Path, str]] = {}
    for machine, units in run.UNITS.items():
        for variant, seed in units:
            for arm in run.ARMS:
                hits = [summary.parents[1] for root in ROOTS
                        for summary in (root / f"{variant}_s{seed}_{arm}" / variant).glob("*/metrics/cv_summary.json")]
                if len(hits) != 1:
                    sys.exit(f"{arm} {variant} seed {seed}: {len(hits)} finished runs; the ticket reads only a complete study")
                found[(variant, seed, arm)] = (hits[0], machine)
    return found


def checks(found: dict[tuple[str, int, str], tuple[Path, str]]) -> dict[tuple[str, int, str], pd.DataFrame]:
    frames = {}
    for (variant, seed, arm), (directory, machine) in found.items():
        frame = pd.read_csv(directory / "metrics" / "raw_fold_metrics.csv").sort_values("fold").reset_index(drop=True)
        delta = float(json.loads((directory / "hyperparameters.json").read_text())["DECODE_HUBER_DELTA"])
        expected = run.ARMS[arm] or 0.0
        assert len(frame) == 5 and delta == expected, (variant, seed, arm, len(frame), delta)
        frames[(variant, seed, arm)] = frame
    print(f"checks passed: {len(frames)} runs, five folds each, delta per arm "
          + ", ".join(f"{arm} {run.ARMS[arm] or 0.0}" for arm in run.ARMS)
          + "; units by machine: " + ", ".join(f"{m} {len(u)}" for m, u in run.UNITS.items()))
    return frames


def contrast(name: str, mine: list[NDArray[np.float64]], theirs: list[NDArray[np.float64]]) -> str:
    v = report_common.verdict([a - b for a, b in zip(mine, theirs)], 0.01 * float(np.concatenate(theirs).mean()))
    print(f"  {name}: {np.concatenate(mine).mean():.4f} against {np.concatenate(theirs).mean():.4f}, "
          f"{v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}], by seed " + ", ".join(f"{s:+.4f}" for s in v.seeds) + f" -> {v.call}")
    return v.call


def block(variant: str, frames: dict[tuple[str, int, str], pd.DataFrame]) -> tuple[str, str]:
    seeds = sorted({seed for v, seed, _ in frames if v == variant})
    k = [frames[(variant, s, "K")] for s in seeds]
    hu = [frames[(variant, s, "HU")] for s in seeds]

    def col(arm_frames: list[pd.DataFrame], key: str) -> list[NDArray[np.float64]]:
        return [frame[key].to_numpy(dtype=float) for frame in arm_frames]

    print(f"\n{variant} (seeds {seeds}, 15 fold pairs; headline output, induced cells)")
    mae = contrast("PRIMARY HU − K mae_num_z", col(hu, "impute/induced/mae_num_z"), col(k, "impute/induced/mae_num_z"))
    score = contrast("PRIMARY HU − K impute_score", col(hu, "impute/induced/impute_score"), col(k, "impute/induced/impute_score"))
    print("  beside, no call:")
    contrast("HU − K rmse_num_z", col(hu, "impute/induced/rmse_num_z"), col(k, "impute/induced/rmse_num_z"))
    if "impute/induced/uncalibrated/mae_num_z" in k[0]:
        for metric in ("mae_num_z", "impute_score"):
            contrast(f"HU − K uncalibrated {metric}", col(hu, f"impute/induced/uncalibrated/{metric}"), col(k, f"impute/induced/uncalibrated/{metric}"))
    contrast("HU − K masked cells mae_num_z", col(hu, "impute/masked/mae_num_z"), col(k, "impute/masked/mae_num_z"))
    forest = "impute/induced/baseline/missforest/mae_num_z"
    assert all(np.array_equal(a, b) for a, b in zip(col(hu, forest), col(k, forest))), "the pair's baselines differ"
    contrast("HU − missForest mae_num_z", col(hu, "impute/induced/mae_num_z"), col(k, forest))
    contrast("K − missForest mae_num_z", col(k, "impute/induced/mae_num_z"), col(k, forest))
    for arm, arm_frames in (("K", k), ("HU", hu)):
        epochs = np.concatenate(col(arm_frames, "decode/induced_checkpoint_epoch"))
        hours = sum(float(frame["total_seconds"].sum()) for frame in arm_frames) / 3600 / len(arm_frames)
        print(f"  {arm}: induced checkpoint epoch per fold {epochs.min():.0f} to {epochs.max():.0f} (median {np.median(epochs):.0f}); "
              f"{hours:.2f} h per run (folds' total_seconds)")
    return mae, score


def main(read: bool) -> None:
    frames = checks(runs())
    if not read:
        return
    variants = sorted({variant for variant, _, _ in frames}, key=lambda v: int(v.split("_")[1][:-3]))
    calls = [block(variant, frames) for variant in variants]
    better = sum(mae == "better" for mae, _ in calls)
    worse = sum(score == "worse" for _, score in calls)
    print(f"\nE212 PRIMARY over {len(calls)} variants: HU better by mae_num_z on {better}, worse by impute_score on {worse} "
          f"-> {call(better, worse)}")
    print("  (supported: better on 2 or 3 and worse on none; trades: better on 2 or 3 and worse on 1 or more; "
          f"refuted: better on none; mixed: better on 1; {report_common.RULE}; margin 1% of K's mean)")


if __name__ == "__main__":
    assert [call(b, w) for b, w in ((0, 0), (1, 0), (1, 2), (2, 0), (3, 0), (2, 1), (3, 3))] == [
        "refuted", "mixed", "mixed", "supported", "supported", "trades", "trades"]
    if sys.argv[1:] == ["--checks"]:
        main(read=False)
    elif len(sys.argv) == 1:
        main(read=True)
    else:
        sys.exit(__doc__)

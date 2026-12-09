"""E212's one read (docs/tickets/imputation-protocol/99-wide-huber.md), from the run directories of the study's state.

    QUEUE_STATE=<gorgona8 state> uv run --python 3.11 python -B scripts/experiments/wide_huber_report.py --checks
    QUEUE_STATE=<gorgona8 state> uv run --python 3.11 python -B scripts/experiments/wide_huber_report.py

Reads ``<state>/results`` and ``<state>/medusa1/results`` (medusa1's units, copied there). ``--checks`` prints no score:
one finished run per arm, variant and seed, five folds each, the delta each arm's ``hyperparameters.json`` holds, the
host of each pair. Without it: the checks, then per variant HU − K on ``mae_num_z`` and ``impute_score`` (the primary)
by ``report_common.verdict`` with a margin of 1% of K's mean, the things beside, and the study call. Refuses to read
with a cell missing or a check failing. Run from the checkout root.

``WIDE_HUBER_H=1`` (E215, ticket 102): the same on runs whose headline is H. ``--checks`` also asserts the loss
checkpoint and no calibration in every ``hyperparameters.json``; the read adds, beside, both arms' contrast at K and
KC, each arm's H − K and H − KC on its own trajectory, and each arm on H against the bar and missForest. ``--gate``
(``E212_STATE=<E212's state>``) prints no score: for every finished cell, whether its checkpoint epochs, its K and KC
beside and its baselines equal the E212 run of the same arm, variant and seed, as counts of cells.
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

BESIDE = {"K": "induced_checkpoint", "KC": "induced_checkpoint_calibrated"}  # an H run's other readouts, same trajectory

STATE = Path(os.environ["QUEUE_STATE"])
ROOTS = (STATE / "results", STATE / "medusa1" / "results")


def call(better: int, worse_score: int) -> str:
    """The study's rule over its variants: better on at least two (tickets 99 and 102: of three)."""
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
        if run.H:
            resolved = json.loads((directory / "hyperparameters.json").read_text())
            assert (resolved["DECODE_CHECKPOINT"], resolved["DECODE_CALIBRATION"]) == ("loss", "none"), (variant, seed, arm)
        frames[(variant, seed, arm)] = frame
    print(f"checks passed: {len(frames)} runs, five folds each, delta per arm "
          + ", ".join(f"{arm} {run.ARMS[arm] or 0.0}" for arm in run.ARMS)
          + ("; loss checkpoint and no calibration in every run" if run.H else "")
          + "; units by machine: " + ", ".join(f"{m} {len(u)}" for m, u in run.UNITS.items()))
    return frames


def contrast(name: str, mine: list[NDArray[np.float64]], theirs: list[NDArray[np.float64]]) -> str:
    v = report_common.verdict([a - b for a, b in zip(mine, theirs)], 0.01 * float(np.concatenate(theirs).mean()))
    print(f"  {name}: {np.concatenate(mine).mean():.4f} against {np.concatenate(theirs).mean():.4f}, "
          f"{v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}], by seed " + ", ".join(f"{s:+.4f}" for s in v.seeds) + f" -> {v.call}")
    return v.call


def block(variant: str, frames: dict[tuple[str, int, str], pd.DataFrame]) -> tuple[str, str]:
    seeds = sorted({seed for v, seed, _ in frames if v == variant})
    base = run.BASE
    k = [frames[(variant, s, base)] for s in seeds]
    hu = [frames[(variant, s, "HU")] for s in seeds]

    def col(arm_frames: list[pd.DataFrame], key: str) -> list[NDArray[np.float64]]:
        return [frame[key].to_numpy(dtype=float) for frame in arm_frames]

    headline = "H: loss checkpoint, no calibration" if run.H else "headline output"
    print(f"\n{variant} (seeds {seeds}, 15 fold pairs; {headline}, induced cells)")
    mae = contrast(f"PRIMARY HU − {base} mae_num_z", col(hu, "impute/induced/mae_num_z"), col(k, "impute/induced/mae_num_z"))
    score = contrast(f"PRIMARY HU − {base} impute_score", col(hu, "impute/induced/impute_score"), col(k, "impute/induced/impute_score"))
    print("  beside, no call:")
    contrast(f"HU − {base} rmse_num_z", col(hu, "impute/induced/rmse_num_z"), col(k, "impute/induced/rmse_num_z"))
    if run.H:
        for label, family in BESIDE.items():
            for metric in ("mae_num_z", "impute_score"):
                contrast(f"HU − {base} at {label} {metric}", col(hu, f"impute/induced/{family}/{metric}"), col(k, f"impute/induced/{family}/{metric}"))
        for arm, arm_frames in ((base, k), ("HU", hu)):
            for label, family in BESIDE.items():
                for metric in ("mae_num_z", "impute_score"):
                    contrast(f"{arm}: H − {label} {metric}", col(arm_frames, f"impute/induced/{metric}"), col(arm_frames, f"impute/induced/{family}/{metric}"))
            bar = [report_common.opponent(frame, "bar") for frame in arm_frames]
            contrast(f"{arm} at H − bar ({', '.join(sorted({name for name, _ in bar}))}) impute_score",
                     col(arm_frames, "impute/induced/impute_score"), [values for _, values in bar])
            contrast(f"{arm} at H − missForest impute_score", col(arm_frames, "impute/induced/impute_score"),
                     col(arm_frames, "impute/induced/baseline/missforest/impute_score"))
    if "impute/induced/uncalibrated/mae_num_z" in k[0]:
        for metric in ("mae_num_z", "impute_score"):
            contrast(f"HU − {base} uncalibrated {metric}", col(hu, f"impute/induced/uncalibrated/{metric}"), col(k, f"impute/induced/uncalibrated/{metric}"))
    contrast(f"HU − {base} masked cells mae_num_z", col(hu, "impute/masked/mae_num_z"), col(k, "impute/masked/mae_num_z"))
    forest = "impute/induced/baseline/missforest/mae_num_z"
    assert all(np.array_equal(a, b) for a, b in zip(col(hu, forest), col(k, forest))), "the pair's baselines differ"
    contrast("HU − missForest mae_num_z", col(hu, "impute/induced/mae_num_z"), col(k, forest))
    contrast(f"{base} − missForest mae_num_z", col(k, "impute/induced/mae_num_z"), col(k, forest))
    for arm, arm_frames in ((base, k), ("HU", hu)):
        hours = sum(float(frame["total_seconds"].sum()) for frame in arm_frames) / 3600 / len(arm_frames)
        for criterion in ("loss", "induced") if run.H else ("induced",):
            epochs = np.concatenate(col(arm_frames, f"decode/{criterion}_checkpoint_epoch"))
            print(f"  {arm}: {criterion} checkpoint epoch per fold {epochs.min():.0f} to {epochs.max():.0f} (median {np.median(epochs):.0f}); "
                  f"{hours:.2f} h per run (folds' total_seconds)")
    return mae, score


def gate() -> None:
    """No score: each finished cell against the E212 run of the same arm, variant and seed, as counts of cells."""
    old_state = Path(os.environ["E212_STATE"])
    families = ("rmse_num_z", "mae_num_z", "impute_score")
    passed: dict[str, list[bool]] = {}
    failing: set[str] = set()
    for variant, seed in [unit for units in run.UNITS.values() for unit in units]:
        for arm in run.ARMS:
            pair = []
            for roots, name in ((ROOTS, arm), ((old_state / "results", old_state / "medusa1" / "results"), "K" if arm == run.BASE else arm)):
                hits = [s for root in roots for s in (root / f"{variant}_s{seed}_{name}" / variant).glob("*/metrics/raw_fold_metrics.csv")
                        if (s.parent / "cv_summary.json").exists()]
                pair.append(pd.read_csv(hits[0]).sort_values("fold").reset_index(drop=True) if len(hits) == 1 else None)
            new, old = pair
            if new is None:
                continue
            assert old is not None, f"no E212 run for {arm} {variant} seed {seed}"
            calibrated = "impute/induced/uncalibrated/mae_num_z" in old  # E212's headline is KC there and K is beside
            old_k = "impute/induced/uncalibrated" if calibrated else "impute/induced"
            pairs = {"loss epoch": [("decode/loss_checkpoint_epoch", "decode/loss_checkpoint_epoch")],
                     "induced epoch": [("decode/induced_checkpoint_epoch", "decode/induced_checkpoint_epoch")],
                     "K beside": [(f"impute/induced/induced_checkpoint/{m}", f"{old_k}/{m}") for m in families],
                     "K beside, masked cells": [(f"impute/masked/induced_checkpoint/{m}", f"impute/masked/{m}") for m in families],
                     "baselines": [(c, c) for c in old.columns if "/baseline/" in c]}
            if calibrated:
                pairs["KC beside"] = [(f"impute/induced/induced_checkpoint_calibrated/{m}", f"impute/induced/{m}") for m in families]
            for check, columns in pairs.items():
                same = all(np.array_equal(new[a].to_numpy(), old[b].to_numpy()) for a, b in columns)
                close = all(np.allclose(new[a].to_numpy(dtype=float), old[b].to_numpy(dtype=float), rtol=0, atol=1e-9) for a, b in columns)
                passed.setdefault(check, []).append(same)
                passed.setdefault(check + " (within 1e-9)", []).append(close)
                if not same:
                    failing.add(f"{arm} {variant} s{seed}: {check}")
    cells = len(passed.get("loss epoch", []))
    print(f"gate against {old_state}: {cells} finished cells of {sum(len(u) for u in run.UNITS.values()) * len(run.ARMS)}")
    for check, results in passed.items():
        print(f"  {check}: equal on {sum(results)} of {len(results)}")
    for line in sorted(failing):
        print("  differs:", line)


def main(read: bool) -> None:
    frames = checks(runs())
    if not read:
        return
    variants = sorted({variant for variant, _, _ in frames}, key=lambda v: int(v.split("_")[1][:-3]))
    calls = [block(variant, frames) for variant in variants]
    better = sum(mae == "better" for mae, _ in calls)
    worse = sum(score == "worse" for _, score in calls)
    print(f"\n{run.STUDY} PRIMARY over {len(calls)} variants: HU better by mae_num_z on {better}, worse by impute_score on {worse} "
          f"-> {call(better, worse)}")
    print(f"  (supported: better on at least 2 of {len(calls)} and worse on none; trades: better on at least 2 and worse on 1 or more; "
          f"refuted: better on none; mixed: better on 1; {report_common.RULE}; margin 1% of K's mean)")


if __name__ == "__main__":
    assert [call(b, w) for b, w in ((0, 0), (1, 0), (1, 2), (2, 0), (3, 0), (2, 1), (3, 3))] == [
        "refuted", "mixed", "mixed", "supported", "supported", "trades", "trades"]
    if sys.argv[1:] == ["--checks"]:
        main(read=False)
    elif sys.argv[1:] == ["--gate"]:
        gate()
    elif len(sys.argv) == 1:
        main(read=True)
    else:
        sys.exit(__doc__)

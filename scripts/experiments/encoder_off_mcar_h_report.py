"""E218's one read (ticket imputation-protocol/105), from the run directories of the study's state.

    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/encoder_off_mcar_h_report.py --checks
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/encoder_off_mcar_h_report.py --gate
    QUEUE_STATE=<gorgona8 state> uv run --python 3.11 python -B scripts/experiments/encoder_off_mcar_h_report.py

Reads ``<state>/results`` and ``<state>/medusa1/results`` (medusa1's units, copied there). ``--checks`` prints no score:
one finished run per arm, variant and seed, five folds each, and in every ``hyperparameters.json`` the loss checkpoint,
no calibration, DECODE_PATIENCE 0 and the arm's encoder; every column the read and the gate use, with no null; the H, K
and KC keys equal to ``report_common.readout_key``'s; the bar resolved on every run; then how many pairs hold equal
baselines and each arm's ``finetune_seconds`` range (a time: the smoke's cache check). ``--gate`` prints no
score either: for every finished cell, whether its checkpoint epochs, its K and KC beside, its baselines and its
configuration equal the recorded E119 or E121 run of the same arm, variant and seed, as counts of cells
(``E119_STATE`` and ``E121_STATE`` name the recorded states; the default is this machine's). Without a flag: the
checks, then per block and variant BIG − SMALL on the induced ``impute_score`` at H, relative to SMALL (the primary:
E119's and E121's arithmetic, ``report_common.verdict`` with a SESOI of 1%), the things beside, and each block's
reading per mechanism by its own study's rule. The blocks are never pooled. Refuses to read with a cell missing or a
check failing, and never reads the smoke. Run from the checkout root.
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

from scripts.experiments import encoder_off_mcar_h_run as run  # noqa: E402
from scripts.experiments import report_common  # noqa: E402

Cell = tuple[str, int, str]  # variant, seed, arm
Values = list[NDArray[np.float64]]  # one array of five folds per seed

BESIDE = {"K": "induced_checkpoint", "KC": "induced_checkpoint_calibrated"}  # an H run's other readouts, same trajectory
MECHANISMS = (("MAR (marf)", "_marf_"), ("MNAR (probit)", "_probit_"))
SESOI = 0.01  # E113's, E119's and E121's
ROOTS = (run.STATE / "results", run.STATE / "medusa1" / "results")
_HOME = "/scratch2/diogoneiss" if run.MACHINE == "gorgona8" else "/scratch/diogoneiss"
RECORDED = {"A": Path(os.environ.get("E119_STATE", f"{_HOME}/trident-2026-10-30-large-batch-e119")),
            "B": Path(os.environ.get("E121_STATE", f"{_HOME}/trident-2026-10-30-large-batch-e121"))}
UNITS = [unit for units in run.UNITS.values() for unit in units]


def reading(block: str, calls: list[str]) -> str:
    """One mechanism's calls under its study's rule: E119's over four variants (A), E121's over two (B)."""
    better, worse = calls.count("better"), calls.count("worse")
    if block == "A":
        return "holds" if better >= 3 and worse == 0 else "does not hold" if better <= 1 or worse else "partial"
    return "holds" if better == len(calls) and worse == 0 else "does not hold" if better == 0 or worse else "partial"


def recorded_readout(variant: str) -> str:
    """The readout the recorded headline was: ``auto`` calibrated from 30% of the cells missing, which the 20nan
    variants and the two ``marf_40nan`` ones (0.275) do not reach (their fold tables hold no ``uncalibrated`` family)."""
    return "K" if variant.endswith(("_20nan", "_marf_40nan")) else "KC"


def runs() -> dict[Cell, Path]:
    found: dict[Cell, Path] = {}
    for variant, seed in UNITS:
        for arm in run.ARMS:
            hits = [summary.parents[1] for root in ROOTS
                    for summary in (root / f"{variant}_s{seed}_{arm}" / variant).glob("*/metrics/cv_summary.json")]
            if len(hits) != 1:
                sys.exit(f"{arm} {variant} seed {seed}: {len(hits)} finished runs; the ticket reads only a complete study")
            found[(variant, seed, arm)] = hits[0]
    return found


def table(directory: Path) -> pd.DataFrame:
    return pd.read_csv(directory / "metrics" / "raw_fold_metrics.csv").sort_values("fold").reset_index(drop=True)


FAMILIES = ("rmse_num_z", "mae_num_z", "impute_score")  # the gate's model columns
# every column the read and the gate use, so a missing one fails --checks and never half-way through the read
USED = ("impute/induced/impute_score", "impute/masked/impute_score", "decode/loss_checkpoint_epoch", "decode/induced_checkpoint_epoch",
        "total_seconds", "finetune_seconds",
        *(f"impute/{family}/{m}" for m in FAMILIES for family in ("induced/induced_checkpoint", "masked/induced_checkpoint",
                                                                  "induced/induced_checkpoint_calibrated")))
READOUTS = {("H", "induced"): "impute/induced/impute_score", ("H", "masked"): "impute/masked/impute_score",
            ("K", "induced"): f"impute/induced/{BESIDE['K']}/impute_score", ("KC", "induced"): f"impute/induced/{BESIDE['KC']}/impute_score"}


def checks(found: dict[Cell, Path]) -> dict[Cell, pd.DataFrame]:
    frames = {}
    for (variant, seed, arm), directory in found.items():
        frame = table(directory)
        resolved = json.loads((directory / "hyperparameters.json").read_text())
        expected = {"DECODE_CHECKPOINT": "loss", "DECODE_CALIBRATION": "none", "DECODE_PATIENCE": 0, **run.ARMS[arm]}
        cell = (variant, seed, arm)
        assert len(frame) == 5 and {key: resolved[key] for key in expected} == expected, (cell, len(frame))
        missing = [c for c in USED if c not in frame or frame[c].isna().any()]
        assert not missing, (cell, "missing or null", missing)
        for (readout, population), key in READOUTS.items():  # the hand-built keys cannot drift from the project's
            assert report_common.readout_key(frame.columns, "loss", readout, population, "impute_score") == key, (cell, readout, population)
        report_common.opponent(frame, "bar")  # raises on a baseline no class names; nothing printed
        frames[cell] = frame
    same = sum(all(np.array_equal(frames[(v, s, "BIG")][c].to_numpy(), frames[(v, s, "SMALL")][c].to_numpy())
                   for c in frames[(v, s, "SMALL")].columns if "/baseline/" in c) for v, s in UNITS)
    # a time, not a score: BIG reading SMALL's cached baselines shows as a much shorter fine-tuning stage in the smoke
    spans = {arm: np.concatenate([frame["finetune_seconds"].to_numpy(dtype=float) for (_, _, a), frame in frames.items() if a == arm])
             for arm in run.ARMS}
    print(f"checks passed: {len(frames)} runs, five folds each; loss checkpoint, no calibration, DECODE_PATIENCE 0 and the arm's encoder "
          f"in every run; the {len(USED)} columns the read uses present with no null, H, K and KC keys as report_common resolves them, "
          f"the bar resolved on every run; baselines equal within the pair on {same} of {len(UNITS)}; finetune_seconds a fold "
          + ", ".join(f"{arm} {v.min():.0f} to {v.max():.0f}" for arm, v in spans.items()) + "; units by machine: "
          + ", ".join(f"{m} {len(u)}" for m, u in run.UNITS.items()))
    return frames


def show(name: str, v: report_common.Verdict, unit: str, note: str = "") -> str:
    print(f"  {name}: {v.mean:{unit}} [{v.low:{unit}}, {v.high:{unit}}], by seed " + ", ".join(f"{s:{unit}}" for s in v.seeds) + f" -> {v.call}{note}")
    return v.call


def relative(name: str, mine: Values, theirs: Values, note: str = "") -> str:
    """E119's and E121's arithmetic: the fold differences relative to the second, SESOI 1%."""
    return show(name, report_common.verdict([(a - b) / b for a, b in zip(mine, theirs)], sesoi=SESOI), "+.2%", note)


def absolute(name: str, mine: Values, theirs: Values) -> str:
    """The project's rule on the fold differences, with a margin of 1% of the second's mean (D3)."""
    return show(f"{name}: {np.concatenate(mine).mean():.4f} against {np.concatenate(theirs).mean():.4f}",
                report_common.verdict([a - b for a, b in zip(mine, theirs)], 0.01 * float(np.concatenate(theirs).mean())), "+.4f")


def variant_block(variant: str, frames: dict[Cell, pd.DataFrame]) -> str:
    seeds = [seed for seed in (42, 7, 13) if (variant, seed) in UNITS]
    arms = {arm: [frames[(variant, seed, arm)] for seed in seeds] for arm in run.ARMS}

    def col(arm: str, key: str) -> Values:
        return [frame[key].to_numpy(dtype=float) for frame in arms[arm]]

    print(f"\n{variant} (seeds {seeds}, {5 * len(seeds)} fold pairs; H: loss checkpoint, no calibration, induced cells; "
          f"the recorded study read {recorded_readout(variant)})")
    masked = float(np.mean([np.mean((b - s) / s) for b, s in zip(col("BIG", "impute/masked/impute_score"), col("SMALL", "impute/masked/impute_score"))]))
    primary = relative("PRIMARY BIG − SMALL impute_score at H", col("BIG", "impute/induced/impute_score"), col("SMALL", "impute/induced/impute_score"),
                       f"; masked {masked:+.2%}")
    print("  beside, no call:")
    for label, family in BESIDE.items():
        relative(f"BIG − SMALL impute_score at {label}", col("BIG", f"impute/induced/{family}/impute_score"), col("SMALL", f"impute/induced/{family}/impute_score"))
    for arm, arm_frames in arms.items():
        for label, family in BESIDE.items():
            absolute(f"{arm}: H − {label} impute_score", col(arm, "impute/induced/impute_score"), col(arm, f"impute/induced/{family}/impute_score"))
        bar = [report_common.opponent(frame, "bar") for frame in arm_frames]
        absolute(f"{arm} at H − bar ({', '.join(sorted({name for name, _ in bar}))}) impute_score",
                 col(arm, "impute/induced/impute_score"), [values for _, values in bar])
        for criterion in ("loss", "induced"):
            epochs = np.concatenate(col(arm, f"decode/{criterion}_checkpoint_epoch"))
            print(f"  {arm}: {criterion} checkpoint epoch per fold {epochs.min():.0f} to {epochs.max():.0f} (median {np.median(epochs):.0f})")
        print(f"  {arm}: {sum(float(frame['total_seconds'].sum()) for frame in arm_frames) / 3600 / len(arm_frames):.2f} h per run (folds' total_seconds)")
    return primary


def gate() -> None:
    """No score: each finished cell against the recorded run of the same arm, variant and seed, as counts of cells."""
    families = FAMILIES
    passed: dict[str, list[bool]] = {}
    failing: list[str] = []
    recorded = 0
    for variant, seed in UNITS:
        for arm in run.ARMS:
            cell = Path("M" if arm == "SMALL" else arm) / f"{variant}_s{seed}"  # E119's and E121's layout; medusa1's copies under medusa/
            old_tables = [t for root in (RECORDED[run.block(variant)], RECORDED[run.block(variant)] / "medusa") for t in (root / cell).rglob("raw_fold_metrics.csv")]
            recorded += len(old_tables) == 1
            new_runs = [s.parents[1] for root in ROOTS for s in (root / f"{variant}_s{seed}_{arm}" / variant).glob("*/metrics/cv_summary.json")]
            if len(new_runs) != 1:
                continue
            assert len(old_tables) == 1, f"{len(old_tables)} recorded runs for {arm} {variant} seed {seed}"
            new, old = table(new_runs[0]), pd.read_csv(old_tables[0]).sort_values("fold").reset_index(drop=True)
            calibrated = "impute/induced/uncalibrated/impute_score" in old  # the recorded headline is KC there and its K is beside
            assert calibrated == (recorded_readout(variant) == "KC"), (arm, variant, seed)
            old_k = "impute/induced/uncalibrated" if calibrated else "impute/induced"
            pairs = {"loss epoch": [("decode/loss_checkpoint_epoch", "decode/loss_checkpoint_epoch")],
                     "induced epoch": [("decode/induced_checkpoint_epoch", "decode/induced_checkpoint_epoch")],
                     "K beside": [(f"impute/induced/induced_checkpoint/{m}", f"{old_k}/{m}") for m in families],
                     "K beside, masked cells": [(f"impute/masked/induced_checkpoint/{m}", f"impute/masked/{m}") for m in families],
                     "baselines": [(c, c) for c in old.columns if "/baseline/" in c]}
            if calibrated:
                pairs["KC beside"] = [(f"impute/induced/induced_checkpoint_calibrated/{m}", f"impute/induced/{m}") for m in families]
            results = {}
            for check, columns in pairs.items():
                results[check] = all(a in new and np.array_equal(new[a].to_numpy(), old[b].to_numpy()) for a, b in columns)
                results[check + " (within 1e-9)"] = all(
                    a in new and np.allclose(new[a].to_numpy(dtype=float), old[b].to_numpy(dtype=float), rtol=0, atol=1e-9) for a, b in columns)
            old_configuration = old_tables[0].parents[1] / "hyperparameters.json"  # absent from medusa1's copies on gorgona8
            if old_configuration.exists():
                was, now = json.loads(old_configuration.read_text()), json.loads((new_runs[0] / "hyperparameters.json").read_text())
                results["configuration but for the checkpoint and calibration"] = all(
                    now[key] == value for key, value in was.items() if key not in ("DECODE_CHECKPOINT", "DECODE_CALIBRATION"))
            for check, same in results.items():
                passed.setdefault(check, []).append(same)
                if not same and "within" not in check:
                    failing.append(f"{arm} {variant} s{seed}: {check}")
    total = len(UNITS) * len(run.ARMS)
    print(f"gate against {RECORDED['A']} and {RECORDED['B']}: one recorded fold table for {recorded} of {total} cells; "
          f"{len(passed.get('loss epoch', []))} finished cells of {total}")
    for check, cells in passed.items():
        print(f"  {check}: equal on {sum(cells)} of {len(cells)}")
    for line in sorted(failing):
        print("  differs:", line)


def main(read: bool) -> None:
    frames = checks(runs())
    if not read:
        return
    if run.SMOKE:
        sys.exit("the smoke's scores are never read")
    for block, study in (("A", "E119's variants, 40 and 60nan, ADR 0037 decision 3"), ("B", "E121's variants, 20nan, ADR 0018 decision 4")):
        print(f"\n## Block {block} ({study}): BIG − SMALL on impute/induced/impute_score at H, relative to SMALL ({report_common.RULE}, SESOI {SESOI})")
        calls = {variant: variant_block(variant, frames) for variant in run.BLOCKS[block]}
        for name, tag in MECHANISMS:
            own = [call for variant, call in calls.items() if tag in variant]
            print(f"\nPRIMARY (E218 block {block}, BIG − SMALL at H), {name}: {report_common.tally(own)} of {len(own)} -> {reading(block, own)}")
    print("\n  (block A, per mechanism: holds if BIG is better on 3 or more of 4 and worse on none; does not hold if better on 1 or fewer, "
          "or worse on any; partial otherwise. Block B: holds if better on both and worse on none; does not hold if better on neither, "
          "or worse on any; partial otherwise. The blocks are never pooled.)")


if __name__ == "__main__":
    b, n, w = "better", "none", "worse"
    assert [reading("A", c) for c in ([b, b, b, n], [b, b, n, n], [b, n, n, n], [b, b, b, w], [b, b, b, b])] == [
        "holds", "partial", "does not hold", "does not hold", "holds"]
    assert [reading("B", c) for c in ([b, b], [b, n], [n, n], [b, w], [b, "equivalent"])] == ["holds", "partial", "does not hold", "does not hold", "partial"]
    if sys.argv[1:] == ["--checks"]:
        main(read=False)
    elif sys.argv[1:] == ["--gate"]:
        gate()
    elif len(sys.argv) == 1:
        main(read=True)
    else:
        sys.exit(__doc__)

"""E217's one read (docs/tickets/imputation-protocol/104-biodeg-h.md): the default on ``biodeg`` at H, the loss
checkpoint with no calibration, on E195's variants and seeds, against the bar by E195's rule and against the bar and the
tuned bar by E199's, two calls never merged.

    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/biodeg_h_report.py --checks     # no score
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/biodeg_h_report.py --gate       # no score
    QUEUE_STATE=<any>   uv run --python 3.11 python -B scripts/experiments/biodeg_h_report.py --selftest   # fabricated runs only
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/biodeg_h_report.py              # the read

The runs are ``biodeg_h_run``'s; the tuned-bar files are E199's (``<E195's state>/tuned_bar``), which depend on the folds
and not on the checkpoint, each checked to be on its run's folds by the mean fill's scores. ``--checks``: one finished
run per cell, five folds, ``DECODE_CHECKPOINT = loss`` and ``DECODE_CALIBRATION = none`` in every
``hyperparameters.json`` and every other value E195's, every column the read uses present with no null, the bar and the
strong tier chosen on every frame, the tuned-bar file read, and ``finetune_seconds`` per cell (the cache signal, not a
score). ``--checks`` exits 0 only when the read cannot fail on a missing piece. ``--gate``: for every
finished cell, whether its checkpoint epochs, its K and KC beside and its baselines equal E195's run of the cell, as
counts of cells. The read: ``new_tables_report.block`` per variant, whose "decoder" is the run's headline, here H; then,
beside and with no call, H against the bar tuned on the validation mask, H − K and H − KC on the same trajectory, and
E195's own readout (K at 20nan, KC from 40nan) against both bars, each line with no label. Refuses a missing cell, a
failed check and the smoke (``BIODEG_H_SMOKE`` set).
Run from the checkout root.
"""

from __future__ import annotations

import contextlib
import io
import json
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

from scripts.experiments import biodeg_h_run as run  # noqa: E402
from scripts.experiments import new_tables_report as rep  # noqa: E402
from scripts.experiments import new_tables_run  # noqa: E402
from scripts.experiments import report_common  # noqa: E402

new_tables_run.TUNED = run.E195_STATE / "tuned_bar"  # where ``rep.tuned_bar`` looks; E197's own files are untouched
P = rep.P
METRICS = ("rmse_num_z", "mae_num_z", "impute_score")
BESIDE = {"K": "induced_checkpoint", "KC": "induced_checkpoint_calibrated"}  # an H run's other readouts, same trajectory
EPOCHS = {"loss": "decode/loss_checkpoint_epoch", "induced": "decode/induced_checkpoint_epoch"}
NEEDED = [f"{P}/{m}" for m in METRICS] + [f"{P}/{family}/{m}" for family in BESIDE.values() for m in METRICS] \
    + [f"impute/masked/induced_checkpoint/{m}" for m in METRICS] + [*EPOCHS.values(), "total_seconds", "finetune_seconds"]
MASKED = ("mean_mode", "knn_tuned_masked", "hgb_tuned_masked", "lgbm_tuned_masked")  # the weak tier tuned on the validation mask
Folds = list[NDArray[np.float64]]


def study(found: list[str], good: str) -> str:
    """Tickets 84 and 88, over the four levels: ``good`` on all, on none, or otherwise."""
    hits = found.count(good)
    return "supported" if hits == len(found) else "refuted" if hits == 0 else "mixed"


def masked_bar(variant: str, seed: int) -> NDArray[np.float64]:
    """The weak tier tuned on the fixed validation mask, the tuning a deployed model could do: its best member by the
    file's mean (``new_tables_h_report.masked_bar``, restated because that module imports E201's)."""
    tuned = pd.read_csv(new_tables_run.TUNED / "csv" / f"{variant}_s{seed}.csv").sort_values("fold").reset_index(drop=True)
    columns = [f"{P}/baseline/{name}/impute_score" for name in MASKED]
    return np.asarray(tuned[min(columns, key=lambda c: (float(tuned[c].mean()), c))], dtype=float)


def cells(partial: bool = False) -> dict[tuple[str, int], pd.DataFrame]:
    """Each cell's fold table, from its one finished run, checked to be H on E195's configuration before anything reads it."""
    found = {}
    for variant, seed in run.UNITS["gorgona8"]:
        runs = run.finished(variant, seed)
        if partial and not runs:
            continue
        if len(runs) != 1:
            sys.exit(f"{variant} seed {seed}: {len(runs)} finished runs; the ticket reads only a complete study")
        run.check_configuration(json.loads((runs[0] / "hyperparameters.json").read_text()), variant, seed)
        found[(variant, seed)] = rep.fold_table(runs[0])  # asserts five folds
    return found


def checks() -> dict[tuple[str, int], pd.DataFrame]:
    """No score."""
    found = cells()
    for (variant, seed), frame in found.items():
        for which in ("bar", "strong_live"):
            report_common.opponent(frame, which, "induced")
        missing = [column for column in NEEDED if column not in frame.columns]
        assert not missing, (variant, seed, missing)
        assert not frame[NEEDED].isna().any().any(), (variant, seed)  # a null would turn a verdict into nan, not an error
        assert np.isfinite(rep.tuned_bar(variant, seed, frame)).all(), (variant, seed)  # five folds, the run's mean-fill scores
        assert len(masked_bar(variant, seed)) == 5 and np.isfinite(masked_bar(variant, seed)).all(), (variant, seed)
        seconds = frame["finetune_seconds"]
        print(f"  {variant} s{seed}: finetune_seconds per fold {seconds.min():.0f} to {seconds.max():.0f}")
    print(f"checks passed: {len(found)} cells, one finished run each, five folds, loss checkpoint and no calibration in every run, "
          f"every other recorded hyperparameter E195's (DECODE_PATIENCE 0), a bar and a strong tier in every run, every column "
          f"the read uses with no null, E199's tuned-bar file on each run's folds")
    return found


def gate() -> dict[str, list[bool]]:
    """No score: each finished cell against E195's run of it, as counts of cells."""
    passed: dict[str, list[bool]] = {}
    failing = []
    for (variant, seed), new in cells(partial=True).items():
        old = rep.fold_table(run.e195_run(variant, seed))
        calibrated = f"{P}/uncalibrated/impute_score" in old  # E195's headline is KC there and its K is beside
        old_k = f"{P}/uncalibrated" if calibrated else P
        pairs = {"loss epoch": [(EPOCHS["loss"], EPOCHS["loss"])], "induced epoch": [(EPOCHS["induced"], EPOCHS["induced"])],
                 "K beside": [(f"{P}/{BESIDE['K']}/{m}", f"{old_k}/{m}") for m in METRICS],
                 "K beside, masked cells": [(f"impute/masked/induced_checkpoint/{m}", f"impute/masked/{m}") for m in METRICS],
                 "baselines": [(c, c) for c in old.columns if "/baseline/" in c]}
        if calibrated:
            pairs["KC beside (40nan and above)"] = [(f"{P}/{BESIDE['KC']}/{m}", f"{P}/{m}") for m in METRICS]
        for check, columns in pairs.items():
            same = all(a in new and np.array_equal(new[a].to_numpy(), old[b].to_numpy()) for a, b in columns)
            close = all(a in new and np.allclose(new[a].to_numpy(dtype=float), old[b].to_numpy(dtype=float), rtol=0, atol=1e-9) for a, b in columns)
            passed.setdefault(check, []).append(same)
            passed.setdefault(check + " (within 1e-9)", []).append(close)
            if not same:
                failing.append(f"{variant} s{seed}: {check}")
    print(f"gate against {run.E195_STATE}: {len(passed.get('loss epoch', []))} finished cells of {len(run.UNITS['gorgona8'])}")
    for check, results in passed.items():
        print(f"  {check}: equal on {sum(results)} of {len(results)}")
    for line in sorted(failing):
        print("  differs:", line)
    return passed


def contrast(name: str, mine: Folds, theirs: Folds) -> None:
    """A beside line: the difference, its interval and the seeds' means, with no label, so no line reads as a call."""
    v = report_common.verdict([a - b for a, b in zip(mine, theirs)], 0.01 * float(np.concatenate(theirs).mean()))
    print(f"    {name}: {np.concatenate(mine).mean():.4f} against {np.concatenate(theirs).mean():.4f}, {v.mean:+.4f} "
          f"[{v.low:+.4f}, {v.high:+.4f}], by seed " + ", ".join(f"{s:+.4f}" for s in v.seeds))


def block(variant: str, found: dict[tuple[str, int], pd.DataFrame]) -> tuple[str, str]:
    """Print a variant's reading; return its call against the bar (E195's rule) and its outcome against both bars (E199's)."""
    frames = [found[(variant, seed)] for seed in run.SEEDS]

    def col(key: str) -> Folds:
        return [frame[key].to_numpy(dtype=float) for frame in frames]

    own = col(f"{P}/impute_score")
    bars = [report_common.opponent(frame, "bar", "induced")[1] for frame in frames]
    tuned = [rep.tuned_bar(variant, seed, frame) for seed, frame in zip(run.SEEDS, frames)]
    print("\nH (loss checkpoint, no calibration) is the decoder of this block: ", end="")
    outcome = rep.block(variant, frames, tuned)
    bar = report_common.verdict([a - b for a, b in zip(own, bars)], 0.01 * float(np.concatenate(bars).mean())).call  # the block's first line
    tun = report_common.verdict([a - b for a, b in zip(own, tuned)], 0.01 * float(np.concatenate(tuned).mean())).call
    assert rep.outcome(bar, tun) == outcome, variant
    print("  beside, no study-level call (the strong tier's label above is new_tables_report's and enters no call):")
    contrast("H − the bar tuned on the validation mask", own, [masked_bar(variant, seed) for seed in run.SEEDS])
    for label, family in BESIDE.items():
        contrast(f"H − {label}, same trajectory", own, col(f"{P}/{family}/impute_score"))
    oracle = "K" if variant == "biodeg_20nan" else "KC"  # E195's headline at this level
    contrast(f"{oracle} − bar (the gate expects E195's line)", col(f"{P}/{BESIDE[oracle]}/impute_score"), bars)
    contrast(f"{oracle} − tuned bar (the gate expects E199's line)", col(f"{P}/{BESIDE[oracle]}/impute_score"), tuned)
    for criterion, column in EPOCHS.items():
        epochs = np.concatenate(col(column))
        print(f"    {criterion} checkpoint epoch per fold {epochs.min():.0f} to {epochs.max():.0f} (median {np.median(epochs):.0f})")
    print("    hours per run (folds' total_seconds): " + ", ".join(f"{float(frame['total_seconds'].sum()) / 3600:.2f}" for frame in frames))
    return bar, outcome


def main(read: bool) -> tuple[str, str] | None:
    found = checks()
    if not read:
        return None
    if run.SMOKE:
        sys.exit("the smoke's scores are never read")
    results = [block(variant, found) for variant in run.VARIANTS]
    calls, outcomes = [bar for bar, _ in results], [outcome for _, outcome in results]
    study_calls = study(calls, "better"), study(outcomes, "win")
    print(f"\nE217, E195's rule at H. AGAINST THE BAR over {len(calls)} variants: {report_common.tally(calls)} -> {study_calls[0]}")
    print(f"E217, E199's rule at H. AGAINST THE BAR AND THE TUNED BAR over {len(outcomes)} variants: {rep.counts(outcomes)} -> {study_calls[1]}")
    print("  (per variant by report_common.verdict, margin 1% of the opponent's mean; a win is better than both bars, a loss is worse "
          "than either; each call: supported on all four, refuted on none, mixed otherwise; the two calls are never merged)")
    return study_calls


def fabricate(root: Path, shift: float) -> None:
    """E195-shaped and H-shaped run directories and tuned-bar files with made-up numbers: K 0.70, the tuned bar 0.78, the bar
    0.80, H at K plus ``shift``."""
    rng = np.random.default_rng(0)
    (root / "e195" / "tuned_bar" / "csv").mkdir(parents=True, exist_ok=True)
    for variant, seed in run.UNITS["gorgona8"]:
        base = pd.DataFrame({"fold": range(5), "total_seconds": 300.0, "finetune_seconds": 250.0, EPOCHS["loss"]: 200, EPOCHS["induced"]: 300})
        for population in ("induced", "masked"):
            for name, level in (("mean_mode", 1.0), ("hgb", 0.80), ("missforest", 0.75)):
                for m in METRICS:
                    base[f"impute/{population}/baseline/{name}/{m}"] = level + rng.normal(0, 1e-3, 5)
        old, new = base.copy(), base.copy()
        calibrated = variant != "biodeg_20nan"
        for m in METRICS:
            k = 0.70 + rng.normal(0, 1e-3, 5)
            old[f"impute/masked/{m}"] = new[f"impute/masked/induced_checkpoint/{m}"] = k + 0.1
            new[f"impute/masked/{m}"], new[f"{P}/{m}"] = k + 0.2, k + shift
            new[f"{P}/induced_checkpoint/{m}"], new[f"{P}/induced_checkpoint_calibrated/{m}"] = k, k - 0.01
            old[f"{P}/{m}"] = k - 0.01 if calibrated else k
            if calibrated:
                old[f"{P}/uncalibrated/{m}"] = k
        tuned = base.filter(regex="fold|mean_mode").assign(**{f"{P}/baseline/{name}/impute_score": level for name, level in (
            ("tuned_bar", 0.78), ("knn_tuned_masked", 0.82), ("hgb_tuned_masked", 0.79), ("lgbm_tuned_masked", 0.81))})
        tuned.to_csv(root / "e195" / "tuned_bar" / "csv" / f"{variant}_s{seed}.csv", index=False)
        hyper: dict[str, object] = {"DECODE_PATIENCE": 0, "LAYERS": 2, "EPOCHS_DECODE": 450}
        for directory, frame, resolved in (
                (root / "e195" / "results" / f"{variant}_s{seed}_K", old, {**hyper, "DECODE_CHECKPOINT": "induced", "DECODE_CALIBRATION": "gaps" if calibrated else "none"}),
                (run.cell_dir(variant, seed), new, {**hyper, "DECODE_CHECKPOINT": "loss", "DECODE_CALIBRATION": "none", "DECODE_HUBER_DELTA": 0.0,
                                                    "EPOCHS_DECODE": 5 if run.SMOKE else 450})):
            (directory / variant / "r" / "metrics").mkdir(parents=True, exist_ok=True)
            frame.to_csv(directory / variant / "r" / "metrics" / "raw_fold_metrics.csv", index=False)
            (directory / variant / "r" / "metrics" / "cv_summary.json").write_text("{}")
            (directory / variant / "r" / "hyperparameters.json").write_text(json.dumps(resolved))


def selftest() -> None:
    """The checks, the gate and the read on fabricated runs; no real run is opened. Under the smoke: the checks and the
    gate on its two cells, and the read refused."""
    assert [study(found, "win") for found in (["win"] * 4, ["win"] * 3 + ["loss"], ["neither"] * 4)] == ["supported", "mixed", "refuted"]
    units = run.UNITS["gorgona8"]
    calibrated = sum(variant != "biodeg_20nan" for variant, _ in units)
    kept = run.STATE, run.E195_STATE, new_tables_run.TUNED
    with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
        root = Path(directory)
        run.STATE, run.E195_STATE, new_tables_run.TUNED = root / "state", root / "e195", root / "e195" / "tuned_bar"
        for shift, expected in ((0.02, ("supported", "supported")), (0.09, ("supported", "refuted")), (0.2, ("refuted", "refuted"))):
            fabricate(root, shift)  # H better than both bars; between them (worse than the tuned bar); worse than both
            results = gate()
            assert len(results) == 12 and all(len(found) == len(units) and all(found) for check, found in results.items() if "KC" not in check)
            assert all(len(found) == calibrated and all(found) for check, found in results.items() if "KC" in check)
            if run.SMOKE:
                checks()
                try:
                    main(read=True)
                except SystemExit as stop:
                    assert "never read" in str(stop.code)
                else:
                    raise AssertionError("the smoke was read")
                break
            assert main(read=True) == expected, (shift, expected)
        moved = next((root / "state" / "results").glob("biodeg_40nan_s1123_*/*/r/metrics/raw_fold_metrics.csv"))
        pd.read_csv(moved).assign(**{EPOCHS["loss"]: 201}).to_csv(moved, index=False)
        assert [found.count(False) for found in gate().values()][:4] == [1, 1, 0, 0]  # the loss epoch, exactly and within 1e-9
    run.STATE, run.E195_STATE, new_tables_run.TUNED = kept
    print("selftest passed: " + ("the smoke's checks and gate on 2 fabricated cells, its read refused" if run.SMOKE else
          "the two calls on three fabricated studies") + ", the gate equal on all and failing on a moved epoch")


if __name__ == "__main__":
    if sys.argv[1:] == ["--checks"]:
        main(read=False)
    elif sys.argv[1:] == ["--gate"]:
        gate()
    elif sys.argv[1:] == ["--selftest"]:
        selftest()
    elif len(sys.argv) == 1:
        main(read=True)
    else:
        sys.exit(__doc__)

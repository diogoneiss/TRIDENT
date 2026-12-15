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

``WIDE_HUBER_TABLE=nomao`` (E214, ticket 101): E215's checks and read on ``nomao_20nan`` and ``_40nan``, seeds 2694
(gorgona8), 4817 and 9236 (medusa1). ``--checks --partial`` checks only the cells found (any mode). Both arms of a unit
must come from one machine's directory. ``--checks`` also prints each cell's median ``finetune_seconds`` (a time: HU's
short when it read SQ's cached baselines). The read adds a second call, never merged with the first: ticket 80's rule
(E191) on SQ at H against the bar; beside, HU − SQ on the categorical error (``1 − acc_cat``). No ``--gate``: fresh seeds, nothing recorded to equal. ``--selftest`` (no real
run): the checks and both calls on fabricated cells.
"""

from __future__ import annotations

import contextlib
import io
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

from scripts.experiments import report_common  # noqa: E402
from scripts.experiments import wide_huber_run as run  # noqa: E402

BESIDE = {"K": "induced_checkpoint", "KC": "induced_checkpoint_calibrated"}  # an H run's other readouts, same trajectory

STATE = Path(os.environ["QUEUE_STATE"])
ROOTS = (STATE / "results", STATE / "medusa1" / "results")
NOMAO = run.TABLE == "nomao"


def call(better: int, worse_score: int) -> str:
    """The study's rule over its variants: better on at least two (tickets 99 and 102: of three; ticket 101: of two,
    so on both)."""
    if better == 0:
        return "refuted"
    if better == 1:
        return "mixed"
    return "supported" if worse_score == 0 else "trades"


def standing(calls: list[str]) -> str:
    """Ticket 80's (E191's) study call, here on SQ at H against the bar over E214's variants (ticket 101)."""
    better = calls.count("better")
    return "supported" if better == len(calls) else "refuted" if better == 0 else "mixed"


def runs(partial: bool = False) -> dict[tuple[str, int, str], tuple[Path, str]]:
    """Each cell's one finished run directory and the machine it came from (``partial``: only the cells found)."""
    found: dict[tuple[str, int, str], tuple[Path, str]] = {}
    for machine, units in run.UNITS.items():
        for variant, seed in units:
            for arm in run.ARMS:
                hits = [summary.parents[1] for root in ROOTS
                        for summary in (root / f"{variant}_s{seed}_{arm}" / variant).glob("*/metrics/cv_summary.json")]
                if partial and not hits:
                    continue
                if len(hits) != 1:
                    sys.exit(f"{arm} {variant} seed {seed}: {len(hits)} finished runs; the ticket reads only a complete study")
                found[(variant, seed, arm)] = (hits[0], machine)
            pair = [found[(variant, seed, arm)][0] for arm in run.ARMS if (variant, seed, arm) in found]
            # ADR 0035: both arms of a unit on one machine, so in one machine's results directory
            assert len({directory.parents[2] for directory in pair}) <= 1, f"{variant} seed {seed}: arms from two machines"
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
          + "; units by machine: " + ", ".join(f"{m} {len(u)}" for m, u in run.UNITS.items())
          + (f"; found by machine: " + ", ".join(f"{m} {sum(f[1] == m for f in found.values())}" for m in run.UNITS)
             + f" of {sum(len(u) for u in run.UNITS.values()) * len(run.ARMS)} cells" if NOMAO else ""))
    if NOMAO:  # a time, not a score: HU's is short when it read the baselines SQ cached
        for (variant, seed, arm), frame in sorted(frames.items()):
            print(f"  {variant} s{seed} {arm} ({found[(variant, seed, arm)][1]}): finetune_seconds median "
                  f"{float(frame['finetune_seconds'].median()):.0f} per fold")
    return frames


def contrast(name: str, mine: list[NDArray[np.float64]], theirs: list[NDArray[np.float64]]) -> str:
    v = report_common.verdict([a - b for a, b in zip(mine, theirs)], 0.01 * float(np.concatenate(theirs).mean()))
    print(f"  {name}: {np.concatenate(mine).mean():.4f} against {np.concatenate(theirs).mean():.4f}, "
          f"{v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}], by seed " + ", ".join(f"{s:+.4f}" for s in v.seeds) + f" -> {v.call}")
    return v.call


def block(variant: str, frames: dict[tuple[str, int, str], pd.DataFrame]) -> tuple[str, str, str]:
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
    sq_bar = ""
    if NOMAO:  # ticket 101's second call (ticket 80's rule), never merged with the primary
        bar = [report_common.opponent(frame, "bar") for frame in k]
        sq_bar = contrast(f"SECOND CALL {base} at H − bar ({', '.join(sorted({name for name, _ in bar}))}) impute_score",
                          col(k, "impute/induced/impute_score"), [values for _, values in bar])
    print("  beside, no call:")
    contrast(f"HU − {base} rmse_num_z", col(hu, "impute/induced/rmse_num_z"), col(k, "impute/induced/rmse_num_z"))
    if NOMAO:  # nomao's 29 categorical columns share impute_score and the decoder's loss; as an error, so lower is better
        contrast(f"HU − {base} categorical error (1 − acc_cat)", [1 - a for a in col(hu, "impute/induced/acc_cat")],
                 [1 - a for a in col(k, "impute/induced/acc_cat")])
    if run.H:
        for label, family in BESIDE.items():
            for metric in ("mae_num_z", "impute_score"):
                contrast(f"HU − {base} at {label} {metric}", col(hu, f"impute/induced/{family}/{metric}"), col(k, f"impute/induced/{family}/{metric}"))
        for arm, arm_frames in ((base, k), ("HU", hu)):
            for label, family in BESIDE.items():
                for metric in ("mae_num_z", "impute_score"):
                    contrast(f"{arm}: H − {label} {metric}", col(arm_frames, f"impute/induced/{metric}"), col(arm_frames, f"impute/induced/{family}/{metric}"))
            bar = [report_common.opponent(frame, "bar") for frame in arm_frames]
            if not (NOMAO and arm == base):  # on nomao SQ's line is the second call, above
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
    return mae, score, sq_bar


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


def study(frames: dict[tuple[str, int, str], pd.DataFrame]) -> tuple[str, str]:
    """The per-variant blocks and the study's call (on nomao also the second call, else "")."""
    variants = sorted({variant for variant, _, _ in frames}, key=lambda v: int(v.split("_")[1][:-3]))
    calls = [block(variant, frames) for variant in variants]
    better = sum(mae == "better" for mae, _, _ in calls)
    worse = sum(score == "worse" for _, score, _ in calls)
    primary = call(better, worse)
    print(f"\n{run.STUDY} PRIMARY over {len(calls)} variants: HU better by mae_num_z on {better}, worse by impute_score on {worse} "
          f"-> {primary}")
    if NOMAO:
        print(f"  (supported: better on both and worse on none; trades: better on both and worse on 1 or more; "
              f"refuted: better on none; mixed: better on 1; {report_common.RULE}; margin 1% of SQ's mean)")
        second = standing([sq_bar for _, _, sq_bar in calls])
        print(f"{run.STUDY} SECOND CALL (ticket 80's rule, SQ at H against the bar's best by run, never merged with the primary): "
              f"better on {sum(c == 'better' for _, _, c in calls)} of {len(calls)} -> {second}")
        print(f"  (supported: better on both; refuted: better on none; mixed: otherwise; {report_common.RULE}; margin 1% of the bar's mean)")
        return primary, second
    print(f"  (supported: better on at least 2 of {len(calls)} and worse on none; trades: better on at least 2 and worse on 1 or more; "
          f"refuted: better on none; mixed: better on 1; {report_common.RULE}; margin 1% of K's mean)")
    return primary, ""


def main(read: bool, partial: bool = False) -> None:
    frames = checks(runs(partial))
    if read:
        study(frames)


def selftest() -> None:
    """E214's checks and both calls on fabricated cells in a scratch state; no real run is opened."""
    global ROOTS
    if not NOMAO:
        sys.exit("--selftest covers E214 (WIDE_HUBER_TABLE=nomao) only")
    assert [standing(c) for c in (["better"] * 2, ["better", "none"], ["worse", "none"], ["better", "worse"])] == [
        "supported", "mixed", "refuted", "mixed"]
    rng = np.random.default_rng(0)
    folds = np.arange(5)

    def frame(arm: str) -> pd.DataFrame:
        mae = 0.05 + rng.normal(0, 0.001, 5) - (0.01 if arm == "HU" else 0.0)
        score = 0.15 + rng.normal(0, 0.002, 5)
        columns: dict[str, NDArray[np.float64]] = {"fold": folds.astype(float)}
        for prefix in ("impute/induced", "impute/induced/induced_checkpoint", "impute/induced/induced_checkpoint_calibrated"):
            columns[f"{prefix}/mae_num_z"], columns[f"{prefix}/impute_score"] = mae + 0.0005, score + 0.001
        columns["impute/induced/mae_num_z"], columns["impute/induced/impute_score"] = mae, score
        columns["impute/induced/rmse_num_z"], columns["impute/masked/mae_num_z"] = score, mae + 0.001
        columns["impute/induced/acc_cat"] = 0.9 + rng.normal(0, 0.002, 5)
        for name, level in (("mean_mode", 1.0), ("knn5", 0.3), ("hgb", 0.25), ("lgbm", 0.24), ("missforest", 0.2), ("ice", 0.22)):
            columns[f"impute/induced/baseline/{name}/impute_score"] = level + rng.normal(0, 0.002, 5)
        columns["impute/induced/baseline/missforest/mae_num_z"] = np.full(5, 0.04)
        columns["decode/loss_checkpoint_epoch"] = columns["decode/induced_checkpoint_epoch"] = np.full(5, 400.0)
        columns["total_seconds"], columns["finetune_seconds"] = np.full(5, 9000.0), np.full(5, 2000.0 if arm == "SQ" else 20.0)
        return pd.DataFrame(columns)

    with tempfile.TemporaryDirectory() as scratch, contextlib.redirect_stdout(io.StringIO()) as out:
        state = Path(scratch)
        ROOTS = (state / "results", state / "medusa1" / "results")
        # the read's frames hold missForest's columns equal across a pair (one cache), as the real cells do
        pairs = {(v, s): (frame("SQ"), frame("HU")) for units in run.UNITS.values() for v, s in units}
        for (v, s), (sq, hu) in pairs.items():
            hu["impute/induced/baseline/missforest/mae_num_z"] = sq["impute/induced/baseline/missforest/mae_num_z"]
        for machine, units in run.UNITS.items():
            root = ROOTS[0] if machine == "gorgona8" else ROOTS[1]
            for variant, seed in units:
                for arm, cell in zip(run.ARMS, pairs[(variant, seed)]):
                    directory = root / f"{variant}_s{seed}_{arm}" / variant / "20261210_000000"
                    (directory / "metrics").mkdir(parents=True)
                    (directory / "metrics" / "cv_summary.json").write_text("{}")
                    cell.to_csv(directory / "metrics" / "raw_fold_metrics.csv", index=False)
                    (directory / "hyperparameters.json").write_text(json.dumps(
                        {"DECODE_HUBER_DELTA": run.ARMS[arm] or 0.0, "DECODE_CHECKPOINT": "loss", "DECODE_CALIBRATION": "none"}))
        frames = checks(runs())
        assert len(frames) == 12 and "found by machine: gorgona8 4, medusa1 8 of 12 cells" in out.getvalue()
        assert out.getvalue().count("finetune_seconds median") == 12
        assert study(frames) == ("supported", "supported")
        assert out.getvalue().count("categorical error (1 − acc_cat)") == 2  # beside, once per variant
        # one variant's HU worse by impute_score: trades; HU no better by mae_num_z on one, then both: mixed, refuted
        moved = {key: f.copy() for key, f in frames.items()}
        for (v, s, a), f in moved.items():
            if a == "HU" and v == "nomao_40nan":
                f["impute/induced/impute_score"] += 0.02
        assert study(moved)[0] == "trades"
        for levels, expected in (({"nomao_20nan"}, "mixed"), ({"nomao_20nan", "nomao_40nan"}, "refuted")):
            moved = {key: f.copy() for key, f in frames.items()}
            for (v, s, a), f in moved.items():
                if a == "HU" and v in levels:
                    f["impute/induced/mae_num_z"] = moved[(v, s, "SQ")]["impute/induced/mae_num_z"] + 0.0005
            assert study(moved)[0] == expected, levels
        # SQ above the bar on one level, then both: the second call mixed, refuted; the primary does not move
        for levels, expected in (({"nomao_40nan"}, "mixed"), ({"nomao_20nan", "nomao_40nan"}, "refuted")):
            moved = {key: f.copy() for key, f in frames.items()}
            for (v, s, a), f in moved.items():
                if a == "SQ" and v in levels:
                    f["impute/induced/impute_score"] += 0.2
            assert study(moved)[1] == expected, levels
        # a missing cell: the full checks refuse, --partial checks the 11 found
        hu_dir = ROOTS[1] / "nomao_40nan_s9236_HU"
        (hu_dir / "nomao_40nan" / "20261210_000000" / "metrics" / "cv_summary.json").unlink()
        with contextlib.suppress(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            runs()
            raise AssertionError("runs() read an incomplete study")
        assert len(checks(runs(partial=True))) == 11
        # a pair split between machines, a wrong delta, a calibrated run: refused
        hu_dir.rename(ROOTS[0] / hu_dir.name)
        (ROOTS[0] / hu_dir.name / "nomao_40nan" / "20261210_000000" / "metrics" / "cv_summary.json").write_text("{}")
        try:
            runs(partial=True)
        except AssertionError as error:
            assert "arms from two machines" in str(error), error
        else:
            raise RuntimeError("a pair split between machines was read")
        (ROOTS[0] / hu_dir.name).rename(hu_dir)
        hyper = ROOTS[0] / "nomao_20nan_s2694_HU" / "nomao_20nan" / "20261210_000000" / "hyperparameters.json"
        for wrong in ({"DECODE_HUBER_DELTA": 0.0}, {"DECODE_CALIBRATION": "gaps"}):
            good = hyper.read_text()
            hyper.write_text(json.dumps({**json.loads(good), **wrong}))
            try:
                checks(runs(partial=True))
                raise RuntimeError(f"{wrong} passed the checks")
            except AssertionError:
                pass
            hyper.write_text(good)
    print("selftest passed: on fabricated cells (gorgona8's under <state>/results, medusa1's under <state>/medusa1/results) "
          "the checks find 12 and print each cell's finetune_seconds; the read prints the categorical error beside; the primary comes out supported, then trades, mixed and "
          "refuted; the second call supported, then mixed and refuted; a missing cell stops the full checks and --partial "
          "finds 11; a pair split between machines, a wrong delta and a calibrated run are refused")


if __name__ == "__main__":
    assert [call(b, w) for b, w in ((0, 0), (1, 0), (1, 2), (2, 0), (3, 0), (2, 1), (3, 3))] == [
        "refuted", "mixed", "mixed", "supported", "supported", "trades", "trades"]
    if sys.argv[1:] == ["--checks"]:
        main(read=False)
    elif sys.argv[1:] == ["--checks", "--partial"]:
        main(read=False, partial=True)
    elif sys.argv[1:] == ["--gate"]:
        if NOMAO:
            sys.exit("E214 has no gate: fresh seeds, no recorded run to equal (ticket 101)")
        gate()
    elif sys.argv[1:] == ["--selftest"]:
        selftest()
    elif len(sys.argv) == 1:
        main(read=True)
    else:
        sys.exit(__doc__)

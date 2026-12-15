"""E229's one read, from the run directories of the study's state.

    uv run --python 3.11 python -B scripts/experiments/large_tables_h_report.py --selftest
    uv run --python 3.11 python -B scripts/experiments/large_tables_h_report.py --checks [--partial]  # no score
    uv run --python 3.11 python -B scripts/experiments/large_tables_h_report.py --gate                # no score
    uv run --python 3.11 python -B scripts/experiments/large_tables_h_report.py                       # the read, gorgona8

Reads ``<state>/results`` and ``<state>/medusa1/results`` (medusa1's units, copied there with ``rsync
--ignore-existing``); the state is the runner's ``STATE``. ``--checks`` prints no score: one finished run per cell
(``--partial``: per finished cell), five folds; its ``hyperparameters.json`` equal to the recorded run's but for the
readout where the record is on this disk (the runner's ``check_configuration``), and elsewhere loss checkpoint, no
calibration, DECODE_PATIENCE 0, the four new keys and the pair's arm differences (``pair_check``); every column the
read and the gate use with no null; H, K and KC keys as ``report_common.readout_key`` resolves them; the bar resolved
on every run; on gorgona8, the store: one FINISHED parent per found cell with its host, none RUNNING, and its mirror;
then counts of pairs with equal baselines and each arm's ``finetune_seconds`` range (a time: the smoke's cache check).
``--gate`` prints no score either: for every finished cell, whether its checkpoint epochs, its K and KC beside, its
baselines and its configuration equal the recorded E104, E116 or E109 run of the same arm, variant and seed, as counts
of cells. Without a flag: the checks over all 54 cells, then per block and variant the second arm − the first on the
induced ``impute_score`` at H, relative to the first (E104's, E116's and E109's arithmetic, ``report_common.verdict``,
SESOI 1%), the things beside, and each block's call by its study's rule. The blocks are never pooled. Refuses to read
with a cell missing or a check failing, and never reads the smoke. Run from the checkout root.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import sqlite3
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import large_tables_h_run as run  # noqa: E402
from scripts.experiments import report_common  # noqa: E402

Cell = tuple[str, str, int, str]  # block, variant, seed, arm
Values = list[NDArray[np.float64]]  # one array of five folds per seed

BESIDE = {"K": "induced_checkpoint", "KC": "induced_checkpoint_calibrated"}  # an H run's other readouts, same trajectory
SESOI = 0.01  # E104's, E109's and E116's
HOST = {"gorgona8": "gorgona8", "medusa1": "medusa"}  # the store's ``host`` tag is socket.gethostname()
RECORDED = {block: run.HOME / f"trident-2026-10-30-large-batch-{study}" for block, study in run.STUDY.items()}
STUDIES = {"P": "E104's variants, ADR 0036: P600 − M450", "E": "E116's variants, ADR 0037: BIG − SMALL",
           "Q": "E109's variant, ADR 0036's amendment: P600 − M450"}
UNITS = [unit for units in run.UNITS.values() for unit in units]
MACHINE_OF = {unit: machine for machine, units in run.UNITS.items() for unit in units}
# the scripts modules the read and the gate load; the chain's FROZEN names each (``--selftest`` asserts the set)
LOADED = {"scripts", "scripts.experiments", "scripts.experiments.large_tables_h_run", "scripts.experiments.report_common"}


def roots() -> tuple[Path, Path]:
    return run.STATE / "results", run.STATE / "medusa1" / "results"


def reading(block: str, calls: list[str]) -> str:
    """A block's call under its study's rule: E104's and E116's over four variants ("replicated" read "holds" at H),
    E109's over one (supported if better, not supported otherwise)."""
    better, worse = calls.count("better"), calls.count("worse")
    if block == "Q":
        assert len(calls) == 1, calls
        return "supported" if calls == ["better"] else "not supported"
    assert len(calls) == 4, calls
    return "holds" if better >= 3 and worse == 0 else "does not hold" if better <= 1 or worse else "partial"


def recorded_readout(variant: str) -> str:
    """The readout the recorded headline was: ``auto`` calibrated from 30% of the cells missing, so K at 20nan
    (no ``uncalibrated`` family in the fold table) and KC at 40 and 60nan."""
    return "K" if variant.endswith("_20nan") else "KC"


def new_runs(arm: str, variant: str, seed: int) -> list[Path]:
    return [s.parents[1] for root in roots() for s in (root / f"{variant}_s{seed}_{arm}" / variant).glob("*/metrics/cv_summary.json")]


def runs(partial: bool = False) -> dict[Cell, Path]:
    found: dict[Cell, Path] = {}
    for block, variant, seed in UNITS:
        for arm in run.ARMS[block]:
            hits = new_runs(arm, variant, seed)
            if partial and not hits:
                continue
            if len(hits) != 1:
                sys.exit(f"{arm} {variant} seed {seed}: {len(hits)} finished runs; only --partial reads an incomplete study")
            found[(block, variant, seed, arm)] = hits[0]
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


def checks(found: dict[Cell, Path], store: bool = True) -> dict[Cell, pd.DataFrame]:
    """No score."""
    frames, configurations = {}, {}
    against = 0
    for cell, directory in found.items():
        block, variant, seed, arm = cell
        frame = table(directory)
        resolved = json.loads((directory / "hyperparameters.json").read_text())
        if run.recorded_runs(block, arm, variant, seed):
            run.check_configuration(resolved, block, arm, variant, seed)
            against += 1
        else:  # medusa1's cells on gorgona8, whose recorded files stay on medusa1 (its own --checks compared them)
            assert MACHINE_OF[(block, variant, seed)] != run.MACHINE, cell
            assert (resolved["DECODE_CHECKPOINT"], resolved["DECODE_CALIBRATION"], resolved["DECODE_PATIENCE"]) == ("loss", "none", 0), cell
            assert {key: resolved[key] for key in run.NEW_KEYS} == run.NEW_KEYS, cell
        configurations[cell] = resolved
        assert len(frame) == 5, (cell, len(frame))
        missing = [c for c in USED if c not in frame or frame[c].isna().any()]
        assert not missing, (cell, "missing or null", missing)
        for (readout, population), key in READOUTS.items():  # the hand-built keys cannot drift from the project's
            assert report_common.readout_key(frame.columns, "loss", readout, population, "impute_score") == key, (cell, readout, population)
        report_common.opponent(frame, "bar")  # raises on a baseline no class names; nothing printed
        frames[cell] = frame
    pairs = [(b, v, s) for b, v, s in UNITS if all((b, v, s, arm) in frames for arm in run.ARMS[b])]
    for b, v, s in pairs:
        if not run.recorded_runs(b, run.ARMS[b][0], v, s):  # where check_configuration could not tie each arm to its record
            run.pair_check(b, v, *(configurations[(b, v, s, arm)] for arm in run.ARMS[b]))
    same = sum(all(np.array_equal(frames[(b, v, s, run.ARMS[b][1])][c].to_numpy(), frames[(b, v, s, run.ARMS[b][0])][c].to_numpy())
                   for c in frames[(b, v, s, run.ARMS[b][0])].columns if "/baseline/" in c) for b, v, s in pairs)
    # a time, not a score: the second arm reading the first's cached baselines shows as a much shorter fine-tuning stage
    spans = {arm: np.concatenate([frame["finetune_seconds"].to_numpy(dtype=float) for (_, _, _, a), frame in frames.items() if a == arm])
             for arm in ("M450", "P600", "SMALL", "BIG") if any(c[3] == arm for c in frames)}
    where = "left to gorgona8's checks (this store is a replica)" if run.MACHINE != "gorgona8" else "not checked (smoke or selftest)"
    if store and run.MACHINE == "gorgona8" and not run.SMOKE:
        store_checks(list(frames))
        where = f"one FINISHED parent with its host, none RUNNING, and its mirror, for each of the {len(frames)}"
    total = len(UNITS) * 2
    print(f"checks passed{' (smoke)' if run.SMOKE else ''}: {len(frames)} of {total} cells, five folds each "
          f"({', '.join(f'{m} {sum(MACHINE_OF[c[:3]] == m for c in frames)}' for m in run.UNITS)}); {against} against their "
          f"recorded configuration but for the readout, {len(frames) - against} by the recipe, DECODE_PATIENCE 0, the new keys and "
          f"the pair's differences; the {len(USED)} columns the read uses present with no null, H, K and KC keys as report_common "
          f"resolves them, the bar resolved on every run; baselines equal within the pair on {same} of {len(pairs)} complete pairs; "
          f"finetune_seconds a fold " + ", ".join(f"{arm} {v.min():.0f} to {v.max():.0f}" for arm, v in spans.items())
          + f"; store: {where}")
    return frames


def store_checks(found: Sequence[Cell]) -> None:
    """The store, for the found cells only: the other machine may still be training under the same tag."""
    store = sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)
    rows = store.execute(
        """select r.run_uuid, r.status, r.lifecycle_stage, d.value, s.value, a.value, coalesce(h.value, ''), coalesce(c.value, ''),
                  coalesce(k.value, ''), coalesce(q.value, '')
           from runs r
           join tags x on x.run_uuid = r.run_uuid and x.key = 'experiment' and x.value = ?
           join tags d on d.run_uuid = r.run_uuid and d.key = 'dataset'
           join tags s on s.run_uuid = r.run_uuid and s.key = 'seed'
           join tags a on a.run_uuid = r.run_uuid and a.key = 'arm'
           join tags p on p.run_uuid = r.run_uuid and p.key = 'run_role' and p.value = 'parent'
           join tags m on m.run_uuid = r.run_uuid and m.key = 'is_mirror' and m.value = 'false'
           left join tags h on h.run_uuid = r.run_uuid and h.key = 'host'
           left join tags c on c.run_uuid = r.run_uuid and c.key = 'decode_checkpoint'
           left join tags k on k.run_uuid = r.run_uuid and k.key = 'decode_calibration'
           left join tags q on q.run_uuid = r.run_uuid and q.key = 'decode_patience'""", (run.EXPERIMENT,)).fetchall()
    mirrors = [value for (value,) in store.execute("select value from tags where key = 'source_run_id'")]
    for block, variant, seed, arm in found:
        mine = [row for row in rows if (row[3], int(row[4]), row[5]) == (variant, seed, arm)]
        done = [row for row in mine if row[1:3] == ("FINISHED", "active")]
        assert len(done) == 1 and not [row for row in mine if row[1] == "RUNNING"], (arm, variant, seed, [row[1] for row in mine])
        assert done[0][6:] == (HOST[MACHINE_OF[(block, variant, seed)]], "loss", "none", "0"), (arm, variant, seed, done[0][6:])
        assert mirrors.count(done[0][0]) == 1, (arm, variant, seed, "mirror")


def show(name: str, v: report_common.Verdict, unit: str, note: str = "") -> str:
    print(f"  {name}: {v.mean:{unit}} [{v.low:{unit}}, {v.high:{unit}}], by seed " + ", ".join(f"{s:{unit}}" for s in v.seeds) + f" -> {v.call}{note}")
    return v.call


def relative(name: str, mine: Values, theirs: Values, note: str = "") -> str:
    """E104's, E109's and E116's arithmetic: the fold differences relative to the second, SESOI 1%."""
    return show(name, report_common.verdict([(a - b) / b for a, b in zip(mine, theirs)], sesoi=SESOI), "+.2%", note)


def absolute(name: str, mine: Values, theirs: Values) -> str:
    """The project's rule on the fold differences, with a margin of 1% of the second's mean (D3)."""
    return show(f"{name}: {np.concatenate(mine).mean():.4f} against {np.concatenate(theirs).mean():.4f}",
                report_common.verdict([a - b for a, b in zip(mine, theirs)], 0.01 * float(np.concatenate(theirs).mean())), "+.4f")


def variant_block(block: str, variant: str, frames: dict[Cell, pd.DataFrame]) -> str:
    seeds = [seed for b, v, seed in UNITS if (b, v) == (block, variant)]
    first, second = run.ARMS[block]
    arms = {arm: [frames[(block, variant, seed, arm)] for seed in seeds] for arm in (first, second)}

    def col(arm: str, key: str) -> Values:
        return [frame[key].to_numpy(dtype=float) for frame in arms[arm]]

    print(f"\n{variant} (seeds {seeds}, {5 * len(seeds)} fold pairs; H: loss checkpoint, no calibration, induced cells; "
          f"the recorded study read {recorded_readout(variant)})")
    masked = float(np.mean([np.mean((b - s) / s) for b, s in zip(col(second, "impute/masked/impute_score"), col(first, "impute/masked/impute_score"))]))
    primary = relative(f"PRIMARY {second} − {first} impute_score at H", col(second, "impute/induced/impute_score"),
                       col(first, "impute/induced/impute_score"), f"; masked {masked:+.2%}")
    print("  beside, no call:")
    for label, family in BESIDE.items():
        note = " (the recorded study's readout)" if label == recorded_readout(variant) else ""
        relative(f"{second} − {first} impute_score at {label}{note}", col(second, f"impute/induced/{family}/impute_score"),
                 col(first, f"impute/induced/{family}/impute_score"))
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
    if run.SMOKE:
        sys.exit("the smoke has no recorded twin")
    passed: dict[str, list[bool]] = {}
    failing: list[str] = []
    recorded = 0
    for block, variant, seed in UNITS:
        for arm in run.ARMS[block]:
            cell = Path(run.RECORDED_ARM[arm]) / f"{variant}_s{seed}"  # large_batch.py's layout; medusa1's copies under medusa/
            old_tables = [t for root in (RECORDED[block], RECORDED[block] / "medusa") for t in (root / cell).rglob("raw_fold_metrics.csv")]
            recorded += len(old_tables) == 1
            new = new_runs(arm, variant, seed)
            if len(new) != 1:
                continue
            assert len(old_tables) == 1, f"{len(old_tables)} recorded runs for {arm} {variant} seed {seed}"
            now, old = table(new[0]), pd.read_csv(old_tables[0]).sort_values("fold").reset_index(drop=True)
            calibrated = "impute/induced/uncalibrated/impute_score" in old  # the recorded headline is KC there and its K is beside
            assert calibrated == (recorded_readout(variant) == "KC"), (arm, variant, seed)
            old_k = "impute/induced/uncalibrated" if calibrated else "impute/induced"
            pairs = {"loss epoch": [("decode/loss_checkpoint_epoch", "decode/loss_checkpoint_epoch")],
                     "induced epoch": [("decode/induced_checkpoint_epoch", "decode/induced_checkpoint_epoch")],
                     "K beside": [(f"impute/induced/induced_checkpoint/{m}", f"{old_k}/{m}") for m in FAMILIES],
                     "K beside, masked cells": [(f"impute/masked/induced_checkpoint/{m}", f"impute/masked/{m}") for m in FAMILIES],
                     "baselines": [(c, c) for c in old.columns if "/baseline/" in c]}
            if calibrated:
                pairs["KC beside"] = [(f"impute/induced/induced_checkpoint_calibrated/{m}", f"impute/induced/{m}") for m in FAMILIES]
            results = {}
            for check, columns in pairs.items():
                results[check] = all(a in now and np.array_equal(now[a].to_numpy(), old[b].to_numpy()) for a, b in columns)
                results[check + " (within 1e-9)"] = all(
                    a in now and np.allclose(now[a].to_numpy(dtype=float), old[b].to_numpy(dtype=float), rtol=0, atol=1e-9) for a, b in columns)
            old_configuration = old_tables[0].parents[1] / "hyperparameters.json"  # absent from medusa1's copies on gorgona8
            if old_configuration.exists():
                was, mine = json.loads(old_configuration.read_text()), json.loads((new[0] / "hyperparameters.json").read_text())
                results["configuration but for the checkpoint and calibration"] = all(
                    mine[key] == value for key, value in was.items() if key not in run.READOUT)
            for check, same in results.items():
                passed.setdefault(check, []).append(same)
                if not same and "within" not in check:
                    failing.append(f"{arm} {variant} s{seed}: {check}")
    total = len(UNITS) * 2
    print(f"gate against {', '.join(str(p) for p in RECORDED.values())}: one recorded fold table for {recorded} of {total} cells; "
          f"{len(passed.get('loss epoch', []))} finished cells of {total}")
    for check, cells in passed.items():
        print(f"  {check}: equal on {sum(cells)} of {len(cells)}")
    for line in sorted(failing):
        print("  differs:", line)


RULES = ("block P and block E: holds if the second arm is better on 3 or more of the 4 variants and worse on none; does not "
         "hold if better on 1 or fewer, or worse on any; partial otherwise (E104's and E116's rule, \"replicated\" read \"holds\"). "
         "Block Q: supported if better, not supported otherwise (E109's rule). The blocks are never pooled.")


def main(read: bool, partial: bool = False, store: bool = True) -> None:
    frames = checks(runs(partial and not read), store=store)
    if not read:
        return
    if run.SMOKE:
        sys.exit("the smoke's scores are never read")
    if run.MACHINE == "gorgona8" and not partial:
        # medusa1's 38 cells are checked against their records only there: its chain's last --checks must have passed on all of them
        proof = run.STATE / "medusa1" / "checks.out"
        mine = len(run.UNITS["medusa1"]) * 2
        if not (proof.exists() and proof.read_text().startswith(f"checks passed: {mine} of {len(UNITS) * 2} cells")):
            sys.exit(f"{proof}: medusa1's --checks did not pass on its {mine} cells (copy its checks.out there); no read")
    for block in ("P", "E", "Q"):
        first, second = run.ARMS[block]
        print(f"\n## Block {block} ({STUDIES[block]}): {second} − {first} on impute/induced/impute_score at H, relative to {first} "
              f"({report_common.RULE}, SESOI {SESOI})")
        calls = [variant_block(block, variant, frames) for variant in run.VARIANTS[block]]
        print(f"\nPRIMARY (E229 block {block}, {second} − {first} at H): {report_common.tally(calls)} of {len(calls)} -> {reading(block, calls)}")
    print(f"\n  ({RULES})")


def _synthetic(state: Path, factor: dict[str, float]) -> None:
    """Every cell's run in a scratch state, the second arm's H scores ``factor[block]`` times the first's; numbers made up."""
    rng = np.random.default_rng(0)
    for block, variant, seed in UNITS:
        base = 0.5 + 0.01 * np.arange(5) + rng.normal(0, 0.01, 5)
        for k, arm in enumerate(run.ARMS[block]):
            directory = state / ("results" if MACHINE_OF[(block, variant, seed)] == run.MACHINE else "medusa1/results") / \
                f"{variant}_s{seed}_{arm}" / variant / "20261212_000000"
            (directory / "metrics").mkdir(parents=True)
            (directory / "metrics" / "cv_summary.json").write_text("{}")
            (directory / "hyperparameters.json").write_text(json.dumps(
                {"DECODE_CHECKPOINT": "loss", "DECODE_CALIBRATION": "none", "DECODE_PATIENCE": 0, **run.NEW_KEYS}))
            score = base * (factor[block] if k else 1.0) * (1 + rng.normal(0, 0.002, 5))
            frame = pd.DataFrame({"fold": np.arange(1, 6), **{c: base for c in USED}, "impute/induced/impute_score": score,
                                  "impute/induced/baseline/mean_mode/impute_score": base + 0.1})
            frame.to_csv(directory / "metrics" / "raw_fold_metrics.csv", index=False)


def selftest() -> None:
    b, n, w = "better", "none", "worse"
    assert [reading("P", c) for c in ([b, b, b, n], [b, b, n, n], [b, n, n, n], [b, b, b, w], [b, b, b, b], [b, b, "equivalent", n])] == [
        "holds", "partial", "does not hold", "does not hold", "holds", "partial"]
    assert [reading("Q", [c]) for c in (b, n, w, "equivalent")] == ["supported", "not supported", "not supported", "not supported"]
    assert [recorded_readout(v) for v in ("letter_20nan", "letter_40nan", "pendigits_60nan")] == ["K", "KC", "KC"]
    assert len(UNITS) * 2 == (4 if run.SMOKE else 54)
    # the direction: a second arm 5% lower is "better"
    assert report_common.verdict([np.full(5, -0.05) + np.linspace(-1e-3, 1e-3, 5)] * 3, sesoi=SESOI).call == "better"
    kept = (run.STATE, run.check_configuration, run.pair_check, run.recorded_runs)
    tied: list[tuple[object, ...]] = []
    try:
        with tempfile.TemporaryDirectory() as directory:
            run.STATE = Path(directory) / "empty"
            try:
                runs(partial=False)
            except SystemExit as raised:
                assert "0 finished runs" in str(raised.code), raised.code
            else:
                raise AssertionError("--checks read an empty study")
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                main(read=False, partial=True, store=False)
            assert f"0 of {len(UNITS) * 2} cells" in printed.getvalue(), printed.getvalue()
            if run.SMOKE:
                print("selftest passed (smoke): the rules, the recorded readout, an empty state refused by --checks and read as 0 of 4 under --partial")
                return
            # the read end to end on made-up scores: the configuration checks replaced by recorders (the runner's selftest checks them)
            run.check_configuration = lambda *a: tied.append(("recorded", *a[1:]))
            run.pair_check = lambda *a: tied.append(("pair", *a[:2]))
            run.recorded_runs = lambda *a: [Path("recorded")] if MACHINE_OF[a[0], a[2], a[3]] == run.MACHINE else []
            for name, factor, calls in (("all better", {"P": 0.95, "E": 0.95, "Q": 0.95}, ["holds", "holds", "supported"]),
                                        ("all worse", {"P": 1.05, "E": 1.0, "Q": 1.05}, ["does not hold", "does not hold", "not supported"])):
                run.STATE = Path(directory) / name
                _synthetic(run.STATE, factor)
                if run.MACHINE == "gorgona8":  # the read refuses until medusa1's own --checks passed on its 38 cells
                    before = len(tied)
                    try:
                        with contextlib.redirect_stdout(io.StringIO()):
                            main(read=True, store=False)
                    except SystemExit as refused:
                        assert "medusa1's --checks did not pass" in str(refused), refused
                    else:
                        raise AssertionError("the read ran without medusa1's checks.out")
                    del tied[before:]  # the refused read's checks are not counted
                    (run.STATE / "medusa1" / "checks.out").write_text(f"checks passed: {len(run.UNITS['medusa1']) * 2} of {len(UNITS) * 2} cells, ...\n")
                with contextlib.redirect_stdout(io.StringIO()) as printed:
                    main(read=True, store=False)
                found = re.findall(r"^PRIMARY \(E229 block (\w)[^\n]*-> ([\w ]+)$", printed.getvalue(), re.M)
                assert found == list(zip("PEQ", calls)), (name, found)
                assert "checks passed: 54 of 54 cells" in printed.getvalue() and "baselines equal within the pair on 27 of 27" in printed.getvalue()
    finally:
        run.STATE, run.check_configuration, run.pair_check, run.recorded_runs = kept
    mine = len(run.UNITS[run.MACHINE])
    assert sum(t[0] == "recorded" for t in tied) == 2 * 2 * mine and sum(t[0] == "pair" for t in tied) == 2 * (27 - mine), len(tied)
    # the gate's assumptions on the records here, from their header lines only (no value is read)
    headers = 0
    # medusa1 holds only its own records (38 cells); gorgona8 its own and copies of medusa1's (54)
    for block, variant, seed in ([] if run.SMOKE else UNITS if run.MACHINE == "gorgona8" else run.UNITS[run.MACHINE]):
        for arm in run.ARMS[block]:
            cell = Path(run.RECORDED_ARM[arm]) / f"{variant}_s{seed}"
            old = [t for root in (RECORDED[block], RECORDED[block] / "medusa") for t in (root / cell).rglob("raw_fold_metrics.csv")]
            assert len(old) == 1, (arm, variant, seed, len(old))
            columns = set(pd.read_csv(old[0], nrows=0).columns)
            k = "impute/induced/uncalibrated" if recorded_readout(variant) == "KC" else "impute/induced"
            assert ("impute/induced/uncalibrated/impute_score" in columns) == (recorded_readout(variant) == "KC"), (arm, variant, seed)
            assert {"decode/loss_checkpoint_epoch", "decode/induced_checkpoint_epoch", *(f"{k}/{m}" for m in FAMILIES),
                    *(f"impute/masked/{m}" for m in FAMILIES)} <= columns, (arm, variant, seed)
            headers += 1
    loaded = {m for m in sys.modules if m == "scripts" or m.startswith("scripts.")}
    assert loaded == LOADED, sorted(loaded ^ LOADED)
    print(f"selftest passed: the rules (blocks P and E over four variants, Q over one); the recorded readout K at 20nan, KC above; "
          f"an empty state refused by --checks and the read, 0 of 54 under --partial; on made-up scores in a scratch state "
          f"(this machine's {mine} units under results, the others' under medusa1/results) the read gives holds/holds/supported "
          f"when every second arm is 5% lower and does not hold/does not hold/not supported when P and Q are 5% higher and E equal; "
          f"each cell tied to its record here and each pair checked by pair_check elsewhere; {headers} recorded fold tables here, one a cell, "
          f"their headers holding the gate's columns and the uncalibrated family exactly at 40 and 60nan; the scripts modules loaded: "
          f"{', '.join(sorted(LOADED))}")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv in (["--checks"], ["--checks", "--partial"]):
        main(read=False, partial=argv == ["--checks", "--partial"])
    elif argv == ["--gate"]:
        gate()
    elif argv == ["--selftest"]:
        selftest()
    elif not argv:
        main(read=True)
    else:
        sys.exit(__doc__)

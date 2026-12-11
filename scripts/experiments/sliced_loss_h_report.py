"""E223's checks, gate and one read (docs/tickets/imputation-protocol/110-sliced-loss-h.md; plan
2026-12-09-h-replication, step 2, the sliced loss term): E184's sliced Wasserstein decode-loss term at H, ``LH`` against
``CTRL`` (today's default at H), both trained fresh on medusa1, on E184's 18 MCAR variants and E185's 8, seeds
101/202/303: 78 units, 156 cells.

    uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --checks [--partial]  # no score
    uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --gate                # no score
    uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --selftest            # fabricated data only
    uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py                       # the read, gorgona8

Cells are read from ``<state>/results`` on medusa1 and from the copy under ``<state>/medusa1/results`` on gorgona8.
``--checks``: every cell of both arms (``--partial``: every finished one) one finished run, five folds, five fold
ledgers, loss checkpoint, no calibration, ``DECODE_PATIENCE`` 0 and its arm's ``DECODE_SW_WEIGHT``; a unit's two configurations equal but for
``DECODE_SW_WEIGHT``; every column the read uses with no null, the H, K and KC keys as ``report_common.readout_key``
resolves them, no ``uncalibrated`` family; a unit's two arms with equal cell counts per fold. Where the recorded runs
are on this disk (gorgona8): each configuration against its E184/E185 run's (``sliced_loss_h_run.check_configuration``:
CTRL against K and E174's H, LH against L) and the cell counts per fold equal to the L run's, on whose folds E182's
baseline files were fitted; E182's 312 files present. On gorgona8, which leads the store: each cell's one ``FINISHED``
source parent under the tag and its arm with host ``medusa``, none ``RUNNING``, tags ``loss``, ``none`` and patience 0,
its mirror, and E184's term check (``decode/train_sliced`` above 0 on each of LH's diagnostic children, never logged
on CTRL's; a parent a killed cell left ``RUNNING`` is ignored only when the committed ticket names it, ``KILLED <run
id>``); anywhere else (medusa1, or gorgona8 following) the store is not checked. ``--gate`` prints counts of
units, never a value: on one machine, CTRL against LH (every baseline column per fold; on gorgona8 the store's
pretraining loss series, ``cv/pretrain/<train|val>_loss/<stat>``, since the term acts in decoding only), and, beside
and never in the leave-out, hgb's score against the recorded L run's (another machine, E86). E219's second-readout gate
against the recorded runs is dropped: no cell here is a second readout. The read refuses a failed check or a partial
set, scores both arms' test-fold ledgers by E182's code (``sliced_run.run``, group ``reference``) into
``STATE/csv/<arm>/``, and prints E184's per-variant lines, then the two calls (E184's rule on its 18 variants, E185's on
its 8), the calls again without the variants whose same-machine gate differs (if any), and without ``biodeg``'s three.
Run from the checkout root.
"""

from __future__ import annotations

import contextlib
import io
import json
import re
import shutil
import socket
import sqlite3
import sys
import tempfile
from collections.abc import Collection, Mapping
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from numpy.typing import NDArray

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

# first: it sets QUEUE_STATE before E219's runner (imported by E219's report) reads it
from scripts.experiments import sliced_loss_h_run as run  # noqa: E402
from scripts.experiments import h_sentinel_report as hsr  # noqa: E402
from scripts.experiments import report_common as common  # noqa: E402

TICKET = "docs/tickets/imputation-protocol/110-sliced-loss-h.md"
hsr.TICKET = TICKET  # its LOST lines, if any, are this ticket's; a lost unit drops both arms
P = hsr.P
HGB = f"{P}/baseline/hgb/impute_score"
PRETRAIN = [f"cv/pretrain/{kind}_loss/{stat}" for kind in ("train", "val") for stat in ("mean", "ci95_lower", "ci95_upper")]
BASELINES = Path("/scratch/diogoneiss/trident-2026-11-18-sliced")  # E182's state: its refitted baselines' files (gorgona8)
GROUPS = ("linear", "adr0007", "lgbm", "missforest")  # E182's groups but ``reference``, which each arm scores itself
STRONG = ("missforest", "condexp", "softimpute", "ice")  # sliced_run.STRONG
SCORES = ("sw_score", "dist_score", "impute_score")  # sliced_run.SCORES, the first the primary
SESOI, CONTROL, GATE = 0.01, 0.10, 0.005  # sliced_run's margin, shuffled-control floor and refit gate
ARMS = run.ARMS  # ("CTRL", "LH")
# E184's and E185's published L − K calls on sw_score at the default output (tickets 73 and 74); the rest no difference
AT_K = {"better": ("vehicle_40nan", "biodeg_40nan", "credit-g_20nan", "spambase_20nan", "pendigits_40nan", "pendigits_60nan", "electricity_20nan"),
        "worse": ("biodeg_20nan", "kr-vs-kp_80nan", "pendigits_20nan", "letter_20nan")}

Frames = dict[tuple[str, str, int], pd.DataFrame]  # (arm, variant, seed)


def at_k(variant: str) -> str:
    return next((call for call, named in AT_K.items() if variant in named), "none")


def rule_e184(better: int, worse: int, counted: int) -> str:
    """E184's rule (ticket 73): supported if better on half or more and worse on at most 2; refuted if better on a sixth or fewer."""
    if not counted:
        return "no read (the control passes on no variant)"
    return "supported" if 2 * better >= counted and worse <= 2 else "refuted" if 6 * better <= counted else "mixed"


def rule_e185(better: int, worse: int, counted: int) -> str:
    """E185's rule (ticket 74): E184's with its worse allowance scaled from 2 of 18 to 1 of 8."""
    if not counted:
        return "no read (the control passes on no variant)"
    return "supported" if 2 * better >= counted and worse <= 1 else "refuted" if 6 * better <= counted else "mixed"


BLOCKS = (("E184's 18 variants", run.E184_VARIANTS, rule_e184), ("E185's 8 variants", run.E185_VARIANTS, rule_e185))
# ADR 0026 decision 3 (2026-11-30, after E184's grid): biodeg is a confirmation table, so a flag question cites E184's block without it
CONFIRMATION = frozenset(v for v in run.E184_VARIANTS if v.startswith("biodeg_"))


fold_table = hsr.fold_table


def leader() -> bool:
    """gorgona8 while it leads the store (``sync/role.json``, ADR 0033): it holds the recorded runs and medusa1's copy,
    and only the leader's ``mlflow.db`` is current."""
    role = ROOT / "sync" / "role.json"
    return socket.gethostname() == "gorgona8" and role.exists() and json.loads(role.read_text()).get("role") == "leader"


# A parent a killed cell left RUNNING (no process will ever finish it; the store is never hand-written): ignored only
# when a dated amendment of the committed ticket names its run id at column 0, after no trainer holds it. Its cell
# still needs exactly one FINISHED parent, the rerun's.
KILLED_LINE = re.compile(r"^KILLED ([0-9a-f]{32})$", re.M)


def killed(text: str) -> set[str]:
    return set(KILLED_LINE.findall(text))


def _store() -> sqlite3.Connection:
    return sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)


def cells(partial: bool) -> tuple[Frames, int]:
    """Each cell's fold table from its one finished run, its configuration checked first. Returns the frames and how
    many cells were checked against their recorded runs."""
    found: Frames = {}
    recorded = 0
    here = run.recorded_here()
    configs: dict[tuple[str, str, int], dict[str, object]] = {}
    lost = hsr.lost(hsr.committed_ticket())
    for variant, seed in run.UNITS:
        if (variant, seed) in lost:
            continue
        for arm in ARMS:
            runs = run.finished(arm, variant, seed)
            if partial and not runs:
                continue
            if len(runs) != 1:
                sys.exit(f"{arm} {variant} seed {seed}: {len(runs)} finished runs; only --partial reads an incomplete study")
            config = json.loads((runs[0] / "hyperparameters.json").read_text())
            assert (config["DECODE_CHECKPOINT"], config["DECODE_CALIBRATION"], config["DECODE_PATIENCE"], config["DECODE_SW_WEIGHT"]) == (
                "loss", "none", 0, run.WEIGHTS[arm]), (arm, variant, seed)
            if here:
                run.check_configuration(config, arm, variant, seed)
                recorded += 1
            assert all((runs[0] / "imputation" / f"imputation_fold_{k}_cells.csv").exists() for k in range(1, 6)), (arm, variant, seed)  # the read scores them
            configs[(arm, variant, seed)] = config
            found[(arm, variant, seed)] = fold_table(runs[0])
        if all((arm, variant, seed) in configs for arm in ARMS):
            ctrl, lh = (configs[(arm, variant, seed)] for arm in ARMS)
            assert {k for k in ctrl.keys() | lh.keys() if ctrl.get(k) != lh.get(k)} == {"DECODE_SW_WEIGHT"}, (variant, seed)
    return found, recorded


def metrics_of(frame: pd.DataFrame) -> tuple[str, ...]:
    """The metrics a cell logs: no numerical one on a table with no numerical column (``kr-vs-kp``)."""
    found = tuple(m for m in hsr.METRICS if f"{P}/{m}" in frame)
    assert "impute_score" in found
    return found


def checks(partial: bool = False, store: bool = True) -> Frames:
    """No score."""
    found, recorded = cells(partial)
    for (arm, variant, seed), frame in found.items():
        metrics = metrics_of(frame)
        columns = [*hsr.needed(metrics), HGB]
        missing = [column for column in columns if column not in frame.columns]
        assert not missing, (arm, variant, seed, missing)
        assert not frame[columns].isna().any().any(), (arm, variant, seed)
        assert "decode/epochs_trained" not in frame and f"{P}/uncalibrated/impute_score" not in frame, (arm, variant, seed)
        for c in hsr.CELLS:
            assert all(frame[f"{P}/{family}/{c}"].equals(frame[f"{P}/{c}"]) for family in hsr.BESIDE.values()), (arm, variant, seed, c)
        keys = {readout: common.readout_key(frame.columns, "loss", readout, "induced", "impute_score") for readout in ("H", "K", "KC")}
        assert keys == {"H": f"{P}/impute_score", "K": f"{P}/{hsr.BESIDE['K']}/impute_score", "KC": f"{P}/{hsr.BESIDE['KC']}/impute_score"}, (arm, variant, seed)
        other = found.get(("LH" if arm == "CTRL" else "CTRL", variant, seed))
        if other is not None:  # a unit's two arms: one mask, one fold split
            assert metrics_of(other) == metrics and all(np.array_equal(frame[f"{P}/{c}"], other[f"{P}/{c}"]) for c in hsr.CELLS), (variant, seed)
        if run.recorded_here():  # the L run's folds, on which E182's baseline files were fitted
            old = fold_table(run.recorded_run(variant, seed, "L"))
            assert hsr.metrics_of(old) == metrics and all(np.array_equal(frame[f"{P}/{c}"], old[f"{P}/{c}"]) for c in hsr.CELLS), (arm, variant, seed)
        seconds = frame["finetune_seconds"]
        print(f"  {arm} {variant} s{seed}: finetune_seconds per fold {seconds.min():.0f} to {seconds.max():.0f}")
    if run.recorded_here():
        absent = [g for v, s in run.UNITS for g in GROUPS if not (BASELINES / "csv" / f"{v}_s{s}__{g}.csv").exists()]
        assert not absent, f"{len(absent)} of E182's baseline files missing"
    where = "not checked here (only gorgona8 leading the store checks it; sync/role.json)"
    if store and leader():
        store_checks(found)
        where = f"one FINISHED parent per cell and arm with host {run.HOST}, none RUNNING but a KILLED line's, tags loss, none and 0, its mirror; term logged on LH, never on CTRL"
    units = {(v, s) for _, v, s in found}
    both = sum(all((a, v, s) in found for a in ARMS) for v, s in units)
    print(f"checks passed: {len(found)} of {2 * len(run.UNITS)} cells ({', '.join(f'{a} {sum(k[0] == a for k in found)}' for a in ARMS)}; "
          f"{both} units with both arms); one finished run each, five folds and five fold ledgers, loss checkpoint, no calibration, DECODE_PATIENCE 0, "
          f"the arm's DECODE_SW_WEIGHT, a unit's two configurations equal but for it; every column with no null; H, K and KC keys; "
          f"equal cell counts across a unit's arms; {recorded} cells against their recorded runs' configuration and cell counts"
          + (f", E182's {len(run.UNITS) * len(GROUPS)} baseline files present" if run.recorded_here() else " (no recorded run on this disk)")
          + f"; store: {where}")
    return found


def term_logged(store: sqlite3.Connection, uid: str) -> list[float]:
    """E184's term check: the largest ``decode/train_sliced`` of each diagnostic child of the parent (nan: never logged)."""
    rows = store.execute(
        "select t.run_uuid, max(m.value) from tags t left join metrics m on m.run_uuid = t.run_uuid and m.key = 'decode/train_sliced'"
        " where t.key = 'mlflow.parentRunId' and t.value = ? group by t.run_uuid", (uid,)).fetchall()
    return [float("nan") if value is None else float(value) for _, value in rows]


def parents(store: sqlite3.Connection) -> list[tuple[str, ...]]:
    """Every source parent under this study's tag: uuid, status, stage, arm, dataset, seed, host, checkpoint, calibration, patience."""
    return [tuple(str(x) for x in row) for row in store.execute(
        """select r.run_uuid, r.status, r.lifecycle_stage, coalesce(a.value, ''), d.value, s.value, coalesce(h.value, ''),
                  coalesce(c.value, ''), coalesce(k.value, ''), coalesce(q.value, '')
           from runs r
           join tags x on x.run_uuid = r.run_uuid and x.key = 'experiment' and x.value = ?
           join tags d on d.run_uuid = r.run_uuid and d.key = 'dataset'
           join tags s on s.run_uuid = r.run_uuid and s.key = 'seed'
           join tags p on p.run_uuid = r.run_uuid and p.key = 'run_role' and p.value = 'parent'
           join tags m on m.run_uuid = r.run_uuid and m.key = 'is_mirror' and m.value = 'false'
           left join tags a on a.run_uuid = r.run_uuid and a.key = 'arm'
           left join tags h on h.run_uuid = r.run_uuid and h.key = 'host'
           left join tags c on c.run_uuid = r.run_uuid and c.key = 'decode_checkpoint'
           left join tags k on k.run_uuid = r.run_uuid and k.key = 'decode_calibration'
           left join tags q on q.run_uuid = r.run_uuid and q.key = 'decode_patience'""", (run.EXPERIMENT,))]


def finished_parent(rows: list[tuple[str, ...]], arm: str, variant: str, seed: int, dead: Collection[str] = ()) -> str:
    """The cell's one FINISHED parent; a RUNNING one refuses unless ``dead`` (``killed``) names it."""
    mine = [row for row in rows if row[3:6] == (arm, variant, str(seed))]
    done = [row for row in mine if row[1:3] == ("FINISHED", "active")]
    assert len(done) == 1 and not [row for row in mine if row[1] == "RUNNING" and row[0] not in dead], (arm, variant, seed, [row[1] for row in mine])
    assert done[0][6:] == (run.HOST, "loss", "none", "0"), (arm, variant, seed, done[0][6:])
    return done[0][0]


def store_checks(found: Frames) -> None:
    """The leader's store, for the found cells only: medusa1 may still be training under the same tag."""
    db = _store()
    rows = parents(db)
    dead = killed(hsr.committed_ticket())
    mirrors = [value for (value,) in db.execute("select value from tags where key = 'source_run_id'")]
    for arm, variant, seed in found:
        uid = finished_parent(rows, arm, variant, seed, dead)
        assert mirrors.count(uid) == 1, (arm, variant, seed, "mirror")
        logged = term_logged(db, uid)
        assert logged and (all(value > 0 for value in logged) if arm == "LH" else all(np.isnan(logged))), (arm, variant, seed, "decode/train_sliced")


def series(store: sqlite3.Connection, uid: str, key: str) -> list[float]:
    return [float(v) for (v,) in store.execute("select value from metrics where run_uuid = ? and key = ? order by step, timestamp", (uid, key))]


def gate(store: bool = True) -> set[str]:
    """No score: counts of units. Returns the variants with a unit that differs on a same-machine check."""
    found, _ = cells(partial=True)
    db = _store() if store and leader() else None
    rows = parents(db) if db is not None else []
    dead = killed(hsr.committed_ticket())
    results: dict[str, list[bool]] = {}
    beside: list[bool] = []
    failing: set[str] = set()
    units = [(v, s) for v, s in run.UNITS if all((a, v, s) in found for a in ARMS)]
    for variant, seed in units:
        ctrl, lh = (found[(arm, variant, seed)] for arm in ARMS)
        columns = [c for c in ctrl.columns if "/baseline/" in c]
        same = {"baselines, CTRL against LH": bool(columns) and all(c in lh and np.array_equal(ctrl[c].to_numpy(), lh[c].to_numpy()) for c in columns)}
        if db is not None:
            a, b = (finished_parent(rows, arm, variant, seed, dead) for arm in ARMS)
            same["pretraining loss series, CTRL against LH"] = all(series(db, a, k) == series(db, b, k) and series(db, a, k) for k in PRETRAIN)
        for name, ok in same.items():
            results.setdefault(name, []).append(ok)
            if not ok:
                failing.add(variant)
                print(f"  differs: {variant} s{seed}: {name}")
        if run.recorded_here():
            old = fold_table(run.recorded_run(variant, seed, "L"))
            beside.append(all(np.array_equal(f[HGB].to_numpy(), old[HGB].to_numpy()) for f in (ctrl, lh)))
    print(f"gate, one machine (medusa1), {len(units)} units with both arms of {len(run.UNITS)}:")
    for name, outcomes in results.items():
        print(f"  {name}: equal on {sum(outcomes)} of {len(outcomes)}")
    if beside:
        print(f"  beside, never in the leave-out (another machine, E86): hgb's score per fold equal to the recorded L run's on {sum(beside)} of {len(beside)}")
    print(f"gate: variants with a unit that differs on a same-machine check: {sorted(failing) or 'none'}")
    return failing


def score(arm: str, variant: str, seed: int) -> pd.DataFrame:
    """The arm's test-fold ledger scored as E184 scored its arms: E182's ``reference`` group."""
    from scripts.experiments import sliced_run as e182

    assert e182.STATE == BASELINES and e182.STRONG == STRONG and e182.SCORES == SCORES and (e182.SESOI, e182.CONTROL, e182.GATE) == (SESOI, CONTROL, GATE)
    home = run.STATE / "csv" / arm
    path = home / "csv" / f"{variant}_s{seed}__reference.csv"
    if not path.exists():
        directory = run.one_run(run.cell_dir(arm, variant, seed) / variant)
        e182.STATE, e182._run_dir = home, lambda variant, seed: directory  # noqa: ARG005
        try:
            e182.run(variant, seed, "reference")
        finally:
            e182.STATE = BASELINES
    return pd.read_csv(path)


def per_seed(frame: pd.DataFrame, method: str, column: str) -> list[NDArray[np.float64]]:
    rows = frame[frame["method"] == method].sort_values(["seed", "fold"])
    return [rows.loc[rows["seed"] == s, column].to_numpy(dtype=float) for s in run.SEEDS]


def level(frame: pd.DataFrame, method: str, column: str) -> float:
    return float(np.concatenate(per_seed(frame, method, column)).mean())


def study(mine: Mapping[str, pd.DataFrame], theirs: pd.DataFrame, epochs: Mapping[str, Mapping[str, float]],
          leave_out: frozenset[str] = frozenset()) -> dict[str, str]:
    """E184's per-variant lines and the two calls; ``mine`` holds each arm's scored ledgers, ``theirs`` E182's baselines.
    Returns the calls by block name."""
    for arm, frame in mine.items():
        assert float(frame.loc[frame["method"] == "trident", "gate"].max()) < 1e-9, f"{arm}: a ledger does not reproduce its run's impute_score"
    calls: dict[str, dict[str, str]] = {}
    for variant in run.VARIANTS:
        ours = {arm: frame[frame["variant"] == variant] for arm, frame in mine.items()}
        part = theirs[theirs["variant"] == variant]
        seen = level(ours["CTRL"], "shuffled", "sw_score") >= CONTROL
        call = calls.setdefault(variant, {"control": "seen" if seen else "blind"})
        print(f"- `{variant}` ({call['control']}): mean kept epoch " + ", ".join(f"{a} {epochs[variant][a]:.0f}" for a in ARMS)
              + f"; at K (E184/E185's L − K on sw_score): {at_k(variant)}")
        for name in SCORES:
            v = common.verdict([o - k for o, k in zip(per_seed(ours["LH"], "trident", name), per_seed(ours["CTRL"], "trident", name))],
                               sesoi=SESOI * level(ours["CTRL"], "trident", name))
            call[name] = v.call
            print(f"  - LH − CTRL on {name} {v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}] {v.call} "
                  f"(CTRL {level(ours['CTRL'], 'trident', name):.4f}, LH {level(ours['LH'], 'trident', name):.4f})")
        failed = [m for m in STRONG if float(part.loc[part["method"] == m, "gate"].max()) > GATE]
        for name in ("sw_score", "impute_score"):
            best = min((m for m in STRONG if m not in failed), key=lambda m: level(part, m, name))
            for arm in ARMS:
                v = common.verdict([o - b for o, b in zip(per_seed(ours[arm], "trident", name), per_seed(part, best, name))],
                                   sesoi=SESOI * level(part, best, name))
                call[f"{arm}/strong/{name}"] = v.call
                print(f"  - {arm} − strong ({best}) on {name} {v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}] {v.call}")
    found: dict[str, str] = {}
    for label, variants, rule in BLOCKS:
        named = [v for v in variants if v not in leave_out]
        counted = [v for v in named if calls[v]["control"] == "seen"]
        better = [v for v in counted if calls[v]["sw_score"] == "better"]
        worse = [v for v in counted if calls[v]["sw_score"] == "worse"]
        found[label] = rule(len(better), len(worse), len(counted))
        print(f"\nPrimary, {label}{' less ' + str(sorted(leave_out & set(variants))) if leave_out & set(variants) else ''}, LH − CTRL on sw_score "
              f"over the {len(counted)} variants the control passes: better on {len(better)}, worse on {len(worse)} {worse} -> {found[label]}")
        for name in SCORES[1:]:
            print(f"Secondary, {label}, LH − CTRL on {name}, all variants: {common.tally(calls[v][name] for v in named)}")
        moved = [f"{v} (K {at_k(v)}, H {calls[v]['sw_score']})" for v in counted if calls[v]["sw_score"] != at_k(v)]
        print(f"Beside, {label}: the call on sw_score at H is E184/E185's at K on {len(counted) - len(moved)} of {len(counted)}; differs on {moved}")
    if not leave_out:
        for name in ("sw_score", "impute_score"):
            print(f"Secondary, against the best strong baseline (E182's, fitted on gorgona8) on {name}, all 26: "
                  + "; ".join(f"{arm} {common.tally(calls[v][f'{arm}/strong/{name}'] for v in run.VARIANTS)}" for arm in ARMS))
        pooled = [calls[v]["sw_score"] for v in run.VARIANTS if calls[v]["control"] == "seen"]
        print(f"Beside, no rule: the {len(pooled)} variants of both blocks the control passes, LH − CTRL on sw_score: {common.tally(pooled)}")
    return found


def read() -> None:
    if not leader():
        sys.exit("the read runs on gorgona8 while it leads the store (sync/role.json): it holds medusa1's copy, the recorded runs "
                 "and E182's baseline files; if gorgona8 follows, the read waits and a dated amendment says so")
    found = checks(partial=False)
    if len(found) != 2 * len(run.UNITS):
        sys.exit(f"the read refuses: {len(found)} of {2 * len(run.UNITS)} cells")
    print()
    failing = gate()
    mine = {arm: pd.concat([score(arm, v, s) for v, s in run.UNITS], ignore_index=True) for arm in ARMS}
    theirs = pd.concat([pd.read_csv(BASELINES / "csv" / f"{v}_s{s}__{g}.csv") for v, s in run.UNITS for g in GROUPS], ignore_index=True)
    epochs = {v: {arm: float(np.mean([found[(arm, v, s)][hsr.EPOCHS["loss"]].mean() for s in run.SEEDS])) for arm in ARMS} for v in run.VARIANTS}
    print(f"\n# E223 read, {pd.Timestamp.now(tz='America/Sao_Paulo'):%Y-%m-%d %H:%M} GMT-3")
    study(mine, theirs, epochs)
    if failing:
        print("\nThe same-machine gate differs on a unit of the variants below; the calls without them (the first calls above stand):")
        study(mine, theirs, epochs, frozenset(failing))
    # biodeg alone: the gate never decides whether a flag question is asked
    print("\nFor a flag question only (ADR 0026: biodeg is a confirmation table), the calls without biodeg's variants "
          "(the first calls above stand):")
    study(mine, theirs, epochs, CONFIRMATION)


def fabricate(root: Path) -> None:
    """Both arms' cells, the recorded K and L runs and E174's H configurations, with made-up numbers; ``kr-vs-kp``
    logs no numerical metric."""
    rng = np.random.default_rng(0)
    for variant, seed in run.UNITS:
        metrics = ("impute_score",) if variant.startswith("kr-vs-kp_") else hsr.METRICS
        counts = {"n_num_cells": 0 if len(metrics) == 1 else 40, "n_cat_cells": 30}
        base = pd.DataFrame({"fold": range(1, 6), HGB: 0.8, f"impute/induced/baseline/mean_mode/impute_score": 1.0})
        hyper: dict[str, object] = {"DECODE_PATIENCE": 0, "LAYERS": 2, "TRAIN_ROWS": 0}
        recorded_cal = "none" if variant.endswith("_20nan") else "gaps"
        for arm, recorded in run.RECORDED_ARM.items():
            weight = run.WEIGHTS[arm]
            new = base.assign(total_seconds=300.0, finetune_seconds=250.0, **{hsr.EPOCHS["loss"]: 200, hsr.EPOCHS["induced"]: 300})
            for family in (P, *(f"{P}/{f}" for f in hsr.BESIDE.values())):
                for c, value in counts.items():
                    new[f"{family}/{c}"] = value
                for m in metrics:
                    new[f"{family}/{m}"] = 0.7 + rng.normal(0, 1e-3, 5)
            for m in metrics:
                new[f"impute/masked/induced_checkpoint/{m}"] = 0.6
            old = base.assign(**{f"{P}/{c}": value for c, value in counts.items()}, **{f"{P}/{m}": 0.7 for m in metrics})
            for directory, frame, config in (
                    (run.cell_dir(arm, variant, seed), new, {**hyper, "DECODE_SW_WEIGHT": weight, "DECODE_CHECKPOINT": "loss",
                                                            "DECODE_CALIBRATION": "none", "DECODE_HUBER_DELTA": 0.0}),
                    (run.block_of(variant)[0] / "results" / f"{variant}_s{seed}_{recorded}", old,
                     {**hyper, "DECODE_SW_WEIGHT": weight, "DECODE_CHECKPOINT": "induced", "DECODE_CALIBRATION": recorded_cal})):
                (directory / variant / "r" / "metrics").mkdir(parents=True, exist_ok=True)
                frame.to_csv(directory / variant / "r" / "metrics" / "raw_fold_metrics.csv", index=False)
                (directory / variant / "r" / "metrics" / "cv_summary.json").write_text("{}")
                (directory / variant / "r" / "hyperparameters.json").write_text(json.dumps(config))
            for k in range(1, 6):
                (run.cell_dir(arm, variant, seed) / variant / "r" / "imputation").mkdir(exist_ok=True)
                (run.cell_dir(arm, variant, seed) / variant / "r" / "imputation" / f"imputation_fold_{k}_cells.csv").write_text("row\n")
        h_dir = run.E174[0] / "results" / f"{variant}_s{seed}" / variant / "r"
        (h_dir / "metrics").mkdir(parents=True)
        (h_dir / "metrics" / "cv_summary.json").write_text("{}")
        (h_dir / "hyperparameters.json").write_text(json.dumps({"DECODE_PATIENCE": 0, "LAYERS": 2, "DECODE_CHECKPOINT": "loss", "DECODE_CALIBRATION": "none"}))
        for g in GROUPS:
            (BASELINES / "csv" / f"{variant}_s{seed}__{g}.csv").write_text("x\n")


def _scored(rng: np.random.Generator, shift: Mapping[str, float]) -> dict[str, pd.DataFrame]:
    """Fabricated scored ledgers for both arms: LH's sw_score moved by ``shift[variant]`` (default 0)."""
    rows: dict[str, list[dict[str, object]]] = {arm: [] for arm in ARMS}
    for variant in run.VARIANTS:
        for seed in run.SEEDS:
            for fold in range(1, 6):
                base = {name: 0.5 + rng.normal(0, 1e-3) for name in SCORES}
                for arm in ARMS:
                    moved = dict(base)
                    if arm == "LH":
                        moved["sw_score"] += shift.get(variant, 0.0)
                    for method, values in (("trident", moved), ("shuffled", {name: 0.9 for name in SCORES})):
                        rows[arm].append({"variant": variant, "seed": seed, "fold": fold, "method": method, "gate": 0.0, **values})
    return {arm: pd.DataFrame(found) for arm, found in rows.items()}


def selftest() -> None:
    """Fabricated runs and scores only; no real run, store or file is opened."""
    global BASELINES
    assert (rule_e185(4, 1, 8), rule_e185(4, 2, 8), rule_e185(1, 0, 8), rule_e185(2, 0, 8)) == ("supported", "mixed", "refuted", "mixed")
    assert (rule_e184(9, 2, 18), rule_e184(9, 3, 18), rule_e184(3, 0, 18), rule_e184(5, 2, 18), rule_e184(0, 0, 0)[:7]) == (
        "supported", "mixed", "refuted", "mixed", "no read")
    assert at_k("spambase_20nan") == "better" and at_k("letter_20nan") == "worse" and at_k("kc2_20nan") == "none"
    assert sum(map(len, AT_K.values())) == 11 and set(sum(AT_K.values(), ())) <= set(run.VARIANTS)
    # a killed cell's RUNNING parent refuses unless the ticket names it; one FINISHED parent is always required
    ok, dead = "a" * 32, "b" * 32
    rows: list[tuple[str, ...]] = [(ok, "FINISHED", "active", "LH", "kc2_20nan", "101", run.HOST, "loss", "none", "0"),
            (dead, "RUNNING", "active", "LH", "kc2_20nan", "101", run.HOST, "loss", "none", "0")]
    assert killed(f"note\nKILLED {dead}\n KILLED {ok}\n") == {dead} and finished_parent(rows, "LH", "kc2_20nan", 101, {dead}) == ok
    for args in ((rows, "LH", "kc2_20nan", 101), (rows[1:], "LH", "kc2_20nan", 101, {dead})):
        try:
            finished_parent(*args)
        except AssertionError:
            continue
        raise AssertionError("a RUNNING parent passed")
    kept = (run.STATE, run.E184, run.E185, run.E174, BASELINES)
    printed = io.StringIO()
    quiet = contextlib.redirect_stdout(printed)
    rng = np.random.default_rng(0)

    def fails() -> bool:
        try:
            with quiet:
                checks(partial=True, store=False)
        except (AssertionError, SystemExit):
            return True
        return False

    try:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run.STATE, BASELINES = root / "e223", root / "baselines"
            run.E184, run.E185, run.E174 = (root / "e184", run.E184[1]), (root / "e185", run.E185[1]), (root / "e174", run.E174[1])
            (BASELINES / "csv").mkdir(parents=True)
            fabricate(root)
            with quiet:
                found = checks(partial=True, store=False)
                failing = gate(store=False)
            assert len(found) == 156 and failing == set(), (len(found), failing)
            assert "156 cells against their recorded runs" in printed.getvalue() and "on 78 of 78" in printed.getvalue()
            # a baseline column of one LH cell moved: the same-machine gate names its variant
            moved = run.cell_dir("LH", "kc2_40nan", 202) / "kc2_40nan" / "r" / "metrics" / "raw_fold_metrics.csv"
            pd.read_csv(moved).assign(**{HGB: 0.9}).to_csv(moved, index=False)
            with quiet:
                failing = gate(store=False)
            assert failing == {"kc2_40nan"} and "baselines, CTRL against LH: equal on 77 of 78" in printed.getvalue(), failing
            assert "equal to the recorded L run's on 77 of 78" in printed.getvalue()
            pd.read_csv(moved).assign(**{HGB: 0.8}).to_csv(moved, index=False)
            # hgb of a recorded L run moved (another machine): counted beside, never in the leave-out
            old = run.recorded_run("vehicle_20nan", 101, "L") / "metrics" / "raw_fold_metrics.csv"
            pd.read_csv(old).assign(**{HGB: 0.9}).to_csv(old, index=False)
            with quiet:
                failing = gate(store=False)
            assert failing == set() and "equal to the recorded L run's on 77 of 78" in printed.getvalue(), failing
            # refusals: a unit's configurations differing beyond the weight; cell counts off the recorded L run's
            config = run.cell_dir("LH", "credit-g_60nan", 303) / "credit-g_60nan" / "r" / "hyperparameters.json"
            text = config.read_text()
            config.write_text(json.dumps({**json.loads(text), "LAYERS": 3}))
            assert fails()
            config.write_text(text)
            table = run.recorded_run("kr-vs-kp_80nan", 202, "L") / "metrics" / "raw_fold_metrics.csv"
            pd.read_csv(table).assign(**{f"{P}/n_cat_cells": 31}).to_csv(table, index=False)
            assert fails()
            pd.read_csv(table).assign(**{f"{P}/n_cat_cells": 30}).to_csv(table, index=False)
            assert not fails()
            ledger = run.cell_dir("CTRL", "spambase_20nan", 202) / "spambase_20nan" / "r" / "imputation" / "imputation_fold_3_cells.csv"
            ledger.unlink()
            assert fails()  # a fold ledger missing
            ledger.write_text("row\n")
            # medusa1's disk: no recorded run, so only a unit's own two configurations and cell counts are checked
            with mock.patch.object(run, "recorded_here", return_value=False):
                with quiet:
                    found = checks(partial=True, store=False)
                assert len(found) == 156 and "0 cells against their recorded runs" in printed.getvalue()
                config.write_text(json.dumps({**json.loads(text), "LAYERS": 3}))
                assert fails()  # the pair check alone
                config.write_text(text)
                lh = run.cell_dir("LH", "kc2_20nan", 101) / "kc2_20nan" / "r" / "metrics" / "raw_fold_metrics.csv"
                pd.read_csv(lh).assign(**{f"{P}/n_num_cells": 41}).to_csv(lh, index=False)
                assert fails()  # a unit's two arms on different masks
                pd.read_csv(lh).assign(**{f"{P}/n_num_cells": 40}).to_csv(lh, index=False)
            shutil.rmtree(run.cell_dir("LH", "letter_20nan", 303))
            with quiet:
                found = checks(partial=True, store=False)
            assert len(found) == 155
            try:
                with quiet:
                    checks(partial=False, store=False)
            except SystemExit:
                pass
            else:
                raise AssertionError("a partial study passed the full checks")
    finally:
        run.STATE, run.E184, run.E185, run.E174, BASELINES = kept
    # the calls on fabricated scores: no shift; the term better on every variant; worse on 3 of E184's and 2 of E185's
    epochs = {v: {"CTRL": 100.0, "LH": 110.0} for v in run.VARIANTS}
    theirs = pd.concat([frame.assign(method=m) for m in STRONG for frame in [_scored(rng, {})["CTRL"].query("method == 'trident'")]], ignore_index=True)
    cases = [({}, {"E184's 18 variants": "refuted", "E185's 8 variants": "refuted"}),
             ({v: -0.05 for v in run.VARIANTS}, {"E184's 18 variants": "supported", "E185's 8 variants": "supported"}),
             ({**{v: -0.05 for v in run.VARIANTS}, **{v: +0.05 for v in run.E184_VARIANTS[:3] + run.E185_VARIANTS[:2]}},
              {"E184's 18 variants": "mixed", "E185's 8 variants": "mixed"})]
    for shift, wanted in cases:
        with quiet:
            got = study(_scored(rng, shift), theirs, epochs)
        assert got == wanted, (shift, got)
    with quiet:
        got = study(_scored(rng, {v: -0.05 for v in run.VARIANTS}), theirs, epochs, frozenset({"kc2_20nan", "letter_20nan"}))
    assert got == {"E184's 18 variants": "supported", "E185's 8 variants": "supported"}, got
    lines = printed.getvalue().splitlines()
    assert sum(line.startswith("- `") for line in lines) == 4 * 26 and sum(line.startswith("Primary, ") for line in lines) == 8
    assert any("less ['kc2_20nan']" in line for line in lines) and any("less ['letter_20nan']" in line for line in lines)
    assert CONFIRMATION == {"biodeg_20nan", "biodeg_40nan", "biodeg_80nan"} and not CONFIRMATION & set(run.E185_VARIANTS)
    with quiet:
        got = study(_scored(rng, {v: -0.05 for v in run.VARIANTS}), theirs, epochs, CONFIRMATION)
    assert got == {"E184's 18 variants": "supported", "E185's 8 variants": "supported"}, got
    assert "Primary, E184's 18 variants less ['biodeg_20nan', 'biodeg_40nan', 'biodeg_80nan'], LH − CTRL on sw_score over the 15 " in printed.getvalue()
    print("selftest passed: E184's and E185's rules; the published calls at K; a killed cell's RUNNING parent refuses "
          "unless a KILLED line names it, and one FINISHED parent is required; on 156 fabricated cells (both arms of 78 units, "
          "with recorded K, L and E174 H configurations), the checks pass with every cell against its recorded run, the "
          "same-machine gate passes and then names the one variant whose LH baseline column moved, a moved recorded hgb "
          "is counted beside and never named, a unit's configurations differing beyond the weight and cell counts off the "
          "L run's fail the checks, and so does a missing fold ledger; with no recorded run on the disk (medusa1) the checks pass on the unit's own two arms "
          "and fail on configurations or cell counts differing between them; a missing cell passes --partial and fails the full checks; on fabricated scores the two "
          "calls come out refuted, supported and mixed, a leave-out reprint drops the gate's variants from their blocks, and "
          "the reprint without biodeg's 3 variants (ADR 0026) counts E184's block on 15")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv in (["--checks"], ["--checks", "--partial"]):
        checks(partial=argv == ["--checks", "--partial"])
    elif argv == ["--gate"]:
        gate()
    elif argv == ["--selftest"]:
        selftest()
    elif not argv:
        read()
    else:
        sys.exit(__doc__)

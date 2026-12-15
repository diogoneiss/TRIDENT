"""E219's checks, gate and one read (docs/tickets/imputation-protocol/106-h-sentinels.md; plan 2026-12-09-h-replication,
step 1d): does step 0a's frozen estimator of H keep its 90% band's coverage on tables its pool never saw?

    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/h_sentinel_report.py --checks [--partial]  # no score
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/h_sentinel_report.py --gate               # no score
    QUEUE_STATE=<any>   uv run --python 3.11 python -B scripts/experiments/h_sentinel_report.py --selftest           # fabricated runs only
    QUEUE_STATE=<state> uv run --python 3.11 python -B scripts/experiments/h_sentinel_report.py                      # the read, gorgona8

``--checks``: one finished run per cell (``--partial``: per finished cell), five folds, the recorded configuration but
for the readout, every column the read and the gate use present with no null, the numerical metrics only where the
recorded run has them (``tic-tac-toe`` and ``splice`` have no numerical column), the H, K and KC keys as
``report_common.readout_key`` resolves them, and ``finetune_seconds`` per cell (a time, not a score). On gorgona8,
which leads the store, also each found cell's one ``FINISHED`` parent under the tag with the unit's host, no other
parent of the cell ``RUNNING`` and its mirror; medusa1's replica can be ten minutes behind, so its checks leave the
store to gorgona8's. On gorgona8 medusa1's cells are read from ``<state>/medusa1/results`` (the ``rsync`` copy).
``--gate``: for every finished cell, whether its checkpoint epochs, K and KC beside and baselines equal the recorded
run's, as counts of cells. The read refuses unless ticket 106 at HEAD holds the freeze amendment, whose commit and blob
must match ``git`` (``frozen``: the commit that added 0a's script, its blob, and 0a's imports unchanged since); it imports 0a's ``h_estimator_report`` there and nowhere else, applies its committed
procedure once per target on its sha-checked pool, and prints coverage counts per line, level and machine, each line's
call and the target's: "refuted" or "not refuted". Run from the checkout root.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import io
import json
import math
import re
import sqlite3
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import beta, binom, t

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import h_sentinel_run as run  # noqa: E402
from scripts.experiments import report_common as rc  # noqa: E402

P = "impute/induced"
METRICS = ("rmse_num_z", "mae_num_z", "impute_score")
CELLS = ("n_num_cells", "n_cat_cells")
BESIDE = {"K": "induced_checkpoint", "KC": "induced_checkpoint_calibrated"}  # an H run's other readouts, same trajectory
EPOCHS = {"loss": "decode/loss_checkpoint_epoch", "induced": "decode/induced_checkpoint_epoch"}
TICKET = "docs/tickets/imputation-protocol/106-h-sentinels.md"
ESTIMATOR = "scripts/experiments/h_estimator_report.py"
BOUND = ("scripts/experiments/report_common.py", "src/training/config.py", "src/training/types.py")  # 0a's imports: y, x, off_default
FREEZE = re.compile(r"^FREEZE 0a commit ([0-9a-f]{40}), h_estimator_report\.py blob ([0-9a-f]{40})$", re.M)
LOST_LINE = re.compile(r"^LOST ([a-z0-9-]+_\d+nan) seed (\d+)$", re.M)
PAID = ("wide-huber-h-2026-12-09", "SQ", 9)  # E215's arm SQ: gas-drift 20 to 60nan (the user's decision 3)
BIODEG = ("biodeg-h-2026-12-09", 12)  # E217, beside with no call
TARGETS = {"K": (20, 40, 60, 80), "KC": (40, 60, 80)}
COVERAGE, ALPHA, POWER_AT = 0.9, 0.05, (0.8, 0.7, 0.5)


def fold_table(directory: Path) -> pd.DataFrame:
    frame = pd.read_csv(directory / "metrics" / "raw_fold_metrics.csv").sort_values("fold").reset_index(drop=True)
    assert len(frame) == 5, directory
    return frame


def committed_ticket() -> str:
    """Ticket 106 as committed at HEAD; empty before its first commit."""
    found = subprocess.run(["git", "show", f"HEAD:{TICKET}"], capture_output=True, text=True, cwd=ROOT)
    return found.stdout if found.returncode == 0 else ""


def lost(text: str) -> set[tuple[str, int]]:
    """Cells declared lost by a dated amendment of ticket 106 (``LOST <variant> seed <seed>``), before the read."""
    return {(variant, int(seed)) for variant, seed in LOST_LINE.findall(text)}


def frozen(text: str, repo: Path) -> tuple[str, str]:
    """0a's pre-registration commit and the blob of its script, as the freeze amendment wrote them; refuses unless the
    commit is in HEAD's history and is the one commit that added the script (so a later commit of 0a cannot be named),
    holds that blob, the working file is that blob, and 0a's imports (``BOUND``) are as they were at that commit."""
    found = FREEZE.findall(text)
    if len(found) != 1:
        sys.exit("the read refuses: ticket 106 at HEAD holds no single freeze line (0a's commit and h_estimator_report.py's blob)")
    commit, blob = found[0]

    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=repo)

    if git("cat-file", "-t", commit).stdout.strip() != "commit" or git("merge-base", "--is-ancestor", commit, "HEAD").returncode != 0:
        sys.exit(f"the read refuses: {commit} is not a commit in HEAD's history")
    if git("log", "--diff-filter=A", "--format=%H", "--", ESTIMATOR).stdout.split() != [commit]:
        sys.exit(f"the read refuses: {commit} is not the one commit that added {ESTIMATOR}")
    if git("rev-parse", f"{commit}:{ESTIMATOR}").stdout.strip() != blob:
        sys.exit(f"the read refuses: {ESTIMATOR} at {commit} is not blob {blob}")
    if git("hash-object", ESTIMATOR).stdout.strip() != blob:
        sys.exit(f"the read refuses: the working {ESTIMATOR} is not blob {blob}")
    if git("diff", "--quiet", commit, "--", *BOUND).returncode != 0:
        sys.exit(f"the read refuses: {', '.join(BOUND)} differ from {commit}; an amendment names the cause and the user decides")
    return commit, blob


def placed(variant: str, seed: int, machine: str) -> list[Path]:
    """A cell's finished run directories: this machine's state, or medusa1's copy under gorgona8's state."""
    base = run.STATE / "results" if machine == run.MACHINE else run.STATE / "medusa1" / "results"
    return [path.parents[1] for path in (base / f"{variant}_s{seed}_{run.ARM}" / variant).glob("*/metrics/cv_summary.json")]


def expected_units(skip: set[tuple[str, int]]) -> list[tuple[str, int, str]]:
    """The cells this machine reads: on gorgona8 all 52 (medusa1's from the copy), on medusa1 its own 36."""
    machines = list(run.UNITS) if run.MACHINE == "gorgona8" else [run.MACHINE]
    return [(v, s, m) for m in machines for v, s in run.UNITS[m] if (v, s) not in skip]


def cells(partial: bool = False) -> dict[tuple[str, int, str], pd.DataFrame]:
    """Each cell's fold table, from its one finished run, checked to be H on the recorded configuration before anything
    reads it. A cell declared lost in the committed ticket is skipped."""
    found = {}
    for variant, seed, machine in expected_units(lost(committed_ticket())):
        runs = placed(variant, seed, machine)
        if partial and not runs:
            continue
        if len(runs) != 1:
            sys.exit(f"{variant} seed {seed}: {len(runs)} finished runs; only --partial reads an incomplete study")
        run.check_configuration(json.loads((runs[0] / "hyperparameters.json").read_text()), variant, seed)
        found[(variant, seed, machine)] = fold_table(runs[0])
    return found


def metrics_of(recorded: pd.DataFrame) -> tuple[str, ...]:
    """The metrics the recorded run logs: no numerical one on a table with no numerical column."""
    found = tuple(m for m in METRICS if f"{P}/{m}" in recorded)
    assert "impute_score" in found
    return found


def needed(metrics: Sequence[str]) -> list[str]:
    families = [P, *(f"{P}/{family}" for family in BESIDE.values())]
    return ([f"{f}/{m}" for f in families for m in metrics] + [f"{f}/{c}" for f in families for c in CELLS]
            + [f"impute/masked/induced_checkpoint/{m}" for m in metrics] + [*EPOCHS.values(), "total_seconds", "finetune_seconds"])


def checks(partial: bool = False, store: bool = True) -> dict[tuple[str, int, str], pd.DataFrame]:
    """No score."""
    found = cells(partial)
    numeric = 0
    for (variant, seed, _), frame in found.items():
        metrics = metrics_of(fold_table(run.recorded_run(variant, seed)))
        numeric += len(metrics) == len(METRICS)
        columns = needed(metrics)
        missing = [column for column in columns if column not in frame.columns]
        assert not missing, (variant, seed, missing)
        assert not frame[columns].isna().any().any(), (variant, seed)  # a null would turn a coverage into nan, not an error
        # 0a's measure() asserts these too; here they fail before the read, where a lost cell can still be declared
        assert "decode/epochs_trained" not in frame and f"{P}/uncalibrated/impute_score" not in frame, (variant, seed)
        for c in CELLS:
            assert all(frame[f"{P}/{family}/{c}"].equals(frame[f"{P}/{c}"]) for family in BESIDE.values()), (variant, seed, c)
        keys = {readout: rc.readout_key(frame.columns, "loss", readout, "induced", "impute_score") for readout in ("H", "K", "KC")}
        assert keys == {"H": f"{P}/impute_score", "K": f"{P}/{BESIDE['K']}/impute_score", "KC": f"{P}/{BESIDE['KC']}/impute_score"}, (variant, seed)
        seconds = frame["finetune_seconds"]
        print(f"  {variant} s{seed}: finetune_seconds per fold {seconds.min():.0f} to {seconds.max():.0f}")
    where = "left to gorgona8's checks (this store is a replica)"
    if store and run.MACHINE == "gorgona8":
        store_checks(list(found))
        where = f"one FINISHED parent with its host, none RUNNING, and its mirror, for each of the {len(found)}"
    by_machine = {m: sum(k[2] == m for k in found) for m in run.UNITS}
    print(f"checks passed: {len(found)} cells ({by_machine}), {numeric} with numerical metrics; one finished run each, five folds, loss "
          f"checkpoint and no calibration, every other recorded hyperparameter the recorded run's (DECODE_PATIENCE 0); every column "
          f"the read and the gate use with no null; H, K and KC keys as report_common resolves them, with equal cell counts; no "
          f"epochs_trained, no uncalibrated family; store: {where}")
    return found


def store_checks(found: Sequence[tuple[str, int, str]]) -> None:
    """The leader's store, for the found cells only: the other machine may still be training under the same tag."""
    store = sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)
    rows = store.execute(
        """select r.run_uuid, r.status, r.lifecycle_stage, d.value, s.value, coalesce(h.value, ''), coalesce(c.value, ''), coalesce(k.value, ''), coalesce(q.value, '')
           from runs r
           join tags x on x.run_uuid = r.run_uuid and x.key = 'experiment' and x.value = ?
           join tags d on d.run_uuid = r.run_uuid and d.key = 'dataset'
           join tags s on s.run_uuid = r.run_uuid and s.key = 'seed'
           join tags p on p.run_uuid = r.run_uuid and p.key = 'run_role' and p.value = 'parent'
           join tags m on m.run_uuid = r.run_uuid and m.key = 'is_mirror' and m.value = 'false'
           left join tags h on h.run_uuid = r.run_uuid and h.key = 'host'
           left join tags c on c.run_uuid = r.run_uuid and c.key = 'decode_checkpoint'
           left join tags k on k.run_uuid = r.run_uuid and k.key = 'decode_calibration'
           left join tags q on q.run_uuid = r.run_uuid and q.key = 'decode_patience'""", (run.EXPERIMENT,)).fetchall()
    mirrors = [value for (value,) in store.execute("select value from tags where key = 'source_run_id'")]
    for variant, seed, machine in found:
        mine = [row for row in rows if (row[3], int(row[4])) == (variant, seed)]
        done = [row for row in mine if row[1:3] == ("FINISHED", "active")]
        assert len(done) == 1 and not [row for row in mine if row[1] == "RUNNING"], (variant, seed, [row[1] for row in mine])
        assert done[0][5:] == (run.HOST[machine], "loss", "none", "0"), (variant, seed, done[0][5:])
        assert mirrors.count(done[0][0]) == 1, (variant, seed, "mirror")


def gate() -> dict[str, list[bool]]:
    """No score: each finished cell against its recorded run, as counts of cells."""
    passed: dict[str, list[bool]] = {}
    failing = []
    found = cells(partial=True)
    for (variant, seed, _), new in found.items():
        old = fold_table(run.recorded_run(variant, seed))
        metrics = metrics_of(old)
        calibrated = f"{P}/uncalibrated/impute_score" in old  # the recorded headline is KC there and its K is beside
        old_k = f"{P}/uncalibrated" if calibrated else P
        pairs = {"loss epoch": [(EPOCHS["loss"], EPOCHS["loss"])], "induced epoch": [(EPOCHS["induced"], EPOCHS["induced"])],
                 "K beside": [(f"{P}/{BESIDE['K']}/{m}", f"{old_k}/{m}") for m in metrics],
                 "K beside, masked cells": [(f"impute/masked/induced_checkpoint/{m}", f"impute/masked/{m}") for m in metrics],
                 "baselines": [(c, c) for c in old.columns if "/baseline/" in c]}
        if calibrated:
            pairs["KC beside (40nan and above)"] = [(f"{P}/{BESIDE['KC']}/{m}", f"{P}/{m}") for m in metrics]
        for check, columns in pairs.items():
            same = all(a in new and np.array_equal(new[a].to_numpy(), old[b].to_numpy()) for a, b in columns)
            close = all(a in new and np.allclose(new[a].to_numpy(dtype=float), old[b].to_numpy(dtype=float), rtol=0, atol=1e-9) for a, b in columns)
            passed.setdefault(check, []).append(same)
            passed.setdefault(check + " (within 1e-9)", []).append(close)
            if not same:
                failing.append(f"{variant} s{seed}: {check}")
    print(f"gate against the recorded K runs under {run.RECORDED_ROOT}: {len(found)} finished cells of {len(expected_units(set()))}")
    for check, results in passed.items():
        print(f"  {check}: equal on {sum(results)} of {len(results)}")
    for line in sorted(failing):
        print("  differs:", line)
    return passed


# ---- the rule: pure functions of covered flags, selftested; no score enters them --------------------------------


@dataclass(frozen=True)
class Hit:
    """One sentinel under one target: what the read prints from. It holds no score."""

    line: str  # "new tables", "gas-drift" or "biodeg (beside)"
    table: str
    level: int
    host: str
    covered: bool
    outside: bool  # its x outside the training side's x range


def threshold(n: int) -> int:
    """The largest hit count an exact 90% band on n independent runs reaches with probability at most 5% (-1: none)."""
    return max((k for k in range(n + 1) if binom.cdf(k, n, COVERAGE) <= ALPHA), default=-1)


def lower(hits: int, n: int) -> float:
    """Clopper-Pearson one-sided 95% lower bound of a coverage."""
    return 0.0 if hits == 0 else float(beta.ppf(ALPHA, hits, n - hits + 1))


def clustered(shares: Sequence[float]) -> tuple[float, float, bool, float | None]:
    """The new tables' rule, one share per table: p̄, SE = sd / sqrt(m); refuted when p̄ + t(0.95, m − 1) SE < 0.90, or,
    with SE 0, when p̄ < 0.90. Also the one-sided lower bound p̄ − t SE (None when SE is 0)."""
    m = len(shares)
    mean = float(np.mean(shares))
    se = float(np.std(shares, ddof=1)) / math.sqrt(m) if m > 1 else 0.0
    q = float(t.ppf(1 - ALPHA, m - 1)) if m > 1 else math.inf
    if se == 0:
        return mean, se, mean < COVERAGE, None
    return mean, se, mean + q * se < COVERAGE, max(0.0, mean - q * se)


def clustered_power(runs: Sequence[int], p: float) -> float:
    """P(the clustered rule refutes) when every run is covered independently with probability p; exact, by the
    distribution of the shares' sum and sum of squares in units of 1/L."""
    lcm = math.lcm(*runs)
    states: dict[tuple[int, int], float] = {(0, 0): 1.0}
    for r in runs:
        step: dict[tuple[int, int], float] = {}
        pmf = [float(binom.pmf(j, r, p)) for j in range(r + 1)]
        for (s, q), w in states.items():
            for j in range(r + 1):
                a = j * lcm // r
                key = (s + a, q + a * a)
                step[key] = step.get(key, 0.0) + w * pmf[j]
        states = step
    m = len(runs)
    quantile = float(t.ppf(1 - ALPHA, m - 1))
    total = 0.0
    for (s, q), w in states.items():
        mean = s / (m * lcm)
        var = max(0.0, (q / lcm**2 - m * mean**2) / (m - 1))
        se = math.sqrt(var / m)
        refuted = mean < COVERAGE if se < 1e-12 else mean + quantile * se < COVERAGE
        total += w * refuted
    return total


def line_call(hits: Sequence[Hit], by_table: bool) -> tuple[bool, str]:
    """A line's call and the text printed beside it: nominal power, lower bound, nominal binomial threshold."""
    n, k = len(hits), sum(h.covered for h in hits)
    nominal = threshold(n)
    if by_table:
        tables = sorted({h.table for h in hits})
        shares = [float(np.mean([h.covered for h in hits if h.table == table])) for table in tables]
        mean, _, refuted, bound = clustered(shares)
        runs = [sum(h.table == table for h in hits) for table in tables]
        power = ", ".join(f"{p:.0%} {clustered_power(runs, p):.2f}" for p in (COVERAGE, *POWER_AT))
        text = (f"clustered by table, {len(tables)} tables, mean share {mean:.3f}; P(refuted) at true coverage {power} (nominal, independent runs); "
                f"lower bound {'p̄ − t·SE ' + format(bound, '.3f') if bound is not None else '(SE 0) none'}; nominal binomial on {n}: "
                f"refuted at ≤ {nominal}, {'refuted' if k <= nominal else 'not refuted'}, Clopper-Pearson lower bound {lower(k, n):.3f}")
        return refuted, text
    power = ", ".join(f"{p:.0%} {float(binom.cdf(nominal, n, p)):.2f}" for p in (COVERAGE, *POWER_AT))
    return k <= nominal, (f"exact binomial, nominal (one table): refuted at ≤ {nominal} of {n}; P(refuted) at true coverage {power}; "
                          f"Clopper-Pearson lower bound {lower(k, n):.3f}")


def report(found: Mapping[str, Sequence[Hit]]) -> dict[str, str]:
    """Per target: each line's counts by level and by machine, its call, and the target's call. Prints counts and the
    rule's own probabilities only."""
    calls = {}
    for target, levels in TARGETS.items():
        hits = found[target]
        print(f"\nH from {target}, 0a's frozen band, per run ({sum(h.outside for h in hits)} of {len(hits)} sentinels with x outside the "
              f"training side's x range, each counted):")
        refuted = []
        for line in ("new tables", "gas-drift", "biodeg (beside)"):
            mine = [h for h in hits if h.line == line]
            per_level = "; ".join(f"{level}nan {sum(h.covered for h in mine if h.level == level)} of {sum(h.level == level for h in mine)}" for level in levels)
            per_host = "; ".join(f"{host} {sum(h.covered for h in mine if h.host == host)} of {sum(h.host == host for h in mine)}" for host in sorted({h.host for h in mine}))
            print(f"  {line}: {sum(h.covered for h in mine)} of {len(mine)} covered; by level {per_level}; by machine (no call) {per_host}")
            if line.endswith("(beside)"):
                continue
            no, text = line_call(mine, by_table=line == "new tables")
            refuted.append(no)
            print(f"    call: {'refuted' if no else 'not refuted'} ({text})")
        calls[target] = "refuted" if any(refuted) else "not refuted"
        print(f"  E219, H from {target}: {calls[target]} (refuted when any line is refuted)")
    print("\n(not refuted is not passed: an estimated H column needs this, 0a's pass and 0a's width criterion; per level and per "
          "machine carry no call; the thresholds are nominal, see ticket 106)")
    return calls


# ---- the read: the one place 0a's script is touched --------------------------------------------------------------


def sentinel_sources(h: Any, experiment: str, arm: str | None) -> list[Any]:
    """0a's ``Source`` for each finished parent of a tag (and arm), one per variant and seed, its fold table present."""
    store = sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)
    found = []
    for key, runs in sorted(rc.parents(experiment, arm).items()):
        assert len(runs) == 1, (experiment, key, len(runs))
        source = runs[0]
        assert (rc.artifact_path(source.uri) / "metrics" / "raw_fold_metrics.csv").exists(), (experiment, key, "fold table")
        uuid, start = store.execute("select run_uuid, start_time from runs where artifact_uri = ?", (source.uri,)).fetchone()
        tags = dict(store.execute("select key, value from tags where run_uuid = ?", (uuid,)))
        params = dict(store.execute("select key, value from params where run_uuid = ?", (uuid,)))
        found.append(h.Source(source, str(uuid), int(start), tags, params))
    return found


def covered_flags(h: Any) -> dict[str, list[Hit]]:
    """0a's procedure, fitted once per target on its sha-checked pool's training side, applied to every sentinel.
    Only booleans leave this function."""
    pool = h.pool(show=False)  # asserts POOL_SHA before any sentinel's y is computed
    skip = lost(committed_ticket())
    own = sentinel_sources(h, run.EXPERIMENT, run.ARM)
    lines = chosen(own, sentinel_sources(h, PAID[0], PAID[1]), sentinel_sources(h, BIODEG[0], None), skip)
    same_copies([source for source, _ in lines])
    measured = []
    for source, line in lines:
        assert not h.off_default(source), source.uuid
        measured.append((line, source.tags["host"], h.measure(source, rc.fold_table(source.run))))
    return flags(h, pool, measured)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def same_copies(sources: Sequence[Any]) -> None:
    """The read's fold table of each of this study's cells is the one --checks and --gate saw (medusa1's: the rsync
    copy): equal bytes, no value read."""
    where = {(v, s): m for m, units in run.UNITS.items() for v, s in units}
    for source in sources:
        if source.tags.get("experiment") == run.EXPERIMENT:
            key = (source.run.variant, source.run.seed)
            copy = placed(*key, where[key])
            artifact = rc.artifact_path(source.run.uri) / "metrics" / "raw_fold_metrics.csv"
            assert len(copy) == 1 and sha(artifact) == sha(copy[0] / "metrics" / "raw_fold_metrics.csv"), key


def chosen(own: Sequence[Any], paid: Sequence[Any], beside: Sequence[Any], skip: set[tuple[str, int]]) -> list[tuple[Any, str]]:
    """The sentinels and their lines, every cell declared lost left out (this study's, E215's ``SQ`` or E217's); the
    rest must be exactly the expected ones."""
    keep = [[s for s in group if (s.run.variant, s.run.seed) not in skip] for group in (own, paid, beside)]
    mine = {(v, s) for v, s, _ in expected_units(set())}
    assert {(s.run.variant, s.run.seed) for s in keep[0]} == mine - skip and len(keep[0]) == len(mine - skip), len(keep[0])
    assert len(keep[1]) == PAID[2] - len(skip & {(s.run.variant, s.run.seed) for s in paid}), len(keep[1])
    assert {rc.table_of(s.run.variant) for s in keep[1]} <= {"gas-drift"}, "paid"
    assert len(keep[2]) == BIODEG[1] - len(skip & {(s.run.variant, s.run.seed) for s in beside}), len(keep[2])
    return ([(s, "new tables" if rc.table_of(s.run.variant) in run.NEW_TABLES else "gas-drift") for s in keep[0] + keep[1]]
            + [(s, "biodeg (beside)") for s in keep[2]])


def flags(h: Any, pool: Mapping[str, Sequence[Any]], measured: Sequence[tuple[str, str, Mapping[str, Any]]]) -> dict[str, list[Hit]]:
    """The arithmetic: per target, the procedure once on the training side, then each sentinel's covered flag and
    whether its x lies outside the training side's x range."""
    found: dict[str, list[Hit]] = {}
    for target, levels in TARGETS.items():
        train = [u for u in pool[target] if u.table not in h.TEST_ONLY]
        coefficients, widths = h.procedure(train, levels)
        low, high = min(u.x for u in train), max(u.x for u in train)
        found[target] = [Hit(line, u.table, u.level, host, bool(abs(u.y - float((h.design([u], levels) @ coefficients)[0])) <= widths[u.level]),
                             not low <= u.x <= high)
                         for line, host, units in measured if target in units for u in [units[target]]]
    return found


def read() -> dict[str, str]:
    if run.MACHINE != "gorgona8":
        sys.exit("the read runs on gorgona8, which leads the store and holds medusa1's copy")
    commit, blob = frozen(committed_ticket(), ROOT)
    checks()  # every cell not declared lost, medusa1's from the copy, and the store
    h: Any = importlib.import_module("scripts.experiments.h_estimator_report")  # 0a's, at the frozen blob; untyped here on purpose
    print(f"\n0a frozen at {commit}, {ESTIMATOR} blob {blob}")
    return report(covered_flags(h))


# ---- selftest -----------------------------------------------------------------------------------------------------


def fabricate(root: Path, units: Sequence[tuple[str, int]]) -> None:
    """Recorded K runs and H runs with made-up numbers; tables with no numerical column log no numerical metric."""
    rng = np.random.default_rng(0)
    for variant, seed in units:
        metrics = ("impute_score",) if run.table_of(variant) in ("tic-tac-toe", "splice") else METRICS
        counts = {"n_num_cells": 0 if len(metrics) == 1 else 40, "n_cat_cells": 30}
        base = pd.DataFrame({"fold": range(5), "total_seconds": 300.0, "finetune_seconds": 250.0, EPOCHS["loss"]: 200, EPOCHS["induced"]: 300})
        for population in ("induced", "masked"):
            for m in metrics:
                base[f"impute/{population}/baseline/mean_mode/{m}"] = 1.0 + rng.normal(0, 1e-3, 5)
        old, new = base.copy(), base.copy()
        calibrated = run.level_of(variant) > 20
        for c, value in counts.items():
            old[f"{P}/{c}"] = value
            for family in (P, *(f"{P}/{f}" for f in BESIDE.values())):
                new[f"{family}/{c}"] = value
        for m in metrics:
            k = 0.70 + rng.normal(0, 1e-3, 5)
            old[f"impute/masked/{m}"] = new[f"impute/masked/induced_checkpoint/{m}"] = k + 0.1
            new[f"impute/masked/{m}"], new[f"{P}/{m}"] = k + 0.2, k + 0.03
            new[f"{P}/induced_checkpoint/{m}"], new[f"{P}/induced_checkpoint_calibrated/{m}"] = k, k - 0.01
            old[f"{P}/{m}"] = k - 0.01 if calibrated else k
            if calibrated:
                old[f"{P}/uncalibrated/{m}"] = k
        hyper: dict[str, object] = {"DECODE_PATIENCE": 0, "LAYERS": 2, "EPOCHS_DECODE": 450}
        for directory, frame, resolved in (
                (run.recorded_state(variant) / "results" / f"{variant}_s{seed}_K", old,
                 {**hyper, "DECODE_CHECKPOINT": "induced", "DECODE_CALIBRATION": "gaps" if calibrated else "none"}),
                (run.cell_dir(variant, seed), new, {**hyper, "DECODE_CHECKPOINT": "loss", "DECODE_CALIBRATION": "none", "DECODE_HUBER_DELTA": 0.0})):
            (directory / variant / "r" / "metrics").mkdir(parents=True, exist_ok=True)
            frame.to_csv(directory / variant / "r" / "metrics" / "raw_fold_metrics.csv", index=False)
            (directory / variant / "r" / "metrics" / "cv_summary.json").write_text("{}")
            (directory / variant / "r" / "hyperparameters.json").write_text(json.dumps(resolved))


def _freeze_selftest(directory: Path) -> None:
    """``frozen`` on a scratch repository: the one accepted case and each refusal."""
    repo = directory / "repo"
    (repo / "scripts" / "experiments").mkdir(parents=True)
    script = repo / ESTIMATOR

    def git(*args: str) -> str:
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    script.write_text("A = 1\n")
    imported = repo / BOUND[0]
    imported.write_text("B = 1\n")
    git("add", "-A")
    git("commit", "-qm", "0a")
    commit, blob = git("rev-parse", "HEAD"), git("rev-parse", f"HEAD:{ESTIMATOR}")
    line = f"FREEZE 0a commit {commit}, h_estimator_report.py blob {blob}\n"

    def refuses(text: str) -> bool:
        try:
            frozen(text, repo)
        except SystemExit:
            return True
        return False

    assert frozen("amendment\n" + line, repo) == (commit, blob)
    assert refuses("no amendment yet\n") and refuses(line + line.replace(blob, "0" * 40))
    assert refuses(line.replace(blob, "0" * 40)) and refuses(line.replace(commit, "0" * 40))
    imported.write_text("B = 2\n")  # one of 0a's imports moved since the frozen commit
    assert refuses(line)
    imported.write_text("B = 1\n")
    assert frozen(line, repo) == (commit, blob)
    script.write_text("A = 2\n")  # edited after the freeze, uncommitted, then committed
    assert refuses(line)
    git("commit", "-qam", "later")
    assert refuses(line)
    later, later_blob = git("rev-parse", "HEAD"), git("rev-parse", f"HEAD:{ESTIMATOR}")
    assert refuses(f"FREEZE 0a commit {later}, h_estimator_report.py blob {later_blob}\n")  # in history, blob matches, did not add it
    assert lost("LOST gas-drift_80nan seed 42\nLOST splice_60nan seed 7025\n  LOST x_20nan seed 1\n") == {("gas-drift_80nan", 42), ("splice_60nan", 7025)}


def _rule_selftest() -> None:
    """The ticket's numbers."""
    assert {n: threshold(n) for n in (48, 36, 13, 12, 9, 4, 3, 1)} == {48: 39, 36: 28, 13: 9, 12: 8, 9: 5, 4: 1, 3: 1, 1: -1}
    assert [threshold(n) for n in range(2, 14)] == [0, 1, 1, 2, 3, 4, 5, 5, 6, 7, 8, 9]  # the reduced-n table for gas-drift
    assert [round(float(binom.cdf(threshold(n), n, 0.9)), 3) for n in (48, 36, 13, 9)] == [0.046, 0.024, 0.034, 0.008]
    assert [round(clustered_power([4] * 12, p), 3) for p in (0.9, 0.8, 0.7)] == [0.027, 0.496, 0.928]
    assert [round(clustered_power([3] * 12, p), 3) for p in (0.9, 0.8, 0.7)] == [0.023, 0.377, 0.833]
    assert round(1 - (1 - clustered_power([4] * 12, 0.9)) * (1 - float(binom.cdf(9, 13, 0.9))), 3) == 0.060
    assert [round(lower(n, n), 3) for n in (48, 36, 13, 9)] == [0.939, 0.92, 0.794, 0.717]
    assert clustered([1.0] * 12)[2:] == (False, None) and clustered([0.75] * 12)[2] and clustered([1.0] * 11 + [0.0])[2] is False
    assert clustered([1.0] * 8 + [0.5] * 4)[2] is False and clustered([1.0] * 6 + [0.5] * 6)[2] is True
    # not monotone in hits (ticket 106): one more covered run can turn "not refuted" into "refuted", as SE shrinks
    assert not clustered([0.0] + [0.75] * 7 + [1.0] * 4)[2] and clustered([0.25] + [0.75] * 7 + [1.0] * 4)[2]  # 37, then 38 of 48
    assert not clustered([0.0] + [1 / 3] * 2 + [2 / 3] * 3 + [1.0] * 6)[2] and clustered([1 / 3] * 3 + [2 / 3] * 3 + [1.0] * 6)[2]  # 26, 27 of 36
    # a whole table lost: the rule runs on 11 tables (t with 10 degrees of freedom)
    assert 0 < clustered_power([4] * 11, 0.9) < 0.05 and abs(clustered_power([4] * 11 + [3], 0.9) - clustered_power([4] * 12, 0.9)) < 0.02

    def hits(target: str, misses: Mapping[tuple[str, str], int]) -> list[Hit]:
        """Every planned sentinel of a target, the first ``misses[line, table]`` runs of a table uncovered."""
        levels = TARGETS[target]
        plan = [("new tables", t, "gorgona8" if run.study_of(f"{t}_20nan") == "E197" else "medusa", lv) for t in run.NEW_TABLES for lv in levels]
        plan += [("gas-drift", "gas-drift", "gorgona8", lv) for lv in levels]
        plan += [("gas-drift", "gas-drift", "medusa", lv) for lv in levels if lv < 80 for _ in range(3)]  # E215's SQ by level
        plan += [("biodeg (beside)", "biodeg", "gorgona8", lv) for lv in levels for _ in range(3)]
        out: list[Hit] = []
        seen: dict[tuple[str, str], int] = {}
        for line, table, host, level in plan:
            seen[(line, table)] = seen.get((line, table), 0) + 1
            out.append(Hit(line, table, level, host, seen[(line, table)] > misses.get((line, table), 0), False))
        return out

    assert [len(hits(target, {})) for target in TARGETS] == [48 + 13 + 12, 36 + 9 + 9]
    quiet = contextlib.redirect_stdout(io.StringIO())
    with quiet:
        assert report({target: hits(target, {}) for target in TARGETS}) == {"K": "not refuted", "KC": "not refuted"}
        half = {("new tables", t): 2 for t in run.NEW_TABLES[:6]}  # six tables missed twice each
        assert report({target: hits(target, half) for target in TARGETS}) == {"K": "refuted", "KC": "refuted"}
        whole = {("new tables", t): 4 for t in run.NEW_TABLES[:3]}  # three tables missed whole: the clustered rule does not refute
        assert report({target: hits(target, whole) for target in TARGETS})["K"] == "not refuted"
        gas = {("gas-drift", "gas-drift"): 4}  # 9 of 13 and 5 of 9: both at the threshold
        assert report({target: hits(target, gas) for target in TARGETS}) == {"K": "refuted", "KC": "refuted"}
        beside = {("biodeg (beside)", "biodeg"): 12}  # beside lines never call
        assert report({target: hits(target, beside) for target in TARGETS}) == {"K": "not refuted", "KC": "not refuted"}
    # the arithmetic of ``flags`` with a stand-in for 0a's script: one sentinel inside its band, one outside, one beyond x
    @dataclass(frozen=True)
    class U:
        table: str
        level: int
        x: float
        y: float

    def procedure(train: Sequence[U], levels: Sequence[int]) -> tuple[np.ndarray[Any, Any], dict[int, float]]:
        assert all(u.table != "held" for u in train)  # TEST_ONLY never trains
        return np.array([0.01 * level / 20 for level in levels] + [0.2]), {level: 0.005 for level in levels}

    def design(units: Sequence[U], levels: Sequence[int]) -> np.ndarray[Any, Any]:
        return np.array([[float(u.level == level) for level in levels] + [u.x] for u in units])

    # which sentinels a read takes: LOST lines reach this study's cells, E215's SQ runs and E217's runs alike
    def sources(units: Sequence[tuple[str, int]], experiment: str) -> list[Any]:
        return [SimpleNamespace(run=SimpleNamespace(variant=v, seed=sd), tags={"experiment": experiment}) for v, sd in units]

    own = sources([(v, sd) for v, sd, _ in expected_units(set())], run.EXPERIMENT)
    paid = sources([(f"gas-drift_{lv}nan", sd) for lv in (20, 40, 60) for sd in (7346, 3918, 5207)], PAID[0])
    e217 = sources([(f"biodeg_{lv}nan", sd) for lv in run.LEVELS for sd in (1123, 5813, 2917)], BIODEG[0])
    gone = {(own[0].run.variant, own[0].run.seed), ("gas-drift_60nan", 5207), ("biodeg_80nan", 1123)}
    assert [len([1 for _, line in chosen(own, paid, e217, skip) if line == which]) for skip in (set(), gone)
            for which in ("new tables", "gas-drift", "biodeg (beside)")] == [len(own) - 4 * (run.MACHINE == "gorgona8"), 9 + 4 * (run.MACHINE == "gorgona8"), 12,
                                                                             len(own) - 4 * (run.MACHINE == "gorgona8") - 1, 8 + 4 * (run.MACHINE == "gorgona8"), 11]
    try:
        chosen(own[1:], paid, e217, set())
    except AssertionError:
        pass
    else:
        raise AssertionError("a missing cell not declared lost passed")
    stand_in = SimpleNamespace(TEST_ONLY=("held",), procedure=procedure, design=design)
    pool = {target: [U("a", lv, 0.1, 0.0), U("b", lv, 0.5, 0.0), U("held", lv, 0.9, 0.0)] for target, levels in TARGETS.items() for lv in levels[:1]}
    sentinels = [("new tables", "medusa", {"K": U("t", 40, 0.3, 0.02 + 0.06 + 0.004), "KC": U("t", 40, 0.3, 0.02 + 0.06 + 0.006)}),
                 ("gas-drift", "gorgona8", {"K": U("g", 20, 0.8, 0.01 + 0.16)})]
    got = flags(stand_in, pool, sentinels)
    assert [(x.covered, x.outside) for x in got["K"]] == [(True, False), (True, True)] and [(x.covered, x.outside) for x in got["KC"]] == [(False, False)]
    printed = io.StringIO()
    with contextlib.redirect_stdout(printed):
        report({target: hits(target, {}) for target in TARGETS})
    out = printed.getvalue()
    assert "48 of 48" in out and "13 of 13" in out and re.findall(r"call: (\w+(?: \w+)?) \(", out) == ["not refuted"] * 4, out


def selftest() -> None:
    """The rule's numbers, the freeze's refusals, and the checks and the gate on fabricated runs, an all-categorical
    table among them; no real run is opened and 0a's script is never imported."""
    _rule_selftest()
    kept = run.STATE, run.RECORDED_ROOT
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        _freeze_selftest(root)
        run.STATE, run.RECORDED_ROOT = root / "state", root / "recorded"
        picked = [(v, s) for v, s in run.UNITS[run.MACHINE] if run.table_of(v) in ("tic-tac-toe", "splice", "climate-model-simulation-crashes", "diabetes")
                  and run.level_of(v) in (20, 40)]
        assert len(picked) == 4 and any(run.table_of(v) in ("tic-tac-toe", "splice") for v, _ in picked)
        fabricate(root, picked)
        # the read's byte check between the artifact's fold table and the checked copy
        checked = placed(picked[2][0], picked[2][1], run.MACHINE)[0] / "metrics" / "raw_fold_metrics.csv"
        (root / "artifact" / "metrics").mkdir(parents=True)
        (root / "artifact" / "metrics" / "raw_fold_metrics.csv").write_bytes(checked.read_bytes())
        stand = SimpleNamespace(run=SimpleNamespace(variant=picked[2][0], seed=picked[2][1], uri=(root / "artifact").as_uri()),
                                tags={"experiment": run.EXPERIMENT})
        same_copies([stand])
        (root / "artifact" / "metrics" / "raw_fold_metrics.csv").write_bytes(checked.read_bytes() + b"\n")
        try:
            same_copies([stand])
        except AssertionError:
            pass
        else:
            raise AssertionError("a changed artifact fold table passed")
        with contextlib.redirect_stdout(io.StringIO()):
            assert len(checks(partial=True, store=False)) == 4
            results = gate()
            assert all(found == [True] * (2 if "KC" in check else 4) for check, found in results.items()), results
            try:
                checks(partial=False, store=False)
            except SystemExit as stop:
                assert "finished runs" in str(stop.code)
            else:
                raise AssertionError("an incomplete study passed the full checks")
        moved = next((root / "state" / "results").glob(f"{picked[1][0]}_s{picked[1][1]}_*/*/r/metrics/raw_fold_metrics.csv"))
        pd.read_csv(moved).assign(**{EPOCHS["loss"]: 201}).to_csv(moved, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            assert [found.count(False) for found in gate().values()][:4] == [1, 1, 0, 0]  # the loss epoch, exactly and within 1e-9
        nulled = next((root / "state" / "results").glob(f"{picked[0][0]}_s{picked[0][1]}_*/*/r/metrics/raw_fold_metrics.csv"))
        pd.read_csv(nulled).assign(**{f"{P}/{BESIDE['KC']}/impute_score": np.nan}).to_csv(nulled, index=False)
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                checks(partial=True, store=False)
            except AssertionError:
                pass
            else:
                raise AssertionError("a null passed the checks")
    run.STATE, run.RECORDED_ROOT = kept
    assert sys.modules.get("scripts.experiments.h_estimator_report") is None  # never imported (or blocked by a test)
    print("selftest passed: thresholds, clustered rule (with its non-monotone pair), power and lower bounds as ticket 106 prints them; "
          "the calls on fabricated flags; the LOST lines over own, SQ and biodeg runs; the artifact-against-copy byte check; the freeze's accepted cases and its refusals; the checks and the gate on 4 fabricated cells "
          f"({', '.join(v for v, _ in picked)}), failing on a moved epoch and on a null; 0a's script never imported")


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

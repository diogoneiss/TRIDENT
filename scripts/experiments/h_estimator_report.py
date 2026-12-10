"""E220's one read (docs/tickets/imputation-protocol/107-h-estimator.md, plan 2026-12-09 step 0a): can the default
decoder's H be predicted from the K (and, from 40nan, the KC) of the same run, with the table left out of the fit?

    uv run --python 3.11 python -B scripts/experiments/h_estimator_report.py --selftest
    uv run --python 3.11 python -B scripts/experiments/h_estimator_report.py --checks   # no score
    uv run --python 3.11 python -B scripts/experiments/h_estimator_report.py --runs     # no score: one line per pooled run
    uv run --python 3.11 python -B scripts/experiments/h_estimator_report.py            # the read

Read-only on the store; trains nothing. The pool is the finished runs of ``EXPERIMENTS`` that hold K and H of one
trajectory, on an original MCAR file, whose resolved configuration is what a plain run of the variant resolves today
(the readout flags apart), one run per variant and seed. A unit is one run: y = the five folds' mean of H − K (or
H − KC) on induced ``impute_score``, x = the folds' mean distance between the loss and the induced checkpoint epochs,
as a share of the decode epochs. The estimator is least squares of y on one intercept per missing level and x. Its 90%
band at a level is the finite-sample quantile of the absolute residuals of each training table predicted without
itself. The read holds each table out of that whole procedure and prints, per level, how many of its runs fall inside
the band, and per target the call: refuted when any level's covered count is at or below its binomial threshold
(``thresholds``). Then the width criterion per level (``width``): the half-width Step 2 would use against 1% of the
pool's mean reference readout. Run from the checkout root.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sqlite3
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import beta, binom

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import report_common as rc  # noqa: E402
from src.training import config  # noqa: E402
from src.training.types import Hyperparameters, task_defaults  # noqa: E402

EXPERIMENTS = (  # every tag whose runs log K and H of one trajectory (survey of 2026-12-09); the filters below choose among them
    "selection-2026-10-03", "selection-replication-2026-10-04", "deployable-checkpoint-2026-10-17", "confirmation-2026-10-17",
    "mnar-smoke-2026-10-17", "mnar-family-2026-10-17", "deployable-calibration-2026-10-18", "encoder-levers-2026-10-19",
    "default-refresh-2026-10-20", "frozen-encoder-2026-10-20", "large-encoder-2026-10-21", "mcar-draws-2026-10-22",
    "mar-smoke-2026-10-22", "mar-family-2026-10-22", "mar-propensity-2026-10-22", "null-gaps-2026-10-23",
    "remask-ensemble-2026-10-24", "remask-development-2026-10-25", "spread-mechanisms-2026-10-27", "adr36-thesis-2026-11-01",
    "adr36-thesis-g8-2026-11-01", "adr37-thesis-pre-2026-11-03",
)
ROLES = {"kr-vs-kp": "development", "spambase": "development", "credit-g": "development", "vehicle": "development", "kc2": "development",
         "pendigits": "development", "letter": "development", "electricity": "development", "biodeg": "confirmation"}  # ADR 0026
TEST_ONLY: tuple[str, ...] = ("biodeg",)  # held out and counted like any table, never on a training side (ADR 0026 decision 3)
SEED_SETS = ((101, 202, 303), (42, 7, 13), (404, 505, 606), (707, 808, 909), (111, 222, 333), (1001, 2002, 3003))
TARGETS = {"K": (20, 40, 60, 80), "KC": (40, 60, 80)}  # the readout H is predicted from, and its levels
READOUT = ("DECODE_CHECKPOINT", "DECODE_CALIBRATION")  # choose what is scored, not what is trained (DECODE_PATIENCE is 0)
P = "impute/induced"
EXPECTED = {  # (decode_checkpoint, decode_calibration) -> the columns holding H, K and KC; written out, then checked against report_common
    ("loss", "none"): (f"{P}/impute_score", f"{P}/induced_checkpoint/impute_score", f"{P}/induced_checkpoint_calibrated/impute_score"),
    ("induced", "none"): (f"{P}/loss_checkpoint/impute_score", f"{P}/impute_score", f"{P}/calibrated/impute_score"),
    ("induced", "gaps"): (f"{P}/loss_checkpoint/impute_score", f"{P}/uncalibrated/impute_score", f"{P}/impute_score"),
}
EPOCHS = ("decode/loss_checkpoint_epoch", "decode/induced_checkpoint_epoch")
MIN_RESIDUALS = 19  # from here the band's rank lies below the largest residual
POOL_SHA = "c7fa38a045488bc0"  # sha256 of the pooled run ids, fixed with the ticket; the read refuses another pool
ALPHA = 0.05  # a target's nominal size, split evenly over its levels
POWER_AT = (0.8, 0.7, 0.5)  # true coverages at which the rule's nominal power is printed
SHARE = 0.01  # the width criterion: the 1% of the reference arm's mean that the studies pass to report_common.verdict as sesoi


@dataclass(frozen=True)
class Source:
    run: rc.Run
    uuid: str
    start: int
    tags: dict[str, str]
    params: dict[str, str]


@dataclass(frozen=True)
class Unit:
    variant: str
    seed: int
    level: int
    x: float
    y: float
    ref: float = math.nan  # the folds' mean of the target's own readout (K or KC); only the width criterion reads it

    @property
    def table(self) -> str:
        return rc.table_of(self.variant)


Result = tuple[Unit, float, float]  # a unit, its prediction and its band's half-width, both made without its table


def design(units: Sequence[Unit], levels: Sequence[int]) -> NDArray[np.float64]:
    return np.array([[float(u.level == level) for level in levels] + [u.x] for u in units], dtype=float).reshape(len(units), len(levels) + 1)


def fit(units: Sequence[Unit], levels: Sequence[int]) -> NDArray[np.float64]:
    x = design(units, levels)
    assert x[:, :-1].sum(axis=0).min() > 0, "a level has no unit on a training side"
    return np.asarray(np.linalg.lstsq(x, np.array([u.y for u in units]), rcond=None)[0], dtype=float)


def band(residuals: Sequence[float]) -> float:
    """The finite-sample 90% half-width: the ceil(0.9 (n + 1))-th smallest absolute residual; unbounded below nine."""
    rank = -(-9 * (len(residuals) + 1) // 10)
    return float(np.sort(np.abs(residuals))[rank - 1]) if rank <= len(residuals) else math.inf


def procedure(train: Sequence[Unit], levels: Sequence[int]) -> tuple[NDArray[np.float64], dict[int, float]]:
    """What a later step would deploy: the fit on every training table, and per level the band of the residuals of each
    training table predicted without itself."""
    residuals: dict[int, list[float]] = {level: [] for level in levels}
    for table in sorted({u.table for u in train}):
        inside = [u for u in train if u.table == table]
        for u, p in zip(inside, design(inside, levels) @ fit([u for u in train if u.table != table], levels)):
            residuals[u.level].append(u.y - float(p))
    return fit(train, levels), {level: band(found) for level, found in residuals.items()}


def held_out(units: Sequence[Unit], levels: Sequence[int], test_only: Sequence[str] = TEST_ONLY) -> list[Result]:
    """Each table in turn plays the new table: nothing of it reaches its own prediction or band."""
    results: list[Result] = []
    for table in sorted({u.table for u in units}):
        coefficients, widths = procedure([u for u in units if u.table != table and u.table not in test_only], levels)
        mine = [u for u in units if u.table == table]
        results += [(u, float(p), widths[u.level]) for u, p in zip(mine, design(mine, levels) @ coefficients)]
    return results


def coverage(results: Sequence[Result]) -> dict[int, tuple[int, int]]:
    """Per level: the units inside their band, and the units."""
    found: dict[int, tuple[int, int]] = {}
    for u, p, width in results:
        hit, n = found.get(u.level, (0, 0))
        found[u.level] = (hit + int(abs(u.y - p) <= width), n + 1)
    return dict(sorted(found.items()))


def thresholds(counts: Mapping[int, int]) -> dict[int, int]:
    """Per level of n runs, the largest covered count k with P(Bin(n, 0.9) <= k) <= ALPHA / levels; -1 when there is
    none, so that level cannot refute."""
    alpha = ALPHA / len(counts)
    return {level: max((k for k in range(n + 1) if binom.cdf(k, n, 0.9) <= alpha), default=-1) for level, n in counts.items()}


def refuted_chance(counts: Mapping[int, int], coverage_: float) -> float:
    """The nominal chance that the target is refuted when every level's true coverage is ``coverage_``, runs taken as
    independent: the size at 0.9, the power below it."""
    cut = thresholds(counts)
    return 1.0 - float(np.prod([1.0 - float(binom.cdf(cut[level], n, coverage_)) for level, n in counts.items()]))


def call(found: Mapping[int, tuple[int, int]]) -> str:
    """The user's rule (2026-12-10): refuted when any level's covered count is at or below its threshold."""
    cut = thresholds({level: n for level, (_, n) in found.items()})
    return "refuted" if any(hit <= cut[level] for level, (hit, _) in found.items()) else "not refuted"


def lower_bound(hit: int, n: int) -> float:
    """The one-sided 95% Clopper-Pearson lower bound of a coverage of hit in n."""
    return float(beta.ppf(0.05, hit, n - hit + 1)) if hit > 0 else 0.0


def width(widths: Mapping[int, float], units: Sequence[Unit]) -> dict[int, tuple[bool, float, float]]:
    """The width criterion per level: (met, the half-width, SHARE of the mean reference readout over ``units`` at that
    level). Met when the half-width is at most that share; an unbounded half-width is never met."""
    found = {}
    for level, half in widths.items():
        limit = SHARE * float(np.mean([u.ref for u in units if u.level == level]))
        found[level] = (bool(half <= limit), half, limit)
    return found


def column(calls: Mapping[str, str], met: Mapping[str, Mapping[int, bool]]) -> dict[int, str]:
    """Which estimate Step 2's column may use per level, on 0a's side only (ticket 107, "Step 2's column", adds E219's calls).
    H from K wherever it is not refuted (one estimator for every level, and its width decides); H from KC only where H
    from K is refuted; a level failing its target's width gets no column."""
    if calls["K"] == "not refuted":
        return {level: "K" if met["K"][level] else "none" for level in TARGETS["K"]}
    return {level: "KC" if calls["KC"] == "not refuted" and level in TARGETS["KC"] and met["KC"][level] else "none" for level in TARGETS["K"]}


def report_lines(units: Mapping[str, Sequence[Unit]]) -> list[str]:
    """Every line of the read, built before the first is printed: per target the coverage by level, the call with its
    thresholds, size, power and bounds, then the width criterion; last, the column each level may carry."""
    lines, calls, met = [], {}, {}
    for target, levels in TARGETS.items():
        results = held_out(units[target], levels)
        found = coverage(results)
        assert set(found) == set(levels) and all(math.isfinite(half) for _, _, half in results), target
        counts = {level: n for level, (_, n) in found.items()}
        cut = thresholds(counts)
        calls[target] = call(found)
        lines.append(f"\nH from {target}, 90% band, table left out, unit one run -> {calls[target]}")
        lines += [f"  {level}nan: {hit} of {n} covered ({100 * hit / n:.1f}%); refuted at <= {cut[level]}; "
                  f"one-sided 95% Clopper-Pearson lower bound {lower_bound(hit, n):.3f}" for level, (hit, n) in found.items()]
        lines.append(f"  rule: refuted when any level is at or below its threshold (alpha {ALPHA} / {len(levels)} levels); nominal size "
                     f"{refuted_chance(counts, 0.9):.3f}; nominal power, P(refuted) at true coverage "
                     + " / ".join(f"{q:.0%}" for q in POWER_AT) + ": " + " / ".join(f"{refuted_chance(counts, q):.3f}" for q in POWER_AT))
        training = [u for u in units[target] if u.table not in TEST_ONLY]  # Step 2's band and its reference: every training table
        _, halves = procedure(training, levels)
        criterion = width(halves, training)
        met[target] = {level: ok for level, (ok, _, _) in criterion.items()}
        lines.append(f"  width (Step 2's half-width, fitted on every training table, against {SHARE:.0%} of the training tables' mean {target}): "
                     + "; ".join(f"{level}nan {'met' if ok else 'not met'}, {half:.5f} against {limit:.5f}" for level, (ok, half, limit) in criterion.items()))
    lines.append("\nStep 2's estimated H column on 0a's side only (E219's calls also decide: ticket 107, 'Step 2's column'): "
                 + "; ".join(f"{level}nan {'none' if which == 'none' else 'from ' + which}" for level, which in column(calls, met).items()))
    lines.append("(refuted or not refuted, never passed; an estimate is a labelled column with its band, never a verdict)")
    return lines


def seed_set(seed: int) -> tuple[int, ...]:
    return next(triple for triple in SEED_SETS if seed in triple)


def measure(source: Source, frame: pd.DataFrame) -> dict[str, Unit]:
    """A run's units, one per target it carries, after asserting that each readout sits where the ticket says (no score
    in any message)."""
    who = f"{source.uuid} {source.run.variant} seed {source.run.seed}"
    kind = (source.tags["decode_checkpoint"], source.tags["decode_calibration"])
    assert kind in EXPECTED and source.run.decode_checkpoint == kind[0], who
    assert source.params.get("DECODE_CHECKPOINT", kind[0]) == kind[0] and source.params.get("DECODE_CALIBRATION", kind[1]) == kind[1], who
    assert source.params["DECODE_PATIENCE"] == "0" and source.tags["decode_patience"] == "0" and "decode/epochs_trained" not in frame, who
    assert len(frame) == 5 and frame[list(EPOCHS)].notna().all().all(), who
    assert (f"{P}/uncalibrated/impute_score" in frame) == (kind == ("induced", "gaps")), who
    keys = dict(zip(("H", "K", "KC"), EXPECTED[kind]))
    level = int(source.run.variant.rsplit("_", 1)[1][:-3])
    if keys["KC"] not in frame or level < 40:
        del keys["KC"]
    for readout, key in keys.items():
        assert rc.readout_key(frame.columns, kind[0], readout, "induced", "impute_score") == key, who
        for cells in ("n_num_cells", "n_cat_cells"):  # the same scored cells as H's, fold by fold
            assert frame[key.replace("impute_score", cells)].equals(frame[keys["H"].replace("impute_score", cells)]), who
    epochs = frame[list(EPOCHS)].to_numpy(dtype=float)
    x = float(np.abs(epochs[:, 0] - epochs[:, 1]).mean()) / float(source.params["EPOCHS_DECODE"])
    assert 0 <= x <= 1, who
    h = frame[keys["H"]].to_numpy(dtype=float)
    return {target: Unit(source.run.variant, source.run.seed, level, x, float((h - frame[keys[target]].to_numpy(dtype=float)).mean()),
                         float(frame[keys[target]].to_numpy(dtype=float).mean()))
            for target in TARGETS if target in keys}


def sources() -> list[Source]:
    store = sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)
    found = []
    for experiment in EXPERIMENTS:
        for run in [run for runs in rc.parents(experiment).values() for run in runs]:
            uuid, start = store.execute("select run_uuid, start_time from runs where artifact_uri = ?", (run.uri,)).fetchone()
            tags = dict(store.execute("select key, value from tags where run_uuid = ?", (uuid,)))
            assert tags["run_role"] == "parent" and tags["is_mirror"] == "false" and tags["task"] == "imputation", uuid
            found.append(Source(run, str(uuid), int(start), tags, dict(store.execute("select key, value from params where run_uuid = ?", (uuid,)))))
    return found


_TODAY: dict[str, dict[str, object]] = {}
_CODE = config.complete_configuration(Hyperparameters.from_mapping(task_defaults("imputation")), "imputation")


def off_default(source: Source) -> list[str]:
    """The keys on which the run did not train what a plain run of its variant resolves today. A key the run does not
    log did not exist when it trained: it counts as the code's default of today."""
    variant = source.run.variant
    if variant not in _TODAY:
        values, _ = config.load_hyperparameters(argparse.Namespace(task="imputation", dataset_name=variant))
        _TODAY[variant] = config.complete_configuration(values, "imputation")
    keys = []
    for key, value in _TODAY[variant].items():
        mine = source.params.get(key, source.tags.get(key.lower(), str(_CODE[key])))
        try:
            same = float(mine) == float(str(value))
        except ValueError:
            same = mine == str(value)
        if not same and key not in READOUT:
            keys.append(key)
    return keys


def pick(runs: Sequence[tuple[Source, dict[str, Unit]]]) -> tuple[Source, dict[str, Unit]]:
    """One run per variant and seed: one carrying every target of its level before one that does not, then the latest."""
    return max(runs, key=lambda item: (len(item[1]), item[0].start))


def pool(show: bool, each: bool = False) -> dict[str, list[Unit]]:
    """The pooled units by target, every source run asserted; prints counts, tags, keys and equalities, never a score."""
    every = sources()
    mcar = [s for s in every if re.fullmatch(r"[a-z0-9-]+_\d+nan", s.run.variant)]
    default = [s for s in mcar if not off_default(s)]
    measured: dict[tuple[str, int], list[tuple[Source, dict[str, Unit]]]] = {}
    for source in default:
        assert rc.table_of(source.run.variant) in ROLES and seed_set(source.run.seed), source.uuid
        measured.setdefault((source.run.variant, source.run.seed), []).append((source, measure(source, rc.fold_table(source.run))))
    kept = {key: pick(runs) for key, runs in measured.items()}
    sha = hashlib.sha256("\n".join(sorted(source.uuid for source, _ in kept.values())).encode()).hexdigest()[:16]
    assert sha == POOL_SHA, f"the pool is not the ticket's: {sha}"
    units = {target: [found[target] for _, found in kept.values() if target in found] for target in TARGETS}
    for target, levels in TARGETS.items():
        for table in ROLES:  # every band of the read rests on enough residuals
            train = Counter(u.level for u in units[target] if u.table != table and u.table not in TEST_ONLY)
            assert min(train[level] for level in levels) >= MIN_RESIDUALS, (target, table)
    # the read's whole path on the real runs with every score replaced by a constant, the lines discarded: it cannot stop half
    # printed; and the real y and reference means are finite (asserted, never shown), so the constants stand for them
    assert all(math.isfinite(u.y) and math.isfinite(u.ref) for target in TARGETS for u in units[target])
    assert report_lines({target: [replace(u, y=0.0, ref=1.0) for u in units[target]] for target in TARGETS})
    if each:
        for source, found in sorted(kept.values(), key=lambda item: (item[0].run.variant, item[0].run.seed)):
            kind = (source.tags["decode_checkpoint"], source.tags["decode_calibration"])
            print(source.uuid, source.tags["mlflow.runName"], source.tags["experiment"], source.tags.get("arm", "-"), source.run.variant, source.run.seed,
                  source.tags["host"], *kind, *(key.removeprefix(P + "/") for key, target in zip(EXPECTED[kind], ("H", "K", "KC")) if target in ("H", *found)), sep=" | ")
    if show:
        _show(every, mcar, default, measured, kept, units, sha)
    return units


def _show(every: list[Source], mcar: list[Source], default: list[Source], measured: dict[tuple[str, int], list[tuple[Source, dict[str, Unit]]]],
          kept: dict[tuple[str, int], tuple[Source, dict[str, Unit]]], units: dict[str, list[Unit]], sha: str) -> None:
    print(f"candidates: {len(every)} finished source parents under {len(EXPERIMENTS)} experiment tags; on an original MCAR file {len(mcar)}; "
          f"of those on today's default for the variant {len(default)}; one per variant and seed {len(kept)} (pool sha256 {sha})")
    print("  off today's default, by key (a run can count under several):", dict(Counter(key for s in mcar for key in off_default(s)).most_common()))
    print("  keys a default run does not log (runs), taken as the code default of today:",
          dict(Counter(key for s in default for key in _CODE if key not in s.params and key.lower() not in s.tags).most_common()))
    print("  DECODE_PATIENCE 0, five folds, both epoch columns, H, K and KC in the expected columns on the same cells: asserted on every one of the", len(default))
    print("  y and the reference readout's mean finite on every pooled unit, and the read's path run on constants in their place: asserted")
    same: Counter[tuple[str, str, str]] = Counter()
    for runs in measured.values():
        ordered = sorted(runs, key=lambda item: item[0].start)
        for (a, _), (b, _) in zip(ordered, ordered[1:]):
            fa, fb = rc.fold_table(a.run), rc.fold_table(b.run)
            ka, kb = (EXPECTED[(s.tags["decode_checkpoint"], s.tags["decode_calibration"])] for s in (a, b))
            mixed = "one H-headline, one K-headline" if a.run.decode_checkpoint != b.run.decode_checkpoint else "same headline"
            where = "same machine and torch" if (a.tags["host"], a.tags["torch_version"]) == (b.tags["host"], b.tags["torch_version"]) else "other machine or torch"
            same[(where, mixed, "pairs")] += 1
            same[(where, mixed, "both epochs equal on five folds")] += int(fa[list(EPOCHS)].equals(fb[list(EPOCHS)]))
            same[(where, mixed, "H and K equal on five folds")] += int(all(np.array_equal(fa[x].to_numpy(), fb[y].to_numpy()) for x, y in zip(ka[:2], kb[:2])))
    print("  runs of one variant and seed, consecutive pairs (equalities only):")
    for (where, mixed, what), n in same.items():
        print(f"    {where}, {mixed}: {what} {n}")
    print("  pooled runs by experiment | arm | decode_checkpoint | decode_calibration | H | K | KC (from 40nan) | runs | host | torch")
    groups = Counter((s.tags["experiment"], s.tags.get("arm", "-"), s.tags["decode_checkpoint"], s.tags["decode_calibration"],
                      *(key.removeprefix(P + "/") for key in EXPECTED[(s.tags["decode_checkpoint"], s.tags["decode_calibration"])]),
                      s.tags["host"], s.tags["torch_version"]) for s, _ in kept.values())
    for (*head, host, torch), n in sorted(groups.items()):
        print("    " + " | ".join([*head, str(n), host, torch]))
    for target, levels in TARGETS.items():
        print(f"  H from {target}: {len(units[target])} runs")
        counts = {level: sum(u.level == level for u in units[target]) for level in levels}
        cut, plan = thresholds(counts), 1.0
        for level in levels:
            at = [u for u in units[target] if u.level == level]
            headline = Counter(kept[(u.variant, u.seed)][0].run.decode_checkpoint for u in at)
            before = Counter(s.run.decode_checkpoint for runs in measured.values() for s, found in runs if target in found and found[target].level == level)
            sets = Counter((u.variant, seed_set(u.seed)) for u in at)
            train = [sum(u.table != table and u.table not in TEST_ONLY for u in at) for table in ROLES]
            plan *= float(binom.sf(-(-17 * len(at) // 20) - 1, len(at), 0.9))  # the plan's "at least 85%" met at this level
            print(f"    {level}nan: {len(at)} runs, {len({u.variant for u in at})} variants, {len({u.table for u in at})} tables; "
                  f"K-headline with H beside {headline['induced']}, H-headline with K beside {headline['loss']} "
                  f"(before one per variant and seed: {before['induced']} and {before['loss']}); complete three-seed sets {sum(n == 3 for n in sets.values())}; "
                  f"residuals behind a band {min(train)} to {max(train)}; by table "
                  + ", ".join(f"{table} {sum(u.table == table for u in at)}" for table in ROLES)
                  + f"; refuted at <= {cut[level]} of {len(at)} (nominal size at this level {float(binom.cdf(cut[level], len(at), 0.9)):.4f}; "
                  f"all covered gives a Clopper-Pearson lower bound {lower_bound(len(at), len(at)):.3f})")
        print(f"    the rule, exact 90% band, independent runs (nominal): refuted with probability {refuted_chance(counts, 0.9):.4f}; "
              f"P(refuted) at true coverage " + " / ".join(f"{q:.0%}" for q in POWER_AT) + ": "
              + " / ".join(f"{refuted_chance(counts, q):.3f}" for q in POWER_AT)
              + f"; the plan's rule (at least 85% at every level) would fail it with probability {1 - plan:.3f}")
    with_all = {level: sum(u.level == level for u in units["K"]) for level in TARGETS["K"]}
    print(f"  training sides hold no run of {TEST_ONLY} (ADR 0026); with it they would hold up to {with_all} runs by level, "
          f"without it {({level: sum(u.level == level and u.table not in TEST_ONLY for u in units['K']) for level in TARGETS['K']})}")
    print("  tables:", ", ".join(f"{table} {role}" for table, role in ROLES.items()))
    print("checks passed")


def read() -> None:
    print("\n".join(report_lines(pool(show=True))))


def selftest() -> None:
    rng = np.random.default_rng(0)
    levels, spread = TARGETS["K"], {20: 0.01, 40: 0.01, 60: 0.03, 80: 0.05}

    def synthetic(tables: int, per: int, noise: float) -> list[Unit]:
        """y = 0.01 level / 20 + 0.2 x + noise growing with the level; the known answer of every assert below."""
        return [Unit(f"t{t}_{level}nan", SEED_SETS[i // 3 % 6][i % 3], level, x, 0.01 * level / 20 + 0.2 * x + noise * spread[level] * float(rng.normal()))
                for t in range(tables) for level in levels for i in range(per) for x in [float(rng.uniform(0, 0.5))]]

    assert band(list(range(1, 11))) == 10 and band([-18.0, *range(1, 18), 19]) == 18 and band(list(range(8))) == math.inf
    # the rule's numbers at the draft's counts (the user's decision 2), and the plan's rule they replace
    k_counts, kc_counts = dict(zip(TARGETS["K"], (75, 39, 81, 57))), dict(zip(TARGETS["KC"], (39, 81, 57)))
    assert thresholds(k_counts) == {20: 60, 40: 29, 60: 65, 80: 45} and thresholds(kc_counts) == {40: 30, 60: 66, 80: 45}
    assert thresholds({20: 1}) == {20: -1} and thresholds({20: 0}) == {20: -1}  # too few runs to refute
    for counts, size, power in ((k_counts, 0.0265, (0.921, 1.0, 1.0)), (kc_counts, 0.0362, (0.893, 1.0, 1.0))):
        alpha = ALPHA / len(counts)
        assert all(binom.cdf(k, counts[level], 0.9) <= alpha < binom.cdf(k + 1, counts[level], 0.9) for level, k in thresholds(counts).items())
        assert round(refuted_chance(counts, 0.9), 4) == size and tuple(round(refuted_chance(counts, q), 3) for q in POWER_AT) == power
        plan = 1 - float(np.prod([binom.sf(-(-17 * n // 20) - 1, n, 0.9) for n in counts.values()]))
        assert round(plan, 2) == (0.37 if counts is k_counts else 0.32)
    # the calls on fabricated coverage: at a threshold refuted, one above not refuted, one level enough
    assert call({level: (k + 1, k_counts[level]) for level, k in thresholds(k_counts).items()}) == "not refuted"
    assert call({level: (k + (level != 40), k_counts[level]) for level, k in thresholds(k_counts).items()}) == "refuted"
    assert call({level: (n, n) for level, n in kc_counts.items()}) == "not refuted" and call({40: (30, 39), 60: (81, 81), 80: (57, 57)}) == "refuted"
    # Clopper-Pearson one-sided 95%: all covered at 48, 36, 13 and 9 runs gives 0.94, 0.92, 0.79 and 0.72 (ticket 106)
    assert [round(lower_bound(n, n), 2) for n in (48, 36, 13, 9)] == [0.94, 0.92, 0.79, 0.72] and lower_bound(0, 10) == 0.0
    assert abs(lower_bound(1, 1) - 0.05) < 1e-12 and abs(binom.sf(6, 10, lower_bound(7, 10)) - 0.05) < 1e-9  # P(X >= 7) = 5% at the bound
    exact = synthetic(5, 6, 0.0)
    assert np.allclose(fit(exact, levels), [0.01, 0.02, 0.03, 0.04, 0.2])
    assert all(abs(u.y - p) < 1e-12 and width < 1e-12 for u, p, width in held_out(exact, levels))
    many = synthetic(30, 18, 1.0)
    noisy = held_out(many, levels)  # bands per level: the spread grows fivefold and every level stays near 90%
    assert all(0.87 <= hit / n <= 0.93 for hit, n in coverage(noisy).values()) and call(coverage(noisy)) == "not refuted", coverage(noisy)
    # the width criterion, known answers: exact data have no width; a band of about 1.645 sd of the noise (0.0165, 0.0165,
    # 0.049, 0.082 by level) against 1% of a mean readout of 2.0 (0.02) is met at 20 and 40nan, not at 60 and 80nan
    assert all(ok and half < 1e-12 for ok, half, _ in width(procedure(exact, levels)[1], [replace(u, ref=1.0) for u in exact]).values())
    many = [replace(u, ref=2.0) for u in many]
    criterion = width(procedure(many, levels)[1], many)
    assert {level: ok for level, (ok, _, _) in criterion.items()} == {20: True, 40: True, 60: False, 80: False}, criterion
    assert all(abs(limit - 0.02) < 1e-12 for _, _, limit in criterion.values()) and 0.014 < criterion[20][1] < 0.019 < 0.07 < criterion[80][1] < 0.095
    assert width({20: 0.006, 40: 0.0061, 60: math.inf}, [Unit("t_20nan", 7, level, 0.0, 0.0, ref) for level in (20, 40, 60) for ref in (0.5, 0.7)]) == {
        20: (True, 0.006, 0.006), 40: (False, 0.0061, 0.006), 60: (False, math.inf, 0.006)}  # at the limit met; unbounded never
    # which column Step 2 may use (the lead's closure 8): K wherever K is not refuted, KC only where K is refuted
    yes, no = {level: True for level in TARGETS["K"]}, {level: False for level in TARGETS["K"]}
    assert column({"K": "not refuted", "KC": "not refuted"}, {"K": yes, "KC": yes}) == dict.fromkeys(TARGETS["K"], "K")
    assert column({"K": "not refuted", "KC": "not refuted"}, {"K": {**yes, 60: False}, "KC": yes}) == {20: "K", 40: "K", 60: "none", 80: "K"}
    assert column({"K": "refuted", "KC": "not refuted"}, {"K": yes, "KC": {**yes, 80: False}}) == {20: "none", 40: "KC", 60: "KC", 80: "none"}
    assert column({"K": "refuted", "KC": "refuted"}, {"K": yes, "KC": yes}) == column({"K": "not refuted", "KC": "refuted"}, {"K": no, "KC": yes}) == dict.fromkeys(TARGETS["K"], "none")
    # the read's lines end to end on synthetic runs: both targets not refuted, the column from K where the width is met
    shown = report_lines({"K": many, "KC": [u for u in many if u.level >= 40]})
    assert shown[0].endswith("-> not refuted") and shown[-2].endswith("20nan from K; 40nan from K; 60nan none; 80nan none"), shown
    # the read's wiring: biodeg (TEST_ONLY) is held out and counted but trains no band, neither the held-out ones nor
    # Step 2's; each target's width is against its own readout's mean over the training tables' runs at the level, biodeg's left out
    assert TEST_ONLY == ("biodeg",)
    bio = [replace(u, variant=f"biodeg_{u.level}nan", y=1e6, ref=7.0) for u in many if u.table == "t0"]
    wired = {"K": many + bio, "KC": [replace(u, ref=3.0) for u in many + bio if u.level >= 40]}
    shown = report_lines(wired)
    for target, levels_ in TARGETS.items():
        train = [u for u in wired[target] if u.table not in TEST_ONLY]
        hits, halves = coverage(held_out(train, levels_)), procedure(train, levels_)[1]
        for level in levels_:
            n, limit = sum(u.level == level for u in wired[target]), 0.01 * float(np.mean([u.ref for u in train if u.level == level]))
            assert any(line.startswith(f"  {level}nan: {hits[level][0]} of {n} covered") for line in shown), (target, level)
            assert any(f"training tables' mean {target}):" in line and f"{level}nan {'met' if halves[level] <= limit else 'not met'}, {halves[level]:.5f} against {limit:.5f}" in line for line in shown), (target, level)
    # the band's residuals are each table predicted without itself: ten one-run tables y = 0..9 give |9 - 4| = 5, not |9 - 4.5|
    tens = [Unit(f"t{i}_20nan", 7, 20, 0.0, float(i)) for i in range(10)]
    assert np.allclose(procedure(tens, (20,))[0], [4.5, 0.0]) and abs(procedure(tens, (20,))[1][20] - 5.0) < 1e-12
    # a held-out table reaches neither its own prediction nor its own band, and a table unlike the others is refuted
    base = synthetic(5, 9, 1.0)
    poisoned = [Unit(u.variant, u.seed, u.level, u.x, 1e6) if u.table == "t0" else u for u in base]
    clean, dirty = ([(p, width) for u, p, width in held_out(units, levels) if u.table == "t0"] for units in (base, poisoned))
    assert clean == dirty and coverage([r for r in held_out(poisoned, levels) if r[0].table == "t0"])[20] == (0, 9)
    # one table of five missed whole is not refuted at 45 runs a level (36 > 35); two (one high, one low) are
    assert thresholds(dict.fromkeys(levels, 45)) == dict.fromkeys(levels, 35) and coverage(held_out(poisoned, levels)) == dict.fromkeys(levels, (36, 45))
    assert call(coverage(held_out(poisoned, levels))) == "not refuted"
    assert call(coverage(held_out([replace(u, y=-1e6) if u.table == "t1" else u for u in poisoned], levels))) == "refuted"
    # a test-only table is counted and never trains
    others = [(p, width) for u, p, width in held_out(poisoned, levels, test_only=("t0",)) if u.table != "t0"]
    assert others == [(p, width) for _, p, width in held_out([u for u in base if u.table != "t0"], levels)]
    # the readouts' columns, one fabricated run of each kind: H 0.9, K 0.7, KC 0.6, epochs 90 apart of 450
    cells = {"n_num_cells": [7] * 5, "n_cat_cells": [0] * 5}
    for kind, values in EXPECTED.items():
        columns = dict(zip(values, (0.9, 0.7, 0.6)))
        frame = pd.DataFrame({"fold": range(5), EPOCHS[0]: [100] * 5, EPOCHS[1]: [10, 190, 10, 190, 10],
                              **{key: [value] * 5 for key, value in columns.items()},
                              **{key.replace("impute_score", name): count for key in columns for name, count in cells.items()}})
        source = Source(rc.Run("t_40nan", 7, "", kind[0]), "id", 0, {"decode_checkpoint": kind[0], "decode_calibration": kind[1], "decode_patience": "0"},
                        {"DECODE_PATIENCE": "0", "EPOCHS_DECODE": "450"})
        found = measure(source, frame)
        assert np.allclose([found["K"].y, found["KC"].y, found["K"].x, found["K"].ref, found["KC"].ref], [0.2, 0.3, 0.2, 0.7, 0.6]) and found["K"].level == 40, kind
        low = measure(Source(rc.Run("t_20nan", 7, "", kind[0]), "id", 0, source.tags, source.params), frame)
        assert set(low) == {"K"}, kind
    first, second = (Source(rc.Run("t_40nan", 7, "", "induced"), "id", start, {}, {}) for start in (1, 2))
    unit = Unit("t_40nan", 7, 40, 0.0, 0.0)
    assert pick([(first, {"K": unit, "KC": unit}), (second, {"K": unit})])[0] is first and pick([(first, {"K": unit}), (second, {"K": unit})])[0] is second
    print("selftest passed: the band's rank; the rule's thresholds (K 60/29/65/45 of 75/39/81/57, KC 30/66/45 of 39/81/57), sizes, "
          "power and the plan's rule it replaces; the calls on fabricated coverage; Clopper-Pearson bounds; exact recovery; coverage "
          "near 90% under level-dependent noise; the width criterion's known answers; the column rule; the read's lines end to end; "
          "the read's wiring (biodeg counted, on no training side, each target's width against its own readout's mean); the band's "
          "leave-table-out residuals; no leak from the held-out table; a test-only table; the readouts' columns and reference means; one run per variant and seed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    elif sys.argv[1:] == ["--checks"]:
        pool(show=True)
    elif sys.argv[1:] == ["--runs"]:
        pool(show=False, each=True)
    elif len(sys.argv) == 1:
        read()
    else:
        sys.exit(__doc__)

"""E232's one read (docs/tickets/imputation-protocol/117-confirmation-h-missforest.md, plan 2026-12-09 step 0b): on E44's
confirmation set, H (the loss checkpoint, no calibration, ADR 0024) against missForest, per variant by E44's rule.

    uv run --python 3.11 python -B scripts/experiments/confirmation_h_missforest.py --selftest  # synthetic, no score
    uv run --python 3.11 python -B scripts/experiments/confirmation_h_missforest.py --checks    # no score
    uv run --python 3.11 python -B scripts/experiments/confirmation_h_missforest.py --read      # the read, once

Read-only on the store (``mlflow.db?mode=ro`` through ``report_common``); trains and fits nothing. The units are the
45 finished parents of ``experiment = confirmation-2026-10-17`` (15 variants x seeds 707/808/909), read from that tag
only: unlike ``confirmation_report.cell``, the three variants ADR 0036/0037 reran (``pendigits_40nan``,
``letter_40nan``, ``pendigits_60nan``) are not swapped for their reruns, since those reruns are a later configuration
and not the pre-registered confirmation (ticket 04's tallies reproduce on the tag's own runs). Each run is K-headline (``induced``, no calibration, DECODE_PATIENCE 0, 450
decode epochs) and carries H beside as ``impute/induced/loss_checkpoint/impute_score``, scored on the headline's test
cells, and missForest live on the same cells. The contrast is ``confirmation_report.contrast``'s body with H as the
readout and ``missforest`` as the opponent: H − missForest on the induced ``impute_score``, 15 fold pairs,
``report_common.verdict`` with SESOI 1% of missForest's mean. ``--checks`` also reproduces two tallies ticket 04 already
printed on these runs (H − bar and K − missForest) and prints only whether they match. Run from the checkout root.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import sqlite3
import sys
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from scipy.stats import t

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import confirmation_report as confirmation  # noqa: E402
from scripts.experiments import report_common as common  # noqa: E402
from src.training.summary import OUTSIDE_THE_BAR  # noqa: E402

P = "impute/induced"
H_KEY = f"{P}/loss_checkpoint/impute_score"
K_KEY = f"{P}/impute_score"
MF_KEY = f"{P}/baseline/missforest/impute_score"
EPOCHS = ("decode/loss_checkpoint_epoch", "decode/induced_checkpoint_epoch")
EPOCHS_DECODE = 450
# Ticket 04's Outcome, printed 2026-10-17 on these 45 runs: reproduced by --checks before the read, calls only.
RECORDED = {
    ("H", "bar"): "better 11 / no difference 2 / equivalent 1 / worse 1 (fold-pair t, seed agreement)",
    ("K", "missforest"): "better 12 / no difference 1 / worse 2 (fold-pair t, seed agreement)",
}
TAGS = {"host": "gorgona8", "decode_checkpoint": "induced", "decode_calibration": "none", "decode_patience": "0", "task": "imputation"}
PARAMS = {"DECODE_CHECKPOINT": "induced", "DECODE_PATIENCE": "0", "EPOCHS_DECODE": str(EPOCHS_DECODE)}
Cells = list[tuple[common.Run, pd.DataFrame]]
_RUNS: dict[tuple[str, int], list[common.Run]] | None = None


def runs() -> dict[tuple[str, int], list[common.Run]]:
    global _RUNS
    if _RUNS is None:
        _RUNS = common.parents(confirmation.EXPERIMENT)
    return _RUNS


def cells(variant: str) -> Cells:
    """The variant's three runs from E44's own tag, one per seed, or exit."""
    found = []
    for seed in confirmation.SEEDS:
        matched = runs().get((variant, seed), [])
        if len(matched) != 1:
            sys.exit(f"{variant} s{seed}: {len(matched)} finished runs under {confirmation.EXPERIMENT}; the design reads one")
        found.append((matched[0], common.fold_table(matched[0])))
    return found


def contrast(found: Cells, readout: str, opponent: str) -> common.Verdict:
    """``confirmation_report.contrast``'s arithmetic on the given cells: ``readout`` minus ``opponent`` (a
    ``report_common`` opponent), 15 fold pairs, SESOI 1% of the opponent's mean."""
    per_seed, scale = [], []
    for run, frame in found:
        mine = common.model(frame, run, readout)
        theirs = common.opponent(frame, opponent)[1]
        per_seed.append(mine - theirs)
        scale.append(float(theirs.mean()))
    return common.verdict(per_seed, sesoi=confirmation.SESOI * float(np.mean(scale)))


def check_run(run: common.Run, frame: pd.DataFrame) -> None:
    """Structure of one run's fold table; no score in any message."""
    who = f"{run.variant} s{run.seed}"
    assert run.decode_checkpoint == "induced", who
    assert list(frame["fold"]) == [1, 2, 3, 4, 5], who
    assert common.readout_key(frame.columns, run.decode_checkpoint, "H", "induced", "impute_score") == H_KEY, who
    assert common.readout_key(frame.columns, run.decode_checkpoint, "K", "induced", "impute_score") == K_KEY, who
    used = [H_KEY, K_KEY, MF_KEY, *EPOCHS]
    values = frame[used].to_numpy(dtype=float)
    assert np.isfinite(values).all(), who
    for cells_of in ("n_num_cells", "n_cat_cells"):  # H scored on the headline's cells, fold by fold
        assert frame[f"{P}/loss_checkpoint/{cells_of}"].equals(frame[f"{P}/{cells_of}"]), who
    epochs = frame[list(EPOCHS)].to_numpy(dtype=float)
    assert ((epochs >= 0) & (epochs <= EPOCHS_DECODE)).all(), who
    assert "missforest" in common.STRONG and "missforest" in OUTSIDE_THE_BAR, who
    assert common.opponent(frame, "bar")[0] != "missforest", who
    assert common.opponent(frame, "missforest")[0] == "missforest", who


def store_checks() -> None:
    """Every parent of the tag finished, one mirror each, tags and parameters as the design says; counts only."""
    store = sqlite3.connect("file:mlflow.db?mode=ro", uri=True, timeout=30)
    rows = store.execute(
        """select r.run_uuid, r.status, r.lifecycle_stage, coalesce(m.value, 'missing') from runs r
        join tags x on x.run_uuid = r.run_uuid and x.key = 'experiment' and x.value = ?
        join tags p on p.run_uuid = r.run_uuid and p.key = 'run_role' and p.value = 'parent'
        left join tags m on m.run_uuid = r.run_uuid and m.key = 'is_mirror'""",
        (confirmation.EXPERIMENT,),
    ).fetchall()
    sources = [uuid for uuid, _, _, mirror in rows if mirror == "false"]
    expected = len(confirmation.VARIANTS) * len(confirmation.SEEDS)
    assert len(rows) == 2 * expected, len(rows)  # "none other": no parent without an is_mirror tag either
    assert len(sources) == expected and sum(mirror == "true" for *_, mirror in rows) == expected, len(rows)
    assert all(status == "FINISHED" and stage == "active" for _, status, stage, _ in rows), "a parent not finished"
    for uuid in sources:
        tags = dict(store.execute("select key, value from tags where run_uuid = ?", (uuid,)).fetchall())
        params = dict(store.execute("select key, value from params where run_uuid = ?", (uuid,)).fetchall())
        assert all(tags.get(k) == v for k, v in TAGS.items()), uuid
        assert all(params.get(k) == v for k, v in PARAMS.items()), uuid
    print(f"store: {len(sources)} finished source parents under {confirmation.EXPERIMENT} with {expected} mirrors, none other; "
          f"tags {TAGS} and parameters {PARAMS} on all {len(sources)}")


def checks() -> dict[str, Cells]:
    store_checks()
    keyed = {(variant, seed) for variant in confirmation.VARIANTS for seed in confirmation.SEEDS}
    assert set(runs()) == keyed and all(len(found) == 1 for found in runs().values()), "not one run per (variant, seed)"
    data = {variant: cells(variant) for variant in confirmation.VARIANTS}
    same_epoch = 0
    for found in data.values():
        for run, frame in found:
            check_run(run, frame)
            same_epoch += int((frame[EPOCHS[0]] == frame[EPOCHS[1]]).sum())
    print(f"runs: {sum(len(f) for f in data.values())} fold tables on this disk, five folds each; H at {H_KEY} and K at {K_KEY} "
          f"as report_common.readout_key resolves them; H's n_num_cells and n_cat_cells equal the headline's on every fold; "
          f"{MF_KEY} and both checkpoint epochs present and finite; missForest in the strong tier and outside the bar, never the "
          f"bar's member; the loss epoch equals the induced epoch on {same_epoch} of {5 * len(keyed)} folds")
    for (readout, opponent), recorded in RECORDED.items():
        got = common.tally(contrast(found, readout, opponent).call for found in data.values())
        assert got == recorded, f"{readout} − {opponent}: ticket 04's tally not reproduced"
        print(f"ticket 04's {readout} − {opponent} tally on these runs: reproduced")
    return data


def read() -> None:
    data = checks()
    print(f"\n## E232: H − missForest on E44's confirmation set, induced impute_score, 15 fold pairs a variant "
          f"({common.RULE}, SESOI 1% of missForest's mean); lower is better")
    h_calls, k_calls, gaps = {}, {}, {}
    for variant, found in data.items():
        h = contrast(found, "H", "missforest")
        k = contrast(found, "K", "missforest")
        h_calls[variant], k_calls[variant], gaps[variant] = h.call, k.call, h.mean
        level = {name: float(np.mean([np.asarray(frame[key], dtype=float).mean() for _, frame in found]))
                 for name, key in (("H", H_KEY), ("missForest", MF_KEY))}
        seeds = ", ".join(f"{d:+.4f}" for d in h.seeds)
        print(f"- `{variant}`: H {level['H']:.4f}, missForest {level['missForest']:.4f}; H − missForest {h.mean:+.4f} "
              f"[{h.low:+.4f}, {h.high:+.4f}] ({seeds}) -> {h.call}; beside, K − missForest {k.mean:+.4f} -> {k.call}")
    print(f"\nPRIMARY, H − missForest over the 15 variants: {common.tally(h_calls.values())}")
    print(f"  at 80nan ({len(confirmation.EIGHTY)} variants): {common.tally(h_calls[v] for v in confirmation.EIGHTY)}")
    tables, below, p = common.across_tables(gaps)
    print(f"  across tables (secondary, mean gap per table, two-sided Wilcoxon): {below} of {tables} below zero, p = {p:.3f}")
    print(f"beside, K − missForest (ticket 04's, reproduced): {common.tally(k_calls.values())}")
    changed = [f"{v} ({k_calls[v]} -> {h_calls[v]})" for v in confirmation.VARIANTS if h_calls[v] != k_calls[v]]
    print(f"beside, calls that differ from K's: {changed or 'none'}")


def selftest() -> None:
    """Synthetic frames only: the verdict against a hand computation, this contrast against confirmation_report's
    on the same made-up runs, the tag-only source of the redirected variants, and check_run's refusals."""
    rng = np.random.default_rng(232)
    diffs = [np.array([-0.03, -0.01, -0.02, -0.04, -0.02]) + 0.001 * s for s in range(3)]
    pooled = np.concatenate(diffs)
    half = float(t.ppf(0.975, 14) * pooled.std(ddof=1) / np.sqrt(15))
    v = common.verdict(diffs, sesoi=0.005)
    assert np.isclose(v.mean, pooled.mean()) and np.isclose(v.low, pooled.mean() - half) and v.call == "better"
    assert common.verdict([d + 0.0275 for d in diffs], sesoi=0.02).call == "equivalent"

    def frame_for(level: float, gap: float | None = None, noise: float = 0.01) -> pd.DataFrame:
        """Made-up fold table; with ``gap``, H sits at missForest + gap (plus ``noise``) instead of near K."""
        n = 5
        frame = pd.DataFrame({"fold": [1, 2, 3, 4, 5]})
        for name, shift in (("missforest", 0.02), ("mean_mode", 0.3), ("knn5", 0.05), ("knn10", 0.04), ("hgb", 0.03), ("lgbm", 0.035)):
            frame[f"{P}/baseline/{name}/impute_score"] = level + shift + rng.normal(0, 0.01, n)
        frame[K_KEY] = level + rng.normal(0, 0.01, n)
        frame[H_KEY] = frame[K_KEY] + rng.normal(0.004, 0.01, n) if gap is None else frame[MF_KEY] + gap + rng.normal(0, noise, n)
        for cells_of in ("n_num_cells", "n_cat_cells"):
            frame[f"{P}/{cells_of}"] = frame[f"{P}/loss_checkpoint/{cells_of}"] = rng.integers(50, 90, n)
        frame[EPOCHS[0]], frame[EPOCHS[1]] = rng.integers(0, 451, n), rng.integers(0, 451, n)
        return frame

    variants = ("kc2_40nan", "pendigits_40nan")
    fake = {(v, s): [common.Run(v, s, f"file:///synthetic/{v}/{s}", "induced")] for v in variants for s in confirmation.SEEDS}
    frames = {run.uri: frame_for(0.5 + 0.1 * i) for i, run in enumerate(r for found in fake.values() for r in found)}
    global _RUNS
    _RUNS = fake
    with mock.patch.object(common, "fold_table", lambda run: frames[run.uri]), \
         mock.patch.object(confirmation, "_RUNS", fake), \
         mock.patch.object(common, "parents", lambda *a, **k: sys.exit("selftest: the store must not be read")):
        found = cells("kc2_40nan")
        for run, frame in found:
            check_run(run, frame)
        ours, theirs = contrast(found, "H", "missforest"), confirmation.contrast("kc2_40nan", "H", "missforest")
        assert theirs is not None and ours == theirs, (ours, theirs)
        hand = [np.asarray(f[H_KEY] - f[MF_KEY], dtype=float) for _, f in found]
        scale = float(np.mean([f[MF_KEY].mean() for _, f in found]))
        assert ours == common.verdict(hand, sesoi=0.01 * scale)
        # The redirected variant reads E44's own run here, where confirmation_report.cell would ask ADR 0037's tag.
        assert [run.uri for run, _ in cells("pendigits_40nan")] == [r[0].uri for k, r in sorted(fake.items()) if k[0] == "pendigits_40nan"]
        broken = found[0][1].copy()
        broken[f"{P}/loss_checkpoint/n_num_cells"] = broken[f"{P}/loss_checkpoint/n_num_cells"] + 1
        for bad in (broken, found[0][1].drop(columns=[MF_KEY]), found[0][1].assign(**{EPOCHS[0]: 451})):
            try:
                check_run(found[0][0], bad)
            except (AssertionError, KeyError):
                continue
            raise AssertionError("check_run accepted a broken frame")
    # A made-up full read (45 runs): 13 variants built better, electricity_40nan worse, vehicle_80nan noise around 0.
    gaps = {v: 0.05 if v == "electricity_40nan" else 0.0 if v == "vehicle_80nan" else -0.05 for v in confirmation.VARIANTS}
    full = {(v, s): [common.Run(v, s, f"file:///synthetic/full/{v}/{s}", "induced")] for v in confirmation.VARIANTS for s in confirmation.SEEDS}
    full_frames = {r[0].uri: frame_for(0.6, gaps[k[0]], 0.03 if gaps[k[0]] == 0 else 0.005) for k, r in full.items()}
    _RUNS = full
    printed = io.StringIO()
    with mock.patch.object(common, "fold_table", lambda run: full_frames[run.uri]), \
         mock.patch.object(common, "parents", lambda *a, **k: sys.exit("selftest: the store must not be read")), \
         mock.patch.object(sys.modules[__name__], "store_checks", lambda: None), \
         mock.patch.dict(RECORDED, clear=True), contextlib.redirect_stdout(printed):
        read()
        by_hand: dict[str, str] = {}
        for name in confirmation.VARIANTS:
            own = [full_frames[r[0].uri] for k, r in sorted(full.items()) if k[0] == name]
            margin = 0.01 * float(np.mean([f[MF_KEY].mean() for f in own]))
            by_hand[name] = common.verdict([np.asarray(f[H_KEY] - f[MF_KEY], dtype=float) for f in own], sesoi=margin).call
    lines = printed.getvalue().splitlines()
    primary = next(line for line in lines if line.startswith("PRIMARY"))
    assert primary.endswith(common.tally(by_hand.values())), primary
    assert "better 13 " in primary and "worse 1 " in primary and by_hand["electricity_40nan"] == "worse", primary
    assert sum(line.startswith("- `") for line in lines) == len(confirmation.VARIANTS)
    assert any(line.startswith("  at 80nan (6 variants)") for line in lines) and any("calls that differ" in line for line in lines)
    _RUNS = None
    print("selftest: passed (synthetic: verdict by hand, contrast equal to confirmation_report.contrast, tag-only source, "
          "check_run refusals, a made-up full read whose primary tally equals a hand count)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--checks", action="store_true", help="no score")
    mode.add_argument("--read", action="store_true", help="the one read")
    args = parser.parse_args()
    if args.selftest:
        selftest()
    elif args.checks:
        checks()
    else:
        read()

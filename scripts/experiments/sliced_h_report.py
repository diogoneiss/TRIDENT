"""E227 (docs/tickets/imputation-protocol/113-sliced-utility-h.md; plan 2026-12-09, step 0b's downstream part): E186's
downstream cell with H, the deployable readout, in K's place, on the sliced-Wasserstein grid: 26 MCAR variants, seeds
101/202/303, from E174's fold ledgers (loss checkpoint, no calibration). Nothing is trained and no GPU is used.

    uv run --python 3.11 python -B scripts/experiments/sliced_h_report.py --selftest
    uv run --python 3.11 python -B scripts/experiments/sliced_h_report.py --checks    # no score
    uv run --python 3.11 python -B scripts/experiments/sliced_h_report.py --jobs      # "<variant> <seed>" lines not yet fitted
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UTILITY_THREADS=<n> \\
      uv run --python 3.11 python -B scripts/experiments/sliced_h_report.py fit <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/sliced_h_report.py --read      # the one read; refuses a failed check or a partial set

``fit`` is E186's downstream cell (``sliced_utility.run``: a forest and logistic regression on the table with its gaps
left missing, mean/mode-filled, filled by H, and complete) with H's ledger in K's place. ``--checks`` shows each source
run to be H on the store's side and on disk, its ledgers on the cells of E184/E185's K ledgers (E186's) and of E181's
Kc ledgers (E183's control), and its trajectory to be the K run's; it runs the read's per-variant rule on E186's own
files, which must give ticket 75's published calls. ``--read`` prints E186's printout with H for K, then per variant
the call beside the fold-pair rule with seed agreement and E186's recorded K, then the two calls and the reprint
without ``biodeg``. E226 (ticket 112) read the ``sw_score`` level of these ledgers; it is not rescored here. Files go
under ``SLICED_H_STATE``. Run from the checkout root, on gorgona8.
"""

from __future__ import annotations

import contextlib
import filecmp
import functools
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

from scripts.experiments import c15_report  # noqa: E402
from scripts.experiments import report_common as common  # noqa: E402
from scripts.experiments import sliced_run as e182  # noqa: E402
from scripts.experiments import sliced_select_run as e183  # noqa: E402
from scripts.experiments import sliced_utility as u  # noqa: E402  (never sliced_fresh_read: its import repoints u)
from scripts.experiments.uncalibrated_utility_read import _own_forest  # noqa: E402
from src.training.imputation_metrics import CATEGORICAL, NUMERICAL  # noqa: E402

EXPERIMENT = "hybrid-thesis-seeds-2026-11-10"  # E174: H as the headline, with ledgers
H_STATE = Path("/scratch/diogoneiss/trident-2026-11-10-hybrid-thesis-seeds")
K_STATES = dict(u.STATES)  # E184's and E185's states: the K runs E186 read
K_EXPERIMENT = {"trident-2026-11-19-sliced-loss": "sliced-loss-2026-11-19", "trident-2026-11-20-sliced-loss-large": "sliced-loss-large-2026-11-20"}
E186_OUT = u.OUT
STATE = Path(os.environ.get("SLICED_H_STATE") or "/scratch2/diogoneiss/trident-2026-12-12-sliced-utility-h")
OUT = STATE / "csv"
VARIANTS, SEEDS = u.VARIANTS, (101, 202, 303)
CELLS = [(v, s) for v in VARIANTS for s in SEEDS]
# ticket 75's printout: E186's per-variant calls on F1(K) − F1(missing), forest, own; the other 12 are "no difference"
E186_CALLS = {"K": ("pendigits_20nan", "pendigits_40nan", "pendigits_60nan", "letter_20nan", "vehicle_20nan", "vehicle_40nan",
                    "electricity_20nan", "electricity_40nan", "biodeg_40nan"),
              "missing": ("kr-vs-kp_40nan", "kr-vs-kp_60nan", "kr-vs-kp_80nan", "credit-g_60nan", "credit-g_80nan")}
READOUT = {"DECODE_CHECKPOINT", "DECODE_CALIBRATION", "DECODE_SW_WEIGHT", "TRAIN_ROWS"}  # all an H run's parameters may differ in from its K run's
SERIES = [f"{stage}/{kind}_loss" for stage in ("pretrain", "decode") for kind in ("train", "val")]
BLAS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def one_run(root: Path) -> Path:
    """The one finished run directory under a cell's result directory (a lost run left an empty second stamp)."""
    found = sorted(root.glob("*/metrics/cv_summary.json"))
    assert len(found) == 1, f"{root}: {len(found)} finished runs"
    return found[0].parents[1]


def h_run(variant: str, seed: int) -> Path:
    return one_run(H_STATE / "results" / f"{variant}_s{seed}" / variant)


def other_run(arm: str, variant: str, seed: int) -> Path:
    """E184/E185's K run, or E181's Kc run (E183's control)."""
    state = e183.CONTROL if arm == "Kc" else next(s for s, variants in K_STATES.items() if variant in variants)
    return one_run(state / "results" / f"{variant}_s{seed}_{arm}" / variant)


def _fill(state: Path, arm: str, variant: str, seed: int, fold: int) -> pd.DataFrame:  # noqa: ARG001
    return e182._ledger(h_run(variant, seed) if arm == "H" else other_run(arm, variant, seed), fold)


def use(*arms: str) -> None:
    """Point ``sliced_utility`` (E186's cells and tally) at this study: H's ledgers, alone or beside the arms checked against."""
    u.STATES, u.SEEDS, u.OUT, u.STUDY, u._fill = K_STATES, SEEDS, OUT, "E227: H, the loss checkpoint with no calibration", _fill
    u.ARMS, u.FILLS, u.TERM, u.BESIDE = arms, ("missing", "naive", *arms, "truth"), (), (("naive", "missing"), ("truth", "missing"))
    setattr(u, "PRIMARY", (("H", "missing"),))  # E186's three-way line with H for K; its type there is a 3-tuple


def fit(variant: str, seed: int) -> None:
    if {os.environ.get(name) for name in BLAS} != {"1"}:
        sys.exit(f"fit with {'=1 '.join(BLAS)}=1: E186's logistic rows reproduce only with one BLAS thread (ticket 93); UTILITY_THREADS is the forest's")
    use("H")
    u.run(variant, seed)


def jobs() -> None:
    order = {table: k for k, table in enumerate(e182.TABLES)}
    for variant in sorted(VARIANTS, key=lambda v: (order[common.table_of(v)], v)):
        for seed in SEEDS:
            if not (OUT / f"{variant}_s{seed}.csv").exists():
                print(variant, seed)


def call(part: pd.DataFrame, first: str, second: str = "missing") -> tuple[str, str]:
    """A variant's F1(first) − F1(second) over its fold values. E186's call: the plain 95% t interval above 0 is the
    first, below 0 the second, otherwise "no difference". Beside it the project's fold-pair call with seed agreement,
    for the first: "better", "worse" or "none"."""
    _, low, high = c15_report.interval((part[first] - part[second]).to_numpy(dtype=float), False)
    plain = first if low > 0 else second if high < 0 else "no difference"
    # report_common.verdict reads lower as better and macro-F1 is higher-is-better: it is given second − first
    agreed = common.verdict([(g[second] - g[first]).to_numpy(dtype=float) for _, g in part.groupby("seed")]).call
    return plain, agreed


def calls(forest: pd.DataFrame, first: str) -> dict[str, tuple[str, str]]:
    return {v: call(forest[forest["variant"] == v], first) for v in VARIANTS}


def differing(ours: pd.DataFrame, theirs: pd.DataFrame, keys: list[str], values: list[str]) -> int:
    """Rows of ``ours`` with no row of ``theirs`` on ``keys``, or with a value further than 1e-12 from it."""
    both = ours.merge(theirs, on=keys, how="left", suffixes=("", "_theirs"), indicator=True)
    assert len(both) == len(ours), "a key is repeated"
    far = np.zeros(len(both), dtype=bool)
    for name in values:
        far |= ~np.isclose(both[name].to_numpy(dtype=float), both[f"{name}_theirs"].to_numpy(dtype=float), rtol=0, atol=1e-12, equal_nan=True)
    return int((far | (both["_merge"] != "both").to_numpy()).sum())


def interval(values: NDArray[np.float64]) -> str:
    """A difference: the mean, the plain 95% t interval and the corrected one."""
    m, low, high = c15_report.interval(values, False)
    _, nb_low, nb_high = c15_report.interval(values)
    return f"{m:+.4f} [{low:+.4f}, {high:+.4f}] (NB [{nb_low:+.4f}, {nb_high:+.4f}])"


def _values(uid: str, table: str) -> dict[str, str]:
    return {str(k): str(v) for k, v in common._store().execute(f"select key, value from {table} where run_uuid = ?", (uid,))}


def _series(uid: str, key: str) -> list[float]:
    return [float(v) for (v,) in common._store().execute("select value from metrics where run_uuid = ? and key = ? order by step, value", (uid, key))]


def _kept_folds(uid: str) -> dict[int, str]:
    """The diagnostic children of a parent (its best and worst folds), the only runs with per-fold epoch series."""
    return {int(fold): str(child) for child, fold in common._store().execute(
        "select t.run_uuid, f.value from tags t join tags f on f.run_uuid = t.run_uuid and f.key = 'fold' where t.key = 'mlflow.parentRunId' and t.value = ?", (uid,))}


_parents = functools.cache(common.parents)  # finished source parents only: run_role parent, no mirror


def _source(experiment: str, arm: str | None, variant: str, seed: int, directory: Path) -> tuple[str, pd.DataFrame]:
    """The store's one finished source parent of a cell and its fold table, shown to be ``directory``'s run."""
    found = _parents(experiment, arm).get((variant, seed), [])
    assert len(found) == 1, f"{experiment} {arm} {variant} seed {seed}: {len(found)} finished source parents"
    artifacts = common.artifact_path(found[0].uri)
    assert filecmp.cmp(artifacts / "metrics" / "raw_fold_metrics.csv", directory / "metrics" / "raw_fold_metrics.csv", shallow=False), \
        f"{directory}: not the store's run of {variant} seed {seed}"
    frame = common.fold_table(found[0])
    assert frame["fold"].tolist() == [1, 2, 3, 4, 5], (variant, seed)
    return artifacts.parent.name, frame


def checks() -> bool:
    """No score. Returns whether every fit file of this study is in (and passed its own checks)."""
    store = common._store()
    statuses = store.execute(
        """select r.status, r.name from runs r
        join tags x on x.run_uuid = r.run_uuid and x.key = 'experiment' and x.value = ?
        join tags p on p.run_uuid = r.run_uuid and p.key = 'run_role' and p.value = 'parent'
        join tags m on m.run_uuid = r.run_uuid and m.key = 'is_mirror' and m.value = 'false'
        where r.lifecycle_stage = 'active'""", (EXPERIMENT,)).fetchall()
    unfinished = sorted(f"{name} {status}" for status, name in statuses if status != "FINISHED")
    assert sum(status == "FINISHED" for status, _ in statuses) == len(CELLS) and not any("RUNNING" in line for line in unfinished), unfinished
    print(f"store, {EXPERIMENT}: {len(CELLS)} finished source parents, none running; not finished and not read: {unfinished}")

    use("H", "K", "Kc")
    shared = kept = same_epoch = 0
    for variant, seed in CELLS:
        run = h_run(variant, seed)
        uid, frame = _source(EXPERIMENT, None, variant, seed, run)
        tags, params, resolved = _values(uid, "tags"), _values(uid, "params"), json.loads((run / "hyperparameters.json").read_text())
        for where, checkpoint, calibration in (("tags", tags.get("decode_checkpoint"), tags.get("decode_calibration")),
                                               ("parameters", params.get("DECODE_CHECKPOINT"), params.get("DECODE_CALIBRATION")),
                                               ("hyperparameters.json", resolved["DECODE_CHECKPOINT"], resolved["DECODE_CALIBRATION"])):
            assert (checkpoint, calibration) == ("loss", "none"), (variant, seed, where, checkpoint, calibration)
        assert tags.get("host") == "gorgona8" and resolved["DECODE_PATIENCE"] == 0, (variant, seed)
        # H is this run's headline, uncalibrated, and the run holds no other readout
        assert common.readout_key(frame.columns, "loss", "H", "induced", "impute_score") == "impute/induced/impute_score"
        assert not [c for c in frame.columns if "_checkpoint" in c or "calibrated" in c], (variant, seed)
        for fold in range(1, 6):  # the ledger holds the headline's cells
            kinds = pd.read_csv(run / "imputation" / f"imputation_fold_{fold}_cells.csv", usecols=["kind", "population"])
            counted = kinds.loc[kinds["population"] == "induced", "kind"].value_counts()
            assert [int(counted.get(kind, 0)) for kind in (NUMERICAL, CATEGORICAL)] == [
                int(frame[f"impute/induced/n_{name}_cells"].iloc[fold - 1]) for name in ("num", "cat")], (variant, seed, fold)
        # same cells and truths as E186's K ledger and E183's control, every gap of the table with one ledger cell
        with contextlib.redirect_stdout(io.StringIO()):  # prepare_dataset prints the label mapping
            u._tables(variant, seed)

        # one trajectory with the K run E186 read: the store's per-epoch losses, and the loss epoch on H's kept folds
        k_dir = other_run("K", variant, seed)
        k_uid, k_frame = _source(K_EXPERIMENT[k_dir.parents[3].name], "K", variant, seed, k_dir)
        k_params = _values(k_uid, "params")
        assert {key for key in set(params) | set(k_params) if params.get(key) != k_params.get(key)} <= READOUT, (variant, seed)
        assert (k_params["DECODE_CHECKPOINT"], k_params["DECODE_CALIBRATION"], k_params["DECODE_PATIENCE"]) == (
            "induced", "none" if u._level(variant) == 20 else "gaps", "0"), (variant, seed)
        for name in ("n_num_cells", "n_cat_cells"):
            assert (frame[f"impute/induced/{name}"] == k_frame[f"impute/induced/{name}"]).all(), (variant, seed, name)
        for key in (f"cv/{series}/{stat}" for series in SERIES for stat in ("mean", "ci95_lower", "ci95_upper")):
            mine = _series(uid, key)
            assert len(mine) == int(params["EPOCHS_PRE" if "pretrain" in key else "EPOCHS_DECODE"]) and mine == _series(k_uid, key), (variant, seed, key)
        mine_kept, theirs_kept = _kept_folds(uid), _kept_folds(k_uid)
        for fold, child in mine_kept.items():
            if fold in theirs_kept:
                assert all(_series(child, key) == _series(theirs_kept[fold], key) for key in SERIES), (variant, seed, fold)
                shared += 1
            assert int(np.argmin(_series(child, "decode/val_loss"))) == int(k_frame["decode/loss_checkpoint_epoch"].iloc[fold - 1]), (variant, seed, fold)
            kept += 1
        same_epoch += int((k_frame["decode/loss_checkpoint_epoch"] == k_frame["decode/induced_checkpoint_epoch"]).sum())
    assert kept > 0 and shared > 0, (kept, shared)
    print(f"runs: {len(CELLS)} cells, one finished run directory each, its fold table the store parent's byte for byte, five folds; "
          "decode_checkpoint loss and decode_calibration none in the tags, the parameters and hyperparameters.json; host gorgona8; "
          "H is the headline (impute/induced/impute_score), no other readout in the fold table; "
          "each fold ledger's induced cells counted equal to the run's n_num_cells and n_cat_cells")
    print(f"cells: on all {len(CELLS)} cells the H ledgers, E184/E185's K ledgers and E181's Kc ledgers hold the same (row, column) "
          "cells and truths in every fold, and every gap of the table has one ledger cell (sliced_utility._tables)")
    print(f"trajectory against the K run E186 read: on {len(CELLS)} of {len(CELLS)} pairs the parameters differ in at most {sorted(READOUT)}, "
          f"both runs train every decode epoch (patience 0), and the store's mean and 95% bounds over the five folds of {SERIES} are equal at "
          f"every epoch; on the {shared} kept folds both runs share those four series are equal fold by fold; on {kept} of {kept} of H's kept "
          "folds the epoch of its lowest validation loss is the K run's decode/loss_checkpoint_epoch. "
          f"In the K runs the loss epoch equals the induced epoch on {same_epoch} of {5 * len(CELLS)} folds")

    for variant, seed in CELLS:
        text = (E186_OUT / f"{variant}_s{seed}.csv").read_text().splitlines()
        assert text[0] == "variant,seed,fold,learner,protocol,fill,macro_f1" and len(text) == 141, (variant, seed)
    theirs = calls(_own_forest(E186_OUT), "K")
    assert {name: tuple(v for v in VARIANTS if theirs[v][0] == name) for name in E186_CALLS} == {
        name: tuple(v for v in VARIANTS if v in named) for name, named in E186_CALLS.items()}, "the rule does not give ticket 75's calls on E186's files"
    print(f"recorded files: E186's {len(CELLS)} downstream files (141 lines each); "
          "the read's per-variant rule on E186's own files reproduces ticket 75's calls (K on its 9 variants, missing on its 5, no difference on 12)")

    use("H")
    fits = [(v, s) for v, s in CELLS if (OUT / f"{v}_s{s}.csv").exists()]
    notes = []
    if fits:
        ours = pd.concat([pd.read_csv(OUT / f"{v}_s{s}.csv") for v, s in fits], ignore_index=True)
        saved = pd.concat([pd.read_csv(E186_OUT / f"{v}_s{s}.csv") for v, s in fits], ignore_index=True)
        assert len(ours) == len(fits) * 5 * len(u.LEARNERS) * 2 * len(u.FILLS) and ours["macro_f1"].notna().all()
        free = ours[ours["fill"] != "H"]
        keys = [*u.KEY, "learner", "protocol", "fill"]
        forest, logistic = (differing(free[free["learner"] == name], saved, keys, ["macro_f1"]) for name in u.LEARNERS)
        assert forest == 0, f"{forest} forest rows of missing, naive or truth are not E186's"
        notes.append(f"their forest rows of missing, naive and truth equal E186's on every row; logistic rows that differ: {logistic}")
    print(f"this study's files under {STATE}: {len(fits)} of {len(CELLS)} fits" + "".join(f"; {note}" for note in notes))
    return len(fits) == len(CELLS)


def downstream(forest: pd.DataFrame) -> None:
    """Per variant, the call on H's fill against the gaps left missing; ``forest`` holds a column per fill and E186's K."""
    mine, theirs = calls(forest, "H"), calls(forest, "K")
    print("\n### E227, per variant (forest, own): the call on F1(H) − F1(missing) by E186's rule; beside, the fold-pair rule with seed "
          "agreement, E186's K on its own files, and H − K with no call (two readouts of one trajectory; K's output is calibrated from 40nan)")
    for variant in VARIANTS:
        part = forest[forest["variant"] == variant]
        (plain, agreed), (k_plain, _) = mine[variant], theirs[variant]
        _, nb_low, nb_high = c15_report.interval((part["H"] - part["missing"]).to_numpy(dtype=float))
        fragile = [] if plain == "no difference" else [note for note, shared in (("the corrected interval includes 0", nb_low > 0 or nb_high < 0),
                                                                                 ("a seed disagrees", agreed != "none")) if not shared]
        print(f"- {variant}: {plain}" + (f" (fragile: {', '.join(fragile)})" if fragile else "")
              + f"; fold pairs with seed agreement: {'no call' if agreed == 'none' else 'H ' + agreed}; E186's K − missing: {k_plain}; "
              f"F1(H) − F1(K) {interval((part['H'] - part['K']).to_numpy(dtype=float))}")
    for name, first, found in (("H", "H", mine), ("E186's K", "K", theirs)):
        counts = {label: sum(c[0] == label for c in found.values()) for label in (first, "no difference", "missing")}
        print(f"Variants, F1({name}) − F1(missing): " + ", ".join(f"{label} {n}" for label, n in counts.items())
              + f"; fold pairs with seed agreement: {common.tally(c[1] for c in found.values())}")
    for was, named in E186_CALLS.items():
        same, other = ("H", "missing") if was == "K" else ("missing", "H")
        print(f"Of the {len(named)} variants E186 called {was}: H's fill takes the same side on {sum(mine[v][0] == same for v in named)}, the opposite on "
              f"{[v for v in named if mine[v][0] == other]}, no difference on {[v for v in named if mine[v][0] == 'no difference']}")
    print(f"Calls on variants E186 left at no difference: {[f'{v} ({mine[v][0]})' for v in VARIANTS if theirs[v][0] == 'no difference' != mine[v][0]]}")


def pooled(forest: pd.DataFrame, first: str, second: str) -> NDArray[np.float64]:
    """E186's pooling: per (seed, fold) replicate, the mean over the variants of F1(first) − F1(second)."""
    frame = forest.assign(d=forest[first] - forest[second])
    return np.asarray(frame.pivot_table(index=["seed", "fold"], columns="variant", values="d").mean(axis=1), dtype=float)


def pooled_call(values: NDArray[np.float64]) -> str:
    """Call 1, E186's rule: the plain 95% t interval above 0 is "fill", below 0 "missing"; fragile if the corrected one includes 0."""
    _, low, high = c15_report.interval(values, False)
    _, nb_low, nb_high = c15_report.interval(values)
    word = "fill" if low > 0 else "missing" if high < 0 else "no difference"
    return word + (" (fragile: the corrected interval includes 0)" if word != "no difference" and nb_low <= 0 <= nb_high else "")


def split_counts(mine: dict[str, tuple[str, str]], named: dict[str, tuple[str, ...]]) -> tuple[int, int, int]:
    """Of E186's named calls, how many H's fill repeats, takes the opposite of, and leaves at no difference."""
    sides = [(mine[v][0], "H" if was == "K" else "missing") for was, variants in named.items() for v in variants]
    repeat = sum(got == want for got, want in sides)
    opposite = sum(got not in (want, "no difference") for got, want in sides)
    return repeat, opposite, len(sides) - repeat - opposite


def split_call(repeat: int, opposite: int) -> str:
    """Call 2, E187's thresholds on E186's 14 calls: holds at 10 or more repeated and none opposite; does not hold
    under 7 repeated or at two or more opposite; partly otherwise."""
    return "holds" if repeat >= 10 and opposite == 0 else "does not hold" if repeat < 7 or opposite >= 2 else "partly"


def verdicts(forest: pd.DataFrame) -> None:
    """The two calls, then the same lines without ``biodeg`` (a confirmation table, ADR 0026), beside with no call."""
    mine = calls(forest, "H")
    values = pooled(forest, "H", "missing")
    repeat, opposite, neither = split_counts(mine, E186_CALLS)
    print(f"\nCALL 1, pooled F1(H) − F1(missing), forest, own, 26 variants, 15 replicates: {interval(values)} -> {pooled_call(values)}")
    print(f"CALL 2, the by-table split, of E186's 14 calls: H's fill repeats {repeat}, opposite {opposite}, no difference {neither} -> "
          f"{split_call(repeat, opposite)} (holds: at least 10 repeat and none opposite; does not hold: fewer than 7 repeat or two or more opposite)")
    kept = [v for v in VARIANTS if common.table_of(v) != "biodeg"]
    part = forest[forest["variant"].isin(kept)]
    named = {was: tuple(v for v in variants if v in kept) for was, variants in E186_CALLS.items()}
    r, o, n = split_counts(mine, named)
    print(f"Beside, no call, without biodeg ({len(kept)} variants): pooled F1(H) − F1(missing) {interval(pooled(part, 'H', 'missing'))}; "
          f"of E186's {sum(map(len, named.values()))} calls on them, H's fill repeats {r}, opposite {o}, no difference {n}")


def read() -> int:
    if not checks():
        print("incomplete: no read")
        return 1
    if u.tally():  # E186's whole printout, H in K's place
        return 1
    forest = _own_forest(OUT).merge(_own_forest(E186_OUT)[[*u.KEY, "K"]], on=u.KEY, validate="one_to_one")
    assert len(forest) == len(CELLS) * 5
    downstream(forest)
    verdicts(forest)
    return 0


def selftest() -> None:
    """Fabricated data only: the per-variant call and its sign, the row comparison, the run finder, call 1 (pooling, sign,
    fragility) against E186's tally, call 2's counting and thresholds, the reprint without biodeg."""
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.002, size=(4, 15))
    shift = {"up": np.full(15, 0.05), "down": np.full(15, -0.05), "flat": np.zeros(15),
             "split": np.r_[np.full(10, 0.10), np.full(5, -0.005)]}  # two seeds far above 0, the third just below
    frame = pd.DataFrame([{"variant": v, "seed": seed, "fold": fold, "missing": 0.7, "H": 0.7 + shift[v][5 * k + fold - 1] + noise[i, 5 * k + fold - 1]}
                          for i, v in enumerate(shift) for k, seed in enumerate(SEEDS) for fold in range(1, 6)])
    found = {v: call(frame[frame["variant"] == v], "H") for v in shift}
    # a higher F1 with the fill is "H" and "better"; the plain interval calls "split" and the seeds do not agree
    assert found == {"up": ("H", "better"), "down": ("missing", "worse"), "flat": ("no difference", "none"), "split": ("H", "none")}, found
    assert call(frame[frame["variant"] == "up"].rename(columns={"H": "missing", "missing": "H"}), "H") == ("missing", "worse")

    keys = ["variant", "seed", "fold"]
    other = frame.assign(H=frame["H"].to_numpy(dtype=float) + 1e-9 * (np.arange(len(frame)) == 3))
    assert differing(frame, frame.copy(), keys, ["H", "missing"]) == 0 and differing(frame, other, keys, ["H"]) == 1
    assert differing(frame, other.iloc[1:], keys, ["missing"]) == 1  # a row with no partner counts

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "20260101_000000").mkdir()  # a lost run: a stamp with no summary
        (root / "20260101_000100" / "metrics").mkdir(parents=True)
        (root / "20260101_000100" / "metrics" / "cv_summary.json").write_text("{}")
        assert one_run(root) == root / "20260101_000100"
        (root / "20260101_000000" / "metrics").mkdir()
        (root / "20260101_000000" / "metrics" / "cv_summary.json").write_text("{}")
        try:
            one_run(root)
        except AssertionError:
            pass
        else:
            raise AssertionError("two finished runs were accepted")
    assert sum(len(named) for named in E186_CALLS.values()) == 14 and set(sum(E186_CALLS.values(), ())) <= set(VARIANTS) and len(CELLS) == 78

    # the read's three printouts on random numbers: every variant has its lines and the counts add up
    grid = [(v, seed, fold) for v, seed in CELLS for fold in range(1, 6)]
    with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()) as printed:
        use("H")
        u.OUT = Path(directory)
        for variant, seed in CELLS:
            pd.DataFrame([{"variant": variant, "seed": seed, "fold": fold, "learner": learner, "protocol": protocol, "fill": fill, "macro_f1": rng.uniform()}
                          for fold in range(1, 6) for learner in u.LEARNERS for protocol in ("own", "complete") for fill in u.FILLS]
                         ).to_csv(u.OUT / f"{variant}_s{seed}.csv", index=False)
        assert u.tally() == 0  # E186's tally takes a single primary pair
        fake = _own_forest(u.OUT).assign(K=rng.uniform(size=len(grid)))
        downstream(fake)
        verdicts(fake)
        expected = interval(pooled(fake, "H", "missing"))
    lines = printed.getvalue().splitlines()
    primary = next(line for line in lines if line.startswith("Primary, forest fitted on each table's own rows, F1(H) − F1(missing)"))
    assert expected.split(" (NB")[0] in primary and any(line.startswith(f"CALL 1, pooled F1(H) − F1(missing), forest, own, 26 variants, 15 replicates: {expected} -> ") for line in lines), primary
    assert "of E186's 13 calls on them" in lines[-1]
    assert sum(line.startswith("Primary, forest fitted on each table's own rows, F1(H) − F1(missing)") for line in lines) == 1
    assert sum("; fold pairs with seed agreement: " in line and line.startswith("- ") for line in lines) == len(VARIANTS)
    assert sum(line.startswith("CALL ") for line in lines) == 2 and lines[-1].startswith("Beside, no call, without biodeg (23 variants)")
    counted = next(line for line in lines if line.startswith("Variants, F1(H) − F1(missing): H ") and "seed agreement" in line)
    assert sum(int(part.rsplit(" ", 1)[1]) for part in counted.split(";")[0].split(": ")[1].split(", ")) == len(VARIANTS), counted

    # call 2's thresholds and its counting, and call 1's sign and fragility
    assert [split_call(r, o) for r, o in ((10, 0), (14, 0), (10, 1), (9, 0), (7, 1), (6, 0), (12, 2))] == [
        "holds", "holds", "partly", "partly", "partly", "does not hold", "does not hold"]
    k_side, m_side = E186_CALLS["K"], E186_CALLS["missing"]
    side = {**{v: "missing" for v in k_side[:2]}, k_side[2]: "no difference", **{v: "H" for v in k_side[3:]},
            m_side[0]: "H", **{v: "missing" for v in m_side[1:3]}}
    flipped = {v: (side.get(v, "no difference"), "none") for v in VARIANTS}
    # K's side: 6 repeat, 2 opposite, 1 neither; missing's side: 2 repeat, 1 opposite, 2 neither
    assert split_counts(flipped, E186_CALLS) == (8, 3, 3)
    no_biodeg = {was: tuple(v for v in vs if common.table_of(v) != "biodeg") for was, vs in E186_CALLS.items()}
    assert sum(map(len, no_biodeg.values())) == 13 and k_side[-1] == "biodeg_40nan" and split_counts(flipped, no_biodeg) == (7, 3, 3)
    assert pooled_call(np.full(15, 0.01) + rng.normal(0, 1e-4, 15)) == "fill" and pooled_call(np.full(15, -0.01) + rng.normal(0, 1e-4, 15)) == "missing"
    assert pooled_call(np.r_[np.full(14, 0.01), -0.05]).startswith("no difference")
    tiny = 0.002 + 0.0025 * np.linspace(-1, 1, 15)  # plain interval above 0, the corrected one across it
    assert c15_report.interval(tiny, False)[1] > 0 >= c15_report.interval(tiny)[1] and c15_report.interval(-tiny)[2] >= 0 > c15_report.interval(-tiny, False)[2]
    assert pooled_call(tiny) == "fill (fragile: the corrected interval includes 0)" and pooled_call(-tiny) == "missing (fragile: the corrected interval includes 0)"
    print("selftest passed: the call and its sign, the row comparison, the run finder, the read's printouts on random numbers, "
          "call 1's rule and call 2's thresholds")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["fit"] and len(argv) == 3:
        fit(argv[1], int(argv[2]))
    elif argv == ["--jobs"]:
        jobs()
    elif argv == ["--checks"]:
        checks()
    elif argv == ["--selftest"]:
        selftest()
    elif argv == ["--read"]:
        raise SystemExit(read())
    else:
        sys.exit(__doc__)

"""E226 (docs/tickets/imputation-protocol/112-tabpfn-sliced-h.md; plan 2026-12-09-h-replication, step 0b's sliced
read): the sliced Wasserstein score (E182's ``sw_score``) of H, the deployable readout, and of TabPFN v2's fill, on
E174's 26 MCAR variants at seeds 101/202/303. Nothing is trained or refitted; CPU only, on gorgona8.

    uv run --python 3.11 python -B scripts/experiments/tabpfn_sliced_report.py --checks     # no score
    uv run --python 3.11 python -B scripts/experiments/tabpfn_sliced_report.py --selftest
    uv run --python 3.11 python -B scripts/experiments/tabpfn_sliced_report.py              # the read, once

H's fills are E174's fold ledgers (``results/<variant>_s<seed>``, the loss checkpoint, no calibration). TabPFN's fills
are E174's cell files (``cells/<variant>_s<seed>/test_fold_<k>.csv``, written by ``hybrid_selection_rules.cells`` on
the same cells, column ``tabpfn``). Each is scored by E182's code unchanged (``sliced_run.run``, group ``reference``,
which also scores the mean/mode fill, the class fill, the shuffled control and the truth), with ``_run_dir`` pointed at
E174's run and, for TabPFN, ``_ledger`` returning the run's ledger with ``imputed`` replaced by TabPFN's fill. E182's
refitted baselines (``/scratch/diogoneiss/trident-2026-11-18-sliced/csv``, the same folds and cells) are read as they
are. The read prints two calls, never merged, both by E182's rule on ``sw_score`` over the variants its control
passes: H against the best strong baseline (step 0b's sliced level), and H against TabPFN. Then a labelled reprint
without ``biodeg`` (ADR 0026). Files go under ``<state>/csv/<H|TabPFN>``. Run from the checkout root.
"""

from __future__ import annotations

import json
import os
import socket
import sys

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):  # before numpy loads (ticket 112)
    os.environ.setdefault(_name, "4")
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import report_common as common  # noqa: E402
from scripts.experiments import sliced_run as e182  # noqa: E402
from src.training.imputation_metrics import NUMERICAL  # noqa: E402

E174 = (Path("/scratch/diogoneiss/trident-2026-11-10-hybrid-thesis-seeds"), "hybrid-thesis-seeds-2026-11-10")
E182_CSV = Path("/scratch/diogoneiss/trident-2026-11-18-sliced/csv")
STATE = Path("/scratch2/diogoneiss/trident-2026-12-12-tabpfn-sliced-h")
VARIANTS: tuple[str, ...] = e182.VARIANTS
SEEDS: tuple[int, ...] = e182.SEEDS
UNITS = [(v, s) for v in VARIANTS for s in SEEDS]
FILLS = ("H", "TabPFN")
REFITS = ("linear", "adr0007", "lgbm", "missforest")  # E182's refitted groups, read as they are
FREE = ("mean_mode", "class_fill", "shuffled", "truth")  # E182's methods that do not depend on the fill
CONFIRMATION = ("biodeg",)  # ADR 0026: a confirmation table; the reprint leaves it out
# E182's published call (ticket 71's Outcome, at Kc): TRIDENT − the best strong baseline on sw_score, 26 variants
E182_PRINTED = "better 9, no difference 6, worse 11 of 26 -> mixed"
Frames = dict[str, pd.DataFrame]
_E182_LEDGER = e182._ledger  # E182's own, bound once: score() patches the module's name


def one_run(root: Path) -> Path:
    found = sorted(root.glob("*/metrics/cv_summary.json"))
    assert len(found) == 1, f"{root}: {len(found)} finished runs"
    return found[0].parents[1]


def h_run(variant: str, seed: int) -> Path:
    return one_run(E174[0] / "results" / f"{variant}_s{seed}" / variant)


def cells_file(variant: str, seed: int, fold: int) -> Path:
    return E174[0] / "cells" / f"{variant}_s{seed}" / f"test_fold_{fold}.csv"


def tabpfn_ledger(run: Path, fold: int, variant: str, seed: int) -> pd.DataFrame:
    """The run's induced ledger (E182's ``_ledger``) with ``imputed`` replaced by TabPFN's fill of the same cells."""
    ledger = _E182_LEDGER(run, fold)
    theirs = pd.read_csv(cells_file(variant, seed, fold), dtype={"actual": object, "model": object, "tabpfn": object})
    merged = ledger[["row", "column"]].merge(theirs, on=["row", "column"], how="left", validate="one_to_one")
    assert len(merged) == len(ledger) == len(theirs) and not merged["tabpfn"].isna().any(), (variant, seed, fold, "cells")
    numeric = (ledger["kind"] == NUMERICAL).to_numpy()
    fill = merged["tabpfn"].to_numpy(dtype=object).copy()
    fill[numeric] = fill[numeric].astype(float)
    return ledger.assign(imputed=fill)


def path_of(which: str, variant: str, seed: int) -> Path:
    return STATE / "csv" / which / "csv" / f"{variant}_s{seed}__reference.csv"


def score(which: str, variant: str, seed: int) -> pd.DataFrame:
    """E182's ``reference`` group on E174's H ledger, or on it with TabPFN's fill; cached under the state."""
    path = path_of(which, variant, seed)
    if not path.exists():
        run = h_run(variant, seed)
        kept = (e182.STATE, e182._run_dir, e182._ledger)
        e182.STATE, e182._run_dir = STATE / "csv" / which, lambda variant, seed: run  # noqa: ARG005
        if which == "TabPFN":
            e182._ledger = lambda run, fold: tabpfn_ledger(run, fold, variant, seed)
        try:
            e182.run(variant, seed, "reference")
        finally:
            e182.STATE, e182._run_dir, e182._ledger = kept
    return pd.read_csv(path)


def levels_ok(variant: str, seed: int, run: Path) -> None:
    """TabPFN's categorical fills are categories E182's encoder knows: shown in the table or held by a hidden cell."""
    from src.training.data import prepare_dataset
    from src.training.types import DatasetSpec

    dataset = prepare_dataset(DatasetSpec.from_name(variant, None))
    features = dataset.frame.drop(columns=[dataset.label_column])
    ledgers = pd.concat([_E182_LEDGER(run, k) for k in range(1, 6)])
    for column in dataset.categorical_columns:
        known = set(features[column].dropna().astype(str)) | set(ledgers.loc[ledgers["column"] == column, "actual"].astype(str))
        for fold in range(1, 6):
            cells = pd.read_csv(cells_file(variant, seed, fold), dtype={"tabpfn": object})
            fills = set(cells.loc[cells["column"] == column, "tabpfn"].astype(str))
            assert fills <= known, (variant, seed, fold, column, "a TabPFN category the table does not have")


def checks() -> None:
    """No score: E174's runs, its cell files against the ledgers, E182's files."""
    store = common.parents(E174[1])
    machines: dict[str, set[str]] = {}
    for variant, seed in UNITS:
        run = h_run(variant, seed)
        conf = json.loads((run / "hyperparameters.json").read_text())
        assert (conf["DECODE_CHECKPOINT"], conf["DECODE_CALIBRATION"]) == ("loss", "none"), (variant, seed)
        assert len(store[(variant, seed)]) == 1 and store[(variant, seed)][0].decode_checkpoint == "loss", (variant, seed, "store")
        disk = (run / "metrics" / "raw_fold_metrics.csv").read_bytes()
        assert (common.artifact_path(store[(variant, seed)][0].uri) / "metrics" / "raw_fold_metrics.csv").read_bytes() == disk, (variant, seed, "artifact")
        for fold in range(1, 6):
            ledger = e182._ledger(run, fold)
            theirs = pd.read_csv(cells_file(variant, seed, fold), dtype={"actual": object, "model": object, "tabpfn": object})
            merged = ledger.merge(theirs, on=["row", "column"], how="inner", validate="one_to_one", suffixes=("", "_c"))
            assert len(merged) == len(ledger) == len(theirs), (variant, seed, fold, "cell sets")
            assert (merged["actual"].astype(str) == merged["actual_c"].astype(str)).all(), (variant, seed, fold, "truths")
            assert (merged["imputed"].astype(str) == merged["model"].astype(str)).all(), (variant, seed, fold, "H's fill")
            assert not merged["tabpfn"].isna().any(), (variant, seed, fold, "TabPFN's fill")
        for group in REFITS:
            frame = pd.read_csv(E182_CSV / f"{variant}_s{seed}__{group}.csv", usecols=["variant", "seed", "fold", "method", "rows", "machine"])
            assert sorted(set(frame["fold"])) == [1, 2, 3, 4, 5] and set(frame["variant"]) == {variant}, (variant, seed, group)
            machines.setdefault(common.table_of(variant), set()).update(frame["machine"])
        levels_ok(variant, seed, run)
    print(f"checks passed: {len(UNITS)} units (E174's 26 MCAR variants, seeds {list(SEEDS)}); each one H run on disk and in the "
          f"store (loss, none), its fold table's artifact byte-equal to the disk's; in every fold TabPFN's cell file on the "
          f"ledger's induced cells, the truths equal, its `model` column H's fill, no TabPFN null; E182's {len(REFITS)} "
          f"refitted groups present with five folds ({len(UNITS) * len(REFITS)} files); TabPFN's categorical fills among "
          f"the table's categories; E182's refits by table and machine: " + "; ".join(f"{t} {sorted(m)}" for t, m in machines.items()))


def folds_of(frame: pd.DataFrame, method: str, column: str) -> list[NDArray[np.float64]]:
    rows = frame[frame["method"] == method].sort_values(["seed", "fold"])
    return [rows.loc[rows["seed"] == s, column].to_numpy(dtype=float) for s in SEEDS]


def level(frame: pd.DataFrame, method: str, column: str) -> float:
    return float(np.concatenate(folds_of(frame, method, column)).mean())


def e182_call(worse: int, seen: int) -> str:
    """E182's rule (ticket 71): supported if worse on a quarter or fewer of the variants the control passes, refuted if
    on half or more, mixed otherwise; inconclusive when the control passes on fewer than 13."""
    return ("inconclusive" if seen < 13 else "supported" if 4 * worse <= seen else "refuted" if 2 * worse >= seen else "mixed")


def assemble(variant: str) -> pd.DataFrame:
    """One variant's rows: H and TabPFN as methods, the free methods from H's file, E182's refits."""
    parts = []
    for seed in SEEDS:
        h, t = score("H", variant, seed), score("TabPFN", variant, seed)
        free_h = h[h["method"].isin(FREE)].sort_values(["fold", "method"]).reset_index(drop=True)
        free_t = t[t["method"].isin(FREE)].sort_values(["fold", "method"]).reset_index(drop=True)
        cols = ["fold", "method", "impute_score", "dist_score", "sw", "sw_score", "rows"]
        assert free_h[cols].equals(free_t[cols]), (variant, seed, "the two scorings differ on what does not depend on the fill")
        assert float(h.loc[h["method"] == "trident", "gate"].max()) < 1e-9, (variant, seed, "H's ledger does not reproduce its run's impute_score")
        parts += [h[h["method"] == "trident"].assign(method="H"), t[t["method"] == "trident"].assign(method="TabPFN"), free_h.assign(seed=seed, variant=variant)]
        for group in REFITS:
            refit = pd.read_csv(E182_CSV / f"{variant}_s{seed}__{group}.csv")
            rows = h.loc[h["method"] == "trident"].sort_values("fold")["rows"].to_numpy()
            for name in refit["method"].unique():
                assert (refit.loc[refit["method"] == name].sort_values("fold")["rows"].to_numpy() == rows).all(), (variant, seed, group, "rows")
            parts.append(refit)
    return pd.concat(parts, ignore_index=True)


def study(frames: Mapping[str, pd.DataFrame], leave_out: Sequence[str] = ()) -> dict[str, dict[str, str]]:
    calls: dict[str, dict[str, str]] = {}
    for variant in VARIANTS:
        if common.table_of(variant) in leave_out:
            continue
        part = frames[variant]
        failed = sorted(m for m in e182.STRONG if float(part.loc[part["method"] == m, "gate"].max()) > e182.GATE)
        call = calls.setdefault(variant, {"control": "seen" if level(part, "shuffled", "sw_score") >= e182.CONTROL else "blind"})
        print(f"- `{variant}` ({call['control']}): H sw_score {level(part, 'H', 'sw_score'):.4f}, TabPFN {level(part, 'TabPFN', 'sw_score'):.4f}, "
              f"control {level(part, 'shuffled', 'sw_score'):.4f}" + (f"; refits outside E182's gate, not read: {failed}" if failed else ""))
        have = [n for n in e182.STRONG if n not in failed]
        assert have, (variant, "every strong refit outside E182's gate")
        for column in e182.SCORES:
            name = min(have, key=lambda n: level(part, n, column))
            for label, ours, theirs in (("H − strong", "H", name), ("H − TabPFN", "H", "TabPFN"), ("TabPFN − strong", "TabPFN", name)):
                v = common.verdict([a - b for a, b in zip(folds_of(part, ours, column), folds_of(part, theirs, column))],
                                   sesoi=e182.SESOI * level(part, theirs, column))
                call[f"{label}/{column}"] = v.call
                print(f"  - {label}{f' ({name})' if theirs == name else ''} on {column} {v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}] {v.call}")
    return calls


def verdicts(calls: Mapping[str, Mapping[str, str]], label: str) -> dict[str, str]:
    seen = [v for v in calls if calls[v]["control"] == "seen"]
    out = {}
    for name, key in (("Primary 1 (step 0b's sliced level), H − the best strong baseline", "H − strong/sw_score"),
                      ("Primary 2, H − TabPFN v2", "H − TabPFN/sw_score")):
        worse = [v for v in seen if calls[v][key] == "worse"]
        out[key] = e182_call(len(worse), len(seen))
        print(f"{name} on sw_score{label}, the {len(seen)} variants the control passes: "
              f"{common.tally(calls[v][key] for v in seen)}; worse on {worse} -> {out[key]}")
    for key in ("H − strong", "H − TabPFN", "TabPFN − strong"):
        for column in e182.SCORES:
            print(f"Secondary, {key} on {column}{label}, all variants: {common.tally(calls[v][f'{key}/{column}'] for v in calls)}")
    return out


def read() -> None:
    threads = {n: os.environ[n] for n in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    assert set(threads.values()) == {"4"}, threads
    if socket.gethostname() != "gorgona8":
        sys.exit("E226 is read on gorgona8, where E174's and E182's files are")
    checks()
    frames = {variant: assemble(variant) for variant in VARIANTS}
    print("\n# E226 read: sw_score of H (E174's ledgers) and of TabPFN v2 (E174's cell files), E182's code, 26 MCAR variants, seeds 101/202/303")
    calls = study(frames)
    print()
    verdicts(calls, "")
    print(f"Beside, no test: E182's published call at Kc (TRIDENT − the best strong baseline on sw_score): {E182_PRINTED}")
    print("\nReprint without biodeg's variants (ADR 0026: a confirmation table; the first calls stand):")
    verdicts(study(frames, CONFIRMATION), " without biodeg")


def selftest() -> None:
    assert len(UNITS) == 78 and len(VARIANTS) == 26 and SEEDS == (101, 202, 303)
    assert e182_call(3, 12) == "inconclusive" and e182_call(5, 20) == "supported" and e182_call(6, 20) == "mixed" and e182_call(10, 20) == "refuted"
    assert e182_call(11, 26) == "mixed"  # E182's own counts at Kc give its published call
    # the read's per-variant contrasts and the two calls on fabricated frames: H better than the strong tier, TabPFN better than H
    rng = np.random.default_rng(1)
    frames: dict[str, pd.DataFrame] = {}
    for variant in VARIANTS:
        rows = []
        for seed in SEEDS:
            for fold in range(1, 6):
                for method, base in (("H", 0.40), ("TabPFN", 0.30), ("shuffled", 0.50), ("missforest", 0.45), ("condexp", 0.60),
                                     ("softimpute", 0.61), ("ice", 0.62)):
                    value = base + rng.normal(0, 0.002)
                    rows.append({"variant": variant, "seed": seed, "fold": fold, "method": method, "sw_score": value,
                                 "dist_score": value, "impute_score": value, "gate": 0.0})
        frames[variant] = pd.DataFrame(rows)
    calls = study(frames)
    out = verdicts(calls, "")
    assert out == {"H − strong/sw_score": "supported", "H − TabPFN/sw_score": "refuted"}, out
    assert len(study(frames, CONFIRMATION)) == 23
    # TabPFN's ledger: a fabricated run with two folds' worth of cells swaps in the cell file's fill, and refuses a missing cell
    import tempfile

    global E174
    kept = E174
    try:
        with tempfile.TemporaryDirectory() as directory:
            E174 = (Path(directory), E174[1])
            run = Path(directory) / "run"
            (run / "imputation").mkdir(parents=True)
            ledger = pd.DataFrame({"row": [0, 1, 1], "column": ["a", "a", "b"], "kind": [NUMERICAL, NUMERICAL, "categorical"],
                                   "population": "induced", "actual": ["1.5", "2.5", "x"], "imputed": ["1.0", "2.0", "y"]})
            ledger.to_csv(run / "imputation" / "imputation_fold_1_cells.csv", index=False)
            cells = cells_file("v", 1, 1)
            cells.parent.mkdir(parents=True)
            pd.DataFrame({"row": [1, 0, 1], "column": ["a", "a", "b"], "kind": [NUMERICAL, NUMERICAL, "categorical"],
                          "actual": ["2.5", "1.5", "x"], "model": ["2.0", "1.0", "y"], "tabpfn": ["2.4", "1.4", "x"]}).to_csv(cells, index=False)
            swapped = tabpfn_ledger(run, 1, "v", 1)
            assert list(swapped["imputed"]) == [1.4, 2.4, "x"] and list(swapped["actual"]) == [1.5, 2.5, "x"]
            kept_ledger = e182._ledger
            try:  # the patch score() applies: E182's code calls its own name and gets TabPFN's fill, with no recursion
                e182._ledger = lambda run, fold: tabpfn_ledger(run, fold, "v", 1)
                assert list(e182._ledger(run, 1)["imputed"]) == [1.4, 2.4, "x"]
            finally:
                e182._ledger = kept_ledger
            assert e182._ledger is _E182_LEDGER
            pd.DataFrame({"row": [1, 0], "column": ["a", "a"], "kind": [NUMERICAL, NUMERICAL], "actual": ["2.5", "1.5"],
                          "model": ["2.0", "1.0"], "tabpfn": ["2.4", "1.4"]}).to_csv(cells, index=False)
            try:
                tabpfn_ledger(run, 1, "v", 1)
            except AssertionError:
                pass
            else:
                raise AssertionError("a cell file missing a ledger cell must refuse")
    finally:
        E174 = kept
    print("selftest passed: E182's rule (inconclusive, supported, mixed, refuted; E182's own 11 of 26 gives mixed); on "
          "fabricated variants the two calls come out supported (H against the strong tier) and refuted (H against TabPFN), "
          "the reprint without biodeg counts 23 variants; TabPFN's ledger takes the cell file's fill by (row, column), keeps "
          "the truths and kinds, works under score()'s patch of E182's _ledger, and refuses a cell file that misses a ledger cell")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv == ["--checks"]:
        checks()
    elif argv == ["--selftest"]:
        selftest()
    elif not argv:
        read()
    else:
        sys.exit(__doc__)

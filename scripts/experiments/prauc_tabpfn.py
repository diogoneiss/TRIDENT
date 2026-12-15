"""E204 (classification-step-zero/18): does TabPFN v2's classification lead over TRIDENT (E83) hold when scored by
PR AUC, on E202's folds?

    uv run --python 3.11 --extra tabpfn python -B scripts/experiments/prauc_tabpfn.py run <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/prauc_tabpfn.py --units          # "variant seed" lines
    uv run --python 3.11 python -B scripts/experiments/prauc_tabpfn.py --check          # counts and pairing, no score
    uv run --python 3.11 python -B scripts/experiments/prauc_tabpfn.py --selftest
    uv run --python 3.11 python -B scripts/experiments/prauc_tabpfn.py --tally

Nothing is tuned. TabPFN v2's classifier is fitted as E83 fitted it (``tabpfn_classification.run_pair``: v2's
checkpoints, 8 estimators, ``random_state`` 0, the context capped at ``CONTEXT_ROWS`` by a stratified fixed-seed
subsample, categorical features as vocabulary indices, the GPU) on each training split of E202's ten folds, and
saves the test rows, labels and class probabilities, plain and with ``balance_probabilities`` on (the same fit).
TRIDENT's arm is E202's saved probabilities, read as they are. letter (26 classes) is out: v2 allows 10.
Run from the checkout root, on gorgona8 only (E202's TRIDENT ran there; ADR 0035 keeps pairs on one machine).
"""

from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path
from typing import Any

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

from scripts.experiments import prauc_classification as e202  # noqa: E402

STATE = Path("/scratch2/diogoneiss/trident-2026-12-05-prauc-tabpfn")
VARIANTS = tuple(v for v in e202.VARIANTS if not v.startswith("letter_"))
SEEDS, FOLDS, LEVELS = e202.SEEDS, e202.FOLDS, e202.LEVELS
CHUNK = 2000
assert len(VARIANTS) == 24


def tabpfn_file(variant: str, seed: int, fold: int) -> Path:
    return STATE / "tabpfn" / f"{variant}_s{seed}_fold{fold}.npz"


def run(variant: str, seed: int) -> None:
    import importlib

    import torch
    from sklearn.model_selection import train_test_split

    from scripts.experiments.tabpfn_classification import _matrix
    from src.embedder import as_category_strings
    from src.training.data import build_folds, prepare_dataset
    from src.training.tabpfn_baseline import _NOT_A_CLASS, CONTEXT_ROWS, N_ESTIMATORS, TABPFN_SEED
    from src.training.types import DatasetSpec

    if all(tabpfn_file(variant, seed, k).exists() for k in range(1, FOLDS + 1)):
        return
    if not torch.cuda.is_available():  # a CPU fit differs from a GPU one (E86): fail rather than mix devices
        sys.exit(f"no CUDA device: {variant} s{seed} not run")
    warnings.filterwarnings("ignore")
    started = time.time()
    tabpfn = importlib.import_module("tabpfn")
    version = importlib.import_module("tabpfn.constants").ModelVersion.V2
    dataset = prepare_dataset(DatasetSpec.from_name(variant, None))
    label = dataset.label_column
    features = dataset.frame.drop(columns=[label])
    categorical = list(dataset.categorical_columns)
    y_all = dataset.frame[label].to_numpy()
    classes = int(y_all.max()) + 1
    for k, fold in enumerate(build_folds(dataset.frame, label, FOLDS, seed), start=1):
        if tabpfn_file(variant, seed, k).exists():
            continue
        train_index, test_index = np.asarray(fold.train_indices), np.asarray(fold.test_indices)
        train, test = features.iloc[train_index].reset_index(drop=True), features.iloc[test_index].reset_index(drop=True)
        y_train, y_test = y_all[train_index], y_all[test_index]
        vocabulary = {c: sorted(set(as_category_strings(train[c]).tolist()) - _NOT_A_CLASS) for c in categorical}
        x_train, x_test = _matrix(train, categorical, vocabulary), _matrix(test, categorical, vocabulary)
        if len(x_train) > CONTEXT_ROWS:
            keep, _ = train_test_split(np.arange(len(x_train)), train_size=CONTEXT_ROWS, stratify=y_train, random_state=TABPFN_SEED)
            x_train, y_train = x_train[np.sort(keep)], y_train[np.sort(keep)]
        classifier = tabpfn.TabPFNClassifier.create_default_for_version(
            version, n_estimators=N_ESTIMATORS, random_state=TABPFN_SEED,
            categorical_features_indices=[list(features.columns).index(c) for c in categorical] or None, device="cuda")
        numpy_state = np.random.get_state()
        try:
            arms = {}
            with torch.random.fork_rng(devices=[0]):
                classifier.fit(x_train, y_train)
                for name, balanced in (("plain", False), ("balanced", True)):
                    classifier.balance_probabilities = balanced
                    proba = np.concatenate([classifier.predict_proba(x_test[i:i + CHUNK]) for i in range(0, len(x_test), CHUNK)])
                    full = np.zeros((len(x_test), classes))
                    full[:, np.asarray(classifier.classes_, dtype=int)] = proba  # a class absent from the context scores 0
                    arms[name] = full
        finally:
            np.random.set_state(numpy_state)
        path = tabpfn_file(variant, seed, k)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.stem + ".partial.npz")
        np.savez(partial, test_indices=test_index, test_labels=y_test, test_probabilities=arms["plain"],
                 test_probabilities_balanced=arms["balanced"], context_rows=len(x_train))
        partial.rename(path)
    print(f"CELL_DONE tabpfn {variant} {seed}: {time.time() - started:.0f} s", flush=True)


def units() -> list[str]:
    from scripts.experiments.cls_stage2_run import ROWS

    order = sorted(VARIANTS, key=lambda v: (-ROWS[v.split("_")[0]], v))
    return [f"{v} {s}" for v in order for s in SEEDS]


def load() -> pd.DataFrame:
    """One row per (variant, seed, fold, arm); asserts that TabPFN's test rows and labels are TRIDENT's."""
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            files = e202.trident_files(variant, seed)
            assert len(files) == FOLDS, (variant, seed, len(files))
            for k, path in enumerate(files, start=1):
                t, p = np.load(path), np.load(tabpfn_file(variant, seed, k))
                assert np.array_equal(t["test_indices"], p["test_indices"]), (variant, seed, k, "test rows differ")
                assert np.array_equal(t["test_labels"], p["test_labels"]), (variant, seed, k, "labels differ")
                for arm, proba in (("trident", t["test_probabilities"]), ("tabpfn", p["test_probabilities"]),
                                   ("tabpfn_balanced", p["test_probabilities_balanced"])):
                    assert np.isfinite(proba).all() and np.allclose(proba.sum(axis=1), 1.0, atol=1e-4), (variant, seed, k, arm)
                    labels = t["test_labels"]
                    rows.append({"variant": variant, "level": variant.rsplit("_", 1)[1][:2], "seed": seed, "fold": k, "arm": arm,
                                 "pr_auc": e202.pr_auc(labels, proba),
                                 "f1_macro": float(f1_score(labels, proba.argmax(axis=1), average="macro"))})
    return pd.DataFrame(rows)


def check() -> None:
    done = sum(all(tabpfn_file(v, s, k).exists() for k in range(1, FOLDS + 1)) for v in VARIANTS for s in SEEDS)
    print(f"TabPFN units {done}/{len(VARIANTS) * len(SEEDS)}")
    if done == len(VARIANTS) * len(SEEDS):
        frame = load()
        print(f"pairing with E202's TRIDENT files, finiteness and row sums: ok on {len(frame)} rows")


def _verdicts(frame: pd.DataFrame, column: str, arm: str) -> dict[str, Any]:
    from scripts.experiments import report_common as common

    wide = frame.pivot_table(index=["level", "seed", "variant", "fold"], columns="arm", values=column).reset_index()
    out = {}
    for level in LEVELS:
        part = wide[wide["level"] == level]
        # TRIDENT − TabPFN, so the rule's "better" (below zero) means TabPFN higher
        per_seed = [(part[part["seed"] == s]["trident"] - part[part["seed"] == s][arm]).to_numpy(dtype=float) for s in SEEDS]
        out[level] = (common.verdict(per_seed), sum(len(d) for d in per_seed))
    return out


def tally() -> int:
    frame = load()
    words = {"better": "TabPFN higher", "worse": "TabPFN lower", "none": "no verdict", "equivalent": "equivalent"}
    calls: dict[str, str] = {}
    for column, arm, title in (("pr_auc", "tabpfn", "PR AUC, TabPFN as fitted (primary)"),
                               ("f1_macro", "tabpfn", "macro-F1, the same fits (beside, no call)"),
                               ("pr_auc", "tabpfn_balanced", "PR AUC, TabPFN with balance_probabilities (beside, no call)"),
                               ("f1_macro", "tabpfn_balanced", "macro-F1, TabPFN with balance_probabilities (beside, no call)")):
        print(f"\n## {title}: TabPFN − TRIDENT, paired by (variant, seed, fold)")
        verdicts = _verdicts(frame, column, arm)
        for level in LEVELS:
            v, n = verdicts[level]
            print(f"- {level}nan: {-v.mean:+.4f} [{-v.high:+.4f}, {-v.low:+.4f}] seeds "
                  f"{', '.join(f'{-s:+.4f}' for s in v.seeds)} ({n} pairs) -> {words[v.call]}")
        if (column, arm) == ("pr_auc", "tabpfn"):
            c = [verdicts[lv][0].call for lv in LEVELS]
            higher, lower = c.count("better"), c.count("worse")
            calls["lead"] = "leads" if higher >= 2 and lower == 0 else ("trails" if lower >= 2 else "neither")
    print("\n## Call (PR AUC, E99's rule)")
    print(f"- TabPFN {calls['lead']} TRIDENT -> E204: "
          + {"leads": "holds", "trails": "reversed", "neither": "mixed"}[calls["lead"]])
    print("\n## Per table, PR AUC, TabPFN − TRIDENT, mean over seeds and folds (descriptive)")
    wide = frame.pivot_table(index=["variant", "seed", "fold"], columns="arm", values="pr_auc").reset_index()
    for variant in VARIANTS:
        part = wide[wide["variant"] == variant]
        print(f"- {variant}: {(part['tabpfn'] - part['trident']).mean():+.4f}")
    return 0


def selftest() -> None:
    assert len(units()) == 72 and not any(u.startswith("letter_") for u in units())
    assert tabpfn_file("kc2_40nan", 6047, 3).name == "kc2_40nan_s6047_fold3.npz"
    print("selftest ok")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["run"] and len(argv) == 3 and argv[1] in VARIANTS and int(argv[2]) in SEEDS:
        run(argv[1], int(argv[2]))
    elif argv == ["--units"]:
        print("\n".join(units()))
    elif argv == ["--check"]:
        check()
    elif argv == ["--selftest"]:
        selftest()
    elif argv == ["--tally"]:
        sys.exit(tally())
    else:
        sys.exit(__doc__)

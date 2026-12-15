"""E202 (classification-step-zero/17): does TRIDENT still lead MLP and SAINT at 40–80nan when classification
is scored by PR AUC instead of macro-F1?

    uv run --python 3.11 python -B scripts/experiments/prauc_classification.py trident <variant> <seed>
    uv run --python 3.11 --extra deep-baselines python -B scripts/experiments/prauc_classification.py baseline <model> <variant>
    uv run --python 3.11 python -B scripts/experiments/prauc_classification.py --units trident|baseline   # units, dearest first
    uv run --python 3.11 python -B scripts/experiments/prauc_classification.py --check      # counts and pairing, no score
    uv run --python 3.11 python -B scripts/experiments/prauc_classification.py --selftest
    uv run --python 3.11 python -B scripts/experiments/prauc_classification.py --tally

Nothing is tuned. TRIDENT runs each variant's E98 configuration (copied into ``STATE/e98``) with
``--export_test_probabilities`` at three fresh seeds on ten folds, MLflow tag ``experiment=EXPERIMENT``;
MLP and SAINT run E99's configurations (E111's ``e99_json``) with E99's recipe on the same folds, and save the
same arrays. PR AUC is the one-vs-rest average precision of each class present in the test fold, averaged
over those classes (macro). Run from the checkout root.
"""

from __future__ import annotations

import gc
import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import average_precision_score, f1_score  # type: ignore[attr-defined]  # noqa: E402

from scripts.experiments.cls_stage2_run import VARIANTS as ALL_VARIANTS  # noqa: E402

STATE = Path("/scratch2/diogoneiss/trident-2026-12-04-prauc")
E99_JSON = Path("/scratch2/diogoneiss/trident-2026-11-01-deep-e111/e99_json")
EXPERIMENT = "step-zero-prauc-2026-12-04"
SEEDS = (6047, 9461, 2738)  # never used in the project
FOLDS = 10
LEVELS = ("40", "60", "80")
VARIANTS = tuple(v for v in ALL_VARIANTS if v.rsplit("_", 1)[1][:2] in LEVELS)
MODELS = ("mlp", "saint")
assert len(VARIANTS) == 27


def pr_auc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Macro one-vs-rest average precision over the classes present in ``labels``; a class absent
    from the test fold has no precision-recall curve and is left out."""
    present = np.unique(labels)
    return float(np.mean([average_precision_score(labels == c, probabilities[:, c]) for c in present]))


def minority_ap(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """A binary table's average precision of the class rarer in the test fold (beside, no call)."""
    values, counts = np.unique(labels, return_counts=True)
    c = int(values[np.argmin(counts)])
    return float(average_precision_score(labels == c, probabilities[:, c]))


def config(variant: str) -> dict[str, Any]:
    found = sorted(STATE.glob(f"e98/*/{variant}/{variant}/optuna_*/best_hyperparameters.json"))
    if not found or len({p.parent.parent.parent.parent.name for p in found}) != 1:
        sys.exit(f"{variant}: no E98 configuration, or one on both machines")
    return dict(json.loads(found[-1].read_text()))  # stage4_trident.best_config's pick: the latest study


def trident_dir(variant: str, seed: int) -> Path:
    return STATE / "trident" / f"{variant}_s{seed}"


def trident_files(variant: str, seed: int) -> list[Path]:
    return sorted(trident_dir(variant, seed).glob("metrics/**/test_probabilities_fold_*.npz"),
                  key=lambda p: int(p.stem.rsplit("_", 1)[1]))


def trident(variant: str, seed: int) -> None:
    from train import main as train_main

    if len(trident_files(variant, seed)) == FOLDS:
        print("CELL_DONE trident", variant, seed, "skipped: finished", flush=True)
        return
    out = trident_dir(variant, seed)
    train_main(Namespace(
        dataset_name=variant, label_column="class", output_dir=str(out / "results"), metrics_dir=str(out / "metrics"),
        disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=FOLDS, task="classification",
        lr_scheduler="cosine_legacy", hyperparams_override=config(variant), export_test_probabilities=True,
        mlflow_tags={"experiment": EXPERIMENT, "arm": "trident_tuned"},
    ), return_metrics=True)
    print("CELL_DONE trident", variant, seed, f"{len(trident_files(variant, seed))} probability files", flush=True)


def baseline_file(model: str, variant: str, seed: int, fold: int) -> Path:
    return STATE / "baselines" / f"{model}_{variant}_s{seed}_fold{fold}.npz"


def baseline(model: str, variant: str) -> None:
    import torch

    from scripts.experiments import deep_baselines as dl
    from src.training.data import build_folds

    params = json.loads((E99_JSON / f"{model}_{variant}.json").read_text())["best_params"]
    dataset = dl._dataset(variant)
    for seed in SEEDS:
        if all(baseline_file(model, variant, seed, k).exists() for k in range(1, FOLDS + 1)):
            continue
        splits = build_folds(dataset.frame, dataset.label_column, FOLDS, seed)
        for k, frames in enumerate(dl._folds(dataset, seed), start=1):
            fitted = dl._fit(model, params, frames, dataset.label_column, list(dataset.categorical_columns), seed, probabilities=True)
            path = baseline_file(model, variant, seed, k)
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_name(path.stem + ".partial.npz")
            np.savez(partial, test_indices=np.asarray(splits[k - 1].test_indices), test_labels=fitted["test_labels"],
                     test_probabilities=fitted["test_probabilities"], f1_macro=fitted["f1_macro"])
            partial.rename(path)
            gc.collect()
            torch.cuda.empty_cache()
    print("CELL_DONE baseline", model, variant, flush=True)


def units(kind: str) -> list[str]:
    from scripts.experiments.cls_stage2_run import ROWS

    order = sorted(VARIANTS, key=lambda v: (-ROWS[v.split("_")[0]], v))
    if kind == "trident":
        return [f"trident {v} {s}" for v in order for s in SEEDS]
    return [f"baseline {m} {v}" for v in order for m in ("saint", "mlp")]


def _trident_fold_f1(variant: str, seed: int) -> pd.Series:
    (found,) = sorted(trident_dir(variant, seed).rglob("raw_fold_metrics.csv"))
    return pd.read_csv(found).sort_values("fold")["f1_macro"].reset_index(drop=True)


def load() -> pd.DataFrame:
    """One row per (variant, seed, fold, arm) with PR AUC, macro-F1 from the probabilities and, on a binary
    table, the minority class's average precision; asserts the pairing and the F1 reproduction."""
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            files = trident_files(variant, seed)
            assert len(files) == FOLDS, (variant, seed, len(files))
            logged = _trident_fold_f1(variant, seed)
            for k, path in enumerate(files, start=1):
                t = np.load(path)
                arms = {"trident": (t, float(logged[k - 1]))}
                for model in MODELS:
                    b = np.load(baseline_file(model, variant, seed, k))
                    assert np.array_equal(np.sort(b["test_indices"]), np.sort(t["test_indices"])), (variant, seed, k, model)
                    arms[model] = (b, float(b["f1_macro"]))
                for arm, (saved, f1_logged) in arms.items():
                    labels, proba = saved["test_labels"], saved["test_probabilities"]
                    f1 = float(f1_score(labels, proba.argmax(axis=1), average="macro"))
                    assert abs(f1 - f1_logged) < 1e-9, (variant, seed, k, arm, "argmax of the probabilities is not the scored prediction")
                    rows.append({"variant": variant, "level": variant.rsplit("_", 1)[1][:2], "seed": seed, "fold": k, "arm": arm,
                                 "pr_auc": pr_auc(labels, proba), "f1_macro": f1,
                                 "minority_ap": minority_ap(labels, proba) if proba.shape[1] == 2 else np.nan})
    return pd.DataFrame(rows)


def check() -> None:
    """No score: unit counts, then the pairing and F1 reproduction on every finished variant."""
    done_t = sum(len(trident_files(v, s)) == FOLDS for v in VARIANTS for s in SEEDS)
    done_b = sum(all(baseline_file(m, v, s, k).exists() for s in SEEDS for k in range(1, FOLDS + 1)) for m in MODELS for v in VARIANTS)
    print(f"TRIDENT cells {done_t}/{len(VARIANTS) * len(SEEDS)}; baseline units {done_b}/{len(VARIANTS) * len(MODELS)}")
    if done_t == len(VARIANTS) * len(SEEDS) and done_b == len(VARIANTS) * len(MODELS):
        frame = load()
        print(f"pairing and F1 reproduction: ok on {len(frame)} rows")


def _calls(frame: pd.DataFrame, column: str) -> dict[str, dict[str, Any]]:
    from scripts.experiments import report_common as common

    wide = frame.pivot_table(index=["variant", "level", "seed", "fold"], columns="arm", values=column).reset_index()
    out: dict[str, dict[str, Any]] = {}
    for model in MODELS:
        out[model] = {}
        for level in LEVELS:
            part = wide[(wide["level"] == level)].dropna(subset=["trident", model])
            # baseline − TRIDENT, so the rule's "better" (below zero) means TRIDENT higher
            per_seed = [(part[part["seed"] == s][model] - part[part["seed"] == s]["trident"]).to_numpy(dtype=float) for s in SEEDS]
            out[model][level] = (common.verdict(per_seed), sum(len(d) for d in per_seed))
    return out


def tally() -> int:
    frame = load()
    words = {"better": "TRIDENT higher", "worse": "TRIDENT lower", "none": "no verdict", "equivalent": "equivalent"}
    leads: dict[str, str] = {}
    for column, title in (("pr_auc", "PR AUC (primary)"), ("f1_macro", "macro-F1 (beside, no call)"),
                          ("minority_ap", "minority-class average precision, binary tables only (beside, no call)")):
        print(f"\n## {title}")
        calls = _calls(frame, column)
        for model in MODELS:
            for level in LEVELS:
                v, n = calls[model][level]
                print(f"- {level}nan TRIDENT − {model}: {-v.mean:+.4f} [{-v.high:+.4f}, {-v.low:+.4f}] seeds "
                      f"{', '.join(f'{-s:+.4f}' for s in v.seeds)} ({n} pairs) -> {words[v.call]}")
            if column == "pr_auc":
                c = [calls[model][lv][0].call for lv in LEVELS]
                higher, lower = c.count("better"), c.count("worse")
                leads[model] = "leads" if higher >= 2 and lower == 0 else ("trails" if lower >= 2 else "neither")
    print("\n## Call (PR AUC, E99's rule)")
    for model in MODELS:
        print(f"- TRIDENT {leads[model]} {model}")
    holds = all(v == "leads" for v in leads.values())
    refuted = any(v == "trails" for v in leads.values())
    print("- E202:", "holds" if holds else ("refuted" if refuted else "mixed"))
    print("\n## Per table, PR AUC, TRIDENT − baseline, mean over seeds and folds (descriptive)")
    wide = frame.pivot_table(index=["variant", "seed", "fold"], columns="arm", values="pr_auc").reset_index()
    for variant in VARIANTS:
        part = wide[wide["variant"] == variant]
        print(f"- {variant}: " + ", ".join(f"− {m} {(part['trident'] - part[m]).mean():+.4f}" for m in MODELS))
    return 0


def selftest() -> None:
    labels = np.array([0, 0, 1, 1, 2])
    perfect = np.eye(3)[labels]
    assert pr_auc(labels, perfect) == 1.0
    # class 2 absent from the fold: left out, not counted as zero
    assert pr_auc(np.array([0, 1, 1]), np.eye(3)[[0, 1, 1]]) == 1.0
    worst = np.eye(2)[1 - np.array([0, 0, 0, 1])]
    assert abs(minority_ap(np.array([0, 0, 0, 1]), worst) - 0.25) < 1e-12
    v = Namespace(call="better", mean=-0.02, low=-0.03, high=-0.01, seeds=(-0.02,) * 3)
    assert f"{-v.mean:+.4f}" == "+0.0200"
    print("selftest ok")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["trident"] and len(argv) == 3 and argv[1] in VARIANTS and int(argv[2]) in SEEDS:
        trident(argv[1], int(argv[2]))
    elif argv[:1] == ["baseline"] and len(argv) == 3 and argv[1] in MODELS and argv[2] in VARIANTS:
        baseline(argv[1], argv[2])
    elif argv[:1] == ["--units"] and len(argv) == 2 and argv[1] in ("trident", "baseline"):
        print("\n".join(units(argv[1])))
    elif argv == ["--check"]:
        check()
    elif argv == ["--selftest"]:
        selftest()
    elif argv == ["--tally"]:
        sys.exit(tally())
    else:
        sys.exit(__doc__)

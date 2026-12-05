"""E207 (imputation-protocol/94): E205's MNAR arm on fresh seeds. By downstream PR AUC, is TRIDENT's fill (arm A)
ahead of TabPFN's under MNAR, where E205 had no verdict (+0.0044 [-0.0016, +0.0104])?

    uv run --python 3.11 python -B scripts/experiments/imputer_prauc_mnar.py --lanes <queues>   # "lane arm variant seed" lines
    DECODE_METRIC_STATE=<STATE> python -B scripts/experiments/imputer_utility_cells.py train <arm> <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/imputer_prauc_mnar.py --units            # "state variant seed group" lines
    DOWNSTREAM_OUT=<STATE> python -B scripts/experiments/imputer_utility.py run <state> <variant> <seed> <group>
    uv run --python 3.11 python -B scripts/experiments/imputer_prauc_mnar.py --check            # counts, no score
    uv run --python 3.11 python -B scripts/experiments/imputer_prauc_mnar.py --tally            # the read

E147's four MNAR variants (``probit_60nan``), three seeds no study of this question has used. Everything runs on
medusa1 (gorgona8's GPU is down): E145's two arms through ``imputer_utility_cells.py`` (the checkout's default
imputation run, ``--decode_calibration none``; arm B adds ``--decode_metric dist_score``), then the ``trident`` and
``tabpfn`` groups of ``imputer_utility.run`` as E205 ran them. The CSVs come back to ``OUT`` for the read.
Run from the checkout root.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

STATE = "/scratch/diogoneiss/trident-2026-12-05-mnar-fresh"  # medusa1: cells, ledgers and CSVs
OUT = Path("/scratch2/diogoneiss/trident-2026-12-05-mnar-fresh")  # gorgona8: the CSVs copied back
VARIANTS = tuple(f"{t}_probit_60nan" for t in ("spambase", "vehicle", "biodeg", "kc2"))
SEEDS = (1717, 8484, 9595)
GROUPS = ("tabpfn", "trident")
LEARNERS = ("logistic", "mlp")


def lanes(queues: int) -> list[str]:
    """Both arms of a (variant, seed) pair in one lane; spambase, the dearest, first so the lanes end together."""
    pairs = sorted(((v, s) for v in VARIANTS for s in SEEDS), key=lambda p: (not p[0].startswith("spambase"), p[1], p[0]))
    return [f"{k % queues + 1} {arm} {v} {s}" for k, (v, s) in enumerate(pairs) for arm in ("A", "B")]


def units() -> list[str]:
    return [f"{STATE} {v} {s} {g}" for g in GROUPS for v in VARIANTS for s in SEEDS]


def _files() -> dict[tuple[str, int, str], Path]:
    return {(v, s, g): OUT / "csv_imputers" / f"{v}_s{s}__{g}.csv" for v in VARIANTS for s in SEEDS for g in GROUPS}


def load() -> pd.DataFrame:
    files = _files()
    assert all(p.exists() for p in files.values()), "a unit is missing"
    data = pd.concat([pd.read_csv(p) for p in files.values()], ignore_index=True)
    assert len(data) == 25 * len(VARIANTS) * len(SEEDS), f"{len(data)} rows, not 300: a unit is short"
    for kind in ("f1", "prauc"):
        for protocol in ("complete", "own"):
            data[f"{kind}_{protocol}"] = data[[f"{kind}_{protocol}_{learner}" for learner in LEARNERS]].mean(axis=1)
    return data


def check() -> None:
    """No score: units present, 25 rows per (variant, seed), the methods, and no NaN in the primary's PR AUC."""
    files = _files()
    done = sum(p.exists() for p in files.values())
    print(f"units {done}/{len(files)}")
    if done < len(files):
        return
    data = load()
    per = data.groupby(["variant", "seed"]).size()
    print(f"rows per (variant, seed): min {per.min()}, max {per.max()} over {len(per)} pairs")
    methods = sorted(set(data["method"]))
    print("methods:", ", ".join(methods))
    assert {"trident_A", "tabpfn"} <= set(methods), "an imputer is missing"
    columns = [f"prauc_{p}_{learner}" for p in ("complete", "own") for learner in LEARNERS]
    part = data[data["method"].isin(["trident_A", "tabpfn"])]
    print(f"PR AUC finite on every trident_A and tabpfn row ({len(part)}): {bool(np.isfinite(part[columns].to_numpy(dtype=float)).all())}")


def tally() -> int:
    from scripts.experiments import report_common as common

    data = load()
    words = {"better": "TRIDENT higher", "worse": "TRIDENT lower", "none": "no verdict", "equivalent": "equivalent"}
    for measure, title in (("prauc_complete", "PR AUC (primary)"), ("f1_complete", "macro-F1, the same fits (beside, no call)"),
                           ("prauc_own", "PR AUC, learner fitted on each imputer's own rows (beside, no call)")):
        wide = data.pivot_table(index=["variant", "seed", "fold"], columns="method", values=measure).reset_index()
        # TabPFN − TRIDENT, so the rule's "better" (below zero) means TRIDENT higher
        per_seed = [(wide[wide["seed"] == s]["tabpfn"] - wide[wide["seed"] == s]["trident_A"]).to_numpy(dtype=float) for s in SEEDS]
        v = common.verdict(per_seed)
        print(f"\n## {title}: TRIDENT A − TabPFN under MNAR, mean of logistic regression and the MLP, paired by (variant, seed, fold)")
        print(f"- {-v.mean:+.4f} [{-v.high:+.4f}, {-v.low:+.4f}] seeds {', '.join(f'{-x:+.4f}' for x in v.seeds)} "
              f"({sum(len(d) for d in per_seed)} pairs) -> {words[v.call]}")
        if measure == "prauc_complete":
            print("- per variant (descriptive):", ", ".join(
                f"{var} {float((g['trident_A'] - g['tabpfn']).mean()):+.4f}" for var, g in wide.groupby("variant")))
    print("\n## Levels, mean PR AUC (complete) by imputer (descriptive)")
    print(data.groupby("method")["prauc_complete"].mean().round(4).to_string())
    return 0


def selftest() -> None:
    lines = lanes(4)
    assert len(lines) == 24 and lines[0].split()[1:] == ["A", "spambase_probit_60nan", "1717"]
    assert {line.split()[0] for line in lines} == {"1", "2", "3", "4"}
    pairs: dict[tuple[str, str], set[str]] = {}
    for line in lines:
        lane, _, v, s = line.split()
        pairs.setdefault((v, s), set()).add(lane)
    assert all(len(x) == 1 for x in pairs.values()), "a pair's arms are split between lanes"
    assert len(units()) == 24 and units()[0].endswith(" tabpfn")
    print("selftest ok")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["--lanes"] and len(argv) == 2:
        print("\n".join(lanes(int(argv[1]))))
    elif argv == ["--units"]:
        print("\n".join(units()))
    elif argv == ["--check"]:
        check()
    elif argv == ["--tally"]:
        sys.exit(tally())
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)

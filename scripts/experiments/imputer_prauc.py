"""E203 (imputation-protocol/91): does E147's downstream picture of TRIDENT's fill against the strong imputers change
when the classifier is scored by PR AUC instead of macro-F1?

    uv run --python 3.11 python -B scripts/experiments/imputer_prauc.py --units      # "state variant seed group" lines
    DOWNSTREAM_OUT=<OUT> uv run --python 3.11 python -B scripts/experiments/imputer_utility.py run <state> <variant> <seed> <group>
    uv run --python 3.11 python -B scripts/experiments/imputer_prauc.py --check      # counts and E147 reproduction, no score
    uv run --python 3.11 python -B scripts/experiments/imputer_prauc.py --tally
    uv run --python 3.11 python -B scripts/experiments/imputer_prauc.py --units-e205 <root>   # E205's 132 units, states under <root>
    uv run --python 3.11 python -B scripts/experiments/imputer_prauc.py --check-tabpfn   # counts and E147 reproduction, no score
    uv run --python 3.11 python -B scripts/experiments/imputer_prauc.py --tally-tabpfn   # E205's read

E205 (imputation-protocol/92) adds the ``tabpfn`` group (TabPFN v2 as imputer, GPU, ``--extra tabpfn``), E147's
fifth strong imputer, which E203 left out for want of a GPU. It runs on medusa1 with the ``trident`` group rerun
there, so TRIDENT's fill and TabPFN's are scored on one machine (ADR 0035), and its CSVs come back to ``E205_OUT``.

CPU only. E147's 22 variants (12 MCAR, 6 MAR, 4 MNAR), seeds 42/7/13, five folds; the groups ``trident`` (arms A and B
from E145's and E147's ledgers, the mean/mode fill, the truth), ``missforest`` and ``linear`` (condexp, SoftImpute,
ICE), refitted as E147 did. ``imputer_utility.run`` now records, beside each learner's macro-F1, its PR AUC (E202's
definition). Run from the checkout root.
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

OUT = Path("/scratch2/diogoneiss/trident-2026-12-04-imputer-prauc")
E147 = Path("/scratch2/diogoneiss/trident-2026-11-05-downstream-utility/csv_imputers")
MCAR_STATE = "/scratch2/diogoneiss/trident-2026-11-05-decode-metric"
MECH_STATE = "/scratch2/diogoneiss/trident-2026-11-05-mechanisms"
TABLES6 = ("kr-vs-kp", "spambase", "credit-g", "vehicle", "biodeg", "kc2")
VARIANTS = (tuple(f"{t}_{lv}nan" for t in ("kr-vs-kp", "spambase", "credit-g") for lv in (40, 60, 80))
            + tuple(f"{t}_60nan" for t in ("vehicle", "biodeg", "kc2"))
            + tuple(f"{t}_marf_60nan" for t in TABLES6)
            + tuple(f"{t}_probit_60nan" for t in ("spambase", "vehicle", "biodeg", "kc2")))
SEEDS = (42, 7, 13)
GROUPS = ("trident", "missforest", "linear")
STRONG = ("missforest", "condexp", "softimpute", "ice")  # E147's strong tier without TabPFN (no GPU here)
LEARNERS = ("logistic", "mlp")
MECHANISMS = ("MCAR", "MAR", "MNAR")
assert len(VARIANTS) == 22


def mechanism(variant: str) -> str:
    return "MAR" if "_marf_" in variant else ("MNAR" if "_probit_" in variant else "MCAR")


def units() -> list[str]:
    return [f"{MECH_STATE if mechanism(v) != 'MCAR' else MCAR_STATE} {v} {s} {g}" for v in VARIANTS for s in SEEDS for g in GROUPS]


def _files(root: Path) -> dict[tuple[str, int, str], Path]:
    return {(v, s, g): root / f"{v}_s{s}__{g}.csv" for v in VARIANTS for s in SEEDS for g in GROUPS}


def load() -> pd.DataFrame:
    files = _files(OUT / "csv_imputers")
    assert all(p.exists() for p in files.values()), "a unit is missing"
    data = pd.concat([pd.read_csv(p) for p in files.values()], ignore_index=True)
    assert len(data) == 40 * len(VARIANTS) * len(SEEDS), f"{len(data)} rows, not 2,640: a unit is short"
    data["mechanism"] = data["variant"].map(mechanism)
    for kind in ("f1", "prauc"):
        for protocol in ("complete", "own"):
            data[f"{kind}_{protocol}"] = data[[f"{kind}_{protocol}_{learner}" for learner in LEARNERS]].mean(axis=1)
    return data


def check() -> None:
    """No score: counts, then how exactly this run's F1 reproduces E147's on the same (fold, imputer)."""
    files = _files(OUT / "csv_imputers")
    done = sum(p.exists() for p in files.values())
    print(f"units {done}/{len(files)}")
    if done < len(files):
        return
    new = load()
    columns = [f"f1_{protocol}_{learner}" for protocol in ("complete", "own") for learner in LEARNERS]
    old = pd.concat([pd.read_csv(E147 / p.name) for p in files.values()], ignore_index=True)
    key = ["variant", "seed", "fold", "group", "method"]
    both = new.merge(old[key + columns], on=key, suffixes=("", "_e147"), validate="one_to_one")
    assert len(both) == len(new), "a (fold, imputer) of this run is missing from E147"
    for group in GROUPS:
        part = both[both["group"] == group]
        gap = np.max([np.abs(part[c] - part[f"{c}_e147"]).max() for c in columns])
        exact = int(np.all([np.isclose(part[c], part[f"{c}_e147"], rtol=0, atol=1e-12) for c in columns], axis=0).sum())
        print(f"{group}: {exact}/{len(part)} rows reproduce E147's four F1 values exactly; largest difference {gap:.2e}")
    methods = set(new["method"])
    assert {"trident_A", *STRONG} <= methods, f"an imputer is missing: {sorted(methods)}"
    print("imputers present:", ", ".join(sorted(methods)))


def tally() -> int:
    from scripts.experiments import report_common as common

    data = load()
    words = {"better": "TRIDENT higher", "worse": "TRIDENT lower", "none": "no verdict", "equivalent": "equivalent"}
    calls: dict[str, dict[tuple[str, str], str]] = {}
    for measure, title in (("prauc_complete", "PR AUC (primary)"), ("f1_complete", "macro-F1, the same fits (the reading compared against)"),
                           ("prauc_own", "PR AUC, learner fitted on each imputer's own rows (beside, no call)")):
        print(f"\n## {title}: TRIDENT A − baseline, mean of logistic regression and the MLP, paired by (variant, seed, fold)")
        calls[measure] = {}
        wide = data.pivot_table(index=["mechanism", "variant", "seed", "fold"], columns="method", values=measure).reset_index()
        for mech in MECHANISMS:
            part = wide[wide["mechanism"] == mech]
            for base in STRONG:
                # baseline − TRIDENT, so the rule's "better" (below zero) means TRIDENT higher
                per_seed = [(part[part["seed"] == s][base] - part[part["seed"] == s]["trident_A"]).to_numpy(dtype=float) for s in SEEDS]
                v = common.verdict(per_seed)
                calls[measure][(mech, base)] = v.call
                print(f"- {mech} − {base}: {-v.mean:+.4f} [{-v.high:+.4f}, {-v.low:+.4f}] seeds "
                      f"{', '.join(f'{-x:+.4f}' for x in v.seeds)} ({sum(len(d) for d in per_seed)} pairs) -> {words[v.call]}")
    pr, f1 = calls["prauc_complete"], calls["f1_complete"]
    print("\n## Call per mechanism (PR AUC, the four strong imputers)")
    for mech in MECHANISMS:
        c = [pr[(mech, base)] for base in STRONG]
        higher, lower = c.count("better"), c.count("worse")
        call = "leads" if higher >= 2 and lower == 0 else ("trails" if lower >= 2 and higher == 0 else "neither")
        print(f"- {mech}: TRIDENT higher than {higher}, lower than {lower}, no verdict {c.count('none')} -> {call} the strong tier")
    opposite = [k for k in pr if {pr[k], f1[k]} == {"better", "worse"}]
    moved = [k for k in pr if pr[k] != f1[k] and k not in opposite]
    print("\n## PR AUC against macro-F1, the same twelve pairs (description)")
    print(f"- reversed (TRIDENT higher on one measure, lower on the other): {opposite or 'none'}")
    print(f"- a call on one measure, no verdict on the other: {moved or 'none'}")
    print("\n## Levels, mean PR AUC (complete) by mechanism and imputer (descriptive)")
    levels = data.groupby(["mechanism", "method"])["prauc_complete"].mean().unstack(0)[list(MECHANISMS)]
    print(levels.round(4).to_string())
    return 0


E205_OUT = Path("/scratch2/diogoneiss/trident-2026-12-05-imputer-prauc-tabpfn")  # medusa1's CSVs, copied back here
E205_GROUPS = ("tabpfn", "trident")  # TabPFN and TRIDENT's fills both on medusa1: one machine per pair (ADR 0035)


def e205_units(root: str) -> list[str]:
    """E205's 132 units, TabPFN first, with each ledger state moved under ``root`` (medusa1 has no /scratch2)."""
    lines = [line.rsplit(" ", 1)[0] for line in units() if line.endswith(" trident")]
    return [f"{root}/{Path(state).name} {v} {s} {g}" for g in E205_GROUPS for state, v, s in (x.split() for x in lines)]


def _e205_files() -> dict[tuple[str, int, str], Path]:
    return {(v, s, g): E205_OUT / "csv_imputers" / f"{v}_s{s}__{g}.csv" for v in VARIANTS for s in SEEDS for g in E205_GROUPS}


def load_tabpfn() -> pd.DataFrame:
    """E205's rows (TRIDENT's fills and TabPFN's, medusa1), then E203's strong imputers (gorgona8), marked by ``run``."""
    files = _e205_files()
    assert all(p.exists() for p in files.values()), "an E205 unit is missing"
    new = pd.concat([pd.read_csv(p) for p in files.values()], ignore_index=True)
    assert len(new) == (20 + 5) * len(VARIANTS) * len(SEEDS), f"{len(new)} rows: an E205 unit is short"  # 4 methods + TabPFN, 5 folds
    new["mechanism"] = new["variant"].map(mechanism)
    for kind in ("f1", "prauc"):
        for protocol in ("complete", "own"):
            new[f"{kind}_{protocol}"] = new[[f"{kind}_{protocol}_{learner}" for learner in LEARNERS]].mean(axis=1)
    old = load()
    return pd.concat([new.assign(run="E205"), old[old["method"].isin(STRONG)].assign(run="E203")], ignore_index=True)


def check_tabpfn() -> None:
    """No score: counts; how exactly TabPFN's F1 reproduces E147's, and E205's TRIDENT-group F1 reproduces E203's."""
    files = _e205_files()
    done = sum(p.exists() for p in files.values())
    print(f"E205 units {done}/{len(files)}")
    if done < len(files):
        return
    data = load_tabpfn()
    columns = [f"f1_{protocol}_{learner}" for protocol in ("complete", "own") for learner in LEARNERS]
    key = ["variant", "seed", "fold", "method"]
    for group, source in (("tabpfn", E147), ("trident", OUT / "csv_imputers")):
        new = data[(data["run"] == "E205") & (data["group"] == group)]
        old = pd.concat([pd.read_csv(source / f"{v}_s{s}__{group}.csv") for v in VARIANTS for s in SEEDS], ignore_index=True)
        both = new.merge(old[key + columns], on=key, suffixes=("", "_old"), validate="one_to_one")
        assert len(both) == len(new), f"a (fold, method) of E205's {group} group is missing from its reference"
        exact = int(np.all([np.isclose(both[c], both[f"{c}_old"], rtol=0, atol=1e-12) for c in columns], axis=0).sum())
        gap = max(float(np.abs(both[c] - both[f"{c}_old"]).max()) for c in columns)
        print(f"{group} (medusa1) against {'E147' if group == 'tabpfn' else 'E203 (gorgona8)'}: {exact}/{len(both)} rows "
              f"reproduce the four F1 values exactly; largest difference {gap:.2e}")


def tally_tabpfn() -> int:
    from scripts.experiments import report_common as common

    data = load_tabpfn()
    words = {"better": "TRIDENT higher", "worse": "TRIDENT lower", "none": "no verdict", "equivalent": "equivalent"}
    for measure, title in (("prauc_complete", "PR AUC (primary)"), ("f1_complete", "macro-F1, the same fits (beside, no call)"),
                           ("prauc_own", "PR AUC, learner fitted on each imputer's own rows (beside, no call)")):
        print(f"\n## {title}: TRIDENT A − TabPFN, mean of logistic regression and the MLP, paired by (variant, seed, fold)")
        mine = data[data["run"] == "E205"]
        wide = mine.pivot_table(index=["mechanism", "variant", "seed", "fold"], columns="method", values=measure).reset_index()
        for mech in MECHANISMS:
            part = wide[wide["mechanism"] == mech]
            # TabPFN − TRIDENT, so the rule's "better" (below zero) means TRIDENT higher
            per_seed = [(part[part["seed"] == s]["tabpfn"] - part[part["seed"] == s]["trident_A"]).to_numpy(dtype=float) for s in SEEDS]
            v = common.verdict(per_seed)
            print(f"- {mech}: {-v.mean:+.4f} [{-v.high:+.4f}, {-v.low:+.4f}] seeds "
                  f"{', '.join(f'{-x:+.4f}' for x in v.seeds)} ({sum(len(d) for d in per_seed)} pairs) -> {words[v.call]}")
    print("\n## Levels, mean PR AUC (complete) by mechanism (descriptive; TRIDENT A and TabPFN on medusa1, the other four on gorgona8)")
    keep = data[data["method"].isin(["trident_A", *STRONG, "tabpfn"])]
    print(keep.groupby(["mechanism", "method"])["prauc_complete"].mean().unstack(0)[list(MECHANISMS)].round(4).to_string())
    return 0


def selftest() -> None:
    from sklearn.linear_model import LogisticRegression

    from scripts.experiments.imputer_utility import _pr_auc

    x = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]})
    y = pd.Series([0, 0, 0, 1, 1, 1])
    model = LogisticRegression().fit(x, y)
    assert _pr_auc(model, x, y) == 1.0
    # a test class the learner never saw scores zero on every row: its AP is its prevalence
    assert abs(_pr_auc(model, x.iloc[:3], pd.Series([0, 0, 2])) - (1.0 + 1 / 3) / 2) < 1e-12
    assert mechanism("kc2_probit_60nan") == "MNAR" and mechanism("biodeg_marf_60nan") == "MAR" and mechanism("kc2_60nan") == "MCAR"
    assert len(units()) == 198
    e205 = e205_units("/scratch/diogoneiss/e205-ledgers")
    assert len(e205) == 132 and e205[0].endswith(" tabpfn") and e205[-1].endswith(" trident")
    assert e205[0].startswith("/scratch/diogoneiss/e205-ledgers/trident-2026-11-05-")
    print("selftest ok")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv == ["--units"]:
        print("\n".join(units()))
    elif argv == ["--check"]:
        check()
    elif argv == ["--selftest"]:
        selftest()
    elif argv == ["--tally"]:
        sys.exit(tally())
    elif argv[:1] == ["--units-e205"] and len(argv) == 2:
        print("\n".join(e205_units(argv[1])))
    elif argv == ["--check-tabpfn"]:
        check_tabpfn()
    elif argv == ["--tally-tabpfn"]:
        sys.exit(tally_tabpfn())
    else:
        sys.exit(__doc__)

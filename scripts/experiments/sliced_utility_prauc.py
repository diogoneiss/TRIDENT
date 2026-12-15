"""E206 (imputation-protocol/93): E186's and E187's downstream classification rescored by PR AUC.

    uv run --python 3.11 python -B scripts/experiments/sliced_utility_prauc.py run <e186|e187> <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/sliced_utility_prauc.py --units     # "study variant seed" lines
    uv run --python 3.11 python -B scripts/experiments/sliced_utility_prauc.py --check     # counts, macro-F1 reproduction; no PR AUC
    uv run --python 3.11 python -B scripts/experiments/sliced_utility_prauc.py --selftest
    uv run --python 3.11 python -B scripts/experiments/sliced_utility_prauc.py --tally     # the one read

Nothing of TRIDENT's is trained and no GPU is used. Each cell refits E186's learners (``sliced_utility._learner``, same
seeds) on the same tables (``sliced_utility._tables``: each study's fold ledgers) and records, beside the macro-F1 the
study logged, the PR AUC of the learner's class probabilities (``prauc_classification.pr_auc``, E202's: macro
one-vs-rest average precision over the classes present in the test fold). The macro-F1 column must equal the study's
saved CSV row for row: that check, run before any PR AUC is read, shows the fits are the studies' own.
Run from the checkout root, on gorgona8 (both studies' ledgers and CSVs are there). The logistic fit depends on the
BLAS thread count: E186's rows reproduce with OMP/OPENBLAS/MKL_NUM_THREADS=1, E187's with them unset (ticket 93).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import c15_report  # noqa: E402
from scripts.experiments import prauc_classification as e202  # noqa: E402
from scripts.experiments import sliced_loss_run as e184  # noqa: E402  (never sliced_loss_large_run: it repoints e184)
from scripts.experiments import sliced_run as e182  # noqa: E402
from scripts.experiments import sliced_fresh_read as e187  # noqa: E402  (its import repoints u; configure() sets it back per study)
from scripts.experiments import sliced_utility as u  # noqa: E402

STATE = Path("/scratch2/diogoneiss/trident-2026-12-05-sliced-utility-prauc")
VARIANTS = u.VARIANTS


class Study(NamedTuple):
    states: dict[Path, tuple[str, ...]]  # where each variant's fold ledgers are
    seeds: tuple[int, ...]
    arms: tuple[str, ...]
    saved: Path  # the study's own downstream CSVs (macro-F1)


STUDIES = {
    "e186": Study({e184.STATE: e184.VARIANTS, Path("/scratch/diogoneiss/trident-2026-11-20-sliced-loss-large"): u.E185},
                  (101, 202, 303), ("K", "S", "L", "LS"), Path("/scratch/diogoneiss/trident-2026-11-22-sliced-utility/csv")),
    "e187": Study({e187.STATE: VARIANTS}, (1717, 8484, 9595), ("K", "S"), e187.STATE / "utility" / "csv"),
}
PREDICTED, RULE = e187.PREDICTED, e187._rule  # E186's 14 macro-F1 calls on K − missing, and E187's count rule
assert all(sorted(sum(s.states.values(), ())) == sorted(VARIANTS) for s in STUDIES.values())


def configure(study: str) -> None:
    spec = STUDIES[study]
    u.STATES, u.SEEDS, u.ARMS = spec.states, spec.seeds, spec.arms
    u.FILLS = ("missing", "naive", *spec.arms, "truth")


def out_file(study: str, variant: str, seed: int) -> Path:
    return STATE / study / f"{variant}_s{seed}.csv"


def aligned(classes: np.ndarray, proba: np.ndarray, n_classes: int) -> np.ndarray:
    """The learner's probabilities in label order; a class absent from the training rows scores 0."""
    full = np.zeros((len(proba), n_classes))
    full[:, np.asarray(classes, dtype=int)] = proba
    return full


def run(study: str, variant: str, seed: int) -> None:
    configure(study)
    assert variant in VARIANTS and seed in u.SEEDS, (study, variant, seed)
    path = out_file(study, variant, seed)
    if path.exists():
        return
    tables, labels, folds, numerical, categorical = u._tables(variant, seed)
    assert labels.dtype.kind == "i" and labels.min() == 0, "labels must be 0-based integer codes"
    n_classes = int(labels.max()) + 1
    everything = np.arange(len(labels))
    out: list[dict[str, object]] = []
    for ordinal, fold in enumerate(folds, start=1):
        test = np.asarray(fold.test_indices)
        train = np.setdiff1d(everything, test)
        y = labels.iloc[test].to_numpy()
        for name in u.LEARNERS:
            scored: dict[tuple[str, str], tuple[float, float]] = {}

            def score(model: Any, fill: str) -> tuple[float, float]:
                x = tables[fill].iloc[test]
                f1 = f1_score(y, model.predict(x), average="macro")
                proba = aligned(model.classes_, model.predict_proba(x), n_classes)
                return float(f1), e202.pr_auc(y, proba)

            for fill in u.FILLS:
                model = u._learner(name, seed, categorical, numerical).fit(tables[fill].iloc[train], labels.iloc[train])
                scored[("own", fill)] = score(model, fill)
                if fill == "truth":
                    for other in u.FILLS:
                        scored[("complete", other)] = score(model, other)
            out.extend({"variant": variant, "seed": seed, "fold": ordinal, "learner": name, "protocol": protocol,
                        "fill": fill, "macro_f1": f1, "pr_auc": ap} for (protocol, fill), (f1, ap) in scored.items())
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.csv")
    pd.DataFrame(out).to_csv(partial, index=False)
    partial.rename(path)
    print(f"CELL_DONE {study} {variant} {seed}", flush=True)


def units() -> list[str]:
    order = {table: k for k, table in enumerate(e182.TABLES)}
    variants = sorted(VARIANTS, key=lambda v: (order[v.rsplit("_", 1)[0]], v))
    return [f"{study} {v} {s}" for study, spec in STUDIES.items() for v in variants for s in spec.seeds]


def load(study: str) -> pd.DataFrame:
    configure(study)
    files = [out_file(study, v, s) for v in VARIANTS for s in u.SEEDS]
    assert all(f.exists() for f in files), f"{study}: {sum(not f.exists() for f in files)} files missing"
    data = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    assert len(data) == len(files) * 5 * len(u.LEARNERS) * 2 * len(u.FILLS), (study, len(data))
    return data


def check() -> int:
    """Counts, finiteness and the macro-F1 reproduction of each study's saved CSVs; prints no PR AUC."""
    bad = 0
    for study, spec in STUDIES.items():
        configure(study)
        done = sum(out_file(study, v, s).exists() for v in VARIANTS for s in u.SEEDS)
        print(f"{study}: {done}/{len(VARIANTS) * len(u.SEEDS)} files")
        if done < len(VARIANTS) * len(u.SEEDS):
            bad += 1
            continue
        ours = load(study)
        saved = pd.concat([pd.read_csv(spec.saved / f"{v}_s{s}.csv") for v in VARIANTS for s in u.SEEDS], ignore_index=True)
        keys = ["variant", "seed", "fold", "learner", "protocol", "fill"]
        both = ours.merge(saved, on=keys, suffixes=("", "_saved"), how="outer", indicator=True)
        unmatched = int((both["_merge"] != "both").sum())
        differ = int((~np.isclose(both["macro_f1"], both["macro_f1_saved"], rtol=0, atol=1e-12)).sum())
        finite = bool(np.isfinite(ours["pr_auc"]).all())
        print(f"  macro-F1 against the study's CSVs: {len(both)} rows, {unmatched} unmatched, {differ} differ by more than 1e-12; "
              f"PR AUC finite on every row: {finite}")
        bad += unmatched > 0 or differ > 0 or not finite
    return int(bad > 0)


def _per_variant_calls(forest: pd.DataFrame) -> dict[str, str]:
    return {v: e187._call((part["K"] - part["missing"]).to_numpy(dtype=float), "K", "missing")
            for v in VARIANTS for part in [forest[forest["variant"] == v]]}


def tally() -> int:
    if check():
        print("checks failed: no read")
        return 1
    verdicts = {}
    for study in STUDIES:
        data = load(study)
        print(f"\n# {study.upper()} rescored (seeds {'/'.join(map(str, u.SEEDS))}), forest on each table's own rows unless stated")
        for column in ("pr_auc", "macro_f1"):
            label = "PR AUC" if column == "pr_auc" else "macro-F1 (the study's own, beside)"
            part = data[(data["protocol"] == "own") & (data["learner"] == "forest")]
            forest = part.pivot_table(index=u.KEY, columns="fill", values=column).reset_index()
            calls = _per_variant_calls(forest)
            repeated = opposite = 0
            print(f"\n## {label}: K − missing per variant against E186's 14 macro-F1 calls (15 fold values, plain interval)")
            for was, variants in PREDICTED.items():
                other = "missing" if was == "K" else "K"
                same = [v for v in variants if calls[v] == was]
                flipped = [v for v in variants if calls[v] == other]
                repeated, opposite = repeated + len(same), opposite + len(flipped)
                print(f"- E186 called {was} on {len(variants)}: {len(same)} repeat, {len(flipped)} opposite {flipped}, "
                      f"no difference {[v for v in variants if calls[v] == 'no difference']}")
            counts = {c: sum(1 for v in VARIANTS if calls[v] == c) for c in ("K", "no difference", "missing")}
            print(f"- all 26: K {counts['K']}, no difference {counts['no difference']}, missing {counts['missing']}")
            rule = RULE(repeated, opposite)
            print(f"- {repeated} of 14 repeat, {opposite} opposite -> {rule}")
            if column == "pr_auc":
                verdicts[study] = rule
            print(f"\n## {label}: pooled over the 26 variants per (seed, fold), 15 replicates (NB: corrected)")
            for first, second in (("S", "K"), ("K", "missing"), ("S", "missing"), ("naive", "missing")):
                d = forest.assign(d=forest[first] - forest[second]).pivot_table(index=["seed", "fold"], columns="variant", values="d").mean(axis=1)
                print("- " + u._line(f"{first} − {second}", np.asarray(d, dtype=float), first, second))
            print("- levels: " + ", ".join(f"{f} {forest[f].mean():.4f}" for f in u.FILLS))
            if column == "pr_auc":
                print("\n## PR AUC per variant, K − missing (forest, own): mean [plain interval]")
                for v in VARIANTS:
                    p = forest[forest["variant"] == v]
                    m, lo, hi = c15_report.interval((p["K"] - p["missing"]).to_numpy(dtype=float), False)
                    print(f"- {v}: {m:+.4f} [{lo:+.4f}, {hi:+.4f}] -> {calls[v]}")
                for title, protocol, learner in (("logistic regression, own", "own", "logistic"),
                                                 ("forest fitted on the complete rows", "complete", "forest"),
                                                 ("logistic regression fitted on the complete rows", "complete", "logistic")):
                    w = data[(data["protocol"] == protocol) & (data["learner"] == learner)].pivot_table(index=u.KEY, columns="fill", values="pr_auc").reset_index()
                    print(f"\n## Beside, PR AUC, {title}")
                    for first, second in (("S", "K"), ("K", "missing"), ("S", "missing")):
                        d = w.assign(d=w[first] - w[second]).pivot_table(index=["seed", "fold"], columns="variant", values="d").mean(axis=1)
                        print("- " + u._line(f"{first} − {second}", np.asarray(d, dtype=float), first, second))
    a, b = verdicts["e186"], verdicts["e187"]
    call = "holds" if a == b == "replicated" else "does not hold" if "not replicated" in (a, b) else "partly"
    print(f"\n## Call: the by-table split under PR AUC, E186's seeds {a}, E187's seeds {b} -> E206: {call}")
    return 0


def selftest() -> None:
    assert len(units()) == 156 and units()[0].startswith("e186 ") and units()[-1].startswith("e187 ")
    p = aligned(np.array([0, 2]), np.array([[0.7, 0.3], [0.1, 0.9]]), 3)
    assert p.tolist() == [[0.7, 0.0, 0.3], [0.1, 0.0, 0.9]]
    for study in STUDIES:
        configure(study)
        assert u.FILLS[-1] == "truth" and len(u.FILLS) == 3 + len(STUDIES[study].arms)
    print("selftest ok")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["run"] and len(argv) == 4 and argv[1] in STUDIES:
        run(argv[1], argv[2], int(argv[3]))
    elif argv == ["--units"]:
        print("\n".join(units()))
    elif argv == ["--check"]:
        sys.exit(check())
    elif argv == ["--selftest"]:
        selftest()
    elif argv == ["--tally"]:
        sys.exit(tally())
    else:
        sys.exit(__doc__)

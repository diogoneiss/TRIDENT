"""E208 (docs/tickets/imputation-protocol/95-hybrid-utility-prauc.md, T81): by downstream PR AUC, does ADR 0031 decision
6's deployable hybrid (``table_tabpfn``) close the gap to TabPFN's fill that E205 found for TRIDENT's?

    uv run --python 3.11 python -B scripts/experiments/hybrid_utility_prauc.py --units          # "state variant seed" lines
    uv run --python 3.11 python -B scripts/experiments/hybrid_utility_prauc.py --check [dir]    # counts, no score
    .venv/bin/python -B scripts/experiments/hybrid_utility_prauc.py --repro [<variant> <seed> <fold>]   # medusa1, tabpfn extra
    uv run --python 3.11 python -B scripts/experiments/hybrid_utility_prauc.py --tally          # the one read
    uv run --python 3.11 python -B scripts/experiments/hybrid_utility_prauc.py --selftest

``--units`` lists the downstream units (``hybrid_utility.py run``) in the cells' cost order. ``--check`` reads the
unit CSVs (``OUT`` by default) and prints no score. ``--repro`` refits TabPFN v2 on one fold's training rows and
compares its fill of the test cells with the cells file's ``tabpfn`` column (a count and the largest numerical
difference, no score); with no arguments it runs ``REPRO``'s folds, as the chain does after the refits. ``--tally`` is the registered read: per mechanism, ``table_tabpfn − tabpfn`` by PR AUC
(complete protocol, mean of the two learners) over (variant, seed, fold) pairs, the project's rule, and the
non-inferiority reading at the margin fixed in the ticket; then the readings beside it, no call. It refuses the smoke.
Run from the checkout root.
"""

from __future__ import annotations

import contextlib
import io
import socket
import sys
import tempfile
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.experiments import hybrid_utility_cells as hu  # noqa: E402
from scripts.experiments import report_common as common  # noqa: E402

OUT = hu.STATE if hu.SMOKE else Path("/scratch2/diogoneiss/trident-2026-12-06-hybrid-utility")  # gorgona8: the CSVs copied back
METHODS = ("naive", "H", "tabpfn", "table_tabpfn", "truth")  # hybrid_utility's, asserted equal in the selftest
LEARNERS = ("logistic", "mlp")
PROTOCOLS = ("complete", "own")
ROWS = 5 * len(METHODS) * len(LEARNERS) * len(PROTOCOLS)
KEY = ["variant", "seed", "fold", "method", "learner", "protocol"]
MECHANISMS = ("MCAR", "MAR", "MNAR")
PAIRS = {m: sum(hu.mechanism(v) == m for v in hu.VARIANTS) * len(hu.SEEDS) * 5 for m in MECHANISMS}  # the study: 180, 90, 60
MARGIN = 0.005  # non-inferiority, fixed in the ticket after E205's −0.0078 had been read
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)  # blend_weights.GRID
OUTSIDE = "outside ADR 0031 decision 6's scope: synthetic MAR and MNAR stay outside (E93, E167)"
# one fold per mechanism (credit-g covers TabPFN's categorical fill); the smoke's on its own units
REPRO = ((("spambase_40nan", 999, 1), ("credit-g_60nan", 999, 1), ("kr-vs-kp_60nan", 999, 1)) if hu.SMOKE
         else (("spambase_40nan", 5311, 1), ("credit-g_marf_60nan", 5311, 1), ("spambase_probit_60nan", 5311, 1)))


def units() -> list[str]:
    return [f"{hu.STATE} {v} {s}" for v, s in hu.units()]


def _files(root: Path) -> dict[tuple[str, int], Path]:
    return {(v, s): root / "csv" / f"{v}_s{s}.csv" for v in hu.VARIANTS for s in hu.SEEDS}


def load(root: Path) -> pd.DataFrame:
    """Every unit's rows; refuses a missing, short or duplicated unit."""
    files = _files(root)
    missing = [p.name for p in files.values() if not p.exists()]
    assert not missing, f"{len(missing)} units missing: {missing[:3]}"
    frames = [pd.read_csv(p) for p in files.values()]
    for (variant, seed), frame in zip(files, frames):
        assert len(frame) == ROWS and set(frame["variant"]) == {variant} and set(frame["seed"]) == {seed}, (variant, seed, len(frame))
    data = pd.concat(frames, ignore_index=True)
    assert not data.duplicated(KEY).any(), "a row appears twice"
    data["mechanism"] = data["variant"].map(hu.mechanism)
    return data


def _folds(data: pd.DataFrame) -> pd.DataFrame:
    """One row per (variant, seed, fold): the table rule's choice, the same on every row of the fold."""
    columns = ["numerical_weight", "categorical_pick", "n_num_cells", "n_cat_cells", "blend_is_tabpfn", "blend_is_H"]
    per = data.groupby(["variant", "seed", "fold"])[columns].nunique(dropna=False)
    assert (per == 1).all().all(), "a fold's choice differs between its rows"
    return data.drop_duplicates(["variant", "seed", "fold"])[["mechanism", "variant", "seed", "fold", *columns]]


def check(root: Path) -> int:
    """No score: units, rows, methods, finite PR AUC and F1, the rule's choices, pairs per mechanism, hosts and threads."""
    files = _files(root)
    done = sum(p.exists() for p in files.values())
    print(f"units {done}/{len(files)}")
    if done < len(files):
        return 1
    data = load(root)
    per = data.groupby(["variant", "seed"]).size()
    print(f"rows per (variant, seed): min {per.min()}, max {per.max()} over {len(per)} units; methods {sorted(set(data['method']))}")
    assert set(data["method"]) == set(METHODS) and set(data["learner"]) == set(LEARNERS) and set(data["protocol"]) == set(PROTOCOLS)
    finite = bool(np.isfinite(data[["prauc", "f1"]].to_numpy(dtype=float)).all())
    print(f"PR AUC and macro-F1 finite on all {len(data)} rows: {finite}")
    folds = _folds(data)
    w, p = folds["numerical_weight"], folds["categorical_pick"]
    assert w.dropna().isin(GRID).all() and p.dropna().isin((0.0, 1.0)).all(), "a weight off the grid or a pick not 0/1"
    assert (w.notna() | p.notna()).all(), "a fold with neither a weight nor a pick"
    print(f"folds {len(folds)}: a numerical weight on {int(w.notna().sum())}, a categorical pick on {int(p.notna().sum())}, all on the grid")
    counts = folds.groupby("mechanism").size().to_dict()
    print("pairs per mechanism:", ", ".join(f"{m} {counts.get(m, 0)} (registered {PAIRS[m]})" for m in MECHANISMS))
    threads = data[["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]].astype(str).drop_duplicates()
    hosts = sorted(set(data["host"]))
    one = len(hosts) == 1 and len(threads) == 1 and "unset" not in threads.iloc[0].tolist()
    print(f"downstream hosts {hosts}; thread settings {threads.to_dict('records')}: {'one host, one setting' if one else 'NOT one host and one set setting'}")
    ok = finite and one and all(counts.get(m, 0) == PAIRS[m] for m in MECHANISMS)
    print("check", "passed" if ok else "FAILED")
    return 0 if ok else 1


def compare(kinds: list[str], cells: list[object], refit: list[object]) -> tuple[int, int, float]:
    """How many of the cells file's TabPFN fills a refit repeats exactly, and the largest numerical difference."""
    equal, largest = 0, 0.0
    for kind, a, b in zip(kinds, cells, refit, strict=True):
        if kind == "numerical":
            gap = abs(float(a) - float(b))  # type: ignore[arg-type]
            largest = max(largest, gap)
            equal += gap == 0.0
        else:
            equal += str(a) == str(b)
    return equal, len(kinds), largest


def repro(variant: str, seed: int, fold: int) -> int:
    import os
    import warnings

    from scripts.experiments import hybrid_selection_rules as rules
    from src.training.data import build_folds, prepare_dataset
    from src.training.tabpfn_baseline import fit_tabpfn_imputers
    from src.training.types import DatasetSpec

    warnings.filterwarnings("ignore")
    cells = rules._load(variant, seed, "test", fold)
    dataset = prepare_dataset(DatasetSpec.from_name(variant, None))
    features = dataset.frame.drop(columns=[dataset.label_column])
    chosen = list(build_folds(dataset.frame, dataset.label_column, 5, seed))[fold - 1]
    train = features.iloc[np.asarray(chosen.train_indices)].reset_index(drop=True)
    test = features.iloc[np.asarray(chosen.test_indices)].reset_index(drop=True)
    imputer = fit_tabpfn_imputers(train, list(dataset.numerical_columns), list(dataset.categorical_columns))[0]
    positions, columns = cells["row"].to_numpy(dtype=int), test.columns.get_indexer(pd.Index(cells["column"]))
    hidden = np.zeros(test.shape, dtype=bool)
    hidden[positions, columns] = True
    filled = list(imputer.impute(test, hidden).to_numpy(dtype=object)[positions, columns])  # the test cells first, as rules.cells does
    equal, n, largest = compare(list(cells["kind"]), list(cells["tabpfn"]), filled)
    threads = ", ".join(f"{k}={os.environ.get(k, '')}" for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"))
    print(f"REPRO {variant} s{seed} fold {fold} on {socket.gethostname()} ({threads}): {equal}/{n} cells equal, "
          f"largest numerical |difference| {largest:.2e} -> {'reproduces' if equal == n else 'DEVIATION'}")
    return 0 if equal == n else 1


def _differences(data: pd.DataFrame, first: str, second: str, measure: str, protocol: str) -> list[np.ndarray]:
    """first − second per seed, the two learners averaged, paired by (variant, seed, fold)."""
    part = data[(data["protocol"] == protocol) & data["method"].isin([first, second])]
    wide = part.pivot_table(index=["variant", "seed", "fold"], columns="method", values=measure, aggfunc="mean").reset_index()
    assert wide[[first, second]].notna().all().all() and len(part) == 2 * len(LEARNERS) * len(wide)
    return [(g[first] - g[second]).to_numpy(dtype=float) for _, g in wide.sort_values(["seed", "variant", "fold"]).groupby("seed")]


def _call(per_seed: list[np.ndarray]) -> tuple[str, float, float, float, tuple[float, ...]]:
    """The project's rule with higher better: ``verdict`` reads lower as better, so it takes second − first."""
    v = common.verdict([-d for d in per_seed])
    word = {"better": "higher", "worse": "lower", "none": "no verdict", "equivalent": "equivalent"}[v.call]
    return word, -v.mean, -v.high, -v.low, tuple(-s for s in v.seeds)


def reading(call: str, low: float) -> str:
    """The registered meaning of the primary's call and its non-inferiority reading together."""
    holds = low > -MARGIN
    if call == "higher":
        return "hybrid higher: the gap is closed and reversed"
    if call == "lower":
        return "lower, by less than the margin: narrowed, not closed" if holds else "lower: the gap stays"
    return "no difference shown, and no loss of the margin: closed within the margin" if holds else "unsettled: neither a call nor non-inferiority"


def _line(label: str, per_seed: list[np.ndarray]) -> str:
    word, mean, low, high, seeds = _call(per_seed)
    return (f"- {label}: {mean:+.4f} [{low:+.4f}, {high:+.4f}] seeds {', '.join(f'{s:+.4f}' for s in seeds)} "
            f"({sum(len(d) for d in per_seed)} pairs) -> {word}")


def tally(root: Path) -> dict[str, str]:
    data = load(root)
    found: dict[str, str] = {}
    print("## Primary: table_tabpfn − tabpfn by PR AUC, complete protocol, mean of logistic regression and the MLP, "
          f"paired by (variant, seed, fold); non-inferiority margin {MARGIN}")
    for mechanism in MECHANISMS:
        part = data[data["mechanism"] == mechanism]
        per_seed = _differences(part, "table_tabpfn", "tabpfn", "prauc", "complete")
        assert sum(len(d) for d in per_seed) == PAIRS[mechanism], (mechanism, sum(len(d) for d in per_seed))
        word, mean, low, high, _ = _call(per_seed)
        found[mechanism] = reading(word, low)
        scope = "" if mechanism == "MCAR" else f" [{OUTSIDE}]"
        print(_line(mechanism, per_seed) + f"; lower end {'above' if low > -MARGIN else 'not above'} −{MARGIN} -> {found[mechanism]}{scope}")
    print("\n## Beside, no call")
    for first, second, measure, protocol, title in (("H", "tabpfn", "prauc", "complete", "H − tabpfn, PR AUC"),
                                                    ("table_tabpfn", "H", "prauc", "complete", "table_tabpfn − H, PR AUC"),
                                                    ("table_tabpfn", "tabpfn", "f1", "complete", "table_tabpfn − tabpfn, macro-F1"),
                                                    ("table_tabpfn", "tabpfn", "prauc", "own", "table_tabpfn − tabpfn, PR AUC, own rows")):
        print(f"### {title}")
        for mechanism in MECHANISMS:
            print(_line(mechanism, _differences(data[data["mechanism"] == mechanism], first, second, measure, protocol)))
    print("### Pairs where the rule took TabPFN whole (the blend's fill is TabPFN's, the difference 0 by construction); "
          "the primary on the other pairs")
    for mechanism in MECHANISMS:
        part = data[data["mechanism"] == mechanism]
        whole = int(_folds(part)["blend_is_tabpfn"].sum())
        rest = _differences(part[part["blend_is_tabpfn"] == 0], "table_tabpfn", "tabpfn", "prauc", "complete") if whole < PAIRS[mechanism] else []
        if len(rest) == len(hu.SEEDS) and all(len(d) > 1 for d in rest):
            print(_line(f"{mechanism}, TabPFN whole on {whole} of {PAIRS[mechanism]}; the other", rest))
        else:
            print(f"- {mechanism}: TabPFN whole on {whole} of {PAIRS[mechanism]}; too few other pairs on some seed for an interval")
    complete = data[data["protocol"] == "complete"]
    wide = complete.pivot_table(index=["mechanism", "variant", "seed", "fold"], columns="method", values="prauc", aggfunc="mean").reset_index()
    print("\n### Per variant, table_tabpfn − tabpfn by PR AUC (descriptive, no interval)")
    for mechanism in MECHANISMS:
        means = (wide["table_tabpfn"] - wide["tabpfn"])[wide["mechanism"] == mechanism].groupby(wide["variant"]).mean()
        print(f"- {mechanism}: " + ", ".join(f"{v} {d:+.4f}" for v, d in means.items()))
    print("\n### Levels, mean PR AUC (complete) by method and mechanism (descriptive)")
    print(complete.pivot_table(index="method", columns="mechanism", values="prauc", aggfunc="mean")[list(MECHANISMS)].round(4).to_string())
    folds = _folds(data)
    print("\n### The table rule's choices, folds per value (H's numerical weight; categorical pick 1 = H, 0 = TabPFN)")
    for mechanism in MECHANISMS:
        part = folds[folds["mechanism"] == mechanism]
        weights_seen = part["numerical_weight"].dropna().value_counts().sort_index()
        picks = part["categorical_pick"].dropna().value_counts().sort_index()
        print(f"- {mechanism}: weight " + (", ".join(f"{w:g}: {n}" for w, n in weights_seen.items()) or "none")
              + "; pick " + (", ".join(f"{'H' if p == 1 else 'TabPFN'}: {n}" for p, n in picks.items()) or "none"))
    return found


def selftest() -> None:
    from scripts.experiments import hybrid_utility as downstream

    assert not hu.SMOKE, "run the selftest without HYBRID_UTILITY_SMOKE"
    assert (METHODS, LEARNERS, PROTOCOLS, ROWS) == (downstream.METHODS, downstream.LEARNERS, downstream.PROTOCOLS, downstream.ROWS)
    assert list(PAIRS.values()) == [180, 90, 60] and len(units()) == 66
    assert sorted(hu.mechanism(v) for v, _, _ in REPRO) == sorted(MECHANISMS) and all(v in hu.VARIANTS for v, _, _ in REPRO)
    for call, low, expected in (("higher", 0.01, "closed and reversed"), ("lower", -0.003, "narrowed"), ("lower", -0.02, "stays"),
                                ("no verdict", -0.004, "within the margin"), ("no verdict", -0.006, "unsettled")):
        assert expected in reading(call, low), (call, low)
    assert compare(["numerical", "categorical", "numerical"], [1.0, "x", 2.0], [1.0, "x", 2.5]) == (2, 3, 0.5)
    templates = {shape: downstream.fabricated(5, shape) for shape in downstream.SHAPES}  # the six tables' shapes (ticket)
    shape_of = {"kr-vs-kp": "categorical", "credit-g": "mixed"}
    rng = np.random.default_rng(0)
    shift = {"MCAR": (0.02, 0.01), "MAR": (-0.02, 0.01), "MNAR": (-0.002, 0.0005)}  # higher; lower; lower within the margin
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "csv").mkdir()
        assert check(root) == 1, "an empty directory passed the check"
        for variant, seed in hu.units():
            frame = templates[shape_of.get(variant.split("_")[0], "numerical")].assign(
                variant=variant, seed=seed, OMP_NUM_THREADS=4, MKL_NUM_THREADS=4, OPENBLAS_NUM_THREADS=4)
            mean, sd = shift[hu.mechanism(variant)]
            tab = frame["method"] == "tabpfn"
            frame.loc[frame["method"] == "table_tabpfn", "prauc"] = frame.loc[tab, "prauc"].to_numpy() + mean + rng.normal(0, sd, int(tab.sum()))
            if hu.mechanism(variant) == "MNAR":  # fold 1: the rule took TabPFN whole, so the pair's difference is 0
                frame.loc[frame["fold"] == 1, ["blend_is_tabpfn", "blend_is_H"]] = (1.0, 0.0)
                frame.loc[(frame["fold"] == 1) & (frame["method"] == "table_tabpfn"), "prauc"] = frame.loc[(frame["fold"] == 1) & tab, "prauc"].to_numpy()
            frame.to_csv(root / "csv" / f"{variant}_s{seed}.csv", index=False)
        assert check(root) == 0
        first = next(iter(_files(root).values()))
        saved = pd.read_csv(first)
        saved.assign(host=np.where(saved.index < 10, "elsewhere", saved["host"])).to_csv(first, index=False)
        assert check(root) == 1, "a second host passed the check"
        saved.assign(OMP_NUM_THREADS="unset").to_csv(first, index=False)
        assert check(root) == 1, "an unset thread setting passed the check"
        saved.to_csv(first, index=False)
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            found = tally(root)
        print(printed.getvalue())
        assert "reversed" in found["MCAR"] and "stays" in found["MAR"] and "narrowed" in found["MNAR"], found
        assert all(f"{m}, TabPFN whole on {n} of {PAIRS[m]}" in printed.getvalue() for m, n in (("MCAR", 0), ("MAR", 0), ("MNAR", 12)))
        pd.concat([pd.read_csv(first)] * 2).to_csv(first, index=False)
        try:
            load(root)
        except AssertionError:
            pass
        else:
            raise AssertionError("a duplicated unit was read")
    print("selftest passed: the readings' five cases, the repro comparison, and on fabricated rows from hybrid_utility.run for 66 "
          "units the check (and its refusal of a second host and of unset threads), the three primary calls with their non-inferiority "
          "words, the readings beside with the pairs where TabPFN was taken whole, and the refusal of a duplicated unit")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv == ["--units"]:
        print("\n".join(units()))
    elif argv[:1] == ["--check"] and len(argv) in (1, 2):
        sys.exit(check(Path(argv[1]) if len(argv) == 2 else OUT))
    elif argv[:1] == ["--repro"] and len(argv) == 4:
        sys.exit(repro(argv[1], int(argv[2]), int(argv[3])))
    elif argv == ["--repro"]:  # the registered folds (the smoke's under HYBRID_UTILITY_SMOKE); 1 if any deviates
        sys.exit(int(any([repro(*fold) for fold in REPRO])))
    elif argv == ["--tally"]:
        if hu.SMOKE:
            sys.exit("the smoke is never tallied: no PR AUC is read from it")
        tally(OUT)
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)

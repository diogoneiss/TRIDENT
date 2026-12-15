"""E192 (docs/tickets/imputation-protocol/81): does the downstream standing of the default's fill against the gaps
left missing change when the gaps depend on other columns (MAR) instead of falling uniformly? E189's tables (the gaps
left missing, mean/mode, K's fill, the truth, and the three fills with one 0/1 flag column per feature) on the
``marf`` variants and their matched controls ``marfctl`` of ``credit-g``, ``kr-vs-kp`` and ``pendigits``.

    uv run --python 3.11 python -B scripts/experiments/off_mcar_utility.py run <variant> <seed>   # one CSV under OUT
    uv run --python 3.11 python -B scripts/experiments/off_mcar_utility.py --jobs                 # "variant seed" lines whose run is finished and CSV missing
    uv run --python 3.11 python -B scripts/experiments/off_mcar_utility.py --selftest             # the primary's rule on fabricated cells
    uv run --python 3.11 python -B scripts/experiments/off_mcar_utility.py --tally                # the one read; refuses a partial set

It trains nothing of TRIDENT's and uses no GPU. K's fill is the fold ledgers of ``off_mcar_utility_run.py``'s runs.
The tables, folds, learners and flag columns are ``indicator_utility.py``'s (E189's), which this module repoints at
import: no other study's script may import it. Run from the checkout root.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import c15_report  # noqa: E402
from scripts.experiments import indicator_utility as e189  # noqa: E402
from scripts.experiments import off_mcar_utility_run as run  # noqa: E402  (repoints nothing at import)
from scripts.experiments import report_common  # noqa: E402
from scripts.experiments import sliced_run as e182  # noqa: E402
from scripts.experiments import sliced_utility as u  # noqa: E402
from src.training.data import build_folds, prepare_dataset  # noqa: E402
from src.training.types import DatasetSpec  # noqa: E402

OUT = run.STATE / "utility" / "csv"
CELLS = [(v, s) for v in run.VARIANTS for s in run.SEEDS]
TABLES = tuple(run.MINUTES)
SESOI = 0.01  # macro-F1; the margin of "equivalent"
FILLS = e189.FILLS
KEY = ["variant", "seed", "fold"]
BESIDE = (("K", "missing"), ("K+ind", "K"), ("K+ind", "missing"), ("naive", "missing"), ("naive+ind", "missing"), ("truth", "missing"))
CALLS = {"better": "MAR lowers the fill's standing", "worse": "MAR raises the fill's standing",
         "equivalent": f"equivalent within {SESOI}", "none": "not settled"}
P = "impute/induced"


def _fill(state: Path, arm: str, variant: str, seed: int, fold: int) -> pd.DataFrame:  # noqa: ARG001
    directory = run.run_dir(variant, seed)
    assert arm == "K" and directory is not None, f"no finished K run of {variant} seed {seed}"
    return e182._ledger(directory, fold)


u.STATES, u.ARMS, u.FILLS, u._fill = {run.STATE: run.VARIANTS}, ("K",), e189.INHERITED, _fill
e189.CELLS = CELLS


def _signatures(variant: str, seed: int) -> dict[int, str]:
    """Per fold, a hash of its test rows and their labels: the two variants of a pair must share it."""
    dataset = prepare_dataset(DatasetSpec.from_name(variant, None))
    labels = dataset.frame[dataset.label_column].reset_index(drop=True)
    out = {}
    for ordinal, fold in enumerate(build_folds(dataset.frame, dataset.label_column, 5, seed), start=1):
        test = np.asarray(fold.test_indices, dtype=np.int64)
        out[ordinal] = hashlib.sha1(test.tobytes() + ",".join(labels.iloc[test].astype(str)).encode()).hexdigest()
    return out


def cell(variant: str, seed: int) -> None:
    path = OUT / f"{variant}_s{seed}.csv"
    if path.exists():
        print("SKIP", path.name)
        return
    scores = e189._scores(variant, seed, FILLS)
    scores["test_rows"] = scores["fold"].map(_signatures(variant, seed))
    OUT.mkdir(parents=True, exist_ok=True)
    scores.to_csv(path, index=False)
    print(f"DONE {path.name}", flush=True)


def _wide(data: pd.DataFrame, learner: str) -> pd.DataFrame:
    """One row per (variant, seed, fold), one column per fill, with the variant's table, mechanism and level."""
    frame = data[data["learner"] == learner].pivot_table(index=KEY, columns="fill", values="macro_f1").reset_index()
    parts = frame["variant"].str.split("_", expand=True)
    frame["table"], frame["mechanism"], frame["level"] = parts[0], parts[1], parts[2]
    return frame


def _gain(frame: pd.DataFrame, table: str, mechanism: str, first: str, second: str) -> pd.Series[float]:
    """F1(first) − F1(second) on one table under one mechanism, pooled over its three levels per (seed, fold)."""
    part = frame[(frame["table"] == table) & (frame["mechanism"] == mechanism)]
    d = part.assign(d=part[first] - part[second]).pivot_table(index=["seed", "fold"], columns="level", values="d")
    assert d.shape == (5 * len(run.SEEDS), len(run.LEVELS)) and not d.isna().any().any(), (table, mechanism, d.shape)
    return d.mean(axis=1)


def _did(frame: pd.DataFrame, table: str, first: str, second: str) -> pd.Series[float]:
    """The MAR variants' gain minus the controls', per (seed, fold): the same test rows on both sides."""
    return _gain(frame, table, "marf", first, second) - _gain(frame, table, "marfctl", first, second)


def _call(d: pd.Series[float]) -> tuple[str, str]:
    """The registered call on a difference of differences, and its printed line."""
    seeds = sorted(set(d.index.get_level_values("seed")))
    v = report_common.verdict([np.asarray(d.xs(seed, level="seed"), dtype=np.float64) for seed in seeds], SESOI)
    _, low, high = c15_report.interval(d.to_numpy(dtype=float))
    fragile = " (fragile: the corrected interval includes 0)" if v.call in ("better", "worse") and low <= 0 <= high else ""
    return v.call, (f"{v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}] (NB [{low:+.4f}, {high:+.4f}]), by seed "
                    + ", ".join(f"{s:+.4f}" for s in v.seeds) + f" -> {CALLS[v.call]}{fragile}")


def primary(frame: pd.DataFrame) -> dict[str, str]:
    """Per table: [F1(K) − F1(missing)] under MAR minus the same under the control, and the two sides beside it."""
    calls = {}
    for table in TABLES:
        calls[table], line = _call(_did(frame, table, "K", "missing"))
        print(f"- {table}: {line}")
        for mechanism in run.MECHANISMS:
            print(u._line(f"  - {mechanism}, F1(K) − F1(missing)", _gain(frame, table, mechanism, "K", "missing").to_numpy(dtype=float), "K", "missing"))
    return calls


def selftest() -> None:
    """The primary on fabricated cells: a table where MAR lowers K by 0.03, one with no effect, one too noisy to call."""
    rng = np.random.default_rng(0)
    rows = []
    for table, effect, noise in zip(TABLES, (-0.03, 0.0, 0.0), (0.004, 0.004, 0.06)):
        for level in run.LEVELS:
            for mechanism in run.MECHANISMS:
                for seed in run.SEEDS:
                    for fold in range(1, 6):
                        missing = 0.8 + rng.normal(0, 0.01)
                        k = missing + (effect if mechanism == "marf" else 0.0) + rng.normal(0, noise)
                        rows.append({"variant": f"{table}_{mechanism}_{level}nan", "seed": seed, "fold": fold, "learner": "forest",
                                     "fill": "missing", "macro_f1": missing})
                        rows.append({**rows[-1], "fill": "K", "macro_f1": k})
    calls = primary(_wide(pd.DataFrame(rows), "forest"))
    assert list(calls.values()) == ["better", "equivalent", "none"], calls
    print("selftest passed: MAR lowers, equivalent, not settled, in that order")


def _standing(variant: str) -> tuple[str, float]:
    """The imputation side: K's induced impute_score minus the bar's best, by the project's rule; the mean fill's worst fold."""
    frames = []
    for seed in run.SEEDS:
        directory = run.run_dir(variant, seed)
        assert directory is not None
        frames.append(pd.read_csv(directory / "metrics" / "raw_fold_metrics.csv").sort_values("fold").reset_index(drop=True))
    own = [f[f"{P}/impute_score"].to_numpy(dtype=float) for f in frames]
    bar = [report_common.opponent(f, "bar", "induced") for f in frames]
    mean = float(np.concatenate([values for _, values in bar]).mean())
    v = report_common.verdict([a - b for a, (_, b) in zip(own, bar)], 0.01 * mean)
    worst = max(float(f[f"{P}/baseline/mean_mode/rmse_num_z"].max()) if f"{P}/baseline/mean_mode/rmse_num_z" in f else float("nan") for f in frames)
    print(f"- {variant}: decoder {float(np.concatenate(own).mean()):.4f}, bar's best {mean:.4f} ({sorted({name for name, _ in bar})}): "
          f"{v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}], by seed " + ", ".join(f"{s:+.4f}" for s in v.seeds)
          + f" -> {v.call}; mean fill's rmse_num_z at most {worst:.3f} in a fold")
    return v.call, v.mean


def tally() -> int:
    missing = [f"{v}_s{s}" for v, s in CELLS if not (OUT / f"{v}_s{s}.csv").exists()]
    if missing:
        print(f"incomplete: {len(missing)} of {len(CELLS)} cells are not computed")
        return 1
    if run.gate():
        print("refused: the runs' gate failed")
        return 1
    data = pd.concat([pd.read_csv(OUT / f"{v}_s{s}.csv") for v, s in CELLS], ignore_index=True)
    assert len(data) == len(CELLS) * 5 * len(u.LEARNERS) * len(FILLS) and not data.duplicated([*KEY, "learner", "fill"]).any()
    rows = data.assign(pair=data["variant"].map(run.sibling)).groupby(["pair", "seed", "fold"])["test_rows"].nunique()
    assert (rows == 1).all() and len(rows) == len(CELLS) // 2 * 5, "a pair's two variants do not share their test folds"
    forest = _wide(data, "forest")
    assert len(forest) == len(CELLS) * 5

    print(f"## E192: macro-F1 of a forest fitted on each table's own rows; {len(run.VARIANTS)} variants (marf and its control marfctl at "
          f"20/40/60nan on {', '.join(TABLES)}), seeds {'/'.join(map(str, run.SEEDS))}; {len(CELLS)} cells, every pair on the same test folds")
    print(f"\n### Primary, per table: [F1(K) − F1(missing)] under MAR minus the same under the control, pooled over the three levels per "
          f"(seed, fold), {5 * len(run.SEEDS)} replicates; plain 95% t interval with every seed agreeing in sign, margin {SESOI} (NB: corrected)")
    calls = primary(forest)
    for name, label in CALLS.items():
        print(f"{label}: {', '.join(t for t, c in calls.items() if c == name) or 'none'}")

    print("\n### Beside, per pair (table and level), 15 fold values: [F1(K) − F1(missing)] under MAR minus the control")
    for table in TABLES:
        for level in run.LEVELS:
            part = forest[(forest["table"] == table) & (forest["level"] == f"{level}nan")]
            print(f"- {table} {level}nan: {_pair_line(part, table)}")

    print("\n### Beside, per table and mechanism (pooled over the three levels per (seed, fold)): levels and E189's contrasts")
    for table in TABLES:
        for mechanism in run.MECHANISMS:
            part = forest[(forest["table"] == table) & (forest["mechanism"] == mechanism)]
            print(f"- {table} {mechanism}: " + ", ".join(f"{fill} {part[fill].mean():.4f}" for fill in FILLS))
            for first, second in BESIDE:
                print(u._line(f"  - F1({first}) − F1({second})", _gain(forest, table, mechanism, first, second).to_numpy(dtype=float), first, second))
            print("  " + e189._ruled("E189's rule", part))

    print("\n### Beside: the other contrasts under MAR minus the control, per table (the primary's rule, no study role)")
    for first, second in BESIDE[1:]:
        for table in TABLES:
            print(f"- F1({first}) − F1({second}), {table}: {_call(_did(forest, table, first, second))[1]}")

    print("\n### Beside: logistic regression fitted on each table's own rows, the primary's contrast")
    primary(_wide(data, "logistic"))

    print("\n### Beside, the imputation side: K's induced impute_score minus the bar's best baseline, 15 fold pairs, margin 1% of the bar")
    standing = {variant: _standing(variant) for variant in run.VARIANTS}
    for mechanism in run.MECHANISMS:
        mine = [call for variant, (call, _) in standing.items() if f"_{mechanism}_" in variant]
        print(f"{mechanism}: {report_common.tally(mine)}")
    return 0


def _pair_line(part: pd.DataFrame, table: str) -> str:
    """One pair's 15 fold values of the primary's contrast, MAR minus control, by the primary's rule."""
    d = part.assign(d=part["K"] - part["missing"]).pivot_table(index=["seed", "fold"], columns="mechanism", values="d")
    assert d.shape == (5 * len(run.SEEDS), 2) and not d.isna().any().any(), (table, d.shape)
    return _call(d["marf"] - d["marfctl"])[1]


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["run"] and len(argv) == 3:
        cell(argv[1], int(argv[2]))
    elif argv == ["--jobs"]:
        for variant, seed in sorted(CELLS, key=lambda c: (run.MINUTES[c[0].split("_")[0]], c)):
            if run.run_dir(variant, seed) is not None and not (OUT / f"{variant}_s{seed}.csv").exists():
                print(variant, seed)
    elif argv == ["--selftest"]:
        selftest()
    elif argv == ["--tally"]:
        raise SystemExit(tally())
    else:
        sys.exit(__doc__)

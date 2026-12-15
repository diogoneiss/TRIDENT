"""E193 (docs/tickets/imputation-protocol/82): does E192's call on ``kr-vs-kp`` (MAR lowers the downstream standing
of the default's fill against the gaps left missing) hold on new gap draws? E192's tables and rule on three new
draws of the MAR variants and their matched controls, pooled over the nine pairs (draw and level).

    uv run --python 3.11 python -B scripts/experiments/off_mcar_draws.py run <variant> <seed>   # one CSV under OUT
    uv run --python 3.11 python -B scripts/experiments/off_mcar_draws.py --jobs                 # "variant seed" lines whose run is finished and CSV missing
    uv run --python 3.11 python -B scripts/experiments/off_mcar_draws.py --selftest             # the rule on fabricated cells
    uv run --python 3.11 python -B scripts/experiments/off_mcar_draws.py --tally                # the one read; refuses a partial set

It trains nothing of TRIDENT's and uses no GPU. The cells, the calls and the imputation side are
``off_mcar_utility.py``'s (E192's), pointed at this study by importing ``off_mcar_draws_run.py`` first: no other
study's script may import this one. Run from the checkout root.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import off_mcar_draws_run as run  # noqa: E402, I001  (first: it repoints E192's runner)
from scripts.experiments import off_mcar_utility as e192  # noqa: E402
from scripts.experiments import c15_report  # noqa: E402
from scripts.experiments import indicator_utility as e189  # noqa: E402
from scripts.experiments import report_common  # noqa: E402
from scripts.experiments import sliced_utility as u  # noqa: E402

OUT, CELLS, FILLS = e192.OUT, e192.CELLS, e192.FILLS
assert OUT == run.STATE / "utility" / "csv" and CELLS == [(v, s) for v in run.VARIANTS for s in run.SEEDS]
SECONDARY = ("K", "naive")
BESIDE = (*e192.BESIDE, SECONDARY)
RESULT = {"better": "confirmed on these draws: MAR lowers the fill's standing, every draw's mean below zero",
          "split": "not confirmed: MAR lowers the fill's standing on the pool, but not every draw's mean is below zero",
          "worse": "contradicted: MAR raises the fill's standing on the new draws",
          "equivalent": f"not confirmed: equivalent within {e192.SESOI}", "none": "not settled"}


def _wide(data: pd.DataFrame, learner: str) -> pd.DataFrame:
    """One row per (variant, seed, fold), one column per fill, with the variant's mechanism, draw and level."""
    frame = data[data["learner"] == learner].pivot_table(index=e192.KEY, columns="fill", values="macro_f1").reset_index()
    middle = frame["variant"].str.split("_", expand=True)[1]
    frame["mechanism"] = np.where(middle.str.startswith("marfctl"), "marfctl", "marf")
    frame["draw"] = middle.str.extract(r"d(\d+)$")[0].astype(int)
    frame["level"] = frame["variant"].str.rsplit("_", n=1).str[1]
    return frame


def _gain(frame: pd.DataFrame, mechanism: str, first: str, second: str) -> pd.Series[float]:
    """F1(first) − F1(second) under one mechanism, pooled over the frame's draws and levels per (seed, fold)."""
    part = frame[frame["mechanism"] == mechanism]
    d = part.assign(d=part[first] - part[second]).pivot_table(index=["seed", "fold"], columns=["draw", "level"], values="d")
    assert len(d) == 5 * len(run.SEEDS) and not d.isna().any().any(), (mechanism, d.shape)
    return d.mean(axis=1)


def _did(frame: pd.DataFrame, first: str, second: str) -> pd.Series[float]:
    """The MAR variants' gain minus the controls', per (seed, fold): the same test rows on both sides."""
    return _gain(frame, "marf", first, second) - _gain(frame, "marfctl", first, second)


def _sides(frame: pd.DataFrame, first: str, second: str) -> None:
    for mechanism in run.MECHANISMS:
        print(u._line(f"  - {mechanism}, F1({first}) − F1({second})", _gain(frame, mechanism, first, second).to_numpy(dtype=float), first, second))


def primary(frame: pd.DataFrame) -> str:
    """The pooled call on [F1(K) − F1(missing)] under MAR minus the control, and each draw's own."""
    call, line = e192._call(_did(frame, "K", "missing"))
    print(f"- pooled over {frame['draw'].nunique()} draws and {frame['level'].nunique()} levels: {line}")
    _sides(frame, "K", "missing")
    means = []
    for draw in sorted(set(frame["draw"])):
        d = _did(frame[frame["draw"] == draw], "K", "missing")
        means.append(float(d.mean()))
        print(f"- draw {draw}: {e192._call(d)[1]}")
    result = "split" if call == "better" and not all(m < 0 for m in means) else call
    _, low, high = c15_report.interval(_did(frame, "K", "missing").to_numpy(dtype=float), False)
    small = f"; smaller than the margin (the plain interval lies within ±{e192.SESOI})" if result == "better" and -e192.SESOI < low and high < e192.SESOI else ""
    print(f"E193: {RESULT[result]}{small}")
    return result


def selftest() -> None:
    """Everything the tally prints but the imputation side, on fabricated cells of the real shape: an effect on every
    draw, one carried by a single draw, and none."""
    for effects, expected in (((-0.02, -0.02, -0.02), "better"), ((-0.05, 0.004, 0.004), "split"), ((0.0, 0.0, 0.0), "equivalent")):
        rng = np.random.default_rng(0)
        rows = []
        for draw, effect in zip(run.DRAWS, effects):
            for level in run.LEVELS:
                for mechanism in run.MECHANISMS:
                    for seed in run.SEEDS:
                        for fold in range(1, 6):
                            missing = 0.8 + rng.normal(0, 0.01)
                            for learner in u.LEARNERS:
                                for fill in FILLS:
                                    shift = effect if (fill, mechanism) == ("K", "marf") else 0.0
                                    rows.append({"variant": f"{run.TABLE}_{mechanism}d{draw}_{level}nan", "seed": seed, "fold": fold, "learner": learner,
                                                 "fill": fill, "macro_f1": missing + shift + rng.normal(0, 0.004), "test_rows": f"{seed}-{fold}"})
        got = report(pd.DataFrame(rows))
        assert got == expected, (effects, got)
    print("selftest passed: confirmed, not every draw below zero, equivalent, in that order")


def _ledgers(variant: str, seed: int) -> float:
    """When the run's last fold ledger was written: a cell computed earlier did not read final ledgers."""
    directory = run.run_dir(variant, seed)
    assert directory is not None
    return max(path.stat().st_mtime for path in (directory / "imputation").glob("imputation_fold_*_cells.csv"))


def tally() -> int:
    missing = [f"{v}_s{s}" for v, s in CELLS if not (OUT / f"{v}_s{s}.csv").exists()]
    if missing:
        print(f"incomplete: {len(missing)} of {len(CELLS)} cells are not computed")
        return 1
    if run.gate():
        print("refused: the runs' gate failed")
        return 1
    stale = [f"{v}_s{s}" for v, s in CELLS if (OUT / f"{v}_s{s}.csv").stat().st_mtime < _ledgers(v, s)]
    assert not stale, f"cells computed before their run's last fold ledger: {stale}"
    report(pd.concat([pd.read_csv(OUT / f"{v}_s{s}.csv") for v, s in CELLS], ignore_index=True))
    print("\n### Beside, the imputation side: K's induced impute_score minus the bar's best baseline, 15 fold pairs, margin 1% of the bar")
    standing = {variant: e192._standing(variant) for variant in run.VARIANTS}
    for mechanism in run.MECHANISMS:
        print(f"{mechanism}: {report_common.tally(call for variant, (call, _) in standing.items() if f'_{mechanism}d' in variant)}")
    return 0


def report(data: pd.DataFrame) -> str:
    """The read's downstream part on the 54 cells' rows; returns the primary's result."""
    assert len(data) == len(CELLS) * 5 * len(u.LEARNERS) * len(FILLS) and not data.duplicated([*e192.KEY, "learner", "fill"]).any()
    rows = data.assign(pair=data["variant"].map(run.sibling)).groupby(["pair", "seed", "fold"])["test_rows"].nunique()
    assert (rows == 1).all() and len(rows) == len(CELLS) // 2 * 5, "a pair's two variants do not share their test folds"
    forest = _wide(data, "forest")
    assert len(forest) == len(CELLS) * 5 and sorted(set(forest["draw"])) == list(run.DRAWS)

    print(f"## E193: macro-F1 of a forest fitted on each table's own rows; {len(run.VARIANTS)} variants of {run.TABLE} (draws "
          f"{'/'.join(map(str, run.DRAWS))} of marf and its control marfctl at 20/40/60nan), seeds {'/'.join(map(str, run.SEEDS))}; "
          f"{len(CELLS)} cells, every pair on the same test folds")
    print(f"\n### Primary: [F1(K) − F1(missing)] under MAR minus the same under the control, pooled over the nine pairs (draw and level) per "
          f"(seed, fold), {5 * len(run.SEEDS)} replicates; plain 95% t interval with every seed agreeing in sign, margin {e192.SESOI} (NB: corrected)")
    result = primary(forest)

    print("\n### Secondary: [F1(K) − F1(naive)] under MAR minus the same under the control, the same pooling and rule (the calls' labels are the rule's)")
    print(f"- pooled: {e192._call(_did(forest, *SECONDARY))[1]}")
    _sides(forest, *SECONDARY)
    for draw in run.DRAWS:
        print(f"- draw {draw}: {e192._call(_did(forest[forest['draw'] == draw], *SECONDARY))[1]}")

    print("\n### Beside, per pair (draw and level), 15 fold values: [F1(K) − F1(missing)] under MAR minus the control")
    for draw in run.DRAWS:
        for level in run.LEVELS:
            print(f"- draw {draw} {level}nan: {e192._call(_did(forest[(forest['draw'] == draw) & (forest['level'] == f'{level}nan')], 'K', 'missing'))[1]}")

    print("\n### Beside, per mechanism (pooled over the nine pairs per (seed, fold)): levels and contrasts; then each draw's levels")
    for mechanism in run.MECHANISMS:
        part = forest[forest["mechanism"] == mechanism]
        print(f"- {mechanism}: " + ", ".join(f"{fill} {part[fill].mean():.4f}" for fill in FILLS))
        for first, second in BESIDE:
            print(u._line(f"  - F1({first}) − F1({second})", _gain(forest, mechanism, first, second).to_numpy(dtype=float), first, second))
        print("  " + e189._ruled("E189's rule", part))
    for draw in run.DRAWS:
        for mechanism in run.MECHANISMS:
            part = forest[(forest["mechanism"] == mechanism) & (forest["draw"] == draw)]
            print(f"- draw {draw} {mechanism}: " + ", ".join(f"{fill} {part[fill].mean():.4f}" for fill in FILLS))

    print("\n### Beside: the other contrasts under MAR minus the control, pooled (the primary's rule and labels, no study role)")
    for first, second in e192.BESIDE[1:]:
        print(f"- F1({first}) − F1({second}): {e192._call(_did(forest, first, second))[1]}")

    print("\n### Beside: logistic regression fitted on each table's own rows, the primary's and the secondary's contrasts, pooled")
    logistic = _wide(data, "logistic")
    for first, second in (("K", "missing"), SECONDARY):
        print(f"- F1({first}) − F1({second}): {e192._call(_did(logistic, first, second))[1]}")
        _sides(logistic, first, second)

    return result


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["run"] and len(argv) == 3:
        e192.cell(argv[1], int(argv[2]))
    elif argv == ["--jobs"]:
        for variant, seed in CELLS:
            if run.run_dir(variant, seed) is not None and not (OUT / f"{variant}_s{seed}.csv").exists():
                print(variant, seed)
    elif argv == ["--selftest"]:
        selftest()
    elif argv == ["--tally"]:
        raise SystemExit(tally())
    else:
        sys.exit(__doc__)

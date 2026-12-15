"""E194 (docs/tickets/imputation-protocol/83): does E192's call on ``kr-vs-kp`` (MAR lowers the downstream standing
of the default's fill against the gaps left missing) repeat on E192's own gap draw under E193's seeds? E192's
tables and rule on its six ``kr-vs-kp`` variants; beside, the draw against E193's three on the same seeds and folds.

    uv run --python 3.11 python -B scripts/experiments/off_mcar_reseed.py run <variant> <seed>   # one CSV under OUT
    uv run --python 3.11 python -B scripts/experiments/off_mcar_reseed.py --jobs                 # "variant seed" lines whose run is finished and CSV missing
    uv run --python 3.11 python -B scripts/experiments/off_mcar_reseed.py --selftest             # the whole report on fabricated cells
    uv run --python 3.11 python -B scripts/experiments/off_mcar_reseed.py --prior                # E192's and E193's cells, already read, through this reader
    uv run --python 3.11 python -B scripts/experiments/off_mcar_reseed.py --tally                # the one read; refuses a partial set

It trains nothing of TRIDENT's and uses no GPU. The cells, the calls and the imputation side are
``off_mcar_utility.py``'s (E192's), pointed at this study by importing ``off_mcar_reseed_run.py`` first: no other
study's script may import this one. E192's and E193's cells are read from their CSVs by path. Run from the
checkout root.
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

from scripts.experiments import off_mcar_reseed_run as run  # noqa: E402, I001  (first: it repoints E192's runner)
from scripts.experiments import off_mcar_utility as e192  # noqa: E402
from scripts.experiments import c15_report  # noqa: E402
from scripts.experiments import indicator_utility as e189  # noqa: E402
from scripts.experiments import report_common  # noqa: E402
from scripts.experiments import sliced_utility as u  # noqa: E402

OUT, CELLS, FILLS = e192.OUT, e192.CELLS, e192.FILLS
assert OUT == run.STATE / "utility" / "csv" and CELLS == [(v, s) for v in run.VARIANTS for s in run.SEEDS] and e192.TABLES == (run.TABLE,)
E192_OUT, E193_OUT = run.E192_STATE / "utility" / "csv", run.E193_STATE / "utility" / "csv"
RECORDED = {"E192": -0.0068, "E193": 0.0071}  # the two studies' D as their tickets record it
BESIDE = (*e192.BESIDE[1:], ("K", "naive"))
RESULT = {"better": "repeated on new seeds: MAR lowers the fill's standing on E192's draw",
          "worse": "reversed on new seeds: MAR raises the fill's standing on E192's draw",
          "equivalent": f"not repeated: equivalent within {e192.SESOI}; the draw and the seeds stay unseparated",
          "none": "not settled; the draw and the seeds stay unseparated"}


def _d(data: pd.DataFrame) -> pd.Series[float]:
    """[F1(K) − F1(missing)] of the forest on the MAR variants minus the same on the controls, each side the mean over
    the frame's pairs per (seed, fold); any study's cells."""
    forest = data[data["learner"] == "forest"].pivot_table(index=e192.KEY, columns="fill", values="macro_f1").reset_index()
    forest["control"] = forest["variant"].str.split("_").str[1].str.startswith("marfctl")
    forest["gain"] = forest["K"] - forest["missing"]
    out = []
    for control in (False, True):
        side = forest[forest["control"] == control].groupby(["seed", "fold"])["gain"]
        assert len(side) == 15 and (side.count() == len(forest) // 30).all(), (control, side.count())
        out.append(side.mean())
    difference: pd.Series[float] = out[0] - out[1]
    return difference


def _plain(name: str, d: pd.Series[float]) -> str:
    """A difference with its two intervals and its seeds' means: no call."""
    values = d.to_numpy(dtype=float)
    mean, low, high = c15_report.interval(values, False)
    _, nlow, nhigh = c15_report.interval(values)
    return (f"- {name}: {mean:+.4f} [{low:+.4f}, {high:+.4f}] (NB [{nlow:+.4f}, {nhigh:+.4f}]), by seed "
            + ", ".join(f"{s:+.4f}" for s in d.groupby(level="seed").mean()))


def _load(directory: Path, cells: int) -> pd.DataFrame:
    files = sorted(directory.glob(f"{run.TABLE}_*.csv"))
    assert len(files) == cells, (directory, len(files))
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True)


def prior() -> tuple[pd.DataFrame, pd.DataFrame]:
    """E192's ``kr-vs-kp`` cells and E193's, which must give the D their tickets record."""
    first, others = _load(E192_OUT, 18), _load(E193_OUT, 54)
    assert sorted(set(first["seed"])) == list(run.E192_SEEDS) and sorted(set(others["seed"])) == list(run.SEEDS)
    for name, frame in (("E192", first), ("E193", others)):
        assert f"{_d(frame).mean():+.4f}" == f"{RECORDED[name]:+.4f}", (name, _d(frame).mean())
    return first, others


def across(data: pd.DataFrame, first: pd.DataFrame, others: pd.DataFrame) -> None:
    """Beside: this study's draw next to E192's read of it, and against E193's draws on the same seeds and folds."""
    both = pd.concat([data, others], ignore_index=True)
    assert (both.groupby(["seed", "fold"])["test_rows"].nunique() == 1).all(), "this study's test folds are not E193's"
    print(_plain("E192's draw on E192's seeds (its cells; other folds, so beside this study's line only)", _d(first)))
    print(_plain("E192's draw on these seeds (the primary's D)", _d(data)))
    print(_plain("draws 2 to 4 on these seeds (E193's cells, nine pairs)", _d(others)))
    print(_plain("E192's draw minus draws 2 to 4, paired by (seed, fold)", _d(data) - _d(others)))
    print(_plain("the four draws on these seeds, twelve pairs", _d(both)))


def report(data: pd.DataFrame, first: pd.DataFrame, others: pd.DataFrame) -> str:
    """The read's downstream part on the 18 cells' rows; returns the primary's call."""
    assert len(data) == len(CELLS) * 5 * len(u.LEARNERS) * len(FILLS) and not data.duplicated([*e192.KEY, "learner", "fill"]).any()
    rows = data.assign(pair=data["variant"].map(run.sibling)).groupby(["pair", "seed", "fold"])["test_rows"].nunique()
    assert (rows == 1).all() and len(rows) == len(CELLS) // 2 * 5, "a pair's two variants do not share their test folds"
    forest = e192._wide(data, "forest")
    assert len(forest) == len(CELLS) * 5

    print(f"## E194: macro-F1 of a forest fitted on each table's own rows; E192's {len(run.VARIANTS)} variants of {run.TABLE} (marf and its "
          f"control marfctl at 20/40/60nan), seeds {'/'.join(map(str, run.SEEDS))}; {len(CELLS)} cells, every pair on the same test folds")
    print(f"\n### Primary: [F1(K) − F1(missing)] under MAR minus the same under the control, pooled over the three levels per "
          f"(seed, fold), {5 * len(run.SEEDS)} replicates; plain 95% t interval with every seed agreeing in sign, margin {e192.SESOI} (NB: corrected)")
    result = e192.primary(forest)[run.TABLE]
    _, low, high = c15_report.interval(e192._did(forest, run.TABLE, "K", "missing").to_numpy(dtype=float), False)
    small = f"; smaller than the margin (the plain interval lies within ±{e192.SESOI})" if result in ("better", "worse") and -e192.SESOI < low and high < e192.SESOI else ""
    print(f"E194: {RESULT[result]}{small}")

    print("\n### Beside, per level, 15 fold values: [F1(K) − F1(missing)] under MAR minus the control")
    for level in run.LEVELS:
        print(f"- {level}nan: {e192._pair_line(forest[forest['level'] == f'{level}nan'], run.TABLE)}")

    print("\n### Beside, per mechanism (pooled over the three levels per (seed, fold)): levels and contrasts")
    for mechanism in run.MECHANISMS:
        part = forest[forest["mechanism"] == mechanism]
        print(f"- {mechanism}: " + ", ".join(f"{fill} {part[fill].mean():.4f}" for fill in FILLS))
        for a, b in (e192.BESIDE[0], *BESIDE):
            print(u._line(f"  - F1({a}) − F1({b})", e192._gain(forest, run.TABLE, mechanism, a, b).to_numpy(dtype=float), a, b))
        print("  " + e189._ruled("E189's rule", part))

    print("\n### Beside: the other contrasts under MAR minus the control (the primary's rule and labels, no study role)")
    for a, b in BESIDE:
        print(f"- F1({a}) − F1({b}): {e192._call(e192._did(forest, run.TABLE, a, b))[1]}")

    print("\n### Beside: logistic regression fitted on each table's own rows, the primary's contrast")
    e192.primary(e192._wide(data, "logistic"))

    print("\n### Beside, across studies: the primary's D, no call (E192's and E193's cells were read before this study)")
    across(data, first, others)
    return result


def _fabricated(variants: tuple[str, ...], seeds: tuple[int, ...], effect: float) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for variant in variants:
        for seed in seeds:
            for fold in range(1, 6):
                missing = 0.8 + rng.normal(0, 0.01)
                for learner in u.LEARNERS:
                    for fill in FILLS:
                        shift = effect if fill == "K" and "_marfctl" not in variant else 0.0
                        rows.append({"variant": variant, "seed": seed, "fold": fold, "learner": learner, "fill": fill,
                                     "macro_f1": missing + shift + rng.normal(0, 0.004), "test_rows": f"{seed}-{fold}"})
    return pd.DataFrame(rows)


def selftest() -> None:
    """The whole report but the imputation side, on fabricated cells of the real names: MAR lowers, raises, neither."""
    draws = tuple(f"{run.TABLE}_{m}d{k}_{level}nan" for k in (2, 3, 4) for level in run.LEVELS for m in run.MECHANISMS)
    first, others = _fabricated(run.VARIANTS, run.E192_SEEDS, -0.02), _fabricated(draws, run.SEEDS, 0.0)
    for effect, expected in ((-0.02, "better"), (0.02, "worse"), (0.0, "equivalent")):
        data = _fabricated(run.VARIANTS, run.SEEDS, effect)
        got = report(data, first, others)
        assert got == expected, (effect, got)
        assert abs(float((_d(data) - _d(others)).mean()) - effect) < 0.005 and abs(float(_d(pd.concat([data, others])).mean()) - effect / 4) < 0.005
    print("selftest passed: repeated, reversed, equivalent, in that order")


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
    report(pd.concat([pd.read_csv(OUT / f"{v}_s{s}.csv") for v, s in CELLS], ignore_index=True), *prior())
    print("\n### Beside, the imputation side: K's induced impute_score minus the bar's best baseline, 15 fold pairs, margin 1% of the bar")
    standing = {variant: e192._standing(variant) for variant in run.VARIANTS}
    for mechanism in run.MECHANISMS:
        print(f"{mechanism}: {report_common.tally(call for variant, (call, _) in standing.items() if f'_{mechanism}_' in variant)}")
    return 0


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
    elif argv == ["--prior"]:
        for name, frame in zip(("E192's draw on E192's seeds", "draws 2 to 4 on E193's seeds"), prior()):
            print(_plain(name, _d(frame)))
    elif argv == ["--tally"]:
        raise SystemExit(tally())
    else:
        sys.exit(__doc__)

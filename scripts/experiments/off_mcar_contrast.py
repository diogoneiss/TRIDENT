"""E196 (docs/tickets/imputation-protocol/85): on fresh seeds, is MAR's effect on the downstream standing of the
default's fill lower on ``kr-vs-kp``'s first gap draw (E192's) than on its three later draws (E193's)? All four
draws on the same seeds and test folds.

    uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast.py run <variant> <seed>   # one CSV under OUT
    uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast.py --jobs                 # "variant seed" lines whose run is finished and CSV missing
    uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast.py --selftest             # the whole report on fabricated cells
    uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast.py --prior                # E194's and E193's cells, already read: the contrast E194 printed
    uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast.py --tally                # the one read; refuses a partial set

It trains nothing of TRIDENT's and uses no GPU. The cells and the imputation side are ``off_mcar_utility.py``'s
(E192's), pointed at this study by importing ``off_mcar_contrast_run.py`` first: no other study's script may import
this one. E193's and E194's cells are read from their CSVs by path, for ``--prior`` only: they are never pooled
with this study's. Run from the checkout root.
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

from scripts.experiments import off_mcar_contrast_run as run  # noqa: E402, I001  (first: it repoints E192's runner)
from scripts.experiments import off_mcar_utility as e192  # noqa: E402
from scripts.experiments import c15_report  # noqa: E402
from scripts.experiments import report_common  # noqa: E402
from scripts.experiments import sliced_utility as u  # noqa: E402

OUT, CELLS, FILLS, SESOI = e192.OUT, e192.CELLS, e192.FILLS, e192.SESOI
assert OUT == run.STATE / "utility" / "csv" and CELLS == [(v, s) for v in run.VARIANTS for s in run.SEEDS] and e192.TABLES == (run.TABLE,)
RECORDED = -0.0114  # E194's printed contrast: its draw minus E193's three, on their shared seeds
CONTRAST = {"better": "confirmed: MAR's effect on the fill's standing is lower on draw 1 than on draws 2 to 4",
            "worse": "reversed: MAR's effect on the fill's standing is higher on draw 1 than on draws 2 to 4",
            "equivalent": f"not confirmed: the draws are equivalent within {SESOI}", "none": "not settled"}
EFFECT = {"better": "MAR lowers the fill's standing", "worse": "MAR raises the fill's standing",
          "equivalent": f"equivalent within {SESOI}", "none": "not settled"}


def _d(data: pd.DataFrame) -> pd.Series[float]:
    """[F1(K) − F1(missing)] of the forest on the MAR variants minus the same on the controls, each side the mean over
    the frame's pairs per (seed, fold); any study's cells."""
    forest = data[data["learner"] == "forest"].pivot_table(index=e192.KEY, columns="fill", values="macro_f1").reset_index()
    forest["control"] = forest["variant"].str.contains("_marfctl")
    forest["gain"] = forest["K"] - forest["missing"]
    out = []
    for control in (False, True):
        side = forest[forest["control"] == control].groupby(["seed", "fold"])["gain"]
        assert len(side) == 15 and (side.count() == len(forest) // 30).all(), (control, side.count())
        out.append(side.mean())
    difference: pd.Series[float] = out[0] - out[1]
    return difference


def _of(data: pd.DataFrame, draws: tuple[int, ...]) -> pd.DataFrame:
    return data[data["variant"].map(run.draw).isin(draws)]


def _call(d: pd.Series[float], labels: dict[str, str]) -> tuple[str, str]:
    """The registered call (plain 95% t interval, every seed agreeing, margin SESOI) and its line, the corrected
    interval beside."""
    seeds = sorted(set(d.index.get_level_values("seed")))
    v = report_common.verdict([np.asarray(d.xs(seed, level="seed"), dtype=np.float64) for seed in seeds], SESOI)
    _, low, high = c15_report.interval(d.to_numpy(dtype=float))
    fragile = " (fragile: the corrected interval includes 0)" if v.call in ("better", "worse") and low <= 0 <= high else ""
    return v.call, (f"{v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}] (NB [{low:+.4f}, {high:+.4f}]), by seed "
                    + ", ".join(f"{s:+.4f}" for s in v.seeds) + f" -> {labels[v.call]}{fragile}")


def report(data: pd.DataFrame) -> str:
    """The read's downstream part on the 72 cells' rows; returns the primary's call."""
    assert len(data) == len(CELLS) * 5 * len(u.LEARNERS) * len(FILLS) and not data.duplicated([*e192.KEY, "learner", "fill"]).any()
    assert sorted(set(data["variant"])) == sorted(run.VARIANTS) and sorted(set(data["seed"])) == sorted(run.SEEDS)
    assert (data.groupby(["seed", "fold"])["test_rows"].nunique() == 1).all(), "the 24 variants do not share their test folds"

    print(f"## E196: macro-F1 of a forest fitted on each table's own rows; {len(run.VARIANTS)} variants of {run.TABLE} (four gap draws of "
          f"marf and its control marfctl at 20/40/60nan), seeds {'/'.join(map(str, run.SEEDS))}; {len(CELLS)} cells, all on the same test folds per seed")
    print(f"\n### Primary: D of draw 1 minus D of draws 2 to 4, where D = [F1(K) − F1(missing)] under MAR minus the same under the control, "
          f"each side the mean over its pairs per (seed, fold); {5 * len(run.SEEDS)} replicates; plain 95% t interval with every seed "
          f"agreeing in sign, margin {SESOI} (NB: corrected)")
    contrast = _d(_of(data, (1,))) - _d(_of(data, (2, 3, 4)))
    result, line = _call(contrast, CONTRAST)
    print(f"- {line}")
    _, low, high = c15_report.interval(contrast.to_numpy(dtype=float), False)
    beyond = "; beyond the margin (the plain interval lies wholly outside ±" + f"{SESOI})" if result in ("better", "worse") and (high < -SESOI or low > SESOI) else ""
    print(f"E196: {CONTRAST[result]}{beyond}")

    print("\n### Secondary, no study-level call: each draw's own D by the same rule, and the four draws together (twelve pairs)")
    for k in run.DRAWS:
        print(f"- draw {k}: {_call(_d(_of(data, (k,))), EFFECT)[1]}")
    print(f"- draws 2 to 4: {_call(_d(_of(data, (2, 3, 4))), EFFECT)[1]}")
    print(f"- all four draws: {_call(_d(data), EFFECT)[1]}")

    print("\n### Beside: the contrast of draw 1 against each later draw, the same rule, no study role")
    for k in run.DRAWS[1:]:
        print(f"- draw 1 minus draw {k}: {_call(_d(_of(data, (1,))) - _d(_of(data, (k,))), CONTRAST)[1]}")

    print("\n### Beside: the forest's mean macro-F1 per draw and mechanism (three levels, three seeds, five folds)")
    forest = data[data["learner"] == "forest"]
    for k in run.DRAWS:
        for control in (False, True):
            part = forest[(forest["variant"].map(run.draw) == k) & (forest["variant"].str.contains("_marfctl") == control)]
            means = part.groupby("fill")["macro_f1"].mean()
            print(f"- draw {k} {'marfctl' if control else 'marf'}: " + ", ".join(f"{fill} {means[fill]:.4f}" for fill in FILLS))

    print("\n### Beside: logistic regression fitted on each table's own rows, the primary's contrast, the same rule")
    logistic = data.assign(learner=data["learner"].map({"logistic": "forest", "forest": "other"}))
    print(f"- {_call(_d(_of(logistic, (1,))) - _d(_of(logistic, (2, 3, 4))), CONTRAST)[1]}")
    return result


def _fabricated(effect: float) -> pd.DataFrame:
    """Cells of the real names and shape, with ``effect`` added to the fill under MAR on draw 1 only."""
    rng = np.random.default_rng(0)
    rows = []
    for variant in run.VARIANTS:
        for seed in run.SEEDS:
            for fold in range(1, 6):
                missing = 0.8 + rng.normal(0, 0.01)
                for learner in u.LEARNERS:
                    for fill in FILLS:
                        shift = effect if fill == "K" and "_marfctl" not in variant and run.draw(variant) == 1 else 0.0
                        rows.append({"variant": variant, "seed": seed, "fold": fold, "learner": learner, "fill": fill,
                                     "macro_f1": missing + shift + rng.normal(0, 0.004), "test_rows": f"{seed}-{fold}"})
    return pd.DataFrame(rows)


def selftest() -> None:
    """The whole report but the imputation side, on fabricated cells: draw 1 lower, higher, the same."""
    for effect, expected in ((-0.03, "better"), (0.03, "worse"), (0.0, "equivalent")):
        data = _fabricated(effect)
        got = report(data)
        assert got == expected, (effect, got)
        assert abs(float((_d(_of(data, (1,))) - _d(_of(data, (2, 3, 4)))).mean()) - effect) < 0.005
    broken = _fabricated(0.0)
    broken.loc[broken["variant"] == run.VARIANTS[-1], "test_rows"] += "x"
    try:
        report(broken)
    except AssertionError as error:
        assert "test folds" in str(error)
    else:
        raise AssertionError("a variant on other test folds was accepted")
    print("selftest passed: confirmed, reversed, equivalent, in that order; a variant on other folds is refused")


def prior() -> None:
    """E194's cells (draw 1) and E193's (draws 2 to 4) on their shared seeds: the contrast E194's ticket records."""
    first = pd.concat([pd.read_csv(p) for p in sorted((run.E194_STATE / "utility" / "csv").glob(f"{run.TABLE}_*.csv"))], ignore_index=True)
    others = pd.concat([pd.read_csv(p) for p in sorted((run.E193_STATE / "utility" / "csv").glob(f"{run.TABLE}_*.csv"))], ignore_index=True)
    assert first["variant"].nunique() == 6 and others["variant"].nunique() == 18 and sorted(set(first["seed"])) == sorted(set(others["seed"]))
    contrast = _d(first) - _d(others)
    assert f"{contrast.mean():+.4f}" == f"{RECORDED:+.4f}", contrast.mean()
    print(f"E194's printed contrast, from its cells and E193's (already read, never pooled with this study's): {_call(contrast, CONTRAST)[1]}")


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
        print(f"{mechanism}: {report_common.tally(call for variant, (call, _) in standing.items() if ('_marfctl' in variant) == (mechanism == 'marfctl'))}")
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
        prior()
    elif argv == ["--tally"]:
        raise SystemExit(tally())
    else:
        sys.exit(__doc__)

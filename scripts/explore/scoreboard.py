"""Exploration scoreboard: each arm's impute_score against the baselines its cells logged, and TabPFN v2.

    uv run --python 3.11 python -B scripts/explore/scoreboard.py <seed> <experiment> [<experiment> ...]

Per variant, the model's headline (H) on the population report.py reads, against: ``bar`` (best of the five weak
baselines), ``missforest``, ``strong_live`` (best of missForest, condexp, softimpute, ICE), each chosen per run on its
CV mean as scripts/experiments/report_common.py does, and ``tabpfn`` from scripts/explore/tabpfn_cell.py's CSVs
(``tabpfn_ctx20`` where the masked-context arm ran), folds paired. Per opponent: the median relative gap
(model − opponent) / opponent over variants, wins and losses by more than 1%, how many variants' Nadeau–Bengio 95%
interval lies below or above zero, and a two-sided Wilcoxon p over variants. Run from the checkout root.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))

from scripts.experiments.report_common import opponent  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, nadeau_bengio_interval  # noqa: E402

OPPONENTS = ("bar", "missforest", "strong_live", "tabpfn")
TABPFN = DEFAULT_ROOT / "tabpfn"


def _tabpfn(variant: str, seed: int, population: str) -> dict[str, np.ndarray]:
    found = {}
    for name, suffix in (("tabpfn", ""), ("tabpfn_ctx20", "_ctx20")):
        path = TABPFN / f"{variant}_s{seed}{suffix}.csv"
        if path.exists():
            frame = pd.read_csv(path).sort_values("fold")
            found[name] = frame[f"impute/{population}/baseline/tabpfn/impute_score"].to_numpy(dtype=float)
    return found


def gaps(experiment: str, seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Per opponent, per variant, the fold differences model − opponent and the opponent's fold values."""
    out: dict[str, dict[str, np.ndarray]] = {}
    for (variant, run_seed), run in sorted(finished_runs(DEFAULT_ROOT, experiment).items()):
        if run_seed != seed:
            continue
        raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv").sort_values("fold")
        population = "induced" if "impute/induced/impute_score" in raw.columns else "masked"
        model = raw[f"impute/{population}/impute_score"].to_numpy(dtype=float)
        against = {name: opponent(raw, name, population)[1] for name in OPPONENTS if name != "tabpfn"}
        against |= _tabpfn(variant, seed, population)
        for name, values in against.items():
            out.setdefault(name, {})[variant] = np.stack([model - values, values])
    return out


def line(name: str, per_variant: dict[str, np.ndarray]) -> str:
    relative = np.array([d.mean() / v.mean() for d, v in per_variant.values()])
    below = above = 0
    for d, _ in per_variant.values():
        _, low, high = nadeau_bengio_interval(d)
        below += int(high < 0)
        above += int(low > 0)
    p = float(wilcoxon(relative).pvalue) if len(relative) > 1 and np.any(relative != 0) else float("nan")
    return (
        f"| {name} | {len(relative)} | {np.median(relative):+.2%} | {int((relative < -0.01).sum())} / {int((relative > 0.01).sum())}"
        f" | {below} / {above} | {p:.3g} |"
    )


def main(argv: list[str]) -> None:
    if len(argv) < 2:
        sys.exit(__doc__)
    seed = int(argv[0])
    print(f"Seed {seed}. Gap = (model − opponent) / opponent of fold means; negative is the model ahead.\n")
    print("| experiment | opponent | variants | median gap | wins / losses (>1%) | NB below / above 0 | Wilcoxon p |")
    print("|---|---|---|---|---|---|---|")
    for experiment in argv[1:]:
        found = gaps(experiment, seed)
        for name in (*OPPONENTS, "tabpfn_ctx20"):
            if name in found:
                print(f"| {experiment} " + line(name, found[name]))
    print()
    for experiment in argv[1:]:
        found = gaps(experiment, seed)
        if "tabpfn" in found:
            rows = ", ".join(f"{v} {d.mean() / o.mean():+.1%}" for v, (d, o) in sorted(found["tabpfn"].items()))
            print(f"- {experiment} vs TabPFN per variant: {rows}")
            if "tabpfn_ctx20" in found:
                rows = ", ".join(f"{v} {d.mean() / o.mean():+.1%}" for v, (d, o) in sorted(found["tabpfn_ctx20"].items()))
                print(f"  vs TabPFN with a masked context: {rows}")


if __name__ == "__main__":
    main(sys.argv[1:])

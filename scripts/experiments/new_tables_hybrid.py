"""E201 (docs/tickets/imputation-protocol/90-new-tables-hybrid.md): ADR 0031 decision 6's hybrid (``table_tabpfn``) on the
twelve OpenML tables of E197's draw (E197's three, E198's three, E200's six), 20 to 80nan, three seeds no run has used;
E174's rule with its limits scaled to the study's variants.

    uv run --python 3.11 python -B scripts/experiments/new_tables_hybrid.py train H <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/new_tables_hybrid.py --todo <queue> <queues>   # cells for c15_queue.sh
    uv run --python 3.11 --extra tabpfn python -B scripts/experiments/new_tables_hybrid.py cells <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/new_tables_hybrid.py --units    # "variant seed" lines, largest tables first
    uv run --python 3.11 python -B scripts/experiments/new_tables_hybrid.py --check    # one H configuration for the 48 variants
    uv run --python 3.11 python -B scripts/experiments/new_tables_hybrid.py --selftest
    uv run --python 3.11 python -B scripts/experiments/new_tables_hybrid.py --tally    # the one read; refuses a partial set

E174's shape (``hybrid_fresh_seeds.py``) on tables nothing was developed on: ``train`` is ``deployable_hybrid.train`` (H
with the hidden observed validation cells), ``cells`` is ``hybrid_selection_rules.cells`` (TabPFN refit, H's ledger
asserted equal to the run's) followed by ``missforest_hybrid.add_missforest`` (missForest refit, asserted equal to the
run's logged score). A unit is one (variant, seed): its run and both refits stay on one machine. ``QUEUE_SEEDS``
(comma-separated) limits ``--todo`` and ``--units`` to those seeds, so two machines never take one unit. An H cell's log
carries its score on the ``CELL_DONE`` line: count lines, never print them. Run from the checkout root.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import time
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import deployable_hybrid as e82  # noqa: E402
from scripts.experiments import hybrid_selection_rules as rules  # noqa: E402
from scripts.experiments import missforest_hybrid as mh  # noqa: E402
from scripts.experiments import report_common as common  # noqa: E402

EXPERIMENT = "new-tables-hybrid-2026-12-01"
STATE = Path("/scratch/diogoneiss/trident-2026-12-01-new-tables-hybrid")  # the same path on gorgona8 and medusa1
SEEDS: tuple[int, ...] = (7311, 8039, 7969)  # in no store parameter, script, document or state directory (ticket 90)
_RECORD = json.loads((ROOT / "datasets" / "new_tables.json").read_text())["strata"]
# table -> the study that read the default on it, by its position in its stratum's order
SETS: dict[str, str] = {t["name"]: ("E197", "E198")[k] if k < 2 else "E200" for s in "SMC" for k, t in enumerate(_RECORD[s])}
COST: dict[str, int] = {t["name"]: int(t["rows"]) * int(t["features"]) for s in "SMC" for t in _RECORD[s]}
TABLES: tuple[str, ...] = tuple(SETS)
LEVELS = (20, 40, 60, 80)
VARIANTS: tuple[str, ...] = tuple(f"{table}_{level}nan" for table in TABLES for level in LEVELS)
ARM = "H"
P = "impute/induced"
PRIMARY = (("table_tabpfn", "H"), ("table_tabpfn", "tabpfn"))
SECONDARY = (("table_missforest", "H"), ("crossfit", "table_tabpfn"), ("H", "tabpfn"))
BESIDE = (("H", "bar"), ("tabpfn", "bar"), ("table_tabpfn", "bar"))
Folds = list[NDArray[np.float64]]

e82.EXPERIMENT, e82.STATE, e82.SEEDS, e82.VARIANTS = EXPERIMENT, STATE, SEEDS, VARIANTS
rules.STATE = STATE


def _table(variant: str) -> str:
    return variant.rsplit("_", 1)[0]


def _seeds() -> tuple[int, ...]:
    seeds = tuple(int(s) for s in os.environ["QUEUE_SEEDS"].split(",")) if os.environ.get("QUEUE_SEEDS") else SEEDS
    assert set(seeds) <= set(SEEDS), seeds
    return seeds


def finished(variant: str, seed: int) -> list[Path]:
    """The unit's run directories that reached the cross-validation summary; a run that died leaves none."""
    return [p.parents[1] for p in (STATE / "results" / f"{variant}_s{seed}" / variant).glob("*/metrics/cv_summary.json")]


def trained(variant: str, seed: int) -> bool:
    return len(finished(variant, seed)) == 1 and (STATE / "selection" / f"{variant}_s{seed}" / f"selection_fold_{e82.GROUPS}.csv").exists()


def train(variant: str, seed: int) -> None:
    """One H run. What a run that died left behind is moved aside first: a second run directory beside it would make the
    offline step refuse the unit ("2 ledgers", E174)."""
    assert variant in VARIANTS and seed in SEEDS and not finished(variant, seed), (variant, seed)
    for kind in ("results", "metrics", "selection"):
        left = STATE / kind / f"{variant}_s{seed}"
        if left.exists():
            aside = STATE / "aside" / f"{kind}_{variant}_s{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
            aside.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(left), str(aside))
    e82.train(variant, seed, False)


def units() -> list[tuple[str, int]]:
    """Every (variant, seed) of ``QUEUE_SEEDS``, the costliest tables first (rows times features)."""
    return [(v, s) for _, v, s in sorted(((COST[_table(v)], v, s) for v in VARIANTS for s in _seeds()), key=lambda w: (-w[0], w[1], w[2]))]


def todo(which: int, queues: int) -> None:
    loads = [0] * queues
    for variant, seed in units():
        target = loads.index(min(loads))
        loads[target] += COST[_table(variant)]
        if target == which - 1 and not trained(variant, seed):
            print(ARM, variant, seed)


def cells(variant: str, seed: int) -> None:
    assert trained(variant, seed), f"{variant} s{seed}: no finished run with its selection cells"
    rules.cells(variant, seed)
    mh.add_missforest(EXPERIMENT, STATE / "cells", STATE / "cells-mf", variant, seed)


def check() -> None:
    from src.training.config import complete_configuration, load_hyperparameters

    seen = {}
    for variant in VARIANTS:
        resolved, source = load_hyperparameters(Namespace(dataset_name=variant, task="imputation", decode_checkpoint="loss", decode_calibration="none"))
        text = json.dumps(complete_configuration(resolved, "imputation"), sort_keys=True, default=str)
        seen[variant] = hashlib.sha256(text.encode()).hexdigest()[:12]
        print(variant, seen[variant], source)
    assert len(set(seen.values())) == 1, "the variants do not resolve to one configuration"
    print(text)


def limits(n: int) -> tuple[int, int, int]:
    """E174's limits on 26 variants (worse than TabPFN on at most 1; refuted from 2 worse than H or 3 worse than TabPFN)
    scaled by n/26 and rounded to the nearest count. Worse than H on none is not scaled."""
    return round(1 * n / 26), round(2 * n / 26), round(3 * n / 26)


def reading(under: int, behind: int, n: int) -> str:
    allowed, many_under, many_behind = limits(n)
    if under == 0 and behind <= allowed:
        return "supported"
    return "refuted" if under >= many_under or behind >= many_behind else "mixed"


def calls(values: dict[str, Folds], pairs: tuple[tuple[str, str], ...]) -> dict[str, str]:
    """Each pair's verdict on first minus second, 15 fold pairs, margin 1% of the second's mean; one line a pair."""
    out: dict[str, str] = {}
    for first, second in pairs:
        scale = float(np.mean([v.mean() for v in values[second]]))
        v = common.verdict([a - b for a, b in zip(values[first], values[second])], sesoi=mh.SESOI * scale)
        print(f"  - {first} − {second} {v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}], by seed " + ", ".join(f"{s:+.4f}" for s in v.seeds) + f" -> {v.call}")
        out[f"{first}-{second}"] = v.call
    return out


def _count(found: dict[str, dict[str, str]], key: str, scope: tuple[str, ...]) -> str:
    listed = [found[v][key] for v in scope]
    return " / ".join(f"{name} {listed.count(name)}" for name in ("better", "equivalent", "none", "worse"))


def summary(found: dict[str, dict[str, str]]) -> str:
    """The study line, then every count the ticket registers, without a call of their own."""
    scope = tuple(found)
    n = len(scope)
    under = [v for v in scope if found[v]["table_tabpfn-H"] == "worse"]
    behind = [v for v in scope if found[v]["table_tabpfn-tabpfn"] == "worse"]
    result = reading(len(under), len(behind), n)
    allowed, many_under, many_behind = limits(n)
    print(f"\nE201 PRIMARY `table_tabpfn` on {n} variants: worse than H on {under or 'none'}, worse than TabPFN on {behind or 'none'} -> {result}")
    print(f"  (supported: none worse than H and at most {allowed} worse than TabPFN; refuted: {many_under} or more worse than H, "
          f"or {many_behind} or more worse than TabPFN; {common.RULE}; margin {mh.SESOI:.0%} of the opponent's mean)")
    groups: dict[str, tuple[str, ...]] = {"all": scope}
    groups |= {study: tuple(v for v in scope if SETS[_table(v)] == study) for study in ("E197", "E198", "E200")}
    groups |= {table: tuple(v for v in scope if _table(v) == table) for table in dict.fromkeys(_table(v) for v in scope)}
    groups |= {"80nan": tuple(v for v in scope if v.endswith("_80nan"))}
    for title, pairs in (("PRIMARY's pairs", PRIMARY), ("SECONDARY, no call", SECONDARY), ("BESIDE, the untuned bar as the runs score it, no call", BESIDE)):
        print(f"\n{title} (better / equivalent / none / worse for the first of each pair):")
        for first, second in pairs:
            print(f"  {first} − {second}:")
            for name, members in groups.items():
                print(f"    {name} ({len(members)}): {_count(found, f'{first}-{second}', members)}")
    return result


def selftest() -> None:
    assert limits(48) == (2, 4, 6) and limits(26) == (1, 2, 3) and limits(44) == (2, 3, 5)
    for under, behind, expected in ((0, 0, "supported"), (0, 2, "supported"), (0, 3, "mixed"), (1, 0, "mixed"), (3, 5, "mixed"),
                                    (4, 0, "refuted"), (0, 6, "refuted")):
        assert reading(under, behind, 48) == expected, (under, behind)
    assert reading(0, 1, 26) == "supported" and reading(2, 0, 26) == "refuted" and reading(0, 3, 26) == "refuted" and reading(1, 2, 26) == "mixed"
    rng = np.random.default_rng(0)
    found: dict[str, dict[str, str]] = {}
    for i, variant in enumerate(VARIANTS):
        base = [0.5 + rng.normal(0, 0.01, 5) for _ in SEEDS]
        shift = {"tabpfn": 0.05, "table_tabpfn": 0.03 if i < 3 else -0.03, "table_missforest": 0.0, "crossfit": 0.0, "bar": 0.1}
        values: dict[str, Folds] = {"H": base} | {m: [b + d + rng.normal(0, 0.001, 5) for b in base] for m, d in shift.items()}
        print(f"- `{variant}` (fabricated)")
        found[variant] = calls(values, PRIMARY + SECONDARY + BESIDE)
    assert [found[v]["table_tabpfn-H"] for v in VARIANTS[:4]] == ["worse", "worse", "worse", "better"]
    assert summary(found) == "mixed" and len(found) == 48
    print("selftest passed: the limits' arithmetic, the three readings and the summary on fabricated folds")


def tally() -> int:
    missing = [(v, s) for v in VARIANTS for s in SEEDS
               if len(finished(v, s)) != 1 or not (STATE / "cells-mf" / f"{v}_s{s}" / f"selection_fold_{e82.GROUPS}.csv").exists()]
    if missing:
        print(f"incomplete: {len(missing)} of {len(VARIANTS) * len(SEEDS)} units lack one finished run or their offline cells")
        return 1
    found: dict[str, dict[str, str]] = {}
    for variant in VARIANTS:
        per = [mh.both_sides(STATE / "cells-mf" / f"{variant}_s{s}") for s in SEEDS]
        values: dict[str, Folds] = {m: [np.asarray(p[m], dtype=float) for p in per] for m in per[0]}
        bars = []
        for k, seed in enumerate(SEEDS):
            frame = pd.read_csv(finished(variant, seed)[0] / "metrics" / "raw_fold_metrics.csv").sort_values("fold").reset_index(drop=True)
            assert len(frame) == 5 and np.allclose(frame[f"{P}/impute_score"], values["H"][k], rtol=0, atol=1e-9), (variant, seed)
            bars.append(common.opponent(frame, "bar", "induced"))
        values["bar"] = [np.asarray(v, dtype=float) for _, v in bars]
        shown = ("H", "tabpfn", "table_tabpfn", "missforest", "table_missforest", "crossfit", "bar")
        print(f"- `{variant}` ({SETS[_table(variant)]}): " + ", ".join(f"{m} {np.concatenate(values[m]).mean():.4f}" for m in shown)
              + f"; bar's best by run {sorted({name for name, _ in bars})}; cross-fit picked missForest on {int(np.concatenate(values['crossfit_missforest']).sum())} of 15 folds")
        found[variant] = calls(values, PRIMARY + SECONDARY + BESIDE)
    summary(found)
    return 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:2] == ["train", ARM] and len(argv) == 4:
        train(argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        todo(int(argv[1]), int(argv[2]))
    elif argv[:1] == ["cells"] and len(argv) == 3:
        cells(argv[1], int(argv[2]))
    elif argv == ["--units"]:
        for variant, seed in units():
            print(variant, seed)
    elif argv == ["--check"]:
        check()
    elif argv == ["--selftest"]:
        selftest()
    elif argv == ["--tally"]:
        raise SystemExit(tally())
    else:
        sys.exit(__doc__)

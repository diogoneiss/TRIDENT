"""E211 (docs/tickets/imputation-protocol/98-categorical-hybrid.md): do E201's losses of ADR 0031 decision 6's hybrid
(``table_tabpfn``) to TabPFN on mostly categorical tables repeat on fresh seeds? ``tic-tac-toe``, ``splice`` and ``cmc``
(confirmation, the primary) and ``kr-vs-kp`` (development, beside), 20 to 80nan, seeds no run has used, all on medusa1.

E201's runner (``new_tables_hybrid.py``) unchanged, with its study globals replaced; the same commands:

    uv run --python 3.11 python -B scripts/experiments/categorical_hybrid.py train H <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/categorical_hybrid.py --todo <queue> <queues>
    uv run --python 3.11 --extra tabpfn python -B scripts/experiments/categorical_hybrid.py cells <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/categorical_hybrid.py --units | --check | --selftest | --tally

An H cell's log carries its score on the ``CELL_DONE`` line: count lines, never print them. Run from the checkout root.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import deployable_hybrid as e82  # noqa: E402
from scripts.experiments import hybrid_selection_rules as rules  # noqa: E402
from scripts.experiments import missforest_hybrid as mh  # noqa: E402
from scripts.experiments import new_tables_hybrid as nth  # noqa: E402
from scripts.experiments import report_common as common  # noqa: E402

EXPERIMENT = "categorical-hybrid-2026-12-07"
STATE = Path("/scratch/diogoneiss/trident-2026-12-07-categorical-hybrid")  # medusa1 only
SEEDS: tuple[int, ...] = (5741, 3325, 4470)  # in no store parameter or tag, tracked file or state directory name (ticket 98)
CONFIRMATION = ("tic-tac-toe", "splice", "cmc")
DEVELOPMENT = ("kr-vs-kp",)
E201_LOSSES = ("tic-tac-toe_20nan", "cmc_80nan", "splice_20nan")
VARIANTS: tuple[str, ...] = tuple(f"{t}_{level}nan" for t in CONFIRMATION + DEVELOPMENT for level in nth.LEVELS)
PRIMARY_SCOPE = tuple(v for v in VARIANTS if nth._table(v) in CONFIRMATION)
if os.environ.get("E211_SMOKE"):  # the smoke: seed 999, its own tag and directory; its scores are never printed
    EXPERIMENT, STATE, SEEDS = "categorical-hybrid-smoke-2026-12-07", Path("/scratch/diogoneiss/e211-smoke"), (999,)

nth.EXPERIMENT, nth.STATE, nth.SEEDS, nth.VARIANTS = EXPERIMENT, STATE, SEEDS, VARIANTS
nth.TABLES = CONFIRMATION + DEVELOPMENT
nth.SETS = {t: "confirmation" for t in CONFIRMATION} | {t: "development" for t in DEVELOPMENT}
nth.COST = {t: nth.COST[t] for t in CONFIRMATION} | {"kr-vs-kp": 3196 * 36}
e82.EXPERIMENT, e82.STATE, e82.SEEDS, e82.VARIANTS = EXPERIMENT, STATE, SEEDS, VARIANTS
rules.STATE = STATE


def reading(under: int, behind: int) -> str:
    """The study's rule on the 12 confirmation variants (the agent's, written before the first cell): E201 lost to TabPFN
    on 3 of these 12."""
    if behind >= 2:
        return "repeats"
    return "does not repeat" if behind == 0 and under == 0 else "not settled"


def summary(found: dict[str, dict[str, str]]) -> str:
    under = [v for v in PRIMARY_SCOPE if found[v]["table_tabpfn-H"] == "worse"]
    behind = [v for v in PRIMARY_SCOPE if found[v]["table_tabpfn-tabpfn"] == "worse"]
    result = reading(len(under), len(behind))
    print(f"\nE211 PRIMARY `table_tabpfn` on the {len(PRIMARY_SCOPE)} confirmation variants: worse than TabPFN on {behind or 'none'}, "
          f"worse than H on {under or 'none'} -> {result}")
    print(f"  (repeats: 2 or more worse than TabPFN; does not repeat: none worse than TabPFN and none worse than H; not settled "
          f"otherwise; {common.RULE}; margin {mh.SESOI:.0%} of the opponent's mean)")
    print("  E201's three losses, again worse than TabPFN: " + ", ".join(f"{v} {found[v]['table_tabpfn-tabpfn']}" for v in E201_LOSSES))
    groups: dict[str, tuple[str, ...]] = {"confirmation": PRIMARY_SCOPE, "kr-vs-kp (development, beside)": tuple(v for v in VARIANTS if v not in PRIMARY_SCOPE)}
    groups |= {t: tuple(v for v in VARIANTS if nth._table(v) == t) for t in CONFIRMATION}
    groups |= {"80nan": tuple(v for v in VARIANTS if v.endswith("_80nan"))}
    for title, pairs in (("PRIMARY's pairs", nth.PRIMARY), ("SECONDARY, no call", nth.SECONDARY), ("BESIDE, the untuned bar as the runs score it, no call", nth.BESIDE)):
        print(f"\n{title} (better / equivalent / none / worse for the first of each pair):")
        for first, second in pairs:
            print(f"  {first} − {second}:")
            for name, members in groups.items():
                print(f"    {name} ({len(members)}): {nth._count(found, f'{first}-{second}', members)}")
    return result


def selftest() -> None:
    for under, behind, expected in ((0, 0, "does not repeat"), (0, 1, "not settled"), (1, 0, "not settled"), (0, 2, "repeats"), (3, 5, "repeats")):
        assert reading(under, behind) == expected, (under, behind)
    assert len(VARIANTS) == 16 and len(PRIMARY_SCOPE) == 12 and set(E201_LOSSES) <= set(PRIMARY_SCOPE)
    rng = np.random.default_rng(0)
    found: dict[str, dict[str, str]] = {}
    for i, variant in enumerate(VARIANTS):
        base = [0.5 + rng.normal(0, 0.01, 5) for _ in SEEDS]
        shift = {"tabpfn": 0.05 if i else -0.05, "table_tabpfn": 0.03, "table_missforest": 0.0, "crossfit": 0.0, "bar": 0.1}
        values = {"H": base} | {m: [b + d + rng.normal(0, 0.001, 5) for b in base] for m, d in shift.items()}
        found[variant] = nth.calls(values, nth.PRIMARY + nth.SECONDARY + nth.BESIDE)
    # every table_tabpfn is worse than H; only the first variant is also worse than TabPFN
    assert summary(found) == "not settled"
    print("selftest passed: the three readings and the summary on fabricated folds")


def check() -> None:
    """E201's check over the 12 confirmation variants (one configuration from defaults); kr-vs-kp's four print beside:
    ``kr-vs-kp_20nan`` resolves to its promoted file, which is the imputation default for that variant."""
    nth.VARIANTS = PRIMARY_SCOPE
    nth.check()
    nth.VARIANTS = VARIANTS
    from argparse import Namespace

    from src.training.config import load_hyperparameters

    for variant in VARIANTS[len(PRIMARY_SCOPE):]:
        print(variant, load_hyperparameters(Namespace(dataset_name=variant, task="imputation", decode_checkpoint="loss", decode_calibration="none"))[1])


nth.summary = summary  # tally() calls the module's summary


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv == ["--selftest"]:
        selftest()
    elif argv[:2] == ["train", nth.ARM] and len(argv) == 4:
        nth.train(argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        nth.todo(int(argv[1]), int(argv[2]))
    elif argv[:1] == ["cells"] and len(argv) == 3:
        nth.cells(argv[1], int(argv[2]))
    elif argv == ["--units"]:
        for variant, seed in nth.units():
            print(variant, seed)
    elif argv == ["--check"]:
        check()
    elif argv == ["--tally"]:
        raise SystemExit(nth.tally())
    else:
        sys.exit(__doc__)

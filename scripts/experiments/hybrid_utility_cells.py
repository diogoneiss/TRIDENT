"""E208 (docs/tickets/imputation-protocol/95-hybrid-utility-prauc.md, T81): the cells of ADR 0031 decision 6's
deployable hybrid (``table_tabpfn``) on E147's 22 variants, three fresh seeds, for a downstream PR AUC reading.

    uv run --python 3.11 python -B scripts/experiments/hybrid_utility_cells.py train <variant> <seed>
    uv run --python 3.11 --extra tabpfn python -B scripts/experiments/hybrid_utility_cells.py cells <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/hybrid_utility_cells.py --units                    # "variant seed", dearest first
    uv run --python 3.11 python -B scripts/experiments/hybrid_utility_cells.py --todo <queue> <queues> train|cells
    uv run --python 3.11 python -B scripts/experiments/hybrid_utility_cells.py --selftest

``train`` is ``deployable_hybrid.train`` (H: ``--decode_checkpoint loss --decode_calibration none``, plus the hidden
observed validation cells in ``selection/``) with **MLflow off**, so no store lag or connection pool is involved (E201).
``cells`` is ``hybrid_selection_rules.cells`` (TabPFN v2 refit per training fold; H's ledger asserted equal to the run's
logged H), with the run found from its one finished results directory instead of the store. A unit is one
(variant, seed); every unit runs on medusa1, so each pair is whole on one machine (ADR 0035). ``--todo`` deals the
units over queues by E82/E44's minutes a cell, dearest (spambase) first, and lists those of one queue not yet done.

``HYBRID_UTILITY_SMOKE=<dir>`` switches to the smoke: that state directory, ``vehicle_60nan``, ``spambase_40nan``,
``kr-vs-kp_60nan`` and ``credit-g_60nan`` (one per H lane, every table shape), seed 999. An H cell's log carries scores on its ``CELL_DONE`` line: count lines, never print them. Run from the
checkout root.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from scripts.experiments import deployable_hybrid as e82  # noqa: E402
from scripts.experiments import hybrid_confirmation as hc  # noqa: E402
from scripts.experiments import hybrid_selection_rules as rules  # noqa: E402
from scripts.experiments import report_common as common  # noqa: E402

EXPERIMENT = "hybrid-utility-2026-12-06"  # a label only: nothing is logged to MLflow
MCAR = tuple(f"{t}_{level}nan" for t in ("kr-vs-kp", "spambase", "credit-g") for level in (40, 60, 80)) + (
    "vehicle_60nan", "biodeg_60nan", "kc2_60nan")  # decode_metric_run.VARIANTS, before imputer_utility_cells rebinds it
MAR = tuple(f"{t}_marf_60nan" for t in ("kr-vs-kp", "spambase", "credit-g", "vehicle", "biodeg", "kc2"))
MNAR = tuple(f"{t}_probit_60nan" for t in ("spambase", "vehicle", "biodeg", "kc2"))
SMOKE = os.environ.get("HYBRID_UTILITY_SMOKE", "")
STUDY_STATE = Path("/scratch/diogoneiss/trident-2026-12-06-hybrid-utility")  # medusa1
STATE = Path(SMOKE) if SMOKE else STUDY_STATE
# the smoke: the brief's two units plus one all-categorical and one mixed table, so all four H lanes run (review)
VARIANTS: tuple[str, ...] = ("vehicle_60nan", "spambase_40nan", "kr-vs-kp_60nan", "credit-g_60nan") if SMOKE else MCAR + MAR + MNAR
SEEDS: tuple[int, ...] = (999,) if SMOKE else (5311, 6823, 7457)  # in no store parameter, script or state directory (ticket 95)
MINUTES = hc.MINUTES  # E82/E44's minutes a cell, by table; they only deal the units over the queues


def use(state: Path) -> None:
    """Point this module and the two it drives at ``state``; the study's directory never takes the smoke's seed."""
    global STATE
    assert state != STUDY_STATE or set(SEEDS) == {5311, 6823, 7457}, "the smoke's seed in the study's directory"
    STATE = state
    e82.EXPERIMENT, e82.STATE = EXPERIMENT, state
    rules.STATE = state


def mechanism(variant: str) -> str:
    return "MAR" if "_marf_" in variant else "MNAR" if "_probit_" in variant else "MCAR"


def finished(variant: str, seed: int) -> list[Path]:
    """The unit's run directories that reached the cross-validation summary; a run that died leaves none."""
    return [p.parents[1] for p in (STATE / "results" / f"{variant}_s{seed}" / variant).glob("*/metrics/cv_summary.json")]


def trained(variant: str, seed: int) -> bool:
    return len(finished(variant, seed)) == 1 and (STATE / "selection" / f"{variant}_s{seed}" / f"selection_fold_{e82.GROUPS}.csv").exists()


def celled(variant: str, seed: int) -> bool:
    # rules.cells writes scale_fold_5.json last; selection_fold_5.csv comes before it
    return (STATE / "cells" / f"{variant}_s{seed}" / "scale_fold_5.json").exists()


def _parents(experiment: str, arm: str | None = None) -> dict[tuple[str, int], list[common.Run]]:
    """report_common.parents without the store: every unit's one finished results directory as a ``file://`` run."""
    found: dict[tuple[str, int], list[common.Run]] = {}
    for variant in VARIANTS:
        for seed in SEEDS:
            runs = finished(variant, seed)
            if runs:
                found[variant, seed] = [common.Run(variant, seed, run.as_uri(), "loss") for run in runs]
    return found


# MLflow is off, so rules.cells must find H's run on disk, not in the store
setattr(common, "parents", _parents)
use(STATE)


def _aside(variant: str, seed: int) -> None:
    """What a run that died left behind moves aside: a second run directory would make the cells step refuse the unit."""
    for kind in ("results", "metrics", "selection", "cells"):
        left = STATE / kind / f"{variant}_s{seed}"
        if left.exists():
            aside = STATE / "aside" / f"{kind}_{variant}_s{seed}_{time.strftime('%Y%m%d_%H%M%S')}"
            aside.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(left), str(aside))


def train(variant: str, seed: int) -> None:
    assert variant in VARIANTS and seed in SEEDS and not finished(variant, seed), (variant, seed)
    _aside(variant, seed)
    e82.train(variant, seed, True)


def cells(variant: str, seed: int) -> None:
    assert variant in VARIANTS and seed in SEEDS and trained(variant, seed), f"{variant} s{seed}: no finished run with its selection cells"
    left = STATE / "cells" / f"{variant}_s{seed}"
    if left.exists():  # a refit that died: start it again from nothing
        (STATE / "aside").mkdir(parents=True, exist_ok=True)
        shutil.move(str(left), str(STATE / "aside" / f"cells_{variant}_s{seed}_{time.strftime('%Y%m%d_%H%M%S')}"))
    rules.cells(variant, seed)


def units() -> list[tuple[str, int]]:
    """Every (variant, seed), the dearest tables first."""
    return sorted(((v, s) for v in VARIANTS for s in SEEDS), key=lambda u: (-MINUTES[u[0].split("_")[0]], u[1], u[0]))


def todo(which: int, queues: int, step: str) -> list[tuple[str, int]]:
    """The units dealt to queue ``which`` (least-loaded first, over all units, so the deal never moves) not yet done."""
    done = {"train": trained, "cells": celled}[step]
    loads = [0.0] * queues
    out = []
    for variant, seed in units():
        target = loads.index(min(loads))
        loads[target] += MINUTES[variant.split("_")[0]]
        if target == which - 1 and not done(variant, seed):
            out.append((variant, seed))
    return out


def selftest() -> None:
    assert len(MCAR) == 12 and len(MAR) == 6 and len(MNAR) == 4 and len(set(MCAR + MAR + MNAR)) == 22
    assert {mechanism(v) for v in MCAR} == {"MCAR"} and {mechanism(v) for v in MAR} == {"MAR"} and {mechanism(v) for v in MNAR} == {"MNAR"}
    listed = units()
    assert len(listed) == len(VARIANTS) * len(SEEDS) and listed[0][0].startswith("spambase"), listed[:2]
    saved = STATE
    with tempfile.TemporaryDirectory() as tmp:
        use(Path(tmp))
        for queues in (1, 2, 4):
            dealt = [u for q in range(1, queues + 1) for u in todo(q, queues, "train")]
            assert sorted(dealt) == sorted(listed), "a unit is dealt twice or not at all"
        variant, seed = listed[0]
        run = Path(tmp) / "results" / f"{variant}_s{seed}" / variant / "20261206_000000"
        (run / "metrics").mkdir(parents=True)
        pd.DataFrame({"fold": [3, 1, 2, 5, 4], "impute/induced/impute_score": [0.3, 0.1, 0.2, 0.5, 0.4]}).to_csv(run / "metrics" / "raw_fold_metrics.csv", index=False)
        assert not trained(variant, seed) and (variant, seed) not in common.parents(EXPERIMENT)
        (run / "metrics" / "cv_summary.json").write_text("{}")
        assert (variant, seed) in common.parents(EXPERIMENT) and not trained(variant, seed), "selection cells are required too"
        (Path(tmp) / "selection" / f"{variant}_s{seed}").mkdir(parents=True)
        (Path(tmp) / "selection" / f"{variant}_s{seed}" / "selection_fold_5.csv").write_text("row\n")
        assert trained(variant, seed) and (variant, seed) not in todo(1, 1, "train") and (variant, seed) in todo(1, 1, "cells")
        found = getattr(rules, "common").parents(e82.EXPERIMENT)[(variant, seed)]  # the lookup rules.cells makes
        assert len(found) == 1 and found[0].uri.startswith("file://") and found[0].decode_checkpoint == "loss"
        logged = common.model(common.fold_table(found[0]), found[0], "H")
        assert logged.tolist() == [0.1, 0.2, 0.3, 0.4, 0.5], logged
        _aside(variant, seed)
        assert not finished(variant, seed) and len(list((Path(tmp) / "aside").iterdir())) == 2
    use(saved)
    print(f"selftest passed: 22 variants by mechanism, {len(listed)} units dealt once over 1, 2 and 4 queues, the files-only run lookup "
          "through fold_table and the H readout, the done markers and the move aside")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["train"] and len(argv) == 3:
        train(argv[1], int(argv[2]))
    elif argv[:1] == ["cells"] and len(argv) == 3:
        cells(argv[1], int(argv[2]))
    elif argv == ["--units"]:
        print("\n".join(f"{v} {s}" for v, s in units()))
    elif argv[:1] == ["--todo"] and len(argv) == 4 and argv[3] in ("train", "cells"):
        print("\n".join(f"{v} {s}" for v, s in todo(int(argv[1]), int(argv[2]), argv[3])))
    elif argv == ["--selftest"]:
        selftest()
    else:
        sys.exit(__doc__)

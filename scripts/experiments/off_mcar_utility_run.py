"""E192: the imputation task's default run (arm ``K``) on fresh seeds over the MAR variants (``marf``) and their
matched uniform controls (``marfctl``) of ``credit-g``, ``kr-vs-kp`` and ``pendigits`` at 20, 40 and 60nan
(docs/tickets/imputation-protocol/81), on gorgona8 only. The fold ledgers are what ``off_mcar_utility.py`` reads.

    uv run --python 3.11 python -B scripts/experiments/off_mcar_utility_run.py train K <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/off_mcar_utility_run.py --todo <queue> <queues>
    uv run --python 3.11 python -B scripts/experiments/off_mcar_utility_run.py --check
    uv run --python 3.11 python -B scripts/experiments/off_mcar_utility_run.py --gate

A pair is a ``marf`` variant and its control at one level. ``pendigits``'s ``marf`` variants have a promoted
configuration file (ADR 0018 and ADR 0037) and their controls have none, so a control is trained with its ``marf``
sibling's resolved configuration (``large_batch.py``'s way): the two variants of a pair then differ in the gap
pattern only. ``--check`` resolves every pair without training and refuses a pair whose configurations differ;
``--gate`` checks the same from the finished runs' ``hyperparameters.json``. ``--todo`` deals the cells for
``c15_queue.sh`` (``QUEUE_RUNNER``, ``QUEUE_STATE``), shortest tables first. The trainer is ``classcond_run.py``'s,
repointed when ``train`` is called, never at import. Run from the checkout root.
"""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

EXPERIMENT = "off-mcar-utility-2026-11-29"
STATE = Path("/scratch2/diogoneiss/trident-2026-11-29-off-mcar-utility")
ARM = "K"
MINUTES = {"credit-g": 3.5, "kr-vs-kp": 12.0, "pendigits": 80.0}  # a cell alone; pendigits with ADR 0037's encoder
LEVELS = (20, 40, 60)
MECHANISMS = ("marf", "marfctl")
VARIANTS: tuple[str, ...] = tuple(f"{table}_{m}_{level}nan" for table in MINUTES for level in LEVELS for m in MECHANISMS)
SEEDS: tuple[int, ...] = (3141, 5926, 8979)  # never run on these variants
assert len(VARIANTS) == len(set(VARIANTS)) == 18


def sibling(variant: str) -> str:
    """The ``marf`` variant of the pair: the variant itself, or a control's sibling."""
    return variant.replace("_marfctl_", "_marf_")


def resolved(variant: str) -> dict[str, object]:
    """The configuration a cell of ``variant`` trains with: its ``marf`` sibling's, resolved by the checkout."""
    from src.training.config import build_training_parser, logged_hyperparameters, resolve_training_request

    args = build_training_parser().parse_args(["--dataset_name", sibling(variant), "--task", "imputation"])
    return dict(logged_hyperparameters(resolve_training_request(args)))


def run_dir(variant: str, seed: int) -> Path | None:
    found = sorted((STATE / "results" / f"{variant}_s{seed}_{ARM}" / variant).glob("*/metrics/cv_summary.json"))
    return found[-1].parent.parent if found else None


def train(variant: str, seed: int) -> None:
    from scripts.experiments import classcond_run as e181

    assert variant in VARIANTS and seed in SEEDS, (variant, seed)
    flags: dict[str, object] = {"hyperparams_override": resolved(variant)} if variant != sibling(variant) else {}
    e181.EXPERIMENT, e181.STATE, e181.ARMS = EXPERIMENT, STATE, {ARM: flags}
    e181.train(ARM, variant, seed)


def todo(which: int, queues: int) -> None:
    loads = [0.0] * queues
    for cost, variant, seed in sorted((MINUTES[v.split("_")[0]], v, s) for v in VARIANTS for s in SEEDS):
        target = loads.index(min(loads))
        loads[target] += cost
        if target == which - 1 and run_dir(variant, seed) is None:
            print(ARM, variant, seed)


def check() -> None:
    """Without training: what each variant resolves to on its own, and that a pair trains with one configuration."""
    from src.training.config import build_training_parser, logged_hyperparameters, resolve_training_request

    parser = build_training_parser()
    for variant in VARIANTS:
        own = dict(logged_hyperparameters(resolve_training_request(parser.parse_args(["--dataset_name", variant, "--task", "imputation"]))))
        pinned = variant != sibling(variant)
        trained = own
        if pinned:  # the request train() builds for a control
            request = resolve_training_request(Namespace(**{**vars(parser.parse_args(["--dataset_name", variant, "--task", "imputation"])),
                                                           "hyperparams_override": resolved(variant)}))
            trained = dict(logged_hyperparameters(request))
        assert trained == resolved(variant), f"{variant}: the cell would not train with its marf sibling's configuration"
        differs = sorted(k for k in own if own[k] != trained[k])
        print(f"{variant}: {'pinned to ' + sibling(variant) if pinned else 'its own resolution'}; "
              + (f"differs from its own resolution in {differs}" if differs else "equal to its own resolution"))
    print(f"all {len(VARIANTS) // 2} pairs train with one configuration each")


def gate() -> int:
    """From the finished runs: both variants of a pair logged the same hyperparameters."""
    bad = done = 0
    for variant in VARIANTS:
        for seed in SEEDS:
            mine, other = run_dir(variant, seed), run_dir(sibling(variant), seed)
            if mine is None or other is None:
                continue
            done += 1
            if json.loads((mine / "hyperparameters.json").read_text()) != json.loads((other / "hyperparameters.json").read_text()):
                bad += 1
                print(f"GATE FAIL: {variant} seed {seed} and its marf sibling logged different hyperparameters")
            if not all((mine / "imputation" / f"imputation_fold_{fold}_cells.csv").exists() for fold in range(1, 6)):
                bad += 1
                print(f"GATE FAIL: {variant} seed {seed} lacks a fold ledger")
    print(f"gate: {done} finished cells with a finished sibling checked, {bad} failures")
    return 1 if bad else 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["train"] and len(argv) == 4 and argv[1] == ARM:
        train(argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        todo(int(argv[1]), int(argv[2]))
    elif argv == ["--check"]:
        check()
    elif argv == ["--gate"]:
        raise SystemExit(gate())
    else:
        sys.exit(__doc__)

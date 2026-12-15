"""E194: E192's run (the imputation task's default, arm ``K``) on E192's own gap draw of ``kr-vs-kp``'s MAR variants
and matched controls at 20, 40 and 60nan, on E193's seeds (docs/tickets/imputation-protocol/83), on gorgona8 only.

    uv run --python 3.11 python -B scripts/experiments/off_mcar_reseed_run.py train K <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/off_mcar_reseed_run.py --todo <queue> <queues>
    uv run --python 3.11 python -B scripts/experiments/off_mcar_reseed_run.py --check
    uv run --python 3.11 python -B scripts/experiments/off_mcar_reseed_run.py --gate

The trainer, the dealing, the pair check and the pair gate are ``off_mcar_utility_run.py``'s (E192's), which this
module repoints at import: no other study's script may import it. On top, ``--gate`` requires every cell's logged
hyperparameters to equal those of E192's run of the same variant. Run from the checkout root.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import off_mcar_utility_run as e192  # noqa: E402

E192_STATE, E192_SEEDS = e192.STATE, e192.SEEDS
E193_STATE = Path("/scratch2/diogoneiss/trident-2026-11-30-off-mcar-draws")
TABLE = "kr-vs-kp"
LEVELS, MECHANISMS, sibling = e192.LEVELS, e192.MECHANISMS, e192.sibling
EXPERIMENT = "off-mcar-reseed-2026-11-30"
STATE = Path("/scratch2/diogoneiss/trident-2026-11-30-off-mcar-reseed")
MINUTES = {TABLE: 12.0}
VARIANTS: tuple[str, ...] = tuple(v for v in e192.VARIANTS if v.startswith(f"{TABLE}_"))
SEEDS: tuple[int, ...] = (1618, 3398, 8749)  # E193's; never run on these six variants
assert len(VARIANTS) == 6 and not set(SEEDS) & set(E192_SEEDS)

e192.EXPERIMENT, e192.STATE, e192.MINUTES, e192.VARIANTS, e192.SEEDS = EXPERIMENT, STATE, MINUTES, VARIANTS, SEEDS
run_dir = e192.run_dir


def gate() -> int:
    bad = e192.gate()
    done = 0
    for variant in VARIANTS:
        reference = sorted((E192_STATE / "results" / f"{variant}_s{E192_SEEDS[0]}_K" / variant).glob("*/hyperparameters.json"))[-1]
        for seed in SEEDS:
            mine = run_dir(variant, seed)
            if mine is None:
                continue
            done += 1
            if json.loads((mine / "hyperparameters.json").read_text()) != json.loads(reference.read_text()):
                bad += 1
                print(f"GATE FAIL: {variant} seed {seed} did not log the hyperparameters of E192's run of it")
    print(f"gate: {done} finished cells checked against E192's hyperparameters")
    return 1 if bad else 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["train"] and len(argv) == 4 and argv[1] == e192.ARM:
        e192.train(argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        e192.todo(int(argv[1]), int(argv[2]))
    elif argv == ["--check"]:
        e192.check()
    elif argv == ["--gate"]:
        raise SystemExit(gate())
    else:
        sys.exit(__doc__)

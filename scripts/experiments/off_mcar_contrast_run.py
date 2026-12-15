"""E196: E192's run (the imputation task's default, arm ``K``) on all four gap draws of ``kr-vs-kp``'s MAR variants
and matched controls at 20, 40 and 60nan (docs/tickets/imputation-protocol/85), on seeds nothing has run, on
gorgona8 only.

    uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_run.py train K <variant> <seed>
    uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_run.py --todo <queue> <queues>
    uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_run.py --check
    uv run --python 3.11 python -B scripts/experiments/off_mcar_contrast_run.py --gate

Draw 1 is E192's (``kr-vs-kp_marf_<pp>nan`` and ``kr-vs-kp_marfctl_<pp>nan``); draws 2 to 4 are E193's
(``kr-vs-kp_marfd<k>_<pp>nan`` and ``kr-vs-kp_marfctld<k>_<pp>nan``). The trainer, the dealing, the pair check and
the pair gate are ``off_mcar_utility_run.py``'s (E192's), which this module repoints at import: no other study's
script may import it. On top, ``--check`` and ``--gate`` require every cell's configuration to equal the one E192
trained ``kr-vs-kp_marf_<pp>nan`` with. Run from the checkout root.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import off_mcar_utility_run as e192  # noqa: E402

E192_STATE, E192_SEED = e192.STATE, e192.SEEDS[0]
E193_STATE = Path("/scratch2/diogoneiss/trident-2026-11-30-off-mcar-draws")
E194_STATE = Path("/scratch2/diogoneiss/trident-2026-11-30-off-mcar-reseed")
TABLE = "kr-vs-kp"
DRAWS = (1, 2, 3, 4)
LEVELS, MECHANISMS = e192.LEVELS, e192.MECHANISMS
EXPERIMENT = "off-mcar-contrast-2026-11-30"
STATE = Path("/scratch2/diogoneiss/trident-2026-11-30-off-mcar-contrast")
MINUTES = {TABLE: 12.0}
VARIANTS: tuple[str, ...] = tuple(f"{TABLE}_{m}{'' if k == 1 else f'd{k}'}_{level}nan" for k in DRAWS for level in LEVELS for m in MECHANISMS)
SEEDS: tuple[int, ...] = (4409, 8243, 4673)  # in no store parameter, document, script or state directory
assert len(VARIANTS) == len(set(VARIANTS)) == 24


def draw(variant: str) -> int:
    found = re.search(r"_marf(?:ctl)?d(\d+)_", variant)
    return int(found.group(1)) if found else 1


def sibling(variant: str) -> str:
    """The MAR variant of the pair: the variant itself, or a control's sibling of the same draw."""
    return re.sub(r"_marfctl(d\d+)?_", lambda m: f"_marf{m.group(1) or ''}_", variant)


e192.EXPERIMENT, e192.STATE, e192.MINUTES, e192.VARIANTS, e192.SEEDS, e192.sibling = EXPERIMENT, STATE, MINUTES, VARIANTS, SEEDS, sibling
run_dir = e192.run_dir
assert sorted({sibling(v) for v in VARIANTS}) == sorted(v for v in VARIANTS if "_marfctl" not in v) and len({sibling(v) for v in VARIANTS}) == 12
assert [draw(v) for v in VARIANTS] == [k for k in DRAWS for _ in range(6)]


def first_draw(variant: str) -> str:
    """E192's MAR variant at the same level."""
    return f"{TABLE}_marf_{variant.rsplit('_', 1)[1]}"


def check() -> None:
    e192.check()
    for variant in VARIANTS:
        assert e192.resolved(variant) == e192.resolved(first_draw(variant)), f"{variant}: not E192's configuration at its level"
    print("every cell resolves to the configuration of E192's kr-vs-kp_marf variant at its level")


def gate() -> int:
    bad = e192.gate()
    done = 0
    for variant in VARIANTS:
        reference = sorted((E192_STATE / "results" / f"{first_draw(variant)}_s{E192_SEED}_K" / first_draw(variant)).glob("*/hyperparameters.json"))[-1]
        for seed in SEEDS:
            mine = run_dir(variant, seed)
            if mine is None:
                continue
            done += 1
            if json.loads((mine / "hyperparameters.json").read_text()) != json.loads(reference.read_text()):
                bad += 1
                print(f"GATE FAIL: {variant} seed {seed} did not log E192's hyperparameters at its level")
    print(f"gate: {done} finished cells checked against E192's hyperparameters")
    return 1 if bad else 0


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] == ["train"] and len(argv) == 4 and argv[1] == e192.ARM:
        e192.train(argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        e192.todo(int(argv[1]), int(argv[2]))
    elif argv == ["--check"]:
        check()
    elif argv == ["--gate"]:
        raise SystemExit(gate())
    else:
        sys.exit(__doc__)

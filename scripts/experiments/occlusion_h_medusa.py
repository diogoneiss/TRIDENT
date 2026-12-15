"""E228 moved to medusa1 (docs/tickets/imputation-interpretability/07-occlusion-map-h.md, amendment of 2026-12-14):
``occlusion_map.py``'s ``--study e228a|e228b`` unchanged, with a new tag and a state on medusa1's disk, so no run of
the gorgona8 attempt (tags ``occlusion-h-*-2026-12-12``) is ever counted, read or skipped as done.

    uv run --python 3.11 python -B scripts/experiments/occlusion_h_medusa.py <a|b> train <variant> <seed> [--no-mlflow]
    uv run --python 3.11 python -B scripts/experiments/occlusion_h_medusa.py <a|b> --todo <n>
    uv run --python 3.11 python -B scripts/experiments/occlusion_h_medusa.py <a|b> --check-h [--partial]
    uv run --python 3.11 python -B scripts/experiments/occlusion_h_medusa.py <a|b> --tally

``E228M_SMOKE=1`` points the state at a scratch directory (with ``--no-mlflow``, a smoke). Run from the checkout root.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import occlusion_map as om  # noqa: E402

OLD_DATE, NEW_DATE = "2026-12-12", "2026-12-14"


def use(block: str) -> None:
    om._use_h(block)
    assert om.EXPERIMENT.endswith(OLD_DATE), om.EXPERIMENT
    om.EXPERIMENT = om.EXPERIMENT.removesuffix(OLD_DATE) + NEW_DATE
    name = f"trident-{NEW_DATE}-occlusion-h-{block}"
    om.STATE = Path("/scratch/diogoneiss") / (f"e228m-smoke-{block}" if os.environ.get("E228M_SMOKE") else name)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if argv[:1] not in (["a"], ["b"]) or len(argv) < 2:
        sys.exit(__doc__)
    use(argv[0])
    argv = argv[1:]
    if argv[:1] == ["train"] and len(argv) >= 3:
        om.train(argv[1], int(argv[2]), "--no-mlflow" in argv)
    elif argv[:1] == ["--todo"] and len(argv) == 2:
        om.todo(int(argv[1]))
    elif argv[:1] == ["--check-h"]:
        om.check_h("--partial" in argv)
    elif argv == ["--tally"]:
        om.tally()
    else:
        sys.exit(__doc__)

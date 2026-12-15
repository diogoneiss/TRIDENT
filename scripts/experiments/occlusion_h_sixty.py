"""E234 (docs/tickets/imputation-interpretability/09-occlusion-map-60nan-h.md): E79's cells (the ten tables at 60nan MCAR)
read on H, with E228's recipe, a new tag and a state on medusa1's disk. ``occlusion_map.py`` is unchanged: this
sets its E79 cells (``_use_sixty``) and then E228's H readout, ledger and recipe (as ``_use_h`` does).

    uv run --python 3.11 python -B scripts/experiments/occlusion_h_sixty.py train <variant> <seed> [--no-mlflow]
    uv run --python 3.11 python -B scripts/experiments/occlusion_h_sixty.py --todo <n>    # n in 1..8
    uv run --python 3.11 python -B scripts/experiments/occlusion_h_sixty.py --check-h [--partial]
    uv run --python 3.11 python -B scripts/experiments/occlusion_h_sixty.py --tally

``E234_SMOKE=1`` points the state at a scratch directory (with ``--no-mlflow``, a smoke). Run from the checkout root.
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

EXPERIMENT = "occlusion-h-60nan-2026-12-15"
STATE = Path("/scratch/diogoneiss") / ("e234-smoke" if os.environ.get("E234_SMOKE") else "trident-2026-12-15-occlusion-h-60")
QUEUES = 8  # four a card on medusa1's two cards, as E228 ran


def use() -> None:
    om._use_sixty()
    om.EXPERIMENT, om.STATE, om.QUEUES = EXPERIMENT, STATE, QUEUES
    om.READOUT, om.REMASK, om.KEEP_LEDGER = "H", False, True
    om.RECIPE = {"decode_checkpoint": "loss", "decode_calibration": "none", "score_induced_checkpoint": True, "score_calibrated": True}
    assert len([s for seeds in om.SEEDS.values() for s in seeds]) == 30, om.SEEDS


if __name__ == "__main__":
    use()
    argv = sys.argv[1:]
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

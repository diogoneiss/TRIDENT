"""Exploration cell (CLAUDE.md, "Two modes"): one imputation run at H with MLflow tags ``stage=explore`` and
``experiment=<name>``. Extra ``key=value`` pairs (JSON values, or bare strings) become training arguments, e.g. ``mask_rule=row``.

    uv run --python 3.11 python -B scripts/explore/cell.py <experiment> <variant> <seed> [key=value ...]

Results and metrics under /scratch/diogoneiss/explore/<experiment>/. Run from the checkout root.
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

H = {"decode_checkpoint": "loss", "decode_calibration": "none"}


def _value(text: str) -> object:
    """A JSON value, or the bare string (xargs strips quotes, so ``mask_rule=row`` arrives unquoted)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def main(argv: list[str]) -> None:
    if len(argv) < 3:
        sys.exit(__doc__)
    from train import main as train_main

    experiment, variant, seed = argv[0], argv[1], int(argv[2])
    extra = {k: _value(v) for k, v in (a.split("=", 1) for a in argv[3:])}
    out = Path("/scratch/diogoneiss/explore") / experiment / f"{variant}_s{seed}"
    args = Namespace(
        dataset_name=variant, label_column="class", output_dir=str(out / "results"), metrics_dir=str(out / "metrics"),
        disable_mlflow=False, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
        **{**H, **extra},
        mlflow_tags={"experiment": experiment, "stage": "explore"},
    )
    train_main(args, return_metrics=True)
    print("EXPLORE_DONE", experiment, variant, seed, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

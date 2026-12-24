"""Exploration or confirmation cell (CLAUDE.md, "Two modes"): one imputation run with MLflow tags ``stage`` and
``experiment=<name>``, on one base configuration ``configs/<config>.json`` over the imputation task defaults (default
``v2``, TRIDENT v2 as frozen on 2026-12-17; ``v1`` is the H readout and fold preprocessing alone, the exploration's
``v2-ref``); no variant's file under ``datasets/hiperparams/`` is read. Extra ``key=value`` pairs (JSON values, or
bare strings): ``config=<name>`` and ``stage=<explore|confirm>`` (default explore) are the cell's own; any other
UPPER-case key overrides the configuration (``EPOCHS_PRE=0``), a lower-case one is a training flag. Runs are not mirrored
(``disable_mirror=false`` turns it back on); every line sent to the SLURM cluster also carries ``disable_mlflow=true``.

    uv run --python 3.11 python -B scripts/explore/cell.py <experiment> <variant> <seed> [key=value ...]

Results and metrics under /scratch/diogoneiss/explore/<experiment>/. Run from the checkout root.
"""

from __future__ import annotations

import json
import os
import sys
from argparse import Namespace
from pathlib import Path

# Before any library loads OpenMP: LightGBM's 8 threads a cell otherwise spin, over 19 times slower with 4 cells on 8 CPUs.
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

CONFIGS = ROOT / "configs"
STAGES = ("explore", "confirm")


def _value(text: str) -> object:
    """A JSON value, or the bare string (xargs strips quotes, so ``mask_rule=row`` arrives unquoted)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _check_keys(config: dict[str, object]) -> None:
    """Refuse a configuration key the run would not record (a typo would otherwise be dropped silently)."""
    from src.training.config import complete_configuration
    from src.training.types import Hyperparameters, task_defaults

    known = set(complete_configuration(Hyperparameters.from_mapping(dict(task_defaults("imputation"))), "imputation"))
    unknown = set(config) - known
    if unknown:
        sys.exit(f"unknown configuration keys: {sorted(unknown)}")


def main(argv: list[str]) -> None:
    if len(argv) < 3:
        sys.exit(__doc__)
    from train import main as train_main

    experiment, variant, seed = argv[0], argv[1], int(argv[2])
    extra = {k: _value(v) for k, v in (a.split("=", 1) for a in argv[3:])}
    base, stage = str(extra.pop("config", "v2")), str(extra.pop("stage", "explore"))
    if stage not in STAGES:
        sys.exit(f"stage must be one of {STAGES}, not {stage!r}")
    config = {**json.loads((CONFIGS / f"{base}.json").read_text()), **{k: v for k, v in extra.items() if k.isupper()}}
    flags = {k: v for k, v in extra.items() if not k.isupper()}
    _check_keys(config)
    out = Path("/scratch/diogoneiss/explore") / experiment / f"{variant}_s{seed}"
    args = Namespace(**{
        "dataset_name": variant, "label_column": "class", "output_dir": str(out / "results"),
        "metrics_dir": str(out / "metrics"), "disable_mlflow": False, "plot_losses": False, "save_model": False,
        # Temporary (2026-12-24): each finished run's live mirror scanned every mirror run. scripts/mirror_runs.py does it in bulk.
        "disable_mirror": True,
        "seed": seed, "cv_folds": 5, "task": "imputation", "hyperparams_override": config,
        "mlflow_tags": {"experiment": experiment, "stage": stage, "base_config": base}, **flags,
    })
    train_main(args, return_metrics=True)
    print("EXPLORE_DONE", experiment, variant, seed, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

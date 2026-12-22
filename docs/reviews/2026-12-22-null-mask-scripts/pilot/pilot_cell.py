"""scripts/explore/cell.py for a local pilot: scratch output root, MLflow off. A finished cell is skipped."""
import json, sys, time
from argparse import Namespace
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
out_root, experiment, variant, seed = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
extra = {}
for a in sys.argv[5:]:
    k, v = a.split("=", 1)
    try:
        extra[k] = json.loads(v)
    except json.JSONDecodeError:
        extra[k] = v
out = out_root / experiment / f"{variant}_s{seed}"
if list(out.glob("results/*/*/metrics/cv_summary.json")):
    print("PILOT_SKIP", experiment, variant, seed, flush=True)
    sys.exit(0)
config = {**json.loads((ROOT / "configs" / "b2.json").read_text()), **{k: v for k, v in extra.items() if k.isupper()}}
flags = {k: v for k, v in extra.items() if not k.isupper()}
from train import main as train_main
start = time.time()
args = Namespace(**{
    "dataset_name": variant, "label_column": "class", "output_dir": str(out / "results"), "metrics_dir": str(out / "metrics"),
    "disable_mlflow": True, "plot_losses": False, "save_model": False, "seed": seed, "cv_folds": 5, "task": "imputation",
    "hyperparams_override": config, "mlflow_tags": {"experiment": experiment, "stage": "explore", "base_config": "b2"}, **flags,
})
train_main(args, return_metrics=True)
print("PILOT_DONE", experiment, variant, seed, f"{time.time() - start:.0f}s", flush=True)

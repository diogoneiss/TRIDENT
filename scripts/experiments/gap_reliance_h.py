"""E235 (docs/tickets/imputation-interpretability/10-gap-reliance-h.md): E81's cells (``[NULL]`` against ``[MASK]`` at
60nan, the biodeg dial and three probit pairs, two arms) trained fresh with ADR 0024's H recipe on medusa1, S read in
place on H. ``gap_reliance.py`` is unchanged: this reuses its cells, dealing and S read, and adds the recipe, H's own
test fill beside S (for ``--check-h``) and a tally led by H.

    uv run --python 3.11 python -B scripts/experiments/gap_reliance_h.py train <variant> <seed> <arm> [--no-mlflow]
    uv run --python 3.11 python -B scripts/experiments/gap_reliance_h.py --todo <n>    # n in 1..8
    uv run --python 3.11 python -B scripts/experiments/gap_reliance_h.py --check-h [--partial]
    uv run --python 3.11 python -B scripts/experiments/gap_reliance_h.py --tally

``E235_SMOKE=1`` points the state at a scratch directory (with ``--no-mlflow``, a smoke). Run from the checkout root.
"""

from __future__ import annotations

import filecmp
import json
import os
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import gap_reliance as gr  # noqa: E402
from scripts.experiments import occlusion_map as om  # noqa: E402
from scripts.experiments import report_common as common  # noqa: E402

EXPERIMENT = "gap-reliance-h-2026-12-15"
STATE = Path("/scratch/diogoneiss") / ("e235-smoke" if os.environ.get("E235_SMOKE") else "trident-2026-12-15-gap-reliance-h")
QUEUES = 8  # four a card on medusa1's two cards, as E233 and E234 ran
RECIPE: dict[str, Any] = {"decode_checkpoint": "loss", "decode_calibration": "none", "score_induced_checkpoint": True, "score_calibrated": True}
REFERENCE = "occlusion-h-60nan-2026-12-15"  # E234: the mask arm's four MCAR twins at 101/202/303, same recipe and card
MNAR = [v for v in gr.VARIANTS if "probit" in v]


def use() -> None:
    gr.EXPERIMENT, gr.STATE = EXPERIMENT, STATE
    om.QUEUES = QUEUES
    assert len(gr.VARIANTS) * len(gr.SEEDS) * len(gr.ARMS) == 66 and len(MNAR) == 7, (gr.VARIANTS, MNAR)


def _keep_ledger(out: Path, model: Any, dataset: Any, fold: Any, device: torch.device, fold_ordinal: int,
                 complete_sibling: pd.DataFrame | None) -> None:
    """The read model's own test fill (its induced ledger), random states restored as E81's read does."""
    from src.training.decoding import _score_induced_missing

    if complete_sibling is None:
        raise RuntimeError("E235 needs the complete sibling")
    states =(np.random.get_state(), torch.get_rng_state(),
              torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    was_training = model.training
    model.eval()
    try:
        frame = dataset.frame.drop(columns=[dataset.label_column]).iloc[fold.test_indices].reset_index(drop=True)
        ledger = _score_induced_missing(model, dataset, frame, complete_sibling, fold.test_indices, device)
        out.mkdir(parents=True, exist_ok=True)
        ledger[["row", "column", "imputed"]].to_csv(out / f"ledger_fold_{fold_ordinal}.csv", index=False)
    finally:
        np.random.set_state(states[0])
        torch.set_rng_state(states[1])
        if states[2] is not None:
            torch.cuda.set_rng_state_all(states[2])
        model.train(was_training)


def train(variant: str, seed: int, arm: str, no_mlflow: bool) -> None:
    import src.training.runner as runner
    from src.training.config import complete_configuration, load_hyperparameters
    from train import main as train_main

    if arm not in gr.ARMS:
        sys.exit(f"arm must be one of {gr.ARMS}")
    out = STATE / "reliance" / f"{variant}_s{seed}"
    if arm == "null":
        original = getattr(runner, "train_and_evaluate_decoder")

        def read_after(**kwargs: Any) -> Any:
            outcome = original(**kwargs)
            _keep_ledger(out, outcome.model, kwargs["dataset"], kwargs["fold"], kwargs["device"], kwargs["fold_ordinal"],
                         kwargs["complete_sibling"])
            gr._read_in_place(out, outcome.model, kwargs["dataset"], kwargs["fold"], kwargs["device"],
                              kwargs["fold_ordinal"], kwargs["complete_sibling"])
            return outcome

        setattr(runner, "train_and_evaluate_decoder", read_after)
    resolved, source = load_hyperparameters(Namespace(dataset_name=variant, task="imputation", decode_gap_token=arm, **RECIPE))
    print("cell", variant, seed, arm, "source", source, "resolved", json.dumps(complete_configuration(resolved, "imputation")), flush=True)
    args = Namespace(
        dataset_name=variant, label_column="class",
        output_dir=str(STATE / "results" / f"{variant}_s{seed}_{arm}"), metrics_dir=str(STATE / "metrics" / f"{variant}_s{seed}_{arm}"),
        disable_mlflow=no_mlflow, plot_losses=False, save_model=False, seed=seed, cv_folds=5, task="imputation",
        decode_gap_token=arm, **RECIPE,
        mlflow_tags={} if no_mlflow else {"experiment": EXPERIMENT, "arm": arm},
    )
    metrics = train_main(args, return_metrics=True) or {}
    print("CELL_DONE", json.dumps({k: v for k, v in metrics.items() if k.startswith("impute/induced/") and k.endswith("/impute_score") and "/baseline/" not in k}), flush=True)


def check_h(partial: bool) -> None:
    """Every finished parent is an H run; on every null-arm cell, each fold's read model's test fill equals the run's
    own fold ledger (H's fill), from the cell's one finished run directory, shown to be the store parent's by its fold
    table byte for byte."""
    expected = {(v, s) for v in gr.VARIANTS for s in gr.SEEDS}
    categorical = cells = 0
    for arm in gr.ARMS:
        runs = common.parents(EXPERIMENT, arm)
        assert set(runs) <= expected, (arm, sorted(set(runs) - expected))
        if not partial:
            assert set(runs) == expected, f"arm {arm}: {len(runs)} of {len(expected)} cells finished: --check-h refuses a partial set"
        for (variant, seed), found in sorted(runs.items()):
            assert len(found) == 1, (variant, seed, arm, len(found))
            assert found[0].decode_checkpoint == "loss", (variant, seed, arm, found[0].decode_checkpoint)
            cells += 1
            if arm != "null":
                continue
            stamps = sorted((STATE / "results" / f"{variant}_s{seed}_{arm}" / variant).glob("*/metrics/cv_summary.json"))
            assert len(stamps) == 1, (variant, seed, len(stamps))
            run_dir = stamps[0].parents[1]
            artifacts = common.artifact_path(found[0].uri)
            assert filecmp.cmp(artifacts / "metrics" / "raw_fold_metrics.csv", run_dir / "metrics" / "raw_fold_metrics.csv", shallow=False), (variant, seed)
            for fold in range(1, 6):
                mine = pd.read_csv(STATE / "reliance" / f"{variant}_s{seed}" / f"ledger_fold_{fold}.csv")
                theirs = pd.read_csv(run_dir / "imputation" / f"imputation_fold_{fold}_cells.csv",
                                     usecols=["row", "column", "kind", "population", "imputed"])
                theirs = theirs[theirs["population"] == "induced"]
                both = mine.merge(theirs, on=["row", "column"], how="outer", suffixes=("", "_run"), indicator=True)
                assert len(mine) and (both["_merge"] == "both").all(), (variant, seed, fold, both["_merge"].value_counts().to_dict())
                numeric = (both["kind"] == "numerical").to_numpy()
                assert np.allclose(both.loc[numeric, "imputed"].astype(float), both.loc[numeric, "imputed_run"].astype(float), rtol=0, atol=1e-5), (variant, seed, fold)
                assert (both.loc[~numeric, "imputed"].astype(str) == both.loc[~numeric, "imputed_run"].astype(str)).all(), (variant, seed, fold)
                categorical += int((~numeric).sum())
    print(f"check-h: {cells} of {2 * len(expected)} cells of {EXPERIMENT} finished{' (partial)' if partial else ''}, every parent "
          "decode_checkpoint loss; on each null-arm cell, one finished run directory whose fold table is the store parent's byte "
          f"for byte, and every fold's read model's test fill equal to the run's induced ledger cell by cell (numbers within 1e-5 "
          f"in scaled units, {categorical} categorical cells exactly): S is read on H")


def tally() -> None:
    """E81's printout with H first (K and KC beside), then E81's primary on S, then call B on H's accuracy."""
    runs = {arm: common.parents(EXPERIMENT, arm) for arm in gr.ARMS}
    reference = common.parents(REFERENCE)
    reliance: dict[str, common.Verdict] = {}
    accuracy: dict[str, common.Verdict] = {}
    reproduced: list[float] = []
    for variant in gr.VARIANTS:
        found = {arm: [runs[arm].get((variant, seed)) for seed in gr.SEEDS] for arm in gr.ARMS}
        if any(not f for arm in gr.ARMS for f in found[arm]):
            print(f"- `{variant}`: incomplete")
            continue
        v = common.verdict([np.array(gr._reliance(variant, seed)) for seed in gr.SEEDS])
        reliance[variant] = v
        tables = {arm: [common.fold_table(f[0]) for f in found[arm] if f] for arm in gr.ARMS}
        parts = []
        for readout in ("H", "K", "KC"):
            null = [common.model(t, f[0], readout) for t, f in zip(tables["null"], found["null"]) if f]
            mask = [common.model(t, f[0], readout) for t, f in zip(tables["mask"], found["mask"]) if f]
            d = common.verdict([a - b for a, b in zip(null, mask)], sesoi=0.01 * float(np.mean([m.mean() for m in mask])))
            if readout == "H":
                accuracy[variant] = d
            parts.append(f"{readout} null − mask {d.mean:+.4f} [{d.low:+.4f}, {d.high:+.4f}] {d.call}")
        print(f"- `{variant}`: S {v.mean:+.4f} [{v.low:+.4f}, {v.high:+.4f}] seeds {', '.join(f'{s:+.4f}' for s in v.seeds)} "
              f"-> {'above the SESOI' if gr._above(v) else 'not above'}; accuracy: " + "; ".join(parts))
        for seed, f in zip(gr.SEEDS, found["mask"]):
            old = reference.get((variant, seed))
            if f and old:
                reproduced.append(float(np.max(np.abs(common.model(common.fold_table(old[0]), old[0], "H") - common.model(common.fold_table(f[0]), f[0], "H")))))
    print()
    if reproduced:
        print(f"- mask arm's H against E234's run of the same cell (informational), largest fold difference: {max(reproduced):.2e} over {len(reproduced)} cells")
    dial = [reliance[gr.DIAL[s]].mean for s in gr.DIAL if gr.DIAL[s] in reliance]
    if len(dial) == len(gr.DIAL):
        print(f"- dial (descriptive): S at slopes 0/0.25/0.5/1/2: {', '.join(f'{x:+.4f}' for x in dial)}; strictly rising: {all(a < b for a, b in zip(dial, dial[1:]))}")
    paired = [(m, c) for m, c in gr.PAIRS if m in reliance and c in reliance]
    if paired:
        print("- pairs (descriptive): " + "; ".join(f"{m} S above: {gr._above(reliance[m])}, {c} S above: {gr._above(reliance[c])}" for m, c in paired))
    if gr.DIAL[2.0] not in reliance or gr.DIAL[0.0] not in reliance:
        print("\nPrimary (A): incomplete")
    else:
        steep, flat = reliance[gr.DIAL[2.0]], reliance[gr.DIAL[0.0]]
        if gr._above(steep) and not flat.low > gr.SESOI:
            reading = "supported"
        elif not steep.low > 0:
            reading = "refuted"
        else:
            reading = "mixed"
        print(f"\nPrimary (A): S at slope 2.0 {steep.mean:+.4f} [{steep.low:+.4f}, {steep.high:+.4f}], at MCAR {flat.mean:+.4f} [{flat.low:+.4f}, {flat.high:+.4f}] -> {reading} (SESOI {gr.SESOI})")
    if any(v not in accuracy for v in MNAR):
        print("Call B (ADR 0014 under MNAR, on H): incomplete")
        return
    better = [v for v in MNAR if accuracy[v].call == "better"]
    calls = common.tally(accuracy[v].call for v in MNAR)
    reading = "stands" if not better else f"back to the user: null better on {', '.join(better)}"
    print(f"Call B (ADR 0014 under MNAR, on H): null − mask over the {len(MNAR)} MNAR variants: {calls} -> {reading} ({common.RULE}, SESOI 1% of the mask arm)")


if __name__ == "__main__":
    use()
    argv = sys.argv[1:]
    if argv[:1] == ["train"] and len(argv) >= 4:
        train(argv[1], int(argv[2]), argv[3], "--no-mlflow" in argv)
    elif argv[:1] == ["--todo"] and len(argv) == 2:
        gr.todo(int(argv[1]))
    elif argv[:1] == ["--check-h"]:
        check_h("--partial" in argv)
    elif argv == ["--tally"]:
        tally()
    else:
        sys.exit(__doc__)

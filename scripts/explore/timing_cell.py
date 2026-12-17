"""E236's dedicated timing pass (ticket imputation-protocol/118, Block 2): one arm, one variant, one seed, the five
folds as a run builds them, timed per fold. Run only after the main GPU queue has emptied, one process at a time on
one card, through ``scripts/explore/lane.sh <card> /scratch/diogoneiss/explore/e236-offline/timing.txt``.

    uv run --python 3.11 python -B scripts/explore/timing_cell.py <arm> <variant> <seed> [KEY=value ...]

Arms: ``v2`` and ``v1`` (``configs/<arm>.json``), ``b2`` (v2 with ``EPOCHS_PRE`` 0, ``EPOCHS_DECODE`` 750), ``tabpfn``
(TabPFN v2 as ``scripts/explore/tabpfn_cell.py`` fits it, no masked context) and ``remasker`` (the paper's re-mask
rule, as ``scripts/experiments/remasker_run.py`` with ``REMASKER_REMASK=paper``; numerical-only tables). Every arm
under ``FOLD_PREPROCESSING fold``. Extra UPPER-case ``KEY=value`` pairs override a TRIDENT arm's configuration (the
CPU smoke test). One CSV per call, ``$TIMING_OUT/<arm>_<variant>_s<seed>.csv`` (default
/scratch/diogoneiss/explore/e236-timing), a row per fold; a finished file is skipped. Nothing reaches the store.

Every clock read is preceded by ``torch.cuda.synchronize()`` (``_now``). Only the CUDA context is made before the first
fold, so fold 1 carries one-off costs that differ by arm (cuBLAS handles and kernel loading; TabPFN's import, first
checkpoint read and first forward pass): read an arm's median fold, not the sum. The CSV holds no score: the TRIDENT
arms' stdout (which prints the CV summary) is discarded and their result files go to a temporary folder.

- **TRIDENT arms** run ``train.main`` as ``scripts/explore/cell.py`` builds it (MLflow off), with module globals
  wrapped from outside, nothing edited:
  - ``pretrain_seconds``: ``train_pretrainer`` (``src/training/runner.py:222``), without the fold's scaling.
  - ``decode_train_seconds``: from entering ``train_and_evaluate_decoder`` (``runner.py:242``) to the construction of
    its ``BaselineScorer`` (``decoding.py:276``): decoder set-up, encoding the clean train/validation frames and the
    fixed validation mask, the epoch loop with its validation loss, loading the kept checkpoint
    (``decoding.py:262-265``) and the fold's mean/mode (``decoding.py:268``).
  - ``fit_seconds`` = pretrain_seconds + decode_train_seconds.
  - ``impute_seconds`` = ``predict_seconds``: the forward passes alone (``TridentDecoder.predict``,
    ``src/models.py:668``) on the test fold, with the kept model already loaded, inside the two windows below.
  - ``impute_window_seconds``: the masked window, from that same instant to the return of the first ``_score_population``
    (``decoding.py:279-291``: the test fold's evaluation mask, encoding the masked input and its clean truth, the
    forward pass, the per-cell frame), plus the induced window, the whole first ``_score_induced_missing``
    (``decoding.py:350``; ``decoding.py:736-792``: encoding the gaps as [MASK] and the scaled truth, the forward pass,
    the per-cell frame). Both windows hold work a baseline's ``impute`` does not (encoding the truths and building
    one row per cell with it), so it is an upper bound on inference, kept beside the forward passes. Under the v1/v2
    configurations no other ``_score_*`` call runs on the test fold (no extra rates, no diagnostic flag, calibration
    ``none``); any other one raises. Calls made during training would not count.
  - The baseline imputers are not run: ``BaselineScorer`` is replaced by a scorer with no family, so no
    missForest is fitted and the baseline cache is neither read nor written.
- **Offline arms** rebuild the folds with ``recompute_folds(..., fold_preprocessing="fold")``. ``fit_seconds`` is
  ``fit_tabpfn_imputers`` / ``fit_remasker_imputers``; ``impute_seconds`` = ``predict_seconds`` is the arm's
  ``impute`` summed over the fold's two populations (the mean/mode imputer is not run). Every arm has
  ``total_seconds`` = fit_seconds + impute_seconds.
  - TabPFN v2 (``src/training/tabpfn_baseline.py``): ``fit`` builds one estimator a column (``_fit_column``, line
    145), loading the checkpoint and fitting TabPFN's preprocessors (its default ``fit_mode="fit_preprocessors"``); the
    in-context forward pass over the training rows happens in ``predict`` (line 221), so nearly all of its compute
    lands in ``impute_seconds``. The masked call predicts the induced view too and caches it (lines 172-177, keyed on
    ``id(frame)``), so the induced call is nearly free: only the per-fold sum means anything.
  - ReMasker trains in ``fit``; ``impute`` is its forward pass.
- ``exclusive`` is true only if every ``nvidia-smi`` poll of the card, every 30 s through the call and once at its end,
  listed this process and nothing else (``CUDA_DEVICE_ORDER=PCI_BUS_ID`` makes CUDA's card index nvidia-smi's; seeing
  our own pid confirms it). A job shorter than 30 s between two polls can still be missed. ``n_cells_*`` must agree
  across arms: the same folds and cells.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from argparse import Namespace
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from typing import Any

import pandas as pd

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")  # before CUDA starts: the index nvidia-smi -i reads
import torch  # noqa: E402
from numpy.typing import NDArray

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.backfill_baseline_imputers import FoldScorer, recompute_folds  # noqa: E402
from src import models  # noqa: E402
from src.training import decoding, runner  # noqa: E402
from src.training.imputation_baselines import BaselineImputer, score_baselines  # noqa: E402
from src.training.imputation_metrics import ImputationScores  # noqa: E402
from src.training.remasker import fit_remasker_imputers  # noqa: E402
from src.training.tabpfn_baseline import fit_tabpfn_imputers  # noqa: E402

OUT = Path(os.environ.get("TIMING_OUT", "/scratch/diogoneiss/explore/e236-timing"))
TRIDENT_ARMS: dict[str, tuple[str, dict[str, object]]] = {
    "b2": ("v2", {"EPOCHS_PRE": 0, "EPOCHS_DECODE": 750}), "v2": ("v2", {}), "v1": ("v1", {}),
}
ARMS = (*TRIDENT_ARMS, "tabpfn", "remasker")
COLUMNS = ("arm", "variant", "seed", "fold", "fit_seconds", "pretrain_seconds", "decode_train_seconds",
           "impute_seconds", "predict_seconds", "impute_window_seconds", "total_seconds", "n_cells_masked",
           "n_cells_induced", "exclusive", "device")


def _now() -> float:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


class _NoBaselines:
    def score(self, *args: object) -> ImputationScores:
        return ImputationScores(metrics={}, per_column=pd.DataFrame(columns=["column", "metric", "value"]))


class TridentClock:
    """Per-fold buckets filled by wrappers around the stage functions (module docstring)."""

    def __init__(self) -> None:
        self.folds: dict[int, dict[str, float]] = {}
        self._fold = 0
        self._decoder_started = 0.0
        self._test_started: float | None = None  # set when training is over
        self._depth = 0  # >0 inside a primary test-fold call, where the forward passes count

    def _row(self) -> dict[str, float]:
        return self.folds[self._fold]

    @contextmanager
    def patched(self) -> Iterator[None]:
        originals = [(runner, "train_pretrainer"), (runner, "train_and_evaluate_decoder"), (decoding, "BaselineScorer"),
                     (decoding, "_score_population"), (decoding, "_score_induced_missing"),
                     (models.TridentDecoder, "predict")]
        saved = [getattr(owner, name) for owner, name in originals]
        pretrain, decoder, _, population, induced, predict = saved

        def timed_pretrain(*args: Any, **kwargs: Any) -> Any:
            self._fold += 1
            started = _now()
            out = pretrain(*args, **kwargs)
            self.folds[self._fold] = {"pretrain_seconds": _now() - started, "predict_seconds": 0.0}
            return out

        def timed_decoder(*args: Any, **kwargs: Any) -> Any:
            if kwargs["fold_ordinal"] != self._fold:
                raise RuntimeError(f"decoder fold {kwargs['fold_ordinal']} after pre-training fold {self._fold}")
            self._test_started = None
            self._decoder_started = _now()
            outcome = decoder(*args, **kwargs)
            row = self._row()
            row.setdefault("induced_seconds", 0.0)
            row.setdefault("n_cells_induced", 0.0)
            self._test_started = None
            return outcome

        def no_baselines(*args: object, **kwargs: object) -> _NoBaselines:
            now = _now()
            self._row()["decode_train_seconds"] = now - self._decoder_started
            self._test_started = now
            return _NoBaselines()

        def primary(name: str, function: Callable[..., Any], start: Callable[[], float]) -> Callable[..., Any]:
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                if self._test_started is None or self._depth:
                    return function(*args, **kwargs)
                row = self._row()
                if f"{name}_seconds" in row:
                    raise RuntimeError(f"a second top-level test-fold call of the {name} population: not timed")
                started = start()
                self._depth += 1
                try:
                    out = function(*args, **kwargs)
                finally:
                    self._depth -= 1
                row[f"{name}_seconds"] = _now() - started
                row[f"n_cells_{name}"] = float(len(out))
                return out
            return wrapped

        def timed_predict(model: Any, data: Any) -> Any:
            if not self._depth:
                return predict(model, data)
            started = _now()
            out = predict(model, data)
            self._row()["predict_seconds"] += _now() - started
            return out

        assert self._test_started is None
        wrappers = [timed_pretrain, timed_decoder, no_baselines,
                    primary("masked", population, lambda: self._test_started or 0.0),
                    primary("induced", induced, _now), timed_predict]
        try:
            for (owner, name), wrapper in zip(originals, wrappers):
                setattr(owner, name, wrapper)
            yield
        finally:
            for (owner, name), original in zip(originals, saved):
                setattr(owner, name, original)

    def rows(self) -> dict[int, dict[str, float]]:
        out = {}
        for fold, row in self.folds.items():
            fit = row["pretrain_seconds"] + row["decode_train_seconds"]
            out[fold] = {**row, "fit_seconds": fit, "impute_seconds": row["predict_seconds"],
                         "impute_window_seconds": row["masked_seconds"] + row["induced_seconds"],
                         "total_seconds": fit + row["predict_seconds"]}
        return out


def _trident(arm: str, variant: str, seed: int, extra: dict[str, object]) -> dict[int, dict[str, float]]:
    from scripts.explore.cell import CONFIGS, _check_keys
    from train import main as train_main

    base, overrides = TRIDENT_ARMS[arm]
    config = {**json.loads((CONFIGS / f"{base}.json").read_text()), **overrides, **extra}
    _check_keys(config)
    clock = TridentClock()
    with tempfile.TemporaryDirectory() as out, clock.patched():  # the run's score files are never kept
        args = Namespace(
            dataset_name=variant, label_column="class", output_dir=f"{out}/results", metrics_dir=f"{out}/metrics",
            disable_mlflow=True, no_baseline_cache=True, plot_losses=False, save_model=False, seed=seed, cv_folds=5,
            task="imputation", hyperparams_override=config, mlflow_tags={},
        )
        train_main(args, return_metrics=True)
    return clock.rows()


class _Timed:
    """The arm's imputer, its ``impute`` timed; the same frame and mask go through (TabPFN caches on them)."""

    def __init__(self, inner: BaselineImputer) -> None:
        self.inner, self.name, self.seconds = inner, inner.name, 0.0

    def fit(self, frame: pd.DataFrame) -> None:
        self.inner.fit(frame)

    def impute(self, frame: pd.DataFrame, hidden: NDArray[Any]) -> pd.DataFrame:
        started = _now()
        out = self.inner.impute(frame, hidden)
        self.seconds += _now() - started
        return out


def offline_scorer(arm: str) -> Callable[[pd.DataFrame, Sequence[str], Sequence[str]], FoldScorer]:
    def factory(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> FoldScorer:
        if arm == "remasker" and categorical:
            raise ValueError(f"ReMasker is timed on numerical-only tables; this one has {list(categorical)}")
        started = _now()
        fitted = fit_tabpfn_imputers(train, numerical, categorical) if arm == "tabpfn" else \
            fit_remasker_imputers(train, numerical, (), remask="paper")
        fit_seconds = _now() - started
        timed = _Timed(fitted[0])

        def score(test: pd.DataFrame, cells: pd.DataFrame, naive: Mapping[str, float | str]) -> Mapping[str, float]:
            before = timed.seconds
            score_baselines([timed], test, cells, naive)  # runs impute; its scores are dropped
            return {"fit_seconds": fit_seconds, "impute_seconds": timed.seconds - before, "n_cells": float(len(cells))}

        return score

    return factory


def _offline(arm: str, variant: str, seed: int) -> dict[int, dict[str, float]]:
    folds = recompute_folds(variant, seed, 5, 0.2, [], fold_scorer=offline_scorer(arm), fold_preprocessing="fold")
    rows = {}
    for fold, metrics in folds.items():
        impute = metrics["impute/masked/impute_seconds"] + metrics.get("impute/induced/impute_seconds", 0.0)
        rows[fold] = {
            "fit_seconds": metrics["impute/masked/fit_seconds"], "impute_seconds": impute, "predict_seconds": impute,
            "total_seconds": metrics["impute/masked/fit_seconds"] + impute,
            "n_cells_masked": metrics["impute/masked/n_cells"], "n_cells_induced": metrics.get("impute/induced/n_cells", 0.0),
        }
    return rows


def _others_on_card() -> list[str] | None:
    """Other compute processes on the card CUDA_VISIBLE_DEVICES names; None when it names no single card, the query
    fails, or the listing lacks this process (another card was read)."""
    card = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not card.isdigit():
        return None
    try:
        listed = subprocess.run(["nvidia-smi", "-i", card, "--query-compute-apps=pid,process_name,used_memory",
                                 "--format=csv,noheader"], capture_output=True, text=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None  # a failed query must not lose a finished run: it only clears ``exclusive``
    lines = [line.strip() for line in listed.splitlines() if line.strip()]
    others = [line for line in lines if line.split(",")[0].strip() != str(os.getpid())]
    return others if len(others) < len(lines) else None


@contextmanager
def watched_card(every: float = 30.0) -> Iterator[list[list[str] | None]]:
    """Polls ``_others_on_card`` through the block and once at its end; the caller reads the polls afterwards."""
    polls: list[list[str] | None] = []
    stop = threading.Event()

    def poll() -> None:
        while True:
            polls.append(_others_on_card())
            if stop.wait(every):
                return

    thread = threading.Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield polls
    finally:
        stop.set()
        thread.join()
        polls.append(_others_on_card())


def main(argv: list[str]) -> None:
    if len(argv) < 3 or argv[0] not in ARMS:
        sys.exit(__doc__)
    if not Path("train.py").exists():
        sys.exit(f"run from the TRIDENT checkout root, not {Path.cwd()}")
    from scripts.explore.cell import _value

    arm, variant, seed = argv[0], argv[1], int(argv[2])
    extra = {k: _value(v) for k, v in (a.split("=", 1) for a in argv[3:])}
    if any(not k.isupper() for k in extra) or (extra and arm not in TRIDENT_ARMS):
        sys.exit("only UPPER-case configuration overrides, and only for a TRIDENT arm")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{arm}_{variant}_s{seed}.csv"
    if path.exists():
        print(f"SKIP {path.name}: done", flush=True)
        return
    warnings.filterwarnings("ignore", category=UserWarning)
    if torch.cuda.is_available():
        torch.zeros(1, device="cuda")  # the CUDA context, so the first poll lists this process
    device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    started = time.time()
    with watched_card() as polls, open(os.devnull, "w") as quiet, redirect_stdout(quiet):  # train.main prints scores
        rows = _trident(arm, variant, seed, extra) if arm in TRIDENT_ARMS else _offline(arm, variant, seed)
    exclusive = all(poll == [] for poll in polls)
    if not exclusive:
        seen = sorted({line for poll in polls if poll for line in poll})
        failed = sum(poll is None for poll in polls)
        print(f"WARN not exclusive: {len(polls)} polls, {failed} unreadable or without this process, others {seen}",
              flush=True)
    with path.with_suffix(".partial").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(COLUMNS)
        for fold, row in sorted(rows.items()):
            fixed = {"arm": arm, "variant": variant, "seed": seed, "fold": fold, "exclusive": str(exclusive).lower(), "device": device,
                     "n_cells_masked": int(row["n_cells_masked"]), "n_cells_induced": int(row["n_cells_induced"])}
            writer.writerow([fixed.get(column, row.get(column, "")) for column in COLUMNS])
    path.with_suffix(".partial").rename(path)
    print(f"DONE {path.name}: {len(rows)} folds, {time.time() - started:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])

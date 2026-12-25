"""The extended clean timing: what one table costs to impute, ten methods on 14 variants, seed 7001 (descriptive, no call).

    P=".venv/bin/python -B scripts/explore/timing_extended.py"
    $P run    [--out DIR] [--methods b2,gain] [--variants cmc_60nan] [--threads 4] [--card 0] [--cap 10800] [--smoke]
    $P render [--out DIR] > docs/reports/timing-extended.md

``run`` takes the items (method x variant) one at a time, each in a process of its own, and writes
``<out>/<method>_<variant>_s7001.csv``, a row per fold; an item with a CSV is skipped, whatever its status, so delete the
file to run it again. It starts an item only on a free machine: no compute process on either card and at most
``MAX_OTHER_CORES`` cores busy outside its own process tree. Otherwise it waits and says in ``<out>/progress.log`` who is
there. An item over ``--cap`` seconds is killed with its workers; the folds it had finished are kept, the others say ``capped``.
``--smoke`` is for tests: one epoch where the method has epochs, no waiting, rows stamped so that ``render`` refuses them.

**The job timed** is the same for every method: learn from the fold's training rows, then fill the test fold's own gaps
once. No score is computed on it. (E236's pass summed two populations, the evaluation mask and the gaps; the external
workers only ever fill the gaps.) Folds, scaling and export are outside the clock, which reads after
``torch.cuda.synchronize()`` (``timing_cell._now``).

- **Folds:** fold 1 alone, on every table (``FOLDS``; the user's choice of 2026-12-24, before any timing), so a figure is one
  measurement, with no spread between folds.
- **Warm-up:** the same code on fold 1 of a small table, one epoch, in the item's process before its first fold; apart, in
  ``warmup_seconds``. An external worker is a new process a fold: its imports are outside its clock.
- **b2:** ``timing_cell``'s clocks on ``configs/b2.json``, MLflow and mirror off. ``impute_seconds`` is ``decoding._fill_gaps`` on
  the test rows (encoding, forward pass, reading the fills back); ``forward_seconds`` is the forward pass alone, the mean of the
  two that E236's ``impute_seconds`` summed.
- **tabpfn:** the project's imputer as it is. Its fit stores the context; the pass over it is in ``impute_seconds``.
- **tabpfn_cached:** the same imputer with ``fit_mode="fit_with_cache"``, given through its ``factory`` argument, so
  ``src/training/tabpfn_baseline.py`` is untouched. The pass over the context moves into the fit, once. All the columns' caches
  do not fit the card together, so one column is held at a time; ``cache_mb`` is their sum, what repeated imputation without
  refitting would have to hold.
- **tabpfn35:** TabPFN v3.5 in the same imputer, without v2's row and class caps (E270). The package keeps the weights in
  the process after the warm-up reads them, so ``fit_seconds`` holds only each column's model build.
- **remasker:** the paper's re-mask rule, tables without categorical columns only.
- **gain:** its worker, with a clock around the class's ``fit`` and ``transform`` put on from outside.
- **hyperimpute:** transductive, one call on training and test rows together. It has no separate imputing step: only
  ``total_seconds`` is filled, and the row's note says so.

**CPU threads:** ``--threads`` (4, as ``lane.sh`` and ``classics_run.py``) for what runs in this project, 1 for the external workers, as
in E242 and E253, which more threads slow down: on cmc's fold 1, GAIN 20 s at 1
thread and 33 s at 3, HyperImpute 9 s and 22 s (2026-12-24, on a loaded machine).

``exclusive`` is true only if every sample of the item (every ``SAMPLE_SECONDS`` and at its end) found no other compute process on
either card and at most ``MAX_OTHER_CORES`` cores busy outside this process tree. The CPU figure is the machine's own busy time
between two samples minus this tree's, so a process that came and went between them counts too.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import pwd
import shutil
import signal
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from contextlib import redirect_stdout, suppress
from dataclasses import dataclass, replace
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

SEED = 7001
NUMERICAL = tuple(f"{name}_60nan" for name in (
    "diabetes", "climate-model-simulation-crashes", "wdbc", "segment", "steel-plates-fault", "mfeat-zernike",
    "wall-robot-navigation", "texture"))
CATEGORICAL = tuple(f"{name}_60nan" for name in ("tic-tac-toe", "cmc", "churn", "splice"))
VARIANTS = (*NUMERICAL, *CATEGORICAL, "gas-drift_60nan", "mimic-wide_natural")
FOLDS = (1,)
LABEL = {"b2": "B2", "tabpfn": "TabPFN v2", "tabpfn_cached": "TabPFN v2, cached", "tabpfn35": "TabPFN v3.5", "macode": "MaCoDE", "remasker": "ReMasker",
         "hyperimpute": "HyperImpute", "gain": "GAIN", "hgb": "HGB", "missforest": "missForest"}
WORKERS = ("hyperimpute", "gain")
ON_CPU = (*WORKERS, "hgb", "missforest")
EXTERNAL = Path("/scratch/diogoneiss/trident-external-imputers")
OUT = Path("/scratch/diogoneiss/explore/timing-extended")
COLUMNS = ("method", "variant", "seed", "fold", "folds", "status", "error", "note", "device", "n_cells", "fit_seconds",
           "impute_seconds", "total_seconds", "forward_seconds", "warmup_seconds", "peak_vram_mb", "cache_mb", "threads",
           "exclusive", "other_cores_max", "others", "started_at", "versions", "smoke")
SECONDS = ("fit_seconds", "impute_seconds", "total_seconds", "forward_seconds")
MAX_OTHER_CORES = 1.0
SAMPLE_SECONDS = 10.0
WAIT_SECONDS = 60.0
TRANSDUCTIVE = "transductive: one call on training and test rows together, no separate imputing step"

Row = dict[str, Any]
Emit = Callable[[Row], None]

# GAIN's worker, unedited, with a clock around the two calls it makes: argv is worker.py, then the fold directory.
GAIN_SPLIT = """
import importlib.util, json, sys, time
from pathlib import Path
spec = importlib.util.spec_from_file_location("worker", sys.argv[1])
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
seconds = {}
def timed(name):
    stock = getattr(worker.Gain, name)
    def call(self, *args):
        started = time.perf_counter()
        out = stock(self, *args)
        seconds[name] = time.perf_counter() - started
        return out
    setattr(worker.Gain, name, call)
timed("fit")
timed("transform")
code = worker.run(Path(sys.argv[2]))
Path(sys.argv[2], "split.json").write_text(json.dumps(seconds))
sys.exit(code)
"""


def items(methods: Sequence[str], variants: Sequence[str]) -> list[tuple[str, str]]:
    """Table by table, so that a stopped pass leaves whole tables. ReMasker has no categorical path."""
    return [(m, v) for v in variants for m in methods if m != "remasker" or v in (*NUMERICAL, "gas-drift_60nan")]


# ---------------------------------------------------------------- who else is on the machine


@dataclass(frozen=True)
class Occupancy:
    cards: list[str] | None  # other compute processes, on either card; None: nvidia-smi did not answer
    cores: float  # busy outside this process tree since the last read
    busiest: list[str]

    @property
    def free(self) -> bool:
        return self.cards == [] and self.cores <= MAX_OTHER_CORES

    def __str__(self) -> str:
        cards = "nvidia-smi did not answer" if self.cards is None else f"cards: {'; '.join(self.cards) or 'free'}"
        return f"{cards} | {self.cores:.1f} other cores: {'; '.join(self.busiest) or 'nobody above 0.2'}"


def _compute_apps() -> dict[int, str] | None:
    try:
        listed = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id,used_memory", "--format=csv,noheader"],
                                capture_output=True, text=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = [[part.strip() for part in line.split(",")] for line in listed.splitlines() if line.strip()]
    return {int(row[0]): f"{row[1]} {row[2]}" for row in rows}


@dataclass(frozen=True)
class _Process:
    parent: int
    own: float  # CPU seconds of its threads
    children: float  # and of the children it has waited for


def _processes() -> dict[int, _Process]:
    tick, found = os.sysconf("SC_CLK_TCK"), {}
    for entry in os.listdir("/proc"):
        if entry.isdigit():
            try:
                fields = Path("/proc", entry, "stat").read_text(errors="replace").rpartition(")")[2].split()
            except OSError:  # it ended
                continue
            found[int(entry)] = _Process(int(fields[1]), (int(fields[11]) + int(fields[12])) / tick,
                                         (int(fields[13]) + int(fields[14])) / tick)
    return found


def _busy_seconds() -> float:
    """CPU seconds the machine has spent working: user, nice, system, irq, softirq, steal."""
    fields = [int(part) for part in Path("/proc/stat").read_text().split("\n", 1)[0].split()[1:]]
    return sum(fields[i] for i in (0, 1, 2, 5, 6, 7)) / os.sysconf("SC_CLK_TCK")


def _tree(processes: Mapping[int, _Process], root: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for pid, process in processes.items():
        children.setdefault(process.parent, []).append(pid)
    ours, stack = set(), [root]
    while stack:
        pid = stack.pop()
        ours.add(pid)
        stack.extend(children.get(pid, []))
    return ours


def _describe(pid: int) -> str:
    try:
        user = pwd.getpwuid(os.stat(f"/proc/{pid}").st_uid).pw_name
        command = Path("/proc", str(pid), "cmdline").read_text(errors="replace").replace("\0", " ").strip()
    except (OSError, KeyError):
        return f"pid {pid}"
    return f"pid {pid} {user} {command[:120]}"


class Machine:
    """What runs outside this process and its descendants; each read covers the time since the one before."""

    def __init__(self) -> None:
        self._last = self._snapshot()

    @staticmethod
    def _snapshot() -> tuple[float, float, float, dict[int, float], set[int]]:
        processes = _processes()
        ours = _tree(processes, os.getpid())
        # A child's time moves to its parent's ``children`` when it is waited for, so the sum loses nothing.
        spent = sum(processes[p].own + processes[p].children for p in ours if p in processes)
        return time.monotonic(), _busy_seconds(), spent, {p: q.own for p, q in processes.items() if p not in ours}, ours

    def read(self) -> Occupancy:
        apps = _compute_apps()
        at, busy, spent, others, ours = self._snapshot()
        before_at, before_busy, before_spent, before_others, _ = self._last
        self._last = at, busy, spent, others, ours
        elapsed = max(at - before_at, 1.0)  # an item's first and last windows can be 0.06 s: clock ticks there are not busy cores
        cores = max((busy - before_busy - (spent - before_spent)) / elapsed, 0.0)
        use = sorted(((seconds - before_others.get(pid, 0.0)) / elapsed, pid) for pid, seconds in others.items())
        busiest = [f"{share:.1f} {_describe(pid)}" for share, pid in reversed(use[-5:]) if share > 0.2]
        cards = None if apps is None else [f"{where} {_describe(pid)}" for pid, where in apps.items() if pid not in ours]
        return Occupancy(cards, cores, busiest)


def _stamp() -> str:
    return datetime.now(ZoneInfo("America/Sao_Paulo")).strftime("%Y-%m-%d %H:%M:%S %z")


def wait_until_free(read: Callable[[], Occupancy], sleep: Callable[[float], None], log: Callable[[str], None]) -> None:
    """Returns after a free window: ``SAMPLE_SECONDS`` at first, ``WAIT_SECONDS`` once somebody was seen."""
    read()  # opens the window
    window, polls = SAMPLE_SECONDS, 0
    while True:
        sleep(window)
        now = read()
        if now.free:
            if polls:
                log("FREE again")
            return
        if polls % 10 == 0:
            log(f"WAIT {now}")
        window, polls = WAIT_SECONDS, polls + 1


# ---------------------------------------------------------------- one item, in its own process


def _now() -> float:
    from scripts.explore import timing_cell

    return timing_cell._now()


def _versions(*packages: str) -> str:
    import torch

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    found = {"python": platform.python_version(), "cuda": str(torch.version.cuda), **{name: version(name) for name in packages}}
    return json.dumps({**found, "commit": commit})


def _peak_mb() -> float | None:
    import torch

    return torch.cuda.max_memory_allocated() / 2**20 if torch.cuda.is_available() else None


def _forget_peak() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


class CachedTabPFN:
    """One column's TabPFN estimator with ``fit_mode="fit_with_cache"``. The cache is built when the column is first asked, and
    building it evicts the column before, so the card holds one at a time (the module docstring). ``ledger`` gets the
    seconds spent building and the caches' bytes."""

    held: CachedTabPFN | None = None

    def __init__(self, estimator: Callable[[], Any], ledger: dict[str, float]) -> None:
        self._estimator, self._ledger = estimator, ledger
        self._data: tuple[Any, Any] | None = None
        self._fitted: Any = None
        self.built = False

    def fit(self, features: Any, target: Any) -> None:
        self._data = features, target

    def build(self) -> None:
        assert self._data is not None, "fit before predict"
        if CachedTabPFN.held is not None:
            CachedTabPFN.held._fitted = None
        CachedTabPFN.held = self
        started = _now()
        self._fitted = self._estimator()
        self._fitted.fit(*self._data)
        self._ledger["fit"] = self._ledger.get("fit", 0.0) + _now() - started
        self._ledger["bytes"] = self._ledger.get("bytes", 0.0) + (0.0 if self.built else cache_bytes(self._fitted))
        self.built = True

    def predict(self, features: Any) -> Any:
        if self._fitted is None:
            self.build()
        return self._fitted.predict(features)


def cache_bytes(estimator: Any) -> float:
    if not hasattr(estimator, "executor_"):  # a column with one value: the package keeps the value and builds nothing
        return 0.0
    return float(sum(tensor.nbytes for cache in estimator.executor_.kv_caches for entry in cache.kv.values()
                     for tensor in (entry.key, entry.value)))


def cached_factory(ledger: dict[str, float]) -> Callable[[Any, list[int]], CachedTabPFN]:
    import torch

    from src.training.tabpfn_baseline import tabpfn_v2_factory

    stock = tabpfn_v2_factory("cuda" if torch.cuda.is_available() else "cpu")
    return lambda kind, categorical: CachedTabPFN(
        lambda: stock(kind, categorical).set_params(fit_mode="fit_with_cache"), ledger)


def _fit(method: str, train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str], quick: bool,
         ledger: dict[str, float]) -> Any:
    from src.training import macode, missforest, remasker, tabpfn_baseline
    from src.training.imputation_baselines import GradientBoostingImputer

    imputer: Any
    if method == "tabpfn":
        return tabpfn_baseline.fit_tabpfn_imputers(train, numerical, categorical)[0]
    if method == "tabpfn35":
        return tabpfn_baseline.fit_tabpfn_imputers(train, numerical, categorical, "v3.5")[0]
    if method == "macode":
        return macode.fit_macode_imputers(train, numerical, categorical, epochs=1 if quick else macode.EPOCHS)[0]
    if method == "remasker":
        return remasker.fit_remasker_imputers(train, numerical, categorical, epochs=1 if quick else remasker.EPOCHS, remask="paper")[0]
    if method == "missforest":
        return missforest.fit_missforest_imputers(train, numerical, categorical)[0]
    if method == "hgb":
        imputer = GradientBoostingImputer(numerical, categorical)
    else:
        assert method == "tabpfn_cached", method
        imputer = tabpfn_baseline.TabPFNImputer(numerical, categorical, factory=cached_factory(ledger))
    imputer.fit(train)
    return imputer


def time_imputer(fit: Callable[[dict[str, float]], Any], test: pd.DataFrame) -> tuple[Row, pd.DataFrame]:
    """One fold of an in-process imputer: fit, then its test fold's gaps filled once."""
    gaps = test.isna().to_numpy()
    ledger: dict[str, float] = {}
    started = _now()
    imputer = fit(ledger)
    fitted = _now()
    filled = imputer.impute(test, gaps)
    done = _now()
    inside = ledger.get("fit", 0.0)  # cached TabPFN fits inside ``impute``, one column at a time
    for column in getattr(imputer, "_fitted", {}).values():
        if isinstance(column.estimator, CachedTabPFN) and not column.estimator.built:
            column.estimator.build()  # a column with no gap in this test fold: the default mode fits it too
    if CachedTabPFN.held is not None:
        CachedTabPFN.held._fitted = None
        CachedTabPFN.held = None
    if filled.isna().to_numpy()[gaps].any():
        raise ValueError("a gap was left unfilled")
    fit_seconds, impute_seconds = fitted - started + ledger.get("fit", 0.0), done - fitted - inside
    row = {"n_cells": int(gaps.sum()), "fit_seconds": fit_seconds, "impute_seconds": impute_seconds,
           "total_seconds": fit_seconds + impute_seconds}
    return row | ({"cache_mb": ledger["bytes"] / 2**20} if "bytes" in ledger else {}), filled


def _in_process(method: str, variant: str, folds: Sequence[int], quick: bool, emit: Emit, keep: Path | None = None) -> None:
    from scripts.experiments.external_imputer_run import Fold, visit

    seen: set[int] = set()

    def visitor(fold: Fold, cells: pd.DataFrame, naive: Mapping[str, float | str]) -> Mapping[str, float]:
        if fold.number in seen:  # the fold's second population brings the same frames
            return {}
        seen.add(fold.number)
        _forget_peak()
        row, filled = time_imputer(lambda ledger: _fit(method, fold.train, fold.numerical, fold.categorical, quick, ledger), fold.test)
        if keep is not None:
            keep.mkdir(parents=True, exist_ok=True)
            filled.where(fold.test.isna()).to_pickle(keep / f"{method}_{variant}_fold{fold.number}.pkl")
        emit({"fold": fold.number, **row, "peak_vram_mb": None if method in ON_CPU else _peak_mb()})
        return {}

    visit(variant, SEED, folds, visitor)


class _EnoughFolds(Exception):
    pass


def _b2(variant: str, folds: Sequence[int], quick: bool, emit: Emit) -> None:
    from scripts.explore import timing_cell as _timing_cell
    from src.training import decoding
    from src.training import runner as _runner

    runner: Any = _runner  # names of these two modules are replaced below
    timing_cell: Any = _timing_cell
    base, overrides = timing_cell.TRIDENT_ARMS["b2"]
    if json.loads(Path(f"configs/{base}.json").read_text()) | overrides != json.loads(Path("configs/b2.json").read_text()):
        raise RuntimeError("timing_cell's b2 is not configs/b2.json")
    filled: set[int] = set()
    saved = [(owner, name, getattr(owner, name)) for owner, name in (
        (runner, "train_pretrainer"), (runner, "train_and_evaluate_decoder"), (timing_cell, "TridentClock"))]
    pretrainer, decoder, clock = saved[0][2], saved[1][2], timing_cell.TridentClock()

    def until_enough(*args: Any, **kwargs: Any) -> Any:
        if len(filled) == len(folds):  # a run always has five folds, and its summary refuses one
            raise _EnoughFolds
        return pretrainer(*args, **kwargs)

    def with_fill(**kwargs: Any) -> Any:
        outcome = decoder(**kwargs)
        dataset, fold = kwargs["dataset"], kwargs["fold"]
        features = dataset.frame.drop(columns=[dataset.label_column])
        nothing = fold.train_indices[:0]
        started = _now()
        fills = decoding._fill_gaps(outcome.model, features, replace(fold, train_indices=nothing, validation_indices=nothing), kwargs["device"])
        impute_seconds, row = _now() - started, clock.folds[kwargs["fold_ordinal"]]
        fit_seconds = row["pretrain_seconds"] + row["decode_train_seconds"]
        # Here and not after the run, so that a capped item keeps its finished folds.
        emit({"fold": kwargs["fold_ordinal"], "n_cells": len(fills), "fit_seconds": fit_seconds, "impute_seconds": impute_seconds,
              "total_seconds": fit_seconds + impute_seconds, "peak_vram_mb": _peak_mb(),  # the item's so far, not the fold's
              # The run's passes over the test fold: the evaluation mask's and, where a complete table exists, the gaps'.
              "forward_seconds": row["predict_seconds"] / (2 if "induced_seconds" in row else 1)})
        filled.add(kwargs["fold_ordinal"])
        return outcome

    _forget_peak()
    try:
        runner.train_and_evaluate_decoder = with_fill  # inside timing_cell's own wrappers, after its last clock read
        runner.train_pretrainer = until_enough
        timing_cell.TridentClock = lambda: clock
        # train.main prints scores
        with open(os.devnull, "w") as quiet, redirect_stdout(quiet), suppress(_EnoughFolds):
            timing_cell._trident("b2", variant, SEED, {"EPOCHS_DECODE": 1} if quick else {})
    finally:
        for owner, name, stock in saved:
            setattr(owner, name, stock)


def _external(method: str, variant: str, folds: Sequence[int], threads: int, work: Path, emit: Emit) -> None:
    from scripts.experiments.external_imputer_run import _BLAS, export, fold_directory, read_result

    shutil.rmtree(work, ignore_errors=True)  # a killed item's answers: nobody knows who else was there
    export(work, variant, SEED, folds)
    project = EXTERNAL / method
    environment = {**os.environ, **dict.fromkeys(_BLAS, str(threads)), "CUDA_VISIBLE_DEVICES": "", "OMP_WAIT_POLICY": "PASSIVE",
                   "IMPUTER_THREADS": str(threads)}
    how = ["-I", "-c", GAIN_SPLIT] if method == "gain" else ["-I"]
    for fold in folds:
        directory = fold_directory(work, variant, SEED, fold).resolve()
        with (directory / "worker.log").open("w") as log:
            code = subprocess.run([str(project / ".venv/bin/python"), *how, str(project / "worker.py"), str(directory)],
                                  env=environment, cwd=directory, stdout=log, stderr=subprocess.STDOUT).returncode
        result = read_result(directory)
        if code or result["status"] != "ok":
            raise RuntimeError(f"{method} fold {fold}: exit {code}, {result.get('error')} ({directory}/worker.log)")
        row: Row = {"fold": fold, "n_cells": sum(1 for _ in (directory / "fills.csv").open()) - 1,
                    "total_seconds": result["seconds_impute"], "versions": json.dumps(result["versions"])}
        if method == "gain":
            split = json.loads((directory / "split.json").read_text())
            row |= {"fit_seconds": split["fit"], "impute_seconds": split["transform"], "total_seconds": sum(split.values())}
        emit(row)


def item(method: str, variant: str, rows: Path, threads: int, smoke: bool) -> None:
    """Appends one JSON line to ``rows`` as each fold ends; the parent adds what it watched and writes the CSV."""
    fixed: Row = {"device": "cpu", "note": TRANSDUCTIVE if method == "hyperimpute" else ""}

    def emit(row: Row) -> None:
        with rows.open("a") as stream:
            stream.write(json.dumps({**fixed, **row}) + "\n")

    folds = FOLDS
    if method in WORKERS:
        _external(method, variant, folds, threads, rows.parent / "work" / f"{method}_{variant}", emit)
        return
    import torch

    from src.training import missforest

    warnings.filterwarnings("ignore", category=UserWarning)
    missforest.THREADS = threads
    if method not in ON_CPU:
        if not smoke and not torch.cuda.is_available():
            raise RuntimeError(f"{method} is timed on the GPU and there is none")
        fixed["device"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    fixed["versions"] = _versions("torch", "numpy", "scikit-learn", *(["tabpfn"] if method.startswith("tabpfn") else []))
    keep = rows.parent / "fills" if method.startswith("tabpfn") else None  # ``render`` compares the two modes' fills
    warm = "diabetes_60nan" if method == "remasker" else "cmc_60nan"
    started = _now()
    if method == "b2":
        _b2(warm, (1,), True, lambda row: None)
    else:
        _in_process(method, warm, (1,), True, lambda row: None)
    fixed["warmup_seconds"] = _now() - started
    if method == "b2":
        _b2(variant, folds, smoke, emit)
    else:
        _in_process(method, variant, folds, smoke, emit, keep)


# ---------------------------------------------------------------- the runner


def assemble(method: str, variant: str, threads: int, smoke: bool, status: str, error: str, done: Sequence[Row],
             seen: Sequence[Occupancy], started_at: str) -> list[Row]:
    """The item's rows, one a fold: a fold that did not finish has the item's status and no time."""
    folds, finished = FOLDS, {row["fold"]: row for row in done}
    others = sorted({who for sample in seen if not sample.free for who in [*(sample.cards or []), *sample.busiest]})
    common = {"method": method, "variant": variant, "seed": SEED, "folds": "fold 1 only" if len(folds) == 1 else f"{len(folds)} folds",
              "threads": threads, "exclusive": str(bool(seen) and all(sample.free for sample in seen)).lower(),
              "other_cores_max": round(max((sample.cores for sample in seen), default=float("nan")), 2),
              "others": " / ".join(others)[:1000], "started_at": started_at, "smoke": str(smoke).lower()}
    return [{**common, **({"status": "ok", **finished[fold]} if fold in finished else {"fold": fold, "status": status, "error": error})}
            for fold in folds]


def watch(child: subprocess.Popen[bytes], read: Callable[[], Occupancy], cap: float,
          clock: Callable[[], float] = time.monotonic) -> tuple[str, list[Occupancy]]:
    """Samples the machine until the child ends, or kills its whole session at ``cap``."""
    started, seen = clock(), [read()]
    try:
        while True:
            left = cap - (clock() - started)
            if left <= 0:
                return "capped", [*seen, read()]
            try:
                code = child.wait(timeout=min(SAMPLE_SECONDS, left))
            except subprocess.TimeoutExpired:
                seen.append(read())
                continue
            return "ok" if code == 0 else "failed", [*seen, read()]
    finally:  # the cap, a signal to this runner: the workers are in the child's session
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()


def run(out: Path, methods: Sequence[str], variants: Sequence[str], threads: int, card: str, cap: float, smoke: bool) -> int:
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))  # so that ``watch`` stops the item
    (out / "logs").mkdir(parents=True, exist_ok=True)

    def log(text: str) -> None:
        line = f"{_stamp()} {text}"
        print(line, flush=True)
        with (out / "progress.log").open("a") as stream:
            stream.write(line + "\n")

    environment = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": "" if smoke else card, "TZ": "America/Sao_Paulo"}
    environment.setdefault("TRIDENT_DATASETS_ROOT", "/scratch/diogoneiss/trident-data")
    machine, bad = Machine(), 0
    for method, variant in items(methods, variants):
        stem, used = f"{method}_{variant}_s{SEED}", 1 if method in WORKERS else threads
        path, rows = out / f"{stem}.csv", out / f"{stem}.jsonl"
        if path.exists():
            log(f"SKIP {stem}: done")
            continue
        if not smoke:
            wait_until_free(machine.read, time.sleep, log)
        rows.unlink(missing_ok=True)
        log(f"START {stem}")
        machine.read()
        began, started_at = time.monotonic(), _stamp()
        output = out / "logs" / f"{stem}.log"
        with output.open("w") as stream:
            child = subprocess.Popen([sys.executable, "-B", __file__, "item", method, variant, str(rows), "--threads", str(used),
                                      *(["--smoke"] if smoke else [])],
                                     env=environment | dict.fromkeys(("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"), str(used)), stdin=subprocess.DEVNULL, stdout=stream,
                                     stderr=subprocess.STDOUT, start_new_session=True)
            status, seen = watch(child, machine.read, cap)
        error = {"ok": "", "capped": f"over {cap:g} s"}.get(status) if status != "failed" else (output.read_text().strip().splitlines() or ["no output"])[-1][:300]
        done = [json.loads(line) for line in rows.read_text().splitlines()] if rows.exists() else []
        if status == "ok" and len(done) != len(FOLDS):
            status, error = "failed", f"{len(done)} folds written"
        lines = assemble(method, variant, used, smoke, status, error or "", done, seen, started_at)
        partial = path.with_suffix(".partial")
        with partial.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, COLUMNS)
            writer.writeheader()
            writer.writerows(lines)
        partial.rename(path)
        rows.unlink(missing_ok=True)
        bad += status != "ok"
        log(f"{status.upper()} {stem}: {time.monotonic() - began:.0f} s, exclusive={lines[0]['exclusive']} {error or ''}".rstrip())
    return 1 if bad else 0


# ---------------------------------------------------------------- the report


def load(out: Path) -> pd.DataFrame:
    files = sorted(out.glob(f"*_s{SEED}.csv"))
    if not files:
        sys.exit(f"{out}: no item")
    return pd.concat([pd.read_csv(file, keep_default_na=True) for file in files], ignore_index=True)


def fill_differences(out: Path, variant: str) -> tuple[float, float] | None:
    """How far cached TabPFN's fills are from the default mode's on the same cells: the largest difference of a number (scaled
    units) and the share of categories that differ. No truth is read."""
    largest, unequal, categories, pairs = 0.0, 0, 0, 0
    for fold in FOLDS:
        files = [out / "fills" / f"{method}_{variant}_fold{fold}.pkl" for method in ("tabpfn", "tabpfn_cached")]
        if not all(file.exists() for file in files):
            continue
        pairs += 1
        default, cached = (pd.read_pickle(file) for file in files)
        for column in default.columns:
            if pd.api.types.is_numeric_dtype(default[column]):
                largest = max(largest, float((default[column] - cached[column]).abs().max()))
            else:
                asked = default[column].notna()  # only the filled cells were kept
                unequal, categories = unequal + int((default[column] != cached[column])[asked].sum()), categories + int(asked.sum())
    return (largest, unequal / categories if categories else float("nan")) if pairs else None


def render(out: Path) -> str:
    from scripts.explore.e236_timing import _r, _s
    from scripts.explore.report import markdown

    frame = load(out)
    if frame["smoke"].astype(str).str.lower().eq("true").any():
        sys.exit(f"{out}: smoke rows, no report")
    counts = {(str(m), str(v)): len(g) for (m, v), g in frame.groupby(["method", "variant"])}
    wanted = items(tuple(LABEL), VARIANTS)
    if absent := [f"{m} {v}" for m, v in wanted if counts.get((m, v)) != len(FOLDS)]:
        sys.exit("incomplete timing pass, no report:\n" + "\n".join(absent))
    ok = frame[frame["status"] == "ok"]
    med: dict[tuple[str, str], dict[str, float]] = {}
    for (m, v), group in ok.groupby(["method", "variant"]):
        middle = group[[*SECONDS, "warmup_seconds", "cache_mb"]].astype(float).median()
        med[str(m), str(v)] = {**{str(k): float(x) for k, x in middle.items()}, "peak_vram_mb": float(group["peak_vram_mb"].astype(float).max()),
                               "folds": len(group)}

    def value(m: str, v: str, column: str) -> float:
        return med.get((m, v), {}).get(column, float("nan"))

    def exclusive(m: str, v: str) -> str:
        rows = frame[(frame["method"] == m) & (frame["variant"] == v)]
        return str(rows["exclusive"].astype(str).str.lower().eq("true").all()).lower()

    def ratio(m: str, v: str, column: str) -> str:
        return "n/a" if pd.isna(value(m, v, column)) else _r(value(m, v, column), value("b2", v, column))

    per_item = [[LABEL[m], v, f"{int(med[m, v]['folds']) if (m, v) in med else 0} of {len(FOLDS)}",
                 *(_s(value(m, v, c)) for c in (*SECONDS, "warmup_seconds")), _s(value(m, v, "peak_vram_mb") / 1024), exclusive(m, v),
                 "transductive, no separate imputing step" if m == "hyperimpute" else ""]
                for v in VARIANTS for m in LABEL if (m, v) in wanted]
    rivals = [m for m in LABEL if m != "b2"]
    split = [m for m in rivals if m != "hyperimpute"]
    cached = []
    for v in VARIANTS:
        difference = fill_differences(out, v)
        cached.append([v, *(_s(value(m, v, c)) for c in ("fit_seconds", "impute_seconds", "total_seconds") for m in ("tabpfn", "tabpfn_cached")),
                       _s(value("tabpfn_cached", v, "cache_mb") / 1024),
                       *(("n/a", "n/a") if difference is None else (f"{difference[0]:.1e}", "n/a" if pd.isna(difference[1]) else f"{difference[1]:.2%}"))])
    broken = frame[frame["status"] != "ok"].groupby(["method", "variant"])
    failures = [[LABEL[str(m)], str(v), ", ".join(str(f) for f in g["fold"]), str(g["status"].iloc[0]), str(g["error"].iloc[0]).replace("|", "/")] for (m, v), g in broken]
    used = ok.drop_duplicates(["method", "device", "threads", "versions"])  # a pass resumed under another commit shows it
    settings = [[LABEL[str(r["method"])], str(r["device"]), str(r["threads"]), str(r["versions"])] for _, r in used.iterrows()]
    crowded = sum(exclusive(m, v) == "false" for m, v in wanted)
    out_text = [
        "# Extended timing (descriptive, no call)",
        "Computed with `.venv/bin/python -B scripts/explore/timing_extended.py render > docs/reports/timing-extended.md` from "
        f"`{out}`. Block 1's 12 tables and `gas-drift` at 60nan, and `mimic-wide_natural`, fold 1 only, "
        f"seed {SEED}, one item at a time, started between {frame['started_at'].min()} and {frame['started_at'].max()}. `exclusive` = at every "
        f"sample of the item, no other compute process on either card and at most {MAX_OTHER_CORES:g} core busy outside its own process "
        f"tree. {crowded} of {len(wanted)} items were not exclusive.",
        "The job is the same for every method: learn from the training rows, then fill the test fold's own gaps once. Each value is one "
        "measurement, in seconds, with no spread between folds. `fit_seconds`: B2's training to the kept checkpoint; TabPFN v2's fit, "
        "which stores its context, or, cached, also runs the pass over it; the other methods' training. `impute_seconds`: filling the "
        "gaps with what was fitted. `forward_seconds`: B2's forward pass alone, one pass where E236's `impute_seconds` summed two. `warmup_seconds`: a one-epoch run on a small "
        "table in the same process, before the first fold, in no other column. These seconds do not compare with E236's `impute_seconds`, which "
        "sums two passes over the test fold and leaves the encoding out for B2.",
        "HyperImpute is transductive: one call on training and test rows together, with no separate imputing step, so only its total is given, "
        "and new rows cost that total again. ReMasker takes numerical columns only: the four tables with categorical columns and "
        "`mimic-wide_natural` are not run. HyperImpute, GAIN, HGB and missForest run on the CPU. The methods "
        "of this project and the two external workers have the CPU threads given under Settings.",
        "## Per item",
        markdown(["method", "table", "folds", *SECONDS, "warmup_seconds", "peak_vram_gb", "exclusive", "note"], per_item),
        "## Cost of imputing one table from scratch (ratio of `total_seconds` to B2's)",
        markdown(["table", *(LABEL[m] for m in rivals)], [[v, *(ratio(m, v, "total_seconds") for m in rivals)] for v in VARIANTS]),
        "## Cost of filling new rows once fitted (ratio of `impute_seconds` to B2's)",
        markdown(["table", *(LABEL[m] for m in split)], [[v, *(ratio(m, v, "impute_seconds") for m in split)] for v in VARIANTS]),
        "## TabPFN v2: default mode against the cached one",
        markdown(["table", "fit", "fit, cached", "impute", "impute, cached", "total", "total, cached", "all caches, GB",
                  "largest difference of a number", "categories that differ"], cached),
        "The cached item holds one column's cache on the card at a time; the caches of all the columns together, which imputing again without "
        "refitting needs, are in the `all caches` column. The differences compare the two modes' fills of the same cells, numbers in scaled units.",
        "## Folds that did not finish",
        markdown(["method", "table", "folds", "status", "error"], failures) if failures else "None.",
        "## Settings",
        markdown(["method", "device", "CPU threads", "versions"], settings),
    ]
    return ("\n\n".join(out_text) + "\n").replace("—", "n/a")


def _names(known: Sequence[str]) -> Callable[[str], list[str]]:
    def parse(text: str) -> list[str]:
        names = text.split(",")
        if unknown := sorted(set(names) - set(known)):
            raise argparse.ArgumentTypeError(f"unknown: {unknown}")
        return names
    return parse


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("run")
    sub.add_argument("--out", type=Path, default=OUT)
    sub.add_argument("--methods", type=_names(tuple(LABEL)), default=list(LABEL))
    sub.add_argument("--variants", type=_names(VARIANTS), default=list(VARIANTS))
    sub.add_argument("--threads", type=int, default=4)
    sub.add_argument("--card", default="0")
    sub.add_argument("--cap", type=float, default=10_800)
    sub.add_argument("--smoke", action="store_true")
    sub = commands.add_parser("render")
    sub.add_argument("--out", type=Path, default=OUT)
    sub = commands.add_parser("item")  # what ``run`` starts
    sub.add_argument("method")
    sub.add_argument("variant")
    sub.add_argument("rows", type=Path)
    sub.add_argument("--threads", type=int, required=True)
    sub.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args.out.resolve(), args.methods, args.variants, args.threads, args.card, args.cap, args.smoke)
    if args.command == "item":
        item(args.method, args.variant, args.rows, args.threads, args.smoke)
    else:
        print(render(args.out), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""E210: TabPFN v2 against the imputation default on the wide development table ``gas-drift``
(docs/tickets/imputation-protocol/97-wide-table-tabpfn.md).

Two jobs, each pair (variant, seed) whole on one machine (ADR 0035):

- **TabPFN's pass** (``run``): ``tabpfn_run._scorer`` on the folds ``recompute_folds`` rebuilds, seeds 42 and 7 on
  gorgona8 (paired with E190's runs there), seed 13 on medusa1 (whose ``hostname`` is ``medusa``). Each finished fold
  is kept in ``<out>/<variant>_s<seed>.fold<k>.json``, so a killed lane loses one fold at most; the CSV, in
  ``tabpfn_run``'s format, is written only once all five folds exist. Every launch appends one entry to
  ``<out>/<variant>_s<seed>.env.json`` (host, GPU, torch and tabpfn versions, thread variables, commit, folds resumed
  and computed). Refuses a pair on the wrong machine, without CUDA (TabPFN would silently run on the CPU), or with
  OMP/MKL/OPENBLAS thread counts unset, or while another process holds the pair's ``.lock``. Each fold also
  scores the mean/mode fill (``baseline/mean_mode/rmse_num_z``), so the reader can check that the pass's cells are
  the run's.
- **Seed 13's default cells on medusa1** (``train`` and ``--todo``, ``c15_queue.sh``'s runner): E190's runner
  ``wide_table_run.py`` unchanged but for its experiment tag (``wide-table-tabpfn-2026-12-06``) and its seeds (13
  only). On a follower it refuses to train without ``MLFLOW_TRACKING_URI`` (the runs log to the leader).

Commands, from the checkout root (the ticket holds the full launch lines with their thread settings):

    .venv/bin/python -B scripts/experiments/wide_tabpfn_run.py run <out_dir> <lane>
    QUEUE_STATE=<state> QUEUE_RUNNER=scripts/experiments/wide_tabpfn_run.py QUEUE_THREADS=8 \\
        CUDA_VISIBLE_DEVICES=<card> bash scripts/experiments/c15_queue.sh <queue> 2
    uv run --python 3.11 python -B scripts/experiments/wide_tabpfn_run.py --units
    uv run --python 3.11 python -B scripts/experiments/wide_tabpfn_run.py --selftest

Nothing is written to the store by ``run``.
"""

from __future__ import annotations

import csv
import fcntl
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import warnings
from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError, version
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import torch

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.backfill_baseline_imputers import (  # noqa: E402
    FoldMetrics, FoldScorer, FoldScorerFactory, _score_with, recompute_folds)
from src.training.imputation_baselines import MeanModeImputer  # noqa: E402
from scripts.experiments import tabpfn_run  # noqa: E402

VARIANTS: tuple[str, ...] = tuple(f"gas-drift_{level}nan" for level in (20, 40, 60, 80))
SEEDS = (42, 7, 13)
MACHINE = {42: "gorgona8", 7: "gorgona8", 13: "medusa"}  # socket.gethostname(); medusa1 answers "medusa"
LANES = {"gorgona8": 1, "medusa": 2}  # one TabPFN lane on the 24 GB 3090 Ti; one per 5090 on medusa1
CELL_SEEDS = (13,)  # the only default cells E210 trains; seeds 42 and 7 are E190's runs
EXPERIMENT = "wide-table-tabpfn-2026-12-06"
THREADS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
RECORDED = (*THREADS, "CUDA_VISIBLE_DEVICES", "TABPFN_MODEL_CACHE_DIR", "TZ")


def pairs(host: str) -> list[tuple[str, int]]:
    """This machine's TabPFN pairs in cost order: every seed at 20nan first, 80nan last."""
    return [(variant, seed) for variant in VARIANTS for seed in SEEDS if MACHINE[seed] == host]


def lane_pairs(host: str, lane: int) -> list[tuple[str, int]]:
    return pairs(host)[lane - 1 :: LANES[host]]


def fold_path(out: Path, variant: str, seed: int, fold: int) -> Path:
    return out / f"{variant}_s{seed}.fold{fold}.json"


def _write(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text)
    partial.rename(path)


def _commit() -> str:
    found = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=False)
    return found.stdout.strip() or "unknown"


def _tabpfn_version() -> str:
    try:
        return version("tabpfn")
    except PackageNotFoundError:
        return "absent"


NAIVE = "baseline/mean_mode/rmse_num_z"


def with_naive(factory: FoldScorerFactory) -> FoldScorerFactory:
    """``factory``'s scorer plus the mean/mode fill's ``rmse_num_z`` on the same cells: the reader compares it with the
    run's, so the cells of this pass (not only a recompute on the reading machine) are checked to be the run's."""

    def build(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> FoldScorer:
        score = factory(train, numerical, categorical)
        naive_fill = MeanModeImputer(list(numerical), list(categorical))
        naive_fill.fit(train)

        def both(test: pd.DataFrame, cells: pd.DataFrame, naive: Mapping[str, float | str]) -> Mapping[str, float]:
            return {**score(test, cells, naive), NAIVE: _score_with([naive_fill], test, cells, naive)[NAIVE]}

        return both

    return build


def run_pair(out: Path, variant: str, seed: int, factory: FoldScorerFactory, need_cuda: bool = True) -> FoldMetrics:
    """One pair's five folds, resumed from its fold files; the CSV once all five exist. One process per pair at a
    time: a second launch (a relaunch while the first still runs) refuses on the pair's lock."""
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{variant}_s{seed}.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            sys.exit(f"{variant} s{seed}: another process holds the pair (two TabPFN passes would not fit the card)")
        return _run_pair(out, variant, seed, with_naive(factory), need_cuda)


def _run_pair(out: Path, variant: str, seed: int, factory: FoldScorerFactory, need_cuda: bool) -> FoldMetrics:
    path = out / f"{variant}_s{seed}.csv"
    if path.exists():
        print(f"SKIP {path.name}: done", flush=True)
        return {}
    host = socket.gethostname()
    if need_cuda and not torch.cuda.is_available():
        sys.exit(f"{variant} s{seed}: no CUDA device; TabPFN would run on the CPU")
    sidecar = out / f"{variant}_s{seed}.env.json"
    sessions = json.loads(sidecar.read_text()) if sidecar.exists() else []
    if any(entry["host"] != host for entry in sessions):
        sys.exit(f"{variant} s{seed}: began on {sessions[0]['host']}, not {host}; a pair stays on one machine")
    done: dict[int, dict[str, float]] = {
        fold: json.loads(fold_path(out, variant, seed, fold).read_text())
        for fold in range(1, tabpfn_run.FOLDS + 1)
        if fold_path(out, variant, seed, fold).exists()
    }
    computed: list[int] = []
    session = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "host": host,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "torch": torch.__version__,
        "tabpfn": _tabpfn_version(),
        "environment": {name: os.environ.get(name) for name in RECORDED},
        "commit": _commit(),
        "resumed_folds": sorted(done),
        "computed_folds": computed,
    }
    sessions.append(session)
    _write(sidecar, json.dumps(sessions, indent=1))

    def keep(fold: int, metrics: dict[str, float]) -> None:
        _write(fold_path(out, variant, seed, fold), json.dumps(metrics))
        computed.append(fold)
        _write(sidecar, json.dumps(sessions, indent=1))

    started = time.time()
    folds = recompute_folds(variant, seed, tabpfn_run.FOLDS, tabpfn_run.RATE, [], done=done, on_fold=keep, fold_scorer=factory)
    assert sorted(folds) == list(range(1, tabpfn_run.FOLDS + 1)), sorted(folds)
    # tabpfn_run's format: one row per fold, the union of keys as columns
    columns = sorted({key for metrics in folds.values() for key in metrics})
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["variant", "seed", "fold", *columns])
    for fold, metrics in sorted(folds.items()):
        writer.writerow([variant, seed, fold, *(metrics.get(column, "") for column in columns)])
    _write(path, buffer.getvalue())
    print(f"DONE {variant} s{seed} on {host}: {len(folds)} folds ({sorted(done)} resumed), {time.time() - started:.0f} s", flush=True)
    return folds


def run_lane(out: Path, lane: int) -> None:
    host = socket.gethostname()
    if host not in LANES or not 1 <= lane <= LANES[host]:
        sys.exit(f"{host}: no lane {lane}; lanes are {LANES}")
    unset = [name for name in THREADS if not os.environ.get(name)]
    if unset:
        sys.exit(f"set {unset} explicitly (BLAS threads change fits; E206, E207)")
    warnings.filterwarnings("ignore", category=UserWarning)
    for variant, seed in lane_pairs(host, lane):
        run_pair(out, variant, seed, tabpfn_run._scorer)
    print(f"LANE {lane} on {host} complete", flush=True)


def cells_runner() -> ModuleType:
    """E190's runner, rebound to E210's tag and seed 13 (its module constants are read at call time)."""
    if not os.environ.get("QUEUE_STATE"):
        sys.exit("set QUEUE_STATE (E210's state directory on medusa1)")
    if os.environ.get("WIDE_TABLE", "gas-drift") != "gas-drift":
        sys.exit("E210 is gas-drift only")
    role_file = ROOT / "sync" / "role.json"
    role = json.loads(role_file.read_text()).get("role") if role_file.exists() else None
    if role == "follower" and not os.environ.get("MLFLOW_TRACKING_URI"):
        sys.exit("this machine follows: set MLFLOW_TRACKING_URI to the leader (~/.bashrc does it from sync/role.json)")
    from scripts.experiments import wide_table_run as cells

    cells.EXPERIMENT = EXPERIMENT  # E210's own tag: its runs never join E190's
    setattr(cells, "SEEDS", CELL_SEEDS)  # rebinding, not an edit: E190's runner stays as E190 ran it
    return cells


def units() -> None:
    for host, lanes in LANES.items():
        for lane in range(1, lanes + 1):
            print(f"{host} TabPFN lane {lane}: " + ", ".join(f"{v} s{s}" for v, s in lane_pairs(host, lane)))
    print(f"{MACHINE[13]} default cells (c15_queue.sh, two queues): "
          + ", ".join(f"{v} s{s}" for s in CELL_SEEDS for v in VARIANTS))


def _fabricated_root(root: Path) -> str:
    """A small all-numerical table and its 20nan variant under an external datasets root."""
    base = "e210selftest"
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(80, 4)), columns=list("abcd"))
    frame["class"] = np.repeat(["x", "y"], 40)
    (root / base).mkdir(parents=True)
    frame.to_csv(root / base / f"{base}_00nan.csv", index=False)
    gaps = frame.copy()
    hide = rng.random((80, 4)) < 0.2
    gaps[list("abcd")] = gaps[list("abcd")].mask(hide)
    gaps.to_csv(root / base / f"{base}_20nan.csv", index=False)
    return f"{base}_20nan"


class _Killed(Exception):
    pass


def _refused(call: Callable[[], object], says: str) -> None:
    try:
        call()
    except SystemExit as stop:
        assert says in str(stop), stop
        return
    raise AssertionError(f"not refused: {says}")


def _selftest_lane_refusals(root: Path, variant: str, factory: FoldScorerFactory) -> None:
    """``run_lane`` and ``main``'s refusals, and one whole lane, with the host, CUDA, the scorer and the lane's pairs
    rebound to fakes (restored after), so no real fit can start."""
    module = sys.modules[__name__]
    saved = (socket.gethostname, torch.cuda.is_available, torch.cuda.get_device_name, tabpfn_run._scorer, lane_pairs,
             {name: os.environ.get(name) for name in THREADS})
    socket.gethostname = lambda: "gorgona8"
    setattr(tabpfn_run, "_scorer", factory)  # the fake scorer: no real fit can start
    setattr(module, "lane_pairs", lambda host, lane: [(variant, 4)])
    try:
        for name in THREADS:
            os.environ[name] = "1"
        setattr(torch.cuda, "is_available", lambda: False)
        _refused(lambda: run_lane(root / "lane", 1), "no CUDA")
        setattr(torch.cuda, "is_available", lambda: True)
        _refused(lambda: run_lane(root / "lane", 2), "no lane 2")
        _refused(lambda: main(["train", "K", "gas-drift_20nan", "42"]), "not trained on gorgona8")
        _refused(lambda: main(["train", "K", "gas-drift_20nan", "13"]), "not trained on gorgona8")
        os.environ.pop("MKL_NUM_THREADS")
        _refused(lambda: run_lane(root / "lane", 1), "MKL_NUM_THREADS")
        os.environ["MKL_NUM_THREADS"] = "1"
        setattr(torch.cuda, "get_device_name", lambda index: "fake GPU")
        with redirect_stdout(io.StringIO()) as printed:
            run_lane(root / "lane", 1)
        assert "LANE 1 on gorgona8 complete" in printed.getvalue() and (root / "lane" / f"{variant}_s4.csv").exists()
        assert json.loads((root / "lane" / f"{variant}_s4.env.json").read_text())[0]["device"] == "fake GPU"
    finally:
        socket.gethostname, cuda_available, device_name, tabpfn_run._scorer, lanes, threads = saved
        setattr(torch.cuda, "is_available", cuda_available)
        setattr(torch.cuda, "get_device_name", device_name)
        setattr(module, "lane_pairs", lanes)
        for name, value in threads.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def selftest() -> None:
    """The whole ``run_pair`` path on a fabricated table with a fake scorer: a lane killed after fold 2 resumes,
    computes folds 3 to 5 only, and writes the same CSV as an uninterrupted pass; a resume on another host is
    refused; the lanes and the cells runner's queue split are as the ticket lists them."""
    calls: list[int] = []
    kill_at: list[int | None] = [None]

    def factory(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> FoldScorer:
        calls.append(len(train))
        if kill_at[0] is not None and len(calls) == kill_at[0]:
            raise _Killed

        def score(test: pd.DataFrame, cells: pd.DataFrame, naive: Mapping[str, float | str]) -> Mapping[str, float]:
            return {"baseline/tabpfn/impute_score": float(len(cells)) / 100, "baseline/tabpfn/fit_seconds": 1.0}

        return score

    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        previous = os.environ.get("TRIDENT_DATASETS_ROOT")
        os.environ["TRIDENT_DATASETS_ROOT"] = str(root / "data")
        try:
            variant = _fabricated_root(root / "data")
            with redirect_stdout(io.StringIO()):
                whole = run_pair(root / "whole", variant, 1, factory, need_cuda=False)
                assert len(calls) == 5 and sorted(whole) == [1, 2, 3, 4, 5]
                calls.clear()
                kill_at[0] = 3
                try:
                    run_pair(root / "killed", variant, 1, factory, need_cuda=False)
                    raise AssertionError("the fake kill did not fire")
                except _Killed:
                    pass
                killed = root / "killed"
                assert sorted(p.name for p in killed.glob("*.fold*.json")) == [f"{variant}_s1.fold{k}.json" for k in (1, 2)]
                assert not (killed / f"{variant}_s1.csv").exists()
                calls.clear()
                kill_at[0] = None
                run_pair(killed, variant, 1, factory, need_cuda=False)
            assert len(calls) == 3, calls  # folds 3, 4, 5 only
            same = (killed / f"{variant}_s1.csv").read_text() == (root / "whole" / f"{variant}_s1.csv").read_text()
            assert same, "a resumed pair's CSV differs from an uninterrupted pass"
            frame = pd.read_csv(killed / f"{variant}_s1.csv")
            assert list(frame["fold"]) == [1, 2, 3, 4, 5] and "impute/induced/baseline/tabpfn/impute_score" in frame
            assert frame[[f"impute/{p}/{NAIVE}" for p in ("masked", "induced")]].notna().all().all(), list(frame)
            sessions = json.loads((killed / f"{variant}_s1.env.json").read_text())
            assert [s["resumed_folds"] for s in sessions] == [[], [1, 2]], sessions
            assert [s["computed_folds"] for s in sessions] == [[1, 2], [3, 4, 5]], sessions
            assert set(sessions[0]["environment"]) == set(RECORDED)
            with redirect_stdout(io.StringIO()):
                assert run_pair(killed, variant, 1, factory, need_cuda=False) == {}  # done: skipped
            # a resume elsewhere is refused
            moved = root / "moved"
            moved.mkdir()
            (moved / f"{variant}_s2.env.json").write_text(json.dumps([{"host": "elsewhere"}]))
            try:
                run_pair(moved, variant, 2, factory, need_cuda=False)
                raise AssertionError("a resume on another host was not refused")
            except SystemExit as stop:
                assert "one machine" in str(stop)
            # a second process on a pair already running is refused (flock conflicts across open() calls)
            with open(moved / f"{variant}_s3.lock", "w") as held:
                fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    run_pair(moved, variant, 3, factory, need_cuda=False)
                    raise AssertionError("a second process on a running pair was not refused")
                except SystemExit as stop:
                    assert "another process" in str(stop)
            _selftest_lane_refusals(root, variant, factory)
        finally:
            if previous is None:
                os.environ.pop("TRIDENT_DATASETS_ROOT", None)
            else:
                os.environ["TRIDENT_DATASETS_ROOT"] = previous

        assert lane_pairs("gorgona8", 1) == [(v, s) for v in VARIANTS for s in (42, 7)]
        assert lane_pairs("medusa", 1) == [("gas-drift_20nan", 13), ("gas-drift_60nan", 13)]
        assert lane_pairs("medusa", 2) == [("gas-drift_40nan", 13), ("gas-drift_80nan", 13)]
        assert sorted(pairs("gorgona8") + pairs("medusa")) == sorted((v, s) for v in VARIANTS for s in SEEDS)
        os.environ.setdefault("QUEUE_STATE", str(root / "state"))
        cells = cells_runner()
        assert cells.EXPERIMENT == EXPERIMENT and cells.SEEDS == (13,)
        listed = []
        for queue in (1, 2):
            with redirect_stdout(io.StringIO()) as printed:
                cells.todo(queue, 2)
            listed.append(printed.getvalue().split("\n")[:-1])
        assert listed == [["K gas-drift_20nan 13", "K gas-drift_60nan 13"], ["K gas-drift_40nan 13", "K gas-drift_80nan 13"]], listed
        with redirect_stdout(io.StringIO()):
            units()
    print("selftest passed")


def main(argv: list[str]) -> None:
    if argv == ["--selftest"]:
        selftest()
    elif argv == ["--units"]:
        units()
    elif argv[:1] == ["run"] and len(argv) == 3:
        run_lane(Path(argv[1]), int(argv[2]))
    elif argv[:2] == ["train", "K"] and len(argv) == 4:
        if socket.gethostname() != MACHINE[int(argv[3])] or int(argv[3]) not in CELL_SEEDS:
            sys.exit(f"seed {argv[3]}'s default cells are not trained on {socket.gethostname()} by E210")
        cells_runner().train(argv[2], int(argv[3]))
    elif argv[:1] == ["--todo"] and len(argv) == 3:
        cells_runner().todo(int(argv[1]), int(argv[2]))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

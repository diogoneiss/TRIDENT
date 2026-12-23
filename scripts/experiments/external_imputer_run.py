"""An imputer from its own project and environment, on a run's folds: the TRIDENT side of the file contract in
``/scratch/diogoneiss/trident-external-imputers/CONTRACT.md``. The two sides share files only.

    uv run --no-sync --python 3.11 python -B scripts/experiments/external_imputer_run.py export <work> <variant> <seed> [--folds 1,2]
    ... naive  <work | none> <out> <variant> <seed>
    ... run    <work> <project> <variant> <seed> [--folds 1,2] [--threads 1]
    ... score  <work> <out> <imputer> <variant> <seed> [--partial]

The five folds are ``recompute_folds``'s own, always under fold preprocessing ``fold``. ``export`` writes each fold's
training and test rows to ``<work>/<variant>_s<seed>_fold<k>/`` (no label, no validation rows, no truth, no list of
scored cells); a fold already exported is left as it is. ``run`` exports what is absent and calls the project's worker
on each fold directory (its output in ``worker.log``), stopped after ``--limit`` seconds (3600); a fold whose ``result.json`` is ok is skipped, a failed one gives
exit 1. Neither computes a score.

``naive`` writes ``<out>/<variant>_s<seed>.csv`` with the mean/mode columns only, for
``scripts/explore/offline_mean_mode_check.py`` to hold against the runs before any score is taken, and refuses a work
directory whose exported inputs are not, byte for byte, these folds. Give it an ``<out>`` of its own.

``score`` needs all five folds ok, and checks the inputs again; with ``--partial`` it drops the folds whose worker ran and
failed, and writes the ok folds' rows and fills only (nothing, exit 1, when none is ok). Use it once the item's run has
ended (a fold still running looks failed), and delete the item's CSV and fills to score again after a rerun. It writes
the E238 layout, ``<out>/<variant>_s<seed>.csv`` (one row per fold, ``impute/<population>/baseline/<imputer | mean_mode>/<metric>``), and the per-cell fills to
``<out>/fills/`` (``fold_fills_export.export_fills``). The imputer is scored on ``induced`` only: it saw the ``masked``
cells' values, so there the mean/mode stands alone. ``dist_score`` and ``sw_score`` are the E238 panel's functions; the
per-column mean/mode distances ``dist_score`` divides by come from ``score_baselines`` on the same cells, the rows a
run's ``per_column_imputation.csv`` is written from, so no B2 run is read. Run from the checkout root.
"""

from __future__ import annotations

import os

_BLAS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
if __name__ == "__main__":  # one BLAS thread, before numpy loads; an importing test is left alone
    for _variable in _BLAS:
        os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.backfill_baseline_imputers import FoldMetrics, FoldScorer, recompute_folds  # noqa: E402
from scripts.experiments.fold_fills_export import NAIVE, export_fills, fold_fills, read_population  # noqa: E402
from scripts.experiments.sliced_run import directions  # noqa: E402
from scripts.explore.e238_panel import Encoder, sw_distances  # noqa: E402
from scripts.explore.report import cells_dist_score  # noqa: E402
from src.embedder import as_category_strings  # noqa: E402
from src.training.imputation_baselines import MeanModeImputer, score_baselines  # noqa: E402
from src.training.imputation_metrics import _ratio  # noqa: E402

CONTRACT = 1
FOLDS = (1, 2, 3, 4, 5)
RATE = 0.2


@dataclass(frozen=True)
class Fold:
    number: int
    train: pd.DataFrame
    test: pd.DataFrame
    numerical: Sequence[str]
    categorical: Sequence[str]


# What to do with one fold's population: (fold, its scored cells, the mean/mode fills) -> metrics.
Visitor = Callable[[Fold, pd.DataFrame, Mapping[str, float | str]], Mapping[str, float]]


def visit(variant: str, seed: int, folds: Sequence[int], visitor: Visitor) -> FoldMetrics:
    """``recompute_folds`` with the visitor called on each wanted fold's populations, ``masked`` then ``induced``."""
    wanted = iter(sorted(folds))

    def factory(train: pd.DataFrame, numerical: Sequence[str], categorical: Sequence[str]) -> FoldScorer:
        number = next(wanted)
        return lambda test, cells, naive: visitor(Fold(number, train, test, numerical, categorical), cells, naive)

    return recompute_folds(variant, seed, len(FOLDS), RATE, [], done={k: {} for k in FOLDS if k not in folds},
                           fold_scorer=factory, fold_preprocessing="fold")


def fold_directory(work: Path, variant: str, seed: int, fold: int) -> Path:
    return work / f"{variant}_s{seed}_fold{fold}"


def table_bytes(frame: pd.DataFrame, categorical: Sequence[str]) -> bytes:
    """The contract's CSV: ``repr`` floats, ``c:<string>`` categories, a missing cell empty."""
    columns = []
    for name in frame.columns:
        if name in categorical:
            values = [f"c:{value}" for value in as_category_strings(frame[name])]
        else:
            values = [repr(float(value)) for value in frame[name].to_numpy(dtype=float)]
        columns.append([value if seen else "" for value, seen in zip(values, frame[name].notna())])
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(frame.columns)
    writer.writerows(zip(*columns))
    return stream.getvalue().encode()


def inputs(fold: Fold, variant: str, seed: int) -> dict[str, bytes]:
    """A fold directory's input files, ``meta.json`` last: its presence says the export is whole."""
    meta = {"contract": CONTRACT, "variant": variant, "seed": seed, "fold": fold.number, "columns": list(fold.test.columns),
            "numerical": list(fold.numerical), "categorical": list(fold.categorical),
            "n_train": len(fold.train), "n_test": len(fold.test)}
    return {"train.csv": table_bytes(fold.train, fold.categorical), "test.csv": table_bytes(fold.test, fold.categorical),
            "meta.json": (json.dumps(meta, indent=1) + "\n").encode()}


def check_inputs(directory: Path, fold: Fold, variant: str, seed: int) -> None:
    """What the black box was given is this fold: every cell, the row and column order, the scaling."""
    # shortcut: byte equality, so a fold exported on a CPU whose means differ in the last bit is refused; compare the
    # numbers at rel 1e-9 if folds are ever exported on one machine and scored on another.
    for name, content in inputs(fold, variant, seed).items():
        if (directory / name).read_bytes() != content:
            raise ValueError(f"{directory / name} is not fold {fold.number} of {variant} s{seed}")


def export(work: Path, variant: str, seed: int, folds: Sequence[int]) -> None:
    absent = [k for k in folds if not (fold_directory(work, variant, seed, k) / "meta.json").exists()]

    def write(fold: Fold, cells: pd.DataFrame, naive: Mapping[str, float | str]) -> Mapping[str, float]:
        directory = fold_directory(work, variant, seed, fold.number)
        if not (directory / "meta.json").exists():  # the fold's second population brings the same frames
            directory.mkdir(parents=True, exist_ok=True)
            for name, content in inputs(fold, variant, seed).items():
                partial = directory / f"{name}.partial"
                partial.write_bytes(content)
                partial.rename(directory / name)
            print(f"EXPORTED {directory}", flush=True)
        return {}

    if absent:
        visit(variant, seed, absent, write)


def read_result(directory: Path) -> dict[str, Any]:
    """The worker's ``result.json``; a failed one saying so when there is none."""
    path = directory / "result.json"
    if not path.exists():
        return {"status": "failed", "error": "no result.json"}
    result: dict[str, Any] = json.loads(path.read_text())
    return result


def run(work: Path, project: Path, variant: str, seed: int, folds: Sequence[int], threads: int, limit: float = 3600) -> int:
    export(work, variant, seed, folds)
    project = project.resolve()
    environment = {**os.environ, **dict.fromkeys(_BLAS, str(threads)), "CUDA_VISIBLE_DEVICES": "",
                   "OMP_WAIT_POLICY": "PASSIVE", "IMPUTER_THREADS": str(threads)}
    failed = 0
    for fold in folds:
        directory = fold_directory(work, variant, seed, fold).resolve()
        if read_result(directory)["status"] == "ok":
            print(f"SKIP {directory.name}: done", flush=True)
            continue
        (directory / "result.json").unlink(missing_ok=True)  # an earlier failure must not stand for this attempt
        with (directory / "worker.log").open("w") as log:  # cwd: what a library drops there stays out of the checkout
            try:
                code = subprocess.run([str(project / ".venv" / "bin" / "python"), "-I", str(project / "worker.py"), str(directory)],
                                      env=environment, cwd=directory, stdout=log, stderr=subprocess.STDOUT, timeout=limit).returncode
            except subprocess.TimeoutExpired:  # the worker was killed; an answer cut short must not stand
                code = -1
                (directory / "result.json").write_text(json.dumps({"status": "failed", "error": f"over {limit:g} s"}) + "\n")
        result = read_result(directory)
        if code == 0 and result["status"] == "ok":
            print(f"DONE {directory.name}: {result['seconds_impute']:.1f} s, {result['peak_rss_mb']:.0f} MB", flush=True)
        else:
            failed += 1
            print(f"FAILED {directory.name}: exit {code}, {result.get('error')} (worker.log)", flush=True)
    return 1 if failed else 0


def read_answer(path: Path, fold: Fold) -> dict[tuple[int, str], float | str]:
    """The worker's ``fills.csv``: every cell missing in the test fold, once each, a finite number or a category the
    training fold shows; anything else is refused."""
    with path.open(newline="") as stream:
        lines = list(csv.reader(stream))
    if lines[:1] != [["row", "column", "value"]]:
        raise ValueError(f"{path}: header {lines[:1]}")
    known = {name: set(as_category_strings(fold.train[name].dropna())) for name in fold.categorical}
    fills: dict[tuple[int, str], float | str] = {}
    for row, name, value in lines[1:]:
        cell = (int(row), name)
        if cell in fills:
            raise ValueError(f"{path}: cell {cell} twice")
        if name in known:
            if not value.startswith("c:") or value[2:] not in known[name]:
                raise ValueError(f"{path}: cell {cell}: {value!r} is not a category of the training fold")
            fills[cell] = value[2:]
        else:
            fills[cell] = float(value)
            if not np.isfinite(float(value)):
                raise ValueError(f"{path}: cell {cell}: {value!r} is not finite")
    gaps = {(int(row), str(fold.test.columns[at])) for row, at in np.argwhere(fold.test.isna().to_numpy())}
    if set(fills) != gaps:
        raise ValueError(f"{path}: {len(gaps - set(fills))} missing cells not filled, {len(set(fills) - gaps)} extra")
    return fills


class ExternalImputer:
    """The returned fills as a ``BaselineImputer``. It answers for the test fold's real gaps alone."""

    def __init__(self, name: str, fills: Mapping[tuple[int, str], float | str], categorical: Sequence[str]) -> None:
        self.name, self._fills, self._categorical = name, fills, categorical

    def fit(self, frame: pd.DataFrame) -> None:
        """Already fitted, in its own process."""

    def impute(self, frame: pd.DataFrame, hidden: NDArray[np.bool_]) -> pd.DataFrame:
        if (hidden & frame.notna().to_numpy()).any():
            raise ValueError(f"{self.name} was given the value of a scored cell; only the real gaps can be scored")
        filled = {name: as_category_strings(frame[name]).astype(object) if name in self._categorical
                  else frame[name].to_numpy(dtype=float, copy=True) for name in frame.columns}
        for (row, name), value in self._fills.items():
            filled[name][row] = value
        return pd.DataFrame(filled, index=frame.index)


def panel_scores(fold: Fold, seed: int, cells: pd.DataFrame, naive: Mapping[str, float | str], values: NDArray[np.object_],
                 per_column: pd.DataFrame) -> dict[str, float]:
    """``dist_score`` and ``sw_score`` of the fills as ``e238_panel.item_unit`` computes them."""
    dist = cells_dist_score(cells[["column", "kind", "actual"]].assign(imputed=values), per_column.assign(fold=fold.number), fold.number)
    if dist is None:
        raise ValueError(f"fold {fold.number}: a scored column has no mean/mode distance")
    encoder = Encoder(fold.train, fold.test, fold.numerical, cells)
    versions = {"fills": encoder.encode(values), NAIVE: encoder.encode(cells["column"].map(naive).to_numpy(dtype=object))}
    sw = sw_distances(versions, encoder.encode(cells["actual"].to_numpy(dtype=object)), directions(seed, fold.number, encoder.width))
    return {"dist_score": dist, "sw_score": _ratio(sw["fills"], sw[NAIVE])}


def write_csv(path: Path, variant: str, seed: int, folds: FoldMetrics) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({key for metrics in folds.values() for key in metrics})
    partial = path.with_suffix(".partial")
    with partial.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "seed", "fold", *columns])
        for fold, metrics in sorted(folds.items()):
            writer.writerow([variant, seed, fold, *(metrics.get(column, "") for column in columns)])
    partial.rename(path)
    print(f"DONE {path}", flush=True)


def _mean_mode(fold: Fold) -> MeanModeImputer:
    imputer = MeanModeImputer(fold.numerical, fold.categorical)
    imputer.fit(fold.train)
    return imputer


def naive_csv(work: Path | None, out: Path, variant: str, seed: int) -> None:
    path = out / f"{variant}_s{seed}.csv"
    if path.exists():
        sys.exit(f"{path} exists; give naive an output directory of its own")
    if work is not None and not any(fold_directory(work, variant, seed, k).is_dir() for k in FOLDS):
        sys.exit(f"{work} has no exported fold of {variant} s{seed}; 'none' scores the mean/mode without checking one")
    checked: set[int] = set()

    def score_naive(fold: Fold, cells: pd.DataFrame, naive: Mapping[str, float | str]) -> Mapping[str, float]:
        if work is not None and fold.number not in checked:
            directory = fold_directory(work, variant, seed, fold.number)
            if directory.is_dir():
                check_inputs(directory, fold, variant, seed)
                checked.add(fold.number)
        return score_baselines([_mean_mode(fold)], fold.test, cells, naive).metrics

    folds = visit(variant, seed, FOLDS, score_naive)
    print(f"{variant} s{seed}: exported inputs identical to the rebuilt folds {sorted(checked)}", flush=True)
    write_csv(path, variant, seed, folds)


def score(work: Path, out: Path, name: str, variant: str, seed: int, partial: bool = False) -> None:
    path = out / f"{variant}_s{seed}.csv"
    if path.exists():
        if f"impute/induced/baseline/{name}/impute_score" not in pd.read_csv(path, nrows=0).columns:
            sys.exit(f"{path} exists without {name}'s scores")
        print(f"SKIP {path.name}: done", flush=True)
        return
    if name == NAIVE or read_population(variant) != "induced":
        sys.exit(f"cannot score {name} on {variant}: the name is taken or the variant has no complete sibling")
    results = {k: read_result(fold_directory(work, variant, seed, k)) for k in FOLDS}
    if partial:  # a fold with no worker.log never ran: it is missing, not failed, and is refused below
        failed = [k for k, result in results.items()
                  if result["status"] != "ok" and (fold_directory(work, variant, seed, k) / "worker.log").exists()]
        results = {k: result for k, result in results.items() if k not in failed}
        if not results:
            sys.exit(f"{variant} s{seed}: no ok fold to score")
        print(f"{variant} s{seed}: failed folds {failed} left out", flush=True)
    if bad := [k for k, result in results.items()
               if result["status"] != "ok" or result["imputer"] != name or result.get("contract") != CONTRACT]:
        sys.exit(f"{variant} s{seed}: folds {bad} have no ok result of {name} under contract {CONTRACT}")
    fills = out / "fills"
    fills.mkdir(parents=True, exist_ok=True)

    def score_fold(fold: Fold, cells: pd.DataFrame, naive: Mapping[str, float | str]) -> Mapping[str, float]:
        if cells.empty or (cells["population"] != "induced").any():  # the imputer saw the masked cells
            return score_baselines([_mean_mode(fold)], fold.test, cells, naive).metrics
        directory = fold_directory(work, variant, seed, fold.number)
        check_inputs(directory, fold, variant, seed)
        imputer = ExternalImputer(name, read_answer(directory / "fills.csv", fold), fold.categorical)
        scored = score_baselines([_mean_mode(fold), imputer], fold.test, cells, naive)
        export_fills(fills / f"{variant}_s{seed}_fold{fold.number}.csv", fold.number, [imputer], fold.test, cells, naive, scored.metrics)
        values = fold_fills([imputer], fold.test, cells)[name].to_numpy(dtype=object)
        result = results[fold.number]
        extras = {**panel_scores(fold, seed, cells, naive, values, scored.per_column), "fold_preprocessing_fold": 1.0,
                  "transductive": float(result["transductive"]), "impute_seconds": float(result["seconds_impute"]),
                  "peak_rss_mb": float(result["peak_rss_mb"])}
        return {**scored.metrics, **{f"baseline/{name}/{key}": value for key, value in extras.items()}}

    folds = {k: metrics for k, metrics in visit(variant, seed, list(results), score_fold).items() if k in results}
    if bad := [k for k, metrics in folds.items() if f"impute/induced/baseline/{name}/impute_score" not in metrics]:
        sys.exit(f"{variant} s{seed}: folds {bad} have no induced cell to score")
    write_csv(path, variant, seed, folds)


def _folds(text: str) -> list[int]:
    folds = sorted({int(part) for part in text.split(",")})
    if not set(folds) <= set(FOLDS):
        raise argparse.ArgumentTypeError(f"folds are {FOLDS}")
    return folds


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    positional = {"export": ("work",), "run": ("work", "project"), "score": ("work", "out", "imputer"), "naive": ("work", "out")}
    for command, names in positional.items():
        sub = commands.add_parser(command)
        for name in names:
            sub.add_argument(name, type=str if name == "imputer" else Path)
        sub.add_argument("variant")
        sub.add_argument("seed", type=int)
        if command in ("export", "run"):
            sub.add_argument("--folds", type=_folds, default=list(FOLDS))
        if command == "score":
            sub.add_argument("--partial", action="store_true", help="leave failed folds out instead of refusing the item")
        if command == "run":
            sub.add_argument("--threads", type=int, default=1)
            sub.add_argument("--limit", type=float, default=3600)
    args = parser.parse_args(argv)
    if args.command == "export":
        export(args.work, args.variant, args.seed, args.folds)
    elif args.command == "run":
        return run(args.work, args.project, args.variant, args.seed, args.folds, args.threads, args.limit)
    elif args.command == "score":
        score(args.work, args.out, args.imputer, args.variant, args.seed, args.partial)
    else:
        naive_csv(None if str(args.work) == "none" else args.work, args.out, args.variant, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

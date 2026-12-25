"""Between TabPFN v3.5's mean and one draw of it: fills made from E271's stored ones, and the same post-processing on B2. Exploration only.

    uv run --python 3.11 python -B scripts/explore/mean_to_draw.py cells [<variant> ...]       # fills and scores; prints seconds, never a score
    uv run --python 3.11 python -B scripts/explore/mean_to_draw.py downstream [<variant> ...]  # E268's classifiers, once every variant has its cells
    uv run --python 3.11 python -B scripts/explore/mean_to_draw.py read [--draft] [<FAILED variant>_s11 ...] > report.md
    uv run --python 3.11 python -B scripts/explore/mean_to_draw.py selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set. CPU only, ``MEAN_TO_DRAW_PROCESSES`` (4) workers of one BLAS thread. The 18
exploration variants, seed 11. Output: ``MEAN_TO_DRAW_OUT``.

- ``mean``, ``draw``: E271's ``e8_alone_mean`` and ``e8_alone_draw_1`` to ``_3``. ``mix25``, ``mix50``, ``mix75``: a number is
  (1 - w) mean + w draw; a class is the drawn one with probability w, else the most probable (one uniform a cell for the three weights).
  An arm with a draw is scored once per draw and its scores averaged, never its fills.
- ``qmap``: a column's fills in the fold, mapped by rank to the quantiles of the training rows' observed values. Equal fills keep the
  order of the cells (test row), so a table sorted by a column hands ties that order: break them at random before a confirmation. It needs the fold's other fills, not one row alone. ``qhalf``: the average of the fill and its map. Classes stay.
- ``blind``: an observed training value of the column at random. ``shuffled``: the truth permuted in its column (E182). Both know nothing of the row.
- ``b2``, ``b2_qmap``, ``b2_qhalf``: the same from B2's fills (``f1-b2``).

``fills_of`` is given no truth. ``mean`` and each draw must give back E271's five scores, and B2 its run's ``impute_score``
and MAE (relative 1e-6), or the variant stops.
The best mix keeps most of both ends: over the variants where the draw is worse on ``impute_score`` and better on ``sw_score``, the largest
median of min(share of the draw's ``sw_score`` gain, share of its ``impute_score`` cost avoided). It is picked before any classifier runs.
``read`` exits 3 while an item is open, or FAILED and not named. It refuses uncommitted changes in scripts, src or the tickets; ``--draft``
reads anyway and says so in the report.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.explore import e268_downstream as e268  # noqa: E402, I001  # first: it sets one BLAS thread before numpy loads

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from scripts.experiments.fold_fills_export import KEYS, NAIVE, read_fills  # noqa: E402
from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.explore import e238_downstream as d, e238_panel as panel  # noqa: E402
from scripts.explore.e236_read import Arm, compare, last_status, level_of  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.e271_read import SCORES  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown  # noqa: E402
from src.embedder import as_category_strings  # noqa: E402
from src.training.data import build_folds, fold_scaled  # noqa: E402
from src.training.distribution_metrics import ObjectArray, fold_distribution_scores  # noqa: E402
from src.training.imputation_metrics import NUMERICAL, mean_mode_baselines, score_cells  # noqa: E402

ROOT = DEFAULT_ROOT
OUT = Path(os.environ.get("MEAN_TO_DRAW_OUT", ROOT / "mean-to-draw"))
PROCESSES = int(os.environ.get("MEAN_TO_DRAW_PROCESSES", "4"))
SEED = 11
E271, B2_RUNS = ("e271-routes", "e271-routes-slurm"), "f1-b2"
TYPES = {"kc2": "numerical", "spambase": "numerical", "electricity": "numerical", "credit-g": "mixed", "kr-vs-kp": "categorical", "mimic-sofa": "clinical"}
VARIANTS: tuple[str, ...] = (*(f"{table}_{rate}" for table in ("kc2", "credit-g", "kr-vs-kp", "spambase", "electricity") for rate in ("20nan", "60nan", "80nan")),
                             "kc2_probit_60nan", "spambase_probit_60nan", "mimic-sofa_natural")
# E268's join needs a complete sibling; shortcut: electricity left out, its forests alone take 40 min a unit, add it with more cores or time
DOWNSTREAM: tuple[str, ...] = tuple(v for v in VARIANTS if level_of(v) != "natural" and table_of(v) != "electricity")
WEIGHTS = {"mix25": 0.25, "mix50": 0.5, "mix75": 0.75}
DRAWS = (1, 2, 3)
STORED = {"mean": "e8_alone_mean", **{f"draw_{k}": f"e8_alone_draw_{k}" for k in DRAWS}}
OURS = ("mean", "mix25", "mix50", "mix75", "draw", "qhalf", "qmap")
B2 = ("b2", "b2_qhalf", "b2_qmap")
CONTROLS = ("blind", "shuffled")
MAPPED = ("qhalf", "qmap", "b2_qhalf", "b2_qmap")  # on a table without numbers these are their source, by construction
Shares = dict[str, list[tuple[float, float]]]  # arm -> per variant (share of the gain, share of the cost)


def quantile_map(values: NDArray[np.float64], columns: ObjectArray, train: pd.DataFrame) -> NDArray[np.float64]:
    out = values.copy()
    for column in np.unique(columns):
        here, seen = np.flatnonzero(columns == column), train[column].dropna().to_numpy(dtype=float)
        if len(seen):
            rank = np.argsort(np.argsort(values[here], kind="stable"), kind="stable")
            out[here] = np.quantile(seen, (rank + 0.5) / len(here))
    return out


def fills_of(cells: pd.DataFrame, stored: Mapping[str, ObjectArray], train: pd.DataFrame, fold: int) -> dict[str, ObjectArray]:
    """Every arm but the shuffled truth, in the order of ``cells`` (``column`` and ``kind`` only: the truth is not here to be used)."""
    number, columns = (cells["kind"] == NUMERICAL).to_numpy(), cells["column"].to_numpy(dtype=object)
    out = dict(stored)
    for k in DRAWS:
        chance, draw = np.random.default_rng([SEED, fold, 2, k]).random(len(cells)), stored[f"draw_{k}"]
        for name, w in WEIGHTS.items():
            mixed = np.where(chance < w, draw, stored["mean"])
            mixed[number] = (1 - w) * stored["mean"][number].astype(float) + w * draw[number].astype(float)
            out[f"{name}_{k}"] = mixed
    for source, stem in (("mean", ""), ("b2", "b2_")):
        fill = stored[source][number].astype(float)
        mapped = quantile_map(fill, columns[number], train)
        for name, moved in (("qmap", mapped), ("qhalf", (fill + mapped) / 2)):
            out[stem + name] = stored[source].copy()
            out[stem + name][number] = moved
    order, blind = np.random.default_rng([SEED, fold, 3]), stored["mean"].copy()
    for column in dict.fromkeys(columns):
        here, seen = np.flatnonzero(columns == column), train[column].dropna()
        if len(seen):
            blind[here] = order.choice(seen.to_numpy(dtype=float) if number[here[0]] else as_category_strings(seen).astype(object), len(here))
    return out | {"blind": blind}


def scores_of(fills: Mapping[str, ObjectArray], cells: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame, numerical: Sequence[str],
              fold: int) -> dict[str, float]:
    """``<arm>/<score>`` of the five scores E271 recorded, by the code that recorded them."""
    naive = mean_mode_baselines(train, numerical, [c for c in train.columns if c not in numerical])
    out = fold_distribution_scores(fills, cells, train, test, numerical, naive, SEED, fold)
    for name, values in fills.items():
        got = score_cells(cells[KEYS].assign(imputed=values), naive).metrics
        out |= {f"{name}/{score}": got[score] for score in SCORES if score in got}
    return out


def same(found: Mapping[str, float], recorded: Mapping[str, float], what: str) -> int:
    """How many recorded scores came back; a score away from its record stops the variant, and is not printed."""
    known = {key: value for key, value in recorded.items() if np.isfinite(value)}
    off = [key for key, value in known.items() if panel.gate(found.get(key, float("nan")), value)[0] != "ok"]
    if off or not known:
        raise ValueError(f"{what}: {len(off)} of {len(known)} recorded scores do not come back: {off[:4]}")
    return len(known)


def sources(variant: str) -> tuple[Path, Path]:
    """E271's CSV of the variant and B2's run."""
    found = [path for home in E271 if (path := ROOT / home / f"{variant}_s{SEED}.csv").exists()]
    run = finished_runs(ROOT, B2_RUNS).get((variant, SEED))
    if len(found) != 1 or run is None:
        raise FileNotFoundError(f"{variant}: {len(found)} E271 CSVs, B2's run {run}")
    return found[0], run


def cells_unit(variant: str) -> str:
    started, (record, run), pop, name = time.time(), sources(variant), panel.population(variant), f"{variant}_s{SEED}"
    whole, logged = panel.load(variant), pd.read_csv(run / "metrics" / "raw_fold_metrics.csv").set_index("fold")
    recorded = pd.read_csv(record).set_index("fold")
    numerical, categorical = list(whole.numerical_columns), list(whole.categorical_columns)
    home, rows, checked, count = OUT / "cells", [], 0, 0
    (home / "fills").mkdir(parents=True, exist_ok=True)
    for k, split in enumerate(build_folds(whole.frame, whole.label_column, 5, SEED), start=1):
        features = fold_scaled(whole, split).frame.drop(columns=[whole.label_column])
        train, test = (features.iloc[np.asarray(rows_of)].reset_index(drop=True) for rows_of in (split.train_indices, split.test_indices))
        cells = panel.read_ledger(run, k, pop)
        if cells.empty or (why := panel.rebuild_problem(test, cells, pop, numerical)):
            raise ValueError(f"fold {k}: {'no cells' if cells.empty else why}")
        table = read_fills(record.parent / "fills" / f"{name}_fold{k}.csv")
        stored: dict[str, ObjectArray] = {"b2": cells["imputed"].to_numpy(dtype=object)}
        for arm, column in STORED.items():
            values, why = panel.aligned(cells, table, column)
            if values is None:
                raise ValueError(f"fold {k}, {column}: {why}")
            stored[arm] = values
        cells = cells[[*KEYS, "population"]]
        fills = fills_of(cells[["column", "kind"]], stored, train, k)
        position = np.asarray(test.columns.get_indexer(pd.Index(cells["column"])), dtype=np.int64)
        found = scores_of({**fills, "shuffled": panel.shuffled_truth(cells, position, SEED, k)}, cells, train, test, numerical, k)
        for arm, column in STORED.items():
            stem = f"impute/{pop}/baseline/{column}"
            wanted = {f"{arm}/{score}": float(recorded.loc[k].get(f"{stem}/{score}", np.nan)) for score in SCORES}
            checked += same(found, wanted, f"fold {k}, {column}")
        checked += same(found, {f"b2/{score}": float(logged.loc[k].get(f"impute/{pop}/{score}", np.nan)) for score in ("impute_score", "mae_num_z")}, f"fold {k}, B2")
        cells[KEYS].assign(fold=k, **fills)[["fold", *KEYS, *fills]].to_csv(home / "fills" / f"{name}_fold{k}.csv", index=False)
        rows.append({"variant": variant, "seed": SEED, "fold": k, **{f"impute/{pop}/baseline/{key}": value for key, value in found.items()}})
        count += len(cells)
    partial = home / f"{name}.partial"
    pd.DataFrame(rows).to_csv(partial, index=False)
    partial.rename(home / f"{name}.csv")
    return f"{count} cells, {checked} recorded scores came back, {len(categorical)} of {len(whole.frame.columns) - 1} columns are classes, {time.time() - started:.0f} s"


def averaged(name: str) -> str:
    return re.sub(r"_[123]$", "", name)


def arms(names: Sequence[str]) -> Arm:
    """variant -> its folds, ``<arm>/<score>``, the draws' scores averaged."""
    out: Arm = {}
    for name in names:
        table = pd.read_csv(OUT / "cells" / f"{name}.csv")
        columns = {column: averaged(parts[3]) + "/" + parts[4] for column in table.columns if len(parts := column.split("/")) == 5}
        scores = pd.DataFrame({key: table[[c for c in columns if columns[c] == key]].mean(axis=1, skipna=False) for key in dict.fromkeys(columns.values())})
        out[str(table["variant"].iloc[0])] = pd.concat([table[["seed", "fold"]], scores], axis=1)
    return out


def shares(arm: Arm) -> Shares:
    """Per variant where the draw is worse in the cells and better in distribution: how much of each an arm takes from it."""
    out: Shares = {name: [] for name in OURS}
    for variant, table in arm.items():
        mean = table.drop(columns=["seed", "fold"]).mean()
        cost, gain = mean["draw/impute_score"] - mean["mean/impute_score"], mean["mean/sw_score"] - mean["draw/sw_score"]
        if cost > 0 and gain > 0:
            for name in (n for n in OURS if n not in MAPPED or TYPES.get(table_of(variant)) != "categorical"):
                out[name].append(((mean["mean/sw_score"] - mean[f"{name}/sw_score"]) / gain, (mean[f"{name}/impute_score"] - mean["mean/impute_score"]) / cost))
    return out


def kept(pairs: Sequence[tuple[float, float]]) -> float:
    return float(np.median([min(gain, 1 - cost) for gain, cost in pairs]))


def best_mix(arm: Arm) -> str:
    found = shares(arm)
    if not found["draw"]:
        raise ValueError("no variant has a draw worse in the cells and better in distribution")
    return max(WEIGHTS, key=lambda name: kept(found[name]))


def downstream_unit(variant: str) -> str:
    """E268's own procedure on our fills: training and test rows filled, a training row by the fold in which it was a test row."""
    started, name = time.time(), f"{variant}_s{SEED}"
    best, record = best_mix(arms([f"{v}_s{SEED}" for v in VARIANTS])), OUT / "cells" / f"{name}.csv"
    methods = ("mean", "qhalf", "qmap", *(f"{stem}_{k}" for stem in (best, "draw") for k in DRAWS))
    files = {method: (OUT / "cells" / "fills", record) for method in methods}
    with patch.multiple(e268, sources=lambda *_: (sources(variant)[1], files, {}), OWN_SEED=None), contextlib.redirect_stdout(io.StringIO()):
        frame, _ = e268.run_unit(variant, SEED)
    partial = OUT / "downstream" / f"{name}.partial"
    frame.to_csv(partial, index=False)
    partial.rename(partial.with_suffix(".csv"))
    return f"{len(frame)} readings, {best}, {time.time() - started:.0f} s"


def run(stage: str, variants: Sequence[str], processes: int) -> int:
    """The units still without a CSV, each one's end in the stage's ``progress.log``."""
    work: dict[str, Callable[[str], str]] = {"cells": cells_unit, "downstream": downstream_unit}
    home, bad = OUT / stage, 0
    home.mkdir(parents=True, exist_ok=True)

    def log(word: str, variant: str, text: str) -> None:
        line = f"{datetime.now(ZoneInfo('America/Sao_Paulo')):%Y-%m-%d %H:%M:%S %z} {word} {variant}_s{SEED} {text}"
        print(line, flush=True)
        with (home / "progress.log").open("a") as stream:
            stream.write(line + "\n")

    with ProcessPoolExecutor(processes) as pool:
        waiting = {pool.submit(work[stage], v): v for v in variants if not (home / f"{v}_s{SEED}.csv").exists()}
        for future in as_completed(waiting):
            try:
                log("done", waiting[future], future.result())
            except Exception as error:  # one unit's failure is recorded and the others go on
                bad += 1
                log("FAILED", waiting[future], f"{type(error).__name__}: {error}")
    return 1 if bad else 0


def whole_items(stage: str, variants: Sequence[str]) -> tuple[list[str], list[str], list[str]]:
    """Items with a CSV, FAILED and open."""
    names, last = [f"{v}_s{SEED}" for v in variants], last_status(OUT, stage)
    lost = [name for name in names if not (OUT / stage / f"{name}.csv").exists()]
    failed = [name for name in lost if last.get(name) == "FAILED"]
    return [name for name in names if name not in lost], failed, [name for name in lost if name not in failed]


def gaps(arm: Arm, names: Sequence[str], reference: str) -> str:
    rows = []
    for name in names:
        row = [f"`{name}`"]
        for score in SCORES:
            some = {v: t for v, t in arm.items() if name not in MAPPED or TYPES[table_of(v)] != "categorical"}
            pairs = list(compare(some, name, some, reference, score).values())
            calls = [pair.call for pair in pairs]
            row.append(f"{np.median([pair.gap for pair in pairs]):+.1%} ({calls.count('better')} / {calls.count('none')} / {calls.count('worse')})" if pairs else "none")
        rows.append(row)
    return markdown([f"against `{reference}`", *SCORES.values()], rows)


def front(points: Mapping[str, tuple[float, float]]) -> set[str]:
    """The arms no other beats on both scores (as good on one and better on the other also beats); lower is better."""
    return {a for a, (x, y) in points.items() if not any(p <= x and q <= y and (p, q) != (x, y) for p, q in points.values())}


def pareto(arm: Arm, groups: Mapping[str, Sequence[str]]) -> str:
    """``impute_score`` / ``sw_score``, medians over the group's variants; bold on the front of these medians, the shuffled truth outside it."""
    names, cells = (*OURS, *B2, *CONTROLS), {}
    for group, variants in groups.items():
        means = pd.DataFrame({v: arm[v].drop(columns=["seed", "fold"]).mean() for v in variants})
        points = {n: (float(means.loc[f"{n}/impute_score"].median()), float(means.loc[f"{n}/sw_score"].median())) for n in names}
        ahead = front({n: p for n, p in points.items() if n != "shuffled"})
        cells[group] = {n: f"**{x:.3f} / {y:.3f}**" if n in ahead else f"{x:.3f} / {y:.3f}" for n, (x, y) in points.items()}
    return markdown(["", *(f"{group} ({len(v)})" for group, v in groups.items())], [[f"`{n}`", *(cells[g][n] for g in groups)] for n in names])


def fronts(arm: Arm) -> dict[str, int]:
    """On how many variants an arm is on the front of the arms made from v3.5 (blind beside them)."""
    names, count = (*OURS, "blind"), dict.fromkeys((*OURS, "blind"), 0)
    for table in arm.values():
        for name in front({n: (float(table[f"{n}/impute_score"].mean()), float(table[f"{n}/sw_score"].mean())) for n in names}):
            count[name] += 1
    return count


def use(frame: pd.DataFrame) -> str:
    """PR-AUC against ``mean``, by ``e268.cell``: the draws' scores averaged, then the four classifiers' for the last column."""
    filled = frame[frame["train"] == "filled"]
    filled = filled.assign(method=filled["method"].map(averaged))
    keys = ["variant", "seed", "fold", "train", "method"]
    each = filled.groupby([*keys, "learner"], as_index=False)["prauc"].mean()
    four = each[each["method"] != e268.NATIVE].groupby(keys, as_index=False)["prauc"].mean().assign(learner="all four")
    table, learners = pd.concat([each, four], ignore_index=True), (*e268.LEARNERS, "all four")
    names = [n for n in dict.fromkeys(["b2", NAIVE, *WEIGHTS, "draw", "qhalf", "qmap"]) if n in set(each["method"])]
    some = {n: table[table["variant"].map(lambda v: TYPES[table_of(v)]) != "categorical"] if n in MAPPED else table for n in names}
    return markdown(["against `mean`", *learners], [[f"`{n}`", *(e268.cell(some[n], ("filled", n), ("filled", "mean"), learner, "prauc") for learner in learners)] for n in names])


def render(arm: Arm, frame: pd.DataFrame, header: str) -> str:
    found, best, count = shares(arm), best_mix(arm), fronts(arm)
    kinds, levels = (list(dict.fromkeys(map(of, arm))) for of in (lambda v: TYPES[table_of(v)], level_of))
    lines = ["# Between TabPFN v3.5's mean and one draw", "", header, "", f"{len(arm)} variants: {', '.join(arm)}.", "",
             "Each cell: median over variants of the relative gap, then better / none / worse by the Nadeau-Bengio 95% interval of the variant's five folds. "
             "The maps are left out of the all-categorical table, where they change nothing.", "",
             "## v3.5's fills", "", gaps(arm, [*OURS[1:], *CONTROLS], "mean"), "",
             "The maps against the best mix, on the same variants:", "", gaps(arm, ["qhalf", "qmap"], best), "", "## B2's fills", "", gaps(arm, B2[1:], "b2"), "",
             "## How much of the draw each arm takes", "", f"On the {len(found['draw'])} variants where the draw is worse in the cells and better in distribution (the maps: the {len(found['qmap'])} of them with numbers). Best mix: `{best}`.", "",
             markdown(["", "share of the `sw_score` gain", "share of the `impute_score` cost", "min(gain, 1 - cost)", f"on the front of {len(arm)} variants"],
                      [[f"`{n}`", *(f"{np.median([pair[i] for pair in found[n]]):.0%}" for i in (0, 1)), f"{kept(found[n]):.0%}", str(count[n])] for n in OURS]), "",
             f"`blind` is on the front of {count['blind']}.", "",
             "## Pareto view: `impute_score` / `sw_score`", "", pareto(arm, {"all": list(arm), **{kind: [v for v in arm if TYPES[table_of(v)] == kind] for kind in kinds}}), "",
             pareto(arm, {level: [v for v in arm if level_of(v) == level] for level in levels}), "", "## PR-AUC of classifiers trained and tested on the fills", ""]
    lines += [f"{frame['variant'].nunique()} variants (no complete table for mimic-sofa, electricity left out for its cost; the maps without kr-vs-kp, as above). Median over variants of the difference, higher is better.", "", use(frame)] if len(frame) else ["Not run."]
    return "\n".join(lines) + "\n"


def read(named: Sequence[str], draft: bool) -> int:
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src", "docs/tickets"], capture_output=True, text=True, check=True, cwd=REPO).stdout
    if dirty and not draft:
        sys.exit("NOT READ: scripts, src or the tickets hold uncommitted changes")
    done, failed, still = whole_items("cells", VARIANTS)
    used, lost, waiting = whole_items("downstream", DOWNSTREAM)
    if still or waiting or {*failed, *lost} != set(named):
        print(f"NOT READ: open {[*still, *waiting][:4]}, FAILED {sorted({*failed, *lost})}, named {sorted(named)}", file=sys.stderr)
        return 3
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
    frame = pd.concat([pd.read_csv(OUT / "downstream" / f"{name}.csv") for name in used], ignore_index=True) if used else pd.DataFrame()
    header = f"Exploration, seed {SEED}, one seed. Reader at `{commit}`{' with uncommitted changes (draft)' if dirty else ''}. FAILED: {sorted({*failed, *lost}) or 'none'}."
    print(render(arms(done), frame, header), end="")
    return 0


def selftest() -> None:
    """The arms by hand, then a fabricated table (``e238_panel``) through the real files, gates, classifiers and report."""
    train = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0, np.nan], "u": ["1.0", "2.0", "2.0", np.nan, "3.0"]})
    n = 4000
    cells = pd.DataFrame({"column": ["a", "u"] * n, "kind": ["numerical", "categorical"] * n})
    rng = np.random.default_rng(0)

    def column(number: NDArray[np.float64], name: str) -> ObjectArray:
        return np.array([v for x in number for v in (float(x), name)], dtype=object)

    stored = {"mean": column(rng.normal(size=n), "p"), "b2": column(np.zeros(n), "s"), **{f"draw_{k}": column(rng.normal(size=n), "q") for k in DRAWS}}
    got, number = fills_of(cells, stored, train, 1), cells["kind"].to_numpy() == "numerical"
    assert np.allclose(got["mix25_2"][number].astype(float), 0.75 * stored["mean"][number].astype(float) + 0.25 * stored["draw_2"][number].astype(float))
    drawn = {name: got[f"{name}_1"][~number] == "q" for name in WEIGHTS}
    assert all(abs(took.mean() - WEIGHTS[name]) < 0.03 for name, took in drawn.items()), "a class is drawn with probability w"
    assert (drawn["mix25"] <= drawn["mix50"]).all() and (drawn["mix50"] <= drawn["mix75"]).all()
    for name, w in (("mean", 0.0), ("draw_1", 1.0)):
        with patch.dict(WEIGHTS, {"end": w}):
            assert (fills_of(cells, stored, train, 1)["end_1"] == stored[name]).all(), "the ends of the mix are the mean and the draw"
    mapped, fill = got["qmap"][number].astype(float), stored["mean"][number].astype(float)
    assert (np.diff(mapped[np.argsort(fill)]) >= 0).all() and mapped.min() >= 0 and mapped.max() <= 3 and abs(mapped.mean() - 1.5) < 1e-6
    assert np.allclose(got["qhalf"][number].astype(float), (fill + mapped) / 2) and (got["qmap"][~number] == "p").all()
    assert (np.diff(got["b2_qmap"][number].astype(float)) > 0).all(), "equal fills keep the cells' order"
    assert set(got["blind"][number]) == {0.0, 1.0, 2.0, 3.0} and set(got["blind"][~number]) == {"1.0", "2.0", "3.0"}
    empty = quantile_map(np.array([5.0]), np.array(["a"], dtype=object), train.assign(a=np.nan))
    assert empty.tolist() == [5.0], "a column never seen keeps its fill"
    assert front({"a": (1.0, 3.0), "b": (2.0, 2.0), "c": (2.0, 3.0), "e": (2.0, 2.0)}) == {"a", "b", "e"}
    ends = {"seed": 11, "fold": [1, 2], "mean/impute_score": 1.0, "draw/impute_score": 2.0, "mean/sw_score": 1.0, "draw/sw_score": 0.5}
    made = {"v": pd.DataFrame({**ends, **{f"{name}/{score}": value for name, pair in {"mix25": (1.1, 0.9), "mix50": (1.3, 0.7), "mix75": (1.6, 0.6), "qhalf": (1.0, 1.0),
                               "qmap": (1.0, 1.0)}.items() for score, value in zip(("impute_score", "sw_score"), pair)}})}
    assert np.allclose(shares(made)["mix50"], [(0.6, 0.3)]) and best_mix(made) == "mix50"

    here, variant = sys.modules[__name__], "cmc_20nan"
    with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stdout(io.StringIO()) as said, contextlib.redirect_stderr(said):
        root, name = Path(folder), f"{variant}_s7001"
        prepared, complete = panel._fabricate(root, {1: [variant]})[variant], panel._fake_tables(np.random.default_rng(0))[variant][1]
        whole = replace(prepared, scaler=StandardScaler().fit(prepared.frame[list(prepared.numerical_columns)]))
        with (patch.multiple(here, ROOT=root, OUT=root / "out", SEED=7001, B2_RUNS=B2_ARMS[1], E271=("e271",), VARIANTS=(variant,), DOWNSTREAM=(variant,), TYPES={"cmc": "mixed"}),
              patch.object(panel, "load", lambda _: whole), patch.multiple(e268, prepare_dataset=lambda _: whole, load_complete_sibling=lambda _: complete),
              patch.object(d, "_model", d._small_model)):
            (root / "e271" / "fills").mkdir(parents=True)
            ledgers = finished_runs(root, B2_ARMS[1])[variant, 7001]
            rows = []
            for k, split in enumerate(build_folds(whole.frame, "class", 5, 7001), start=1):  # a mean that shrinks, draws spread as the truth is
                features, truth = fold_scaled(whole, split).frame.drop(columns=["class"]), panel.read_ledger(ledgers, k, "induced")
                first, second = (features.iloc[np.asarray(i)].reset_index(drop=True) for i in (split.train_indices, split.test_indices))
                is_number, actual = (truth["kind"] == NUMERICAL).to_numpy(), truth["actual"].to_numpy(dtype=object)
                fake = {arm: actual.copy() for arm in STORED.values()}
                for arm, values in fake.items():
                    values[is_number] = 0.3 * actual[is_number].astype(float) if arm == STORED["mean"] else rng.permutation(actual[is_number])
                    values[~is_number] = "p" if arm == STORED["mean"] else rng.permutation(actual[~is_number])
                scores = scores_of(fake, truth, first, second, list(whole.numerical_columns), k)
                rows.append({"variant": variant, "seed": 7001, "fold": k, **{f"impute/induced/baseline/{key}": value for key, value in scores.items()}})
                truth[KEYS].assign(fold=k, **fake)[["fold", *KEYS, *fake]].sample(frac=1.0, random_state=k).to_csv(root / "e271" / "fills" / f"{name}_fold{k}.csv", index=False)
            record = root / "e271" / f"{name}.csv"
            moved = pd.DataFrame(rows)
            key = f"impute/induced/baseline/{STORED['draw_3']}/sw_score"
            moved.assign(**{key: moved[key] * 1.001}).to_csv(record, index=False)
            assert run("cells", VARIANTS, 1) == 1 and read([], True) == 3 and "draw_3/sw_score" in said.getvalue(), said.getvalue()
            moved.to_csv(record, index=False)
            assert run("cells", VARIANTS, 1) == 0, said.getvalue()
            assert whole_items("cells", VARIANTS) == ([name], [], []) and read([], True) == 3, "downstream is still open"
            table = read_fills(root / "out" / "cells" / "fills" / f"{name}_fold1.csv")
            assert {*STORED, *B2, "blind", "qmap", "qhalf", *(f"{m}_{k}" for m in WEIGHTS for k in DRAWS)} == set(table.columns) - {"fold", *KEYS}
            assert run("downstream", VARIANTS, 1) == 0, said.getvalue()
            before = said.getvalue()
            assert not any(score in line for line in before.splitlines() if " done " in line for score in (*SCORES, "prauc"))
            assert read(["x_s1"], True) == 3 and read([], True) == 0
            report = said.getvalue()[len(before):]
            assert "1 variants: cmc_20nan" in report and "| `b2_qmap` |" in report and "| `draw` |" in report.split("## PR-AUC")[1], report
            one, by_hand = arms([name])[variant], pd.read_csv(root / "out" / "cells" / f"{name}.csv")
            assert np.allclose(one["draw/sw_score"], np.mean([by_hand[f"impute/induced/baseline/draw_{k}/sw_score"] for k in DRAWS], axis=0))
    print("selftest ok")


def main(argv: list[str]) -> int:
    if argv == ["selftest"]:
        selftest()
        return 0
    if argv[:1] == ["read"]:
        return read([name for name in argv[1:] if name != "--draft"], "--draft" in argv)
    stages = {"cells": VARIANTS, "downstream": DOWNSTREAM}
    if not argv or argv[0] not in stages or set(argv[1:]) - set(stages[argv[0]]):
        sys.exit(__doc__)
    return run(argv[0], argv[1:] or stages[argv[0]], PROCESSES)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""E238 Front 2 (docs/tickets/imputation-protocol/120-baselines-and-downstream.md): a short downstream reading of the
fills, descriptive, no call.

    uv run --python 3.11 python -B scripts/explore/e238_downstream.py units                  # the 108 "variant seed" units, dearest first
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py run <variant> <seed> [--stage preview|full]
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py tally <preview|full>   # Markdown to stdout
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py --selftest

Per fold, as ``recompute_folds`` builds it: ``fold_scaled`` (scaler fitted on the training rows), B2's ledger's
``induced`` cells (asserted equal to the test fold's NaNs), and the truth of every row from the complete sibling
through the fold's scaler. The classics are refitted on the training rows and asked for exactly the ledger's cells;
B2's fills are the ledger's; TabPFN v2, ReMasker and MaCoDE come from their fill files, joined on (row, column).
Every fill is rescored and must reproduce its logged ``impute_score`` (B2 and the classics: the B2 run's
raw_fold_metrics.csv, rtol 1e-6, hgb 1e-4, mean/mode on mae_num_z / acc_cat; GPU methods: their offline CSV, rtol
1e-6), or the unit stops. Readers (logistic, MLP, forest) and KMeans are fitted once per fold on the truth-filled
non-test rows (one-hot fitted there too) and scored on the test fold as each method filled it: macro-F1, PR-AUC
(imputer_utility._pr_auc), and the ARI between KMeans' partition of the truth test fold and of the filled one.

Stages: ``preview`` holds truth, the classics, B2 and TabPFN v2; ``full`` holds truth, B2, ReMasker (numerical
tables only) and MaCoDE, with the same deterministic reader fits, so the preview's rows are never recomputed and the
full tally prints only the two added methods. Each tally also prints its refit's drift from E236's recorded
``impute_score`` (ticket 120): TabPFN v2 at the preview, ReMasker's Block 1 refits at the full read. One CSV per unit, ``$E238_DOWNSTREAM_OUT/<stage>/csv/<variant>_s<seed>.csv``
(written .partial then renamed; a finished one is skipped). Run from the checkout root, on the CPU.

E252 (ticket 126) is the third stage, ``e252``: MAR, the MIMIC transplants and MCAR 20/40nan, 117 units, same protocol.

    uv run --python 3.11 python -B scripts/explore/e238_downstream.py units --stage e252
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py coverage               # inputs and units, counts only
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py run <variant> <seed> --stage e252
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py tally e252 > docs/reports/e252-downstream.md

One pass per unit holds every method. All fills but B2's (its ledger) and mean/mode's (refitted) are read from the files
e238_panel.fills_dir finds, the classics' too, under the same checks: a classic against the B2 run's record, a GPU method
against the CSV of the same fit, beside its fills. CSVs go to ``$E252_DOWNSTREAM_OUT/csv/``. The tally prints the units'
coverage first and exits 3, with no score, while one of the 117 is missing or incomplete; it also refuses while
scripts/ or src/ differ from the commit. Needs ``TRIDENT_DATASETS_ROOT`` (MIMIC). Every measure is higher-is-better.

E258 (ticket 128) is the fourth, ``e258``: HyperImpute's fills (transductive) and GAIN's (inductive; none on MIMIC) on E252's
117 units and E238's 108.

    uv run --python 3.11 python -B scripts/explore/e238_downstream.py units --stage e258
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py run <variant> <seed> --stage e258
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py tally e258 > docs/reports/e258-downstream.md

A unit reads each fill against the CSV beside it and fits only truth, B2 and the two. B2's and the truth's readings must equal
the ones in the unit's E252 CSV, or in both its E238 CSVs, within 1e-9: that shows the new columns are comparable with the
old ones. A unit without those CSVs is refused. CSVs go to ``$E258_DOWNSTREAM_OUT/csv/``. ``coverage`` prints E252's counts,
then E258's, and exits 3 while anything of either is missing. The tally exits 3 while a unit is missing, 1 when a unit's
B2 or truth is not the earlier one, both without a score; then it prints B2 against the two and a table of every method.

E265 (ticket 132) is the fifth, ``e265``: MAR at 20 and 60nan on Block 1's 12 tables, and two MNAR mechanisms on its 8 numerical
ones, 120 units, every method in one pass (not-MIWAE under MNAR only, no ReMasker under censoring).

    uv run --python 3.11 python -B scripts/explore/e238_downstream.py units --stage e265
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py coverage --stage e265  # inputs and units; exit 3 while an input is missing
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py run <variant> <seed> --stage e265
    uv run --python 3.11 python -B scripts/explore/e238_downstream.py tally e265 > docs/reports/e265-downstream.md

As at E252, every fill but B2's (its ledger) and mean/mode's (refitted) is read from files. A classic is checked against the CSV of
its own fit, because its refit and the B2 run may come from two machines; the two scores then pass ``e238_panel.gate`` (within 0.005,
and the tally lists what is beyond rel 1e-6). An input whose queue last said FAILED leaves that method out of the unit, and coverage
and tally name it; an absent one that did not fail stops the unit and the tally (exit 3), and B2's own failure loses the unit.
CSVs go to ``$E265_DOWNSTREAM_OUT/csv/``. ``DOWNSTREAM_THREADS`` (default 4, as in every earlier stage) sets BLAS's and the forest's threads.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

if __name__ == "__main__":  # the ticket's BLAS cap, set before numpy loads; an importing test session is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_variable] = os.environ.get("DOWNSTREAM_THREADS", "4")
# imputer_utility imports downstream_utility, which exits at import without it; nothing is written there
os.environ.setdefault("DOWNSTREAM_OUT", str(Path(tempfile.gettempdir()) / "e238-unused"))

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import socket  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from itertools import product  # noqa: E402
from typing import Any  # noqa: E402
from unittest.mock import patch  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from sklearn.cluster import KMeans  # type: ignore[import-untyped]  # noqa: E402
from sklearn.compose import ColumnTransformer  # type: ignore[import-untyped]  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import adjusted_rand_score, f1_score  # type: ignore[attr-defined]  # noqa: E402
from sklearn.neural_network import MLPClassifier  # type: ignore[import-untyped]  # noqa: E402
from sklearn.pipeline import make_pipeline  # type: ignore[import-untyped]  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # type: ignore[attr-defined]  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import KEYS, NAIVE, fold_fills, read_fills  # noqa: E402
from scripts.experiments.imputer_utility import _pr_auc  # noqa: E402
from scripts.experiments.report_common import table_of, verdict  # noqa: E402
from scripts.experiments.sliced_run import _ledger  # noqa: E402
from scripts.explore import e238_panel  # noqa: E402
from scripts.explore.e236_read import PRIMARY, SECONDARY, SEEDS, last_status, level_of, numerical_only, runs_with_spare  # noqa: E402
from scripts.explore.e238_panel import ABS, FOLDS, REL, Item, _folds_complete, b2_complete, fills_dir, gate, provenance, unstable_ice  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.embedder import as_category_strings  # noqa: E402
from src.training import missforest  # noqa: E402
from src.training.data import build_folds, fold_scaled, in_variant_dtypes, load_complete_sibling, prepare_dataset  # noqa: E402
from src.training.imputation_baselines import BaselineImputer, GradientBoostingImputer, KnnImputer, MeanModeImputer  # noqa: E402
from src.training.imputation_metrics import CATEGORICAL, NUMERICAL, mean_mode_baselines, score_cells  # noqa: E402
from src.training.linear_baselines import IceImputer  # noqa: E402
from src.training.missforest import MissForestImputer  # noqa: E402
from src.training.types import DatasetSpec, FoldSplit, PreparedDataset  # noqa: E402

OUT = Path(os.environ.get("E238_DOWNSTREAM_OUT", "/scratch/diogoneiss/explore/e238-offline/downstream"))
E252_OUT = Path(os.environ.get("E252_DOWNSTREAM_OUT", "/scratch/diogoneiss/explore/e252-downstream"))
E258_OUT = Path(os.environ.get("E258_DOWNSTREAM_OUT", "/scratch/diogoneiss/explore/e258-downstream"))
E265_OUT = Path(os.environ.get("E265_DOWNSTREAM_OUT", "/scratch/diogoneiss/explore/e265-downstream"))
OFFLINE = Path("/scratch/diogoneiss/explore/e238-offline")
SLURM_LETTER = Path("/scratch/diogoneiss/explore/e238-slurm-letter")
E236_OFFLINE = Path("/scratch/diogoneiss/explore/e236-offline")  # E236's recorded TabPFN and ReMasker scores
THREADS = int(os.environ.get("IMPUTER_THREADS", "4"))
CORES = int(os.environ.get("DOWNSTREAM_THREADS", "4"))
B2_ARM = {1: "e237-b1-b2", 2: "e236-b2-b2", 3: "e237-b3-b2", 4: "e236-b4-b2"}
LEVELS = {1: ("60nan", "80nan"), 2: ("60nan", "80nan"), 3: ("probit_60nan",)}
# shortcut: cost order by rows x columns (splice first: hgb on 60 categorical columns), not measured; re-rank if a lane idles
DEAREST = ("splice", "letter", "texture", "pendigits", "wall-robot-navigation", "churn", "mfeat-zernike",
           "steel-plates-fault", "segment", "biodeg", "wdbc", "vehicle", "cmc", "climate-model-simulation-crashes",
           "tic-tac-toe", "diabetes")
CLASSICS = (NAIVE, "knn10", "hgb", "missforest", "ice")
GPU = ("tabpfn", "remasker", "macode")
STAGES = {"preview": ("truth", *CLASSICS, "b2", "tabpfn"), "full": ("truth", "b2", "remasker", "macode"),
          "e252": ("truth", *CLASSICS, "b2", "tabpfn", "remasker", "macode"), "e258": ("truth", "b2", "hyperimpute", "gain"),
          "e265": ("truth", *CLASSICS, "b2", "tabpfn", "remasker", "macode", "hyperimpute", "gain", "notmiwae_mean")}
EXTERNAL = {"hyperimpute": "HyperImpute (transductive)", "gain": "GAIN (inductive)"}
MECHANISMS = {"marf_20nan": "MAR, 20nan", "marf_60nan": "MAR, 60nan", "probit_60nan": "MNAR, self-masking, 60nan",
              "censor_60nan": "MNAR, censoring, 60nan"}  # E265's levels
E261_READ = ("texture_censor_60nan", "wall-robot-navigation_censor_60nan")  # E261 ran B2, TabPFN v2, the classics and not-MIWAE there
# method -> the queue whose progress.log tells whether its item failed, and the item's prefix in it
QUEUES = {"b2": ("e263-b2", ""), "tabpfn": ("e263-tabpfn", "tabpfn_cell:"), "macode": ("e263-macode", "macode_run:"),
          "remasker": ("e263-remasker", "remasker_run:"), "hyperimpute": ("e263-cpu", "hyperimpute:"), "gain": ("e263-cpu", "gain:"),
          "notmiwae_mean": ("e263-cpu", "notmiwae:"), **dict.fromkeys(CLASSICS[1:], ("e263-cpu", "classics:"))}
SAME = 1e-9  # how far a refitted B2 or truth reading may be from the one stored by E238 or E252
SAME_FOREST_PRAUC = 1e-4  # the forest adds its trees in thread order: the last bits move and near-ties swap in PR-AUC (ticket 128)
DRIFT = {"preview": "tabpfn", "full": "remasker"}  # the refit whose drift from E236 each read reports
LEARNERS = ("logistic", "mlp", "forest")
MEASURES = (*((learner, measure) for learner in LEARNERS for measure in ("f1", "prauc")), ("kmeans", "ari"))
P = "impute/induced"
DONORS = ("mimic-wide-donor", "mimic-sofa-donor", "mimic-cardio-donor")
# E252 refits no classic, so its cost is the readers': E238's measured seconds per unit at the full stage, MIMIC by rows
DEAREST_READERS = (*DONORS, "letter", "texture", "pendigits", "splice", "wall-robot-navigation", "mfeat-zernike", "churn",
                   "steel-plates-fault", "segment", "biodeg", "vehicle", "cmc", "diabetes", "wdbc", "tic-tac-toe",
                   "climate-model-simulation-crashes")
GROUPS = {"marf_60nan": "MAR", "tmatch_20nan": "MIMIC", "20nan": "20nan", "40nan": "40nan"}  # level -> ticket 126's group
RATIOS = (0.25, 2 / 7)  # Nadeau-Bengio test/train: 1/4 carries the tally, 2/7 (the folds' real ratio) stands beside


def block_of(variant: str) -> int:
    if level_of(variant) == "tmatch_20nan":
        return 4
    return 1 if table_of(variant) in PRIMARY else 3 if level_of(variant) in ("marf_60nan", "probit_60nan") else 2


def units() -> list[tuple[str, int]]:
    tables = {1: PRIMARY, 2: SECONDARY, 3: SECONDARY}
    found = [(f"{table}_{level}", seed) for block, levels in LEVELS.items() for table in tables[block]
             for level in levels for seed in SEEDS]
    assert len(found) == 108 and set(map(table_of, (v for v, _ in found))) == set(DEAREST)
    return sorted(found, key=lambda unit: (DEAREST.index(table_of(unit[0])), unit[0], unit[1]))


def units_e252() -> list[tuple[str, int]]:
    """Ticket 126's order: MAR, MIMIC, then MCAR 20 and 40nan; dearest table first within each."""
    parts = [[f"{table}_marf_60nan" for table in SECONDARY], [f"{table}_tmatch_20nan" for table in DONORS],
             [f"{table}_{level}" for table in (*PRIMARY, *SECONDARY) for level in ("20nan", "40nan")]]
    return [(variant, seed) for part in parts
            for variant in sorted(part, key=lambda v: (DEAREST_READERS.index(table_of(v)), v)) for seed in SEEDS]


def units_e258() -> list[tuple[str, int]]:
    """E252's units in their order, then E238's by the readers' cost, since no classic is refitted here either."""
    return units_e252() + sorted(units(), key=lambda unit: (DEAREST_READERS.index(table_of(unit[0])), unit))


def units_e265() -> list[tuple[str, int]]:
    """Ticket 132's 120 units, by the readers' cost since only mean/mode is refitted."""
    found = [(f"{table}_{level}", seed) for level in MECHANISMS for table in PRIMARY
             if level.startswith("marf") or numerical_only(table) for seed in SEEDS]
    return sorted(found, key=lambda unit: (DEAREST_READERS.index(table_of(unit[0])), unit))


def group_of(variant: str) -> str:
    """The group a unit was read in: ticket 126's four, or E238's block and level."""
    return GROUPS.get(level_of(variant)) or f"Block {block_of(variant)} · {level_of(variant)}"


def earlier_csvs(variant: str, seed: int) -> dict[str, Path]:
    """The unit's finished CSVs by stage: E252's one, or E238's two."""
    homes = {"e252": E252_OUT} if level_of(variant) in GROUPS else {stage: OUT / stage for stage in ("preview", "full")}
    return {stage: home / "csv" / f"{variant}_s{seed}.csv" for stage, home in homes.items()}


def methods_of(stage: str, variant: str) -> tuple[str, ...]:
    level = level_of(variant)
    return tuple(m for m in STAGES[stage] if (m != "remasker" or numerical_only(table_of(variant)) and level != "censor_60nan")
                 and (m != "gain" or block_of(variant) != 4) and (m != "notmiwae_mean" or not level.startswith("marf")))


def gpu_root(method: str, variant: str) -> Path:
    """Where a GPU method's offline CSV and its ``fills/`` live: one root per unit, so a score and its fills are one fit."""
    if method != "remasker":
        return OFFLINE / method
    if block_of(variant) == 1:
        return OFFLINE / "remasker-b1"
    return SLURM_LETTER / "remasker" if table_of(variant) == "letter" else OFFLINE / "remasker"


def e252_files(item: Item, methods: Sequence[str], run_dir: Path, root: Path) -> dict[str, tuple[Path, Path]]:
    """Per method read from files, its fills directory and the CSV its ``impute_score`` is checked against: the B2 run's
    for a classic; for a GPU method the CSV of the same fit, beside its fills (E238's rule), not E236's frozen one."""
    found: dict[str, tuple[Path, Path]] = {}
    for method in (m for m in methods if m not in ("truth", "b2", NAIVE)):
        directory = fills_dir(method, item, root)
        if directory is None:
            raise FileNotFoundError(f"{method}: no directory holds the five fills of {item.name}")
        found[method] = directory, (directory.parent / f"{item.name}.csv" if method in GPU
                                    else run_dir / "metrics" / "raw_fold_metrics.csv")
    return found


def e258_files(item: Item, methods: Sequence[str], root: Path) -> dict[str, tuple[Path, Path]]:
    """HyperImpute's and GAIN's fills directory, and the CSV ``external_imputer_run.py score`` wrote beside it."""
    homes = {"hyperimpute": "e260-hyperimpute-mimic" if item.block == 4 else "e242-hyperimpute", "gain": "e253-gain"}
    found = {m: (root / homes[m] / "csv" / "fills", root / homes[m] / "csv" / f"{item.name}.csv") for m in methods if m in homes}
    for method, (directory, _) in found.items():
        if not all((directory / f"{item.name}_fold{k}.csv").exists() for k in FOLDS):
            raise FileNotFoundError(f"{method}: {directory} does not hold the five fills of {item.name}")
    return found


def e265_sources(item: Item, methods: Sequence[str], root: Path) -> tuple[Path | None, dict[str, tuple[Path, Path]], dict[str, str]]:
    """The unit's B2 run; per method read from files, its fills directory and the CSV of the same fit; and why B2 or a method is not
    there: ``FAILED`` when that is its queue's last word, else ``missing``. Reads folds and headers, never a score."""
    reused = item.variant in E261_READ
    homes = {**dict.fromkeys(CLASSICS[1:], "e261-classics" if reused else "e263-classics"),
             "tabpfn": "e261-tabpfn/tabpfn" if reused else "e263-tabpfn/tabpfn", "notmiwae_mean": "e261-vae" if reused else "e263-notmiwae",
             "remasker": "e263-remasker/remasker", "macode": "e263-macode/macode", "hyperimpute": "e263-hyperimpute/csv", "gain": "e263-gain/csv"}
    runs = finished_runs(root, "e261-b2") if reused else runs_with_spare(root, "e263-b2", "e263-b2-medusa1")[0]
    run_dir = runs.get((item.variant, item.seed))
    absent = [] if b2_complete(run_dir, item) else ["b2"]
    files: dict[str, tuple[Path, Path]] = {}
    for method in (m for m in methods if m in homes):
        directory, record = root / homes[method] / "fills", root / homes[method] / f"{item.name}.csv"
        fills = [directory / f"{item.name}_fold{k}.csv" for k in FOLDS]
        if _folds_complete(record, f"{P}/baseline/{method}/impute_score") and all(
                path.exists() and method in pd.read_csv(path, nrows=0).columns for path in fills):
            files[method] = directory, record
        else:
            absent.append(method)
    last = {m: last_status(root, QUEUES[m][0]).get(QUEUES[m][1] + item.name) for m in absent}
    return run_dir, files, {m: "FAILED" if last[m] == "FAILED" else "missing" for m in absent}


def classics_drift(files: Mapping[str, tuple[Path, Path]], run_dir: Path) -> dict[str, float]:
    """The classics whose refit scores unlike the same classic inside the B2 run beyond rel 1e-6, with the largest absolute difference
    over the folds; beyond 0.005 it raises (E261's rule: kNN's ties move between machines)."""
    inside = pd.read_csv(run_dir / "metrics" / "raw_fold_metrics.csv").set_index("fold")
    found: dict[str, float] = {}
    for method in (m for m in files if m in CLASSICS):
        key = f"{P}/baseline/{method}/impute_score"
        refit = pd.read_csv(files[method][1]).set_index("fold")[key]
        gates = [gate(float(refit.loc[k]), float(inside[key].loc[k])) for k in FOLDS]
        if any(verdict_ == "excluded" and not unstable_ice(method, run_dir.parent.name, apart) for verdict_, apart in gates):
            raise ValueError(f"{method}: a refit's score is more than {ABS} from the one inside {run_dir.parents[2].name}'s B2 run, or not finite")
        if any(verdict_ != "ok" for verdict_, _ in gates):
            found[method] = max(apart for _, apart in gates)
    return found


def refit_gap(found: pd.DataFrame, earlier: pd.DataFrame) -> float:
    """The largest absolute difference between two frames' readings of B2 and the truth, those ``found`` holds; infinite when
    a row or a value is on one side only. The forest's PR-AUC counts only beyond ``SAME_FOREST_PRAUC``."""
    keys, methods = ["fold", "learner", "method"], set(found["method"]) & {"truth", "b2"}
    a, b = (frame.loc[frame["method"].isin(methods), [*keys, "f1", "prauc", "ari"]].set_index(keys).sort_index() for frame in (found, earlier))
    if not a.index.equals(b.index) or not a.isna().equals(b.isna()):
        return float("inf")
    apart = (a - b).abs()
    apart.loc[(apart.index.get_level_values("learner") == "forest") & (apart["prauc"] <= SAME_FOREST_PRAUC).to_numpy(), "prauc"] = 0.0
    return float(apart.max().max())


def _same(a: Sequence[object], b: Sequence[object], kinds: Sequence[object]) -> NDArray[np.bool_]:
    """Cell by cell: numbers within 1e-6 (both went through float32), categories spelt alike."""
    return np.array([np.isclose(float(str(x)), float(str(y)), rtol=1e-6, atol=1e-6) if kind == NUMERICAL else str(x) == str(y)
                     for x, y, kind in zip(a, b, kinds)], dtype=np.bool_)


def joined(cells: pd.DataFrame, table: pd.DataFrame, method: str, truth: Sequence[object]) -> NDArray[np.object_]:
    """A fill file's column in the ledger's cell order, joined on (row, column), never by position: the same cell set
    once each, and its ``actual`` the truth."""
    merged = cells[["row", "column"]].merge(table[["row", "column", "actual", method]], on=["row", "column"], how="outer",
                                            validate="one_to_one", indicator=True)
    if (merged["_merge"] != "both").any():
        raise ValueError(f"{method}: fill file and ledger differ on {int((merged['_merge'] != 'both').sum())} cells")
    merged = cells[["row", "column"]].merge(merged, on=["row", "column"], how="left")
    if not _same(merged["actual"].tolist(), truth, cells["kind"].tolist()).all():
        raise ValueError(f"{method}: the fill file's actual is not the truth")
    return merged[method].to_numpy(dtype=object)


def check(method: str, cells: pd.DataFrame, fill: NDArray[np.object_], naive: Mapping[str, float | str],
          logged: pd.Series) -> None:
    """The fill rescored gives what its run or offline CSV logged; reports the relative deviation, never the score."""
    stem = f"{P}/impute_score" if method == "b2" else f"{P}/baseline/{method}/impute_score"
    wanted = (["mae_num_z", "acc_cat"] if method == NAIVE else ["impute_score"])
    keys = {m: f"{P}/baseline/{NAIVE}/{m}" if method == NAIVE else stem for m in wanted}
    keys = {m: key for m, key in keys.items() if key in logged.index and np.isfinite(float(logged[key]))}
    if not keys:
        raise ValueError(f"{method}: nothing logged to check against")
    got = score_cells(cells[KEYS].assign(imputed=fill.tolist()), naive).metrics
    rtol = 1e-4 if method == "hgb" else 1e-6
    for metric, key in keys.items():
        expected = float(logged[key])
        if not np.isclose(got[metric], expected, rtol=rtol, atol=0.0):
            raise ValueError(f"{method}: rescored {metric} off its logged value by {abs(got[metric] - expected) / max(abs(expected), 1e-12):.2e} relative (rtol {rtol:g})")


def truth_frame(sibling: pd.DataFrame, prepared: PreparedDataset) -> pd.DataFrame:
    """Every row's truth in the fold's scale, as ``recompute_folds`` builds it; categories as strings."""
    features = prepared.frame.drop(columns=[prepared.label_column]).reset_index(drop=True)
    numerical, categorical = list(prepared.numerical_columns), list(prepared.categorical_columns)
    truth = in_variant_dtypes(sibling[list(features.columns)].copy(), features, categorical)
    if numerical:
        truth[numerical] = prepared.scaler.transform(truth[numerical])
    for column in categorical:
        truth[column] = as_category_strings(truth[column])
    if truth.isna().any().any():
        raise ValueError("the complete sibling has a gap")
    return truth


def _encoder(numerical: Sequence[str], categorical: Sequence[str]) -> Any:
    return ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical)), ("num", "passthrough", list(numerical))])


def _model(learner: str, seed: int) -> Any:
    if learner == "logistic":
        return LogisticRegression(max_iter=5000)
    if learner == "mlp":
        return MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=500, random_state=seed)
    return RandomForestClassifier(n_estimators=500, random_state=seed, n_jobs=CORES)


def fold_unit(prepared: PreparedDataset, sibling: pd.DataFrame, fold: FoldSplit, ledger: pd.DataFrame, logged: pd.Series,
              files: Mapping[str, tuple[pd.DataFrame, pd.Series]], methods: Sequence[str], seed: int,
              n_classes: int) -> list[dict[str, object]]:
    """One fold, every check, then the readers: rows of (method, learner, f1, prauc, ari, n_cells).
    ``files`` holds the fill table and the record's row for this fold of each method read from a file: the GPU methods,
    and at stages e252 and e265 the classics, which are refitted otherwise."""
    numerical, categorical = list(prepared.numerical_columns), list(prepared.categorical_columns)
    features = prepared.frame.drop(columns=[prepared.label_column]).reset_index(drop=True)
    labels = prepared.frame[prepared.label_column].reset_index(drop=True)
    test_index = np.asarray(fold.test_indices)
    train = features.iloc[np.asarray(fold.train_indices)].reset_index(drop=True)
    test = features.iloc[test_index].reset_index(drop=True)
    truth = truth_frame(sibling, prepared)
    truth_test = truth.iloc[test_index].reset_index(drop=True)
    local = ledger["row"].to_numpy(dtype=int)
    position = features.columns.get_indexer(pd.Index(ledger["column"]))
    gaps = test.isna().to_numpy()
    if gaps.sum() != len(ledger) or not gaps[local, position].all():
        raise ValueError(f"the ledger's {len(ledger)} induced cells are not the test fold's {int(gaps.sum())} NaNs")
    observed = ~gaps
    for j, column in enumerate(features.columns):
        seen = observed[:, j]
        if column in numerical:
            ok = np.allclose(test[column].to_numpy(dtype=float)[seen], truth_test[column].to_numpy(dtype=float)[seen], rtol=1e-9, atol=1e-9)
        else:
            ok = bool((as_category_strings(test[column])[seen] == truth_test[column].to_numpy()[seen]).all())
        if not ok:
            raise ValueError(f"{column}: an observed test cell is not the sibling's")
    kinds = ledger["kind"].tolist()
    truth_at = truth_test.to_numpy(dtype=object)[local, position].tolist()
    if not _same(ledger["actual"].tolist(), truth_at, kinds).all():
        raise ValueError("the ledger's actual is not the truth")
    naive = mean_mode_baselines(train, numerical, categorical)
    fills: dict[str, NDArray[np.object_]] = {}
    if "b2" in methods:
        fills["b2"] = ledger["imputed"].to_numpy(dtype=object)
    classics: list[BaselineImputer] = [imputer for imputer in (
        MeanModeImputer(numerical, categorical), KnnImputer(numerical, categorical, n_neighbors=10),
        GradientBoostingImputer(numerical, categorical), MissForestImputer(numerical, categorical),
        IceImputer(numerical, categorical)) if imputer.name in methods and imputer.name not in files]
    for imputer in classics:
        imputer.fit(train)
    if classics:
        table = fold_fills(classics, test, ledger)
        fills |= {imputer.name: table[imputer.name].to_numpy(dtype=object) for imputer in classics}
    for method in files:
        fills[method] = joined(ledger, files[method][0], method, truth_at)
    for method, fill in fills.items():
        check(method, ledger, fill, naive, files[method][1] if method in files else logged)
    known = {column: set(truth[column]) for column in categorical}
    filled = {"truth": truth_test}
    for method, fill in fills.items():
        if any(kind != NUMERICAL and value not in known[column] for value, kind, column in zip(fill, kinds, ledger["column"])):
            raise ValueError(f"{method}: a categorical fill is spelt unlike every truth of its column")
        block = truth_test.to_numpy(dtype=object, copy=True)
        block[local, position] = fill
        frame = pd.DataFrame(block, columns=features.columns)
        frame[numerical] = frame[numerical].astype(float)
        frame[categorical] = frame[categorical].astype(str)
        filled[method] = frame
    outside = np.setdiff1d(np.arange(len(features)), test_index)
    x, y, y_test = truth.iloc[outside], labels.iloc[outside], labels.iloc[test_index]
    rows: list[dict[str, object]] = []
    for learner in LEARNERS:
        model = make_pipeline(_encoder(numerical, categorical), _model(learner, seed)).fit(x, y)
        rows += [{"method": method, "learner": learner, "f1": float(f1_score(y_test, model.predict(frame), average="macro")),
                  "prauc": _pr_auc(model, frame, y_test), "ari": np.nan} for method, frame in filled.items()]
    encode = _encoder(numerical, categorical).fit(x)
    kmeans = KMeans(n_clusters=n_classes, n_init=10, random_state=seed).fit(encode.transform(x))
    reference = kmeans.predict(encode.transform(truth_test))
    rows += [{"method": method, "learner": "kmeans", "f1": np.nan, "prauc": np.nan,
              "ari": float(adjusted_rand_score(reference, kmeans.predict(encode.transform(frame))))} for method, frame in filled.items()]
    return [row | {"n_cells": len(ledger)} for row in rows]


def run(variant: str, seed: int, stage: str, only: Sequence[str] | None = None) -> None:
    methods = methods_of(stage, variant) if only is None else ("truth", *only)
    # a restricted run (timing, debugging) never lands where a finished unit is looked for
    base = {"e252": E252_OUT, "e258": E258_OUT, "e265": E265_OUT}.get(stage, OUT / stage)
    path = (base if only is None else base.with_name(f"{base.name}-subset")) / "csv" / f"{variant}_s{seed}.csv"
    if path.exists():
        print(f"SKIP {path.name}", flush=True)
        return
    earlier: dict[str, pd.DataFrame] = {}
    for name, record in (earlier_csvs(variant, seed) if stage == "e258" else {}).items():
        if why := _unit_problem(record, variant, seed, name):
            raise SystemExit(f"{variant} {seed}: its {name} CSV is needed first: {why}")
        earlier[name] = pd.read_csv(record)
    warnings.filterwarnings("ignore")
    missforest.THREADS = THREADS
    block = block_of(variant)
    spec = DatasetSpec.from_name(variant, None)
    whole = prepare_dataset(spec)
    sibling = load_complete_sibling(spec)
    if sibling is None:
        raise SystemExit(f"{variant}: no complete sibling, no truth")
    n_classes = int(whole.frame[whole.label_column].nunique())
    if stage == "e265":
        found_run, origin, absent = e265_sources(Item(variant, seed, block), methods, DEFAULT_ROOT)
        if found_run is None or "b2" in absent or "missing" in absent.values():
            raise SystemExit(f"{variant} {seed}: not run, inputs absent: {absent}")
        run_dir, methods = found_run, tuple(m for m in methods if m not in absent)
        print(f"left out, FAILED: {sorted(absent)}; refits beyond rel {REL:g} of the B2 run's: {classics_drift(origin, run_dir)}", flush=True)
    else:
        run_dir = finished_runs(DEFAULT_ROOT, B2_ARM[block])[(variant, seed)]
        origin = (e252_files(Item(variant, seed, block), methods, run_dir, DEFAULT_ROOT) if stage == "e252" else
                  e258_files(Item(variant, seed, block), methods, DEFAULT_ROOT) if stage == "e258" else
                  {m: (gpu_root(m, variant) / "fills", gpu_root(m, variant) / f"{variant}_s{seed}.csv") for m in GPU if m in methods})
    raw = dict(pd.read_csv(run_dir / "metrics" / "raw_fold_metrics.csv").set_index("fold").iterrows())
    offline = {m: dict(pd.read_csv(record).set_index("fold").iterrows()) for m, (_, record) in origin.items()}
    rows: list[dict[str, object]] = []
    for k, fold in enumerate(build_folds(whole.frame, whole.label_column, 5, seed), start=1):
        files = {m: (read_fills(origin[m][0] / f"{variant}_s{seed}_fold{k}.csv"), offline[m][k]) for m in offline}
        found = fold_unit(fold_scaled(whole, fold), sibling, fold, _ledger(run_dir, k), raw[k], files, methods, seed, n_classes)
        for name, frame in earlier.items():
            if (gap := refit_gap(pd.DataFrame(found).assign(fold=k), frame[frame["fold"] == k])) > SAME:
                raise ValueError(f"{variant} {seed} fold {k}: B2 or the truth reads unlike its {name} CSV, by up to {gap:.2e}")
        rows += [{"variant": variant, "seed": seed, "fold": k, "block": block, "level": level_of(variant)} | row for row in found]
        print(f"fold {k}: checks passed ({', '.join(m for m in methods if m != 'truth')})", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial")
    pd.DataFrame(rows).assign(host=socket.gethostname(), threads=f"blas={CORES} missforest={THREADS} forest={CORES}").to_csv(partial, index=False)
    partial.rename(path)
    print(f"DONE {path}", flush=True)


def _tally_cell(scenario: pd.DataFrame, method: str, learner: str, measure: str, ratios: Sequence[float] = (0.25,),
                old_t: bool = False) -> str:
    """The median over variants of the mean B2 - method, then one better / none / worse count per test/train ratio, and with
    ``old_t`` one by the plain t interval with every seed agreeing."""
    side = scenario[scenario["learner"] == learner].set_index(["variant", "seed", "fold"])
    paired = pd.concat([side.loc[side["method"] == "b2", measure], side.loc[side["method"] == method, measure]],
                       axis=1, keys=["b2", "other"], join="inner").dropna()
    means: list[float] = []
    calls: dict[float | str, list[str]] = {rule: [] for rule in (*ratios, *(("old t",) if old_t else ()))}
    for _, group in paired.groupby(level="variant"):
        for ratio in ratios:
            mean, low, high = nadeau_bengio_interval(group["b2"] - group["other"], ratio)
            calls[ratio].append("better" if low > 0 else "worse" if high < 0 else "none")
        if old_t:  # verdict's "better" is below zero, and these measures are higher-is-better: method minus B2
            calls["old t"].append(verdict([(part["other"] - part["b2"]).to_numpy(dtype=float) for _, part in group.groupby(level="seed")]).call)
        means.append(mean)
    return f"{np.median(means):+.4f} " + " · ".join(
        f"({one.count('better')}/{one.count('none')}/{one.count('worse')})" for one in calls.values()) if means else "—"


def tally_frame(rows: pd.DataFrame, methods: Sequence[str]) -> str:
    """Per scenario and method, per learner and measure: the median over variants of the mean B2 - method, and the
    variants whose Nadeau-Bengio 95% interval puts B2 higher / neither / lower."""
    out: list[str] = []
    head = [f"{learner} {measure}" for learner, measure in MEASURES]
    for (block, level), scenario in rows.groupby(["block", "level"], sort=True):
        out += [f"### Block {block} · {level} ({scenario['variant'].nunique()} variants)", "",
                "Median over variants of the mean B2 − method (positive: B2's fill reads better); B2 better / none / worse.", "",
                "| method | " + " | ".join(head) + " |", "|---" * (len(head) + 1) + "|"]
        for method in (m for m in methods if m in set(scenario["method"])):
            cells = [_tally_cell(scenario, method, learner, measure) for learner, measure in MEASURES]
            out.append(f"| {method} | " + " | ".join(cells) + " |")
        if block == 1 and "remasker" in set(scenario["method"]):
            out.append("\nReMasker's Block 1 medians run over its 8 numerical tables, not the 12 of the other methods.")
        out.append("")
    return "\n".join(out)


def drift(method: str, pairs: Sequence[tuple[str, int]], new_dir: Callable[[str], Path], old_dir: Path) -> str:
    """Ticket 120: the refit's drift from E236's recorded ``impute_score`` on the same (variant, seed, fold), as
    |E238 - E236| / |E236|, median and max per block; an item without its five finite pairs is named, never dropped."""
    key = f"{P}/baseline/{method}/impute_score"
    found: dict[int, list[float]] = {}
    short: list[str] = []
    for variant, seed in pairs:
        paths = [new_dir(variant) / f"{variant}_s{seed}.csv", old_dir / f"{variant}_s{seed}.csv"]
        frames = [pd.read_csv(path) for path in paths if path.exists()]
        if len(frames) < 2 or any(key not in frame.columns for frame in frames):
            short.append(f"{variant}_s{seed} (no pair)")
            continue
        merged = frames[0][["fold", key]].merge(frames[1][["fold", key]], on="fold", suffixes=("_new", "_old"))
        old = merged[f"{key}_old"].to_numpy(dtype=float)
        relative = np.abs(merged[f"{key}_new"].to_numpy(dtype=float) - old) / np.abs(old)
        finite = relative[np.isfinite(relative)]
        if len(finite) != 5:
            short.append(f"{variant}_s{seed} ({len(finite)} of 5 folds)")
        found.setdefault(block_of(variant), []).extend(finite.tolist())
    out = [f"### Drift of the {method} refits from E236's recorded impute_score (GPU nondeterminism; descriptive)", "",
           f"Relative |E238 − E236| / E236 per (seed, fold); {len(pairs)} items expected.", "",
           "| block | fold pairs | median | max |", "|---|---|---|---|"]
    out += [f"| {block} | {len(values)} | {np.median(values):.2e} | {np.max(values):.2e} |" for block, values in sorted(found.items())]
    out += ["", f"Without five finite fold pairs: {', '.join(short) or 'none'}.", ""]
    return "\n".join(out)


def tally(stage: str) -> None:
    csv_dir = OUT / stage / "csv"
    frames, missing = [], []
    for variant, seed in units():
        path = csv_dir / f"{variant}_s{seed}.csv"
        if not path.exists():
            missing.append(f"{variant} {seed}")
            continue
        frame = pd.read_csv(path)
        if set(frame["method"]) != set(methods_of(stage, variant)) or len(frame) != 5 * 4 * len(methods_of(stage, variant)):
            missing.append(f"{variant} {seed} (incomplete)")
        frames.append(frame)
    if missing:
        print(f"{stage}: {108 - len(missing)}/108 units; read refused until all exist. Missing: " + ", ".join(missing))
        raise SystemExit(3)
    shown = [m for m in STAGES[stage] if m not in ("b2",)] if stage == "preview" else ["remasker", "macode"]
    print(f"## E238 Front 2, {stage} (descriptive, no call)\n")
    print(tally_frame(pd.concat(frames, ignore_index=True), shown))
    method = DRIFT[stage]
    refits = [(v, s) for v, s in units() if method in methods_of(stage, v) and (method == "tabpfn" or block_of(v) == 1)]
    print(drift(method, refits, lambda variant: gpu_root(method, variant), E236_OFFLINE / method))


def input_coverage(root: Path, stage: str = "e252") -> tuple[str, bool]:
    """Per method of E252 or E258, the units whose record and five fills exist: names, headers and folds only, no score."""
    runs = {block: finished_runs(root, arm) for block, arm in B2_ARM.items()}
    wanted: dict[str, int] = {}
    missing: dict[str, list[str]] = {}
    for variant, seed in units_e252() if stage == "e252" else units_e258():
        item = Item(variant, seed, block_of(variant))
        run_dir = runs[item.block].get((variant, seed))
        for method in methods_of(stage, variant)[1:]:  # the truth is the complete sibling
            wanted[method] = wanted.get(method, 0) + 1
            if run_dir is None or not b2_complete(run_dir, item):
                ok = False
            elif method in ("b2", NAIVE):
                ok = True
            else:
                try:
                    directory, record = (e252_files(item, [method], run_dir, root) if stage == "e252" else e258_files(item, [method], root))[method]
                    ok = _folds_complete(record, f"{P}/baseline/{method}/impute_score") and all(
                        method in pd.read_csv(directory / f"{item.name}_fold{k}.csv", nrows=0).columns for k in FOLDS)
                except FileNotFoundError:
                    ok = False
            if not ok:
                missing.setdefault(method, []).append(item.name)
    text = markdown(["method", "units with record and fills / expected"],
                    [[m, f"{n - len(missing.get(m, []))} / {n}"] for m, n in wanted.items()])
    return text + "".join(f"\n\nMissing, {m}: {', '.join(names)}." for m, names in missing.items()), not missing


def coverage_e258(root: Path) -> tuple[str, bool]:
    """E258's inputs, the earlier CSVs its units are checked against, and its finished units; no score is read."""
    text, ready = input_coverage(root, "e258")
    pairs = units_e258()
    earlier = sum(all(path.exists() for path in earlier_csvs(*unit).values()) for unit in pairs)
    ended = sum((E258_OUT / "csv" / f"{v}_s{s}.csv").exists() for v, s in pairs)
    text += f"\n\nE258 units whose E252 or E238 CSVs exist: {earlier} / {len(pairs)}\nE258 units with a CSV: {ended} / {len(pairs)}"
    return text, ready and earlier == ended == len(pairs)


def _unit_problem(path: Path, variant: str, seed: int, stage: str = "e252", without: Sequence[str] = ()) -> str | None:
    """Why a finished unit's CSV cannot be read; every (fold, learner, method) once, but for the methods ``without``, every measure finite."""
    if not path.exists():
        return "missing"
    frame = pd.read_csv(path)
    expected = sorted((k, learner, method) for k in FOLDS for learner in (*LEARNERS, "kmeans") for method in methods_of(stage, variant) if method not in without)
    if (sorted(zip(frame["fold"], frame["learner"], frame["method"])) != expected
            or not ((frame["variant"] == variant) & (frame["seed"] == seed)).all()):
        return "incomplete"
    clusters = frame["learner"] == "kmeans"
    finite = np.isfinite(frame.loc[clusters, "ari"]).all() and np.isfinite(frame.loc[~clusters, ["f1", "prauc"]].to_numpy(dtype=float)).all()
    return None if finite else "a measure is not finite"


def _against_b2(scenario: pd.DataFrame, methods: Sequence[str]) -> str:
    return markdown(["B2 against", "variants", *(f"{learner} {measure}" for learner, measure in MEASURES)],
                    [[EXTERNAL.get(method, method), str(scenario.loc[scenario["method"] == method, "variant"].nunique()),
                      *(_tally_cell(scenario, method, learner, measure, RATIOS) for learner, measure in MEASURES)]
                     for method in methods if method != "b2" and method in set(scenario["method"])])


def tally_e252(csv_dir: Path) -> tuple[str, int]:
    """The report and its exit code: 3, with the coverage only, while one of the 117 units cannot be read."""
    paths = {(v, s): csv_dir / f"{v}_s{s}.csv" for v, s in units_e252()}
    missing = {unit: why for unit, path in paths.items() if (why := _unit_problem(path, *unit))}
    rows = []
    for name in GROUPS.values():
        mine = [unit for unit in paths if GROUPS[level_of(unit[0])] == name]
        rows.append([name, f"{sum(unit not in missing for unit in mine)} / {len(mine)}"])
    out = ["## Coverage", "", markdown(["group", "units"], rows), ""]
    if missing:
        out += [f"**Not read:** {len(paths) - len(missing)} / {len(paths)} units; no score is shown until all exist. Not there: "
                + ", ".join(f"{v} {s} ({why})" for (v, s), why in missing.items()) + "."]
        return "\n".join(out), 3
    read = pd.concat([pd.read_csv(path) for path in paths.values()], ignore_index=True)
    out += ["Median over the group's variants of the mean B2 − method (positive: B2's fill reads better; every measure is "
            "higher-is-better), then B2 better / none / worse by the per-variant Nadeau–Bengio 95% interval over 15 (seed, fold) "
            "pairs at test/train 1/4 · the same at 2/7. Descriptive, no call. ReMasker: numerical tables only, not on MIMIC, so "
            "its medians run over fewer variants.", ""]
    groups = read["variant"].map(lambda v: GROUPS[level_of(v)])
    for name in GROUPS.values():
        scenario = read[groups == name]
        out += [f"## {name} ({scenario['variant'].nunique()} variants)", ""]
        out += [_against_b2(scenario, STAGES["e252"]), ""]
    return "\n".join(out), 0


def tally_e258() -> tuple[str, int]:
    """The report and its exit code: 3, with the coverage only, while a unit or its earlier CSVs cannot be read; 1, naming the
    units, when B2 or the truth does not read as it did."""
    paths = {(v, s): {"e258": E258_OUT / "csv" / f"{v}_s{s}.csv", **earlier_csvs(v, s)} for v, s in units_e258()}
    missing = {unit: whys for unit, looked in paths.items()
               if (whys := [f"{stage} {why}" for stage, path in looked.items() if (why := _unit_problem(path, *unit, stage))])}
    names = [*GROUPS.values(), *sorted({group_of(v) for v, _ in paths} - set(GROUPS.values()))]
    rows = []
    for name in names:
        mine = [unit for unit in paths if group_of(unit[0]) == name]
        rows.append([name, f"{sum(unit not in missing for unit in mine)} / {len(mine)}"])
    out = ["## Coverage", "", markdown(["group", "units"], rows), ""]
    if missing:
        out += [f"**Not read:** {len(paths) - len(missing)} / {len(paths)} units; no score is shown until all exist. Not there: "
                + ", ".join(f"{v} {s} ({', '.join(whys)})" for (v, s), whys in missing.items()) + "."]
        return "\n".join(out), 3
    own: list[pd.DataFrame] = []
    old: list[pd.DataFrame] = []
    gaps: dict[str, float] = {}
    for (v, s), looked in paths.items():
        own.append(pd.read_csv(looked["e258"]))
        for stage, path in looked.items():
            if stage != "e258":
                frame = pd.read_csv(path)
                gaps[f"{v} {s} ({stage})"] = refit_gap(own[-1], frame)
                old.append(frame[~frame["method"].isin(("truth", "b2"))])  # those come once, from E258's own CSV
    if apart := [name for name, gap in gaps.items() if gap > SAME]:
        out += [f"**Not read:** B2 or the truth does not read as in the earlier CSV within {SAME:g}: {', '.join(apart)}."]
        return "\n".join(out), 1
    read = pd.concat([*own, *old], ignore_index=True)
    groups = read["variant"].map(group_of)
    head = [f"{learner} {measure}" for learner, measure in MEASURES]
    out += [f"B2's and the truth's readings, refitted here, equal E238's and E252's stored ones on every unit (largest difference {max(gaps.values()):.1e}; "
            f"the forest's PR-AUC, whose last bits depend on thread order, within {SAME_FOREST_PRAUC:g}).", "",
            "Every measure is higher-is-better. Descriptive, no call. HyperImpute is transductive: it is fitted on the training rows stacked on the "
            "test rows, without the label. GAIN is inductive, as B2 is, and has no fills on MIMIC.", "",
            "# B2 against HyperImpute (transductive) and GAIN (inductive)", "",
            "Median over the group's variants of the mean B2 − method (positive: B2's fill reads better), then B2 better / none / worse over 15 "
            "(seed, fold) pairs a variant by the Nadeau–Bengio 95% interval at test/train 1/4 · the same at 2/7 · the old t (plain t interval, every seed agreeing).", ""]
    for name in names:
        scenario = read[groups == name]
        out += [f"## {name} ({scenario['variant'].nunique()} variants)", "",
                markdown(["B2 against", *head], [[label, *(_tally_cell(scenario, m, *pair, RATIOS, old_t=True) for pair in MEASURES)]
                                                 for m, label in EXTERNAL.items() if m in set(scenario["method"])]), ""]
    out += ["# Every method of E238 and E252 with HyperImpute (transductive) and GAIN (inductive)", "",
            "The method's mean over its variants, seeds and folds, then B2 better / none / worse against it at 1/4. ReMasker has numerical tables "
            "only: where its variants are fewer than B2's, its mean is not comparable with the other means; its counts are paired and stand.", ""]
    for name in names:
        scenario = read[groups == name]
        rows = []
        for m in (m for m in (*STAGES["e252"], *EXTERNAL) if m in set(scenario["method"])):
            mine_rows = scenario[scenario["method"] == m]
            cells = [f"{mine_rows.loc[mine_rows['learner'] == learner, measure].mean():.4f}"
                     + ("" if m == "b2" else " " + _tally_cell(scenario, m, learner, measure).split(" ", 1)[1]) for learner, measure in MEASURES]
            rows.append([EXTERNAL.get(m, m), str(mine_rows["variant"].nunique()), *cells])
        out += [f"## {name}, every method", "", markdown(["method", "variants", *head], rows), ""]
    return "\n".join(out), 0


def coverage_e265(root: Path) -> tuple[str, bool]:
    """E265's inputs per method (there, failed, expected), each absent one by name, and its finished units; no score is read."""
    counts: dict[str, list[int]] = {}
    absent: dict[str, list[str]] = {"FAILED": [], "missing": []}
    for variant, seed in units_e265():
        methods = [m for m in methods_of("e265", variant) if m not in ("truth", NAIVE)]  # the sibling, and refitted in the unit
        whys = e265_sources(Item(variant, seed, 1), methods, root)[2]
        for method in methods:
            count = counts.setdefault(method, [0, 0, 0])
            count[0] += method not in whys
            count[1] += whys.get(method) == "FAILED"
            count[2] += 1
        for method, why in whys.items():
            absent[why].append(f"{method} {variant} {seed}")
    text = markdown(["method", "units with record and fills", "FAILED", "expected"], [[m, *map(str, count)] for m, count in counts.items()])
    text += "".join(f"\n\n{why}: {', '.join(names)}." for why, names in absent.items() if names)
    ended = sum((E265_OUT / "csv" / f"{v}_s{s}.csv").exists() for v, s in units_e265())
    return f"{text}\n\nE265 units with a CSV: {ended} / {len(units_e265())}", not absent["missing"]


def tally_e265(root: Path) -> tuple[str, int]:
    """The report and its exit code: 3, with the coverage only, while a unit that did not lose its B2 run cannot be read."""
    frames: list[pd.DataFrame] = []
    unread: list[str] = []
    failed: list[str] = []
    drifts: list[str] = []
    ended = dict.fromkeys(MECHANISMS, 0)
    for variant, seed in units_e265():
        run_dir, files, absent = e265_sources(Item(variant, seed, 1), methods_of("e265", variant), root)
        failed += [f"{method} {variant} {seed}" for method, why in absent.items() if why == "FAILED"]
        if absent.get("b2") == "FAILED":
            continue
        path = E265_OUT / "csv" / f"{variant}_s{seed}.csv"
        why = f"input missing: {', '.join(gone)}" if (gone := [m for m, w in absent.items() if w == "missing"]) else _unit_problem(
            path, variant, seed, "e265", tuple(absent))
        if why or run_dir is None:
            unread.append(f"{variant} {seed} ({why})")
            continue
        ended[level_of(variant)] += 1
        drifts += [f"{method} {variant} {seed} ({apart:.1e})" for method, apart in classics_drift(files, run_dir).items()]
        frames.append(pd.read_csv(path))
    expected = [level_of(v) for v, _ in units_e265()]
    out = ["## Coverage", "", markdown(["level", "units"], [[name, f"{ended[level]} / {expected.count(level)}"] for level, name in MECHANISMS.items()]), "",
           f"FAILED and left out (a failed b2 loses its unit): {', '.join(failed) or 'none'}.", ""]
    if unread or not frames:
        out += [f"**Not read:** {sum(ended.values())} / {len(expected)} units; no score is shown until all exist or failed. Not there: {', '.join(unread)}."]
        return "\n".join(out), 3
    out += [f"Refitted classics whose impute_score is not the one inside the B2 run at rel {REL:g} (largest absolute difference; {ABS} stops the unit): "
            f"{', '.join(drifts) or 'none'}.", "",
            "Median over the level's variants of the mean B2 − method (positive: B2's fill reads better; every measure is "
            "higher-is-better), then B2 better / none / worse by the per-variant Nadeau–Bengio 95% interval over 15 (seed, fold) "
            "pairs (fewer where an item failed) at test/train 1/4 · the same at 2/7. Descriptive, no call. ReMasker: the 8 numerical tables only, "
            "so under MAR its medians run over fewer variants, and not under censoring.", ""]
    read = pd.concat(frames, ignore_index=True)
    levels = read["variant"].map(level_of)
    for level, name in MECHANISMS.items():
        scenario = read[levels == level]
        out += [f"## {name} ({scenario['variant'].nunique()} variants)", "", _against_b2(scenario, STAGES["e265"]), ""]
    return "\n".join(out), 0


def _nudge(value: object, kind: object, by: float, swap: bool = False) -> object:
    """A number moved by ``by``; a category kept, or with ``swap`` changed ("hi" and "lo" trade, others go unknown)."""
    if kind == NUMERICAL:
        return float(str(value)) + by
    return {"hi": "lo", "lo": "hi"}.get(str(value), "nope") if swap else value


def _expect_failure(label: str, call: Any) -> None:
    try:
        call()
    except ValueError:
        return
    raise AssertionError(f"selftest: {label} was not refused")


def selftest() -> None:
    """Fabricated numerical, mixed and categorical tables through ``fold_unit``: the fold join on a shuffled fill
    file, the coverage assertion, the checks refusing a corrupted fill, ARI 1 for the truth, and the tally."""
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    n = 150
    signal = rng.normal(size=(n, 3))
    label = pd.Series(np.digitize(signal[:, 0] + signal[:, 1], [-0.5, 0.5]), name="class").astype(str)
    shapes = {"numerical": (["a", "b", "c", "d"], []), "mixed": (["a", "b"], ["u", "v"]), "categorical": ([], ["u", "v", "w"])}
    for name, (numerical, categorical) in shapes.items():
        complete = pd.DataFrame({column: signal[:, i % 3] + 0.3 * rng.normal(size=n) for i, column in enumerate(numerical)})
        for i, column in enumerate(categorical):
            complete[column] = np.where(signal[:, i % 2] > 0, "hi", "lo") if i < 2 else rng.choice(["x", "y", "z"], size=n)
        complete["class"] = label
        variant = complete.copy()
        features = [*numerical, *categorical]
        variant[features] = variant[features].mask(rng.random((n, len(features))) < 0.4)
        whole = PreparedDataset(frame=variant, label_column="class", categorical_columns=categorical,
                                numerical_columns=numerical, label_classes=sorted(set(label)), source_path=Path("x"),
                                splits_path=Path("y"), raw_numerical=variant[numerical].copy() if numerical else None)
        fold = build_folds(variant, "class", 5, 7001)[0]
        prepared = fold_scaled(whole, fold)
        truth = truth_frame(complete, prepared)
        test = prepared.frame.drop(columns=["class"]).iloc[np.asarray(fold.test_indices)].reset_index(drop=True)
        rows, columns = np.nonzero(test.isna().to_numpy())
        kinds = [NUMERICAL if test.columns[j] in numerical else CATEGORICAL for j in columns]
        at = truth.to_numpy(dtype=object)[np.asarray(fold.test_indices)[rows], columns]
        actual = [float(np.float32(a)) if kind == NUMERICAL else a for a, kind in zip(at, kinds)]
        order = rng.permutation(len(rows))  # the ledger is not row-major; the join must not care
        ledger = pd.DataFrame({"row": rows, "column": test.columns[columns], "kind": kinds, "population": "induced",
                               "actual": actual, "imputed": [_nudge(a, kind, 0.1) for a, kind in zip(actual, kinds)]}
                              ).iloc[order].reset_index(drop=True)
        train = prepared.frame.drop(columns=["class"]).iloc[np.asarray(fold.train_indices)].reset_index(drop=True)
        naive = mean_mode_baselines(train, numerical, categorical)
        knn = KnnImputer(numerical, categorical, n_neighbors=10)
        mean_mode = MeanModeImputer(numerical, categorical)
        knn.fit(train)
        mean_mode.fit(train)
        fills = fold_fills([knn, mean_mode], test, ledger)

        def score(fill: pd.Series) -> dict[str, float]:
            return dict(score_cells(ledger[KEYS].assign(imputed=fill.tolist()), naive).metrics)

        logged = pd.Series({f"{P}/impute_score": score(ledger["imputed"])["impute_score"],
                            f"{P}/baseline/knn10/impute_score": score(fills["knn10"])["impute_score"],
                            **{f"{P}/baseline/{NAIVE}/{m}": v for m, v in score(fills[NAIVE]).items() if m in ("mae_num_z", "acc_cat")}})
        tabpfn = ledger[KEYS].assign(tabpfn=np.array([_nudge(a, kind, -0.2) for a, kind in zip(ledger["actual"], ledger["kind"])], dtype=object))
        offline = pd.Series({f"{P}/baseline/tabpfn/impute_score": score(tabpfn["tabpfn"])["impute_score"]})
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "f.csv"
            tabpfn.sample(frac=1.0, random_state=1).assign(fold=1)[["fold", *KEYS, "tabpfn"]].to_csv(path, index=False, na_rep="nan")
            table = read_fills(path)
        methods = ("truth", NAIVE, "knn10", "b2", "tabpfn")

        def unit(led: pd.DataFrame = ledger, tab: pd.DataFrame = table) -> list[dict[str, object]]:
            return fold_unit(prepared, complete, fold, led, logged, {"tabpfn": (tab, offline)}, methods, 7001, 3)

        def broken(frame: pd.DataFrame, column: str) -> pd.DataFrame:
            frame = frame.copy()
            frame[column] = [_nudge(frame[column].iloc[0], frame["kind"].iloc[0], 1.0, swap=True), *frame[column].iloc[1:]]
            return frame

        found = pd.DataFrame(unit())
        assert len(found) == 4 * len(methods), name
        assert (found.query("method == 'truth' and learner == 'kmeans'")["ari"] == 1.0).all(), name
        assert found.query("learner != 'kmeans'")[["f1", "prauc"]].notna().all().all(), name
        _expect_failure(f"{name}: a ledger missing a gap", lambda: unit(led=ledger.iloc[1:]))
        _expect_failure(f"{name}: a fill file missing a cell", lambda: unit(tab=table.iloc[1:]))
        _expect_failure(f"{name}: a fill file whose actual is not the truth", lambda: unit(tab=broken(table, "actual")))
        _expect_failure(f"{name}: a corrupted B2 fill", lambda: unit(led=broken(ledger, "imputed")))
        _expect_failure(f"{name}: a corrupted TabPFN fill", lambda: unit(tab=broken(table, "tabpfn")))
        # E252 reads the classics' fills instead of refitting them: the same rows, and the same refusals
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "classics.csv"
            fills.assign(fold=1, knn5="0")[["fold", *KEYS, "knn5", "knn10"]].sample(frac=1.0, random_state=2).to_csv(path, index=False, na_rep="nan")
            stored = read_fills(path)

        def unit_from_files(tab: pd.DataFrame) -> pd.DataFrame:
            files = {"knn10": (tab, logged), "tabpfn": (table, offline)}
            return pd.DataFrame(fold_unit(prepared, complete, fold, ledger, logged, files, methods, 7001, 3))

        order_by = ["learner", "method"]
        pd.testing.assert_frame_equal(unit_from_files(stored).sort_values(order_by, ignore_index=True),
                                      found.sort_values(order_by, ignore_index=True), check_exact=True)
        _expect_failure(f"{name}: a corrupted classic's file", lambda: unit_from_files(broken(stored, "knn10")))
        _expect_failure(f"{name}: a classic's file missing a cell", lambda: unit_from_files(stored.iloc[1:]))
        print(f"selftest {name}: join, coverage, checks and ARI ok", flush=True)
    tallied: list[dict[str, object]] = []
    for v, made_up in enumerate(("t1_60nan", "t2_60nan", "t3_60nan")):
        for seed in SEEDS:
            for k in range(1, 6):
                jitter = 0.001 * ((seed + k) % 3)
                for method, value in (("b2", 0.8 + jitter), ("knn10", 0.7 + jitter * (v + 1)), ("ice", 0.8 + jitter)):
                    tallied += [{"variant": made_up, "seed": seed, "fold": k, "block": 1, "level": "60nan", "method": method,
                              "learner": learner, "f1": value, "prauc": value, "ari": value} for learner in (*LEARNERS, "kmeans")]
    text = tally_frame(pd.DataFrame(tallied), ["knn10", "ice"])
    assert "| knn10 | +0.0990 (3/0/0)" in text and "| ice | +0.0000 (0/3/0)" in text, text
    with tempfile.TemporaryDirectory() as scratch:
        new, old = Path(scratch) / "new", Path(scratch) / "old"
        key = f"{P}/baseline/tabpfn/impute_score"
        for directory, scale in ((new, 1.0), (old, 1.01)):
            directory.mkdir()
            for item in ("wdbc_60nan", "vehicle_60nan", "letter_80nan"):
                values = [0.5 * scale * (k if item != "letter_80nan" else 1) for k in range(1, 6)]
                if item == "vehicle_60nan" and directory == new:
                    values[2] = float("nan")
                pd.DataFrame({"fold": range(1, 6), key: values}).to_csv(directory / f"{item}_s7001.csv", index=False)
        (old / "letter_80nan_s7001.csv").unlink()
        text = drift("tabpfn", [("wdbc_60nan", 7001), ("vehicle_60nan", 7001), ("letter_80nan", 7001)], lambda v: new, old)
    assert "| 1 | 5 | 9.90e-03 | 9.90e-03 |" in text and "| 2 | 4 | 9.90e-03 | 9.90e-03 |" in text, text
    assert "vehicle_60nan_s7001 (4 of 5 folds), letter_80nan_s7001 (no pair)" in text and "3 items expected" in text, text
    print("selftest tally and drift ok")
    _selftest_e252()
    print("selftest e252 ok", flush=True)
    _selftest_e258()
    print("selftest e258 ok", flush=True)
    _selftest_e265()
    print("selftest e265 ok\nselftest passed")


def _selftest_one_unit(root: Path) -> None:
    """One mixed-table unit (no ReMasker) with every input in place: coverage counts it and stops counting what a missing
    piece spoils, and ``run`` hands each fold the ledger, record and fills of its own, writing under E252's root only."""
    here = sys.modules[__name__]
    item = Item("cmc_20nan", 7001, 1)
    run_dir = root / B2_ARMS[1] / item.name / "results" / item.variant / "20261223_000000"
    records = {"classics": run_dir / "metrics" / "raw_fold_metrics.csv", **{m: root / "e238-panel" / m / f"{item.name}.csv" for m in ("tabpfn", "macode")}}
    methods = {"classics": ("knn10", "hgb", "missforest", "ice"), "tabpfn": ("tabpfn",), "macode": ("macode",)}
    ledger = run_dir / "imputation" / "imputation_fold_4_cells.csv"
    for home, names in methods.items():
        fills = root / "e238-panel" / home / "fills"
        for directory in (fills, records[home].parent, ledger.parent):
            directory.mkdir(parents=True, exist_ok=True)
        keys = [f"{P}/baseline/{name}/impute_score" for name in names] + ([f"{P}/impute_score"] if home == "classics" else [])
        pd.DataFrame({"fold": [3, 1, 5, 2, 4], **{key: [0.3, 0.1, 0.5, 0.2, 0.4] for key in keys}}).to_csv(records[home], index=False)
        for k in FOLDS:
            pd.DataFrame({"fold": k, **dict.fromkeys(KEYS, "0"), "kind": NUMERICAL, **dict.fromkeys(names, f"{k}.5")}, index=[0]).to_csv(
                fills / f"{item.name}_fold{k}.csv", index=False)
            (run_dir / "imputation" / f"imputation_fold_{k}_cells.csv").touch()
    for name in ("cv_summary.json", "per_column_imputation.csv"):
        (run_dir / "metrics" / name).touch()
    with patch.object(here, "units_e252", lambda: [(item.variant, item.seed)]):
        text, ready = input_coverage(root)
        assert ready and text.count("| 1 / 1 |") == 8 and "remasker" not in text, text
        for path, spoilt in ((ledger, 8), (records["tabpfn"], 1), (records["classics"], 8), (root / "e238-panel" / "classics" / "fills" / f"{item.name}_fold2.csv", 4)):
            kept = path.read_bytes()
            path.unlink()
            text, ready = input_coverage(root)
            assert not ready and text.count("| 0 / 1 |") == spoilt, (path, text)
            path.write_bytes(kept)
        kept = records["macode"].read_bytes()
        pd.read_csv(records["macode"]).iloc[1:].to_csv(records["macode"], index=False)  # a fold short
        assert "Missing, macode: cmc_20nan_s7001." in input_coverage(root)[0]
        records["macode"].write_bytes(kept)

    calls: list[tuple[float, dict[str, tuple[float, float]], tuple[str, ...]]] = []

    def fake_unit(prepared: object, sibling: object, fold: object, ledger: object, logged: pd.Series,
                  files: Mapping[str, tuple[pd.DataFrame, pd.Series]], methods: tuple[str, ...], seed: int, n_classes: int) -> list[dict[str, object]]:
        assert (fold, ledger, seed, n_classes) == (len(calls) + 1, (run_dir, len(calls) + 1), 7001, 2)
        calls.append((float(logged[f"{P}/impute_score"]), {m: (float(table[m].iloc[0]), float(record[f"{P}/baseline/{m}/impute_score"]))
                                                           for m, (table, record) in files.items()}, methods))
        return [{"method": m} for m in methods]

    whole = argparse.Namespace(frame=pd.DataFrame({"class": [0, 1]}), label_column="class")
    threads = missforest.THREADS
    with (patch.multiple(here, DEFAULT_ROOT=root, E252_OUT=root / "e252", OUT=root / "e238", fold_unit=fake_unit, prepare_dataset=lambda spec: whole,
                         load_complete_sibling=lambda spec: whole.frame, build_folds=lambda *args: range(1, 6), fold_scaled=lambda dataset, fold: dataset,
                         _ledger=lambda run_dir, k: (run_dir, k)), contextlib.redirect_stdout(io.StringIO())):
        run(item.variant, item.seed, "e252")
    missforest.THREADS = threads
    read_from_files = [m for names in methods.values() for m in names]
    assert calls == [(k / 10, dict.fromkeys(read_from_files, (k + 0.5, k / 10)), ("truth", *CLASSICS, "b2", "tabpfn", "macode")) for k in FOLDS], calls
    written = pd.read_csv(root / "e252" / "csv" / f"{item.name}.csv")
    assert len(written) == 5 * 9 and not (root / "e238").exists() and (written["variant"] == item.variant).all(), written

    # the read is refused while the code differs from the commit, whatever the units
    with (patch.multiple(here, E252_OUT=root / "nowhere", provenance=lambda argv: ("# t\n\nRead now, 4 processes.", "not committed")),
          contextlib.redirect_stdout(io.StringIO()) as shown):
        try:
            main(["tally", "e252"])
        except SystemExit as stop:
            assert stop.code == "read refused: not committed" and not shown.getvalue(), stop
        else:
            raise AssertionError("selftest: uncommitted code was not refused")


def _selftest_e252() -> None:
    """The files' roots, what coverage asks of a unit, one pass of ``run``, and the tally on 117 fabricated units whose
    gaps to B2 are set by hand."""
    assert B2_ARM == B2_ARMS  # another arm's own ledgers and record would pass every check
    with tempfile.TemporaryDirectory() as scratch:
        root, run_dir = Path(scratch), Path(scratch) / "run"
        item = Item("letter_marf_60nan", 7001, 3)
        homes = {"tabpfn": "e238-panel/tabpfn", "remasker": "e238-slurm-letter/remasker", "macode": "e238-offline/macode",
                 "hgb": "e238-panel/classics"}
        for home in (*homes.values(), "e238-offline/tabpfn"):
            (root / home / "fills").mkdir(parents=True)
            for k in FOLDS if home != "e238-offline/tabpfn" else (1, 2):  # an unfinished set is never used
                (root / home / "fills" / f"{item.name}_fold{k}.csv").touch()
        records = {m: root / home / f"{item.name}.csv" for m, home in homes.items() if m != "hgb"}
        records["hgb"] = run_dir / "metrics" / "raw_fold_metrics.csv"
        assert e252_files(item, ("truth", NAIVE, "b2", *homes), run_dir, root) == {
            m: (root / home / "fills", records[m]) for m, home in homes.items()}
        try:
            e252_files(Item("letter_marf_60nan", 7002, 3), ["hgb"], run_dir, root)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("selftest: absent fills were not refused")
        text, ready = input_coverage(root)  # no B2 run at all
        assert not ready and "| b2 | 0 / 117 |" in text and "| remasker | 0 / 84 |" in text, text
        _selftest_one_unit(root / "one")

        # 15 differences whose mean is just inside the 1/4 margin, between the two margins, just outside the 2/7 one (t
        # quantile 2.1448, 14 df): none at both ratios, better at 1/4 only, better at both.
        noise = np.tile([-1.0, 1.0, -1.0, 1.0, 0.0], 3)
        quarter, sevenths = (noise.std(ddof=1) * 2.1448 * np.sqrt(1 / 15 + ratio) for ratio in (1 / 4, 2 / 7))
        inside, edge, outside = (0.01 * (noise + mean) for mean in (0.99 * quarter, (quarter + sevenths) / 2, 1.01 * sevenths))
        knn = {"MAR": 0.1, "MIMIC": 0.2, "20nan": 0.3, "40nan": 0.4}
        seen: dict[str, int] = {}
        for variant, seed in units_e252():
            group = GROUPS[level_of(variant)]
            place = [v for v, s in units_e252() if s == seed and GROUPS[level_of(v)] == group].index(variant)
            seen[group] = seen.get(group, 0) + 1
            rows = []
            for k in FOLDS:
                pair = 5 * SEEDS.index(seed) + k - 1
                gap = {"truth": -0.1, "knn10": knn[group], "ice": float(edge[pair]), "hgb": float(outside[pair]), NAIVE: float(inside[pair]), "missforest": 0.01 * (place + 1) ** 2,
                       "tabpfn": {0: 0.05, 1: -0.05, 2: -0.05}.get(place, 0.0)}  # B2 minus the method
                for method in methods_of("e252", variant):
                    for learner in (*LEARNERS, "kmeans"):
                        score = {m: 0.5 - gap.get(method, 0.0) for m in ("f1", "prauc", "ari")}
                        if (method, learner) == ("macode", "mlp"):
                            score["prauc"] = 0.25
                        for absent in (("f1", "prauc") if learner == "kmeans" else ("ari",)):
                            score[absent] = float("nan")
                        rows.append({"variant": variant, "seed": seed, "fold": k, "method": method, "learner": learner, **score})
            pd.DataFrame(rows).to_csv(root / f"{variant}_s{seed}.csv", index=False)
        assert seen == {"MAR": 12, "MIMIC": 9, "20nan": 48, "40nan": 48}
        text, code = tally_e252(root)
        sections = {part.split(" ", 1)[0]: part for part in text.split("\n## ")}
        n = {"MAR": 4, "MIMIC": 3, "20nan": 16, "40nan": 16}
        # medians of 0.01 * i^2 over i = 1..n: (4 + 9) / 2, 4, (64 + 81) / 2
        middle = {"MAR": "+0.0650", "MIMIC": "+0.0400", "20nan": "+0.7250", "40nan": "+0.7250"}
        ties = {"MAR": "-0.0250", "MIMIC": "-0.0500", "20nan": "+0.0000", "40nan": "+0.0000"}

        def line(method: str, count: int, *cells: str) -> str:
            return f"| {method} | {count} | " + " | ".join(cells * 7 if len(cells) == 1 else cells) + " |"

        assert code == 0, text
        for group, m in n.items():
            won, lost, even = f"({m}/0/0)", f"(0/0/{m})", f"+0.0000 (0/{m}/0) · (0/{m}/0)"
            mixed = f"(1/{m - 3}/2)"
            expected = [line("truth", m, f"-0.1000 {lost} · {lost}"), line("knn10", m, f"{knn[group]:+.4f} {won} · {won}"),
                        line("ice", m, f"{edge.mean():+.4f} {won} · (0/{m}/0)"), line("hgb", m, f"{outside.mean():+.4f} {won} · {won}"),
                        line(NAIVE, m, f"{inside.mean():+.4f} (0/{m}/0) · (0/{m}/0)"), line("missforest", m, f"{middle[group]} {won} · {won}"),
                        line("tabpfn", m, f"{ties[group]} {mixed} · {mixed}"),
                        line("macode", m, even, even, even, f"+0.2500 {won} · {won}", even, even, even)]
            if group != "MIMIC":
                r = {"MAR": 4, "20nan": 12, "40nan": 12}[group]
                expected.append(line("remasker", r, f"+0.0000 (0/{r}/0) · (0/{r}/0)"))
            assert f"{group} ({m} variants)" in sections[group], text
            for one in expected:
                assert one in sections[group], (one, sections[group])
        assert "| remasker |" not in sections["MIMIC"] and "| b2 |" not in text, text

        path = root / "mimic-wide-donor_tmatch_20nan_s7002.csv"
        good = pd.read_csv(path)
        for bad, why in ((None, "missing"), (good.iloc[:-1], "incomplete"), (pd.concat([good.iloc[1:], good.iloc[[1]]]), "incomplete"),
                         (good.assign(seed=7001), "incomplete"), (good.assign(variant="mimic-sofa-donor_tmatch_20nan"), "incomplete"),
                         (good.assign(prauc=good["prauc"].where(good.index != 0)), "a measure is not finite")):
            path.unlink()
            if bad is not None:
                bad.to_csv(path, index=False)
            text, code = tally_e252(root)
            assert code == 3 and "| MIMIC | 8 / 9 |" in text and "116 / 117 units" in text, text
            assert f"mimic-wide-donor_tmatch_20nan 7002 ({why})" in text and "+0." not in text and "knn10" not in text, text
            good.to_csv(path, index=False)


def _small_model(learner: str, seed: int, real: Callable[[str, int], Any] = _model) -> Any:
    return real(learner, seed).set_params(**({"n_estimators": 10, "n_jobs": 1} if learner == "forest" else {}))


def _selftest_e258_run(root: Path) -> None:
    """Three fabricated units through the real folds, checks and readers. HyperImpute and GAIN are given the fills and records of
    methods E252 or E238's full stage also reads, so their readings must come out equal to those methods'."""
    here, real_tables = sys.modules[__name__], e238_panel._fake_tables
    donor = "mimic-sofa-donor_tmatch_20nan"

    def tables(rng: np.random.Generator) -> dict[str, tuple[pd.DataFrame, pd.DataFrame | None, list[str], list[str]]]:
        made = real_tables(rng)
        return made | {donor: made["cmc_20nan"]}

    items = {Item("cmc_20nan", 7001, 1): {"hyperimpute": "macode", "gain": "knn10"}, Item(donor, 7002, 4): {"hyperimpute": "macode"},
             Item("vehicle_probit_60nan", 7003, 3): {"hyperimpute": "macode", "gain": "remasker"}}
    with patch.object(e238_panel, "_fake_tables", tables):
        prepared = e238_panel._fabricate(root, {item.block: [item.variant] for item in items})
    complete = {v: t[1] for v, t in tables(np.random.default_rng(0)).items()}
    e252, e258, e238 = root / "e252", root / "e258", root / "e238"
    for item, twins in items.items():
        run_dir = finished_runs(root, B2_ARM[item.block])[(item.variant, item.seed)]
        for method in (m for m in GPU if m in methods_of("e252", item.variant)):  # the panel's records lie apart from its fills
            _, record = e252_files(item, [method], run_dir, root)[method]
            if not record.exists():
                record.write_bytes(e238_panel.record_path(method, item, root).read_bytes())
        for method, twin in twins.items():
            fills, record = e252_files(item, [twin], run_dir, root)[twin]
            home = root / {"gain": "e253-gain"}.get(method, "e260-hyperimpute-mimic" if item.block == 4 else "e242-hyperimpute") / "csv"
            (home / "fills").mkdir(parents=True, exist_ok=True)
            scores = pd.read_csv(record)
            scores.set_axis([c.replace(f"/{twin}/", f"/{method}/") for c in scores.columns], axis=1).to_csv(home / f"{item.name}.csv", index=False)
            for k in FOLDS:
                table = pd.read_csv(fills / f"{item.name}_fold{k}.csv", dtype=str, keep_default_na=False)
                table[["fold", *KEYS, twin]].rename(columns={twin: method}).to_csv(home / "fills" / f"{item.name}_fold{k}.csv", index=False)

    def attempt(item: Item) -> str:
        """What stopped the unit, or "" when it wrote its CSV; a stopped unit writes none."""
        try:
            run(item.variant, item.seed, "e258")
        except (SystemExit, ValueError, FileNotFoundError) as stop:
            assert not list((e258 / "csv").glob(f"{item.name}.*")), stop
            return str(stop)
        return ""

    threads = missforest.THREADS
    with (patch.multiple(here, DEFAULT_ROOT=root, OUT=e238, E252_OUT=e252, E258_OUT=e258, OFFLINE=root / "e238-offline", _model=_small_model,
                         prepare_dataset=lambda spec: prepared[spec.dataset_name], load_complete_sibling=lambda spec: complete[spec.dataset_name],
                         units_e258=lambda: [(item.variant, item.seed) for item in items]), contextlib.redirect_stdout(io.StringIO())):
        for item in items:
            assert "CSV is needed first: missing" in attempt(item)
        for item, twins in items.items():
            stage = "full" if item.block == 3 else "e252"
            run(item.variant, item.seed, stage)
            earlier = earlier_csvs(item.variant, item.seed)
            assert stage in earlier, earlier
            stored = pd.read_csv(earlier[stage])
            if stage == "full":  # the preview refits the classics, which no fabricated record holds: B2's rows stand for theirs
                assert "its preview CSV is needed first: missing" in attempt(item)
                earlier["preview"].parent.mkdir(parents=True)
                pd.concat([stored[stored["method"] == ("truth" if m == "truth" else "b2")].assign(method=m) for m in STAGES["preview"]]).to_csv(
                    earlier["preview"], index=False)
            for stage, path in earlier.items():
                kept, frame = path.read_bytes(), pd.read_csv(path)
                for method, by in (("b2", 1e-6), ("truth", -1e-6)):
                    row = frame.index[(frame["method"] == method) & (frame["learner"] == "mlp") & (frame["fold"] == 2)][0]
                    moved = frame.copy()
                    moved.loc[row, "prauc"] += by
                    moved.to_csv(path, index=False)
                    assert f"fold 2: B2 or the truth reads unlike its {stage} CSV, by up to 1.00e-06" in attempt(item)
                frame.iloc[1:].to_csv(path, index=False)
                assert f"its {stage} CSV is needed first: incomplete" in attempt(item)
                path.write_bytes(kept)
            for method, (fills, record) in e258_files(item, tuple(twins), root).items():
                spoilt = fills / f"{item.name}_fold1.csv"
                kept = spoilt.read_bytes()
                table = pd.read_csv(spoilt, dtype=str, keep_default_na=False)
                first = int(np.flatnonzero(table["kind"] == NUMERICAL)[0])
                table[method] = [str(float(x) + 1.0) if i == first else x for i, x in enumerate(table[method])]
                table.to_csv(spoilt, index=False)
                assert f"{method}: rescored impute_score off its logged value" in attempt(item)
                spoilt.unlink()
                assert "does not hold the five fills" in attempt(item)
                assert f"Missing, {method}: {item.name}." in input_coverage(root, "e258")[0]
                spoilt.write_bytes(kept)
            assert attempt(item) == ""
            found = pd.read_csv(e258 / "csv" / f"{item.name}.csv")
            assert set(found["method"]) == {"truth", "b2", *twins} and len(found) == 5 * 4 * (2 + len(twins))
            order = ["fold", "learner"]
            for method, twin in ({"truth": "truth", "b2": "b2"} | twins).items():
                a, b = (frame.loc[frame["method"] == m, [*order, "f1", "prauc", "ari", "n_cells"]].sort_values(order, ignore_index=True)
                        for frame, m in ((found, method), (stored, twin)))
                pd.testing.assert_frame_equal(a, b, check_exact=True)
        text, ready = coverage_e258(root)
        assert ready and "| b2 | 3 / 3 |" in text and "| hyperimpute | 3 / 3 |" in text and "| gain | 2 / 2 |" in text and "Missing" not in text, text
        assert "CSVs exist: 3 / 3\n" in text and "with a CSV: 3 / 3" in text, text
        for path in (root / "e253-gain" / "csv" / "fills" / "cmc_20nan_s7001_fold3.csv", e258 / "csv" / "cmc_20nan_s7001.csv"):
            kept = path.read_bytes()
            path.unlink()
            assert not coverage_e258(root)[1], path
            path.write_bytes(kept)
        (e238 / "preview" / "csv" / "vehicle_probit_60nan_s7003.csv").unlink()
        text, ready = coverage_e258(root)
        assert not ready and "CSVs exist: 2 / 3\n" in text and "with a CSV: 3 / 3" in text, text
        finished = e258 / "csv" / "cmc_20nan_s7001.csv"
        finished.write_text("kept")
        run("cmc_20nan", 7001, "e258")
        assert finished.read_text() == "kept"  # a finished unit is skipped
    missforest.THREADS = threads


def _selftest_e258_rules() -> None:
    """``refit_gap`` on every measure and on what one side lacks; a cell's pairing and its old t; the exit codes of ``main``."""
    here = sys.modules[__name__]
    one = pd.DataFrame({"fold": 1, "learner": ["mlp", "kmeans"] * 2, "method": ["b2", "b2", "truth", "truth"], "f1": [0.5, np.nan] * 2,
                        "prauc": [0.5, np.nan] * 2, "ari": [np.nan, 0.5] * 2})
    assert refit_gap(one, one.sample(frac=1.0, random_state=0)) == 0.0
    assert np.isclose(refit_gap(one, one.assign(ari=one["ari"] + 0.25)), 0.25)
    for learner, by, wanted in (("forest", 5e-5, 0.0), ("forest", 2e-4, 2e-4), ("logistic", 5e-5, 5e-5)):
        tree = one.replace({"learner": {"mlp": learner}})
        assert np.isclose(refit_gap(tree, tree.assign(prauc=tree["prauc"] + by)), wanted, atol=1e-12)
    assert refit_gap(one, one.iloc[1:]) == refit_gap(one, one.assign(f1=np.nan)) == float("inf")

    # B2 moves far more over the pairs than its gap to the method, so only the right pairing sees the gap; and the third seed
    # disagrees, which only the old t minds: every fold's mean and the pooled interval are above zero
    b2 = np.random.default_rng(0).permutation(15) / 10
    for last, old in ((0.004, "(1/0/0)"), (-0.0001, "(0/1/0)")):
        gap = np.repeat([0.005, 0.005, last], 5) + np.tile([0.0, 0.00001, 0.0, 0.00001, 0.0], 3)
        index = pd.DataFrame([{"variant": "v", "seed": s, "fold": k, "learner": "mlp"} for s, k in product(SEEDS, FOLDS)])
        rows = pd.concat([index.assign(method="b2", f1=b2), index.assign(method="gain", f1=b2 - gap).iloc[::-1]])
        assert _tally_cell(rows, "gain", "mlp", "f1", RATIOS, old_t=True) == f"{gap.mean():+.4f} (1/0/0) · (1/0/0) · {old}"

    def code(*argv: str) -> object:
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                main(list(argv))
            except SystemExit as stop:
                return stop.code
        return None

    with patch.multiple(here, provenance=lambda argv: ("# t\n\nRead now, 4 processes.", ""), tally_e258=lambda: ("", 1)):
        assert code("tally", "e258") == 1
    for e252, e258 in product((True, False), repeat=2):
        with patch.multiple(here, units_e252=lambda: [], input_coverage=lambda root: ("", e252), coverage_e258=lambda root: ("", e258)):
            assert code("coverage") == (0 if e252 and e258 else 3)


def _selftest_e258() -> None:
    """The rules and the unit runs above, then the tally over 225 fabricated units whose gaps to B2 are set by hand."""
    here = sys.modules[__name__]
    _selftest_e258_rules()
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        _selftest_e258_run(root / "run")
        # the three rules apart: HyperImpute between the 1/4 and 2/7 margins (better, none, better), GAIN inside both on the
        # other side (none, none, worse by the old t)
        noise = np.tile([-1.0, 1.0, -1.0, 1.0, 0.0], 3)
        quarter, sevenths = (noise.std(ddof=1) * 2.1448 * np.sqrt(1 / 15 + ratio) for ratio in RATIOS)
        edge, inside = 0.01 * (noise + (quarter + sevenths) / 2), -0.01 * (noise + 0.99 * quarter)
        pairs = units_e258()
        names = list(dict.fromkeys(group_of(v) for v, _ in pairs))
        with patch.multiple(here, OUT=root / "e238", E252_OUT=root / "e252", E258_OUT=root / "e258"):
            for variant, seed in pairs:
                at, n = slice(5 * SEEDS.index(seed), 5 * SEEDS.index(seed) + 5), names.index(group_of(variant)) + 1
                gap: dict[str, Any] = {"hyperimpute": edge[at], "gain": inside[at], "truth": -0.2, "knn10": 0.01 * n, "macode": -0.01 * n, "remasker": 0.1}
                for stage, path in {"e258": root / "e258" / "csv" / f"{variant}_s{seed}.csv", **earlier_csvs(variant, seed)}.items():
                    parts = []
                    for method, learner in product(methods_of(stage, variant), (*LEARNERS, "kmeans")):
                        shown = ("ari",) if learner == "kmeans" else ("f1", "prauc")
                        gap["missforest"] = np.array([0.0, 0.0, 0.0, 0.0, 0.2 if learner == "mlp" else 0.1])  # skewed: a mean, per learner
                        parts.append(pd.DataFrame({"fold": FOLDS, "method": method, "learner": learner,
                                                   **{m: 0.5 - gap.get(method, 0.0) if m in shown else np.nan for m in ("f1", "prauc", "ari")}}))
                    path.parent.mkdir(parents=True, exist_ok=True)
                    pd.concat(parts).assign(variant=variant, seed=seed).to_csv(path, index=False)
            text, code = tally_e258()
            assert code == 0 and "every unit (largest difference 0.0e+00; the forest's PR-AUC" in text, text
            sizes = {"MAR": 4, "MIMIC": 3, "20nan": 16, "40nan": 16, "Block 1 · 60nan": 12, "Block 1 · 80nan": 12, "Block 2 · 60nan": 4,
                     "Block 2 · 80nan": 4, "Block 3 · probit_60nan": 4}
            assert set(names) == set(sizes) and names[:4] == list(GROUPS.values()), names
            numerical = {name: len({v for v, _ in pairs if group_of(v) == name and numerical_only(table_of(v))}) for name in names}
            sections = {part.split("\n", 1)[0]: part.splitlines() for part in text.split("\n## ")}
            for n, name in enumerate(names, start=1):
                m = sizes[name]
                won, even, lost = f"({m}/0/0)", f"(0/{m}/0)", f"(0/0/{m})"
                against, every = sections[f"{name} ({m} variants)"], sections[f"{name}, every method"]
                assert f"| HyperImpute (transductive) | {' | '.join([f'{edge.mean():+.4f} {won} · {even} · {won}'] * 7)} |" in against, against
                expected = {"truth": f"0.7000 {lost}", "b2": "0.5000", "mean_mode": f"0.5000 {even}", "tabpfn": f"0.5000 {even}",
                            "knn10": f"{0.5 - 0.01 * n:.4f} {won}", "macode": f"{0.5 + 0.01 * n:.4f} {lost}",
                            "HyperImpute (transductive)": f"{0.5 - edge.mean():.4f} {won}"}
                if name == "MIMIC":
                    assert not any(line.startswith(("| GAIN", "| remasker")) for line in against + every), every
                else:
                    assert f"| GAIN (inductive) | {' | '.join([f'{inside.mean():+.4f} {even} · {even} · {lost}'] * 7)} |" in against, against
                    expected["GAIN (inductive)"] = f"{0.5 - inside.mean():.4f} {even}"
                for method, cell in expected.items():
                    assert f"| {method} | {m} | {' | '.join([cell] * 7)} |" in every, (method, cell, every)
                skewed = [f"{x} {even}" for x in ("0.4800", "0.4800", "0.4600", "0.4600", "0.4800", "0.4800", "0.4800")]
                assert f"| missforest | {m} | {' | '.join(skewed)} |" in every, every
                if name != "MIMIC":
                    r = numerical[name]
                    assert f"| remasker | {r} | {' | '.join([f'0.4000 ({r}/0/0)'] * 7)} |" in every, every
                assert sum(line.startswith("| ") for line in every) == 1 + (10 if name == "MIMIC" else 12), every  # each method once

            unit = ("letter_60nan", 7002)
            for path, why in ((root / "e258" / "csv" / "letter_60nan_s7002.csv", "e258 missing"), (earlier_csvs(*unit)["full"], "full missing")):
                kept = path.read_bytes()
                path.unlink()
                text, code = tally_e258()
                path.write_bytes(kept)
                assert code == 3 and "224 / 225 units" in text and f"letter_60nan 7002 ({why})" in text and "| Block 2 · 60nan | 11 / 12 |" in text, text
                assert "0.5000" not in text and "+0." not in text and "knn10" not in text, text
            frame = pd.read_csv(path)
            frame.assign(f1=frame["f1"] + 1e-6 * (frame["method"] == "b2")).to_csv(path, index=False)
            text, code = tally_e258()
            assert code == 1 and "within 1e-09: letter_60nan 7002 (full)." in text and "0.5000" not in text and "+0." not in text, text
        with (patch.multiple(here, E258_OUT=root / "nowhere", provenance=lambda argv: ("# t\n\nRead now, 4 processes.", "not committed")),
              contextlib.redirect_stdout(io.StringIO()) as printed):
            try:
                main(["tally", "e258"])
            except SystemExit as stop:
                assert stop.code == "read refused: not committed" and not printed.getvalue(), stop
            else:
                raise AssertionError("selftest: uncommitted code was not refused")


def _selftest_e265_run(root: Path) -> None:
    """Three fabricated units, from the files ticket 132 names, through the real folds, checks and readers: a method given another's
    fills reads as that one does; what stops a unit, what a FAILED item leaves out, and what coverage and the tally say of both."""
    here, real_tables = sys.modules[__name__], e238_panel._fake_tables
    mar, probit, censor = (Item(v, 7001, 1) for v in ("cmc_marf_20nan", "wdbc_probit_60nan", "texture_censor_60nan"))
    items = (mar, probit, censor)

    def tables(rng: np.random.Generator) -> dict[str, tuple[pd.DataFrame, pd.DataFrame | None, list[str], list[str]]]:
        made = real_tables(rng)
        return {mar.variant: made["cmc_20nan"], probit.variant: made["wdbc_20nan"], censor.variant: made["wdbc_20nan"]}

    with patch.object(e238_panel, "_fake_tables", tables):
        prepared = e238_panel._fabricate(root, {1: [item.variant for item in items]})
    complete = {v: t[1] for v, t in tables(np.random.default_rng(0)).items()}
    new = {"classics": "e263-classics", "tabpfn": "e263-tabpfn/tabpfn", "macode": "e263-macode/macode", "remasker": "e263-remasker/remasker",
           "hyperimpute": "e263-hyperimpute/csv", "gain": "e263-gain/csv", "notmiwae_mean": "e263-notmiwae"}
    homes = {mar: {m: home for m, home in new.items() if m not in ("remasker", "notmiwae_mean")}, probit: new,
             censor: {**{m: home for m, home in new.items() if m != "remasker"}, "classics": "e261-classics", "tabpfn": "e261-tabpfn/tabpfn",
                      "notmiwae_mean": "e261-vae"}}
    twins = {"hyperimpute": "macode", "gain": "knn10", "notmiwae_mean": "ice"}  # the method whose fills and scores each is given
    raws = {}
    for item in items:
        run_dir = finished_runs(root, B2_ARM[1])[(item.variant, item.seed)]
        for method, home in homes[item].items():
            twin = twins.get(method, method)
            classic = twin == "classics" or twin in CLASSICS
            fills = fills_dir("knn10" if classic else twin, item, root)
            assert fills is not None
            record = run_dir / "metrics" / "raw_fold_metrics.csv" if classic else e238_panel.record_path(twin, item, root)
            (root / home / "fills").mkdir(parents=True, exist_ok=True)
            scores = pd.read_csv(record)
            scores.set_axis([c.replace(f"/{twin}/", f"/{method}/") for c in scores.columns], axis=1).to_csv(root / home / f"{item.name}.csv", index=False)
            for k in FOLDS:
                table = pd.read_csv(fills / f"{item.name}_fold{k}.csv", dtype=str, keep_default_na=False)
                table.rename(columns={twin: method}).to_csv(root / home / "fills" / f"{item.name}_fold{k}.csv", index=False)
        arm = root / ("e261-b2" if item == censor else "e263-b2")  # moved, so a unit that looked at Block 1's MCAR arm would find nothing
        arm.mkdir(exist_ok=True)
        (root / B2_ARM[1] / item.name).rename(arm / item.name)
        raws[item] = arm / item.name / run_dir.relative_to(root / B2_ARM[1] / item.name) / "metrics" / "raw_fold_metrics.csv"
    out = root / "out"

    def attempt(item: Item) -> tuple[str, str]:
        """What stopped the unit, or "" when it wrote its CSV, and what it printed; a stopped unit writes none."""
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            try:
                run(item.variant, item.seed, "e265")
            except (SystemExit, ValueError) as stop:
                assert not list((out / "csv").glob(f"{item.name}.*")), stop
                return str(stop), printed.getvalue()
        return "", printed.getvalue()

    def queue(name: str, *lines: str) -> None:
        (root / name).mkdir(exist_ok=True)
        (root / name / "progress.log").write_text("".join(f"2026-12-24 01:00:00 -0300 {line}\n" for line in lines))

    threads = missforest.THREADS
    with patch.multiple(here, DEFAULT_ROOT=root, E265_OUT=out, _model=_small_model, prepare_dataset=lambda spec: prepared[spec.dataset_name],
                        load_complete_sibling=lambda spec: complete[spec.dataset_name], units_e265=lambda: [(i.variant, i.seed) for i in items]):
        text, ready = coverage_e265(root)
        assert ready and "| b2 | 3 | 0 | 3 |" in text and "| remasker | 1 | 0 | 1 |" in text and "| notmiwae_mean | 2 | 0 | 2 |" in text, text
        assert "missing" not in text and "with a CSV: 0 / 3" in text, text
        assert tally_e265(root)[1] == 3
        for item in items:
            why, printed = attempt(item)
            assert not why and "left out, FAILED: []; refits beyond rel 1e-06 of the B2 run's: {}" in printed, (why, printed)
            found = pd.read_csv(out / "csv" / f"{item.name}.csv")
            wanted = {"truth", *CLASSICS, "b2", *homes[item]} - {"classics"}
            assert set(found["method"]) == wanted == set(methods_of("e265", item.variant)) and len(found) == 5 * 4 * len(wanted)
            for method, twin in twins.items():
                if method in wanted:
                    a, b = (found.loc[found["method"] == m].drop(columns="method").reset_index(drop=True) for m in (method, twin))
                    pd.testing.assert_frame_equal(a, b, check_exact=True)
            assert not found.loc[found["method"] == "b2", "ari"].equals(found.loc[found["method"] == "truth", "ari"])
        text, code = tally_e265(root)
        assert code == 0 and "| MAR, 20nan | 1 / 1 |" in text and "a failed b2 loses its unit): none." in text and "stops the unit): none." in text, text

        # a fill moved in its file, in any home; and one absent, before and after its queue calls it failed, in the queues' own spelling
        logs = {"tabpfn": ("e263-tabpfn", "tabpfn_cell"), "macode": ("e263-macode", "macode_run"), "remasker": ("e263-remasker", "remasker_run"),
                "notmiwae_mean": ("e263-cpu", "notmiwae")}
        for item, (method, home) in ((item, pair) for item in items for pair in homes[item].items()):
            column = "knn10" if method == "classics" else method
            path, unit_csv = root / home / "fills" / f"{item.name}_fold1.csv", out / "csv" / f"{item.name}.csv"
            kept, finished = path.read_bytes(), unit_csv.read_bytes()
            unit_csv.unlink()
            table = pd.read_csv(path, dtype=str, keep_default_na=False)
            first = int(np.flatnonzero(table["kind"] == NUMERICAL)[0])
            table[column] = [str(float(x) + 1.0) if i == first else x for i, x in enumerate(table[column])]
            table.to_csv(path, index=False)
            assert f"{column}: rescored impute_score off its logged value" in attempt(item)[0], (item, method)
            path.unlink()
            assert f"'{column}': 'missing'" in attempt(item)[0], (item, method)
            log, kind = logs.get(method, ("e263-cpu", method))
            queue(log, f"FAILED {kind}:{item.name}")
            assert set(e265_sources(item, methods_of("e265", item.variant), root)[2].values()) == {"FAILED"}, (item, method)
            (root / log / "progress.log").unlink()
            path.write_bytes(kept)
            unit_csv.write_bytes(finished)
        spoilt = root / new["gain"] / "fills" / f"{mar.name}_fold3.csv"
        kept = spoilt.read_bytes()
        spoilt.unlink()
        queue("e263-cpu", f"FAILED hyperimpute:{mar.name}", f"FAILED gain:{probit.name}", f"start gain:{mar.name}")
        text, ready = coverage_e265(root)
        assert not ready and f"missing: gain {mar.variant} 7001." in text and "FAILED:" not in text, text
        text, code = tally_e265(root)
        assert code == 3 and f"{mar.variant} 7001 (input missing: gain)" in text and "B2 against" not in text and "2 / 3 units" in text, text
        queue("e263-cpu", f"start gain:{mar.name}", f"FAILED gain:{mar.name}")
        text, ready = coverage_e265(root)
        assert ready and "| gain | 2 | 1 | 3 |" in text and f"FAILED: gain {mar.variant} 7001." in text, text
        text, code = tally_e265(root)
        assert code == 3 and f"{mar.variant} 7001 (incomplete)" in text, text  # its CSV still holds the fills now gone
        (out / "csv" / f"{mar.name}.csv").unlink()
        why, printed = attempt(mar)
        assert not why and "left out, FAILED: ['gain']" in printed, (why, printed)
        text, code = tally_e265(root)
        section = text.split("## MAR, 20nan")[1].split("\n## ")[0]
        assert code == 0 and f"loses its unit): gain {mar.variant} 7001." in text and "GAIN" not in section and "GAIN" in text and "HyperImpute" in section, text

        # the refit against the classic inside the B2 run: a near miss is told, a far one stops the unit
        (out / "csv" / f"{probit.name}.csv").unlink()
        kept = raws[probit].read_bytes()
        key = f"{P}/baseline/knn10/impute_score"
        for by, stopped in ((0.01, True), (0.001, False)):
            raws[probit].write_bytes(kept)
            e238_panel._edit_csv(raws[probit], 2, key, by)
            why, printed = attempt(probit)
            assert ("knn10: a refit's score is more than 0.005" in why) == stopped == bool(why) and ("'knn10': 0.00" in printed) != stopped, (why, printed)
        assert f"stops the unit): knn10 {probit.variant} 7001 (1.0e-03)." in tally_e265(root)[0]
        (raws[censor].parent / "cv_summary.json").unlink()
        (out / "csv" / f"{censor.name}.csv").unlink()
        assert "'b2': 'missing'" in attempt(censor)[0]
        queue("e263-b2", f"FAILED {probit.name} config=b2 stage=confirm (slurm 1 medusa4)")
        raws[probit].unlink()
        (out / "csv" / f"{probit.name}.csv").unlink()
        assert "'b2': 'FAILED'" in attempt(probit)[0]
        text, code = tally_e265(root)
        assert code == 3 and f"b2 {probit.variant} 7001" in text and f"{censor.variant} 7001 (input missing: b2)" in text and "1 / 3 units" in text, text
        assert f"{probit.variant} 7001 (" not in text, text
    missforest.THREADS = threads


def _selftest_e265() -> None:
    """The unit runs above, then the tally over 120 fabricated units whose gaps to B2 are set by hand, per level."""
    here = sys.modules[__name__]
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        _selftest_e265_run(root / "run")
        noise = np.tile([-1.0, 1.0, -1.0, 1.0, 0.0], 3)
        quarter, sevenths = (noise.std(ddof=1) * 2.1448 * np.sqrt(1 / 15 + ratio) for ratio in RATIOS)
        edge = 0.01 * (noise + (quarter + sevenths) / 2)  # between the two margins: better at 1/4 only
        levels = list(MECHANISMS)
        for variant, seed in units_e265():
            at, n = 5 * SEEDS.index(seed), levels.index(level_of(variant)) + 1
            gap: dict[str, Any] = {"knn10": 0.1 * n, "tabpfn": -0.01 * n, "ice": edge[at:at + 5], "truth": -0.2, "remasker": 0.05, "notmiwae_mean": 0.3}
            parts = [pd.DataFrame({"fold": FOLDS, "method": method, "learner": learner,
                                   **{m: 0.5 - gap.get(method, 0.0) if (m == "ari") == (learner == "kmeans") else np.nan for m in ("f1", "prauc", "ari")}})
                     for method, learner in product(methods_of("e265", variant), (*LEARNERS, "kmeans"))]
            (root / "csv").mkdir(exist_ok=True)
            pd.concat(parts).assign(variant=variant, seed=seed).to_csv(root / "csv" / f"{variant}_s{seed}.csv", index=False)
        with patch.multiple(here, E265_OUT=root, e265_sources=lambda item, methods, where: (where, {}, {}), classics_drift=lambda files, run_dir: {}):
            text, code = tally_e265(root)
            assert code == 0, text
            for n, (level, name) in enumerate(MECHANISMS.items(), start=1):
                m = 12 if level.startswith("marf") else 8
                section = text.split(f"\n## {name} ({m} variants)")[1].split("\n## ")[0]
                won, even, lost = f"({m}/0/0)", f"(0/{m}/0)", f"(0/0/{m})"
                expected = {"truth": f"-0.2000 {lost} · {lost}", "knn10": f"{0.1 * n:+.4f} {won} · {won}", "tabpfn": f"{-0.01 * n:+.4f} {lost} · {lost}",
                            "ice": f"{edge.mean():+.4f} {won} · {even}",
                            **dict.fromkeys((NAIVE, "hgb", "missforest", "macode", *EXTERNAL.values()), f"+0.0000 {even} · {even}")}
                if m == 8:
                    expected["notmiwae_mean"] = f"+0.3000 {won} · {won}"
                for method, cell in expected.items():
                    assert f"| {method} | {m} | {' | '.join([cell] * 7)} |" in section, (level, method, section)
                assert ("| remasker | 8 | +0.0500 (8/0/0)" in section) == (level != "censor_60nan"), section
                assert section.count("\n| ") == 1 + len(expected) + (level != "censor_60nan"), section
            (root / "csv" / "texture_censor_60nan_s7002.csv").unlink()
            text, code = tally_e265(root)
            assert code == 3 and "119 / 120 units" in text and "texture_censor_60nan 7002 (missing)" in text and "B2 against" not in text, text
        with (patch.multiple(here, E265_OUT=root, provenance=lambda argv: ("# t\n\nRead now, 4 processes.", "not committed")),
              contextlib.redirect_stdout(io.StringIO()) as printed):
            try:
                main(["tally", "e265"])
            except SystemExit as stop:
                assert stop.code == "read refused: not committed" and not printed.getvalue(), stop
            else:
                raise AssertionError("selftest: uncommitted code was not refused")


def main(argv: list[str]) -> None:
    if argv[:1] == ["--selftest"]:
        selftest()
        return
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    listing = commands.add_parser("units")
    listing.add_argument("--stage", choices=tuple(STAGES), default="preview")
    commands.add_parser("coverage").add_argument("--stage", choices=("e265",))  # without it, E252's, then E258's
    one = commands.add_parser("run")
    one.add_argument("variant")
    one.add_argument("seed", type=int)
    one.add_argument("--stage", choices=tuple(STAGES), default="preview")
    one.add_argument("--methods", help=argparse.SUPPRESS)  # comma list, written under <stage>-subset/
    read = commands.add_parser("tally")
    read.add_argument("stage", choices=tuple(STAGES))
    args = parser.parse_args(argv)
    if args.command == "units":
        print("\n".join(f"{variant} {seed}" for variant, seed in {"e252": units_e252, "e258": units_e258, "e265": units_e265}.get(args.stage, units)()))
    elif args.command == "coverage" and args.stage == "e265":
        text, ready = coverage_e265(DEFAULT_ROOT)
        print(text)
        raise SystemExit(0 if ready else 3)
    elif args.command == "coverage":
        inputs, ready = input_coverage(DEFAULT_ROOT)
        ended = [f"{v} {s}" for v, s in units_e252() if (E252_OUT / "csv" / f"{v}_s{s}.csv").exists()]
        print(f"{inputs}\n\nE252 units with a CSV: {len(ended)} / {len(units_e252())}")
        text, ready_e258 = coverage_e258(DEFAULT_ROOT)
        print(f"\n## E258\n\n{text}")
        raise SystemExit(0 if ready and ready_e258 and len(ended) == len(units_e252()) else 3)
    elif args.command == "run":
        only = args.methods.split(",") if args.methods else None
        known = STAGES[args.stage] if args.stage in ("e258", "e265") else (*STAGES["preview"], *STAGES["full"])
        if only is not None and not set(only) <= set(known):
            raise SystemExit(f"unknown method in {args.methods}")
        run(args.variant, args.seed, args.stage, only)
    elif args.stage in ("e252", "e258", "e265"):
        head, refused = provenance(["e238_downstream.py", *argv])
        if refused:
            raise SystemExit(f"read refused: {refused}")
        # the panel's "Read <when> from commit <c>, command <argv>, <n> processes." without its own title and pool size
        origin = head.split("\n\n", 1)[1].rsplit(", ", 1)[0]
        title, (text, code) = (("E252: the short downstream reading on MAR, MIMIC transplants and MCAR 20/40nan (ticket 126)", tally_e252(E252_OUT / "csv"))
                               if args.stage == "e252" else
                               ("E265: the short downstream reading under MAR and MNAR on Block 1's tables (ticket 132)", tally_e265(DEFAULT_ROOT))
                               if args.stage == "e265" else
                               ("E258: the short downstream reading of HyperImpute's (transductive) and GAIN's (inductive) fills (ticket 128)", tally_e258()))
        print(f"# {title}\n\n{origin}.\n\n{text}")
        raise SystemExit(code)
    else:
        tally(args.stage)


if __name__ == "__main__":
    main(sys.argv[1:])

"""E238 Front 1's read (ticket imputation-protocol/120, "Measures and decision rule"), one stage at a time, as Markdown.

    uv run --python 3.11 python -B scripts/explore/e238_read.py macode <1|2|3|4> [--root DIR] [--offline DIR] [--slurm DIR]
    uv run --python 3.11 python -B scripts/explore/e238_read.py remasker <2|3> [...]
    uv run --python 3.11 python -B scripts/explore/e238_read.py notmiwae [...]
    uv run --python 3.11 python -B scripts/explore/e238_read.py check [...]
    uv run --python 3.11 python -B scripts/explore/e238_read.py --selftest

B2 is not retrained: its side is the B2 arm's own runs (``e237-b1-b2``, ``e236-b2-b2``, ``e237-b3-b2``,
``e236-b4-b2``), read on the population E236 reads (``induced``; ``masked`` for the MIMIC natural variants), with its
``dist_score`` from the ledgers. The rival's side is its offline CSV's ``impute/<population>/baseline/<name>/<metric>``,
joined on (seed, fold), and its ``dist_score`` recomputed from its exported fills (``<csv dir>/fills``) with the B2
run's mean/mode per-column distances, as ``report.fold_dist_scores`` computes B2's. ReMasker's ``letter`` items are
read from the SLURM directory only, every other item from ``e238-offline`` only.

Per variant, the Nadeau-Bengio interval on the 15 fold differences B2 - rival (``e236_read.compare``). Calls on
``impute_score`` only: MaCoDE Block 1, a two-sided Wilcoxon over the 12 tables' mean relative gaps, alpha 0.05, a
family of one; Blocks 2-3 and not-MIWAE (``notmiwae_mean``), E236's tally rule (``e236_read.tally_call``); MaCoDE
Block 4 and ``notmiwae_draws`` descriptive. MAE (z) and ``dist_score`` beside, no gate.

Read once per stage (MaCoDE Block 1; MaCoDE Blocks 2-3; MaCoDE Block 4; ReMasker Blocks 2-3; not-MIWAE): until every
item of the stage has its five folds, a B2 run, a matching mean/mode (``offline_mean_mode_check``, rel tol 1e-6), the
protocol flags and a finite impute_score on every fold, only coverage is printed and the exit code is 3. A variant
with a reported problem is read without only once the user names it (``--exclude``, repeatable): it is then listed
under Excluded with its reason, the tally keeps the block's full variant count as n, and the Wilcoxon runs over the
tables left. After the join, a call-bearing variant without its 15 finite fold pairs also stops the read (exit 3). ``check`` runs the mean/mode check on every E238
CSV directory (Front 2's TabPFN and ReMasker Block 1 refits included) and prints no rival score; it exits 1 on a
failing CSV, 3 while an item is not finished, 0 otherwise.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import re
import sys
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import read_fills  # noqa: E402
from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.explore.e236_read import (  # noqa: E402
    BLOCKS,
    DASH,
    PRIMARY,
    SECONDARY,
    SEEDS,
    Across,
    Arm,
    Pair,
    _every,
    _fake_run,
    _group,
    _num,
    _p,
    _pct,
    _subset,
    _tally,
    across,
    attach,
    compare,
    counts,
    grid,
    level_of,
    load_arm,
    numerical_only,
    opponent_call,
    read_offline,
    tally_call,
)
from scripts.explore.offline_mean_mode_check import check  # noqa: E402
from scripts.explore.report import (  # noqa: E402
    DEFAULT_ROOT,
    cells_dist_score,
    finished_runs,
    fold_dist_scores,
    markdown,
    per_column_table,
)

B2_ARMS = {1: "e237-b1-b2", 2: "e236-b2-b2", 3: "e237-b3-b2", 4: "e236-b4-b2"}
STAGES: dict[str, dict[int, tuple[int, ...]]] = {  # method -> block asked -> the blocks of its stage
    "macode": {1: (1,), 2: (2, 3), 3: (2, 3), 4: (4,)},
    "remasker": {2: (2, 3), 3: (2, 3)},
    "notmiwae": {3: (3,)},
}
FILLS = {"macode": ("macode",), "remasker": ("remasker",), "notmiwae": ("notmiwae_mean", "notmiwae_draws")}
LABEL = {"macode": "MaCoDE", "remasker": "ReMasker", "notmiwae_mean": "not-MIWAE (mean fill)",
         "notmiwae_draws": "not-MIWAE (draws fill)", "impute_score": "impute_score", "mae_num_z": "MAE (z)",
         "dist_score": "dist_score"}
CALL = {"supported": "B2 ahead", "refuted": "B2 behind", "mixed": "no call", "no variant": "not evaluable"}
MEASURES = ("impute_score", "mae_num_z", "dist_score")
DOWN_LEVELS = ("60nan", "80nan")
Grids = Mapping[int, Sequence[str]]


def variants(method: str, block: int) -> list[str]:
    """Ticket 120's items for a method on a block, seeds aside."""
    if method == "notmiwae":
        return [f"{table}_probit_60nan" for table in SECONDARY]
    return grid(block, BLOCKS[block])


def item_dir(method: str, variant: str, offline: Path, slurm: Path) -> Path:
    """Where an item's CSV is read: ReMasker's letter items from the SLURM run only, everything else offline only."""
    return slurm / "remasker" if method == "remasker" and table_of(variant) == "letter" else offline / method


def _item_open(path: Path) -> str | None:
    """Why an item is not finished (no CSV, or not folds 1-5), or None."""
    if not path.exists():
        return "missing"
    folds = sorted(pd.read_csv(path, usecols=["fold"])["fold"].astype(int))
    return None if folds == [1, 2, 3, 4, 5] else f"folds {folds}"


def _protocol(frame: pd.DataFrame, method: str) -> str | None:
    """The runner's own flags: fold preprocessing, and the paper's re-mask rule for ReMasker."""
    stem = f"impute/masked/baseline/{FILLS[method][0]}"
    flags = [f"{stem}/fold_preprocessing_fold", *([f"{stem}/remask_paper"] if method == "remasker" else [])]
    off = [flag.rsplit("/", 1)[1] for flag in flags if flag not in frame.columns or (frame[flag] != 1).any()]
    return f"not {', '.join(off)}" if off else None


def _not_finite(frame: pd.DataFrame, method: str, variant: str) -> str | None:
    """Folds whose call-bearing ``impute_score`` is absent or not finite, on the population the read uses; fold
    numbers only, never a value (a diverged fit still exports: ``check_fills`` compares with ``equal_nan``)."""
    population = "masked" if level_of(variant) == "natural" else "induced"
    key = f"impute/{population}/baseline/{FILLS[method][0]}/impute_score"
    if key not in frame.columns:
        return "no impute_score"
    folds = frame.loc[~np.isfinite(frame[key].to_numpy(dtype=float)), "fold"].astype(int).tolist()
    return f"impute_score not finite on folds {folds}" if folds else None


def _csv_problem(frame: pd.DataFrame, method: str, variant: str) -> str | None:
    return _protocol(frame, method) or _not_finite(frame, method, variant)


def variant_of(name: str) -> str:
    """``--exclude`` takes a variant or one of its items (``<variant>_s<seed>``); either excludes the variant."""
    return re.sub(r"_s\d{4}$", "", name)


def mean_mode_problems(directory: Path, wanted: Sequence[str] | None, root: Path) -> dict[str, str]:
    """``offline_mean_mode_check.check`` on a CSV directory against the four B2 arms (variant names are disjoint
    across blocks), restricted to ``wanted`` (None: every CSV there): mismatched and unchecked variants alike."""
    mismatches, unchecked = check(directory, [root / experiment for experiment in B2_ARMS.values()])
    return {v: why for v, why in sorted({**unchecked, **mismatches}.items()) if wanted is None or v in wanted}


def stage_coverage(method: str, block: int, root: Path, offline: Path, slurm: Path, grids: Grids | None = None,
                   exclude: Collection[str] = ()) -> tuple[list[str], bool, set[str]]:
    """Coverage bullets over the whole stage, whether it may be read, and the variants excluded from it.

    Ticket 120: a mismatching CSV is excluded and reported, never silently used; a FAILED item is reported. The user
    names what to exclude (``exclude``, by variant, so a variant's 15 fold pairs stay whole); until every problem is
    named the stage is not read, and a name with nothing found against it is refused."""
    lines, problems, excluded = [], 0, set()
    named = {variant_of(name) for name in exclude}
    in_stage: set[str] = set()
    for stage_block in STAGES[method][block]:
        wanted = list((grids or {}).get(stage_block) or variants(method, stage_block))
        in_stage |= set(wanted)
        runs = finished_runs(root, B2_ARMS[stage_block])
        no_run = [f"{v}_s{s}" for v in wanted for s in SEEDS if (v, s) not in runs]
        opened = {f"{v}_s{s}": why for v in wanted for s in SEEDS
                  if (why := _item_open(item_dir(method, v, offline, slurm) / f"{v}_s{s}.csv"))}
        found: dict[str, tuple[str, str]] = {item: (variant_of(item), "no B2 run") for item in no_run}
        found |= {item: (variant_of(item), why) for item, why in opened.items()}
        lines.append(f"- **Block {stage_block}:** B2 runs (`{B2_ARMS[stage_block]}`) {len(wanted) * len(SEEDS) - len(no_run)} / "
                     f"{len(wanted) * len(SEEDS)}, missing: {', '.join(no_run) or 'none'}. {LABEL[FILLS[method][0]]} items "
                     f"{len(wanted) * len(SEEDS) - len(opened)} / {len(wanted) * len(SEEDS)}, not finished: "
                     + (", ".join(f"{item} ({why})" for item, why in opened.items()) or "none") + ".")
        # No mean/mode value before the stage's items are all in (read once), named exclusions aside.
        checked = not any(variant not in named for variant, _ in found.values())
        if checked:
            directories = sorted({item_dir(method, v, offline, slurm) for v in wanted})
            bad = {v: why for d in directories for v, why in mean_mode_problems(d, wanted, root).items()}
            for v in wanted:
                for s in SEEDS:
                    if f"{v}_s{s}" not in found and (why := _csv_problem(
                            pd.read_csv(item_dir(method, v, offline, slurm) / f"{v}_s{s}.csv"), method, v)):
                        bad.setdefault(f"{v}_s{s}", why)
            found |= {key: (variant_of(key), why) for key, why in bad.items()}
            failing = {key: why for key, why in bad.items() if variant_of(key) not in named}
            lines.append(f"  - mean/mode check (CSV against the B2 run's own, every mean/mode metric, rel tol 1e-6), "
                         f"protocol flags (`fold_preprocessing_fold`{', `remask_paper`' if method == 'remasker' else ''} = 1) "
                         f"and a finite {LABEL[FILLS[method][0]]} impute_score on every fold: "
                         + ("; ".join(f"**{v}**: {why}" for v, why in failing.items()) if failing else
                            "every item not excluded passes."))
        problems += sum(variant not in named for variant, _ in found.values())
        for v in (v for v in wanted if v in named):
            reasons = [f"{key}: {why}" for key, (variant, why) in found.items() if variant == v]
            if reasons:
                excluded.add(v)
                lines.append(f"  - **Excluded** (named by the user; reported, not read): {v}, " + "; ".join(reasons) + ".")
            elif checked:
                problems += 1
                lines.append(f"  - **Exclusion refused:** {v} has nothing found against it; a healthy variant is read.")
    if unknown := sorted(named - in_stage):
        problems += len(unknown)
        lines.append(f"- **Exclusion refused:** not in this stage: {', '.join(unknown)}.")
    if problems:
        lines.append(f"- **NOT READ: {problems} items open, missing or failing a check in this stage.** Ticket 120 reads "
                     "a stage once, after every item has finished; a mismatching CSV is excluded and reported, never "
                     "used, and a FAILED item is not rerun without the user's go. Name what to exclude with --exclude.")
    return lines, not problems, excluded


def unreadable(pairs: Mapping[str, Pair], wanted: Sequence[str]) -> list[str]:
    """Variants a call cannot use: no fold pair, fewer than 15, or a gap that is not finite. Names and counts only."""
    out = []
    for v in wanted:
        if (pair := pairs.get(v)) is None:
            out.append(f"{v} (no fold pair)")
        elif pair.folds < 5 * len(SEEDS):
            out.append(f"{v} ({pair.folds} fold pairs)")
        elif not np.isfinite(pair.gap):
            out.append(f"{v} (gap not finite)")
    return out


def rival_dist(runs: Mapping[int, Path], fills: Path, variant: str, rows: pd.DataFrame, name: str,
               population: str) -> list[float]:
    """The rival's ``dist_score`` per (seed, fold) row from its fills, with each seed's B2 run's mean/mode distances;
    NaN where no fills file or mean/mode row exists (the natural variants, scored on ``masked``, export none)."""
    tables = {seed: per_column_table(run, "induced") for seed, run in runs.items()} if population == "induced" else {}
    out = []
    for seed, fold in zip(rows["seed"].astype(int), rows["fold"].astype(int)):
        path, per_column = fills / f"{variant}_s{seed}_fold{fold}.csv", tables.get(seed)
        score = None
        if per_column is not None and path.exists():
            table = read_fills(path)
            score = cells_dist_score(table[["column", "kind", "actual"]].assign(imputed=table[name]), per_column, fold)
        out.append(float("nan") if score is None else score)
    return out


def gather(method: str, block: int, root: Path, offline: Path, slurm: Path, wanted: Sequence[str]) -> Arm:
    """B2's runs on the block's grid with ``<name>/<metric>`` joined from the rival's CSVs, ``<name>/dist_score`` from
    its fills."""
    arm = load_arm(root, B2_ARMS[block], wanted)
    runs = {(v, s): run for (v, s), run in finished_runs(root, B2_ARMS[block]).items() if v in wanted}
    csvs = {v: frame for v in wanted for v, frame in read_offline(item_dir(method, v, offline, slurm), [v]).items()}
    for name in FILLS[method]:
        arm = attach(arm, csvs, name)
        for v, frame in arm.items():
            population, fills = str(frame["population"].iloc[0]), item_dir(method, v, offline, slurm) / "fills"
            seeds = {int(seed): runs[(v, int(seed))] for seed in frame["seed"].unique()}
            arm[v] = frame.assign(**{f"{name}/dist_score": rival_dist(seeds, fills, v, frame, name, population)})
    return arm


def results(arm: Arm, name: str) -> dict[str, dict[str, Pair]]:
    return {metric: compare(arm, "model", arm, name, metric) for metric in MEASURES}


def _beside_rows(res: Mapping[str, Mapping[str, Pair]], label: str, groups: Sequence[str], key: Callable[[str], object]) -> list[list[str]]:
    return [[label, LABEL[m], str(len(res[m])), _group(res[m], _every, True), *(_group(res[m], key, g) for g in groups)]
            for m in MEASURES]


def _per_table(res: Mapping[str, Mapping[str, Pair]], wanted: Sequence[str]) -> list[list[str]]:
    rows = []
    for table in dict.fromkeys(table_of(v) for v in wanted):
        cells = []
        for metric in MEASURES:
            gaps = [p.gap for v, p in _subset(res[metric], table_of, table).items() if np.isfinite(p.gap)]
            cells.append(_pct(float(np.mean(gaps))) if gaps else DASH)
        rows.append([table, *cells])
    return rows


def _per_variant(res: Mapping[str, Mapping[str, Pair]], wanted: Sequence[str]) -> list[list[str]]:
    rows = []
    for v in wanted:
        score = res["impute_score"].get(v)
        rows.append([v, _num(score.a) if score else DASH, _num(score.b) if score else DASH,
                     *(f"{_pct(p.gap)} ({p.call})" if (p := res[m].get(v)) else DASH for m in MEASURES)])
    return rows


def block1_call(result: Across, name: str) -> str:
    """The Wilcoxon over the 12 tables' mean relative gaps, alpha 0.05, a family of one."""
    return opponent_call(result.p, result.a_ahead, name, "B2")


def render(method: str, block: int, root: Path, offline: Path, slurm: Path, grids: Grids | None = None,
           exclude: Collection[str] = ()) -> tuple[str, bool]:
    """The stage's read for one block as Markdown, and whether it was read; coverage only while the stage is open."""
    wanted = list((grids or {}).get(block) or variants(method, block))
    names = FILLS[method]
    title = (f"# E238 · B2 against {LABEL[names[0]] if method != 'notmiwae' else 'not-MIWAE'}, Block {block} "
             f"(ticket 120; B2 not retrained; a replication on folds already read, not a held-out test)")
    gaps = ("Gap = (B2 − rival) / rival of paired fold means (negative: B2 ahead); better / none / worse = variants "
            "whose Nadeau–Bengio 95% interval (15 fold pairs, test/train 1/4) says better / none / worse for B2.")
    stage = " and ".join(str(b) for b in STAGES[method][block])
    lines, readable, excluded = stage_coverage(method, block, root, offline, slurm, grids, exclude)
    out = [title, gaps, f"## 1. Coverage (stage: {LABEL[names[0]] if method != 'notmiwae' else 'not-MIWAE'} Block{'s' if len(STAGES[method][block]) > 1 else ''} {stage})",
           "\n".join(lines)]
    if not readable:
        return "\n\n".join(out) + "\n", False
    read = [v for v in wanted if v not in excluded]
    arm = gather(method, block, root, offline, slurm, read)
    res = {name: results(arm, name) for name in names}
    # Before any score is printed: a call never runs on a variant it silently lost (compare drops NaN pairs).
    if blocked := unreadable(res[names[0]]["impute_score"], read):
        out[-1] += (f"\n- **NOT READ: {LABEL[names[0]]} impute_score unusable on {', '.join(blocked)}.** Every variant "
                    f"read needs its {5 * len(SEEDS)} fold pairs with a finite gap. The rival's side passed coverage, so "
                    "this is B2's side or the join: --exclude cannot clear it; the user decides.")
        return "\n\n".join(out) + "\n", False
    population = sorted({str(f["population"].iloc[0]) for f in arm.values()})
    extra = [f"- Populations read (B2's, the rival on the same cells): {', '.join(population)}."]
    if excluded:
        extra.append(f"- Excluded from this block: {', '.join(v for v in wanted if v in excluded)}; the calls keep the "
                     f"block's {len(wanted)} variants as n, the Wilcoxon runs over the tables left (both stated below).")
    for name in names:
        thin = [f"{v} ({p.folds if p else 0})" for v in read
                if (p := res[name]["impute_score"].get(v)) is None or p.folds < 5 * len(SEEDS)]
        no_dist = [v for v in read if v not in res[name]["dist_score"]]
        short_dist = [f"{v} ({p.folds})" for v in read if (p := res[name]["dist_score"].get(v)) and p.folds < 5 * len(SEEDS)]
        extra += [f"- {LABEL[name]}: fewer than {5 * len(SEEDS)} fold pairs on impute_score: {', '.join(thin) or 'none'}.",
                  f"- {LABEL[name]} dist_score (from its fills; B2's from its ledgers): **missing** on "
                  f"{', '.join(no_dist) or 'no variant'}; on fewer fold pairs: {', '.join(short_dist) or 'none'}."
                  + (" The natural variants are scored on `masked` and export no fills, so the rival's dist_score "
                     "there is missing by construction." if block == 4 else "")]
    out[-1] += "\n" + "\n".join(extra)

    if block == 4:
        levels = BLOCKS[4][2]
        out += ["## 2. Descriptive, no call (ticket 120, as E236's Block 4): median gap · better / none / worse",
                markdown(["B2 against", "measure", "variants", "all", *levels],
                         [row for name in names for row in _beside_rows(res[name], LABEL[name], levels, level_of)]),
                "- **Caveat:** these tables clip each variable to its 0.5th and 99.5th percentiles over the whole cohort "
                "(`datasets/build_mimic.py`), before any fold exists.\n"
                "- **Caveat:** `gender` and `admission_type` have no real gaps; they are scored only where the "
                "evaluation mask hides them.\n"
                "- Natural variants are read on `masked` (no `induced` cells), tmatch variants on `induced`."]
    else:
        n = len(wanted)
        lines = []
        for name in names:
            pairs = res[name]["impute_score"]
            better, none, worse = counts(pairs)
            if method == "notmiwae" and name == "notmiwae_draws":
                lines.append(f"- B2 against {LABEL[name]} (descriptive, no call): better / none / worse "
                             f"{better} / {none} / {worse} of {len(pairs)} paired ({n} in the block).")
            elif block == 1:
                test = across(pairs, "impute_score")
                lines += [f"- **B2 against {LABEL[name]}: {block1_call(test, LABEL[name]).upper()}**",
                          f"- impute_score: {test.tables} tables, median of the per-table mean gaps {_pct(test.median)}, "
                          f"two-sided Wilcoxon p = {_p(test.p)} (a family of one), B2 ahead: {test.a_ahead}",
                          f"- variants: better {better} / none {none} / worse {worse} of {len(pairs)} paired ({n} in the block)",
                          "- Rule: B2 ahead if p < 0.05 with B2 ahead, behind if p < 0.05 the other way, no call otherwise."]
            else:
                beside = ""
                if block == 3:
                    beside = "; " + ", ".join(f"{level}: {_tally(_subset(pairs, level_of, level))}"
                                              for level in dict.fromkeys(level_of(v) for v in wanted))
                lines.append(f"- **B2 against {LABEL[name]}: {CALL[tally_call(better, worse, n if pairs else 0)].upper()}**, "
                             f"better / none / worse {_tally(pairs)} of {len(pairs)} paired ({n} in the block){beside}")
        if block != 1:
            lines.append(f"- Rule (E236's tally): B2 ahead if better on at least half the {n} variants and worse on at "
                         "most one; behind if worse > better; no call otherwise."
                         + (" Pooled over MAR and MNAR, each family's tally beside." if block == 3 and method != "notmiwae" else "")
                         + (" The draws fill is descriptive." if method == "notmiwae" else ""))
        out += ["## 2. Call (impute_score)", "\n".join(lines)]
        groups = tuple(dict.fromkeys(level_of(v) for v in read))
        out += ["## 3. Beside, descriptive (no gate): median gap · better / none / worse",
                markdown(["B2 against", "measure", "variants", "all", *groups],
                         [row for name in names for row in _beside_rows(res[name], LABEL[name], groups, level_of)])]
    out.append("## 4. Per table: mean relative gap over its variants")
    for name in names:
        out += [f"{LABEL[name]}:", markdown(["table", *(LABEL[m] for m in MEASURES)], _per_table(res[name], read))]
    out.append("## 5. Per variant: paired means on impute_score, gap (Nadeau–Bengio call)")
    for name in names:
        out += [f"{LABEL[name]}:", markdown(["variant", "B2", LABEL[name], *(LABEL[m] for m in MEASURES)],
                                            _per_variant(res[name], read))]
    return "\n\n".join(out) + "\n", True


def check_all(root: Path, offline: Path, slurm: Path) -> tuple[str, int]:
    """Every E238 CSV directory against the B2 arms: items finished, mean/mode and protocol flags. No rival score."""
    down = [f"{t}_{level}" for t in (*PRIMARY, *SECONDARY) for level in DOWN_LEVELS] + [f"{t}_probit_60nan" for t in SECONDARY]
    front1 = {b: variants("macode", b) for b in B2_ARMS}
    remasker = [v for b in (2, 3) for v in front1[b]]
    dirs: dict[str, tuple[Path, list[str], str | None]] = {
        "macode": (offline / "macode", [v for b in B2_ARMS for v in front1[b]], "macode"),
        "remasker": (offline / "remasker", [v for v in remasker if table_of(v) != "letter"], "remasker"),
        "remasker (SLURM, letter)": (slurm / "remasker", [v for v in remasker if table_of(v) == "letter"], "remasker"),
        "notmiwae": (offline / "notmiwae", variants("notmiwae", 3), "notmiwae"),
        "remasker-b1 (Front 2)": (offline / "remasker-b1", [v for v in down if table_of(v) in PRIMARY and numerical_only(table_of(v))], "remasker"),
        "tabpfn (Front 2)": (offline / "tabpfn", down, None),
    }
    out, failing, still_open = ["# E238 mean/mode and protocol check (ticket 120; no rival score is read)"], False, False
    for label, (directory, wanted, method) in dirs.items():
        opened = {f"{v}_s{s}": why for v in wanted for s in SEEDS if (why := _item_open(directory / f"{v}_s{s}.csv"))}
        # Every CSV in the directory, so the SLURM reference item (vehicle_60nan s7001) is checked too.
        bad = mean_mode_problems(directory, None, root) if directory.is_dir() else {}
        if method:
            for v in wanted:
                for s in SEEDS:
                    if f"{v}_s{s}" not in opened and (why := _csv_problem(pd.read_csv(directory / f"{v}_s{s}.csv"), method, v)):
                        bad.setdefault(f"{v}_s{s}", why)
        failing, still_open = failing or bool(bad), still_open or bool(opened)
        out.append(f"- **{label}** (`{directory}`): {len(wanted) * len(SEEDS) - len(opened)} / {len(wanted) * len(SEEDS)} items "
                   f"finished; not finished: {len(opened)}" + (f" ({', '.join(sorted(opened)[:12])}{', …' if len(opened) > 12 else ''})" if opened else "")
                   + "; failing: " + ("; ".join(f"{v}: {why}" for v, why in bad.items()) or "none") + ".")
    return "\n".join(out) + "\n", 1 if failing else 3 if still_open else 0


def _fake_csv(directory: Path, variant: str, seed: int, scores: Mapping[str, float], population: str = "induced",
              shift: float = 0.0, flags: float = 1.0, broken: Mapping[int, float] | None = None) -> None:
    """An offline CSV as the runners write it, its mean/mode equal to ``e236_read._fake_run``'s (rmse shifted by
    ``shift`` on fold 3); every name in ``scores`` scored at that level plus a fold-dependent wobble, the first name's
    impute_score replaced on the folds of ``broken``."""
    directory.mkdir(parents=True, exist_ok=True)
    table = table_of(variant)
    numerical, categorical = table not in ("tic-tac-toe", "splice"), not numerical_only(table)
    rows = []
    for fold in range(1, 6):
        row: dict[str, object] = {"variant": variant, "seed": seed, "fold": fold}
        for pop in {population, "masked"}:
            stem = f"impute/{pop}/baseline"
            row[f"{stem}/mean_mode/impute_score"] = 1.0
            if numerical:
                row[f"{stem}/mean_mode/rmse_num_z"] = (1 + fold / 100 + seed / 1e6) * (1 + (shift if fold == 3 else 0))
                row[f"{stem}/mean_mode/mae_num_z"] = 0.8
            if categorical:
                row[f"{stem}/mean_mode/acc_cat"] = 0.5
            for name, level in scores.items():
                row[f"{stem}/{name}/impute_score"] = level + fold / 1000
                row[f"{stem}/{name}/mae_num_z"] = level
            first = next(iter(scores))
            if broken and fold in broken:
                row[f"{stem}/{first}/impute_score"] = broken[fold]
            row[f"{stem}/{first}/fold_preprocessing_fold"] = flags
            row[f"{stem}/{first}/remask_paper"] = 1.0
        rows.append(row)
    pd.DataFrame(rows).to_csv(directory / f"{variant}_s{seed}.csv", index=False)


def _fake_fills(directory: Path, run: Path, variant: str, seed: int, names: Sequence[str], scale: float = 1.0) -> None:
    """Fills built from a fabricated run's ledgers (each method's guess = the ledger's ``imputed`` times ``scale``)."""
    directory.mkdir(parents=True, exist_ok=True)
    for fold in range(1, 6):
        ledger = pd.read_csv(run / "imputation" / f"imputation_fold_{fold}_cells.csv")
        table = ledger[["column", "kind", "actual"]].assign(fold=fold, row=range(len(ledger)))
        for name in names:
            table[name] = ledger["imputed"] * scale
        table[["fold", "row", "column", "kind", "actual", *names]].to_csv(directory / f"{variant}_s{seed}_fold{fold}.csv", index=False)


def _exit_code(argv: list[str]) -> int | str | None:
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            main(argv)
        except SystemExit as stop:
            return stop.code
    return 0


def selftest() -> None:
    # The tally rule's words (E236's thresholds; n is the block's variant count).
    assert CALL[tally_call(8, 1, 16)] == "B2 ahead" and CALL[tally_call(7, 0, 16)] == "no call"
    assert CALL[tally_call(8, 2, 16)] == "no call" and CALL[tally_call(3, 4, 16)] == "B2 behind"
    assert CALL[tally_call(4, 1, 8)] == "B2 ahead" and CALL[tally_call(2, 1, 4)] == "B2 ahead"  # Block 3; not-MIWAE
    assert CALL[tally_call(1, 0, 4)] == "no call" and CALL[tally_call(2, 2, 4)] == "no call"
    # Block 1: six tables one way give the exact two-sided p 2/64 < 0.05; five give 2/32, no call.
    six = {f"t{i}_60nan": Pair(1.0, 1.0, -0.01 * (i + 1), "none", 15, SEEDS) for i in range(6)}
    assert block1_call(across(six, "impute_score"), "MaCoDE") == "B2 ahead of MaCoDE"
    flipped = {k: Pair(1.0, 1.0, -p.gap, "none", 15, SEEDS) for k, p in six.items()}
    assert block1_call(across(flipped, "impute_score"), "MaCoDE") == "B2 behind MaCoDE"
    assert block1_call(across(dict(list(six.items())[:5]), "impute_score"), "MaCoDE") == "no call"
    assert variants("notmiwae", 3) == [f"{t}_probit_60nan" for t in SECONDARY]
    assert len(variants("macode", 1)) == 48 and len(variants("macode", 2)) == 16 and len(variants("macode", 4)) == 6

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        offline, slurm = root / "e238-offline", root / "e238-slurm-letter"
        args = ["--root", str(root), "--offline", str(offline), "--slurm", str(slurm)]
        # Block 1 with six numerical tables at one level: B2 at 0.70, MaCoDE at 0.80, so B2 better everywhere.
        tables1 = ("wdbc", "segment", "texture", "diabetes", "wall-robot-navigation", "climate-model-simulation-crashes")
        g1 = [f"{t}_60nan" for t in tables1]
        for v in g1:
            for s in SEEDS:
                _fake_run(root, B2_ARMS[1], v, s, 0.70, ledgers=v == "wdbc_60nan")
                if (v, s) != ("texture_60nan", 7003):
                    _fake_csv(offline / "macode", v, s, {"macode": 0.80})
        text, complete = render("macode", 1, root, offline, slurm, {1: g1})
        assert not complete and "texture_60nan_s7003 (missing)" in text and "NOT READ: 1 items" in text, text
        assert "## 2." not in text and "mean/mode check" not in text, text  # nothing read before the stage is in
        _fake_csv(offline / "macode", "texture_60nan", 7003, {"macode": 0.80}, shift=0.01)
        text, complete = render("macode", 1, root, offline, slurm, {1: g1})
        assert not complete and "**texture_60nan**: " in text and "seed 7003 fold 3" in text and "## 2." not in text, text
        _fake_csv(offline / "macode", "texture_60nan", 7003, {"macode": 0.80}, flags=0.0)
        text, complete = render("macode", 1, root, offline, slurm, {1: g1})
        assert not complete and "**texture_60nan_s7003**: not fold_preprocessing_fold" in text, text
        _fake_csv(offline / "macode", "texture_60nan", 7003, {"macode": 0.80})
        # The rival's dist_score from fills equals report.fold_dist_scores on the same cells.
        b2_run = finished_runs(root, B2_ARMS[1])[("wdbc_60nan", 7001)]
        for s in SEEDS:
            _fake_fills(offline / "macode" / "fills", finished_runs(root, B2_ARMS[1])[("wdbc_60nan", s)], "wdbc_60nan", s, ["macode"])
        frame = pd.DataFrame({"seed": 7001, "fold": [1, 2, 3, 4, 5]})
        mine = rival_dist({7001: b2_run}, offline / "macode" / "fills", "wdbc_60nan", frame, "macode", "induced")
        theirs = fold_dist_scores(b2_run, "induced")
        assert mine == [theirs[f] for f in range(1, 6)] and all(np.isfinite(mine)), (mine, theirs)
        text, complete = render("macode", 1, root, offline, slurm, {1: g1})
        assert complete, text
        for needle in ("**B2 against MaCoDE: B2 AHEAD OF MACODE**", "two-sided Wilcoxon p = 0.0312",
                       "better 6 / none 0 / worse 0 of 6 paired",
                       "dist_score (from its fills; B2's from its ledgers): **missing** on segment_60nan", "| wdbc_60nan | 0.",
                       "+0.0% (none)", "## 4. Per table", "every item not excluded passes"):
            assert needle in text, needle
        # A rival score that is not finite stops the stage before any score is printed: all NaN, one NaN, one inf.
        for value, folds in ((float("nan"), [1, 2, 3, 4, 5]), (float("nan"), [2]), (float("inf"), [2])):
            _fake_csv(offline / "macode", "texture_60nan", 7002, {"macode": 0.80}, broken={f: value for f in folds})
            text, complete = render("macode", 1, root, offline, slurm, {1: g1})
            assert not complete and f"**texture_60nan_s7002**: impute_score not finite on folds {folds}" in text, text
            assert "## 2." not in text and "0.80" not in text and "NOT READ: 1 items" in text, text
        # Named by the user: excluded and reported with its reason; n stays 6, the Wilcoxon runs on the 5 tables left.
        text, complete = render("macode", 1, root, offline, slurm, {1: g1}, ["texture_60nan_s7002"])
        assert complete and ("**Excluded** (named by the user; reported, not read): texture_60nan, texture_60nan_s7002: "
                             "impute_score not finite on folds [2]") in text, text
        assert "impute_score: 5 tables" in text and "of 5 paired (6 in the block)" in text and "NO CALL" in text, text
        assert "| texture_60nan |" not in text, text
        text, complete = render("macode", 1, root, offline, slurm, {1: g1}, ["wdbc_60nan"])
        assert not complete and "**Exclusion refused:** wdbc_60nan" in text and "## 2." not in text, text
        text, complete = render("macode", 1, root, offline, slurm, {1: g1}, ["texture_60nan", "letter_60nan"])
        assert not complete and "not in this stage: letter_60nan" in text and "## 2." not in text, text
        _fake_csv(offline / "macode", "texture_60nan", 7002, {"macode": 0.80})
        # The gate after gather (B2's side can lose folds too): no pair, a thin variant, a gap that is not finite.
        whole = Pair(1.0, 1.0, 0.0, "none", 15, SEEDS)
        odd = {"a": whole, "b": Pair(1.0, 1.0, 0.0, "none", 14, SEEDS), "c": Pair(1.0, float("inf"), float("nan"), "none", 15, SEEDS)}
        assert unreadable(odd, ["a", "b", "c", "d"]) == ["b (14 fold pairs)", "c (gap not finite)", "d (no fold pair)"]
        assert _exit_code(["macode", "1", *args]) == 3  # the real grid (48 variants) is open here

        # MaCoDE Blocks 2-3 are one stage: Block 2 complete is not read while a Block 3 item is open.
        g2, g3 = ["pendigits_20nan", "vehicle_20nan"], ["vehicle_marf_60nan", "vehicle_probit_60nan"]
        for block, g in ((2, g2), (3, g3)):
            for v in g:
                for s in SEEDS:
                    _fake_run(root, B2_ARMS[block], v, s, 0.70)
                    if (v, s) != ("vehicle_probit_60nan", 7002):
                        _fake_csv(offline / "macode", v, s, {"macode": 0.80 if v != "vehicle_marf_60nan" else 0.60})
        text, complete = render("macode", 2, root, offline, slurm, {2: g2, 3: g3})
        assert not complete and "vehicle_probit_60nan_s7002 (missing)" in text and "## 2." not in text, text
        _fake_csv(offline / "macode", "vehicle_probit_60nan", 7002, {"macode": 0.80})
        text, complete = render("macode", 2, root, offline, slurm, {2: g2, 3: g3})
        assert complete and "**B2 against MaCoDE: B2 AHEAD**, better / none / worse 2 / 0 / 0 of 2 paired (2 in the block)" in text, text
        text, complete = render("macode", 3, root, offline, slurm, {2: g2, 3: g3})
        assert complete and "**B2 against MaCoDE: B2 AHEAD**, better / none / worse 1 / 0 / 1" in text, text  # half better, one worse
        assert "marf_60nan: 0 / 0 / 1, probit_60nan: 1 / 0 / 0" in text, text

        # ReMasker: letter only from the SLURM directory; the offline copy of a letter item is not read.
        g2r = ["letter_20nan", "vehicle_20nan"]
        for v in g2r:
            for s in SEEDS:
                _fake_run(root, B2_ARMS[2], v, s, 0.70) if v == "letter_20nan" else None
                _fake_csv(offline / "remasker", v, s, {"remasker": 0.90 if v == "letter_20nan" else 0.703})
        for v in g3:
            for s in SEEDS:
                _fake_csv(offline / "remasker", v, s, {"remasker": 0.90})
        text, complete = render("remasker", 2, root, offline, slurm, {2: g2r, 3: g3})
        assert not complete and "letter_20nan_s7001 (missing)" in text, text
        for s in SEEDS:
            _fake_csv(slurm / "remasker", "letter_20nan", s, {"remasker": 0.50})
        text, complete = render("remasker", 2, root, offline, slurm, {2: g2r, 3: g3})
        assert complete and "| letter_20nan | " in text and "(worse)" in text, text  # 0.50 from SLURM, not 0.90 offline
        assert "**B2 against ReMasker: B2 BEHIND**, better / none / worse 0 / 1 / 1" in text, text  # vehicle level, letter worse

        # not-MIWAE: the call on the mean fill, the draws fill beside and descriptive.
        g3n = ["vehicle_probit_60nan", "pendigits_probit_60nan"]
        for s in SEEDS:
            _fake_run(root, B2_ARMS[3], "pendigits_probit_60nan", s, 0.70)
        for v in g3n:
            for s in SEEDS:
                _fake_csv(offline / "notmiwae", v, s, {"notmiwae_mean": 0.80, "notmiwae_draws": 0.60})
        text, complete = render("notmiwae", 3, root, offline, slurm, {3: g3n})
        assert complete and "**B2 against not-MIWAE (mean fill): B2 AHEAD**, better / none / worse 2 / 0 / 0" in text, text
        assert "- B2 against not-MIWAE (draws fill) (descriptive, no call): better / none / worse 0 / 0 / 2" in text, text

        # Block 4: descriptive, natural variants on masked with no rival dist_score.
        g4 = ["mimic-sofa_natural", "mimic-sofa-donor_tmatch_20nan"]
        for v in g4:
            population = "masked" if level_of(v) == "natural" else "induced"
            for s in SEEDS:
                _fake_run(root, B2_ARMS[4], v, s, 0.70, ledgers=True, population=population)
                _fake_csv(offline / "macode", v, s, {"macode": 0.75}, population=population)
                if population == "induced":
                    _fake_fills(offline / "macode" / "fills", finished_runs(root, B2_ARMS[4])[(v, s)], v, s, ["macode"], 1.5)
        text, complete = render("macode", 4, root, offline, slurm, {4: g4})
        assert complete and "**missing** on mimic-sofa_natural;" in text and "0.5th and 99.5th" in text, text
        assert "Populations read (B2's, the rival on the same cells): induced, masked." in text, text
        for word in ("## 2. Call", "AHEAD", "BEHIND", "Wilcoxon", "NO CALL"):
            assert word not in text, word
        # check: prints no rival score, and exits 3 while the real grid is open.
        report, code = check_all(root, offline, slurm)
        assert code == 3 and "0.80" not in report and "**macode**" in report, report
        assert _exit_code(["check", *args]) == 3 and _exit_code(["remasker", "4", *args]) == 2
        _fake_csv(offline / "macode", "wdbc_60nan", 7002, {"macode": 0.80}, shift=0.01)  # a mismatch beats open items
        report, code = check_all(root, offline, slurm)
        assert code == 1 and "wdbc_60nan: e237-b1-b2/induced seed 7002 fold 3" in report, report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", nargs="?", choices=(*STAGES, "check"))
    parser.add_argument("block", nargs="?", type=int)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="where the B2 arms live")
    parser.add_argument("--offline", type=Path, help="default <root>/e238-offline")
    parser.add_argument("--slurm", type=Path, help="default <root>/e238-slurm-letter (ReMasker's letter items)")
    parser.add_argument("--exclude", action="append", default=[], metavar="VARIANT",
                        help="a variant (or <variant>_s<seed>) the user excludes after its problem was reported; repeatable")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    if args.method is None:
        parser.error("a method (macode, remasker, notmiwae), check, or --selftest")
    offline, slurm = args.offline or args.root / "e238-offline", args.slurm or args.root / "e238-slurm-letter"
    if args.method == "check":
        text, code = check_all(args.root, offline, slurm)
        print(text, end="")
        sys.exit(code)
    block = 3 if args.method == "notmiwae" and args.block is None else args.block
    if block not in STAGES[args.method]:
        parser.error(f"{args.method} reads block {' or '.join(map(str, STAGES[args.method]))}")
    text, complete = render(args.method, block, args.root, offline, slurm, exclude=args.exclude)
    print(text, end="")
    if not complete:
        sys.exit(3)  # coverage only: the stage is still open (argparse errors exit 2)


if __name__ == "__main__":
    main()

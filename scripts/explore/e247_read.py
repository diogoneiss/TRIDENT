"""E247's and E248's reads (ticket imputation-protocol/125): the MIMIC transplants, and B2's epoch kept by ``sw_score``.

    uv run --no-sync --python 3.11 python -B scripts/explore/e247_read.py e247 coverage [--root DIR]
    uv run --no-sync --python 3.11 python -B scripts/explore/e247_read.py e247 read [--root DIR] > docs/reports/e247-read.md
    uv run --no-sync --python 3.11 python -B scripts/explore/e247_read.py e248 coverage [--root DIR]
    uv run --no-sync --python 3.11 python -B scripts/explore/e247_read.py e248 read [--root DIR] > docs/reports/e248-read.md
    uv run --no-sync --python 3.11 python -B scripts/explore/e247_read.py --selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set. ``coverage`` looks at names, headers, fold columns and
configurations, never at a score, and exits 3 while anything of the study asked is missing; ``read`` then prints that
coverage alone. ``read`` also refuses while this file or the tracked code under ``scripts/`` and ``src/`` differs from
the commit, and prints no score (exit 1) when a check fails. ``PANEL_PROCESSES`` (default 8 here) worker processes, one
BLAS thread each. Every score is lower-is-better, on the induced cells of the test folds, 15 (seed, fold) pairs.

E247, descriptive, no call: ``tmatch - trand`` and ``trand - mcar`` by fold for the ``impute_score`` of B2, TabPFN v2,
``bar`` and ``strong_live`` (each run's best member, which may differ between variants) and for B2's gap to the last
three (B2 - opponent, in score units). Checks: the nine live baselines are finite on every fold (a mean that skips one
would choose the member on fewer folds), TabPFN v2's mean/mode equals the B2 runs' (rel 1e-6), and the three
variants of a donor table have the same rows (aligned with its complete table) in each test fold, the runs' own.

E248: B2 with the epoch kept by ``sw_score`` on masked observed cells (``e248-sw``) against the epoch of the lowest loss
(``e237-b1-b2``), 24 variants. ``sw_score`` and ``dist_score`` come from ``e238_panel.item_unit`` on each run's ledgers,
``impute_score`` from the run, its ledger's rescore gated as E238 gates a fill: beyond 0.005 the read refuses, beyond rel
1e-6 the fold is listed. Nadeau-Bengio 1/4 carries the call.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")
    os.environ.setdefault("PANEL_PROCESSES", "8")  # read by e238_panel as it is imported

import argparse  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.explore.e236_read import (  # noqa: E402
    PRIMARY, SEEDS, Arm, Pair, _fake_offline, _fake_run, _num, _p, _pct, _subset, _tally, across, attach, compare, last_status,
    level_of, load_arm, read_offline, tabpfn_mismatches,
)
from scripts.explore.e238_panel import (  # noqa: E402
    CLASSICS, FOLDS, PROCESSES, Item, Task, _edit_csv, _edit_ledger, _fabricate, _folds_complete, b2_complete, gate, load, provenance,
    read_ledger, rebuild_problem, record_path, run_items,
)
from scripts.explore.e241_read import RULES  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.training.data import build_folds, load_complete_sibling  # noqa: E402
from src.training.types import DatasetSpec, PreparedDataset  # noqa: E402

DONORS = ("mimic-sofa-donor", "mimic-cardio-donor", "mimic-wide-donor")
CUTS = ("tmatch", "trand", "mcar")
B2_RUNS = {"tmatch": "e236-b4-b2", "trand": "e247-b2", "mcar": "e247-b2"}
TABPFN = "e247-tabpfn/tabpfn"
TABPFN_KEY = "impute/induced/baseline/tabpfn/impute_score"
SOURCES = {"B2": "model", "TabPFN v2": "tabpfn", "bar": "bar", "strong_live": "strong_live"}
LIVE = [f"impute/induced/baseline/{name}/impute_score" for name in CLASSICS]
QUANTITIES = (*SOURCES, *(f"B2 − {name}" for name in SOURCES if name != "B2"))
CONTRASTS = (("tmatch", "trand"), ("trand", "mcar"))
WORD = {"better": "lower", "none": "no difference", "worse": "higher"}  # RULES speak of A in A - B

SW, LOSS = "e248-sw", "e237-b1-b2"
E248_VARIANTS = tuple(f"{table}_{level}" for table in PRIMARY for level in ("60nan", "80nan"))
SELECTOR = {SW: {"DECODE_CHECKPOINT": "masked", "DECODE_METRIC": "sw_score"}, LOSS: {"DECODE_CHECKPOINT": "loss"}}
MEASURES = ("sw_score", "impute_score", "dist_score")
KEPT, LOWEST = "decode/masked_checkpoint_epoch", "decode/loss_checkpoint_epoch"

INTERVALS = ("NB: Nadeau–Bengio 95% interval over the 15 (seed, fold) pairs at that test/train ratio; old t: the plain t interval with "
             "every seed agreeing. Lower is better for every score here.")


def variant_of(donor: str, cut: str) -> str:
    return f"{donor}_{cut}_20nan"


def paired(a: pd.DataFrame, left: str, b: pd.DataFrame, right: str) -> pd.DataFrame:
    """One row per (seed, fold): ``a``, ``b`` and ``diff`` = a - b."""
    x = a[["seed", "fold", left]].rename(columns={left: "a"})
    y = b[["seed", "fold", right]].rename(columns={right: "b"})
    both = x.merge(y, on=["seed", "fold"], validate="one_to_one")
    assert len(both) == len(a) == len(b)
    return both.assign(diff=both["a"] - both["b"])


def contrast(folds: pd.DataFrame) -> str:
    """Mean difference, its interval at 1/4, and the reading at 1/4, at 2/7 and by the old t."""
    mean, low, high = nadeau_bengio_interval(folds["diff"])
    return f"{mean:+.4f} [{low:+.4f}, {high:+.4f}] · " + " / ".join(WORD[judge(folds)] for judge in RULES.values())


def _coverage(rows: list[tuple[str, int, list[str]]]) -> tuple[str, bool]:
    """(source, expected, missing) as a table; whether nothing is missing."""
    text = markdown(["source", "found / expected", "missing"],
                    [[name, f"{n - len(missing)} / {n}", ", ".join(missing) or "none"] for name, n, missing in rows])
    return text, not any(missing for _, _, missing in rows)


def _absent_runs(root: Path, experiment: str, items: Sequence[Item], why: Callable[[Path], str | None] = lambda run: None) -> list[str]:
    """The items without a complete run (five folds, ledgers, per-column table), whose last status is not an end (a rerun
    in progress or FAILED beside an older run), or whose run ``why`` faults."""
    runs, status, absent = finished_runs(root, experiment), last_status(root, experiment), []
    for item in items:
        run = runs.get((item.variant, item.seed))
        if run is None or not b2_complete(run, item):
            absent.append(item.name + (" (FAILED)" if status.get(item.name) == "FAILED" else ""))
        elif status.get(item.name, "done") != "done":
            absent.append(f"{item.name} (a complete run, but last status {status[item.name]})")
        elif fault := why(run):
            absent.append(f"{item.name} ({fault})")
    return absent


# ---------------------------------------------------------------- E247

def _items(cuts: Sequence[str]) -> list[Item]:
    return [Item(variant_of(donor, cut), seed, 4) for donor in DONORS for cut in cuts for seed in SEEDS]


def coverage_e247(root: Path) -> tuple[str, bool]:
    old, new = _items(CUTS[:1]), _items(CUTS[1:])

    def no_baseline(run: Path) -> str | None:
        header = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv", nrows=0).columns
        return None if set(LIVE) <= set(header) else "a live baseline has no column"

    def csvs(items: Sequence[Item], path: Callable[[Item], Path]) -> list[str]:
        return [path(i).stem for i in items if not _folds_complete(path(i), TABPFN_KEY)]

    return _coverage([
        (f"B2, tmatch (`{B2_RUNS['tmatch']}`)", len(old), _absent_runs(root, B2_RUNS["tmatch"], old, no_baseline)),
        (f"B2, trand and mcar (`{B2_RUNS['trand']}`)", len(new), _absent_runs(root, B2_RUNS["trand"], new, no_baseline)),
        ("TabPFN v2, tmatch (E236's CSVs)", len(old), csvs(old, lambda i: record_path("tabpfn", i, root))),
        (f"TabPFN v2, trand and mcar (`{TABPFN}`)", len(new), csvs(new, lambda i: root / TABPFN / f"{i.name}.csv")),
        (f"TabPFN v2 PM, tmatch (`{TABPFN}`)", len(old), csvs(old, lambda i: root / TABPFN / f"{i.name}_ctx20.csv"))])


def row_problems(donor: str, runs: Mapping[tuple[str, int], Path]) -> list[str]:
    """Whether a donor table's three variants hold the same rows, in the same test folds, and those are the runs' folds."""
    found: list[str] = []
    reference: dict[tuple[int, int], np.ndarray] = {}
    for variant in (variant_of(donor, cut) for cut in CUTS):
        try:
            if load_complete_sibling(DatasetSpec.from_name(variant, None)) is None:
                found.append(f"{variant}: no complete table to align its rows with")
        except ValueError as error:
            found.append(str(error))
        whole = load(variant)
        features = whole.frame.drop(columns=[whole.label_column])
        for seed in SEEDS:
            for k, split in enumerate(build_folds(whole.frame, whole.label_column, 5, seed), start=1):
                rows = np.asarray(split.test_indices)
                if not np.array_equal(reference.setdefault((seed, k), rows), rows):
                    found.append(f"{variant} seed {seed} fold {k}: test rows differ from {variant_of(donor, CUTS[0])}'s")
                cells = read_ledger(runs[variant, seed], k, "induced")
                if why := rebuild_problem(features.iloc[rows].reset_index(drop=True), cells, "induced", whole.numerical_columns):
                    found.append(f"{variant} seed {seed} fold {k}: {why}")
    return found


def quantities(frame: pd.DataFrame) -> pd.DataFrame:
    """seed, fold and one column per quantity of ``QUANTITIES`` (and the PM arm where the frame has it)."""
    out = frame[["seed", "fold"]].assign(**{name: frame[f"{source}/impute_score"] for name, source in SOURCES.items()})
    out = out.assign(**{f"B2 − {name}": out["B2"] - out[name] for name in SOURCES if name != "B2"})
    return out.assign(PM=frame["tabpfn_pm/impute_score"]) if "tabpfn_pm/impute_score" in frame.columns else out


def read_e247(root: Path, header: str, processes: int) -> tuple[str, int]:
    text, complete = coverage_e247(root)
    if not complete:
        return f"{header}\n\n## Coverage: NOT READ\n\n{text}\n", 3
    tmatch, new = [variant_of(d, "tmatch") for d in DONORS], [variant_of(d, cut) for d in DONORS for cut in CUTS[1:]]
    runs = {key: run for name in dict.fromkeys(B2_RUNS.values()) for key, run in finished_runs(root, name).items() if key[0] in (*tmatch, *new)}
    if processes <= 1:
        problems = [why for donor in DONORS for why in row_problems(donor, runs)]
    else:
        with ProcessPoolExecutor(max_workers=processes) as pool:
            problems = [why for found in pool.map(row_problems, DONORS, [runs] * len(DONORS)) for why in found]
    problems += [f"{variant}_s{seed}: a live baseline's impute_score is not finite" for (variant, seed), run in runs.items() if seed in SEEDS and not
                 np.isfinite(pd.read_csv(run / "metrics" / "raw_fold_metrics.csv", usecols=LIVE).to_numpy(dtype=float)).all()]
    b2 = load_arm(root, B2_RUNS["tmatch"], tmatch) | load_arm(root, B2_RUNS["trand"], new)
    plain = read_offline(record_path("tabpfn", Item(tmatch[0], SEEDS[0], 4), root).parent, tmatch) | read_offline(root / TABPFN, new)
    masked = read_offline(root / TABPFN, tmatch, "_ctx20")
    for label, csvs in (("TabPFN v2", plain), ("TabPFN v2 PM", masked)):  # the two values stay out of the message
        problems += [f"{v}, {label}: {why.split(': run')[0]} differs" for v, why in tabpfn_mismatches({"B2": b2}, csvs).items()]
    frames = {v: quantities(f) for v, f in attach(attach(b2, plain, "tabpfn"), masked, "tabpfn_pm", source="tabpfn").items()}
    problems += [f"{v}: an impute_score is not finite" for v, f in frames.items() if len(f) != 15 or not np.isfinite(f.to_numpy(dtype=float)).all()]
    if problems:
        return f"{header}\n\n## NOT READ: {len(problems)} failed checks\n\n" + "\n".join(f"- {why}" for why in problems) + "\n", 1
    return render_e247(frames, text, header), 0


def render_e247(frames: Mapping[str, pd.DataFrame], coverage_text: str, header: str) -> str:
    out = [header, "Descriptive, **no call**. Induced `impute_score`; a gap is B2 − opponent in score units, negative when B2 is ahead. "
           "`tmatch − trand`: what the gaps' dependence on the row costs; `trand − mcar`: what the blocks cost; above 0 is a cost, and for a "
           "gap it is ground B2 loses. `bar` and `strong_live` are each run's best member, which may change from one variant to another. " + INTERVALS,
           "Each contrast: mean fold difference [NB 1/4] · reading at NB 1/4 / NB 2/7 / old t.", "## Coverage", coverage_text]
    for donor in DONORS:
        by = {cut: frames[variant_of(donor, cut)] for cut in CUTS}
        rows = [[name, *(f"{by[cut][name].mean():+.4f}" if "−" in name else _num(float(by[cut][name].mean())) for cut in CUTS),
                 *(contrast(paired(by[a], name, by[b], name)) for a, b in CONTRASTS)] for name in QUANTITIES]
        out += [f"## {donor}", markdown(["quantity", *CUTS, *(f"{a} − {b}" for a, b in CONTRASTS)], rows)]
    rows = []
    for donor in DONORS:
        frame = frames[variant_of(donor, "tmatch")]
        rows.append([donor, *(_num(float(frame[name].mean())) for name in ("B2", "TabPFN v2", "PM")),
                     *(contrast(paired(frame, "PM", frame, name)) for name in ("TabPFN v2", "B2"))])
    out += ["## TabPFN v2 with 20% extra gaps in its context (PM), on tmatch",
            markdown(["table", "B2", "TabPFN v2", "PM", "PM − TabPFN v2", "PM − B2"], rows)]
    return "\n\n".join(out) + "\n"


# ---------------------------------------------------------------- E248

def checkpoint_call(better: int, worse: int) -> str:
    """The ticket's fixed counts out of 24, on ``sw_score`` at NB 1/4."""
    if better <= 4:
        return "refuted"
    return "supported" if better >= 12 and worse <= 2 else "mixed"


def _configuration(run: Path) -> dict[str, object]:
    path = run / "hyperparameters.json"
    return dict(json.loads(path.read_text())) if path.exists() else {}


def coverage_e248(root: Path, variants: Sequence[str]) -> tuple[str, bool]:
    items = [Item(v, s, 1) for v in variants for s in SEEDS]
    losses = finished_runs(root, LOSS)

    def selector(experiment: str, run: Path) -> str | None:
        config = _configuration(run)
        return None if all(config.get(k) == v for k, v in SELECTOR[experiment].items()) else "another checkpoint rule"

    def sw_fault(run: Path) -> str | None:
        if why := selector(SW, run):
            return why
        name, _, seed = run.parents[2].name.rpartition("_s")
        other = losses.get((name, int(seed)))
        ours, theirs = _configuration(run), _configuration(other) if other else {}
        if other and (off := sorted({k for k in {*ours, *theirs} if ours.get(k) != theirs.get(k)} - set(SELECTOR[SW]))):
            return f"configuration differs from {LOSS}'s: {', '.join(off)}"
        header = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv", nrows=0).columns
        return None if {KEPT, LOWEST} <= set(header) else "no epoch columns"

    return _coverage([(f"B2, epoch by sw_score (`{SW}`)", len(items), _absent_runs(root, SW, items, sw_fault)),
                      (f"B2, epoch of the lowest loss (`{LOSS}`)", len(items), _absent_runs(root, LOSS, items, lambda run: selector(LOSS, run)))])


def measured(root: Path, experiment: str, variants: Sequence[str], processes: int,
             prepared: Mapping[str, PreparedDataset] | None) -> tuple[Arm, list[str], list[str]]:
    """Per variant, the 15 folds' three measures (and the epochs, where logged), every failed check, and the folds the gate flags."""
    runs = finished_runs(root, experiment)
    results = run_items([Task(Item(v, s, 1), runs[v, s], {}, (prepared or {}).get(v)) for v in variants for s in SEEDS], processes)
    parts: dict[str, list[pd.DataFrame]] = {}
    problems: list[str] = []
    flagged: list[str] = []
    for result in sorted(results, key=lambda r: (r.item.variant, r.item.seed)):
        item = result.item
        problems += [f"{experiment} {why}" for why in result.problems]
        raw = pd.read_csv(runs[item.variant, item.seed] / "metrics" / "raw_fold_metrics.csv").astype({"fold": int}).set_index("fold")
        rows = []
        for row in (r for r in result.rows if r.method == "b2"):
            recorded = float(raw.loc[[row.fold], "impute/induced/impute_score"].to_numpy(dtype=float)[0])
            verdict, drift = gate(row.rescored, recorded)
            if verdict == "excluded":
                problems.append(f"{experiment} {item.name} fold {row.fold}: the ledger does not give the run's impute_score")
            elif verdict == "flagged":
                flagged.append(f"{experiment} {item.name} fold {row.fold} ({drift:.1e})")
            rows.append({"seed": item.seed, "fold": row.fold, "model/impute_score": recorded, "model/dist_score": row.dist_score,
                         "model/sw_score": row.sw_score, **{k: float(raw[k].loc[row.fold]) for k in (KEPT, LOWEST) if k in raw.columns}})
        frame = pd.DataFrame(rows)
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            problems.append(f"{experiment} {item.name}: a measure or an epoch is not finite")
        parts.setdefault(item.variant, []).append(frame)
    return {v: pd.concat(frames, ignore_index=True) for v, frames in parts.items()}, problems, flagged


def read_e248(root: Path, variants: Sequence[str], header: str, processes: int,
              prepared: Mapping[str, PreparedDataset] | None = None) -> tuple[str, int]:
    text, complete = coverage_e248(root, variants)
    if not complete:
        return f"{header}\n\n## Coverage: NOT READ\n\n{text}\n", 3
    (sw, first, one), (loss, second, other) = (measured(root, name, variants, processes, prepared) for name in (SW, LOSS))
    if problems := first + second:
        return f"{header}\n\n## NOT READ: {len(problems)} failed checks\n\n" + "\n".join(f"- {why}" for why in problems) + "\n", 1
    text += "\n\nFolds whose ledger gives the run's `impute_score` only beyond rel 1e-6 (at most 0.005 off): " + (", ".join(one + other) or "none") + "."
    return render_e248(sw, loss, variants, text, header), 0


def render_e248(sw: Arm, loss: Arm, variants: Sequence[str], coverage_text: str, header: str) -> str:
    folds = {m: {v: paired(sw[v], f"model/{m}", loss[v], f"model/{m}") for v in variants} for m in MEASURES}
    pairs = {m: compare(sw, "model", loss, "model", m) for m in MEASURES}
    calls = {m: {rule: [judge(folds[m][v]) for v in variants] for rule, judge in RULES.items()} for m in MEASURES}

    def counted(listed: Sequence[str]) -> str:
        return " / ".join(str(listed.count(word)) for word in ("better", "none", "worse"))

    primary = calls["sw_score"]["NB 1/4"]
    out = [header, f"Induced cells of the test folds; gap = (`{SW}` − `{LOSS}`) / `{LOSS}` of the paired means, negative when the epoch kept by "
           "`sw_score` on masked observed cells is better. " + INTERVALS, "## Coverage", coverage_text, "## 1. The call",
           f"- **`sw_score`, NB 1/4: {checkpoint_call(primary.count('better'), primary.count('worse')).upper()}**, better / none / worse "
           f"{counted(primary)} of {len(variants)}.\n- Rule: supported with at least 12 better and at most 2 worse; refuted with at most 4 "
           "better; mixed otherwise (counts out of 24). Nothing else on this page carries a call, and no default changes from it."]
    rows = []
    for m in MEASURES:
        test = across(pairs[m], m)
        side = "neither" if test.a_ahead is None else "sw_score's epoch lower" if test.a_ahead else "sw_score's epoch higher"
        rows.append([m, _pct(float(np.median([p.gap for p in pairs[m].values()]))), *(counted(calls[m][rule]) for rule in RULES),
                     *(_tally(_subset(pairs[m], level_of, level)) for level in ("60nan", "80nan")),
                     f"{_pct(test.median)}, p {_p(test.p)} (n {test.tables}), {side}"])
    out += ["## 2. The three measures: better / none / worse for the epoch kept by `sw_score`",
            markdown(["measure", "median gap", *RULES, "60nan (NB 1/4)", "80nan (NB 1/4)", "Wilcoxon over tables: median table gap, two-sided p"], rows)]

    def beside(pair: Pair) -> str:
        return f"{_num(pair.a)} / {_num(pair.b)} ({_pct(pair.gap)}, {pair.call})"

    out += [f"## 3. Per variant: `{SW}` / `{LOSS}` means",
            markdown(["variant", "sw_score", "sw_score difference [NB 1/4] · NB 1/4 / NB 2/7 / old t", "impute_score (NB 1/4)", "dist_score (NB 1/4)"],
                     [[v, beside(pairs["sw_score"][v]), contrast(folds["sw_score"][v]), *(beside(pairs[m][v]) for m in MEASURES[1:])]
                      for v in variants])]
    groups = [("all", list(variants)), *((level, [v for v in variants if level_of(v) == level]) for level in ("60nan", "80nan")),
              *((v, [v]) for v in variants)]
    rows = []
    for name, members in groups:
        if members:
            epochs = pd.concat([sw[v][[KEPT, LOWEST]] for v in members])
            moved = epochs[KEPT] - epochs[LOWEST]
            rows.append([name, f"{epochs[KEPT].median():.0f}", f"{epochs[LOWEST].median():.0f}", f"{moved.median():+.0f}",
                         f"{int((moved < 0).sum())} / {int((moved == 0).sum())} / {int((moved > 0).sum())}"])
    out += [f"## 4. The epochs, both from `{SW}`'s own runs",
            markdown(["folds of", "kept by sw_score, median", "lowest validation loss, median", "median difference", "folds earlier / same / later"], rows)]
    return "\n\n".join(out) + "\n"


# ---------------------------------------------------------------- command line and selftest

TITLES = {"e247": "E247: MIMIC transplants, B2 and TabPFN v2 (ticket 125, S11 and B-15)",
          "e248": "E248: B2's epoch kept by sw_score on masked observed cells (ticket 125, X35)"}


def header_of(study: str, argv: Sequence[str]) -> tuple[str, str]:
    """``e238_panel.provenance`` under this read's title and ticket, its refusal extended to this file, tracked or not."""
    head, refused = provenance(argv)
    own = subprocess.run(["git", "status", "--porcelain", "--", str(Path(__file__).resolve())], cwd=REPO, capture_output=True, text=True, check=True)
    return (f"# {TITLES[study]}\n\n{head.split(chr(10) * 2, 1)[1]}",
            refused.replace("ticket 120", "ticket 125") or ("e247_read.py is not committed as it stands" if own.stdout.strip() else ""))


def _selftest_rules() -> None:
    cases = {(12, 2): "supported", (24, 0): "supported", (12, 3): "mixed", (11, 0): "mixed", (5, 19): "mixed", (5, 0): "mixed",
             (4, 0): "refuted", (4, 20): "refuted", (0, 0): "refuted"}
    assert {c: checkpoint_call(*c) for c in cases} == cases
    # Variance 12/14, t(0.975, 14) = 2.1447867: margins 1.1174 at 1/4, 1.1787 at 2/7 and 0.5127 for the old t.
    noise = np.tile([-1.0, 1.0, -1.0, 1.0, 0.0], 3)
    seeds = np.repeat(SEEDS, 5)
    assert contrast(pd.DataFrame({"seed": seeds, "diff": noise - 1.15})) == "-1.1500 [-2.2674, -0.0326] · lower / no difference / lower"
    assert contrast(pd.DataFrame({"seed": seeds, "diff": noise + 1.15})) == "+1.1500 [+0.0326, +2.2674] · higher / no difference / higher"
    # The old t also asks every seed to agree: seed means -2, -2 and +0.01, pooled -1.33.
    assert contrast(pd.DataFrame({"seed": seeds, "diff": np.repeat([-2.0, -2.0, 0.01], 5)})).endswith("lower / lower / no difference")
    assert len(E248_VARIANTS) == 24 and len(_items(CUTS[1:])) == 18 and len(_items(CUTS[:1])) == 9
    assert record_path("tabpfn", _items(CUTS[:1])[0], Path("/r")) == Path("/r/e236-offline/tabpfn/mimic-sofa-donor_tmatch_20nan_s7001.csv")


def _selftest_render_e248() -> None:
    """24 variants written fold by fold: sw_score 12 better, one of them only at 1/4, 2 worse, 10 within noise; impute_score worse and dist_score equal on all."""
    keys = pd.DataFrame({"seed": np.repeat(SEEDS, 5), "fold": list(FOLDS) * 3})
    noise = np.tile([-0.01, 0.01, -0.01, 0.01, 0.0], 3)
    loss = {v: keys.assign(**{"model/sw_score": 0.4, "model/impute_score": 0.5, "model/dist_score": 0.8}) for v in E248_VARIANTS}

    def arm(better: int, worse: int) -> Arm:
        shift = [-0.1] * (better - 1) + [-0.0115] + [0.1] * worse + [0.0] * (24 - better - worse)
        return {v: keys.assign(**{"model/sw_score": 0.4 + shift[i] + noise}).assign(
            **{"model/impute_score": 0.5 + 0.005 * (1 + i // 2), "model/dist_score": 0.8, LOWEST: 120.0}).assign(
            **{KEPT: 90.0 + 10 * keys["fold"]}).sample(frac=1, random_state=i) for i, v in enumerate(E248_VARIANTS)}

    text = render_e248(arm(12, 2), loss, E248_VARIANTS, "covered", "# selftest")
    for needle in ("NB 1/4: SUPPORTED**, better / none / worse 12 / 10 / 2 of 24",
                   "| sw_score | -1.4% | 12 / 10 / 2 | 11 / 11 / 2 | 12 / 10 / 2 | 6 / 5 / 1 | 6 / 5 / 1 |",  # median of -2.875% and 0
                   # table gaps 1% to 12%, one way: exact p 2 / 2^12, median 6.5%
                   "| impute_score | +6.5% | 0 / 0 / 24 | 0 / 0 / 24 | 0 / 0 / 24 | 0 / 0 / 12 | 0 / 0 / 12 | +6.5%, p 0.000488 (n 12), sw_score's epoch higher |",
                   "| dist_score | +0.0% | 0 / 24 / 0 | 0 / 24 / 0 | 0 / 24 / 0 | 0 / 12 / 0 | 0 / 12 / 0 | +0.0%, p 1 (n 12), neither |",
                   "| all | 120 | 120 | +0 | 144 / 72 / 144 |", "| 60nan | 120 | 120 | +0 | 72 / 36 / 72 |",
                   f"| {E248_VARIANTS[0]} | 0.3000 / 0.4000 (-25.0%, better) | -0.1000 [", f"| {E248_VARIANTS[12]} | 0.5000 / 0.4000 (+25.0%, worse) | +0.1000 ["):
        assert needle in text, (needle, text)
    for better, worse, word in ((12, 3, "MIXED"), (11, 0, "MIXED"), (5, 0, "MIXED"), (4, 0, "REFUTED")):
        assert f"NB 1/4: {word}**" in render_e248(arm(better, worse), loss, E248_VARIANTS, "", "")


def _selftest_e248(processes: int) -> None:
    """The path from ledgers to the page: perfect fills on one variant (every measure exactly 0), untouched ones on the other."""
    variants = ("wdbc_20nan", "cmc_20nan")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)

        def refused(code: int, needle: str) -> None:
            shown, got = read_e248(root, variants, "# selftest", processes, prepared)
            assert got == code and needle in shown and "NOT READ" in shown and "## 1." not in shown, (needle, shown)

        prepared = _fabricate(root, {1: list(variants)})
        refused(3, "| 0 / 6 | wdbc_20nan_s7001, wdbc_20nan_s7002")  # no e248-sw directory at all
        shutil.copytree(root / LOSS, root / SW)
        sw, base = finished_runs(root, SW), {"DECODE_CHECKPOINT": "loss", "DECODE_METRIC": "impute_score", "EPOCHS": 5}
        for run in finished_runs(root, LOSS).values():
            (run / "hyperparameters.json").write_text(json.dumps(base))
        for (variant, _), run in sw.items():
            (run / "hyperparameters.json").write_text(json.dumps({**base, **SELECTOR[SW]}))
            path = run / "metrics" / "raw_fold_metrics.csv"
            raw = pd.read_csv(path).assign(**{KEPT: 30, LOWEST: 40})
            if variant == "wdbc_20nan":
                raw["impute/induced/impute_score"] = 0.0
                for k in FOLDS:
                    _edit_ledger(run, k, lambda ledger: ledger.assign(imputed=ledger["actual"]))
            raw.to_csv(path, index=False)
        text, code = read_e248(root, variants, "# selftest", processes, prepared)
        assert code == 0, text
        for m in MEASURES:
            assert f"| {m} | -50.0% | 1 / 1 / 0 | 1 / 1 / 0 | 1 / 1 / 0 |" in text, (m, text)
        assert "NB 1/4: REFUTED**, better / none / worse 1 / 1 / 0 of 2" in text and "| wdbc_20nan | 30 | 40 | -10 | 15 / 0 / 0 |" in text, text
        assert "| wdbc_20nan | 0.0000 / " in text and "(-100.0%, better)" in text and "(+0.0%, none)" in text, text

        assert "at most 0.005 off): none." in text, text

        # sw_score is SW over the mean/mode fill's SW, not the raw distance.
        arm, _, _ = measured(root, LOSS, ("cmc_20nan",), 1, prepared)
        task = Task(Item("cmc_20nan", 7001, 1), finished_runs(root, LOSS)["cmc_20nan", 7001], {}, prepared["cmc_20nan"])
        rows = run_items([task], 1)[0].rows
        raw_sw = {(r.method, r.fold): r.sw for r in rows}
        assert arm["cmc_20nan"]["model/dist_score"][:5].tolist() == [r.dist_score for r in rows if r.method == "b2"]
        assert np.allclose(arm["cmc_20nan"]["model/sw_score"][:5], [raw_sw["b2", k] / raw_sw["mean_mode", k] for k in FOLDS], rtol=1e-12)

        def broken(path: Path, change: Callable[[Path], object], code: int, needle: str) -> None:
            kept = path.read_bytes()
            change(path)
            refused(code, needle)
            path.write_bytes(kept)

        run = sw["cmc_20nan", 7002]
        raw_csv, config = run / "metrics" / "raw_fold_metrics.csv", run / "hyperparameters.json"
        broken(config, lambda p: p.write_text(json.dumps(base)), 3, "cmc_20nan_s7002 (another checkpoint rule)")
        broken(config, lambda p: p.write_text(json.dumps({**base, **SELECTOR[SW], "EPOCHS": 6})), 3, f"configuration differs from {LOSS}'s: EPOCHS")
        broken(finished_runs(root, LOSS)["cmc_20nan", 7002] / "hyperparameters.json", lambda p: p.write_text(json.dumps(SELECTOR[SW])), 3, "another checkpoint rule")
        broken(raw_csv, lambda p: pd.read_csv(p).drop(columns=KEPT).to_csv(p, index=False), 3, "cmc_20nan_s7002 (no epoch columns)")
        broken(raw_csv, lambda p: pd.read_csv(p).iloc[:4].to_csv(p, index=False), 3, "| 5 / 6 | cmc_20nan_s7002 |")
        broken(run / "imputation" / "imputation_fold_3_cells.csv", Path.unlink, 3, "| 5 / 6 | cmc_20nan_s7002 |")
        broken(raw_csv, lambda p: _edit_csv(p, 2, "impute/induced/impute_score", 0.01), 1, "s7002 fold 2: the ledger does not give the run's impute_score")
        kept = raw_csv.read_bytes()
        _edit_csv(raw_csv, 2, "impute/induced/impute_score", 1e-4)  # read, and listed
        text, code = read_e248(root, variants, "# selftest", processes, prepared)
        assert code == 0 and f"at most 0.005 off): {SW} cmc_20nan_s7002 fold 2 (" in text, text
        raw_csv.write_bytes(kept)
        broken(raw_csv, lambda p: _edit_csv(p, 2, KEPT, float("nan")), 1, "cmc_20nan_s7002: a measure or an epoch is not finite")
        broken(raw_csv, lambda p: _edit_csv(p, 2, "impute/induced/baseline/mean_mode/rmse_num_z", 0.01), 1, "mean/mode rmse_num_z off the run's")
        for last in ("start", "FAILED"):  # a rerun beside the complete run
            (root / SW / "progress.log").write_text(f"2026-12-23 03:00:00 -0300 {last} cmc_20nan_s7002\n")
            refused(3, f"cmc_20nan_s7002 (a complete run, but last status {last})")
        (run / "metrics" / "cv_summary.json").unlink()
        refused(3, "| 5 / 6 | cmc_20nan_s7002 (FAILED) |")


def _fake_donors(datasets: Path) -> None:
    """The three donor tables, 60 rows each, with the columns their categorical lists declare, and their three cuts."""
    rng = np.random.default_rng(1)
    for donor in DONORS:
        full = pd.DataFrame(rng.normal(size=(60, 2)), columns=["a", "b"])
        for name in (REPO / "datasets" / "categorical_columns" / f"{donor}.txt").read_text().strip().split(","):
            full[name] = rng.choice(["p", "q"], 60)
        full["class"] = np.arange(60) % 2
        (datasets / donor).mkdir(parents=True)
        full.to_csv(datasets / donor / f"{donor}_00nan.csv", index=False)
        for cut in CUTS:
            hide = rng.random(full.shape) < 0.3
            hide[:, -1] = False
            full.mask(hide).to_csv(datasets / donor / f"{variant_of(donor, cut)}.csv", index=False)


def _selftest_e247(processes: int) -> None:
    b2, tabpfn = {"tmatch": 0.6, "trand": 0.5, "mcar": 0.45}, {"tmatch": 0.7, "trand": 0.65, "mcar": 0.5}
    with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"TRIDENT_DATASETS_ROOT": str(Path(tmp) / "data")}):
        root, data = Path(tmp) / "explore", Path(tmp) / "data"

        def refused(code: int, needle: str) -> None:
            shown, got = read_e247(root, "# selftest", processes)
            assert got == code and needle in shown and "NOT READ" in shown and "## mimic" not in shown and "TabPFN v2 | 0." not in shown, (needle, shown)

        refused(3, "| 0 / 18 | mimic-sofa-donor_trand_20nan_s7001")
        _fake_donors(data)
        for item in _items(CUTS):
            cut, by_seed = level_of(item.variant).split("_")[0], (item.seed - 7002) / 100  # a pair of two seeds would show
            _fake_run(root, B2_RUNS[cut], item.variant, item.seed, b2[cut], ledgers=True)
            _fake_offline(root / ("e236-offline/tabpfn" if cut == "tmatch" else TABPFN), item.variant, item.seed, "tabpfn", tabpfn[cut] + by_seed)
            if cut == "tmatch":
                _fake_offline(root / TABPFN, item.variant, item.seed, "tabpfn", 0.5 + by_seed, suffix="_ctx20")
            run, whole = finished_runs(root, B2_RUNS[cut])[item.variant, item.seed], load(item.variant)
            raw = run / "metrics" / "raw_fold_metrics.csv"
            pd.read_csv(raw).assign(**{key: 0.95 for key in LIVE if "mean_mode" not in key and key.split("/")[3] not in ("knn5", "missforest", "condexp")}).to_csv(raw, index=False)
            features = whole.frame.drop(columns=["class"])
            for k, split in enumerate(build_folds(whole.frame, "class", 5, item.seed), start=1):
                rows, columns = np.nonzero(features.iloc[np.asarray(split.test_indices)].isna().to_numpy())
                names = features.columns[columns]
                pd.DataFrame({"row": rows, "column": names, "kind": ["numerical" if c in ("a", "b") else "categorical" for c in names],
                              "population": "induced", "actual": 0.0, "imputed": 0.0}).to_csv(run / "imputation" / f"imputation_fold_{k}_cells.csv", index=False)
        text, code = read_e247(root, "# selftest", processes)
        assert code == 0, text

        def line(quantity: str) -> list[str]:
            found = [row.split(" | ") for row in text.splitlines() if row.startswith(f"| {quantity} | ")]
            assert len(found) == 3 and found[0] == found[1] == found[2], (quantity, text)
            return found[0]

        # _fake_run's noise depends on the seed alone, so it cancels: B2 +0.1 then +0.05, TabPFN v2 +0.05 then +0.15.
        up, down, flat = (" / ".join([word] * 3) for word in ("higher", "lower", "no difference"))
        for quantity, first, second in (("B2", "+0.1000", "+0.0500"), ("TabPFN v2", "+0.0500", "+0.1500"), ("B2 − TabPFN v2", "+0.0500", "-0.1000"),
                                        ("B2 − bar", "+0.1000", "+0.0500"), ("B2 − strong_live", "+0.1000", "+0.0500")):
            for cell, value in zip(line(quantity)[4:], (first, second)):
                assert cell.rstrip(" |") == f"{value} [{value}, {value}] · {up if value[0] == '+' else down}", (quantity, cell)
        for quantity in ("bar", "strong_live"):
            assert all(cell.rstrip(" |") == f"+0.0000 [+0.0000, +0.0000] · {flat}" for cell in line(quantity)[4:]), text
        for quantity, level in (("bar", 0.9), ("strong_live", 0.8)):  # kNN-5's and missForest's
            assert np.allclose([float(cell) for cell in line(quantity)[1:4]], level, rtol=0, atol=0.02), text
        assert line("TabPFN v2")[1:4] == ["0.7030", "0.6530", "0.5030"], text  # the CSVs' 0.7, 0.65 and 0.5, plus fold / 1000
        assert text.count(f" | 0.7030 | 0.5030 | -0.2000 [-0.2000, -0.2000] · {down} | ") == 3, text

        def broken(path: Path, change: Callable[[Path], object], code: int, needle: str) -> None:
            kept = path.read_bytes()
            change(path)
            refused(code, needle)
            path.write_bytes(kept)

        plain, masked, old = (root / TABPFN / "mimic-sofa-donor_mcar_20nan_s7002.csv", root / TABPFN / "mimic-sofa-donor_tmatch_20nan_s7002_ctx20.csv",
                              root / "e236-offline/tabpfn/mimic-wide-donor_tmatch_20nan_s7003.csv")
        naive = "impute/induced/baseline/mean_mode/rmse_num_z"
        for path in (plain, masked, old):
            broken(path, Path.unlink, 3, path.stem)
            broken(path, lambda p: pd.read_csv(p).iloc[1:].to_csv(p, index=False), 3, path.stem)
            broken(path, lambda p: _edit_csv(p, 3, naive, 3e-6), 1, "fold 3 mean_mode/rmse_num_z differs")
        broken(plain, lambda p: _edit_csv(p, 3, TABPFN_KEY, float("nan")), 1, "mimic-sofa-donor_mcar_20nan: an impute_score is not finite")
        kept = plain.read_bytes()
        _edit_csv(plain, 3, naive, 1e-7)  # within 1e-6
        assert read_e247(root, "# selftest", processes)[1] == 0
        plain.write_bytes(kept)
        fresh = finished_runs(root, "e247-b2")["mimic-wide-donor_mcar_20nan", 7002] / "metrics" / "raw_fold_metrics.csv"
        ice = "impute/induced/baseline/ice/impute_score"  # never the member chosen
        broken(fresh, lambda p: _edit_csv(p, 3, ice, float("nan")), 1, "mimic-wide-donor_mcar_20nan_s7002: a live baseline's impute_score is not finite")
        broken(fresh, lambda p: pd.read_csv(p).drop(columns=ice).to_csv(p, index=False), 3, "mimic-wide-donor_mcar_20nan_s7002 (a live baseline has no column)")
        ledger = finished_runs(root, "e247-b2")["mimic-wide-donor_trand_20nan", 7001] / "imputation" / "imputation_fold_4_cells.csv"
        broken(ledger, Path.unlink, 3, "mimic-wide-donor_trand_20nan_s7001")
        other = ledger.with_name("imputation_fold_5_cells.csv").read_bytes()
        broken(ledger, lambda p: p.write_bytes(other), 1, "mimic-wide-donor_trand_20nan seed 7001 fold 4:")  # another fold's cells
        # The same table with its rows in another order: neither its rows nor its test folds are the others'.
        table = data / "mimic-cardio-donor" / "mimic-cardio-donor_mcar_20nan.csv"
        shuffle: Callable[[Path], object] = lambda p: pd.read_csv(p).sample(frac=1, random_state=3).to_csv(p, index=False)
        broken(table, shuffle, 1, "mimic-cardio-donor_mcar_20nan disagrees with its complete sibling")
        broken(table, shuffle, 1, "test rows differ from mimic-cardio-donor_tmatch_20nan's")
        broken(table.with_name("mimic-cardio-donor_00nan.csv"), Path.unlink, 1, "no complete table to align its rows with")


def _selftest_provenance() -> None:
    """``read`` stops before any file when the tracked code differs, or this file alone is untracked."""
    for differs, status, said in (("code differs (ticket 120)", "", "code differs (ticket 125)"), ("", "?? e247_read.py", "e247_read.py is not committed"), ("", "", "")):
        done = subprocess.CompletedProcess([], 0, stdout=status)
        with mock.patch(f"{__name__}.provenance", return_value=("# x\n\nRead now.", differs)), mock.patch.object(subprocess, "run", return_value=done):
            head, refused = header_of("e247", [])
            assert head == f"# {TITLES['e247']}\n\nRead now." and refused.startswith(said) and bool(refused) == bool(said), refused
            if said:
                with mock.patch.object(sys, "argv", ["e247_read.py", "e247", "read", "--root", "/nowhere"]):
                    try:
                        main()
                    except SystemExit as stop:
                        assert str(stop.code).startswith(f"read refused: {said}"), stop.code
                    else:
                        raise AssertionError("main did not refuse")


def selftest(processes: int = 2) -> None:
    _selftest_rules()
    _selftest_provenance()
    _selftest_render_e248()
    _selftest_e247(1)  # small tables: a pool would only add its start-up to each of the reads
    _selftest_e248(processes)
    print("selftest ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", nargs="?", choices=tuple(TITLES))
    parser.add_argument("action", nargs="?", choices=("coverage", "read"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--selftest", action="store_true")
    options = parser.parse_args()
    if options.selftest:
        selftest()
        return
    if options.action is None:
        parser.error("a study (e247 or e248) and an action (coverage or read) are required")
    if options.action == "coverage":
        text, complete = coverage_e247(options.root) if options.study == "e247" else coverage_e248(options.root, E248_VARIANTS)
        print(text)
        sys.exit(0 if complete else 3)
    header, refused = header_of(options.study, sys.argv)
    if refused:
        sys.exit(f"read refused: {refused}")
    text, code = (read_e247(options.root, header, PROCESSES) if options.study == "e247"
                  else read_e248(options.root, E248_VARIANTS, header, PROCESSES))
    print(text)
    sys.exit(code)


if __name__ == "__main__":
    main()

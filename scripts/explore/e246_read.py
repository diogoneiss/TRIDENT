"""E246's read (ticket imputation-protocol/124): three descriptives with no call. J, the relative cost of MNAR; K, a check
of the MAR files; D17, E236-E238's verdicts at the interval's other ratio.

    uv run --python 3.11 python -B scripts/explore/e246_read.py coverage [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e246_read.py read [--root DIR] > docs/reports/e246-descriptives.md
    uv run --python 3.11 python -B scripts/explore/e246_read.py --selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set (the MIMIC tables). ``coverage`` counts files and folds only
and exits 3 while one is missing, as ``read`` does. ``read`` also refuses while this file or the tracked code under
``scripts/`` and ``src/`` differs from the commit, and (exit 1) while E236-E238's readers, at 1/4, do not print the recorded
reports line for line.

J: per method and table, the mean over the 15 (seed, fold) pairs of (probit_60nan - 60nan) / 60nan in ``impute_score``: B2
and the classics from B2's runs, the rivals from E238's records (``e238_panel.record_path``). K: per column of each
``<table>_marf_60nan`` and its uniform control, the truth's mean over the hidden cells minus over the observed ones, in the
complete table's standard deviations. D17: each report is rendered twice by its own reader, at test/train 1/4 and 2/7
(``readers_at``), the runs loaded once; every per-variant verdict behind a printed tally, and every block-level call, is
compared. ``PANEL_PROCESSES`` (default 8) worker processes, one BLAS thread each.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # before numpy and e238_panel load; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")
    os.environ.setdefault("PANEL_PROCESSES", "8")

import argparse  # noqa: E402
import contextlib  # noqa: E402
import io  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections import Counter  # noqa: E402
from collections.abc import Callable, Iterator, Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from functools import partial  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402
from unittest.mock import patch  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.report_common import verdict  # noqa: E402
from scripts.explore import e236_baselines, e236_read, e238_panel, e238_read  # noqa: E402
from scripts.explore.e236_read import BLOCKS, DASH, E237, SEEDS, Pair, grid  # noqa: E402
from scripts.explore.e238_panel import CLASSICS, METHODS, Item, applies, record_path  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.training import data  # noqa: E402
from src.training.types import DatasetSpec  # noqa: E402

REPORTS = REPO / "docs" / "reports"
QUARTER, SEVENTHS = 0.25, 2 / 7
RATIOS = (QUARTER, SEVENTHS)
PANEL = "e238-metrics-panel"
Key = tuple[str, str, str, str]  # A, B, metric, variant
Verdicts = dict[Key, str]


# ---------------------------------------------------------------- D17: the recorded reports, rendered again

def _e236(root: Path, block: int, e237: bool = False, ablation: bool = False) -> str:
    return e236_read.read(block, root, root / "e236-offline", e237=e237, ablation=ablation)[0]


def _e238(root: Path, method: str, block: int) -> str:
    return e238_read.render(method, block, root, root / "e238-offline", root / "e238-slurm-letter")[0]


def _baselines(root: Path, reports: Path, e237: bool) -> str:
    return e236_baselines.read(root, (reports / "e236-block1.md").read_text(encoding="utf-8"), e237)[0]


def _panel(root: Path, reports: Path, processes: int) -> str:
    """The panel under its recorded title and "Read ..." line, which hold the time and commit of that read."""
    header = "\n\n".join(recorded(reports, PANEL).split("\n\n")[:2])
    return e238_panel.read(root, e238_panel.layout_of(), header, processes)[0]


# Dearest first, for the pool. The panel runs apart: it has workers of its own.
READERS: dict[str, Callable[[Path, Path], str]] = {
    "e237-block1": lambda root, _: _e236(root, 1, e237=True),
    "e236-block1": lambda root, _: _e236(root, 1),
    "e236-block2": lambda root, _: _e236(root, 2),
    "e236-block2-ablation-by-rate": lambda root, _: _e236(root, 2, ablation=True),
    "e236-block4": lambda root, _: _e236(root, 4),
    "e237-block3": lambda root, _: _e236(root, 3, e237=True),
    "e236-block3": lambda root, _: _e236(root, 3),
    "e238-macode-b1": lambda root, _: _e238(root, "macode", 1),
    "e238-macode-b2": lambda root, _: _e238(root, "macode", 2),
    "e238-macode-b3": lambda root, _: _e238(root, "macode", 3),
    "e238-macode-b4": lambda root, _: _e238(root, "macode", 4),
    "e238-remasker-b2": lambda root, _: _e238(root, "remasker", 2),
    "e238-remasker-b3": lambda root, _: _e238(root, "remasker", 3),
    "e238-notmiwae": lambda root, _: _e238(root, "notmiwae", 3),
    "e236-block1-baselines": lambda root, reports: _baselines(root, reports, False),
    "e237-block1-baselines": lambda root, reports: _baselines(root, reports, True),
}


def recorded(reports: Path, name: str) -> str:
    """A report as its reader printed it: without the comment line added when it was copied."""
    return re.sub(r"\A<!--.*-->\n\n", "", (reports / f"{name}.md").read_text(encoding="utf-8"))


@contextlib.contextmanager
def readers_at(ratio: float) -> Iterator[Verdicts]:
    """E236-E238's readers with every Nadeau-Bengio interval at this test/train ratio, and the verdicts they compute,
    filled in as they run. All of them call the interval through ``e236_read.compare``."""
    seen: Verdicts = {}

    def note(a: str, b: str, metric: str, pairs: dict[str, Pair]) -> dict[str, Pair]:
        seen.update({(a, b, metric, variant): pair.call for variant, pair in pairs.items()})
        return pairs

    against, results, gaps = e236_read._against, e238_read.results, e238_panel.fold_gaps

    def noted_against(arms: Any, a: str, b: str, metric: str) -> dict[str, Pair]:
        return note(a, b, metric, against(arms, a, b, metric))

    def noted_results(arm: Any, name: str) -> dict[str, dict[str, Pair]]:
        return {metric: note("B2", name, metric, pairs) for metric, pairs in results(arm, name).items()}

    def noted_gaps(arm: Any, method: str, measure: str) -> dict[str, Pair]:
        return note("B2", method, measure, gaps(arm, method, measure))

    with (patch.object(e236_read, "nadeau_bengio_interval", partial(nadeau_bengio_interval, test_train_ratio=ratio)),
          patch.object(e236_read, "_against", noted_against), patch.object(e236_baselines, "_against", noted_against),
          patch.object(e238_read, "results", noted_results), patch.object(e238_panel, "fold_gaps", noted_gaps)):
        yield seen


def once(function: Callable[..., Any]) -> Callable[..., Any]:
    """The first call's result for every later call: one report's two renderings load the same runs."""
    kept: list[Any] = []

    def call(*args: Any, **kwargs: Any) -> Any:
        if not kept:
            kept.append(function(*args, **kwargs))
        return kept[0]
    return call


def printed(name: str, key: Key) -> bool:
    """Whether the report prints this verdict (in a tally at least): Blocks 1-3 compute more than they print for the
    arms beside A, and the baselines' matrix prints means only."""
    a, b, metric, _ = key
    if name.endswith("-baselines"):
        return b not in ("v1", "v2", "B2")
    if re.fullmatch(r"e23[67]-block[123]", name):
        beside = {"v1"} if name.startswith("e236") else {"v1", "v2"}
        return a not in beside or (metric == "impute_score" and b not in beside)
    return True


@dataclass(frozen=True)
class Replay:
    name: str
    texts: tuple[str, str]  # at 1/4 and at 2/7
    verdicts: dict[Key, tuple[str, str]]  # the printed ones, at 1/4 and at 2/7


def replay(name: str, root: Path, reports: Path, processes: int = 1) -> Replay:
    texts, verdicts = [], []
    with (patch.object(e236_read, "gather", once(e236_read.gather)), patch.object(e238_read, "gather", once(e238_read.gather)),
          patch.object(e238_panel, "run_items", once(e238_panel.run_items))):
        for ratio in RATIOS:
            with readers_at(ratio) as seen:
                texts.append(_panel(root, reports, processes) if name == PANEL else READERS[name](root, reports))
            verdicts.append(seen)
    at_quarter, at_sevenths = verdicts
    assert set(at_quarter) == set(at_sevenths), name
    both = {key: (call, at_sevenths[key]) for key, call in at_quarter.items() if printed(name, key)}
    # The wider interval holds the narrower one, so a verdict can only fall to none.
    assert all(new in (old, "none") for old, new in both.values()), name
    return Replay(name, (texts[0], texts[1]), both)


def differs(text: str, report: str) -> str | None:
    """Where a rendering departs from the recorded report, as line numbers of the report; None when it does not."""
    if text == report:
        return None
    mine, theirs = text.split("\n"), report.split("\n")
    lines = [i for i in range(max(len(mine), len(theirs))) if mine[i:i + 1] != theirs[i:i + 1]]
    return f"{len(lines)} of {len(theirs)} lines, first at line {lines[0] + 1} (the comment line aside)"


CALL = re.compile(r"^- (?:\*\*)?(?:Primary call, |Call, )?(\S[^:*]* against [^:*]+): (?:\*\*)?([^*]+)\*\*")


def block_calls(text: str) -> dict[str, str]:
    """"A against B" -> the call, from a report's Call section and, for E236 and E237, the call column of section 3."""
    calls: dict[str, str] = {}
    for section in re.split(r"^## ", text, flags=re.MULTILINE):
        for line in section.splitlines():
            if section.startswith("2. Call") and (match := CALL.match(line)):
                calls[match[1]] = match[2]
            elif section.startswith("3. Opponents") and line.startswith("| ") and not line.startswith("| A |"):
                a, b, *_, call, _ = line.strip("| ").split(" | ")
                if call != DASH and not call.endswith(", above"):
                    calls.setdefault(f"{a} against {b}", call)
    return calls


def _name(source: str) -> str:
    return {**e238_panel.LABEL, **e236_read.NAMES, "notmiwae_mean": e238_read.LABEL["notmiwae_mean"],
            "notmiwae_draws": e238_read.LABEL["notmiwae_draws"]}.get(source, source)


def _tally(calls: Sequence[str]) -> str:
    return " / ".join(str(calls.count(call)) for call in ("better", "none", "worse"))


def render_ratio(replays: Sequence[Replay]) -> list[str]:
    def row(label: str, pairs: Sequence[tuple[str, str]]) -> list[str]:
        moves = Counter(old for old, new in pairs if old != new)
        return [label, str(len(pairs)), str(moves.total()), str(moves["better"]), str(moves["worse"]),
                _tally([old for old, _ in pairs]), _tally([new for _, new in pairs])]

    ordered = sorted(replays, key=lambda r: r.name)
    rows = [row(f"`{r.name}`", list(r.verdicts.values())) for r in ordered]
    for study in ("e236", "e237", "e238"):
        rows.append(row(f"**{study.upper()}, as printed**", [p for r in ordered if r.name.startswith(study) for p in r.verdicts.values()]))
    rows.append(row("**all, as printed**", [p for r in ordered for p in r.verdicts.values()]))
    distinct: dict[Key, tuple[str, str]] = {}
    unlike: set[Key] = set()  # the panel drops the fills its gate excludes, E238's reader does not
    for r in ordered:
        for key, pair in r.verdicts.items():
            if distinct.setdefault(key, pair) != pair:
                unlike.add(key)
    rows.append(row("**all, each comparison once**", list(distinct.values())))

    groups: dict[tuple[str, str, str, str], list[str]] = {}
    where: dict[tuple[str, str, str, str], set[str]] = {}
    for r in ordered:
        for (a, b, metric, variant), (old, new) in sorted(r.verdicts.items()):
            if old != new:
                group = (a, _name(b), _name(metric), f"{old} → {new}")
                groups[group] = sorted({*groups.get(group, []), variant})
                where.setdefault(group, set()).add(r.name)
    listed = [[*group, str(len(variants)), ", ".join(variants), ", ".join(sorted(where[group]))]
              for group, variants in sorted(groups.items())]

    call_rows, changed = [], []
    for r in ordered:
        old_calls, new_calls = map(block_calls, r.texts)
        assert list(old_calls) == list(new_calls), r.name
        for label, call in old_calls.items():
            tallies = [_tally([p[i] for (a, b, metric, _), p in r.verdicts.items()
                               if f"{a} against {_name(b)}" == label and metric == "impute_score"]) for i in (0, 1)]
            moved = call != new_calls[label]
            call_rows.append([f"`{r.name}`", label, call, tallies[0], new_calls[label], tallies[1], "**yes**" if moved else "no"])
            if moved:
                changed.append(f"- `{r.name}`, {label}: {call} ({tallies[0]}) → {new_calls[label]} ({tallies[1]})")
    return ["## D17. The interval's ratio: E236, E237 and E238 at test/train 2/7 beside 1/4",
            f"At 1/4 the {len(replays)} reports were rendered again from the frozen files and equal the recorded ones in "
            "`docs/reports/` line for line. At 2/7 every interval is wider around the same centre, so a verdict can only move to "
            "none. The recorded outcomes are not rewritten.",
            "### D17.1 Per-variant verdicts", markdown(
                ["report", "verdicts", "change", "better → none", "worse → none", "better / none / worse at 1/4", "at 2/7"], rows),
            "Every measure a report tallies is counted, one verdict per (A, B, measure, variant). The reports repeat one another "
            "(E237 repeats E236's v1 and v2 rows, the panel E238's impute_score); the last row counts each comparison once, as the first "
            "report listed above has it. Comparisons on which two reports differ: "
            + (", ".join(f"{a} against {_name(b)}, {_name(metric)}, {variant}" for a, b, metric, variant in sorted(unlike)) or "none") + ". "
            "E238's downstream tallies (F1, PR-AUC, ARI) are not measures of the fills and are not here.",
            "### D17.2 The verdicts that change", markdown(
                ["A", "B", "measure", "change", "variants", "which", "reports"], listed) if listed else "None.",
            f"### D17.3 Block-level calls that change: {len(changed)} of {len(call_rows)}", "\n".join(changed) or "None.",
            "Every call, with its impute_score tally (better / none / worse). The calls against single opponents in Block 1 rest "
            "on a Wilcoxon over the gaps, which no interval enters:",
            markdown(["report", "comparison", "call at 1/4", "tally at 1/4", "call at 2/7", "tally at 2/7", "changes"], call_rows)]


# ---------------------------------------------------------------- J: the relative cost of MNAR

def tables() -> tuple[str, ...]:
    return BLOCKS[3][1]


def cost_methods() -> list[str]:
    """B2 and every method recorded on both sides (not-MIWAE ran on ``probit_60nan`` only)."""
    table = tables()[0]
    return ["b2", *(m for m in METHODS if applies(m, Item(f"{table}_60nan", SEEDS[0], 2)) and applies(m, Item(f"{table}_probit_60nan", SEEDS[0], 3)))]


def costs(root: Path) -> dict[tuple[str, str], pd.Series]:
    """(method, table) -> per (seed, fold), (probit_60nan - 60nan) / 60nan in impute_score."""
    runs = {block: finished_runs(root, B2_ARMS[block]) for block in (2, 3)}

    def scores(method: str, item: Item) -> pd.Series:
        ours = method == "b2" or method in CLASSICS
        raw = pd.read_csv(runs[item.block][(item.variant, item.seed)] / "metrics" / "raw_fold_metrics.csv" if ours
                          else record_path(method, item, root))
        source = "" if method == "b2" else f"/baseline/{e238_panel.column(method)}"
        return raw.set_index("fold")[f"impute/induced{source}/impute_score"].astype(float)

    out = {}
    for method in cost_methods():
        for table in tables():
            parts = {}
            for seed in SEEDS:
                mcar = scores(method, Item(f"{table}_60nan", seed, 2))
                parts[seed] = (scores(method, Item(f"{table}_probit_60nan", seed, 3)) - mcar) / mcar
            out[(method, table)] = pd.concat(parts, names=["seed", "fold"])
    return out


def _cost_cell(cost: pd.Series, ratio: float) -> str:
    kept = cost[np.isfinite(cost)]
    mean, low, high = nadeau_bengio_interval(kept, ratio)
    return f"{mean:+.1%} [{low:+.1%}, {high:+.1%}]" + (f" ({len(kept)} folds)" if len(kept) < 5 * len(SEEDS) else "")


def _old_t(cost: pd.Series) -> str:
    call = verdict([part.to_numpy(dtype=float) for _, part in cost[np.isfinite(cost)].groupby(level="seed")]).call
    return {"better": "below 0", "worse": "above 0", "none": "no sign"}[call]


def render_cost(cost: Mapping[tuple[str, str], pd.Series]) -> list[str]:
    methods = list(dict.fromkeys(method for method, _ in cost))
    head = ["method", *tables()]
    return ["## J. The relative cost of MNAR: (probit_60nan − 60nan) / 60nan in impute_score",
            "Mean over the 15 (seed, fold) pairs of the fold's relative cost, with its Nadeau–Bengio 95% interval at test/train 1/4; "
            "above 0, the method scores worse under MNAR. impute_score is relative to the mean/mode fill on the same cells, so "
            "mean/mode's own cost is 0 by construction and every other cost is beyond what mean/mode loses. not-MIWAE has no "
            "60nan side.",
            markdown(head, [[e238_panel.LABEL[m], *(_cost_cell(cost[(m, t)], QUARTER) for t in tables())] for m in methods]),
            "Beside: the interval at 2/7, and the sign the older t rule reads (plain t interval off 0 with every seed agreeing).",
            markdown(head, [[e238_panel.LABEL[m], *(f"{_cost_cell(cost[(m, t)], SEVENTHS)} · {_old_t(cost[(m, t)])}" for t in tables())]
                            for m in methods])]


# ---------------------------------------------------------------- K: a check of the MAR files

def variant_file(variant: str) -> Path:
    base = variant.split("_", 1)[0]
    return data.dataset_directory(base) / f"{variant}.csv"


def shifts(variant: str) -> dict[str, tuple[float, float]]:
    """Per feature, the share of hidden cells and the truth's mean over them minus over the observed ones, in the complete
    column's standard deviations; NaN for a driver, which hides none. Raises when the two files' rows differ."""
    spec = DatasetSpec.from_name(variant, None)
    complete = data.load_complete_sibling(spec)
    if complete is None:
        raise ValueError(f"{variant}: no complete sibling")
    hidden = pd.read_csv(variant_file(variant)).isna()
    out = {}
    for column in complete.columns.drop(spec.label_column):
        truth, gap = complete[column].to_numpy(dtype=float), hidden[column].to_numpy()
        shift = (truth[gap].mean() - truth[~gap].mean()) / truth.std() if gap.any() else float("nan")
        out[str(column)] = (float(gap.mean()), float(shift))
    return out


def render_mar() -> list[str]:
    summary, details = [], []
    for table in tables():
        mar, control = shifts(f"{table}_marf_60nan"), shifts(f"{table}_marfctl_60nan")
        rows = []
        for column, (share, shift) in mar.items():
            other_share, other = control[column]
            rows.append([column, f"{share:.1%}", f"{shift:+.3f}" if share else "driver", f"{other_share:.1%}",
                         f"{other:+.3f}" if other_share else "driver"])
        cells = []
        for side in (mar, control):
            size = np.abs([shift for share, shift in side.values() if share])
            cells += [f"{np.median(size):.3f}", f"{size.max():.3f}"]
        drivers = [column for column, (share, _) in mar.items() if not share]
        summary.append([table, str(len(mar) - len(drivers)), ", ".join(drivers), *cells])
        details += [f"### K · {table}", markdown(["column", "hidden, marf", "shift, marf", "hidden, control", "shift, control"], rows)]
    return ["## K. A check of the MAR files: hidden minus observed, in the complete table's standard deviations",
            "Per column, the truth's mean over the hidden cells minus its mean over the observed ones, divided by the complete "
            "(`_00nan`) column's standard deviation. The drivers lose no cell. The control hides as many cells uniformly. A column "
            "shifts under MAR as far as it is correlated with its drivers, so a small shift is no fault of the file.",
            markdown(["table", "columns with hidden cells", "drivers", "median abs. shift, marf", "largest, marf",
                      "median abs. shift, control", "largest, control"], summary), *details]


# ---------------------------------------------------------------- coverage and the read

def coverage(root: Path, reports: Path) -> tuple[str, bool]:
    """Files and folds found of those expected; no score. The panel's table holds every record J reads."""
    rows, missing = [], []
    arms = {experiment: block for specs in ({b: s[0] for b, s in BLOCKS.items()}, E237) for block, experiments in specs.items()
            for experiment in experiments.values()}
    for experiment, block in arms.items():
        runs = finished_runs(root, experiment)
        items = [Item(v, s, block) for v in grid(block, BLOCKS[block]) for s in SEEDS]
        absent = [i.name for i in items if not e238_panel.b2_complete(runs.get((i.variant, i.seed)), i)]
        rows.append([f"runs of `{experiment}` (five folds, ledgers)", f"{len(items) - len(absent)} / {len(items)}"])
        missing += [f"{experiment} {name}" for name in absent]
    files = {"recorded reports": [reports / f"{name}.md" for name in (*READERS, PANEL)],
             "K's tables": [variant_file(f"{t}_{level}") for t in tables() for level in ("00nan", "marf_60nan", "marfctl_60nan")]}
    for label, paths in files.items():
        absent = [path.name for path in paths if not path.exists()]
        rows.append([label, f"{len(paths) - len(absent)} / {len(paths)}"])
        missing += absent
    panel, complete = e238_panel.coverage(root, e238_panel.layout_of())
    text = markdown(["what", "found / expected"], rows) + "\n\nB2's records and every rival's, as E238's panel counts them:\n\n" + panel
    if missing:
        text += f"\n\n**Incomplete: {len(missing)} missing.** First of them: {', '.join(missing[:20])}{', …' if len(missing) > 20 else ''}."
    return text, complete and not missing


def read(root: Path, reports: Path, header: str, processes: int) -> tuple[str, int]:
    """The report and its exit code: 3 while a file is missing, 1 when a recorded report is not reproduced, 0 read."""
    title = "# E246 · Descriptives J, K and D17 (ticket 124; no call)"
    text, complete = coverage(root, reports)
    out = [title, header, "## Coverage", text]
    if not complete:
        return "\n\n".join([*out, "**NOT READ:** no score is shown until every file is there."]) + "\n", 3
    replays = [replay(PANEL, root, reports, processes)]
    with ProcessPoolExecutor(max_workers=processes) as pool:
        replays += pool.map(partial(replay, root=root, reports=reports), READERS, chunksize=1)
    off = {r.name: why for r in replays if (why := differs(r.texts[0], recorded(reports, r.name)))}
    if off:
        return "\n\n".join([*out, f"## NOT READ: {len(off)} recorded reports are not reproduced at 1/4",
                            "\n".join(f"- `{name}`: {why}" for name, why in sorted(off.items()))]) + "\n", 1
    return "\n\n".join([*out, *render_cost(costs(root)), *render_mar(), *render_ratio(replays)]) + "\n", 0


def provenance(argv: Sequence[str]) -> tuple[str, str]:
    """The panel's provenance line and refusal, extended to this file, tracked or not."""
    head, refused = e238_panel.provenance(argv)
    own = subprocess.run(["git", "status", "--porcelain", "--", "scripts/explore/e246_read.py"], cwd=REPO, capture_output=True,
                         text=True, check=False).stdout.strip()
    return head.split("\n\n")[1], refused or ("scripts/explore/e246_read.py is not committed as it stands" if own else "")


# ---------------------------------------------------------------- selftest: fabricated runs, records, reports and tables

T14 = 2.1447867  # Student's t, 97.5%, 14 degrees of freedom, from a table
NOISE = {1: -1e-3, 2: 1e-3, 3: -1e-3, 4: 1e-3, 5: 0.0}  # by fold, on each of the three seeds: sum of squares 12e-6
# The ticket's ratios written out, so that a wrong RATIOS fails here.
MARGIN_QUARTER, MARGIN_SEVENTHS = (T14 * float(np.sqrt((1 / 15 + ratio) * 12e-6 / 14)) for ratio in (1 / 4, 2 / 7))
EDGE = (MARGIN_QUARTER + MARGIN_SEVENTHS) / 2  # off 0 at 1/4, not at 2/7
SHIFT = {"better": -10 * EDGE, "just better": -1.01 * MARGIN_SEVENTHS, "edge better": -EDGE, "just none": -0.99 * MARGIN_QUARTER,
         "none": 0.0, "edge worse": EDGE, "worse": 3 * EDGE}
ARMS: dict[str, tuple[str, ...]] = {  # each arm against its block's v1, by variant in the grid's order
    "e236-b1-v2": ("better", "worse", "better", "worse", "better", "worse", "better", "edge worse", "better", "just none", "just better", "none"),
    "e237-b1-b2": ("edge better", *("none",) * 11),
    "e236-b2-v2": ("better", "edge better", "none", "none"),
    "e236-b2-v1row": ("edge better", "none", "none", "none"),
    "e236-b2-b2": ("none",) * 4,
    "e236-b3-v2": ("better", "better", "worse", "edge worse"),
    "e237-b3-b2": ("edge better", "none", "none", "worse"),
    "e236-b4-v2": ("none",) * 2, "e236-b4-b2": ("none",) * 2,
}
LEVEL = {1: 0.70, 2: 0.65, 3: 0.70, 4: 0.70}


def _fabricate(root: Path) -> None:
    """Every arm's runs and every offline record on the patched grids; an arm's impute_score is v1's plus its SHIFT and NOISE."""
    offline, e238 = root / "e236-offline", root / "e238-offline"
    for block, level in LEVEL.items():
        for i, variant in enumerate(grid(block, BLOCKS[block])):
            pop = e238_panel.population(variant)
            for seed in SEEDS:
                scores = pd.Series(dtype=float)
                for experiment in (f"e236-b{block}-v1", *(arm for arm in ARMS if arm[5:7] == f"b{block}")):
                    e236_read._fake_run(root, experiment, variant, seed, level, ledgers=True, population=pop)
                    path = next((root / experiment / f"{variant}_s{seed}").rglob("raw_fold_metrics.csv"))
                    raw = pd.read_csv(path)
                    if experiment not in ARMS:
                        scores = raw[f"impute/{pop}/impute_score"]
                        continue
                    raw[f"impute/{pop}/impute_score"] = scores + raw["fold"].map(NOISE) + SHIFT[ARMS[experiment][i]]
                    for classic in ("knn10", "hgb", "lgbm", "ice", "softimpute"):  # never the best of their tier
                        raw[f"impute/{pop}/baseline/{classic}/impute_score"] = 0.95
                    raw.to_csv(path, index=False)
                e236_read._fake_offline(offline / "tabpfn", variant, seed, "tabpfn", 0.9, population=pop)
                if pop == "masked":
                    e236_read._fake_offline(offline / "tabpfn", variant, seed, "tabpfn", 0.9, population=pop, suffix="_ctx20")
                if block == 1:
                    e236_read._fake_offline(offline / "remasker", variant, seed, "remasker", 0.9)
                if block in (2, 3):
                    home = root / "e238-slurm-letter" if variant.startswith("letter") else e238
                    e238_read._fake_csv(home / "remasker", variant, seed, {"remasker": 0.9})
                if variant.endswith("_probit_60nan"):
                    e238_read._fake_csv(e238 / "notmiwae", variant, seed, {"notmiwae_mean": 0.9, "notmiwae_draws": 0.95})
                e238_read._fake_csv(e238 / "macode", variant, seed, {"macode": 0.99 if block == 3 else 0.9}, population=pop)


def _shown(main_: Callable[[list[str]], None], *argv: str) -> str:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        main_(list(argv))
    return out.getvalue()


def _write_reports(root: Path, reports: Path, panel: str) -> None:
    """The recorded reports, printed by the readers' own command lines, untouched by ``readers_at``."""
    reports.mkdir()

    def write(name: str, text: str, comment: str = "<!-- Single read; copied verbatim. -->\n\n") -> None:
        (reports / f"{name}.md").write_text(comment + text, encoding="utf-8")

    where = ("--root", str(root))
    for block in (1, 2, 3, 4):
        write(f"e236-block{block}", _shown(e236_read.main, str(block), *where))
        write(f"e238-macode-b{block}", _shown(e238_read.main, "macode", str(block), *where))
    write("e236-block2-ablation-by-rate", _shown(e236_read.main, "2", "--ablation-by-rate", *where), "")
    for block in (1, 3):
        write(f"e237-block{block}", _shown(e236_read.main, str(block), "--e237", *where))
    for block in (2, 3):
        write(f"e238-remasker-b{block}", _shown(e238_read.main, "remasker", str(block), *where))
    write("e238-notmiwae", _shown(e238_read.main, "notmiwae", *where))
    with patch.object(e236_baselines, "BLOCK1", reports / "e236-block1.md"):
        write("e236-block1-baselines", _shown(e236_baselines.main, *where), "")
        write("e237-block1-baselines", _shown(e236_baselines.main, "--e237", *where))
    write(PANEL, panel)


def _by_hand(frame: pd.DataFrame, method: str, measure: str, ratio: float) -> str | None:
    """A panel verdict without ``compare``: the interval written out, for a variant with its 15 fold pairs."""
    if f"{method}/{measure}" not in frame.columns:
        return None
    diffs = [a - b for a, b in zip(frame[f"model/{measure}"], frame[f"{method}/{measure}"]) if a == a and b == b]
    if not diffs:
        return None
    assert len(diffs) == 15
    mean = sum(diffs) / 15
    margin = T14 * (sum((d - mean) ** 2 for d in diffs) / 14 * (1 / 15 + ratio)) ** 0.5
    sign = 0 if abs(mean) <= margin else 1 if mean > 0 else -1
    return {0: "none", 1: "worse", -1: "better"}[-sign if measure == "macro_f1_cat" else sign]


def selftest(processes: int = 2) -> None:
    # The call lines, in the four shapes the readers print, and a line that carries no call.
    lines = {"- **Primary call, v2 against v1: MIXED**": ("v2 against v1", "MIXED"), "- **Call, B2 against v2: REFUTED**": ("B2 against v2", "REFUTED"),
             "- v2 against bar: **supported**, better / none / worse 15 / 1 / 0": ("v2 against bar", "supported"),
             "- **B2 against not-MIWAE (mean fill): B2 AHEAD**, better": ("B2 against not-MIWAE (mean fill)", "B2 AHEAD")}
    for line, wanted in lines.items():
        assert block_calls(f"## 2. Calls\n\n{line}\n") == dict([wanted]), line
    assert not block_calls("## 2. Call\n\n- B2 against not-MIWAE (draws fill) (descriptive, no call): better / none / worse 1 / 2 / 1\n")
    assert differs("a\nb\n", "a\nb\n") is None and differs("a\nc\nd\n", "a\nb\n") == "3 of 3 lines, first at line 2 (the comment line aside)"
    assert 0.99 * MARGIN_QUARTER < MARGIN_QUARTER < EDGE < MARGIN_SEVENTHS

    six = ("wdbc", "segment", "texture", "diabetes", "wall-robot-navigation", "climate-model-simulation-crashes")
    two = ("vehicle", "letter")
    small = {1: ["wdbc_20nan"], 3: ["vehicle_probit_60nan"]}  # the panel's own fabricated tables, in a root of their own
    panel_read, panel_coverage, interval = e238_panel.read, e238_panel.coverage, e236_read.__dict__["nadeau_bengio_interval"]
    with tempfile.TemporaryDirectory() as tmp:
        root, reports, panel_root, datasets = (Path(tmp) / name for name in ("explore", "reports", "panel", "datasets"))
        prepared = e238_panel._fabricate(panel_root, small)

        def small_read(root: Path, layout: object, header: str, processes: int) -> tuple[str, int]:
            return panel_read(panel_root, small, header, processes, prepared)

        def small_coverage(root: Path, layout: object) -> tuple[str, bool]:
            return panel_coverage(panel_root, small)

        with (patch.dict(BLOCKS, {1: (BLOCKS[1][0], six, ("20nan", "80nan")), 2: (BLOCKS[2][0], two, ("20nan", "60nan")),
                                  3: (BLOCKS[3][0], two, BLOCKS[3][2])}),
              patch.object(e236_read, "MIMIC_GRID", ("mimic-sofa_natural", "mimic-sofa-donor_tmatch_20nan")),
              patch.object(e238_read, "SECONDARY", two), patch.object(e236_baselines, "PRIMARY", six),
              patch.object(e236_baselines, "MCAR", ("20nan", "80nan")),
              patch.object(e236_baselines, "render", partial(e236_baselines.render, tables=six, levels=("20nan", "80nan"))), patch.object(data, "PROCESSED_DATASETS", datasets),
              patch.object(e238_panel, "read", small_read), patch.object(e238_panel, "coverage", small_coverage)):
            _fabricate(root)
            _write_reports(root, reports, small_read(root, None, "# The panel\n\nRead 2026-12-20 from commit `x`.", processes)[0])
            # K's tables. On `a`, truth 0..3: hiding 2 and 3 gives 2.5 - 0.5 over sd sqrt(1.25); hiding 0 and 3 gives 0. `c` does not move.
            nan = float("nan")
            complete = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0], "b": [5.0, 5.0, 1.0, 1.0], "c": [1.0, 2.0, 2.0, 1.0], "driver": [1.0, 2.0, 3.0, 4.0], "class": [0, 1, 0, 1]})
            for table in two:
                (datasets / table).mkdir(parents=True)
                for level, frame in (("00nan", complete), ("marf_60nan", complete.assign(a=[0.0, 1.0, nan, nan], b=[5.0, 5.0, nan, 1.0], c=[nan, 2.0, nan, 1.0])),
                                     ("marfctl_60nan", complete.assign(a=[nan, 1.0, 2.0, nan], b=[nan, 5.0, nan, 1.0], c=[1.0, nan, 2.0, nan]))):
                    frame.to_csv(datasets / table / f"{table}_{level}.csv", index=False)

            rendered: list[Replay] = []

            def kept_ratio(replays: Sequence[Replay], real: Callable[[Sequence[Replay]], list[str]] = render_ratio) -> list[str]:
                rendered.extend(replays)
                return real(replays)

            here = sys.modules[__name__]
            with patch.object(here, "render_ratio", kept_ratio):
                text, code = read(root, reports, "header", processes)
            assert code == 0 and [r.name for r in rendered] == [PANEL, *READERS], text
            assert e236_read.__dict__["nadeau_bengio_interval"] is interval and e238_read.gather.__module__ == e238_read.__name__

            # D17 on the readers of E236-E238: the seven changes set by hand, one of them printed by two reports.
            panel, *others = rendered
            replays = {r.name: r for r in others}
            changed = {name: {key: pair for key, pair in r.verdicts.items() if pair[0] != pair[1]} for name, r in replays.items()}
            assert {name: keys for name, keys in changed.items() if keys} == {
                "e236-block1": {("v2", "v1", "impute_score", "diabetes_80nan"): ("worse", "none")},
                "e236-block2": {("v2", "v1", "impute_score", "vehicle_60nan"): ("better", "none"),
                                ("v1+row", "v1", "impute_score", "vehicle_20nan"): ("better", "none")},
                "e236-block2-ablation-by-rate": {("v1+row", "v1", "impute_score", "vehicle_20nan"): ("better", "none")},
                "e236-block3": {("v2", "v1", "impute_score", "letter_probit_60nan"): ("worse", "none")},
                "e237-block1": {("B2", "v1", "impute_score", "wdbc_20nan"): ("better", "none")},
                "e237-block3": {("B2", "v1", "impute_score", "vehicle_marf_60nan"): ("better", "none")}}, changed
            for needle in (
                    "- `e236-block1`, v2 against v1: MIXED (6 / 2 / 4) → SUPPORTED (6 / 3 / 3)",  # at most 3 worse
                    "- `e236-block2`, v2 against v1: supported (2 / 2 / 0) → mixed (1 / 3 / 0)",  # half of 4 better
                    "- `e236-block3`, v2 against v1: mixed (2 / 0 / 2) → supported (2 / 1 / 1)",  # at most 1 worse
                    "- `e237-block3`, B2 against v1: mixed (1 / 2 / 1) → refuted (0 / 3 / 1)",  # more worse than better
                    "### D17.3 Block-level calls that change: 4 of 35",
                    "| `e236-block1` | v2 against bar | no call | 12 / 0 / 0 | no call | 12 / 0 / 0 | no |",  # 6 tables: Holm p 5 / 32
                    "| `e238-macode-b1` | B2 against MaCoDE | B2 AHEAD OF MACODE | 12 / 0 / 0 | B2 AHEAD OF MACODE | 12 / 0 / 0 | no |",
                    "| `e238-notmiwae` | B2 against not-MIWAE (mean fill) | B2 AHEAD | 2 / 0 / 0 | B2 AHEAD | 2 / 0 / 0 | no |",
                    "| **E236, as printed** |", "| v1+row | v1 | impute_score | better → none | 1 | vehicle_20nan | e236-block2, e236-block2-ablation-by-rate |"):
                assert needle in text, (needle, text)
            # What is counted is what is printed: these sections' tallies hold every one of the report's verdicts.
            for name, heads in (("e236-block1", ("3.", "4.")), ("e237-block1", ("3.", "4.")), ("e236-block3", ("3.", "4.")),
                                ("e237-block3", ("3.", "4.")), ("e236-block1-baselines", ("Against each",)),
                                ("e237-block1-baselines", ("Against each",))):
                for i in (0, 1):
                    sections = re.split(r"^## ", replays[name].texts[i], flags=re.MULTILINE)
                    tallies = [line.strip("| ").split(" | ")[-1] for s in sections if s.startswith(heads) for line in s.splitlines()
                               if re.search(r"\d+ / \d+ / \d+ \|$", line)]
                    counted = _tally([pair[i] for pair in replays[name].verdicts.values()])
                    assert counted == " / ".join(map(str, np.sum([[int(n) for n in t.split(" / ")] for t in tallies], axis=0))), (name, counted, tallies)
            # The panel's verdicts, recomputed without its code; the row counting each comparison once.
            tasks, runs = e238_panel.tasks_of(panel_root, small, prepared)
            arms = e238_panel.assemble(e238_panel.run_items(tasks, processes), panel_root, runs).arms
            hand = {("B2", m, x, v): (_by_hand(f, m, x, 1 / 4), _by_hand(f, m, x, 2 / 7))
                    for arm in arms.values() for v, f in arm.items() for m in METHODS for x in e238_panel.MEASURES}
            assert panel.verdicts == {key: pair for key, pair in hand.items() if pair[0] is not None} and len(panel.verdicts) > 80
            everything = [r.verdicts for r in (*replays.values(), panel)]
            once_each = {key for verdicts in everything for key in verdicts}
            assert f"| **all, as printed** | {sum(map(len, everything))} | " in text and f"| **all, each comparison once** | {len(once_each)} | " in text
            assert len(once_each) < sum(map(len, everything))
            key = ("B2", "macode", "dist_score", "wdbc_20nan")  # one comparison, two reports, two verdicts: counted once and named
            pair_text = "\n".join(render_ratio([Replay("e238-macode-b1", ("", ""), {key: ("better", "none")}), Replay(PANEL, ("", ""), {key: ("none", "none")})]))
            assert "| **all, each comparison once** | 1 | 1 | 1 | 0 | 1 / 0 / 0 | 0 / 1 / 0 |" in pair_text, pair_text
            assert "| **all, as printed** | 2 | 1 |" in pair_text and "differ: B2 against MaCoDE, dist_score, wdbc_20nan." in pair_text, pair_text
            assert "two reports differ: none." in "\n".join(render_ratio([*replays.values()]))

            # J: MaCoDE goes from 0.9 to 0.99 (each plus fold / 1000), mean/mode stays at 1, ReMasker does not move.
            cost = costs(root)
            assert set(cost) == {(m, t) for m in ("b2", *CLASSICS, "remasker", "macode", "tabpfn") for t in two}, set(cost)
            values = [0.09 / (0.9 + fold / 1000) for fold in range(1, 6)] * 3
            mean = sum(values) / 15
            margin = T14 * (sum((v - mean) ** 2 for v in values) / 14 * (1 / 15 + 0.25)) ** 0.5
            assert np.allclose(nadeau_bengio_interval(cost[("macode", "vehicle")]), (mean, mean - margin, mean + margin), rtol=1e-6)
            assert f"| MaCoDE | {mean:+.1%} [{mean - margin:+.1%}, {mean + margin:+.1%}] |" in text and mean > 0.09, text
            spread = pd.Series([0.1, -0.1, 0.1, -0.1, 0.0] * 3, index=cost[("macode", "vehicle")].index)  # sd sqrt(0.12 / 14), mean 0
            at = [f"+0.0% [-{100 * m:.1f}%, +{100 * m:.1f}%]" for m in (T14 * (0.12 / 14 * (1 / 15 + ratio)) ** 0.5 for ratio in (1 / 4, 2 / 7))]
            main_table, beside = render_cost({("macode", t): spread for t in two})[2::2]
            assert at[0] != at[1] and f"| MaCoDE | {at[0]} | {at[0]} |" in main_table and f"| MaCoDE | {at[1]} · no sign | {at[1]} · no sign |" in beside, beside
            assert "| mean/mode | +0.0% [+0.0%, +0.0%] |" in text and "| ReMasker | +0.0% [+0.0%, +0.0%] · no sign |" in text, text
            assert _old_t(cost[("b2", "letter")]) == "above 0" and _old_t(-cost[("b2", "letter")]) == "below 0"
            by_fold = {}
            for block, variant in ((2, "letter_60nan"), (3, "letter_probit_60nan")):
                raw = pd.read_csv(next((root / B2_ARMS[block] / f"{variant}_s7002").rglob("raw_fold_metrics.csv")))
                by_fold[block] = float(raw.loc[raw["fold"] == 4, "impute/induced/impute_score"].iloc[0])
            assert np.isclose(cost[("b2", "letter")][(7002, 4)], by_fold[3] / by_fold[2] - 1, rtol=1e-12)
            assert _cost_cell(cost[("b2", "letter")].where(lambda s: s.index.get_level_values("fold") != 5), QUARTER).endswith("] (12 folds)")

            # K: 2 / sqrt(1.25) and 0 on `a`; on `b` (sd 2) 1 - 11/3 over 2 and 3 - 3.
            mar, control = shifts("vehicle_marf_60nan"), shifts("vehicle_marfctl_60nan")
            assert np.isclose(mar["a"][1], 2 / 1.25 ** 0.5) and np.isclose(mar["b"][1], -4 / 3) and mar["driver"][0] == 0.0, mar
            assert control["a"] == (0.5, 0.0) and control["b"] == (0.5, 0.0) and "class" not in mar, control
            assert "| a | 50.0% | +1.789 | 50.0% | +0.000 |" in text and "| driver | 0.0% | driver | 0.0% | driver |" in text, text
            assert "| vehicle | 3 | driver | 1.333 | 1.789 | 0.000 | 0.000 |" in text, text

            # Nothing is shown while a file is missing, whichever part reads it.
            run = finished_runs(root, "e236-b1-v1")[("wdbc_20nan", 7002)]
            for path, needle in ((run / "imputation" / "imputation_fold_3_cells.csv", "e236-b1-v1 wdbc_20nan_s7002"),
                                 (finished_runs(root, "e237-b3-b2")[("letter_marf_60nan", 7003)] / "imputation" / "imputation_fold_5_cells.csv",
                                  "e237-b3-b2 letter_marf_60nan_s7003"),
                                 (reports / "e237-block3.md", "e237-block3.md"), (datasets / "letter" / "letter_marfctl_60nan.csv", "letter_marfctl_60nan.csv"),
                                 (record_path("macode", Item("wdbc_20nan", 7001, 1), panel_root), "MaCoDE record wdbc_20nan_s7001")):
                kept = path.read_bytes()
                path.unlink()
                stopped, code = read(root, reports, "header", processes)
                assert code == 3 and needle in stopped and "NOT READ" in stopped and "## J" not in stopped and "[+" not in stopped, stopped
                path.write_bytes(kept)
            # Nor when a recorded report differs from its rendering at 1/4 by one digit.
            path = reports / "e238-macode-b2.md"
            kept_text = path.read_text(encoding="utf-8")
            path.write_text(kept_text.replace("4 / 0 / 0", "3 / 1 / 0", 1), encoding="utf-8")
            with patch.object(here, "READERS", {"e238-macode-b2": READERS["e238-macode-b2"]}):
                stopped, code = read(root, reports, "header", processes)
            assert code == 1 and "- `e238-macode-b2`: 1 of " in stopped and "## J" not in stopped and "D17.1" not in stopped, stopped


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=("coverage", "read"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the explore directory (runs, records, fills)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    if args.mode is None:
        parser.error("coverage, read or --selftest")
    if args.mode == "coverage":
        text, complete = coverage(args.root, REPORTS)
        print(text)
        sys.exit(0 if complete else 3)
    header, refused = provenance(sys.argv if argv is None else ["e246_read.py", *argv])
    if refused:
        sys.exit(f"read refused: {refused}")
    text, code = read(args.root, REPORTS, header, e238_panel.PROCESSES)
    print(text, end="")
    sys.exit(code)


if __name__ == "__main__":
    main()

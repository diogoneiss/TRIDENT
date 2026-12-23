"""B2 against GAIN on Blocks 1-3 (E253, ticket imputation-protocol/129) and against HyperImpute on the MIMIC transplants (E260, 128).

    uv run --no-sync --python 3.11 python -B scripts/explore/e253_read.py {e253|e260} coverage [--root DIR]
    uv run --no-sync --python 3.11 python -B scripts/explore/e253_read.py {e253|e260} read [--root DIR] > docs/reports/<report>.md
    uv run --no-sync --python 3.11 python -B scripts/explore/e253_read.py --selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set. The files, checks, pairing and tables are E242's
(``e242_read``, not edited: ``opponent`` points it at the study's directory, imputer and label). ``coverage`` reads no score
and exits 3 while anything is missing; ``read`` then prints that coverage alone. ``read`` also refuses on uncommitted code,
and prints no score (exit 1) when a check fails: ``e242_read.problems_of``, a wrong transductive flag, and for GAIN
``loss_alpha`` other than 100 on an ok fold.

e253, GAIN (inductive). Block 1: two-sided Wilcoxon over the 12 tables on ``impute_score``, Holm over the family of two.
HyperImpute's p is computed again from E242's files, whose read is public, and must print as the published 0.0522. Blocks 2
and 3: ``tally_call``. e260, HyperImpute (transductive): descriptive, no call. With a failed fold there are two reads:
failed folds dropped from both sides, then each at 1.0 for the opponent.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")
    os.environ.setdefault("PANEL_PROCESSES", "8")  # read by e238_panel as it is imported

import argparse  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Callable, Iterator, Mapping, Sequence  # noqa: E402
from contextlib import contextmanager, redirect_stdout  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.external_imputer_run import FOLDS, fold_directory  # noqa: E402
from scripts.experiments.report_common import holm, table_of  # noqa: E402
from scripts.explore import e242_read as e242  # noqa: E402
from scripts.explore.e236_read import (  # noqa: E402
    BLOCKS, SEEDS, Across, Arm, _num, _p, _pct, across, compare, counts, grid, level_of, read_offline,
)
from scripts.explore.e238_panel import LABEL, MEASURES, PROCESSES, Item, Layout, Task, _fabricate, provenance  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.e241_read import RULES  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, HIGHER_IS_BETTER, finished_runs, markdown, nadeau_bengio_interval  # noqa: E402
from src.training.types import PreparedDataset  # noqa: E402

PUBLISHED = "0.0522"  # HyperImpute's Block 1 p, docs/reports/e242-hyperimpute.md
LOSS_ALPHA = 100


@dataclass(frozen=True)
class Study:
    experiment: str
    imputer: str
    label: str  # says inductive or transductive wherever it is printed
    transductive: bool
    title: str
    about: str


STUDIES = {
    "e253": Study("e253-gain", "gain", "GAIN (inductive)", False, "E253: B2 against GAIN (inductive), Blocks 1–3 (ticket 129)",
                  "**GAIN (inductive) is fitted on the fold's training rows only, as B2 is.** `GainImputation` of hyperimpute 0.1.17 with `loss_alpha` 100, "
                  "which the stock class drops. Test values outside the training range enter unclipped. No table or seed here is fresh for B2."),
    "e260": Study("e260-hyperimpute-mimic", "hyperimpute", e242.HI, True,
                  f"E260: B2 against {e242.HI} on the MIMIC transplants, descriptive, no call (ticket 128)",
                  f"**{e242.HI} is fitted on the training rows stacked on the test rows, without the label, so it sees the test rows' observed cells; B2 is "
                  "inductive.** E242's worker unchanged: package defaults of 0.1.17, column types from TRIDENT's lists, xgboost objective resets counted below."),
}


def layout_of(name: str) -> dict[int, list[str]]:
    return e242.layout_of() if name == "e253" else {4: [v for v in grid(4, BLOCKS[4]) if level_of(v) == "tmatch_20nan"]}


@contextmanager
def opponent(study: Study) -> Iterator[None]:
    """``e242_read`` on this study's files. Its pool forks inside the block, so the workers see it (``read`` checks that)."""
    with mock.patch.multiple(e242, EXPERIMENT=study.experiment, NAME=study.imputer, HI=study.label, STEM=f"impute/induced/baseline/{study.imputer}"):
        yield


# ---------------------------------------------------------------- coverage and flags: no score is read

def coverage(study: Study, root: Path, layout: Layout) -> tuple[str, bool, list[e242.Source]]:
    with opponent(study):
        text, complete, sources = e242.coverage(root, layout)
    if study.imputer == "gain":  # Holm needs HyperImpute's Block 1
        more, whole, _ = e242.coverage(root, {1: layout[1]})
        text, complete = f"{text}\n\nFor Holm, {e242.HI} on Block 1 (E242, already read):\n\n{more}", complete and whole
    return text, complete, sources


def flag_problems(study: Study, sources: Sequence[e242.Source]) -> list[str]:
    """What each ok fold's result.json says of how it was run."""
    found = []
    for source in sources:
        for k, result in source.ok.items():
            if result["transductive"] is not study.transductive:
                found.append(f"{source.item.name} fold {k}: transductive is not {study.transductive}")
            if study.imputer == "gain" and result.get("loss_alpha") != LOSS_ALPHA:
                found.append(f"{source.item.name} fold {k}: loss_alpha is not {LOSS_ALPHA}")
    return found


# ---------------------------------------------------------------- the calls and tables

def final_call(adjusted: float, ahead: bool | None) -> str:
    if not adjusted < 0.05 or ahead is None:
        return "no call"
    return "B2 ahead" if ahead else "B2 behind"


def family(hyper: Across, gain: Across) -> dict[str, tuple[float, str]]:
    """Holm over the family of two on the raw p (an untestable p counts as 1): opponent -> adjusted p, final call."""
    tests = {"hyperimpute": hyper, "gain": gain}
    adjusted = holm({name: test.p if np.isfinite(test.p) else 1.0 for name, test in tests.items()})
    return {name: (adjusted[name], final_call(adjusted[name], test.a_ahead)) for name, test in tests.items()}


def block1_text(hyper: Across, b2: Arm, arm: Arm, label: str) -> str:
    pairs = compare(b2, "model", arm, "hyper", "impute_score")
    gain, calls = across(pairs, "impute_score"), {}
    for name, test in (("gain", gain), ("hyperimpute", hyper)):
        adjusted, call = family(hyper, gain)[name]
        calls[name] = (f"{call.upper()}.** Two-sided Wilcoxon over {test.tables} tables: p {_p(test.p)}, Holm's adjusted p {_p(adjusted)}, median table gap "
                       f"{_pct(test.median)}. Beside, no call: 5p {_p(min(1.0, 5 * test.p))}, descriptive")
    return (f"**Block 1 call, B2 against {label}: {calls['gain']}; better / none / worse {' / '.join(map(str, counts(pairs)))}.\n\n"
            f"**Block 1 call, B2 against {e242.HI}, final: {calls['hyperimpute']}. Computed again from E242's files.\n\n"
            f"Rule: Holm over this batch's opponents, {e242.HI} and {label}. B2 ahead or behind when the adjusted p < 0.05; no call otherwise.")


def render_block(study: Study, block: int, variants: Sequence[str], b2: Arm, arm: Arm, measures: Sequence[str], hyper: Across | None) -> list[str]:
    with opponent(study):
        out = e242.render_block(block, variants, b2, arm, measures)
    if block == 1:
        if hyper is None or not out[1].startswith("**Block 1 call"):
            raise ValueError("Block 1 needs HyperImpute's test and e242_read's call paragraph to replace")
        out[1] = block1_text(hyper, {v: b2[v] for v in variants if v in b2}, {v: arm[v] for v in variants if v in arm}, study.label)
    return out


def render_descriptive(study: Study, variants: Sequence[str], b2: Arm, arm: Arm, measures: Sequence[str]) -> list[str]:
    """E260: every measure of every variant; the rules judge the difference with lower as better."""
    rows, absent = [], []
    for variant in variants:
        for m in measures:
            pair = compare({v: b2[v] for v in b2 if v == variant}, "model", arm, "hyper", m).get(variant)
            if pair is None:
                absent.append(f"- {variant}: {LABEL[m]} absent, no fold pair has it")
                continue
            both = b2[variant].merge(arm[variant], on=["seed", "fold"], validate="one_to_one").dropna(subset=[f"model/{m}", f"hyper/{m}"])
            both = both.assign(diff=both[f"model/{m}"] - both[f"hyper/{m}"])
            mean, low, high = nadeau_bengio_interval(both["diff"])
            judged = both.assign(diff=-both["diff"]) if m in HIGHER_IS_BETTER else both
            rows.append([variant, LABEL[m], str(pair.folds), _num(pair.a), _num(pair.b), _pct(pair.gap), f"{mean:+.4f} [{low:+.4f}, {high:+.4f}]",
                         *(rule(judged) for rule in RULES.values())])
    table = markdown(["variant", "measure", "fold pairs", "B2", study.label, "gap", "difference, NB 1/4 95%", *RULES], rows) if rows else "none."
    return [f"## Per variant and measure: B2 against {study.label}", table, *(["\n".join(absent)] if absent else [])]


def render_gain(study: Study, layout: Layout, sources: Sequence[e242.Source]) -> list[str]:
    rows = []
    for block, variants in layout.items():
        for table in dict.fromkeys(map(table_of, variants)):
            ok = [r for s in sources if s.item.block == block and table_of(s.item.variant) == table for r in s.ok.values()]
            if not ok:
                continue
            seconds, held = [r["seconds_impute"] for r in ok], [sum(r["constant_column_test_values"].values()) for r in ok]
            largest = [r["largest_scaled_test_input"] for r in ok]
            rows.append([str(block), table, str(len(ok)), f"{np.median(seconds):.1f}", f"{max(seconds):.1f}", f"{max(r['peak_rss_mb'] for r in ok):.0f}",
                         str(sum(held)), str(sum(n > 0 for n in held)), str(sum(x > 1 for x in largest)), str(sum(x > 3 for x in largest))])
    return [f"## Beside, no call: how {study.label} ran (ok folds)",
            f"`loss_alpha` was {LOSS_ALPHA} on every ok fold. Held values: test values of a numerical column constant in training, shown to the network as that "
            "constant. Out of range: the largest absolute test input after min–max scaling, where training spans 0 to 1; a value below the training minimum "
            "by less than one range is not seen by it.",
            markdown(["block", "table", "folds", "median seconds", "most seconds", "most peak MB", "held values", "folds with one",
                      "folds with an input over 1", "folds with an input over 3"], rows)]


def read(study: Study, root: Path, layout: Layout, header: str, processes: int, prepared: Mapping[str, PreparedDataset] | None = None,
         published: str = PUBLISHED) -> tuple[str, int]:
    """The report and its exit code: 3 while anything is missing (coverage only), 1 when a check fails (no score), 0 read."""
    text, complete, sources = coverage(study, root, layout)
    if not complete:
        return f"{header}\n\n## Coverage: NOT READ\n\n{text}\n", 3

    def refuse(problems: Sequence[str]) -> tuple[str, int]:
        return f"{header}\n\n## NOT READ: {len(problems)} checks failed\n\n" + "\n".join(f"- {p}" for p in problems) + "\n", 1

    if problems := flag_problems(study, sources):
        return refuse(problems)
    csv = root / study.experiment / "csv"
    csvs = read_offline(csv, [v for variants in layout.values() for v in variants])
    flag = f"impute/induced/baseline/{study.imputer}/transductive"
    if problems := [f"{v}: the CSV's transductive flag is not {int(study.transductive)}" for v, f in csvs.items() if (f[flag] != study.transductive).any()]:
        return refuse(problems)
    # item_unit opens all five fills files, so an item with a failed fold is not scored again: score's own checks stand.
    tasks = [Task(s.item, s.run, {} if s.failed else {study.imputer: csv / "fills"}, (prepared or {}).get(s.item.variant)) for s in sources if s.run is not None]
    with opponent(study):
        units = e242.run_units(tasks, processes)
        parts: dict[str, list[pd.DataFrame]] = {}
        for unit in sorted(units, key=lambda u: u.item.name):
            parts.setdefault(unit.item.variant, []).append(unit.b2)
        b2 = {v: pd.concat(frames, ignore_index=True) for v, frames in parts.items()}
        problems = e242.problems_of(units, b2, {v: f.assign(**{flag: 1.0}) for v, f in csvs.items()})  # its flag check wants 1; ours is above
        arm = e242.hyper_arm(csvs)
    whole = {s.item for s in sources if not s.failed}
    problems += [f"{u.item.name}: {len(u.fills)} of 5 folds' fills scored again" for u in units if u.item in whole and not u.problems and len(u.fills) != len(FOLDS)]
    hyper = None
    if study.imputer == "gain":
        theirs = e242.hyper_arm(read_offline(root / e242.EXPERIMENT / "csv", list(layout[1])))
        hyper = across(compare({v: b2[v] for v in layout[1]}, "model", theirs, "hyper", "impute_score"), "impute_score")
        if _p(hyper.p) != published:
            problems.append(f"{e242.HI}: Block 1's p from E242's files is not the published {published}")
    if problems:
        return refuse(problems)
    failed = [(s.item.variant, s.item.seed, k) for s in sources for k in s.failed]
    calls = "Only the lines that start \"Block n call\" are calls." if hyper else "Descriptive, no call."
    out = [header,
           f"Induced cells. Gap = (B2 − {study.label}) / {study.label} of the paired fold means, negative means B2 lower. Better means lower for impute_score, "
           "RMSE, MAE, dist_score and sw_score, higher for macro-F1. NB: Nadeau–Bengio 95% interval at that test/train ratio (1/4 primary, 2/7 the folds' "
           f"real ratio); old t: plain t interval with every seed agreeing. {calls}",
           study.about, "## Coverage", text]
    reads: list[tuple[str, Arm, Sequence[str]]] = [("The read" + (": failed folds dropped from both sides (first of two)" if failed else ""), arm, MEASURES)]
    if failed:
        reads.append((f"The second read: each failed fold of {study.label} at {e242.FAILED_SCORE} on impute_score, dist_score and sw_score",
                      e242.with_failed(arm, failed), e242.RATIOS))
    for title, side, measures in reads:
        out.append(f"# {title}")
        for block, variants in layout.items():
            out += (render_block(study, block, variants, b2, side, measures, hyper) if hyper else render_descriptive(study, variants, b2, side, measures))
    if hyper:
        out += render_gain(study, layout, sources)
    else:
        with opponent(study):
            out += e242.render_beside(layout, sources, b2, arm, root / study.experiment / "work")
    return "\n\n".join(out) + "\n", 0


def header_of(study: Study, argv: Sequence[str]) -> tuple[str, str]:
    """``e238_panel.provenance`` under this read's title; it lists no untracked reader but its own, so this file is asked here."""
    head, refused = provenance(argv)
    own = subprocess.run(["git", "status", "--porcelain", "--", str(Path(__file__).resolve())], cwd=REPO, capture_output=True, text=True, check=True)
    return (f"# {study.title}\n\n{head.split(chr(10) * 2, 1)[1]}",
            refused.replace(" (ticket 120)", "") or ("e253_read.py is not committed" if own.stdout.strip() else ""))


# ---------------------------------------------------------------- selftest: fabricated arms, runs and results

def _selftest_calls() -> None:
    gain, layout = STUDIES["e253"], layout_of("e253")
    assert {b: len(v) for b, v in layout.items()} == {1: 48, 2: 16, 3: 8}
    assert layout_of("e260") == {4: [f"mimic-{t}-donor_tmatch_20nan" for t in ("sofa", "cardio", "wide")]}

    # Holm of two by hand: (HyperImpute's p, GAIN's p) -> adjusted p of each.
    for p, q, want in ((0.01, 0.03, (0.02, 0.03)), (0.03, 0.01, (0.03, 0.02)), (0.01, 0.012, (0.02, 0.02)), (0.03, 0.03, (0.06, 0.06)),
                       (0.04, 0.026, (0.052, 0.052)), (0.0522, 0.02, (0.0522, 0.04)), (0.0522, 0.03, (0.06, 0.06)), (0.02, 0.3, (0.04, 0.3)),
                       (0.03, 0.05, (0.06, 0.06)), (0.01, 0.05, (0.02, 0.05)), (0.01, float("nan"), (0.02, 1.0))):
        for ahead, said in ((True, "B2 ahead"), (False, "B2 behind"), (None, "no call")):
            got = family(Across(12, 0.0, p, ahead), Across(12, 0.0, q, ahead))
            for name, adjusted in zip(("hyperimpute", "gain"), want):
                assert np.isclose(got[name][0], adjusted) and got[name][1] == (said if adjusted < 0.05 else "no call"), (p, q, name, got)
    got = family(Across(12, 0.0, 0.01, True), Across(12, 0.0, 0.01, False))  # each opponent keeps its own direction
    assert got["hyperimpute"][1] == "B2 ahead" and got["gain"][1] == "B2 behind", got

    # Block 1: table i's gap is i% (ranks 1-12), B2 ahead except on the ranks listed. Of the 4,096 sign patterns 1, 43, 55 and 1
    # have the smaller rank sum at most 0, 10, 11 and 0, and p is twice that share.
    rank = {t: i for i, t in enumerate(dict.fromkeys(map(table_of, layout[1])), start=1)}
    for behind, patterns, p, printed, call, theirs in (
            ((), 1, 0.0522, "0.000977", "B2 AHEAD", "NO CALL"), ((10,), 43, 0.0522, "0.042", "B2 AHEAD", "NO CALL"),
            ((11,), 55, 0.0522, "0.0537", "NO CALL", "NO CALL"), ((11,), 55, 0.01, "0.0269", "B2 AHEAD", "B2 AHEAD"),
            (tuple(range(1, 13)), 1, 0.0522, "0.000977", "B2 BEHIND", "NO CALL")):
        gaps = {v: rank[table_of(v)] / 100 * (1 if rank[table_of(v)] in behind else -1) for v in layout[1]}
        arms = e242._arms({**gaps, layout[2][0]: 0.9})  # a variant of another block stays out
        text = "\n\n".join(render_block(gain, 1, layout[1], *arms, MEASURES, Across(11, -0.057, p, True)))
        raw, lost, median = 2 * patterns / 4096, 4 * len(behind), np.median(list(gaps.values()))
        assert (f"**Block 1 call, B2 against GAIN (inductive): {call}.** Two-sided Wilcoxon over 12 tables: p {raw:.3g}, Holm's adjusted p {printed}, median table gap {median:+.1%}." in text
                and f"5p {5 * raw:.3g}, descriptive; better / none / worse {48 - lost} / 0 / {lost}." in text), (behind, text[:900])
        assert f"**Block 1 call, B2 against {e242.HI}, final: {theirs}.** Two-sided Wilcoxon over 11 tables: p {p:.3g}," in text and "waits" not in text, text[:900]
        assert f"median table gap -5.7%. Beside, no call: 5p {5 * p:.3g}, descriptive" in text, text[:900]
    # Every other measure: RMSE 0.6 to 0.8 and sw 0.3 to 0.4 are better, MAE and dist worse, macro-F1 0.6 to 0.8 worse though lower.
    assert "| impute_score | +6.5% · 0 / 0 / 48 |" in text, text
    for line in ("| RMSE (z) | -25.0% · 48 / 0 / 0 |", "| MAE (z) | +25.0% · 0 / 0 / 48 |", "| macro-F1 | -25.0% · 0 / 0 / 48 |",
                 "| dist_score | +50.0% · 0 / 0 / 48 |", "| sw_score | -25.0% · 48 / 0 / 0 |"):
        assert line in text, (line, text)

    for block, better, worse, call in ((2, 8, 1, "SUPPORTED"), (2, 8, 2, "MIXED"), (2, 7, 0, "MIXED"), (2, 3, 4, "REFUTED"),
                                       (3, 4, 1, "SUPPORTED"), (3, 3, 0, "MIXED"), (3, 0, 1, "REFUTED")):
        names, n = layout[block], len(layout[block])
        gaps = {v: -0.1 if i < better else 0.1 if i < better + worse else 0.0 for i, v in enumerate(names)}
        text = "\n\n".join(render_block(gain, block, names, *e242._arms(gaps), MEASURES, None))
        assert f"**Block {block} call, B2 against GAIN (inductive): {call}.** Better / none / worse {better} / {n - better - worse} / {worse} of {n}." in text, text
        assert "HyperImpute" not in text and "transductive" not in text, text

    # Blocks 2 and 3 share their tables: each block counts its own folds.
    fold = {"seconds_impute": 1.0, "peak_rss_mb": 9.0, "constant_column_test_values": {}, "largest_scaled_test_input": 0.5}
    shared = {2: ["vehicle_20nan"], 3: ["vehicle_probit_60nan"]}
    sources = [e242.Source(Item(v, 7001, b), None, dict.fromkeys(range(1, b + 1), fold), {}) for b, (v,) in shared.items()]
    text = "\n".join(render_gain(gain, shared, sources))
    assert "| 2 | vehicle | 2 | 1.0 |" in text and "| 3 | vehicle | 3 | 1.0 |" in text, text

    # E260: one interval by hand, placed so that 1/4 excludes zero and 2/7 does not; and every measure's direction.
    noise = np.tile([-0.01, 0.01, -0.01, 0.01, 0.0], 3)
    unit = 2.144787 * noise.std(ddof=1)  # t(0.975, 14)
    margin = unit * np.sqrt(1 / 15 + 1 / 4)
    mean = -(margin + unit * np.sqrt(1 / 15 + 2 / 7)) / 2
    names = layout_of("e260")[4]
    b2, hyper = e242._arms({names[0]: 2 * mean, names[1]: 0.0}, noise.tolist())
    b2[names[1]]["model/rmse_num_z"] = np.nan  # as on a table without numerical columns
    b2[names[1]].loc[0, "model/mae_num_z"] = np.nan
    text = "\n\n".join(render_descriptive(STUDIES["e260"], names, b2, hyper, MEASURES))
    for line in (f"| {names[0]} | impute_score | 15 | {0.5 + mean:.4f} | 0.5000 | {2 * mean:+.1%} | {mean:+.4f} [{mean - margin:+.4f}, {mean + margin:+.4f}] | better | none | better |",
                 "| RMSE (z) | 15 | 0.6000 | 0.8000 | -25.0% | -0.2000 [-0.2000, -0.2000] | better | better | better |",
                 "| MAE (z) | 15 | 1.0000 | 0.8000 | +25.0% | +0.2000 [+0.2000, +0.2000] | worse | worse | worse |",
                 "| macro-F1 | 15 | 0.6000 | 0.8000 | -25.0% | -0.2000 [-0.2000, -0.2000] | worse | worse | worse |",
                 "| dist_score | 15 | 0.9000 | 0.6000 | +50.0% | +0.3000 [+0.3000, +0.3000] | worse | worse | worse |",
                 "| sw_score | 15 | 0.3000 | 0.4000 | -25.0% | -0.1000 [-0.1000, -0.1000] | better | better | better |",
                 f"| {names[1]} | MAE (z) | 14 | 1.0000 | 0.8000 | +25.0% | +0.2000 [", f"- {names[1]}: RMSE (z) absent", f"- {names[2]}: impute_score absent"):
        assert line in text, (line, text)


def _edit(path: Path, **values: Any) -> None:
    path.write_text(json.dumps(json.loads(path.read_text()) | values))


def _edit_csv(key: str, value: float) -> Callable[[Path], None]:
    return lambda path: pd.read_csv(path).assign(**{key: value}).to_csv(path, index=False)


def _refused(attempt: Callable[[], tuple[str, int]], path: Path, change: Callable[[Path], object], needle: str, code: int) -> None:
    """The change stops the read with the message and no score; the file is put back."""
    kept = path.read_bytes()
    change(path)
    text, got = attempt()
    path.write_bytes(kept)
    assert got == code and needle in text and "NOT READ" in text and "## Block" not in text and "impute_score |" not in text and " call" not in text, (needle, got, text)


def _fail_fold(study: Study, root: Path, variant: str, seed: int, fold: int) -> None:
    """The fold went over the time limit, and ``score --partial`` left it out."""
    csv, name = root / study.experiment / "csv", f"{variant}_s{seed}"
    (fold_directory(root / study.experiment / "work", variant, seed, fold) / "result.json").write_text(json.dumps({"status": "failed", "error": "over 3600 s"}))
    frame = pd.read_csv(csv / f"{name}.csv")
    frame[frame["fold"] != fold].to_csv(csv / f"{name}.csv", index=False)
    (csv / "fills" / f"{name}_fold{fold}.csv").unlink()


def _scores(root: Path, block: int, variant: str) -> tuple[Any, Any]:
    """B2's and HGB's (the fabricated opponent's) 15 impute_scores."""
    runs = finished_runs(root, B2_ARMS[block])
    raw = pd.concat([pd.read_csv(runs[(variant, s)] / "metrics" / "raw_fold_metrics.csv") for s in SEEDS])
    return raw["impute/induced/impute_score"].to_numpy(), raw["impute/induced/baseline/hgb/impute_score"].to_numpy()


def _selftest_gain(processes: int) -> None:
    study, layout = STUDIES["e253"], {1: ["wdbc_20nan", "cmc_20nan"], 3: ["vehicle_probit_60nan"]}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepared = _fabricate(root, layout)
        e242._fabricate_hyperimpute(root, {1: layout[1]}, prepared)
        with opponent(study):
            e242._fabricate_hyperimpute(root, layout, prepared)
        base = root / study.experiment
        for path in (base / "work").glob("*/result.json"):
            _edit(path, transductive=False, loss_alpha=100, constant_column_test_values={}, largest_scaled_test_input=0.9)
        for path in (base / "csv").glob("*.csv"):
            _edit_csv("impute/induced/baseline/gain/transductive", 0.0)(path)
        _edit(fold_directory(base / "work", "wdbc_20nan", 7001, 1) / "result.json", constant_column_test_values={"a": 2, "b": 1}, largest_scaled_test_input=3.5)
        _edit(fold_directory(base / "work", "wdbc_20nan", 7001, 2) / "result.json", seconds_impute=9.0, peak_rss_mb=300.0, largest_scaled_test_input=1.2)

        tables = [float(np.mean(a) / np.mean(b) - 1) for a, b in (_scores(root, 1, v) for v in layout[1])]
        # Two tables: p is 2/4 when both gaps share a sign, else 1. HyperImpute's wdbc is put on the other side of B2, so
        # the two opponents' p differ and one arm read for the other shows.
        two, other = ("0.5", "1") if tables[0] * tables[1] > 0 else ("1", "0.5")
        for path in (root / e242.EXPERIMENT / "csv").glob("wdbc_20nan_s*.csv"):
            _edit_csv("impute/induced/baseline/hyperimpute/impute_score", 1e-3 if tables[0] < 0 else 1e3)(path)

        def attempt(published: str = other) -> tuple[str, int]:
            return read(study, root, layout, "# selftest", processes, prepared, published)

        text, code = attempt()
        assert code == 0, text
        ours, theirs = _scores(root, 1, "cmc_20nan")
        for needle in (f"| cmc_20nan | 15 | {ours.mean():.4f} | {theirs.mean():.4f} | {ours.mean() / theirs.mean() - 1:+.1%} |",
                       "| 1 | wdbc | 15 | 2.0 | 9.0 | 300 | 3 | 1 | 2 | 1 |", "| 3 | vehicle | 15 | 2.0 | 2.0 | 100 | 0 | 0 | 0 | 0 |",
                       "| 1 | 6 / 6 | 30 / 30 | 0 | 6 / 6 | 6 / 6 (`e237-b1-b2`) |", f"final: NO CALL.** Two-sided Wilcoxon over 2 tables: p {other},",
                       f"GAIN (inductive): NO CALL.** Two-sided Wilcoxon over 2 tables: p {two}, Holm's adjusted p 1,", "5p 1, descriptive", "**Block 3 call"):
            assert needle in text, (needle, text)
        assert "second read" not in text and all(text.count(f"\n| {LABEL[m]} | ") == len(layout) for m in MEASURES), text
        for line in text.splitlines():
            assert ("GAIN" not in line or "GAIN (inductive)" in line) and ("HyperImpute" not in line or e242.HI in line) and "GAIN (transductive" not in line, line

        for change, want in (({}, 0), ({"loss_alpha": 10}, 1)):  # coverage's exit code; an empty root's 3 is in the unit test
            flagged = fold_directory(base / "work", "cmc_20nan", 7002, 2) / "result.json"
            kept = flagged.read_text()
            _edit(flagged, **change)
            out = io.StringIO()
            with mock.patch.dict(globals(), layout_of=lambda name: layout), redirect_stdout(out):
                try:
                    main(["e253", "coverage", "--root", str(root)])
                    raise AssertionError("coverage gave no exit code")
                except SystemExit as stop:
                    assert stop.code == want, (stop.code, out.getvalue())
            flagged.write_text(kept)
            assert f"flags: {want} failed." in out.getvalue() and "impute_score |" not in out.getvalue(), out.getvalue()

        text, code = attempt(PUBLISHED)  # fabricated files cannot give E242's p
        assert code == 1 and "is not the published 0.0522" in text and "## Block" not in text and " call" not in text, text
        one, fold = base / "csv" / "cmc_20nan_s7002.csv", fold_directory(base / "work", "cmc_20nan", 7002, 2) / "result.json"
        _refused(attempt, one, Path.unlink, "cmc_20nan_s7002: no CSV", 3)
        _refused(attempt, fold, Path.unlink, "the ok results are [1, 3, 4, 5]", 3)
        _refused(attempt, fold, lambda path: _edit(path, imputer="hyperimpute"), "folds [2] without a usable result", 3)
        _refused(attempt, base / "progress.log", lambda path: path.write_text(""), "item not started", 3)
        _refused(attempt, root / e242.EXPERIMENT / "csv" / "cmc_20nan_s7003.csv", Path.unlink, "cmc_20nan_s7003: no CSV", 3)
        _refused(attempt, fold, lambda path: _edit(path, loss_alpha=10), "cmc_20nan_s7002 fold 2: loss_alpha is not 100", 1)
        _refused(attempt, fold, lambda path: _edit(path, transductive=True), "cmc_20nan_s7002 fold 2: transductive is not False", 1)
        _refused(attempt, one, _edit_csv("impute/induced/baseline/gain/transductive", 1.0), "cmc_20nan: the CSV's transductive flag is not 0", 1)
        _refused(attempt, one, _edit_csv("impute/induced/baseline/gain/sw_score", 0.123), "the fills do not give the CSV's sw_score again", 1)
        _refused(attempt, one, _edit_csv("impute/induced/baseline/mean_mode/rmse_num_z", 0.123), "the CSV is not the run's", 1)
        with mock.patch.object(e242, "run_units", lambda tasks, n: [e242.Unit(u.item, u.b2, [], u.problems) for u in map(e242.unit_of, tasks)]):
            text, code = attempt()
        assert code == 1 and "0 of 5 folds' fills scored again" in text and "## Block" not in text, text

        _fail_fold(study, root, "cmc_20nan", 7002, 2)
        text, code = attempt()
        assert code == 0 and "| cmc_20nan_s7002 fold 2 | over 3600 s |" in text and "(first of two)" in text, text
        first, second = text.split("# The second read")
        gone = np.arange(15) == 6
        for part, a, b, n in ((first, ours[~gone], theirs[~gone], 14), (second, ours, np.where(gone, 1.0, theirs), 15)):
            assert f"| cmc_20nan | {n} | {a.mean():.4f} | {b.mean():.4f} | {a.mean() / b.mean() - 1:+.1%} |" in part, (n, part)
            assert part.count("**Block 1 call") == 2, part
        assert "RMSE" not in second.split("## Beside")[0], second


def _selftest_mimic(processes: int) -> None:
    """E260's path on a stand-in: the fabricated tables have no MIMIC transplant."""
    study, layout = STUDIES["e260"], {4: ["cmc_20nan"]}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepared = _fabricate(root, layout)
        with opponent(study):
            e242._fabricate_hyperimpute(root, layout, prepared)

        def attempt() -> tuple[str, int]:
            return read(study, root, layout, "# selftest", processes, prepared)

        ours, theirs = _scores(root, 4, "cmc_20nan")
        text, code = attempt()
        assert code == 0 and f"| cmc_20nan | impute_score | 15 | {ours.mean():.4f} | {theirs.mean():.4f} |" in text, text
        assert all(f"| cmc_20nan | {LABEL[m]} | 15 |" in text for m in MEASURES) and "| 4 | cmc | 15 | 2.0 | 2.0 | 100 | 45 | 15 |" in text, text
        assert "Block 4 call" not in text and "GAIN" not in text and all(e242.HI in line for line in text.splitlines() if "HyperImpute" in line), text
        work = root / study.experiment / "work"
        _refused(attempt, fold_directory(work, "cmc_20nan", 7001, 1) / "result.json", lambda path: _edit(path, transductive=False), "transductive is not True", 1)
        _refused(attempt, root / study.experiment / "csv" / "cmc_20nan_s7003.csv", Path.unlink, "cmc_20nan_s7003: no CSV", 3)
        _fail_fold(study, root, "cmc_20nan", 7002, 2)
        text, code = attempt()
        second = text.split("# The second read")[1]
        filled = np.where(np.arange(15) == 6, 1.0, theirs)
        assert code == 0 and f"| cmc_20nan | impute_score | 15 | {ours.mean():.4f} | {filled.mean():.4f} |" in second and "| cmc_20nan | impute_score | 14 |" in text, text


def _selftest_uncommitted() -> None:
    """This file untracked, then the panel's own refusal, then clean."""
    for status, why, refusal in (("?? scripts/explore/e253_read.py\n", "", "e253_read.py is not committed"), ("", "x differs (ticket 120)", "x differs"), ("", "", "")):
        done = subprocess.CompletedProcess([], 0, stdout=status)
        with mock.patch.dict(globals(), provenance=lambda argv, why=why: ("# E238\n\nRead now.", why)), mock.patch.object(subprocess, "run", return_value=done):
            header, refused = header_of(STUDIES["e253"], ["a"])
        assert refused == refusal and header.startswith("# E253") and header.endswith("\n\nRead now."), (header, refused)


def selftest(processes: int = 2) -> None:
    _selftest_calls()
    _selftest_uncommitted()
    _selftest_gain(processes)
    _selftest_mimic(processes)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", nargs="?", choices=tuple(STUDIES))
    parser.add_argument("mode", nargs="?", choices=("coverage", "read"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the explore directory (B2 arms, e242-hyperimpute and the study's)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    if args.study is None or args.mode is None:
        parser.error("{e253|e260} {coverage|read}, or --selftest")
    study, layout = STUDIES[args.study], layout_of(args.study)
    if args.mode == "coverage":
        text, complete, sources = coverage(study, args.root, layout)
        problems = flag_problems(study, sources)
        print("\n".join([text, "", f"Checks on the ok folds' flags: {len(problems)} failed.", *(f"- {p}" for p in problems)]))
        sys.exit(3 if not complete else 1 if problems else 0)
    header, refused = header_of(study, sys.argv if argv is None else ["e253_read.py", *argv])
    if refused:
        sys.exit(f"read refused: {refused}")
    text, code = read(study, args.root, layout, header, PROCESSES)
    print(text, end="")
    sys.exit(code)


if __name__ == "__main__":
    main()

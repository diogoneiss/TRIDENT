"""E243's read (X28; ticket imputation-protocol/124): B2 against the best strong classic, on distribution.

    uv run --python 3.11 python -B scripts/explore/e243_read.py coverage [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e243_read.py read [--root DIR]
    uv run --python 3.11 python -B scripts/explore/e243_read.py --selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set. Prints Markdown. The per-fold ``dist_score`` and
``sw_score`` of B2 and of the four strong classics are E238's panel's own (``e238_panel.item_unit`` and ``assemble``, the
same cell-by-cell match and rescoring gate), on Blocks 1-3, seeds 7001-7003.

Rules in brief. Lower is better on every score here. Opponent, per run (variant, seed) and per score: of missForest,
condexp, SoftImpute and ICE, the one with the lowest five-fold mean of that score. Call, Block 1: two-sided Wilcoxon over
the 12 tables (each the mean over its 4 rates of B2's relative gap), one test per score, Holm over the two, p < 0.05.
Everything else has no call: the opponent picked by ``impute_score``, the tallies, Blocks 2 and 3, the shuffled-truth
control, and B2's ``impute_score`` on Block 2 against ``bar`` and ``strong_live``.

Exit 3, coverage only, while a file is missing. Exit 1, no score, when the reader or the tracked code under ``scripts/``
and ``src/`` differs from the commit, a fold's rebuild does not reproduce its run, or the gate excludes a classic's item
(the best of the four would no longer be of four). ``E243_PROCESSES`` (default 8) workers, one BLAS thread each.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads; an importing test is left alone
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_variable] = "1"

import argparse  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from itertools import product  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import read_fills  # noqa: E402
from scripts.experiments.report_common import holm, opponent, table_of  # noqa: E402
from scripts.experiments.sliced_run import CONTROL  # noqa: E402
from scripts.explore import e238_panel as panel  # noqa: E402
from scripts.explore.e236_read import DASH, SEEDS, Arm, Pair, _num, _p, _pct, across, compare, level_of, opponent_call, run_rows  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.e241_read import PRIMARY_RULE, RULES, _tally  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, cells_dist_score, finished_runs, markdown, per_column_table  # noqa: E402
from src.training.data import build_folds, fold_scaled  # noqa: E402
from src.training.distribution_metrics import distribution_scores  # noqa: E402
from src.training.imputation_metrics import mean_mode_baselines  # noqa: E402
from src.training.summary import STRONG_BASELINES  # noqa: E402
from src.training.types import PreparedDataset  # noqa: E402

SCORES = ("dist_score", "sw_score")
BEST, LIVE = "best", "by_impute"  # the opponent picked on the score read (the call), and on impute_score (beside)
TITLE = {BEST: "best strong classic, picked on the score read", LIVE: "best strong classic, picked on impute_score"}
BNW = ("better", "none", "worse")
PROCESSES = int(os.environ.get("E243_PROCESSES", "8"))


def layout_of() -> dict[int, list[str]]:
    return {block: variants for block, variants in panel.layout_of().items() if block <= 3}


def with_opponents(frame: pd.DataFrame) -> pd.DataFrame:
    """One variant's rows plus ``best/<score>`` and ``by_impute/<score>``, and who was picked (``<opponent>/<score>/pick``).
    Per seed the lowest five-fold mean, ties by name, as ``report_common`` picks its tiers."""
    out = frame.copy()
    for score, (name, on) in product(SCORES, ((BEST, None), (LIVE, "impute_score"))):
        for _, run in frame.groupby("seed"):
            winner = min((float(run[f"{m}/{on or score}"].mean()), m) for m in STRONG_BASELINES)[1]
            out.loc[run.index, f"{name}/{score}"] = run[f"{winner}/{score}"]
            out.loc[run.index, f"{name}/{score}/pick"] = winner
    return out


def control_dist(task: panel.Task) -> list[float]:
    """Per fold, ``dist_score`` of E182's shuffled truth, which the panel leaves out (it only gives its ``sw_score``)."""
    item, pop = task.item, panel.population(task.item.variant)
    per_column = per_column_table(task.run, pop)
    assert per_column is not None  # coverage checked the file
    scores = []
    for fold in panel.FOLDS:
        cells = panel.read_ledger(task.run, fold, pop)
        # The order in which columns are permuted differs from the panel's; dist_score sees each column's values only.
        shuffled = panel.shuffled_truth(cells, pd.factorize(cells["column"])[0].astype(np.int64), item.seed, fold)
        score = cells_dist_score(cells[["column", "kind", "actual"]].assign(imputed=shuffled), per_column, fold)
        scores.append(float("nan") if score is None else score)
    return scores


def gather(root: Path, layout: panel.Layout, processes: int,
           prepared: Mapping[str, PreparedDataset] | None = None) -> tuple[panel.Panel, list[str]]:
    """E238's panel on B2 and the four classics, its arms with the control's ``dist_score``; and what forbids the read."""
    tasks, runs = panel.tasks_of(root, layout, prepared)
    tasks = [replace(task, fills={m: task.fills[m] for m in STRONG_BASELINES}) for task in tasks]
    result = panel.assemble(panel.run_items(tasks, processes), root, runs)
    result.gates = [g for g in result.gates if g.method in STRONG_BASELINES]
    problems = result.problems + [f"{g.item} {panel.LABEL[g.method]}: {g.reason}" for g in result.gates if g.verdict == "excluded"]
    if problems:
        return result, problems
    with ProcessPoolExecutor(max_workers=processes) as pool:
        control = {(t.item.variant, t.item.seed): dist for t, dist in zip(tasks, pool.map(control_dist, tasks))}
    needed = ["model/impute_score", *(f"{m}/{s}" for m in ("model", "shuffled", *STRONG_BASELINES) for s in SCORES),
              *(f"{m}/impute_score" for m in STRONG_BASELINES)]
    expected = [(seed, fold) for seed in SEEDS for fold in panel.FOLDS]
    for arm in result.arms.values():
        for variant, frame in arm.items():
            frame["shuffled/dist_score"] = [control[variant, int(s)][int(f) - 1] for s, f in zip(frame["seed"], frame["fold"])]
            if sorted(zip(frame["seed"], frame["fold"])) != expected:
                problems.append(f"{variant}: not 3 seeds by 5 folds")
            problems += [f"{variant}: {c} not finite on every fold" for c in needed if not np.isfinite(frame[c].to_numpy(dtype=float)).all()]
    return result, problems


def rule_calls(arm: Arm, against: str, measure: str) -> dict[str, dict[str, str]]:
    """Interval rule -> variant -> better / none / worse for B2 (lower is better)."""
    folds = {v: pd.DataFrame({"seed": f["seed"], "diff": f[f"model/{measure}"] - f[f"{against}/{measure}"]}) for v, f in arm.items()}
    return {rule: {v: judge(frame) for v, frame in folds.items()} for rule, judge in RULES.items()}


def tally_row(name: str, pairs: Mapping[str, Pair], calls: Mapping[str, Mapping[str, str]], groups: Sequence[str]) -> list[str]:
    gaps = [p.gap for p in pairs.values() if np.isfinite(p.gap)]
    return [name, _pct(float(np.median(gaps)) if gaps else float("nan")), *(_tally(calls[rule], BNW) for rule in RULES),
            *(panel._cell(pairs, group) for group in groups)]


def block1(arm: Arm) -> list[str]:
    """The two calls, and the same tests beside without one."""
    tests = {(against, score): across(panel.fold_gaps(arm, against, score), score)
             for against in (BEST, LIVE, *STRONG_BASELINES) for score in SCORES}
    means = {score: across(compare(arm, "model", arm, BEST, score), score) for score in SCORES}
    adjusted = holm({s: tests[BEST, s].p if np.isfinite(tests[BEST, s].p) else 1.0 for s in SCORES})
    out = ["## 2. Block 1: the calls", markdown(
        ["score", "tables", "median table gap", "Wilcoxon p", "Holm p (2 scores)", "call"],
        [[s, str(tests[BEST, s].tables), _pct(tests[BEST, s].median), _p(tests[BEST, s].p), _p(adjusted[s]),
          f"**{opponent_call(adjusted[s], tests[BEST, s].a_ahead, 'the best strong classic', 'B2')}**"] for s in SCORES]),
        "Rule: called at Holm p < 0.05, the side being the sign of the Wilcoxon rank sum; otherwise no call. One call per score.",
        "Beside, no call, p unadjusted. The four single classics were printed by E238 and must repeat its Block 1 table "
        "(`docs/reports/e238-metrics-panel.md`).",
        markdown(["B2 against", *(f"{s}: median table gap, p (n tables)" for s in SCORES)],
                 [[TITLE.get(a) or panel.LABEL[a], *(f"{_pct(tests[a, s].median)}, p {_p(tests[a, s].p)} (n {tests[a, s].tables})" for s in SCORES)]
                  for a in (LIVE, *STRONG_BASELINES)]
                 + [[f"{TITLE[BEST]}; gap as a ratio of means",
                     *(f"{_pct(means[s].median)}, p {_p(means[s].p)} (n {means[s].tables})" for s in SCORES)]])]
    return out


def render(arms: Mapping[int, Arm], gates: Sequence[panel.GateRow], live: Arm, coverage_text: str, header: str) -> str:
    """The report. ``arms``: block -> the panel's frames; ``live``: Block 2's ``run_rows`` (bar and strong_live)."""
    arms = {block: {v: with_opponents(f) for v, f in arm.items()} for block, arm in sorted(arms.items())}
    out = [header,
           "Lower is better on every score. Gap = the mean over the 15 paired folds of (B2 − opponent) / opponent, as E238's panel; "
           "negative means B2 ahead. Better / none / worse count variants for B2. NB: Nadeau–Bengio 95% interval at that test/train "
           f"ratio; {PRIMARY_RULE} is the registered one, 2/7 and the old t (plain t interval, every seed agreeing) stand beside.",
           "The opponent is picked per run on the test folds' own mean, which favours the opponent. E238 had already read B2 against each "
           "of the four classics on both scores, and E236 and E237 Block 2 against `bar` and `strong_live`.",
           "## 1. Coverage and gate", "Coverage is E238's panel's; the rivals listed there are not read here.", coverage_text]
    rows = []
    for block, method in dict.fromkeys((g.block, g.method) for g in sorted(gates, key=lambda g: (g.block, g.method))):
        mine = [g for g in gates if (g.block, g.method) == (block, method)]
        verdicts = [g.verdict for g in mine]
        rows.append([str(block), panel.LABEL[method], *(str(verdicts.count(x)) for x in ("ok", "flagged", "excluded")),
                     f"{max(g.drift for g in mine):.2e}"])
    out.append(markdown(["block", "classic", "ok", "flagged (within 0.005)", "excluded", "max drift"], rows))
    out += block1(arms[1])

    out.append("## 3. Tallies per block, no call")
    for block, arm in arms.items():
        groups = panel._groups(block, arm)
        rows, picks, notes = [], [], []
        for score, against in product(SCORES, (BEST, LIVE)):
            pairs = panel.fold_gaps(arm, against, score)
            rows.append([score, *tally_row(TITLE[against], pairs, rule_calls(arm, against, score), groups)])
            infinite = [v for v, p in pairs.items() if not np.isfinite(p.gap)]
            if infinite:
                notes.append(f"- {score}, {TITLE[against]}: an opponent fold is 0, so the gap leaves the median and the "
                           f"Wilcoxon (the tally stays): {', '.join(infinite)}.")
        for label, column in (*((f"picked on {s}", f"{BEST}/{s}/pick") for s in SCORES), ("picked on impute_score", f"{LIVE}/dist_score/pick")):
            chosen = [str(w) for f in arm.values() for w in f.groupby("seed")[column].first()]
            picks.append([label, *(str(chosen.count(m)) for m in STRONG_BASELINES)])
        out += [f"### Block {block}: {len(arm)} variants",
                markdown(["score", "B2 against", "median gap", *RULES, *(f"{g}: gap · {PRIMARY_RULE}" for g in groups)], rows), *notes,
                f"Runs (variant, seed) in which each classic is the opponent, of {len(arm) * len(SEEDS)}:",
                markdown(["", *(panel.LABEL[m] for m in STRONG_BASELINES)], picks)]

    out += ["## 4. Shuffled-truth control, no call",
            "Each column's truths permuted among its scored cells (E182): every column's distribution is right and every row is wrong, so "
            "`dist_score` is 0, except on a fold where mean/mode is itself perfect on every column of a kind. Median over variants of the per-variant mean."]
    for block, arm in arms.items():
        groups = panel._groups(block, arm)
        sources = (("B2", "model"), (TITLE[BEST], BEST), (TITLE[LIVE], LIVE), ("control: shuffled truth", "shuffled"))
        seen = [v for v, f in arm.items() if f["shuffled/sw_score"].mean() >= CONTROL]
        out += [f"### Block {block}", markdown(["score", "fill", "all", *groups], [
            [s, label, *(_num(panel._median_mean(arm, f"{key}/{s}", g)) for g in (None, *groups))] for s in SCORES for label, key in sources]),
            f"The control's `sw_score` reaches E182's floor of {CONTROL} on {len(seen)} of {len(arm)} variants; below it: "
            f"{', '.join(v for v in arm if v not in seen) or 'none'}."]

    groups = panel._groups(2, live)
    out += ["## 5. Block 2, impute_score against `bar` and `strong_live`, no call",
            "Both picked per run on `impute_score`, as in E236; here the gap is E236's, a ratio of paired means.",
            markdown(["B2 against", "median gap", *RULES, *(f"{g}: gap · {PRIMARY_RULE}" for g in groups)],
                     [tally_row(f"`{w}`", compare(live, "model", live, w, "impute_score"), rule_calls(live, w, "impute_score"), groups)
                      for w in ("bar", "strong_live")])]

    out.append(f"## 6. Per variant: means, gap, {PRIMARY_RULE} call, and the opponent on seeds {', '.join(map(str, SEEDS))}")
    for block, arm in arms.items():
        res = {s: panel.fold_gaps(arm, BEST, s) for s in SCORES}
        out += [f"### Block {block}", markdown(["variant", *(f"{s}: B2 · opponent · gap" for s in SCORES), *(f"opponent on {s}" for s in SCORES)], [
            [v, *(f"{_num(res[s][v].a)} · {_num(res[s][v].b)} · {_pct(res[s][v].gap)} ({res[s][v].call})" for s in SCORES),
             *(", ".join(panel.LABEL[str(m)] for m in f.groupby("seed")[f"{BEST}/{s}/pick"].first()) for s in SCORES)] for v, f in arm.items()])]
    return "\n\n".join(out) + "\n"


def read(root: Path, layout: panel.Layout, header: str, processes: int,
         prepared: Mapping[str, PreparedDataset] | None = None) -> tuple[str, int]:
    """The report and its exit code: 3 while a file is missing, 1 when a check forbids the read (no score either way)."""
    text, complete = panel.coverage(root, layout)
    if not complete:
        return f"{header}\n\n## Coverage: NOT READ\n\n{text}\n", 3
    result, problems = gather(root, layout, processes, prepared)
    if problems:
        return f"{header}\n\n## NOT READ: {len(problems)} failed checks\n\n" + "\n".join(f"- {p}" for p in problems) + "\n", 1
    runs = finished_runs(root, B2_ARMS[2])
    live = {v: pd.concat([run_rows(pd.read_csv(runs[v, s] / "metrics" / "raw_fold_metrics.csv"), s, {}) for s in SEEDS], ignore_index=True)
            for v in layout[2]}
    return render(result.arms, result.gates, live, text, header), 0


def provenance(argv: Sequence[str]) -> tuple[str, str]:
    """The header, and why a real read is refused or "". The panel's check covers tracked code; this file may be untracked."""
    head, refused = panel.provenance(argv)
    status = subprocess.run(["git", "status", "--porcelain", "--", str(Path(__file__).resolve())], cwd=REPO, capture_output=True, text=True, check=False)
    if status.returncode or status.stdout.strip():
        refused = refused or "this reader differs from the commit: it is committed before its read (ticket 124)"
    stamp = head.split("\n\n")[1].rsplit(", ", 1)[0]  # the panel's "Read <when> from commit <c>, command <argv>", without its pool size
    return f"# E243 · B2 against the best strong classic on distribution (X28, ticket 124)\n\n{stamp}, {PROCESSES} processes.", refused


# ---------------------------------------------------------------- selftest: designed frames, then fabricated files

NOISE = np.tile([-1.0, 1.0, -1.0, 1.0, 0.0], 3) / 1000
BASE = np.tile([0.41, 0.42, 0.43, 0.44, 0.45], 3)  # the winning classic's folds, on every seed


def _designed(dist: Mapping[str, float | None], sw: Mapping[str, float | None]) -> Arm:
    """Frames whose gap against the best classic is exact on every fold (None: differences of mean 0). On seed i the winner is
    classic i on dist_score, i + 1 on sw_score and i + 2 on impute_score; classic i + 3 has the lowest single fold only."""
    arm: Arm = {}
    for variant in dist:
        columns: dict[str, list[float]] = {f"{m}/{s}": [] for m in STRONG_BASELINES for s in (*SCORES, "impute_score")}
        for i in range(3):
            base = BASE[:5]
            for j, method in enumerate(STRONG_BASELINES):
                for place, score in enumerate((*SCORES, "impute_score")):
                    turn = (j - i) % 4
                    values = base if turn == place else np.array([0.1, 0.9, 0.9, 0.9, 0.9]) if turn == 3 else base + 0.1
                    columns[f"{method}/{score}"] += values.tolist()
        frame = pd.DataFrame({"seed": np.repeat(SEEDS, 5), "fold": list(panel.FOLDS) * 3, **columns, "model/impute_score": 0.3})
        for score, gap in (("dist_score", dist[variant]), ("sw_score", sw[variant])):
            frame[f"model/{score}"] = BASE + NOISE if gap is None else BASE * (1 + gap)
        frame["shuffled/dist_score"], frame["shuffled/sw_score"] = 0.0, 0.05 if variant == "vehicle_20nan" else 0.5
        arm[variant] = frame
    return arm


def _signed_rank_p(gaps: NDArray[np.float64]) -> float:
    """The exact two-sided signed-rank p by listing every sign pattern."""
    ranks = np.argsort(np.argsort(np.abs(gaps))) + 1
    seen = abs(float(np.sum(np.sign(gaps) * ranks)))
    patterns = np.array(list(product((-1, 1), repeat=len(gaps))))
    return float(np.mean(np.abs(patterns @ ranks) >= seen))


def _selftest_render() -> None:
    layout = layout_of()
    assert {b: len(v) for b, v in layout.items()} == {1: 48, 2: 16, 3: 8}
    tables = list(dict.fromkeys(map(table_of, layout[1])))
    assert len(tables) == 12
    size = np.arange(1, 13) / 100
    ahead = -size  # B2 lower on all 12
    close = -size.copy()
    close[[0, 11]] *= -1  # positive ranks 1 and 12: rank sum 13
    p_all, p_close = _signed_rank_p(ahead), _signed_rank_p(close)
    assert p_all == 2 / 4096 and 0.025 < p_close < 0.05

    def spread(gaps: NDArray[np.float64]) -> dict[str, float | None]:
        """Each table's gap split unevenly over its rates, so the table mean is what carries it."""
        return {v: float(gaps[tables.index(table_of(v))]) * factor for v, factor in zip(layout[1], [0.5, 1.5, 0.8, 1.2] * 12)}
    # Block 2: 5 better, 4 worse, 6 none, and one variant only the 1/4 interval and the old t call.
    twos: dict[str, float | None] = dict(zip(layout[2], [-0.2] * 5 + [0.2] * 4 + [None] * 7))
    threes: dict[str, float | None] = {v: 0.1 if level_of(v) == "marf_60nan" else -0.1 for v in layout[3]}
    second = _designed(twos, twos)
    unit = NOISE.std(ddof=1) * 2.1448
    shift = unit * (np.sqrt(1 / 15 + 0.25) + np.sqrt(1 / 15 + 2 / 7)) / 2
    second[layout[2][-1]]["model/dist_score"] = BASE + NOISE - shift
    live = {v: pd.DataFrame({"seed": np.repeat(SEEDS, 5), "fold": list(panel.FOLDS) * 3, "model/impute_score": BASE,
                             "bar/impute_score": BASE * 1.25, "strong_live/impute_score": BASE / 1.25}) for v in layout[2]}

    def shown(dist: NDArray[np.float64], sw: NDArray[np.float64], zero_fold: str = "") -> str:
        arms = {1: _designed(spread(dist), spread(sw)), 2: second, 3: _designed(threes, threes)}
        if zero_fold:
            arms[1][zero_fold].loc[0, [f"{m}/dist_score" for m in STRONG_BASELINES]] = 0.0
        gate = [panel.GateRow("ice", 1, "x_s7001", "flagged", "", 1e-3)]
        return render(arms, gate, live, "(coverage)", "# selftest")

    def call(text: str, score: str) -> list[str]:
        section = text.split("## 2. Block 1: the calls")[1].split("Rule:")[0]
        return [c.strip() for c in next(line for line in section.splitlines() if line.startswith(f"| {score} |")).split("|")[2:-1]]

    won, lost, none = "**B2 ahead of the best strong classic**", "**B2 behind the best strong classic**", "**no call**"
    text = shown(ahead, close)  # Holm: the smaller p doubled, the larger kept, so 0.04 is still called
    assert call(text, "dist_score") == ["12", "-6.5%", _p(p_all), _p(2 * p_all), won], text
    assert call(text, "sw_score") == ["12", "-5.5%", _p(p_close), _p(p_close), won], text  # median of the 12 with two signs flipped
    both = shown(close, close)  # the same 0.04 twice: doubled, above 0.05, no call on either
    assert [call(both, s)[2:] for s in SCORES] == [[_p(p_close), _p(2 * p_close), none]] * 2, both
    behind = shown(-ahead, -close)
    assert [call(behind, s)[-1] for s in SCORES] == [lost, lost] and call(behind, "dist_score")[1] == "+6.5%", behind
    split = shown(ahead, -ahead)  # the two scores are called apart
    assert [call(split, s)[-1] for s in SCORES] == [won, lost], split
    assert opponent_call(0.05, True, "x", "B2") == "no call" and opponent_call(0.0499, True, "x", "B2") == "B2 ahead of x"

    # A classic's fold at 0: the variant's gap is named and leaves the test (its table keeps three rates), the tally keeps it.
    holed = shown(ahead, ahead, "wdbc_20nan")
    note = "an opponent fold is 0, so the gap leaves the median and the Wilcoxon (the tally stays): wdbc_20nan."
    assert f"- dist_score, {TITLE[BEST]}: {note}" in holed and f"- sw_score, {TITLE[BEST]}: {note}" not in holed and note not in text, holed
    assert call(holed, "dist_score")[0] == "12" and "| 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 |" in holed, holed

    # The gap is the mean of the fold ratios: half the opponent's score on one fold in five is -10%, though the means differ by 9.5%.
    uneven = _designed(spread(ahead), spread(ahead))
    for frame in uneven.values():
        frame["model/dist_score"] = BASE * np.tile([0.5, 1.0, 1.0, 1.0, 1.0], 3)
    lines = "\n".join(block1({v: with_opponents(f) for v, f in uneven.items()}))
    assert "| dist_score | 12 | -10.0% |" in lines and "gap as a ratio of means | -9.5%, p" in lines, lines

    # Picks: by the seed's five-fold mean, never by a fold, each on its own score.
    frame = with_opponents(_designed({"wdbc_20nan": -0.1}, {"wdbc_20nan": 0.1})["wdbc_20nan"])
    for column, turn in ((f"{BEST}/dist_score", 0), (f"{BEST}/sw_score", 1), (f"{LIVE}/dist_score", 2), (f"{LIVE}/sw_score", 2)):
        assert list(frame.groupby("seed")[f"{column}/pick"].first()) == [STRONG_BASELINES[(i + turn) % 4] for i in range(3)], column
        assert np.allclose(frame[column], BASE if column.startswith(f"{BEST}/") else BASE + 0.1), column
    tied = frame.assign(**{f"{m}/dist_score": 0.5 for m in STRONG_BASELINES})
    assert set(with_opponents(tied)[f"{BEST}/dist_score/pick"]) == {"condexp"}  # first by name

    third = text.split("## 3. Tallies per block")[1].split("## 4.")[0]
    middle = {name: _pct(float(np.median([g for g in spread(gaps).values() if g is not None]))) for name, gaps in (("dist", ahead), ("sw", close))}
    for needle in (f"| dist_score | {TITLE[BEST]} | {middle['dist']} | 48 / 0 / 0 | 48 / 0 / 0 | 48 / 0 / 0 |",
                   f"| sw_score | {TITLE[BEST]} | {middle['sw']} | 40 / 0 / 8 | 40 / 0 / 8 | 40 / 0 / 8 |",
                   "| 6 / 6 / 4 | 5 / 7 / 4 | 6 / 6 / 4 |",  # Block 2, dist_score: the two ratios differ on one variant
                   "| 5 / 7 / 4 | 5 / 7 / 4 | 5 / 7 / 4 |",
                   f"| dist_score | {TITLE[BEST]} | +0.0% | 4 / 0 / 4 | 4 / 0 / 4 | 4 / 0 / 4 | +10.0% · 0 / 0 / 4 | -10.0% · 4 / 0 / 0 |",
                   "| picked on dist_score | 48 | 48 | 48 | 0 |", "| picked on sw_score | 0 | 48 | 48 | 48 |",
                   "| picked on impute_score | 48 | 0 | 48 | 48 |"):
        assert needle in third, (needle, third)
    # Against the impute_score pick, whose folds are 0.1 higher, Block 3's MAR gap of +10% turns negative.
    expected = float(np.mean((BASE * 1.1 - (BASE + 0.1)) / (BASE + 0.1)))
    assert f"| {_pct(expected)} · 4 / 0 / 0 |" in third.split("### Block 3")[1], third
    fourth = text.split("## 4.")[1].split("## 5.")[0]
    assert "floor of 0.1 on 15 of 16 variants; below it: vehicle_20nan." in fourth and "on 48 of 48 variants; below it: none." in fourth, fourth
    assert "| dist_score | control: shuffled truth | 0.0000 |" in fourth and "| sw_score | control: shuffled truth | 0.5000 |" in fourth, fourth
    fifth = text.split("## 5.")[1].split("## 6.")[0]
    assert "| `bar` | -20.0% | 16 / 0 / 0 | 16 / 0 / 0 | 16 / 0 / 0 |" in fifth, fifth
    assert "| `strong_live` | +25.0% | 0 / 0 / 16 | 0 / 0 / 16 | 0 / 0 / 16 |" in fifth, fifth
    # The per-variant table: the first table's 20nan has half of its 1%, ahead on dist_score and behind on sw_score; the opponents' mean is 0.43.
    names = [panel.LABEL[m] for m in (*STRONG_BASELINES, STRONG_BASELINES[0])]
    assert (f"| {layout[1][0]} | {_num(0.43 * 0.995)} · 0.4300 · -0.5% (better) | {_num(0.43 * 1.005)} · 0.4300 · +0.5% (worse) | "
            f"{', '.join(names[:3])} | {', '.join(names[1:4])} |") in text.split("## 6.")[1], text.split("## 6.")[1]


def _selftest_files(processes: int) -> None:
    layout = {1: ["wdbc_20nan"], 2: ["cmc_20nan"], 3: ["vehicle_probit_60nan"]}  # the panel's fake tables
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        prepared = panel._fabricate(root, layout)
        runs = {b: finished_runs(root, B2_ARMS[b]) for b in layout}

        def refused(path: Path, code: int, needle: str, key: str | None = None, by: float = 0.01) -> None:
            """The read stops while ``path`` is missing (or its fold 1 ``key`` is moved by ``by``), and prints no score."""
            kept = path.read_bytes()
            path.unlink() if key is None else panel._edit_csv(path, 1, key, by)
            text, got = read(root, layout, "# selftest", processes, prepared)
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(kept)
            assert got == code and needle in text and "NOT READ" in text, (needle, got, text)
            assert "## 2." not in text and "better" not in text and "gap" not in text, text

        metrics = runs[2]["cmc_20nan", 7001] / "metrics"
        refused(root / "e238-panel" / "classics" / "fills" / "wdbc_20nan_s7002_fold2.csv", 3, "missForest fills wdbc_20nan_s7002")
        refused(metrics.parent / "imputation" / "imputation_fold_3_cells.csv", 3, "B2 cmc_20nan_s7001")
        refused(metrics / "cv_summary.json", 3, "B2 cmc_20nan_s7001")
        refused(metrics / "raw_fold_metrics.csv", 1, "cmc_20nan_s7001 ICE: fold 1: drift 1.00e-02", "impute/induced/baseline/ice/impute_score")
        refused(metrics / "raw_fold_metrics.csv", 1, "cmc_20nan_s7001 fold 1: mean/mode rmse_num_z off", "impute/induced/baseline/mean_mode/rmse_num_z")
        refused(metrics / "raw_fold_metrics.csv", 1, "cmc_20nan: model/impute_score not finite", "impute/induced/impute_score", float("nan"))

        text, code = read(root, layout, "# selftest", processes, prepared)
        assert code == 0 and "## 6." in text and "(n 1)" in text and "**no call**" in text, text  # one table: no Wilcoxon
        result, problems = gather(root, layout, processes, prepared)
        assert not problems and {g.method for g in result.gates} == set(STRONG_BASELINES)
        tasks, by_item = panel.tasks_of(root, layout, prepared)
        whole = panel.assemble(panel.run_items(tasks, processes), root, by_item)  # E238's own read, every method
        for block, (variant,) in layout.items():
            mine, theirs = result.arms[block][variant], whole.arms[block][variant]
            for source, score in product(("model", *STRONG_BASELINES), SCORES):
                assert (mine[f"{source}/{score}"] == theirs[f"{source}/{score}"]).all(), (variant, source, score)
            assert variant == "cmc_20nan" or np.allclose(mine["shuffled/dist_score"], 0.0), mine["shuffled/dist_score"]
            picks = with_opponents(mine).groupby("seed")[f"{LIVE}/sw_score/pick"].first()
            for seed in SEEDS:
                raw = pd.read_csv(runs[block][variant, seed] / "metrics" / "raw_fold_metrics.csv")
                assert picks[seed] == opponent(raw, "strong_live")[0]
        # dist_score a second way: distribution_scores on the fills file, the mean/mode taken from the rebuilt training fold. The
        # control's is the truth's own: 0, but for a fold whose mode is never wrong, where parity counts 1 on the categorical share.
        data, frame, control = prepared["cmc_20nan"], result.arms[2]["cmc_20nan"], []
        for seed in SEEDS:
            for k, split in enumerate(build_folds(data.frame, "class", 5, seed), start=1):
                train = fold_scaled(data, split).frame.drop(columns=["class"]).iloc[np.asarray(split.train_indices)]
                naive = mean_mode_baselines(train, list(data.numerical_columns), list(data.categorical_columns))
                fills = read_fills(root / "e238-panel" / "classics" / "fills" / f"cmc_20nan_s{seed}_fold{k}.csv")
                for source, values in (*((m, m) for m in STRONG_BASELINES), ("shuffled", "actual")):
                    again = distribution_scores(fills.assign(imputed=fills[values]), naive)["dist_score"]
                    logged = float(frame.loc[(frame["seed"] == seed) & (frame["fold"] == k), f"{source}/dist_score"].iloc[0])
                    assert np.isclose(again, logged, rtol=1e-6), (source, seed, k, again, logged)
                control.append(logged)
        assert sum(c > 0 for c in control) == 1, control


def selftest(processes: int = 2) -> None:
    _selftest_render()
    _selftest_files(processes)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", nargs="?", choices=("coverage", "read"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="the explore directory (B2 arms, records, fills)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args(argv)
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    if args.mode is None:
        parser.error("coverage, read or --selftest")
    if args.mode == "coverage":
        text, complete = panel.coverage(args.root, layout_of())
        print(text)
        sys.exit(0 if complete else 3)
    header, refused = provenance(sys.argv if argv is None else ["e243_read.py", *argv])
    if refused:
        sys.exit(f"read refused: {refused}")
    text, code = read(args.root, layout_of(), header, PROCESSES)
    print(text, end="")
    sys.exit(code)


if __name__ == "__main__":
    main()

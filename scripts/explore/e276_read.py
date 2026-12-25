"""E276's single read (ticket imputation-protocol/142): does another draw of the gaps change the order of B2, TabPFN v3.5, HGB and missForest?

    uv run --python 3.11 python -B scripts/explore/e276_read.py coverage | read [<FAILED item>...] | selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set and everything committed. Prints Markdown. ``E276_PROCESSES``
(default 4), one BLAS thread each. ``coverage`` reads headers, folds and configurations, never a score. Exit 3, with no score printed, while an
item is open, or FAILED and not named on the command line (naming it says its failure was explained). An item is ``e276-b2/<variant>_s<seed>``
or ``e276-tabpfn35/<variant>_s<seed>``. A run that is not B2's configuration, or did not log every score read here, is open.

Block 1's 12 tables at 60nan, seeds 7001 to 7003. Draw 1 is E237's (MCAR) and E263's (MAR) B2 runs and E270's v3.5; draws 2 and 3 are
``e276-b2`` and ``e276-tabpfn35``. HGB and missForest are the ones fitted inside the B2 runs. ``impute_score``, MAE and macro-F1 come from the
records in every draw, and so do v3.5's distribution scores. Draw 1's B2 runs are older than the code that logs ``dist_score`` and ``sw_score``,
so B2's come from the ledgers and the trees' from the fills of their refits (E238's and E263's), all by ``e238_panel.item_unit``. A refit must
rescore to its run's record within the panel's 0.005; one off by more than 1e-6 relative is listed.
Every other logged score that the ledgers or fills can give again must agree with them within 1e-6.

What the ticket leaves open, pinned here:

- An item that fails a check takes its table out of the mechanism, as a FAILED one does, for the three draws and the three opponents.
- "Never goes from supported to refuted or back" is read over the three draws: their words never hold both. The sign is the median gap's;
  a median of exactly 0 has not kept it.
- The spread is the standard deviation (n - 1) of a table's three gaps, the gap being that of the lines: (B2 - opponent) / opponent of the fold means.
- A mechanism that is not evaluable leaves no overall answer, unless a primary line of the other one changes.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_variable] = "1"

import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Callable, Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.fold_fills_export import read_fills  # noqa: E402
from scripts.experiments.report_common import table_of  # noqa: E402
from scripts.explore import e236_read as e, e238_panel as panel, e270_read as e270  # noqa: E402
from scripts.explore.e238_downstream import e265_sources  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.e254_read import Source, _run_fault, b2_configuration  # noqa: E402
from scripts.explore.e273_read import refusal, words  # noqa: E402
from scripts.explore.e274_read import off, record  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown  # noqa: E402
from src.training.data import build_folds, fold_scaled  # noqa: E402
from src.training.distribution_metrics import fold_distribution_scores  # noqa: E402
from src.training.imputation_metrics import mean_mode_baselines  # noqa: E402
from src.training.types import PreparedDataset  # noqa: E402

DRAWS = {"MCAR": ("60nan", "d2_60nan", "d3_60nan"), "MAR": ("marf_60nan", "marfd2_60nan", "marfd3_60nan")}
RUNS, V35 = "e276-b2", "e276-tabpfn35"
STEM = "impute/induced"
CLASSICS = ("hgb", "missforest")
KEYS = {"b2": STEM, "v35": f"{STEM}/baseline/tabpfn", **{m: f"{STEM}/baseline/{m}" for m in CLASSICS}}  # source -> its keys in its record
RIVALS = {"v35": "TabPFN v3.5", "hgb": "HGB", "missforest": "missForest"}
PRIMARY, SECONDARY = "impute_score", "sw_score"
WHOLE = (PRIMARY, "dist_score", SECONDARY)  # finite on every fold
BESIDE = {"dist_score": "`dist_score`", "mae_num_z": "MAE", "macro_f1_cat": "macro-F1"}
LEAST = 11  # tables
Draws = Sequence[Mapping[str, e.Pair]]  # a line: per draw, table -> B2 against the opponent


@dataclass(frozen=True)
class Task:
    item: panel.Item
    run: Path  # B2's
    v35: tuple[Path, Path]  # fills directory, record
    classics: Path | None  # draw 1: the fills of HGB and missForest; None: the run logged every score


def lacks(path: Path, sources: Sequence[str]) -> str | None:
    header = set(pd.read_csv(path, nrows=0).columns)
    return next((f"did not log {KEYS[s]}/{score}" for s in sources for score in WHOLE if f"{KEYS[s]}/{score}" not in header), None)


def first_draw(mechanism: str, item: panel.Item, mcar: Mapping[tuple[str, int], Path], root: Path) -> Task:
    if mechanism == "MCAR":
        run, fills = mcar.get((item.variant, item.seed)), panel.fills_dir("hgb", item, root)
    else:
        run, files, _ = e265_sources(item, CLASSICS, root)
        fills = files["hgb"][0] if set(files) == set(CLASSICS) else None
    v35 = e270.new(item, root)
    why = _run_fault(run, item, None, Source({item.variant: ""}), root)
    if why or run is None or fills is None or v35 is None or lacks(v35[1], ["v35"]):
        raise ValueError(f"draw 1's {item.name}: B2's run {why or 'is whole'}, the trees' fills {fills}, v3.5 {v35}")
    return Task(item, run, v35, fills)


def tasks_of(root: Path) -> tuple[list[Task], list[str], list[str]]:
    """The whole (variant, seed)s, and the items FAILED and still open. Raises when a file of draw 1 is not there."""
    mcar, new = finished_runs(root, B2_ARMS[1]), finished_runs(root, RUNS)
    last, last35 = e.last_status(root, RUNS), words(root, V35)
    tasks: list[Task] = []
    failed: list[str] = []
    still: list[str] = []
    for mechanism, levels in DRAWS.items():
        tasks += [first_draw(mechanism, panel.Item(f"{t}_{levels[0]}", s, 1), mcar, root) for t in e.PRIMARY for s in e.SEEDS]
        for item in (panel.Item(f"{t}_{level}", s, 1) for level in levels[1:] for t in e.PRIMARY for s in e.SEEDS):
            run, v35 = new.get((item.variant, item.seed)), e270.new(item, root, (V35,))
            why = _run_fault(run, item, last.get(item.name), Source({item.variant: RUNS}), root)
            if why is None and run is not None:
                why = lacks(run / "metrics" / "raw_fold_metrics.csv", ["b2", *CLASSICS])
            said = last35.get(item.name, {"done"})
            why35 = "FAILED" if said == {"FAILED"} else "missing" if v35 is None else f"last status {', '.join(sorted(said))}" if said != {"done"} else lacks(v35[1], ["v35"])
            for home, fault in ((RUNS, why), (V35, why35)):
                if fault:
                    (failed if fault.endswith("FAILED") else still).append(f"{home}/{item.name}" + ("" if fault.endswith("FAILED") else f" ({fault})"))
            if not why and not why35 and run is not None and v35 is not None:
                tasks.append(Task(item, run, v35, None))
    return tasks, failed, still


def unit(task: Task) -> tuple[pd.DataFrame, list[str], list[str]]:
    """One (variant, seed): a row a fold with ``<source>/<score>``, the problems that leave its table out, and the refits off their run's record."""
    item, name = task.item, task.item.name
    raw, mine = record(task.run), pd.read_csv(task.v35[1]).set_index("fold").sort_index()
    out = pd.DataFrame({"variant": item.variant, "seed": item.seed, "fold": raw.index}).set_index("fold", drop=False)
    naive = [c for c in (f"{STEM}/baseline/mean_mode/{s}" for s in e.MEAN_MODE) if c in raw]
    problems = [f"{name}: v3.5's {c.removeprefix(f'{STEM}/baseline/')} is not the B2 run's" for c in off(raw, mine, naive)]
    if len(naive) < 2:  # mean/mode's impute_score is 1 by construction
        problems.append(f"{name}: the B2 run has no mean/mode score to check v3.5's folds by")
    fills = {"tabpfn": task.v35[0]} | (dict.fromkeys(CLASSICS, task.classics) if task.classics else {})
    scored = panel.item_unit(panel.Task(item, task.run, fills, panel.load(item.variant)))
    problems += scored.problems + [f"{name} fold {r.fold} {r.method}: {r.check1}" for r in scored.rows if r.check1]
    if problems:
        return out.reset_index(drop=True), problems, []
    for source, stem in KEYS.items():
        for score in (*WHOLE, *BESIDE):
            out[f"{source}/{score}"] = (mine if source == "v35" else raw).get(f"{stem}/{score}", np.nan)
    drifts = []
    for source, method in {"b2": "b2", "v35": "tabpfn", **({m: m for m in CLASSICS} if task.classics else {})}.items():
        ours = pd.DataFrame([{"fold": r.fold, PRIMARY: r.rescored, "dist_score": r.dist_score, SECONDARY: r.sw_score}
                             for r in scored.rows if r.method == method]).set_index("fold").add_prefix(f"{source}/")
        if task.classics and source != "v35":
            for score in ("dist_score", SECONDARY):
                out[f"{source}/{score}"] = ours[f"{source}/{score}"]
        if source in CLASSICS:
            gates = [panel.gate(float(a), float(b)) for a, b in zip(ours[f"{source}/{PRIMARY}"], out[f"{source}/{PRIMARY}"], strict=True)]
            if any(verdict == "excluded" for verdict, _ in gates):
                problems.append(f"{name}: {source}'s refit does not score as in the B2 run, within {panel.ABS}")
            elif any(verdict == "flagged" for verdict, _ in gates):
                drifts.append(f"{name} {source} {max(drift for _, drift in gates):.1g}")
        else:
            problems += [f"{name}: the {c} on record is not what the fills give" for c in off(out, ours, [f"{source}/{score}" for score in WHOLE])]
    problems += [f"{name}: a fold without {s}/{score}" for s in KEYS for score in WHOLE if not np.isfinite(out[f"{s}/{score}"]).all()]
    return out.reset_index(drop=True), problems, drifts


def kept(arm: e.Arm, mechanism: str) -> list[str]:
    """The tables whole in all three draws."""
    return [t for t in e.PRIMARY if all(f"{t}_{level}" in arm for level in DRAWS[mechanism])]


def line(arm: e.Arm, mechanism: str, rival: str, score: str) -> list[dict[str, e.Pair]]:
    return [{table_of(v): p for v, p in e270.pairs(arm, "b2", rival, score, [f"{t}_{level}" for t in kept(arm, mechanism)]).items()} for level in DRAWS[mechanism]]


def word(pairs: Mapping[str, e.Pair]) -> str:
    better, _, worse = e.counts(pairs)
    return e.tally_call(better, worse, len(pairs))


def verdict(draws: Draws, score: str) -> str:
    """The ticket's rule on one line."""
    if min(map(len, draws)) < LEAST:
        return "NOT EVALUABLE"
    first, *others = (e.across(pairs, score) for pairs in draws)
    if first.p >= 0.05:
        return "open"
    same = all(np.sign(t.median) == np.sign(first.median) for t in others)
    return "HOLDS" if same and not {"supported", "refuted"} <= {word(pairs) for pairs in draws} else "CHANGES"


def answer(verdicts: Sequence[str]) -> str:
    """The ticket's overall rule on the primary lines."""
    count = {v: verdicts.count(v) for v in ("open", "HOLDS", "CHANGES", "NOT EVALUABLE")}
    said = f"{count['HOLDS']} hold, {count['CHANGES']} change, {count['open']} open, {count['NOT EVALUABLE']} not evaluable"
    if count["CHANGES"]:
        return f"THE ORDER DEPENDS ON THE DRAW ({said})"
    if count["NOT EVALUABLE"] or not count["HOLDS"]:
        return f"NO ANSWER ({said})"
    return f"THE ORDER DOES NOT DEPEND ON THE DRAW ({said})"


def spread(arm: e.Arm, mechanism: str, rival: str, score: str, draws: Draws) -> pd.DataFrame:
    """Per table of the line ``draws``, the standard deviation of the gap over the three draws, and over the three seeds of draw 1."""
    seeds = [line({v: f[f["seed"] == s] for v, f in arm.items()}, mechanism, rival, score)[0] for s in e.SEEDS]
    return pd.DataFrame({side: {t: float(np.std([pairs[t].gap for pairs in three], ddof=1)) for t in three[0]}
                         for side, three in (("draws", draws), ("seeds", seeds))})


def _draw_cell(pairs: Mapping[str, e.Pair], score: str) -> str:
    t = e.across(pairs, score)
    return f"{t.median:+.1%}, {e270.tally(pairs)}, p {t.p:.3g}"


def render(arm: e.Arm, dropped: Sequence[str], failed: Sequence[str], drifts: Sequence[str], head: str) -> str:
    lines = {(m, r, s): line(arm, m, r, s) for s in (PRIMARY, SECONDARY) for m in DRAWS for r in RIVALS}
    verdicts = {k: verdict(draws, k[2]) for k, draws in lines.items()}
    read = {k: draws for k, draws in lines.items() if verdicts[k] != "NOT EVALUABLE"}

    def lines_table(score: str) -> str:
        return markdown(["mechanism", "B2 against", "draw 1", "draw 2", "draw 3", "the line"], [
            [m, RIVALS[r], *(f"{_draw_cell(p, s)}, *{word(p)}*" if verdicts[m, r, s] != "NOT EVALUABLE" else "-" for p in draws), f"**{verdicts[m, r, s]}**"]
            for (m, r, s), draws in lines.items() if s == score])

    tables = "\n".join(f"- {m}: {len(kept(arm, m))} of {len(e.PRIMARY)} tables; out: {', '.join(t for t in e.PRIMARY if t not in kept(arm, m)) or 'none'}." for m in DRAWS)
    out = [f"# E276: would another draw of the gaps change the order? (ticket 142)\n\n{head}",
           "Gap = (B2 − opponent) / opponent in paired fold means, 15 folds a table and draw; negative is B2 ahead (macro-F1: positive). A cell gives the median gap over tables, the tables where B2 is "
           "better / none / worse by the Nadeau–Bengio 95% interval at 1/4, and the two-sided Wilcoxon p over tables, uncorrected. Each word is E236's tally rule. "
           "Draw 1's scores were read before (E237, E238, E263, E270).",
           f"## 1. Coverage\n\n{tables}\n- FAILED items: {', '.join(failed) or 'none'}.\n- Left out: {'; '.join(dropped) or 'none'}.\n"
           f"- Draw 1's refits of HGB and missForest off their run's `impute_score` by more than 1e-6 relative (largest absolute difference): {', '.join(drifts) or 'none'}.",
           f"## 2. {answer([v for (_, _, s), v in verdicts.items() if s == PRIMARY])}\n\nPrimary lines, `{PRIMARY}`:\n\n{lines_table(PRIMARY)}\n\n"
           f"A line is open when draw 1's p is 0.05 or more. Otherwise it holds when draws 2 and 3 keep the sign of draw 1's median gap and no two draws say *supported* and *refuted*. "
           f"The order does not depend on the draw when every primary line that is not open holds; with all six open there is no answer. A mechanism needs {LEAST} tables.",
           f"## 3. Secondary lines, `{SECONDARY}`\n\nThey do not enter the answer.\n\n{lines_table(SECONDARY)}"]
    turned = [[m, RIVALS[r], f"`{s}`", f"{t} ({', '.join(p[t].call for p in draws)})"] for (m, r, s), draws in read.items() for t in draws[0] if {"better", "worse"} <= {p[t].call for p in draws}]
    out.append("## 4. Tables that turn, no call\n\nB2 is better in one draw and worse in another; the three draws in order.\n\n" + (markdown(["mechanism", "B2 against", "score", "table"], turned) if turned else "None."))
    rows = []
    for (m, r, s), draws in read.items():
        sd = spread(arm, m, r, s, draws)
        rows.append([m, RIVALS[r], f"`{s}`", *(f"{100 * sd[side].median():.2f}" for side in ("draws", "seeds")), f"{int((sd['draws'] > sd['seeds']).sum())} of {len(sd)}"])
    out.append("## 5. Spread between draws and between seeds, no call\n\nStandard deviation of a table's gap, in points of the gap (%), median over tables: over the three draws, each with its three seeds averaged, and over the three "
               "seeds of draw 1. A draw's gap averages three seeds, so if the draw had no effect the first would be about 1/√3 = 0.58 of the second, or less.\n\n"
               + markdown(["mechanism", "B2 against", "score", "between draws", "between seeds", "tables with more between draws"], rows))
    beside = [[m, RIVALS[r], title, str(len(draws[0])), *(_draw_cell(p, s) for p in draws)]
              for s, title in BESIDE.items() for m in DRAWS if len(kept(arm, m)) >= LEAST for r in RIVALS for draws in [line(arm, m, r, s)]]
    out.append("## 6. The other scores, no call\n\n" + markdown(["mechanism", "B2 against", "score", "tables", "draw 1", "draw 2", "draw 3"], beside))
    out.append("## 7. Each table: B2's gap in draws 1, 2 and 3\n\n" + "\n\n".join(
        f"{m}, `{s}`:\n\n" + markdown(["table", *RIVALS.values()], [
            [t, *(" · ".join(f"{p[t].gap:+.1%} {p[t].call}" for p in read[m, r, s]) for r in RIVALS)] for t in kept(arm, m)])
        for s in (PRIMARY, SECONDARY) for m in DRAWS if (m, "hgb", s) in read))
    return "\n\n".join(out) + "\n"


def read(root: Path, named: Sequence[str], processes: int, head: str) -> tuple[str, int]:
    """The page and 0, or why there is none and 3."""
    tasks, failed, still = tasks_of(root)
    if why := refusal(failed, still, named):
        return why, 3
    with ProcessPoolExecutor(processes) as pool:
        units = list(pool.map(unit, tasks))
    arm, dropped = e270.assemble([(frame, problems) for frame, problems, _ in units])
    return render(arm, dropped, failed, [d for _, _, drifts in units for d in drifts], f"{head}{len(tasks)} (variant, seed)s, seeds 7001 to 7003."), 0


Gap = Callable[[str, int, str, str, int, int], float]  # mechanism, draw, opponent, score, table number, seed


def _arm(gap: Gap) -> e.Arm:
    """B2 at 1 on every score, each opponent where B2's gap to it is ``gap``; the folds of a seed are equal."""
    arm: e.Arm = {}
    for m, levels in DRAWS.items():
        for draw, level in enumerate(levels, start=1):
            for i, t in enumerate(e.PRIMARY):
                frame = pd.DataFrame([{"seed": s, "fold": k, **{f"b2/{x}": 1.0 for x in (*WHOLE, *BESIDE)},
                                       **{f"{r}/{x}": 1 / (1 + gap(m, draw, r, x, i, s)) for r in RIVALS for x in (*WHOLE, *BESIDE)}} for s in e.SEEDS for k in panel.FOLDS])
                arm[f"{t}_{level}"] = frame
    return arm


def _selftest_rules() -> None:
    assert len(e.PRIMARY) == 12 and all(f"{t}_{level}" in e270.STAGES[stage][name] for t in e.PRIMARY for stage, name, level in ((1, "MCAR 60nan", "60nan"), (3, "MAR 60nan", "marf_60nan")))

    def pairs(better: int, none: int, worse: int, low: int) -> dict[str, e.Pair]:
        """A tally over tables, ``low`` of them with a negative gap."""
        calls = ["better"] * better + ["none"] * none + ["worse"] * worse
        return {f"t{i}": e.Pair(1.0, 1.0, (-1 if i < low else 1) * (0.1 + i / 1e3), call, 15, e.SEEDS) for i, call in enumerate(calls)}

    ahead, behind, flat = pairs(12, 0, 0, 12), pairs(0, 0, 12, 0), pairs(0, 12, 0, 6)
    assert [word(p) for p in (ahead, behind, flat)] == ["supported", "refuted", "mixed"]
    below = pairs(0, 7, 5, 7)  # refuted, though its median gap is still negative
    assert word(below) == "refuted" and e.across(below, PRIMARY).median < 0
    plain = pairs(5, 7, 0, 12)  # mixed, and draw 1's p is small
    turned = pairs(5, 7, 0, 0)  # the same words, the other sign
    for draws, wanted in (((ahead, ahead, ahead), "HOLDS"), ((ahead, plain, ahead), "HOLDS"), ((behind, behind, behind), "HOLDS"), ((ahead, ahead, behind), "CHANGES"), ((ahead, behind, ahead), "CHANGES"),
                          ((ahead, below, ahead), "CHANGES"), ((plain, below, plain), "HOLDS"), ((plain, below, ahead), "CHANGES"), ((plain, turned, plain), "CHANGES"), ((flat, ahead, behind), "open"), ((flat, flat, flat), "open")):
        assert verdict(draws, PRIMARY) == wanted, (wanted, [word(p) for p in draws])
    small = {t: p for t, p in ahead.items() if t != "t0"}
    assert verdict((small, small, small), PRIMARY) == "HOLDS"
    assert verdict((ahead, ahead, {t: p for t, p in small.items() if t != "t1"}), PRIMARY) == "NOT EVALUABLE"
    for verdicts, start in ((["HOLDS"] * 6, "THE ORDER DOES NOT"), (["HOLDS"] + ["open"] * 5, "THE ORDER DOES NOT"), (["open"] * 6, "NO ANSWER"), (["HOLDS"] * 5 + ["CHANGES"], "THE ORDER DEPENDS"),
                            (["HOLDS"] * 3 + ["NOT EVALUABLE"] * 3, "NO ANSWER"), (["CHANGES"] + ["open"] * 2 + ["NOT EVALUABLE"] * 3, "THE ORDER DEPENDS")):
        assert answer(verdicts).startswith(start), answer(verdicts)


def _selftest_page() -> None:
    def base(m: str, draw: int, r: str, s: str, i: int, seed: int) -> float:
        """B2 ahead of the trees and behind v3.5, but the other way round on macro-F1; the draws 1 point apart, the seeds 2."""
        return (0.2 if (r == "v35") != (s == "macro_f1_cat") else -0.2) + i / 1e3 + 0.01 * (draw - 2) + 0.02 * (seed - 7002)

    def page(gap: Gap, out: Sequence[str] = (), dropped: Sequence[str] = ()) -> str:
        return render({v: f for v, f in _arm(gap).items() if v not in out}, dropped, [], [], "h")

    text = page(base)
    assert "## 2. THE ORDER DOES NOT DEPEND ON THE DRAW (6 hold, 0 change, 0 open, 0 not evaluable)" in text and text.count("**HOLDS**") == 12 and "— " not in text, text[:3000]
    assert text.count("0 / 0 / 12, p 0.000488, *refuted*") == 12 and text.count("12 / 0 / 0, p 0.000488, *supported*") == 24, text
    assert "\n\nNone.\n\n## 5." in text and "| MCAR | HGB | macro-F1 | 12 | +19.5%, 12 / 0 / 0" in text
    one = text.split("## 5.")[1].split("## 6.")[0]
    between = [[float(x) for x in row.split("|")[4:6]] for row in one.splitlines() if "of 12" in row]
    assert len(between) == 12 and all(abs(a - 1) < 0.05 and abs(b - 2) < 0.05 for a, b in between) and one.count("| 0 of 12 |") == 12, one

    def changed(what: Mapping[tuple[str, int, str, str], float]) -> Gap:
        return lambda m, draw, r, s, i, seed: base(m, draw, r, s, i, seed) if (m, draw, r, s) not in what else what[m, draw, r, s]

    text = page(changed({("MAR", 3, "hgb", PRIMARY): 0.1}))
    assert "THE ORDER DEPENDS ON THE DRAW (5 hold, 1 change," in text and text.count("**CHANGES**") == 1
    assert text.count("(better, better, worse)") == 12 and "| MAR | HGB | `impute_score` | churn (better, better, worse) |" in text
    text = page(changed({("MAR", 2, "missforest", SECONDARY): 0.1}))
    assert "THE ORDER DOES NOT DEPEND ON THE DRAW (6 hold" in text and text.count("**CHANGES**") == 1  # a secondary line does not enter the answer

    def level(m: str, draw: int, r: str, s: str, i: int, seed: int) -> float:
        """No order on draw 1, a clear one after."""
        sign = i % 2 if draw == 1 else draw % 2
        return (0.1 + i / 1e3) * (1 if sign else -1)

    text = page(level)
    assert "NO ANSWER (0 hold, 0 change, 6 open" in text and text.count("**open**") == 12
    # A table short in one draw leaves all three and every opponent of that mechanism; the other mechanism keeps it.
    text = page(base, ["churn_d3_60nan"], ["churn_d3_60nan: a seed is missing"])
    assert "- MCAR: 11 of 12 tables; out: churn." in text and "- MAR: 12 of 12 tables; out: none." in text and text.count(" 11 / 0 / 0, p") >= 12 and "THE ORDER DOES NOT" in text
    assert "Left out: churn_d3_60nan: a seed is missing." in text and text.count("| churn |") == 2
    text = page(base, ["churn_60nan", "wdbc_d2_60nan"])
    assert "NO ANSWER (3 hold, 0 change, 0 open, 3 not evaluable)" in text and text.count("**NOT EVALUABLE**") == 6 and "| MCAR | HGB | `impute_score` | " not in text and "| MCAR | HGB | macro-F1" not in text
    assert "| MCAR | HGB | - | - | - | **NOT EVALUABLE** |" in text and "MCAR, `" not in text


def _logged(run: Path, prepared: PreparedDataset, seed: int, files: Mapping[str, Path], name: str) -> pd.DataFrame:
    """``dist_score`` and ``sw_score`` as a new run logs them: ``fold_distribution_scores`` on the fold and the fills, no ledger table of the mean/mode's."""
    rows = []
    for k, part in enumerate(build_folds(prepared.frame, prepared.label_column, 5, seed), start=1):
        features = fold_scaled(prepared, part).frame.drop(columns=[prepared.label_column])
        train, test = (features.iloc[np.asarray(at)].reset_index(drop=True) for at in (part.train_indices, part.test_indices))
        cells = panel.read_ledger(run, k, "induced")
        fills = {"b2": cells["imputed"].to_numpy(dtype=object)}
        for method, directory in files.items():
            values, why = panel.aligned(cells, read_fills(directory / f"{name}_fold{k}.csv"), method)
            assert values is not None, why
            fills[method] = values
        naive = mean_mode_baselines(train, prepared.numerical_columns, prepared.categorical_columns)
        scores = fold_distribution_scores(fills, cells, train, test, prepared.numerical_columns, naive, seed, k)
        rows.append({"fold": k, **{f"{STEM}/{key}".replace("/b2/", "/") if key.startswith("b2/") else f"{STEM}/baseline/{key}": x for key, x in scores.items()}})
    return pd.DataFrame(rows)


def _selftest_files(root: Path) -> None:
    """Three draws of two mechanisms on one fabricated table, the same gaps under six names: draw 1 as the old runs wrote it, draws 2 and 3 with
    the distribution scores logged. The page, the checks and the refusals."""
    source = "cmc_20nan"
    prepared = panel._fabricate(root, {1: [source]})[source]
    trees, tab = root / "e238-panel" / "classics" / "fills", root / "e238-offline" / "tabpfn" / "fills"
    old = finished_runs(root, B2_ARMS[1])
    for (_, seed), run in old.items():
        name = f"{source}_s{seed}"
        (run / "hyperparameters.json").write_text(json.dumps(b2_configuration()))
        raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv")
        logged = _logged(run, prepared, seed, {**dict.fromkeys(CLASSICS, trees), "tabpfn": tab}, name)
        mine = pd.read_csv(root / "e236-offline" / "tabpfn" / f"{name}.csv").merge(raw[["fold", *(c for c in map(str, raw) if "/mean_mode/" in c)]], on="fold").merge(
            logged[["fold", *(c for c in map(str, logged) if "/tabpfn/" in c)]], on="fold")
        for mechanism, levels in DRAWS.items():
            for draw, level in enumerate(levels, start=1):
                new = f"cmc_{level}_s{seed}"
                home = root / (RUNS if draw > 1 else B2_ARMS[1] if mechanism == "MCAR" else "e263-b2") / new / "results" / f"cmc_{level}" / run.name
                shutil.copytree(run, home)
                if draw > 1:
                    raw.merge(logged[[c for c in map(str, logged) if "/tabpfn/" not in c]], on="fold").to_csv(home / "metrics" / "raw_fold_metrics.csv", index=False)
                else:
                    record_of = root / "e263-classics" if mechanism == "MAR" else root / "e238-panel" / "classics"
                    (record_of / "fills").mkdir(parents=True, exist_ok=True)
                    raw.to_csv(record_of / f"{new}.csv", index=False)
                    for k in panel.FOLDS:
                        shutil.copy(trees / f"{name}_fold{k}.csv", record_of / "fills" / f"{new}_fold{k}.csv")
                v35 = root / (V35 if draw > 1 else e270.HOMES[0]) / "tabpfn"
                (v35 / "fills").mkdir(parents=True, exist_ok=True)
                mine.to_csv(v35 / f"{new}.csv", index=False)
                for k in panel.FOLDS:
                    shutil.copy(tab / f"{name}_fold{k}.csv", v35 / "fills" / f"{new}_fold{k}.csv")

    first = Task(panel.Item("cmc_60nan", 7001, 1), finished_runs(root, B2_ARMS[1])["cmc_60nan", 7001], (root / e270.HOMES[0] / "tabpfn" / "fills", root / e270.HOMES[0] / "tabpfn" / "cmc_60nan_s7001.csv"), trees)
    name = "cmc_d2_60nan_s7001"
    run, table = finished_runs(root, RUNS)["cmc_d2_60nan", 7001] / "metrics" / "raw_fold_metrics.csv", root / V35 / "tabpfn" / f"{name}.csv"
    second = Task(panel.Item("cmc_d2_60nan", 7001, 1), run.parents[1], (table.parent / "fills", table), None)
    with mock.patch.object(e, "PRIMARY", ("cmc",)), mock.patch.object(panel, "load", lambda _: prepared):
        (a, wrong, _), (b, wrong2, _) = unit(first), unit(second)
        assert wrong == wrong2 == [] and a[[f"{s}/{x}" for s in KEYS for x in WHOLE]].notna().all(axis=None)
        numbers = [f"{s}/{x}" for s in KEYS for x in (*WHOLE, *BESIDE)]
        assert np.allclose(a[numbers], b[numbers], rtol=1e-6, atol=0.0, equal_nan=True)  # from the stored fills, and as a new run logs them
        assert a["hgb/sw_score"].nunique() == 5 and not np.allclose(a["hgb/sw_score"], a["missforest/sw_score"])

        def expect(code: int, said: str, named: Sequence[str] = ()) -> None:
            text, got = read(root, named, 2, "")
            assert got == code and said in text, (got, text[:1800])
            assert code == 0 or "p 0." not in text and "%" not in text, text

        expect(0, "- MCAR: 1 of 1 tables; out: none.\n- MAR: 1 of 1 tables; out: none.\n- FAILED items: none.\n- Left out: none.")
        whole, whole35 = run.read_text(), table.read_text()
        for path, key, said in ((run, f"{STEM}/sw_score", "the b2/sw_score on record is not what the fills give"), (table, f"{STEM}/baseline/tabpfn/sw_score", "the v35/sw_score on record is not"),
                                (table, f"{STEM}/baseline/mean_mode/mae_num_z", "v3.5's mean_mode/mae_num_z is not the B2 run's")):
            for by, words_ in ((1e-5, f"Left out: {name}: {said}"), (1e-8, "Left out: none.")):
                frame = pd.read_csv(path)
                frame[key] *= 1 + by
                frame.to_csv(path, index=False)
                assert words_ in f"Left out: {'; '.join(unit(second)[1]) or 'none'}.", (key, by, unit(second)[1])
                path.write_text(whole if path == run else whole35)
        for by, bad, listed in ((1e-3, 0, 1), (1e-2, 1, 0), (1e-9, 0, 0)):  # a refit off its run's record: listed within 0.005, out beyond
            record_path = first.run / "metrics" / "raw_fold_metrics.csv"
            before = record_path.read_text()
            panel._edit_csv(record_path, 2, f"{STEM}/baseline/hgb/{PRIMARY}", by)
            _, problems, drifts = unit(first)
            assert (len(problems), len(drifts)) == (bad, listed), (problems, drifts)
            record_path.write_text(before)
        cut = table.parent / "fills" / f"{name}_fold3.csv"
        cells = cut.read_text()
        cut.write_text("\n".join(cells.splitlines()[:-1]) + "\n")
        expect(0, f"- MCAR: 0 of 1 tables; out: cmc.\n- MAR: 1 of 1 tables; out: none.\n- FAILED items: none.\n- Left out: {name} fold 3 tabpfn: cells differ: 1 missing from the fills")
        cut.write_text(cells)

        pd.read_csv(run).drop(columns=f"{STEM}/baseline/hgb/sw_score").to_csv(run, index=False)
        expect(3, f"1 items open, e.g. ['{RUNS}/{name} (did not log {STEM}/baseline/hgb/sw_score)']")
        run.write_text(whole)
        (run.parents[1] / "hyperparameters.json").write_text(json.dumps({**b2_configuration(), "LAYERS": 4}))
        expect(3, f"{RUNS}/{name} (configuration not its arm's in LAYERS)")
        (run.parents[1] / "hyperparameters.json").write_text(json.dumps(b2_configuration()))
        log, log35 = root / RUNS / "progress.log", root / V35 / "progress.log"
        log35.write_text(f"2026-12-25 03:00:00 -0300 start tabpfn_cell:{name}\n")
        expect(3, f"{V35}/{name} (last status start)")
        table.unlink()
        expect(3, f"{V35}/{name} (missing)")
        log35.write_text(f"2026-12-25 03:00:00 -0300 FAILED tabpfn_cell:{name}\n")
        expect(3, f"FAILED items ['{V35}/{name}']")
        expect(3, f"FAILED items ['{V35}/{name}']", [f"{RUNS}/{name}"])
        expect(0, f"- MCAR: 0 of 1 tables; out: cmc.\n- MAR: 1 of 1 tables; out: none.\n- FAILED items: {V35}/{name}.\n- Left out: cmc_d2_60nan: a seed is missing.", [f"{V35}/{name}"])
        table.write_text(whole35)
        log35.unlink()
        log.write_text(f"2026-12-25 03:00:00 -0300 start {name}\n")
        expect(3, "last status start")
        shutil.rmtree(root / RUNS / name)
        log.write_text(f"2026-12-25 03:00:00 -0300 FAILED {name}\n")
        expect(3, f"FAILED items ['{RUNS}/{name}']")
        shutil.rmtree(root / RUNS)
        shutil.rmtree(root / V35)
        assert [len(x) for x in tasks_of(root)] == [6, 0, 24]  # nothing arrived yet
        shutil.rmtree(root / "e263-classics")
        try:
            tasks_of(root)
        except ValueError as stop:
            assert "draw 1's cmc_marf_60nan_s7001" in str(stop)
        else:
            raise AssertionError("draw 1's fills were missing")


def _selftest_main() -> None:
    dirty = subprocess.CompletedProcess([], 0, stdout="?? scripts/x.py")
    with mock.patch.object(subprocess, "run", lambda *_, **__: dirty):
        try:
            main(["read"])
        except SystemExit as stop:
            assert "uncommitted" in str(stop)
        else:
            raise AssertionError("read with uncommitted code")


def selftest() -> None:
    _selftest_rules()
    _selftest_page()
    with tempfile.TemporaryDirectory() as directory:
        _selftest_files(Path(directory))
    _selftest_main()
    print("selftest ok")


def main(argv: Sequence[str]) -> int:
    if list(argv) == ["selftest"]:
        selftest()
        return 0
    if list(argv) == ["coverage"]:
        tasks, failed, still = tasks_of(DEFAULT_ROOT)
        print(f"{len(tasks)} of {len(e.PRIMARY) * len(e.SEEDS) * 6} (variant, seed)s whole, draw 1's among them; {len(failed)} items FAILED {failed}, {len(still)} open, e.g. {still[:4]}")
        return 3 if still else 0
    if not argv or argv[0] != "read":
        sys.exit(__doc__)
    if subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src", "docs/tickets", "configs/b2.json"], capture_output=True, text=True, check=True, cwd=REPO).stdout:
        sys.exit("NOT READ: scripts, src, the tickets or configs/b2.json hold uncommitted changes")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
    text, code = read(DEFAULT_ROOT, argv[1:], int(os.environ.get("E276_PROCESSES", "4")), f"Reader at `{commit}`, ")
    print(text, end="" if code == 0 else "\n", file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

"""One reader for two studies of how TabPFN v3.5's predictions become fills: E273 (ticket imputation-protocol/139) and E275 (141).

    uv run --python 3.11 python -B scripts/explore/e273_read.py coverage|read e273|e275 [<FAILED item>...]
    uv run --python 3.11 python -B scripts/explore/e273_read.py selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set and everything committed. Prints Markdown. ``E273_PROCESSES``
(default 16), one BLAS thread each. One read a study: exit 3, with no score printed, while an item is open, or FAILED and not named on
the command line (naming it says its failure was explained). E275 also waits for ``e275-downstream/summary.csv``
(``e275_downstream.py``), and takes each classifier alone from the CSVs beside it; a unit of it is named ``downstream:<variant>_s<seed>``.

Items: E270's 132 variants of stages 1 to 3, seeds 7001 to 7003, written by ``e271_routes.py run --arms``. B2's runs and v3.5's reference
fills are E270's (``e270_read.tasks_of``). An arm's scores come from its CSV, its draws averaged score by score (``e271_read.arms_of``);
``dist_score`` and ``sw_score`` of B2 and the shuffled control are the panel's (``e238_panel.item_unit``). An item with a problem is named,
and its variant is left out, as in E270.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_variable] = "1"

import contextlib  # noqa: E402
import io  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass, replace  # noqa: E402
from pathlib import Path  # noqa: E402
from types import SimpleNamespace  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.report_common import holm, table_of  # noqa: E402
from scripts.explore import e236_read as e, e238_panel as panel, e270_read as e270, e271_routes as routes  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.e271_read import REFERENCE, STEPS, arms_of  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown  # noqa: E402
from src.training.types import PreparedDataset  # noqa: E402

BLOCK1 = [v for level in e270.STAGES[1].values() for v in level]
X37 = [v for name, level in e270.STAGES[2].items() if name.startswith("MCAR") for v in level]
MECHANISMS = {**{f"Block 1, {name}": level for name, level in e270.STAGES[3].items()},
              **{f"X37, {name}": level for name, level in e270.STAGES[2].items() if not name.startswith("MCAR")}}
OTHERS = [v for level in MECHANISMS.values() for v in level]
EPOCH_BY_SW = "e248-sw"
SW_VARIANTS = [*e270.STAGES[1]["MCAR 60nan"], *e270.STAGES[1]["MCAR 80nan"]]
DOWNSTREAM = "e275-downstream"
USED = {name: e270.STAGES[1][name] for name in ("MCAR 20nan", "MCAR 60nan")}  # P3's
LEAST_USED = 22  # of P3's 24 variants, E270's 44 of 48
DOWNSTREAM_LEVELS = {**USED, **e270.STAGES[3]}  # E268's 64 variants
MEASURES = {"prauc": "PR-AUC", "f1": "macro-F1"}
CALLED = ("impute_score", "sw_score")  # the scores with a call
HIGHER = "macro_f1_cat"  # e236_read reads its direction, higher is better, off this name
SCORES = (*e270.RECORDED, *e270.DISTANCES)
FED, DRAW = "e1_fed_near", "e8_alone_draw"
NAMES = {"b2": "B2", "b2_sw": "B2, epoch by `sw_score`,", REFERENCE: "the mean (ours)", FED: "OTBench's way", DRAW: "the draw", "draw": "the draw", "mean": "the mean (ours)"}
FOLDS = [1, 2, 3, 4, 5]


@dataclass(frozen=True)
class Study:
    title: str
    home: str
    arms: tuple[str, ...]  # as e271_routes.py names them
    tests: tuple[tuple[str, str, str], ...]  # A, B, score: P1, P2, ...


def averaged(arms: Sequence[str]) -> list[str]:
    """The arms' names once their draws are averaged."""
    return list(dict.fromkeys(arm.rsplit("_", 1)[0] if arm[-1].isdigit() else arm for arm in arms))


def three(arm: str) -> tuple[str, ...]:
    return tuple(f"{arm}_{k}" for k in routes.DRAWS)


STUDIES = {
    "e273": Study("E273: OTBench's way to impute with TabPFN v3.5 against ours (ticket 139)", "e273-routes",
                  (REFERENCE, "e8_alone_median", "e1_alone_mean", *three("e1_alone_near"), "e1_fed_mean", *three(FED)),
                  ((FED, REFERENCE, "impute_score"), (FED, REFERENCE, "sw_score"), ("b2", FED, "impute_score"))),
    "e275": Study("E275: a draw instead of the mean as TabPFN v3.5's fill (ticket 141)", "e275-draws",
                  (REFERENCE, *three(DRAW)), ((DRAW, REFERENCE, "sw_score"), ("b2", DRAW, "sw_score"))),
}


@dataclass(frozen=True)
class Task:
    item: panel.Item
    run: Path  # B2's
    reference: Path  # E270's v3.5 fills
    home: Path
    arms: tuple[str, ...]
    by_sw: Path | None  # B2's run with the epoch kept by sw_score


def words(root: Path, experiment: str) -> dict[str, set[str]]:
    """Each item's last word in the progress log, one per runner that logged it."""
    last: dict[str, set[str]] = {}
    for name, word in e.last_status(root, experiment).items():
        last.setdefault(name.split(":")[-1], set()).add(word)
    return last


def whole(home: Path, name: str, arms: Sequence[str]) -> bool:
    """Five folds, every arm and five fills files. Reads the header and the fold column, never a score."""
    record = home / f"{name}.csv"
    if not record.exists() or not all((home / "fills" / f"{name}_fold{k}.csv").exists() for k in FOLDS):
        return False
    header = set(pd.read_csv(record, nrows=0).columns)
    return all(f"impute/induced/baseline/{arm}/{score}" in header for arm in arms for score in CALLED) and sorted(pd.read_csv(record, usecols=["fold"])["fold"]) == FOLDS


def split(names: Sequence[str], done: Mapping[str, bool], last: Mapping[str, set[str]]) -> tuple[list[str], list[str]]:
    """The names not done: FAILED ones, and those still open."""
    missing = [name for name in names if not done[name]]
    failed = [name for name in missing if last.get(name) == {"FAILED"}]
    return failed, [name for name in missing if name not in failed]


def tasks_of(study: Study, root: Path) -> tuple[list[Task], list[str], list[str]]:
    """The whole items, those FAILED and those still open. Raises when an E270 item or a run of B2 is not there."""
    by_sw = finished_runs(root, EPOCH_BY_SW) if study is STUDIES["e275"] else {}
    tasks: list[Task] = []
    for stage in (1, 2, 3):
        old, lost, waiting = e270.tasks_of(stage, root)
        if lost or waiting:
            raise ValueError(f"E270's items are not there: {[*lost, *waiting][:4]}")
        for t in old:
            run = by_sw[t.item.variant, t.item.seed] if by_sw and t.item.variant in SW_VARIANTS else None
            tasks.append(Task(t.item, t.run, t.v35[0], root / study.home, study.arms, run))
    done = {t.item.name: whole(t.home, t.item.name, study.arms) for t in tasks}
    return [t for t in tasks if done[t.item.name]], *split(list(done), done, words(root, study.home))


def downstream(root: Path, lost: Sequence[str]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """The summary's whole units, those FAILED (or whose item is) and those still open, as ``downstream:<item>``."""
    path = root / DOWNSTREAM / "summary.csv"
    frame = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["variant", "seed", "fold", "arm", *MEASURES])
    wanted = [(arm, k) for arm in ("draw", "mean") for k in FOLDS]
    units = {f"{v}_s{s}": g for (v, s), g in frame.groupby(["variant", "seed"])}
    names = [f"{v}_s{s}" for level in DOWNSTREAM_LEVELS.values() for v in level for s in e.SEEDS]
    done = {n: n in units and sorted(zip(units[n]["arm"], units[n]["fold"])) == wanted and bool(np.isfinite(units[n][[*MEASURES]].to_numpy(dtype=float)).all())
            for n in names}
    failed, still = split(names, done, {**words(root, DOWNSTREAM), **{n: {"FAILED"} for n in lost}})
    keep = [units[n] for n in names if done[n]]
    return pd.concat(keep, ignore_index=True) if keep else frame.iloc[:0], [f"downstream:{n}" for n in failed], [f"downstream:{n}" for n in still]


def by_classifier(root: Path, names: Sequence[str]) -> pd.DataFrame:
    """The units' own CSVs: each classifier's scores, the three draws' averaged. ``pooled`` scores their averaged probabilities."""
    arms = {REFERENCE: "mean", **dict.fromkeys(three(DRAW), "draw"), f"{DRAW}_pooled": "pooled"}
    frame = pd.concat([pd.read_csv(root / DOWNSTREAM / "csv" / f"{name}.csv") for name in names], ignore_index=True)
    frame = frame[(frame["train"] == "filled") & frame["method"].isin(arms)]
    rows = frame.groupby(["variant", "seed", "fold", "learner"])["method"].agg(set)
    if len(short := rows[rows.map(lambda found: found != set(arms))]) or not np.isfinite(frame[[*MEASURES]]).all(axis=None):
        raise ValueError(f"a downstream CSV lacks an arm or a value: {[*short.index[:3]]}")
    return frame.assign(arm=frame["method"].map(arms)).groupby(["variant", "seed", "fold", "learner", "arm"])[[*MEASURES]].mean().reset_index()


def refusal(failed: Sequence[str], still: Sequence[str], named: Sequence[str]) -> str | None:
    if still:
        return f"NOT READ: {len(still)} items open, e.g. {list(still[:4])}"
    if set(failed) != set(named):
        return f"NOT READ: FAILED items {sorted(failed)}; explain them, then name them on the command line"
    return None


def fill_check(home: Path, reference: Path, name: str) -> list[str]:
    """``e271_routes.gate``'s complaints on one item: the reference arm must give E270's fills in all five folds."""
    said = io.StringIO()
    try:
        with contextlib.redirect_stdout(said):
            routes.gate(home, reference, [name])
    except ValueError as why:
        return [f"{name}: {why}"]
    lines = said.getvalue().splitlines()
    return [line for line in lines if not line.endswith(": ok")] + ([] if len(lines) == 5 else [f"{name}: {len(lines)} of 5 folds beside E270's fills"])


def add_b2(out: pd.DataFrame, name: str, run: Path, task: Task, table: pd.DataFrame, prepared: PreparedDataset, fills: Mapping[str, Path]) -> list[str]:
    """One run of B2 as ``<name>/<score>``, and the shuffled control beside; its mean/mode must be the item's."""
    item = task.item
    stem = f"impute/{panel.population(item.variant)}"
    raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv").set_index("fold").sort_index()
    problems = [f"{item.name}: the mean/mode {score} is not that of {name}'s run" for score in e.MEAN_MODE if (key := f"{stem}/baseline/mean_mode/{score}") in raw
                and not (key in table and np.allclose(raw[key], table[key], rtol=1e-6, atol=0.0, equal_nan=True))]
    for score in e270.RECORDED:
        out[f"{name}/{score}"] = raw[f"{stem}/{score}"] if f"{stem}/{score}" in raw else np.nan
    scored = panel.item_unit(panel.Task(item, run, fills, prepared))
    problems += scored.problems + [f"{item.name} fold {r.fold} {r.method}: {r.check1}" for r in scored.rows if r.check1]
    for row in scored.rows:
        if (source := {"b2": name, "shuffled": "shuffled"}.get(row.method)) and row.check1 is None:
            out.loc[row.fold, [f"{source}/dist_score", f"{source}/sw_score"]] = [row.dist_score, row.sw_score]
    return problems


def unit(task: Task) -> tuple[pd.DataFrame, list[str]]:
    """One (variant, seed): a row a fold with ``<source>/<score>``, and the problems that leave the item out."""
    item = task.item
    problems = fill_check(task.home, task.reference, item.name)
    table = pd.read_csv(task.home / f"{item.name}.csv").set_index("fold", drop=False).sort_index()
    out = arms_of(table)
    out.insert(0, "variant", item.variant)
    prepared = panel.load(item.variant)
    problems += add_b2(out, "b2", task.run, task, table, prepared, {REFERENCE: task.home / "fills"})
    if not problems and task.by_sw is not None and (wrong := add_b2(out, "b2_sw", task.by_sw, task, table, prepared, {})):
        raise ValueError(f"{EPOCH_BY_SW}, read whole in E248: {wrong}")
    if problems:
        return out, problems
    out = out.reset_index(drop=True).replace([np.inf, -np.inf], np.nan)
    for score in CALLED:
        for arm in averaged(task.arms):
            mine = out[f"{arm}/{score}"] if f"{arm}/{score}" in out else pd.Series(np.nan, index=out.index)
            if (mine.isna() & (out[f"b2/{score}"].notna() | (score == "impute_score"))).any():
                problems.append(f"{item.name}: {arm} has a fold without {score}")
    return out, problems


def assemble(units: Sequence[tuple[pd.DataFrame, list[str]]]) -> tuple[e.Arm, list[str], set[str]]:
    """The variants without a problem in any seed, the problems, and the variants left out."""
    everything = pd.concat([frame for frame, _ in units], ignore_index=True)
    seeds = everything.groupby("variant")["seed"].nunique()
    out = {str(f["variant"].iloc[0]) for f, problems in units if problems} | {str(v) for v in seeds[seeds < len(e.SEEDS)].index}
    return ({str(v): g.drop(columns="variant").reset_index(drop=True) for v, g in everything.groupby("variant") if v not in out},
            [p for _, problems in units for p in problems], out)


def used(summary: pd.DataFrame, measure: str, variants: Sequence[str], a: str = "draw") -> dict[str, e.Pair]:
    """The draw (or ``a``) against the mean downstream; ``gap`` is the absolute difference."""
    wide = summary[summary["variant"].isin(variants)].pivot(index=["variant", "seed", "fold"], columns="arm", values=measure).add_suffix(f"/{HIGHER}").reset_index()
    arm: e.Arm = {str(v): g for v, g in wide.groupby("variant")}
    return {v: replace(p, gap=p.a - p.b) for v, p in e.compare(arm, a, arm, "mean", HIGHER).items()}


Test = tuple[str, str, str, dict[str, e.Pair]]  # A, B, the score, its pairs


def called(tests: Sequence[Test], tables: int, least: Sequence[int]) -> tuple[list[str], list[str]]:
    """A line and a call per test, Holm over them; no call short of a table, or of the least variants."""
    across = [e.across(pairs, HIGHER if score in MEASURES else score) for _, _, score, pairs in tests]
    enough = [t.tables == tables and len(pairs) >= n and np.isfinite(t.p) for t, (*_, pairs), n in zip(across, tests, least, strict=True)]
    adjusted = holm({str(i): t.p if ok else 1.0 for i, (t, ok) in enumerate(zip(across, enough))})
    lines, calls = [], []
    for i, ((a, b, score, pairs), t, ok) in enumerate(zip(tests, across, enough)):
        p = adjusted[str(i)]
        calls.append(e.opponent_call(p, t.a_ahead, NAMES[b], NAMES[a]) if ok else "NOT EVALUABLE")
        middle = f"{t.median:+.4f}" if score in MEASURES else f"{t.median:+.1%}"
        shown = f"downstream {MEASURES[score]}" if score in MEASURES else f"`{score}`"
        lines.append(f"- **P{i + 1}, {NAMES[a]} against {NAMES[b]}, {shown}: {calls[-1]}** (Holm p over {len(tests)} = {p:.3g}, "
                     f"median {'difference' if score in MEASURES else 'gap'} {middle}, {t.tables} tables, {e270.tally(pairs)} of {len(pairs)})")
    return lines, calls


def label(arm: str) -> str:
    return NAMES.get(arm, f"`{arm}`")


def scores_table(arm: e.Arm, groups: Mapping[str, Sequence[str]], against: Sequence[tuple[str, str]]) -> str:
    rows = []
    for name, variants in groups.items():
        for a, b in against:
            for score in SCORES:
                if p := e270.pairs(arm, a, b, score, variants):
                    t = e.across(p, score)
                    rows.append([name, f"{label(a)} against {label(b)}", f"`{score}`", str(t.tables), f"{t.median:+.1%}", f"{t.p:.3g}", e270.tally(p)])
    return markdown(["variants", "A against B", "score", "tables", "median gap", "p", "better / none / worse"], rows)


def render(study: Study, arm: e.Arm, summary: pd.DataFrame, each: pd.DataFrame, dropped: Sequence[str], failed: Sequence[str], head: str) -> str:
    second = study is STUDIES["e275"]
    fits = [v for level in USED.values() for v in level]
    first, again = ([(a, b, s, e270.pairs(arm, a, b, s, variants)) for a, b, s in study.tests] for variants in (BLOCK1, X37))
    if second:
        first.append(("draw", "mean", "prauc", used(summary, "prauc", fits)))
    (tables, least), (tables_again, least_again) = e270.LEAST[1], e270.LEAST[2]
    lines, calls = called(first, tables, [least] * len(study.tests) + [LEAST_USED] * second)
    lines_again, calls_again = called(again, tables_again, [least_again] * len(again))
    agree = [f"- P{i}: **{f'general, {one}' if one == two and one not in ('no call', 'NOT EVALUABLE') else 'not general'}** (Block 1: {one}; X37: {two})"
             for i, (one, two) in enumerate(zip(calls, calls_again), start=1)]
    out = [f"# {study.title}\n\n{head}",
           "Gap = (A − B) / B in paired fold means, negative is A ahead (macro-F1: positive); downstream, the difference A − B, positive is A ahead. "
           "Better / none / worse is for A, per variant, by the Nadeau–Bengio 95% interval at 1/4. Wilcoxon over tables, two-sided, each the mean gap of its variants. "
           "The three draws' scores are averaged, never their fills.",
           f"## 1. Coverage\n\n- Variants read: {len(arm)} of {len(BLOCK1) + len(X37) + len(OTHERS)}, {sum(f['seed'].nunique() for f in arm.values())} items. "
           f"FAILED: {', '.join(failed) or 'none'}.\n- Left out: {'; '.join(dropped) or 'none'}.",
           "## 2. Calls, MCAR\n\nBlock 1:\n\n" + "\n".join(lines) + "\n\nX37's tables:\n\n" + "\n".join(lines_again)
           + "\n\nGeneral only when both sets call it the same way:\n\n" + "\n".join(agree) + ("\n- P3 has no second set." if second else "")]
    tallies = []
    for name, variants in {**MECHANISMS, "all of them": OTHERS}.items():
        for a, b, score in study.tests:
            better, none, worse = e.counts(p := e270.pairs(arm, a, b, score, variants))
            tallies.append([name, f"{label(a)} against {label(b)}", f"`{score}`", e.tally_call(better, worse, len(p)).upper(), f"{better} / {none} / {worse} of {len(p)}"])
    out.append("## 3. MAR, self-masking and censoring (E236's tally rule, no general claim)\n\n"
               + markdown(["variants", "A against B", "score", "tally", "better / none / worse"], tallies))
    steps = [pair for pairs in STEPS.values() for pair in pairs if set(pair) <= set(averaged(study.arms))]
    against = list(dict.fromkeys([*((a, b) for a, b, _ in study.tests), ("b2", REFERENCE), *steps]))
    groups = {"Block 1, MCAR": BLOCK1, "X37, MCAR": X37, "the 52 under a mechanism": OTHERS}
    out.append("## 4. Every score, no call (p uncorrected)\n\n" + scores_table(arm, groups, against))
    sources = ["b2", REFERENCE, study.tests[0][0]]
    control = {m: e270.pairs(arm, m, "shuffled", "sw_score", list(arm)) for m in sources}
    out.append("## 5. Beside the shuffled truth, `sw_score`, no call\n\nThe control has the right distributions and the wrong rows (E269): where an arm does not lead it, `sw_score` says nothing of the arm's rows.\n\n"
               + markdown(["variants", *(f"{label(m)} against the control" for m in sources)],
                          [[name, *(f"{e.across(p, 'sw_score').median:+.1%} ({e270.tally(p)})" for m in sources if (p := {v: control[m][v] for v in variants if v in control[m]}))]
                           for name, variants in groups.items() if any(v in arm for v in variants)])
               + "\n\n" + markdown(["variant", "control", *(label(m) for m in sources)], [
                   [f"`{v}`", f"{arm[v]['shuffled/sw_score'].mean():.3f}", *(f"{q[v].a:.3f} ({q[v].gap:+.1%}, {q[v].call})" if v in q else "n/a" for q in control.values())]
                   for variants in groups.values() for v in variants if v in arm]))
    if second:
        out.append("## 6. Beside P2: B2 with its epoch kept by `sw_score` (E248), no call\n\n"
                   + scores_table(arm, {"Block 1, MCAR 60 and 80nan": SW_VARIANTS}, [("b2_sw", DRAW), ("b2_sw", REFERENCE)]))
        four = each.groupby(["variant", "seed", "fold", "arm"])[[*MEASURES]].mean().reset_index()
        cuts = [*((name, "the draw", summary, variants, "draw") for name, variants in DOWNSTREAM_LEVELS.items()),
                *((f"MCAR 20 and 60nan, {learner}", "the draw", part, fits, "draw") for learner, part in each.groupby("learner")),
                ("MCAR 20 and 60nan", "probabilities averaged over the draws", four, fits, "pooled"),
                *((f"MCAR 20 and 60nan, {learner}", "probabilities averaged over the draws", part, fits, "pooled") for learner, part in each.groupby("learner"))]
        rows = []
        for name, title, frame, variants, a in cuts:
            for measure in MEASURES:
                p = used(frame, measure, variants, a)
                t = e.across(p, HIGHER)
                rows.append([name, title, MEASURES[measure], str(t.tables), f"{t.median:+.4f}", f"{t.p:.3g}", e270.tally(p)])
        out.append("## 7. Downstream, against the mean's fills, no call (p uncorrected)\n\nTraining and test rows filled, mean of the four classifiers unless one is named. "
                   "Probabilities averaged over the draws are multiple imputation.\n\n"
                   + markdown(["variants", "A", "measure", "tables", "median difference", "p", "better / none / worse"], rows))
    return "\n\n".join(out) + "\n"


def selftest() -> None:
    assert (len(BLOCK1), len(X37), len(OTHERS), len(SW_VARIANTS), sum(map(len, DOWNSTREAM_LEVELS.values()))) == (48, 32, 52, 24, 64)
    assert all(set(study.arms) <= set(routes.ARMS) for study in STUDIES.values()) and averaged(STUDIES["e275"].arms) == [REFERENCE, DRAW]
    rng = np.random.default_rng(0)

    def fake(level: Mapping[str, tuple[float, float]]) -> list[tuple[pd.DataFrame, list[str]]]:
        """Items whose sources have these (impute_score, sw_score)."""
        units: list[tuple[pd.DataFrame, list[str]]] = []
        for v in [*BLOCK1, *X37, *OTHERS]:
            for seed in e.SEEDS:
                frame = pd.DataFrame({"variant": v, "seed": seed, "fold": FOLDS})
                for source, (error, distance) in level.items():
                    if source != "b2_sw" or v in SW_VARIANTS:
                        for s in SCORES:
                            frame[f"{source}/{s}"] = (distance if s in e270.DISTANCES else 1 - error if s == HIGHER else error) + 1e-3 * rng.random(5)
                units.append((frame, []))
        return units

    def used_by(draw: float) -> pd.DataFrame:
        return pd.DataFrame([{"variant": v, "seed": s, "fold": k, "arm": a, "prauc": x + 1e-3 * rng.random(), "f1": 0.5 + (x - 0.7) / 2 + 1e-3 * rng.random()}
                             for vs in DOWNSTREAM_LEVELS.values() for v in vs for s in e.SEEDS for k in FOLDS for a, x in (("draw", draw), ("mean", 0.7))])

    def classifiers(summary: pd.DataFrame) -> pd.DataFrame:
        pooled = summary[summary["arm"] == "draw"].assign(arm="pooled", prauc=0.95)
        return pd.concat([pd.concat([summary, pooled]).assign(learner=learner) for learner in ("forest", "logistic")], ignore_index=True)

    none = used_by(0.6).iloc[:0]
    e273, e275 = STUDIES["e273"], STUDIES["e275"]
    near = {"b2": (0.8, 0.5), REFERENCE: (0.7, 0.5), FED: (0.9, 0.3), "shuffled": (1.3, 0.2)}
    arm, dropped, _ = assemble(fake(near))
    text = render(e273, arm, none, none, dropped, [], "h")
    for call in ("P1, OTBench's way against the mean (ours), `impute_score`: OTBench's way behind the mean (ours)**", "P2, OTBench's way against the mean (ours), `sw_score`: OTBench's way ahead of the mean (ours)**",
                 "P3, B2 against OTBench's way, `impute_score`: B2 ahead of OTBench's way**"):
        assert text.count(call) == 2, text[:2500]  # once a set
    assert text.count("**general, ") == 3 and "12 tables, 48 / 0 / 0 of 48" in text and "8 tables, 32 / 0 / 0 of 32" in text and "over 3 = " in text and "over 2 = " not in text
    assert "| all of them | B2 against OTBench's way | `impute_score` | SUPPORTED | 52 / 0 / 0 of 52 |" in text
    turned, _, _ = assemble(fake({**near, FED: (0.6, 0.6)}))
    text = render(e273, turned, none, none, [], [], "h")
    assert "`impute_score`: OTBench's way ahead of" in text and "`sw_score`: OTBench's way behind" in text and "B2 behind OTBench's way**" in text and "| REFUTED | 0 / 0 / 52 of 52 |" in text
    text = render(e273, {**arm, **{v: turned[v] for v in X37}}, none, none, [], [], "h")
    assert "**general, " not in text and text.count("**not general**") == 3  # the two sets call it opposite ways

    level = {"b2": (0.8, 0.5), "b2_sw": (0.8, 0.45), REFERENCE: (0.7, 0.5), DRAW: (0.9, 0.3), "shuffled": (1.3, 0.35)}
    units = fake(level)
    arm, _, _ = assemble(units)
    text = render(e275, arm, summary := used_by(0.6), classifiers(summary), [], [], "h")
    assert "P1, the draw against the mean (ours), `sw_score`: the draw ahead of the mean (ours)** (Holm p over 3" in text and "P2, B2 against the draw, `sw_score`: B2 behind the draw** (Holm p over 2" in text
    assert "P3, the draw against the mean (ours), downstream PR-AUC: the draw behind the mean (ours)** (Holm p over 3" in text and "12 tables, 0 / 0 / 24 of 24" in text and "median difference -0.1" in text
    assert "| MCAR 20 and 60nan, forest | the draw | macro-F1 | 12 | -0.05" in text and "| MCAR 20 and 60nan | probabilities averaged over the draws | PR-AUC | 12 | +0.2" in text
    assert text.count("**general, ") == 2 and "P3 has no second set" in text and "| B2, epoch by `sw_score`, against the draw | `sw_score` | 12 | +4" in text
    turned, _, _ = assemble(fake({**level, DRAW: (0.6, 0.7)}))
    text = render(e275, turned, summary := used_by(0.8), classifiers(summary), [], [], "h")
    assert "the draw behind the mean (ours)** (Holm" in text and "B2 ahead of the draw**" in text and "downstream PR-AUC: the draw ahead of the mean (ours)**" in text and "24 / 0 / 0 of 24" in text
    level[DRAW] = level[REFERENCE]
    text = render(e275, assemble(fake(level))[0], summary := used_by(0.7), classifiers(summary), [], [], "h")
    assert "`sw_score`: no call** (Holm p over 3" in text and "downstream PR-AUC: no call**" in text and "P1: **not general**" in text
    fewer = {v: f for v, f in arm.items() if table_of(v) not in (table_of(BLOCK1[0]), table_of(X37[0]))}
    summary = summary[summary["variant"].map(table_of) != table_of(BLOCK1[0])]
    text = render(e275, fewer, summary, classifiers(summary), [], [], "h")
    assert text.count("NOT EVALUABLE** (") == 5  # a table is missing
    thin = {v: f for v, f in arm.items() if v not in e270.STAGES[1]["MCAR 40nan"][:5]}
    text = render(e275, thin, summary := used_by(0.6), classifiers(summary), [], [], "h")
    assert text.count("NOT EVALUABLE** (") == 2 and "12 tables, 43 / 0 / 0 of 43" in text  # every table, too few variants
    weak: Test = (DRAW, REFERENCE, "sw_score", {f"t{i}_20nan": e.Pair(1.0, 1.0, g, "none", 15, e.SEEDS) for i, g in enumerate((-9, -8, -7, -6, -5, -4, -3, 1, 2, 2.5))})
    assert [called([weak] * n, 10, [10] * n)[1][0] for n in (1, 2)] == ["the draw ahead of the mean (ours)", "no call"]  # p 0.027 alone, 0.055 of two

    units[0] = (units[0][0], [f"{BLOCK1[0]}_s7001: broken"])
    less, dropped, out = assemble(units)
    assert out == {BLOCK1[0]} and len(less) == 131 and BLOCK1[0] not in less
    assert assemble(units[1:])[2] == {BLOCK1[0]}  # a variant short of a seed
    assert f"393 items. FAILED: none.\n- Left out: {BLOCK1[0]}_s7001: broken." in render(e275, less, summary, classifiers(summary), dropped, [], "h")

    assert refusal([], [], []) is None and refusal(["a"], [], ["a"]) is None
    assert "1 items open" in (refusal(["a"], ["b"], ["a"]) or "") and all("FAILED items" in (refusal(f, [], n) or "") for f, n in ((["a"], []), ([], ["a"])))
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for directory in ("home/fills", "old", DOWNSTREAM):
            (root / directory).mkdir(parents=True)
        cells = pd.DataFrame({"fold": 1, "row": range(400), "column": ["x", "c"] * 200, "kind": ["numerical", "categorical"] * 200, "actual": ["0.5", "p"] * 200})
        for k in FOLDS:
            cells.assign(tabpfn=["0.1", "p"] * 200).to_csv(root / "old" / f"t_20nan_s1_fold{k}.csv", index=False)
            cells.assign(**{REFERENCE: ["0.1", "p"] * 200}).to_csv(root / "home" / "fills" / f"t_20nan_s1_fold{k}.csv", index=False)
        assert fill_check(root / "home", root / "old", "t_20nan_s1") == [] and len(fill_check(root / "home", root / "old", "u_20nan_s1")) == 1
        cells.assign(**{REFERENCE: ["0.1", "q", *["0.1", "p"] * 199]}).to_csv(root / "home" / "fills" / "t_20nan_s1_fold2.csv", index=False)
        assert fill_check(root / "home", root / "old", "t_20nan_s1") == []  # 199 of 200 classes, 99.5%
        cells.assign(**{REFERENCE: ["0.2", "p"] * 200}).to_csv(root / "home" / "fills" / "t_20nan_s1_fold2.csv", index=False)
        assert [line.split(":")[0] for line in fill_check(root / "home", root / "old", "t_20nan_s1")] == ["t_20nan_s1_fold2"]
        cells.iloc[2:].assign(**{REFERENCE: ["0.1", "p"] * 199}).to_csv(root / "home" / "fills" / "t_20nan_s1_fold2.csv", index=False)
        assert "not the same cells" in fill_check(root / "home", root / "old", "t_20nan_s1")[0]
        record = pd.DataFrame({"fold": FOLDS, **{f"impute/induced/baseline/{a}/impute_score": 0.5 for a in e275.arms},
                               **{f"impute/induced/baseline/{a}/sw_score": 0.5 for a in e275.arms}})
        record.drop(columns=f"impute/induced/baseline/{DRAW}_3/sw_score").to_csv(root / "home" / "t_20nan_s1.csv", index=False)
        assert not whole(root / "home", "t_20nan_s1", e275.arms)
        record.to_csv(root / "home" / "t_20nan_s1.csv", index=False)
        assert whole(root / "home", "t_20nan_s1", e275.arms) and not whole(root / "home", "t_20nan_s1", e273.arms) and not whole(root / "home", "u_20nan_s1", e275.arms)
        record.iloc[:4].to_csv(root / "home" / "t_20nan_s1.csv", index=False)
        assert not whole(root / "home", "t_20nan_s1", e275.arms)
        assert len(downstream(root, [])[2]) == 192  # no summary yet
        summary = used_by(0.6)
        summary.to_csv(root / DOWNSTREAM / "summary.csv", index=False)
        assert [len(x) for x in downstream(root, [])] == [1920, 0, 0]
        name = f"{BLOCK1[0]}_s7001"
        gone = (summary["variant"] == BLOCK1[0]) & (summary["seed"] == 7001) & (summary["fold"] == 3) & (summary["arm"] == "draw")
        summary[~gone].to_csv(root / DOWNSTREAM / "summary.csv", index=False)
        assert [len(downstream(root, [])[0]), *downstream(root, [])[1:]] == [1910, [], [f"downstream:{name}"]] and downstream(root, [name])[1:] == ([f"downstream:{name}"], [])
        (root / DOWNSTREAM / "progress.log").write_text(f"2026-12-25 03:00:00 -0300 FAILED {name}\n")
        assert downstream(root, [])[1:] == ([f"downstream:{name}"], [])
        summary.assign(prauc=summary["prauc"].mask(gone)).to_csv(root / DOWNSTREAM / "summary.csv", index=False)
        assert downstream(root, [])[1:] == ([f"downstream:{name}"], [])
        (root / DOWNSTREAM / "csv").mkdir()
        fit = pd.DataFrame([{"variant": "v_20nan", "seed": 1, "fold": 1, "learner": "mlp", "train": t, "method": m, "prauc": x, "f1": x}
                            for t in ("filled", "truth") for m, x in (("b2", 0.1), (REFERENCE, 0.5), *zip(three(DRAW), (0.6, 0.7, 0.8)), (f"{DRAW}_pooled", 0.9))])
        fit.assign(prauc=fit["prauc"].where(fit["train"] == "filled", 0.0)).to_csv(root / DOWNSTREAM / "csv" / "v_20nan_s1.csv", index=False)
        assert np.allclose(by_classifier(root, ["v_20nan_s1"]).set_index("arm")["prauc"][["mean", "draw", "pooled"]], [0.5, 0.7, 0.9])
        fit[fit["method"] != f"{DRAW}_pooled"].assign(variant="w_20nan").to_csv(root / DOWNSTREAM / "csv" / "w_20nan_s1.csv", index=False)
        try:
            by_classifier(root, ["v_20nan_s1", "w_20nan_s1"])
        except ValueError as why:
            assert "w_20nan" in str(why) and "v_20nan" not in str(why)
        else:
            raise AssertionError("a unit without the averaged probabilities was read")
    _selftest_files()
    print("selftest ok")


def _selftest_files() -> None:
    """One fabricated item (``e238_panel``) from its files to its row, its problems, and ``main``'s refusals. The arms are classics' fills renamed."""
    here, variant, study = sys.modules[__name__], "cmc_20nan", STUDIES["e275"]
    twins = dict(zip(study.arms, ("knn10", "hgb", "missforest", "ice"), strict=True))
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        prepared = panel._fabricate(root, {1: [variant]})[variant]
        item = panel.Item(variant, 7001, 1)
        run, fills, home, old = finished_runs(root, B2_ARMS[1])[variant, 7001], root / "e238-panel" / "classics" / "fills", root / "home", root / "old"
        for directory in (home / "fills", old):
            directory.mkdir(parents=True)
        raw = pd.read_csv(run / "metrics" / "raw_fold_metrics.csv")
        stem = "impute/induced/baseline"
        record = raw[["fold", *(c for c in map(str, raw.columns) if c.startswith(f"{stem}/mean_mode/"))]].assign(
            seed=7001, **{f"{stem}/{arm}/{s}": raw[f"{stem}/{twin}/impute_score"] for arm, twin in twins.items() for s in CALLED})
        for k in FOLDS:
            table = pd.read_csv(fills / f"{item.name}_fold{k}.csv", dtype=str, keep_default_na=False)
            keys = table[["fold", "row", "column", "kind", "actual"]]
            keys.assign(**{arm: table[twin] for arm, twin in twins.items()}).to_csv(home / "fills" / f"{item.name}_fold{k}.csv", index=False)
            keys.assign(tabpfn=table[twins[REFERENCE]]).to_csv(old / f"{item.name}_fold{k}.csv", index=False)

        def problems(changed: pd.DataFrame, by_sw: Path | None = run) -> tuple[pd.DataFrame, list[str]]:
            changed.to_csv(home / f"{item.name}.csv", index=False)
            with mock.patch.object(panel, "load", lambda _: prepared):
                return unit(Task(item, run, old, home, study.arms, by_sw))

        row, none = problems(record)
        assert none == [] and np.allclose(row["b2/impute_score"], raw["impute/induced/impute_score"]) and {"b2_sw/sw_score", "shuffled/sw_score"} <= set(row)
        assert np.allclose(row[f"{DRAW}/impute_score"], np.mean([raw[f"{stem}/{twins[a]}/impute_score"] for a in three(DRAW)], axis=0))
        key = f"{stem}/mean_mode/impute_score"
        assert any("mean/mode" in p for p in problems(record.assign(**{key: record[key] * (1 + 1e-5)}))[1])  # named, though a second run of B2 is there
        assert any("without sw_score" in p for p in problems(record.assign(**{f"{stem}/{DRAW}_2/sw_score": record[f"{stem}/{DRAW}_2/sw_score"].where(record["fold"] != 3)}))[1])
        moved = pd.read_csv(old / f"{item.name}_fold2.csv", dtype=str, keep_default_na=False)
        moved.assign(tabpfn=moved["tabpfn"].where(moved["kind"] != "numerical", "9.0")).to_csv(old / f"{item.name}_fold2.csv", index=False)
        assert any("fold2" in p for p in problems(record)[1])
    said, done = io.StringIO(), SimpleNamespace(stdout="")
    with (mock.patch.object(here, "tasks_of", lambda *_: ([], ["a_s1"], ["b_s1"])), mock.patch.object(subprocess, "run", lambda *_, **__: done),
          contextlib.redirect_stdout(said), contextlib.redirect_stderr(io.StringIO())):
        assert main(["read", "e273"]) == 3 and main(["read", "e275", "a_s1"]) == 3 and said.getvalue() == ""
        done.stdout = "?? scripts/x.py"
        try:
            main(["read", "e273"])
        except SystemExit as stop:
            assert "uncommitted" in str(stop)
        else:
            raise AssertionError("read with uncommitted code")


def main(argv: Sequence[str]) -> int:
    if list(argv) == ["selftest"]:
        selftest()
        return 0
    if len(argv) < 2 or argv[0] not in ("coverage", "read") or argv[1] not in STUDIES or (argv[0] == "coverage" and len(argv) > 2):
        sys.exit(__doc__)
    study = STUDIES[argv[1]]
    if argv[0] == "read" and subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src", "docs/tickets"], capture_output=True, text=True, check=True, cwd=REPO).stdout:
        sys.exit("NOT READ: scripts, src or the tickets hold uncommitted changes")
    tasks, failed, still = tasks_of(study, DEFAULT_ROOT)
    summary = pd.DataFrame()
    if study is STUDIES["e275"]:
        summary, lost, waiting = downstream(DEFAULT_ROOT, failed)
        failed, still = [*failed, *lost], [*still, *waiting]
    if argv[0] == "coverage":
        print(f"{argv[1]}: {len(tasks)} items whole, {len(summary) // 10} downstream units whole, {len(failed)} FAILED {failed[:4]}, {len(still)} open {still[:4]}")
        return 0
    if why := refusal(failed, still, argv[2:]):
        print(why, file=sys.stderr)
        return 3
    with ProcessPoolExecutor(int(os.environ.get("E273_PROCESSES", "16"))) as pool:
        arm, dropped, out = assemble(list(pool.map(unit, tasks)))
    each = pd.DataFrame()
    if study is STUDIES["e275"]:
        summary = summary[~summary["variant"].isin(out)]
        each = by_classifier(DEFAULT_ROOT, sorted(set(summary["variant"] + "_s" + summary["seed"].astype(str))))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
    print(render(study, arm, summary, each, dropped, failed, f"Reader at `{commit}`, seeds 7001–7003."), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

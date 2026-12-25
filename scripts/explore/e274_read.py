"""E274's single read (ticket imputation-protocol/140): B2 with 4 encoder layers against B2, on tables it was not picked on.

    uv run --python 3.11 python -B scripts/explore/e274_read.py coverage | read [<FAILED item>...] | selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set and everything committed. Prints Markdown. ``E274_PROCESSES``
(default 4), one BLAS thread each. Exit 3, with no score printed, while the reference or a 4-layer run is open, or a run is FAILED and
not named on the command line (naming it says its failure was explained). Exit 1, with no score, when the reference does not give the
recorded scores. A run whose ``hyperparameters.json`` is not its arm's is open. A variant with a failed check or a missing seed leaves the read.

Two sets, never pooled in a test: X37's eight tables at MCAR 20 to 80nan (B2 is ``e262-b2``) and Block 1's twelve at 60 and 80nan
(``e237-b1-b2``). ``impute_score``, MAE and macro-F1 come from the runs' records. ``dist_score`` and ``sw_score`` come, for both arms,
from ``e238_panel.item_unit`` on the ledgers, because B2's runs are older than the code that logs them; the 4-layer runs log both, and
their logged values must agree. The seconds are the decoder's training loop (``e254_read.loop_seconds``), not ``total_seconds``, which
also holds the live baselines' fits.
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
from collections.abc import Iterable, Mapping, Sequence  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from unittest import mock  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.experiments.report_common import holm, table_of  # noqa: E402
from scripts.explore import e236_read as e, e238_panel as panel, e262_read as x37  # noqa: E402
from scripts.explore.e238_read import B2_ARMS  # noqa: E402
from scripts.explore.e254_read import Source, _run_fault, b2_configuration, loop_seconds  # noqa: E402
from scripts.explore.e270_read import assemble, pairs, tally  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown  # noqa: E402

LAYERS4, REF = "e274-layers4", "e274-ref"
CHANGE = {"LAYERS": 4}
SETS: dict[str, tuple[str, list[str]]] = {  # B2's runs, variants
    "X37": (x37.B2, x37.MCAR), "Block 1": (B2_ARMS[1], [f"{t}_{level}" for t in e.PRIMARY for level in ("60nan", "80nan")])}
REFERENCE = panel.Item("diabetes_60nan", 7001, 1)  # one of Block 1's, so its record is in e237-b1-b2
STEM = "impute/induced"
RECORDED, DISTANCES = ("impute_score", "mae_num_z", "macro_f1_cat"), ("sw_score", "dist_score")
RUN = {"b2": "B2's run", "l4": "the 4-layer run"}
WORSE = 3  # of the 56 variants
Seconds = Mapping[str, tuple[float, float]]  # variant -> B2's and the 4-layer runs' median fold


@dataclass(frozen=True)
class Task:
    item: panel.Item
    runs: Mapping[str, Path]  # arm -> run


def tasks_of(root: Path) -> tuple[list[Task], list[str], list[str]]:
    """The whole items, those FAILED and those still open, the reference among them. Raises when a B2 run cannot be read."""
    new, last = finished_runs(root, LAYERS4), e.last_status(root, LAYERS4)
    tasks: list[Task] = []
    failed: list[str] = []
    why = _run_fault(finished_runs(root, REF).get((REFERENCE.variant, REFERENCE.seed)), REFERENCE, e.last_status(root, REF).get(REFERENCE.name),
                     Source({REFERENCE.variant: REF}), root)
    still = [f"{REF} {REFERENCE.name} ({why})"] if why else []
    for home, variants in SETS.values():
        old, words = finished_runs(root, home), e.last_status(root, home)
        for item in (panel.Item(v, s, 1) for v in variants for s in e.SEEDS):
            key = (item.variant, item.seed)
            if why := _run_fault(old.get(key), item, words.get(item.name), Source({item.variant: home}), root):
                raise ValueError(f"B2's {item.name} in {home}: {why}")
            if why := _run_fault(new.get(key), item, last.get(item.name), Source({item.variant: LAYERS4}, CHANGE), root):
                (failed if why.endswith("FAILED") else still).append(item.name if why.endswith("FAILED") else f"{item.name} ({why})")
            else:
                tasks.append(Task(item, {"b2": old[key], "l4": new[key]}))
    return tasks, failed, still


def record(run: Path) -> pd.DataFrame:
    return pd.read_csv(run / "metrics" / "raw_fold_metrics.csv").set_index("fold").sort_index()


def off(a: pd.DataFrame, b: pd.DataFrame, columns: Iterable[str]) -> list[str]:
    """The columns missing from either side, or apart on a fold by more than 1e-6 relative."""
    return [c for c in columns if not (c in a and c in b and a.index.equals(b.index) and np.allclose(a[c], b[c], rtol=1e-6, atol=0.0, equal_nan=True))]


def reference_off(root: Path) -> list[str]:
    """B2's own scores that the cluster's repeat does not give."""
    key = (REFERENCE.variant, REFERENCE.seed)
    old, new = record(finished_runs(root, B2_ARMS[1])[key]), record(finished_runs(root, REF)[key])
    return off(old, new, [c for c in map(str, old) if c.startswith("impute/") and "/baseline/" not in c])


def unit(task: Task) -> tuple[pd.DataFrame, list[str]]:
    """One (variant, seed): a row a fold with ``<arm>/<score>``. Any problem leaves the whole variant out of the read."""
    item = task.item
    raw = {arm: record(run) for arm, run in task.runs.items()}
    naive = [c for c in (f"{STEM}/baseline/mean_mode/{score}" for score in e.MEAN_MODE) if c in raw["b2"]]
    problems = [f"{item.name}: {c.removeprefix(STEM + '/baseline/')} is not B2's run's" for c in off(raw["b2"], raw["l4"], naive)]
    out = pd.DataFrame({"variant": item.variant, "seed": item.seed, "fold": raw["b2"].index}).set_index("fold", drop=False)
    prepared = panel.load(item.variant)
    for arm, run in task.runs.items():
        for score in RECORDED:
            out[f"{arm}/{score}"] = raw[arm].get(f"{STEM}/{score}", np.nan)
        scored = panel.item_unit(panel.Task(item, run, {}, prepared))
        problems += [f"{RUN[arm]}: {why}" for why in scored.problems]
        ours = pd.DataFrame([{"fold": r.fold, "impute_score": r.rescored, "sw_score": r.sw_score, "dist_score": r.dist_score}
                             for r in scored.rows if r.method == "b2"], columns=["fold", "impute_score", *DISTANCES]).set_index("fold")
        for score in DISTANCES:
            out[f"{arm}/{score}"] = ours[score]
        ours = ours.add_prefix(f"{STEM}/")
        logged = ("impute_score", *DISTANCES) if arm == "l4" else ("impute_score",)
        problems += [f"{item.name}: {RUN[arm]} did not log the {c.removeprefix(STEM + '/')} its ledgers give"
                     for c in off(raw[arm], ours, [f"{STEM}/{score}" for score in logged])]
        problems += [f"{item.name}: {RUN[arm]} has a fold without {score}" for score in ("impute_score", *DISTANCES)
                     if not np.isfinite(out[f"{arm}/{score}"]).all()]
    problems += [f"{item.name}: a fold without {score}" for score in RECORDED if 0 < out[[f"b2/{score}", f"l4/{score}"]].isna().to_numpy().sum() < 2 * len(out)]
    for k in raw["b2"].index:
        cells = {arm: panel.read_ledger(run, k, "induced") for arm, run in task.runs.items()}
        if why := panel.aligned(cells["b2"], cells["l4"], "imputed")[1]:
            problems.append(f"{item.name} fold {k}: not B2's cells, {why}")
    return out.reset_index(drop=True), problems


def seconds_of(root: Path) -> dict[str, tuple[float, float]]:
    """Per variant, the median fold's training loop in each arm, where every log closes its five loops."""
    found = {}
    for home, variants in SETS.values():
        for variant in variants:
            loops = [[loop_seconds(root, experiment, f"{variant}_s{s}")[1] for s in e.SEEDS] for experiment in (home, LAYERS4)]
            if all(len(one) == len(panel.FOLDS) for arm in loops for one in arm):
                found[variant] = (float(np.median(loops[0])), float(np.median(loops[1])))
    return found


def verdict(sw: Sequence[str], whole: bool, worse: int, unread: int) -> str:
    """The ticket's rule on the sets' ``sw_score`` calls. An unread variant may be a worse one, so it counts against the 3."""
    if any(word == "4 layers behind B2" for word in sw):
        return "REFUTED"
    if not whole:
        return "OPEN (a table is missing)"
    return "CONFIRMED" if all(word == "4 layers ahead of B2" for word in sw) and worse + unread <= WORSE else "OPEN"


def render(arm: e.Arm, dropped: Sequence[str], failed: Sequence[str], seconds: Seconds, head: str) -> str:
    every = [v for _, variants in SETS.values() for v in variants]
    out = [f"# E274: B2 with 4 encoder layers against B2 (ticket 140)\n\n{head}",
           "Gap = (4 layers − B2) / B2 in paired fold means, negative is 4 layers ahead (macro-F1: positive). Better / none / worse is for 4 layers, per variant, "
           "by the Nadeau–Bengio 95% interval at 1/4. Wilcoxon over tables, each the mean gap of its variants. `LAYERS=4` was picked in E254, on other tables; "
           "B2's scores on these variants were read before (E237, E262).",
           f"## 1. Coverage\n\n- Variants read: {len(arm)} of {len(every)}. FAILED runs: {', '.join(failed) or 'none'}.\n- Left out: {'; '.join(dropped) or 'none'}.\n"
           f"- `{REF}`, B2 repeated on `{REFERENCE.name}`, gives the recorded scores."]
    lines, sw, whole = [], [], True
    for name, (_, variants) in SETS.items():
        found = {score: pairs(arm, "l4", "b2", score, variants) for score in DISTANCES}
        tests = {score: e.across(p, score) for score, p in found.items()}
        adjusted = holm({score: t.p if np.isfinite(t.p) else 1.0 for score, t in tests.items()})
        tables = len({table_of(v) for v in variants})
        whole = whole and tests["sw_score"].tables == tables
        for score, t in tests.items():
            word = e.opponent_call(adjusted[score], t.a_ahead, "B2", "4 layers")
            if score == "sw_score":
                sw.append(word)
            lines.append(f"- {name}, `{score}`: **{word}** (Holm p over two = {adjusted[score]:.3g}, median gap {t.median:+.1%}, "
                         f"{t.tables} of {tables} tables, {tally(found[score])} of {len(found[score])})")
    score_pairs = pairs(arm, "l4", "b2", "impute_score", every)
    worse, unread = e.counts(score_pairs)[2], len(every) - len(score_pairs)
    out.append(f"## 2. Call: {verdict(sw, whole, worse, unread)}\n\n" + "\n".join(lines) + f"\n- `impute_score` worse on {worse} of {len(every)} variants, {unread} not read (at most {WORSE}).\n\n"
               "Confirmed: `sw_score` favours 4 layers on both sets (Holm p < 0.05) and `impute_score` is worse on at most 3 of the 56 variants. Refuted: `sw_score` favours B2 on either set. "
               "Otherwise open, also when a table is missing. A change of B2's configuration would still need its own decision and an ADR.")
    groups = {name: variants for name, (_, variants) in SETS.items()}
    groups |= {f"{name}, {level}": [v for v in variants if e.level_of(v) == level] for name, variants in list(groups.items()) for level in dict.fromkeys(map(e.level_of, variants))}
    table = []
    for name, variants in groups.items():
        for score in (*DISTANCES, *RECORDED):
            if p := pairs(arm, "l4", "b2", score, variants):
                t = e.across(p, score)
                table.append([name, f"`{score}`", str(t.tables), f"{t.median:+.1%}", f"{t.p:.3g}", tally(p)])
    out.append("## 3. Every score, no call (p uncorrected)\n\n" + markdown(["variants", "score", "tables", "median gap", "p", "better / none / worse"], table))
    ratios = {name: [seconds[v][1] / seconds[v][0] for v in variants if v in seconds and v in arm] for name, (_, variants) in SETS.items()}
    out.append("## 4. Training time, indicative\n\nThe decoder's training loop, median fold over the three seeds, from the logs' progress bars in whole seconds. **The machines differ:** the 4-layer runs were sent "
               "to the SLURM cluster, B2's on X37 ran on three of its nodes, B2's on Block 1 on medusa1, and jobs shared their GPU. So a ratio also holds the machine and its load.\n\n"
               + markdown(["set", "variants timed", "median ratio, 4 layers / B2"], [[name, str(len(r)), f"×{np.median(r):.2f}" if r else "n/a"] for name, r in ratios.items()]))
    distance = pairs(arm, "l4", "b2", "sw_score", every)
    out.append("## 5. Per variant\n\n" + markdown(
        ["variant", "`impute_score`, B2", "4 layers", "gap", "`sw_score`, B2", "4 layers", "gap", "seconds a fold, B2", "4 layers"],
        [[f"`{v}`", *(cell for p in (score_pairs[v], distance[v]) for cell in (f"{p.b:.3f}", f"{p.a:.3f}", f"{p.gap:+.1%}, {p.call}")),
          *([f"{x:.0f}" for x in seconds[v]] if v in seconds else ["n/a"] * 2)]
         for v in every if v in arm]))
    return "\n\n".join(out) + "\n"


def read(root: Path, named: Sequence[str], processes: int, head: str) -> tuple[str, int]:
    """The page and 0, or why there is none and the exit code."""
    tasks, failed, still = tasks_of(root)
    if still:
        return f"NOT READ: {len(still)} runs open, e.g. {still[:4]}", 3
    if set(failed) != set(named):
        return f"NOT READ: FAILED runs {sorted(failed)}; explain them, then name them on the command line", 3
    if wrong := reference_off(root):
        return f"NOT READ: {REF} does not give B2's recorded {wrong}", 1
    if not tasks:
        return "NOT READ: no run to read", 1
    with ProcessPoolExecutor(processes) as pool:
        units = list(pool.map(unit, tasks))
    return render(*assemble(units), failed, seconds_of(root), f"{head}{len(tasks)} pairs of runs, seeds 7001 to 7003."), 0


def _fake_units(l4: Mapping[str, float], worse: int = 0) -> list[tuple[pd.DataFrame, list[str]]]:
    """B2 at 0.8 everywhere, 4 layers at ``l4[<set>]`` on the distances and 1% better on the cells, but on ``worse`` variants."""
    rng, left = np.random.default_rng(0), worse
    units: list[tuple[pd.DataFrame, list[str]]] = []
    for name, (_, variants) in SETS.items():
        for variant in variants:
            level = {"b2": dict.fromkeys((*RECORDED, *DISTANCES), 0.8), "l4": {**dict.fromkeys(RECORDED, 0.9 if left > 0 else 0.79), **dict.fromkeys(DISTANCES, l4[name])}}
            left -= 1
            units += [(pd.DataFrame({"variant": variant, "seed": seed, "fold": panel.FOLDS, **{
                f"{arm}/{score}": x + 1e-3 * rng.random(5) for arm, scores in level.items() for score, x in scores.items()}}), []) for seed in e.SEEDS]
    return units


def _selftest_calls() -> None:
    assert {name: (len(v), len({table_of(x) for x in v})) for name, (_, v) in SETS.items()} == {"X37": (32, 8), "Block 1": (24, 12)}
    assert REFERENCE.variant in SETS["Block 1"][1] and b2_configuration()["LAYERS"] == 2

    def page(x37_level: float, block1: float, worse: int = 0, cut: slice = slice(None)) -> str:
        text = render(*assemble(_fake_units({"X37": x37_level, "Block 1": block1}, worse)[cut]), [], {"satimage_20nan": (10.0, 15.0)}, "h")
        assert "—" not in text
        return text

    for x, b, worse, call in ((0.7, 0.7, 3, "CONFIRMED"), (0.7, 0.7, 4, "OPEN"), (0.7, 0.9, 0, "REFUTED"), (0.9, 0.7, 0, "REFUTED"), (0.9, 0.9, 0, "REFUTED")):
        text = page(x, b, worse)
        assert f"## 2. Call: {call}\n" in text and f"worse on {worse} of 56 variants, 0 not read" in text, text[:2500]
        for name, level, n, tables in (("X37", x, 32, 8), ("Block 1", b, 24, 12)):
            for score in DISTANCES:
                side = f"ahead of B2** (Holm p over two = {2 * 2 / 2**tables:.3g}, median gap -12" if level < 0.8 else f"behind B2** (Holm p over two = {2 * 2 / 2**tables:.3g}, median gap +12"
                assert f"- {name}, `{score}`: **4 layers {side}" in text and f"{tables} of {tables} tables, " + (f"{n} / 0 / 0" if level < 0.8 else f"0 / 0 / {n}") in text, text[:2500]
    assert "| X37 | 1 | ×1.50 |" in text and "| Block 1 | 0 | n/a |" in text
    noise = [(f.assign(**{"l4/sw_score": f["b2/sw_score"] * (0.9 if table_of(str(f["variant"].iloc[0])) in ("satimage", "bank-churn", "good-customer", "hazelnut") else 1.1)}), p)
             if str(f["variant"].iloc[0]) in x37.MCAR else (f, p) for f, p in _fake_units({"X37": 0.7, "Block 1": 0.7})]
    text = render(*assemble(noise), [], {}, "h")
    assert "- X37, `sw_score`: **no call**" in text and "## 2. Call: OPEN\n" in text  # one set alone does not confirm
    # The last variant lacks a seed: it is not read, and it counts against the three.
    assert "Left out: splice_80nan: a seed is missing" in (text := page(0.7, 0.7, 2, slice(-1))) and "worse on 2 of 56 variants, 1 not read" in text and "Call: CONFIRMED" in text
    assert "Call: OPEN" in page(0.7, 0.7, 3, slice(-1))
    assert "Call: OPEN (a table is missing)" in page(0.7, 0.7, 0, slice(-6))  # splice is gone
    assert "Call: REFUTED" in page(0.9, 0.7, 0, slice(-6)), "a missing table does not hide a refutation"


def _selftest_files(root: Path) -> None:
    """The refusals and the checks on two fabricated tables, from the files to the page."""
    prepared = panel._fabricate(root, {1: ["wdbc_20nan", "cmc_20nan"]})
    home, item = B2_ARMS[1], panel.Item("wdbc_20nan", 7001, 1)
    small = {"X37": (home, ["wdbc_20nan"]), "Block 1": (home, ["cmc_20nan"])}

    def run_of(experiment: str, name: panel.Item) -> Path:
        return finished_runs(root, experiment)[name.variant, name.seed]

    def raw_of(run: Path) -> Path:
        return run / "metrics" / "raw_fold_metrics.csv"

    with mock.patch.dict(SETS, small, clear=True), mock.patch.object(sys.modules[__name__], "REFERENCE", item), mock.patch.object(panel, "load", prepared.__getitem__):
        for experiment, changes in ((LAYERS4, CHANGE), (REF, {}), (home, {})):
            if experiment != home:
                shutil.copytree(root / home, root / experiment)
            for run in finished_runs(root, experiment).values():
                (run / "hyperparameters.json").write_text(json.dumps({**b2_configuration(), **changes}))
        for (variant, seed), run in finished_runs(root, LAYERS4).items():
            rows = [r for r in panel.item_unit(panel.Task(panel.Item(variant, seed, 1), run, {})).rows if r.method == "b2"]
            pd.read_csv(raw_of(run)).assign(**{f"{STEM}/{s}": [getattr(r, s) for r in rows] for s in DISTANCES}).to_csv(raw_of(run), index=False)

        def expect(code: int, words: str, named: Sequence[str] = ()) -> None:
            text, got = read(root, named, 2, "")
            assert got == code and words in text, (got, text[:1500])
            assert code == 0 or "gap" not in text, text

        expect(0, "Variants read: 2 of 2. FAILED runs: none.\n- Left out: none.")
        run, first = run_of(LAYERS4, item), raw_of(run_of(LAYERS4, item))
        kept = first.read_text()
        for score in ("sw_score", "dist_score"):  # a logged value off by 1e-5 is a problem, by 1e-7 it is not
            for by, words in ((1e-5, f"Left out: wdbc_20nan_s7001: the 4-layer run did not log the {score} its ledgers give."), (1e-7, "Left out: none.")):
                frame = pd.read_csv(first)
                frame[f"{STEM}/{score}"] *= 1 + by
                frame.to_csv(first, index=False)
                expect(0, words)
                first.write_text(kept)
        pd.read_csv(first).drop(columns=f"{STEM}/sw_score").to_csv(first, index=False)
        expect(0, "Left out: wdbc_20nan_s7001: the 4-layer run did not log the sw_score its ledgers give.")
        first.write_text(kept)
        panel._edit_csv(first, 2, f"{STEM}/baseline/mean_mode/mae_num_z", 1e-3)
        expect(0, "Left out: wdbc_20nan_s7001: mean_mode/mae_num_z is not B2's run's.")
        first.write_text(kept)
        repeat = raw_of(run_of(REF, item))
        panel._edit_csv(repeat, 3, f"{STEM}/impute_score", 1e-3)
        expect(1, "e274-ref does not give B2's recorded ['impute/induced/impute_score']")
        shutil.copy(raw_of(run_of(home, item)), repeat)
        (run / "hyperparameters.json").write_text(json.dumps(b2_configuration()))
        expect(3, "wdbc_20nan_s7001 (configuration not its arm's in LAYERS)")
        (run / "hyperparameters.json").write_text(json.dumps({**b2_configuration(), **CHANGE}))
        log = root / LAYERS4 / "progress.log"
        log.write_text("2026-12-25 03:00:00 -0300 start wdbc_20nan_s7001 (slurm 1 medusa5)\n")
        expect(3, "1 runs open, e.g. ['wdbc_20nan_s7001 (a complete run, but last status start)']")
        shutil.rmtree(root / LAYERS4 / "wdbc_20nan_s7001")
        expect(3, "wdbc_20nan_s7001 (missing)")
        log.write_text("2026-12-25 03:00:00 -0300 FAILED wdbc_20nan_s7001\n")
        expect(3, "FAILED runs ['wdbc_20nan_s7001']")
        expect(3, "FAILED runs ['wdbc_20nan_s7001']", ["cmc_20nan_s7001"])
        expect(0, "Variants read: 1 of 2. FAILED runs: wdbc_20nan_s7001.\n- Left out: wdbc_20nan: a seed is missing.", ["wdbc_20nan_s7001"])
        shutil.rmtree(root / REF)
        expect(3, "e274-ref wdbc_20nan_s7001 (missing)", ["wdbc_20nan_s7001"])
        shutil.rmtree(run_of(home, item))
        try:
            tasks_of(root)
            raise AssertionError("a B2 run was missing")
        except ValueError as stop:
            assert "B2's wdbc_20nan_s7001" in str(stop)


def selftest() -> None:
    _selftest_calls()
    with tempfile.TemporaryDirectory() as directory:
        _selftest_files(Path(directory))
    print("selftest ok")


def main(argv: Sequence[str]) -> int:
    if list(argv) == ["selftest"]:
        selftest()
        return 0
    if list(argv) == ["coverage"]:
        tasks, failed, still = tasks_of(DEFAULT_ROOT)
        print(f"{len(tasks)} whole, {len(failed)} FAILED {failed}, {len(still)} open, e.g. {still[:4]}")
        return 3 if still else 0
    if not argv or argv[0] != "read":
        sys.exit(__doc__)
    if subprocess.run(["git", "status", "--porcelain", "--", "scripts", "src", "docs/tickets", "configs/b2.json"], capture_output=True, text=True, check=True, cwd=REPO).stdout:
        sys.exit("NOT READ: scripts, src, the tickets or configs/b2.json hold uncommitted changes")
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True, cwd=REPO).stdout.strip()
    text, code = read(DEFAULT_ROOT, argv[1:], int(os.environ.get("E274_PROCESSES", "4")), f"Reader at `{commit}`, ")
    print(text, end="" if code == 0 else "\n", file=sys.stderr if code else sys.stdout)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

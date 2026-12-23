"""E241's read (ticket imputation-protocol/122): B2 at H against the simple baselines tuned on validation, Blocks 1 and 3.

    uv run --python 3.11 python -B scripts/explore/e241_read.py            # the registered read
    uv run --python 3.11 python -B scripts/explore/e241_read.py --selftest

Prints Markdown. While an item is still waiting or running it prints the coverage only, no score, and exits 3. Once all have
ended, a variant with a file missing, failed, incomplete, without the fold-preprocessing flag or off the runs' folds
(mean/mode, rtol 1e-6) is absent: named, and neither a win nor a loss. Block 1 is read with at least 44 of its 48 variants,
Block 3 with all 8.

Two tuned bars, each the best on the run's CV mean of mean/mode and its three tuned families: ``oracle`` (settings chosen on
the gaps' truth), which carries the calls, and ``masked`` (settings chosen on masked observed cells, deployable, the fair
comparison with H), read beside with the same thresholds. Rules: ticket 122, amended before the read.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from collections.abc import Callable, Collection, Mapping
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.experiments.new_tables_report import outcome  # noqa: E402
from scripts.experiments.report_common import table_of, verdict  # noqa: E402
from scripts.explore.e236_read import (  # noqa: E402
    BLOCKS, SEEDS, Arm, Pair, _fake_run, across, grid, last_status, level_of, load_arm, read_offline, tabpfn_mismatches, tally_call,
)
from scripts.explore.report import DEFAULT_ROOT, nadeau_bengio_interval  # noqa: E402

RUNS = {1: "e237-b1-b2", 3: "e237-b3-b2"}
OFFLINE = "e241-tuned"
STEM = "impute/induced/baseline"
FLAG = "impute/masked/baseline/tuned_bar/fold_preprocessing_fold"
FAMILIES = ("knn", "hgb", "lgbm")
TUNED = {"oracle": ("mean_mode", *(f"{f}_tuned" for f in FAMILIES)), "masked": ("mean_mode", *(f"{f}_tuned_masked" for f in FAMILIES))}
TITLE = {"oracle": "tuned bar (oracle, carries the call)", "masked": "tuned bar (masked, the fair comparison with H)"}
MINIMUM = {1: 44, 3: 8}  # variants a block needs to be read
RULES: dict[str, Callable[[pd.DataFrame], str]] = {}
Calls = dict[str, str]  # variant -> better / none / worse for B2


def _nadeau_bengio(ratio: float) -> Callable[[pd.DataFrame], str]:
    def call(folds: pd.DataFrame) -> str:
        _, low, high = nadeau_bengio_interval(folds["diff"], ratio)
        return "better" if high < 0 else "worse" if low > 0 else "none"
    return call


def _old_t(folds: pd.DataFrame) -> str:
    return verdict([part["diff"].to_numpy(dtype=float) for _, part in folds.groupby("seed")]).call


RULES.update({"NB 1/4": _nadeau_bengio(0.25), "NB 2/7": _nadeau_bengio(2 / 7), "old t": _old_t})
PRIMARY_RULE = "NB 1/4"


def problems(variants: list[str], b2: Arm, csvs: Mapping[str, pd.DataFrame], status: Mapping[str, str]) -> dict[str, str]:
    """Variant -> why it cannot be read; empty when every registered check passes. No score is in any message."""
    found: dict[str, list[str]] = {variant: [] for variant in variants}
    expected = [(seed, fold) for seed in SEEDS for fold in range(1, 6)]
    for variant in variants:
        run = b2.get(variant)
        if run is None or sorted(zip(run["seed"], run["fold"])) != expected or not np.isfinite(run["model/impute_score"]).all():
            found[variant].append("B2's runs are not 3 seeds by 5 finite folds")
        elif (run["population"] != "induced").any():
            found[variant].append("B2's runs have no induced cells")
        found[variant] += [f"s{s} last status {status.get(f'{variant}_s{s}', 'none')}" for s in SEEDS if status.get(f"{variant}_s{s}") != "done"]
        frame = csvs.get(variant)
        if frame is None or sorted(zip(frame["seed"], frame["fold"])) != expected:
            found[variant].append("tuned files are not 3 seeds by 5 folds")
            continue
        columns = [f"{STEM}/{name}/impute_score" for name in sorted({*TUNED["masked"], *TUNED["oracle"], "tuned_bar"})]
        if any(c not in frame.columns for c in columns) or not np.isfinite(frame[columns].to_numpy(dtype=float)).all():
            found[variant].append("a tuned score is missing or not finite")
        elif not np.allclose(tuned_bar(frame, "oracle")["bar"], frame.sort_values(["seed", "fold"])[f"{STEM}/tuned_bar/impute_score"], rtol=1e-12):
            found[variant].append("the runner's tuned_bar is not the best tuned member here")
        if FLAG not in frame.columns or (frame[FLAG] != 1).any():
            found[variant].append("not fold_preprocessing_fold")
    mismatches = tabpfn_mismatches({"B2": {v: f for v, f in b2.items() if v in variants}}, {v: f for v, f in csvs.items() if v in variants})
    for variant, why in mismatches.items():
        found[variant].append(f"mean/mode, {why.replace('TabPFN CSV', 'tuned file')}")
    return {variant: ", ".join(why) for variant, why in found.items() if why}


def tuned_bar(frame: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Per (seed, fold), the score of the member with the best CV mean on that seed (ties by name, as the runner)."""
    parts = []
    for seed, run in frame.sort_values(["seed", "fold"]).groupby("seed"):
        means = {name: float(run[f"{STEM}/{name}/impute_score"].mean()) for name in TUNED[mode]}
        winner = min(means, key=lambda name: (means[name], name))
        parts.append(pd.DataFrame({"seed": seed, "fold": run["fold"], "bar": run[f"{STEM}/{winner}/impute_score"], "winner": winner}))
    return pd.concat(parts, ignore_index=True)


def folds_against(b2: pd.DataFrame, opponent: pd.DataFrame) -> pd.DataFrame:
    """One row per (seed, fold): B2, the opponent (column ``bar``) and B2 minus it."""
    own = b2[["seed", "fold", "model/impute_score"]].rename(columns={"model/impute_score": "b2"})
    paired = own.merge(opponent[["seed", "fold", "bar"]], on=["seed", "fold"], validate="one_to_one")
    assert len(paired) == len(own) == len(opponent)
    return paired.assign(diff=paired["b2"] - paired["bar"])


def block_call(block: int, wins: int, losses: int, n: int) -> str:
    """Section S3's thresholds. Block 1, fixed counts out of 48 whatever the coverage: twice E200's. Block 3: the tally rule."""
    if block == 3:
        return tally_call(wins, losses, n)
    if losses >= 16 or wins <= 12:
        return "refuted"
    return "supported" if wins >= 26 and losses <= 6 else "mixed"


def _tally(calls: Mapping[str, str], names: tuple[str, str, str], only: Collection[str] | None = None) -> str:
    listed = [call for variant, call in calls.items() if only is None or variant in only]
    return " / ".join(str(listed.count(name)) for name in names)


def render(block: int, variants: list[str], b2: Arm, csvs: Mapping[str, pd.DataFrame]) -> list[str]:
    opponents = {"bar": {v: b2[v].rename(columns={"bar/impute_score": "bar"}) for v in variants}}
    opponents |= {mode: {v: tuned_bar(csvs[v], mode) for v in variants} for mode in TUNED}
    folds = {name: {v: folds_against(b2[v], frames[v]) for v in variants} for name, frames in opponents.items()}
    calls: dict[tuple[str, str], Calls] = {
        (name, rule): {v: judge(folds[name][v]) for v in variants} for name in folds for rule, judge in RULES.items()}
    double: dict[tuple[str, str], Calls] = {
        (mode, rule): {v: outcome(calls["bar", rule][v], calls[mode, rule][v]) for v in variants} for mode in TUNED for rule in RULES}
    gaps = {name: {v: float(f["b2"].mean() / f["bar"].mean() - 1) for v, f in by.items()} for name, by in folds.items()}
    n, wnl, bnw = len(variants), ("win", "neither", "loss"), ("better", "none", "worse")

    out = [f"## Block {block}: {n} variants", "", f"### {block}.1 Double requirement: win / neither / loss", "",
           "Win: B2 better than the untuned bar and the tuned bar; loss: worse than either.", "",
           "| tuned bar | " + " | ".join(RULES) + " |", "|---|" + "---|" * len(RULES)]
    out += [f"| {TITLE[mode]} | " + " | ".join(_tally(double[mode, rule], wnl) for rule in RULES) + " |" for mode in TUNED]
    said = {}
    for mode in TUNED:
        listed = list(double[mode, PRIMARY_RULE].values())
        said[mode] = f"{block_call(block, listed.count('win'), listed.count('loss'), n).upper()}, win / neither / loss {_tally(double[mode, PRIMARY_RULE], wnl)} of {n}"
    thresholds = ("supported: at least 26 wins and at most 6 losses; refuted: at least 16 losses or at most 12 wins; mixed otherwise" if block == 1
                  else "supported: wins on at least half and at most 1 loss; refuted: more losses than wins; mixed otherwise")
    out += ["", f"- **Block {block} call (oracle bar, {PRIMARY_RULE}): {said['oracle']}**",
            f"- **Beside, the fair comparison with H (masked bar, {PRIMARY_RULE}), same thresholds, no call: {said['masked']}**",
            f"- Rule: {thresholds}. The other intervals carry no call."]
    if block == 3:
        for family, label in (("marf_60nan", "MAR"), ("probit_60nan", "MNAR")):
            members_of = {v for v in variants if level_of(v) == family}
            out.append(f"- {label} alone, win / neither / loss: " + ", ".join(
                f"{mode} bar {_tally(double[mode, PRIMARY_RULE], wnl, members_of)}" for mode in TUNED))
    out += ["", f"### {block}.2 Each bar alone: B2 better / none / worse", "",
            "| B2 against | median gap | " + " | ".join(RULES) + " |", "|---|---|" + "---|" * len(RULES)]
    out += [f"| {'untuned bar (read in E237)' if name == 'bar' else TITLE[name]} | {np.median(list(gaps[name].values())):+.1%} | "
            + " | ".join(_tally(calls[name, rule], bnw) for rule in RULES) + " |" for name in folds]
    if block == 1:
        out += ["", "### 1.3 Wilcoxon over the tables, the tuned bar alone (secondary; two-sided, called at p < 0.05 on the oracle bar)", "",
                "| B2 against | tables | median table gap | p | reading |", "|---|---|---|---|---|"]
        for mode in TUNED:
            result = across({v: Pair(0.0, 1.0, gap, "none", 15, SEEDS) for v, gap in gaps[mode].items()}, "impute_score")
            side = "B2 ahead" if result.a_ahead else "tuned bar ahead"
            out.append(f"| {TITLE[mode]} | {result.tables} | {result.median:+.1%} | {result.p:.3g} | "
                       f"{side + ', significant' if result.p < 0.05 else 'no call at 0.05'} |")
    groups = [(label, {v for v in variants if key(v) == label}) for key in (level_of, table_of) for label in dict.fromkeys(map(key, variants))]
    out += ["", f"### {block}.4 By level and by table, descriptive ({PRIMARY_RULE})", "",
            "| group | oracle: gap · better / none / worse | oracle: win / neither / loss | masked: gap · better / none / worse | masked: win / neither / loss |",
            "|---|---|---|---|---|"]
    for label, members_of in groups:
        cells = [f"{np.median([g for v, g in gaps[mode].items() if v in members_of]):+.1%} · {_tally(calls[mode, PRIMARY_RULE], bnw, members_of)} | "
                 f"{_tally(double[mode, PRIMARY_RULE], wnl, members_of)}" for mode in TUNED]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out += ["", f"### {block}.5 Per variant: impute_score means ({PRIMARY_RULE} call on each)", "",
            "| variant | B2 | untuned bar | tuned bar (oracle) | tuned bar (masked) | outcome, oracle | outcome, masked | masked bar's member per seed |",
            "|---|---|---|---|---|---|---|---|"]
    for v in variants:
        members = ", ".join(opponents["masked"][v].groupby("seed")["winner"].first())
        out.append(f"| {v} | {folds['bar'][v]['b2'].mean():.4f} | " + " | ".join(
            f"{folds[name][v]['bar'].mean():.4f} ({calls[name, PRIMARY_RULE][v]})" for name in folds) + f" | {double['oracle', PRIMARY_RULE][v]} | {double['masked', PRIMARY_RULE][v]} | {members} |")
    return [*out, ""]


def read(root: Path, blocks: Mapping[int, list[str]]) -> tuple[str, bool]:
    status, lines, ready = last_status(root, OFFLINE), [], []
    out = ["# E241 · B2 against the simple baselines tuned on validation (ticket 122)", "",
           "Induced `impute_score`, lower is better; gap = (B2 − opponent) / opponent, negative means B2 ahead. NB: Nadeau–Bengio 95% interval "
           "at that test/train ratio (1/4 primary, 2/7 the folds' real ratio); old t: plain t interval with every seed agreeing.", "",
           "**The calls are against the oracle bar**, whose settings are chosen on the gaps' truth, which H never uses. **The fair comparison "
           "with B2 (H) is the masked bar**, whose settings are chosen on masked observed cells, as a deployed model could; it stands beside "
           "each call. All three bars pick their best member on the test folds' mean, which favours the bars.", "",
           "E237 had already read B2 against the untuned bar on these cells (29 / 13 / 6 and 6 / 2 / 0), so on Block 1 at most 29 wins and at "
           "least 6 losses were known before any item ran; B2 was chosen with these blocks already read.", "", "## Coverage and checks", ""]
    for block, variants in blocks.items():
        b2 = load_arm(root, RUNS[block], variants)
        csvs = read_offline(root / OFFLINE / "csv", variants)
        failing = problems(variants, b2, csvs, status)
        state = [status.get(f"{v}_s{s}") for v in variants for s in SEEDS]
        ended = all(one in ("done", "FAILED") for one in state)
        kept = [v for v in variants if v not in failing]
        ready.append(ended and len(kept) >= MINIMUM[block])
        out.append(f"- Block {block}: {state.count('done')} / {len(state)} items done, {state.count('FAILED')} failed; {len(kept)} of {len(variants)} "
                   f"variants pass every check (folds, finite scores, fold-preprocessing flag, mean/mode equal to the runs' at rtol 1e-6); "
                   f"{MINIMUM[block]} needed." + (" Absent, neither a win nor a loss: " + "; ".join(f"{v} ({why})" for v, why in failing.items()) + "."
                                                  if failing and ended else ""))
        if ready[-1]:
            lines += render(block, kept, b2, csvs)
    if not all(ready):
        return "\n".join([*out, "", "**Not read:** no score is shown until every item has ended and both blocks have their variants."]), False
    return "\n".join([*out, "", *lines]), True


def _fake_tuned(root: Path, variant: str, seed: int, masked: float, oracle: float) -> None:
    rows = []
    for fold in range(1, 6):
        row: dict[str, object] = {"variant": variant, "seed": seed, "fold": fold, FLAG: 1.0, f"{STEM}/mean_mode/impute_score": 1.0}
        if table_of(variant) not in ("tic-tac-toe", "splice"):
            row[f"{STEM}/mean_mode/rmse_num_z"] = 1 + fold / 100 + seed / 1e6  # as _fake_run writes it
        else:
            row[f"{STEM}/mean_mode/acc_cat"] = 0.5
        for family, extra in zip(FAMILIES, (0.0, 0.1, 0.2)):
            row[f"{STEM}/{family}_tuned_masked/impute_score"] = masked + extra + fold / 1e4
            row[f"{STEM}/{family}_tuned/impute_score"] = oracle + extra + fold / 1e4
        row[f"{STEM}/tuned_bar/impute_score"] = oracle + fold / 1e4
        rows.append(row)
    path = root / OFFLINE / "csv" / f"{variant}_s{seed}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def selftest() -> None:
    cases = {(1, 26, 6, 48): "supported", (1, 26, 7, 48): "mixed", (1, 25, 6, 48): "mixed", (1, 13, 15, 48): "mixed", (1, 30, 16, 48): "refuted",
             (1, 12, 0, 48): "refuted", (1, 26, 6, 44): "supported", (3, 4, 1, 8): "supported", (3, 4, 2, 8): "mixed", (3, 3, 0, 8): "mixed",
             (3, 1, 2, 8): "refuted"}
    assert {c: block_call(*c) for c in cases} == cases
    # 15 differences whose 1/4 interval excludes zero and whose 2/7 interval does not; the old t is narrower than both.
    noise = np.tile([-1.0, 1.0, -1.0, 1.0, 0.0], 3)
    unit = noise.std(ddof=1) * 2.1448
    shift = -unit * (np.sqrt(1 / 15 + 0.25) + np.sqrt(1 / 15 + 2 / 7)) / 2
    folds = pd.DataFrame({"seed": np.repeat(SEEDS, 5), "diff": noise + shift})
    assert [judge(folds) for judge in RULES.values()] == ["better", "none", "better"]
    blocks = {block: grid(block, BLOCKS[block]) for block in RUNS}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        log = []
        for block, variants in blocks.items():
            for variant in variants:
                for seed in SEEDS:
                    # B2 at 0.6 beats the live bar (0.8 or 0.9) everywhere, the masked bar (0.7) too, and loses to the oracle's 0.5.
                    _fake_run(root, RUNS[block], variant, seed, 0.6)
                    _fake_tuned(root, variant, seed, 0.7, 0.5)
                    log.append(f"2026-12-22 21:14:46 -0300 done {variant}_s{seed}")
        progress = root / OFFLINE / "progress.log"
        progress.write_text("\n".join(log) + "\n")
        text, complete = read(root, blocks)
        assert complete, text
        assert "Block 1 call (oracle bar, NB 1/4): REFUTED, win / neither / loss 0 / 0 / 48 of 48**" in text, text
        assert "(masked bar, NB 1/4), same thresholds, no call: SUPPORTED, win / neither / loss 48 / 0 / 0 of 48**" in text, text
        assert "Block 3 call (oracle bar, NB 1/4): REFUTED, win / neither / loss 0 / 0 / 8 of 8**" in text, text
        assert "MNAR alone, win / neither / loss: oracle bar 0 / 0 / 4, masked bar 4 / 0 / 0" in text, text
        assert "B2 ahead, significant" in text and "tuned bar ahead, significant" in text, text
        assert "knn_tuned_masked, knn_tuned_masked, knn_tuned_masked" in text, text

        def refused(needle: str = "") -> None:
            shown, whole = read(root, blocks)
            assert not whole and needle in shown and "call (oracle" not in shown and "0.6" not in shown, shown

        # Block 1 with up to four variants absent is read on the rest; a fifth, or an item still open, stops the read.
        failed = [f"2026-12-22 23:00:00 -0300 FAILED {variant}_s7001" for variant in blocks[1][:5]]
        progress.write_text("\n".join(log + failed[:4]) + "\n")
        text, complete = read(root, blocks)
        assert complete and "44 of 48 variants pass" in text and "win / neither / loss 0 / 0 / 44 of 44" in text, text
        assert f"{blocks[1][0]} (s7001 last status FAILED)" in text and f"| {blocks[1][0]} |" not in text, text
        progress.write_text("\n".join(log + failed) + "\n")
        refused("43 of 48 variants pass")
        progress.write_text("\n".join(log) + f"\n2026-12-22 23:00:00 -0300 start {blocks[1][0]}_s7001\n")
        refused("143 / 144 items done")
        progress.write_text("\n".join(log[1:]) + "\n")
        refused("143 / 144 items done")
        progress.write_text("\n".join(log) + "\n")

        csv = root / OFFLINE / "csv" / "letter_marf_60nan_s7002.csv"
        good = pd.read_csv(csv)
        for column, value, needle in ((FLAG, 0.0, "not fold_preprocessing_fold"), (f"{STEM}/mean_mode/rmse_num_z", 1.5, "mean/mode"),
                                      (f"{STEM}/hgb_tuned_masked/impute_score", np.nan, "missing or not finite"),
                                      (f"{STEM}/tuned_bar/impute_score", 0.9, "not the best tuned member")):
            good.assign(**{column: value}).to_csv(csv, index=False)
            refused(needle)
        good.iloc[:4].to_csv(csv, index=False)
        refused("tuned files are not 3 seeds by 5 folds")
        csv.unlink()
        refused("tuned files are not 3 seeds by 5 folds")
        good.to_csv(csv, index=False)
        summary = next((root / RUNS[3] / "letter_marf_60nan_s7002").rglob("cv_summary.json"))
        summary.unlink()
        refused("B2's runs are not 3 seeds by 5 finite folds")
    print("selftest ok")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--selftest", action="store_true")
    options = parser.parse_args()
    if options.selftest:
        selftest()
        return
    text, complete = read(options.root, {block: grid(block, BLOCKS[block]) for block in RUNS})
    print(text)
    sys.exit(0 if complete else 3)


if __name__ == "__main__":
    main()

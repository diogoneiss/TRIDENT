"""Post-read addendum to E248 (ticket imputation-protocol/125): does the epoch kept by ``sw_score`` close B2's gap on distribution?

    uv run --no-sync --python 3.11 python -B scripts/explore/e248_addendum.py [--root DIR] > page.md

Descriptive, no call, asked for after E242, E243 and E248 were read. On E248's 24 variants (Block 1 at 60 and 80nan) both of B2's
arms, the epoch of the lowest loss (H, ``e237-b1-b2``) and the epoch kept by ``sw_score`` (``e248-sw``), against the same fills: the best
strong classic per run on the score read (E243's opponent), HyperImpute (transductive), TabPFN v2 and MaCoDE. No training.

Nothing is printed (exit 1) unless every arm's and rival's cells give the recorded ``impute_score`` again (``e238_panel.gate``), and
each rival scores the same on both runs' ledgers, so the two arms are read on the same cells. ``PANEL_PROCESSES`` workers.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")

import argparse  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
from collections import Counter  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.explore.e236_read import SEEDS, Arm, _num, _p, _pct, _subset, _tally, across, compare, level_of  # noqa: E402
from scripts.explore.e238_panel import CLASSICS, LABEL, PROCESSES, Item, Task, fills_dir, gate, provenance, record_path, run_items  # noqa: E402
from scripts.explore.e241_read import RULES  # noqa: E402
from scripts.explore.e242_read import EXPERIMENT as HYPER_RUNS, HI, NAME as HYPER  # noqa: E402
from scripts.explore.e247_read import E248_VARIANTS, LOSS, SW, paired  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs, markdown  # noqa: E402
from src.training.summary import STRONG_BASELINES  # noqa: E402

MEASURES = ("sw_score", "dist_score", "impute_score")
RIVALS = (*STRONG_BASELINES, "tabpfn", "macode", HYPER)
OPPONENTS = {"best": "best strong classic, picked on the score read", HYPER: HI, "tabpfn": LABEL["tabpfn"], "macode": LABEL["macode"]}
ARMS = {LOSS: "lowest loss (H)", SW: "`sw_score` (E248)"}


def recorded(method: str, item: Item, run: Path, root: Path) -> pd.Series[float]:
    """The method's logged ``impute_score`` by fold."""
    logged = "" if method == "b2" else f"baseline/{method}/"
    path = (run / "metrics" / "raw_fold_metrics.csv" if method == "b2" or method in CLASSICS
            else root / HYPER_RUNS / "csv" / f"{item.name}.csv" if method == HYPER else record_path(method, item, root))
    frame = pd.read_csv(path).astype({"fold": int}).set_index("fold")
    return frame[f"impute/induced/{logged}impute_score"].astype(float)


def gather(root: Path, variants: Sequence[str], processes: int) -> tuple[dict[str, Arm], list[str]]:
    """Experiment -> variant -> one row per (seed, fold), ``model/`` for B2 and ``<rival>/``; and every failed check."""
    arms: dict[str, Arm] = {}
    problems: list[str] = []
    for experiment in ARMS:
        runs = finished_runs(root, experiment)
        tasks = []
        for item in (Item(v, s, 1) for v in variants for s in SEEDS):
            fills = {m: root / HYPER_RUNS / "csv" / "fills" if m == HYPER else fills_dir(m, item, root) for m in RIVALS}
            problems += [f"{item.name}: no fills of {m}" for m, d in fills.items() if d is None]
            tasks.append(Task(item, runs[item.variant, item.seed], {m: d for m, d in fills.items() if d is not None}))
        if problems:
            return {}, problems
        parts: dict[str, list[pd.DataFrame]] = {}
        for result in sorted(run_items(tasks, processes), key=lambda r: r.item.name):
            item = result.item
            problems += [f"{experiment} {why}" for why in result.problems]
            logged = {m: recorded(m, item, runs[item.variant, item.seed], root) for m in ("b2", *RIVALS)}
            rows: dict[int, dict[str, float]] = {}
            for row in (r for r in result.rows if r.method in logged):
                name = "model" if row.method == "b2" else row.method
                if row.check1 is not None or gate(row.rescored, float(logged[row.method].loc[row.fold]))[0] == "excluded":
                    problems.append(f"{experiment} {item.name} fold {row.fold}: {name}'s cells do not give its record")
                rows.setdefault(row.fold, {"seed": item.seed, "fold": row.fold}).update(
                    {f"{name}/impute_score": float(logged[row.method].loc[row.fold]), f"{name}/dist_score": row.dist_score,
                     f"{name}/sw_score": row.sw_score})
            frame = pd.DataFrame(rows.values())
            if len(frame) != 5 or not np.isfinite(frame.to_numpy(dtype=float)).all():
                problems.append(f"{experiment} {item.name}: not five folds with every measure finite")
            parts.setdefault(item.variant, []).append(frame)
        arms[experiment] = {v: pd.concat(frames, ignore_index=True) for v, frames in parts.items()}
    return arms, problems + same_rivals(arms)


def same_rivals(arms: Mapping[str, Arm]) -> list[str]:
    columns = ["seed", "fold", *(f"{m}/{s}" for m in RIVALS for s in MEASURES)]
    return [f"{v}: a rival scores differently on the two runs' cells" for v, frame in arms[LOSS].items()
            if not np.allclose(frame[columns].to_numpy(dtype=float), arms[SW][v][columns].to_numpy(dtype=float), rtol=1e-6, atol=1e-9)]


def with_best(frame: pd.DataFrame) -> pd.DataFrame:
    """``best/<score>``: per seed, the strong classic with the lowest five-fold mean of that score (E243's pick, here on the three)."""
    out = frame.copy()
    for score in MEASURES:
        for _, run in frame.groupby("seed"):
            winner = min((float(run[f"{m}/{score}"].mean()), m) for m in STRONG_BASELINES)[1]
            out.loc[run.index, f"best/{score}"] = run[f"{winner}/{score}"]
            out.loc[run.index, f"best/{score}/pick"] = winner
    return out


def render(arms: Mapping[str, Arm], header: str) -> str:
    arms = {name: {v: with_best(f) for v, f in arm.items()} for name, arm in arms.items()}
    variants = list(arms[LOSS])
    out = [header, "Descriptive, **no call**: asked for after E242, E243 and E248 had been read. "
           f"{len(variants)} variants, Block 1 at 60 and 80nan, seeds 7001–7003 by 5 folds, induced cells. E243 and E242 cover 20 and 40nan too, so "
           "their numbers are not repeated: both of B2's arms are scored here against the same fills on the same cells.",
           "Gap = (B2 − opponent) / opponent of the paired means (E242's and E248's; E243 averages the folds' ratios), median over variants; lower is "
           "better, negative means B2 ahead. Better / none / worse count variants for B2 by the Nadeau–Bengio 95% interval at that test/train ratio; old t "
           "beside. Wilcoxon: two-sided over the 12 tables, each the mean of its two rates, p not adjusted.",
           "The best strong classic is picked per run on the test folds' own mean of that score, which favours it; the epoch by `sw_score` is picked on "
           f"masked observed cells and is deployable. {HI} sees the test rows' observed cells."]
    for score in MEASURES:
        rows, moved = [], []
        for key, title in OPPONENTS.items():
            calls: dict[str, dict[str, str]] = {}
            for name, label in ARMS.items():
                arm = arms[name]
                pairs = compare(arm, "model", arm, key, score)
                folds = {v: paired(arm[v], f"model/{score}", arm[v], f"{key}/{score}") for v in variants}
                counted = {rule: Counter(judge(folds[v]) for v in variants) for rule, judge in RULES.items()}
                calls[name] = {v: pair.call for v, pair in pairs.items()}
                test = across(pairs, score)
                side = "level" if test.a_ahead is None else "B2 lower" if test.a_ahead else "B2 higher"
                rows.append([title, label, _pct(float(np.median([p.gap for p in pairs.values()]))),
                             *(" / ".join(str(c[w]) for w in ("better", "none", "worse")) for c in counted.values()),
                             *(f"{_pct(float(np.median([p.gap for p in part.values()])))} · {_tally(part)}"
                               for part in (_subset(pairs, level_of, level) for level in ("60nan", "80nan"))),
                             f"{_pct(test.median)}, p {_p(test.p)}, {side}"])
            changes = Counter((calls[LOSS][v], calls[SW][v]) for v in variants if calls[LOSS][v] != calls[SW][v])
            moved.append(f"- {title}: " + (", ".join(f"{a} → {b} {n}" for (a, b), n in sorted(changes.items())) or "none") + ".")
        out += [f"## {score}", markdown(["B2 against", "B2's epoch by", "median gap", *RULES, "60nan (NB 1/4)", "80nan (NB 1/4)",
                                         "12 tables: median gap, Wilcoxon p"], rows),
                "Variants whose reading changes from H to the epoch by `sw_score` (NB 1/4):\n\n" + "\n".join(moved)]
    picks = [[score, *(str(sum(int((f.groupby("seed")[f"best/{score}/pick"].first() == m).sum()) for f in arms[LOSS].values()))
                       for m in STRONG_BASELINES)] for score in MEASURES]
    out += [f"## The best strong classic: runs in which each is the opponent, of {3 * len(variants)}",
            markdown(["picked on", *(LABEL[m] for m in STRONG_BASELINES)], picks)]
    for score in MEASURES:
        out += [f"## Per variant: mean {score}", markdown(["variant", *(f"B2, {label}" for label in ARMS.values()), *OPPONENTS.values()], [
            [v, *(_num(float(arms[name][v][f"model/{score}"].mean())) for name in ARMS),
             *(_num(float(arms[LOSS][v][f"{key}/{score}"].mean())) for key in OPPONENTS)] for v in variants])]
    return "\n\n".join(out) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="E248's post-read addendum.")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    options = parser.parse_args()
    head, refused = provenance(sys.argv)
    own = subprocess.run(["git", "status", "--porcelain", "--", str(Path(__file__).resolve())], cwd=REPO, capture_output=True, text=True, check=True)
    if refused or own.stdout.strip():
        raise SystemExit("the reader or the code it imports differs from the commit")
    arms, problems = gather(options.root, E248_VARIANTS, PROCESSES)
    if problems:
        raise SystemExit("NOT READ:\n" + "\n".join(problems))
    print(render(arms, "# E248, addendum: B2's epoch by sw_score against the rivals (ticket 125)\n\n" + head.split("\n\n", 1)[1]), end="")


if __name__ == "__main__":
    main()

"""E266 (ticket 133), read once: B2 against four learned imputers on X37's eight tables.

    uv run --no-sync --python 3.11 python -B scripts/explore/e266_read.py coverage   # counts items, never a score
    uv run --no-sync --python 3.11 python -B scripts/explore/e266_read.py read       # refuses while an item is open or a check fails
    uv run --no-sync --python 3.11 python -B scripts/explore/e266_read.py selftest

Run from the checkout root. B2's side is E262's runs, already read. The pairing, the tests and the mean/mode check are ``e236_read``'s;
``dist_score`` and ``sw_score`` are ``e238_panel.item_unit``'s, over the exported fills and B2's ledgers.
"""
from __future__ import annotations

import os
import sys

if __name__ == "__main__":  # before numpy loads
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(_variable, "1")

import tempfile  # noqa: E402
from collections.abc import Mapping  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.experiments.report_common import holm, table_of  # noqa: E402
from scripts.explore import e236_read as e, e238_panel as panel  # noqa: E402
from scripts.explore.e262_read import B2, MAR, MCAR, MIXED, MNAR, NUMERICAL, TABLES, VARIANTS  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs  # noqa: E402

FOLDS = range(1, 6)
NAMES = {"macode": "MaCoDE", "hyperimpute": "HyperImpute (transductive)", "gain": "GAIN", "remasker": "ReMasker"}
FAMILY = ("macode", "hyperimpute", "gain")  # ReMasker has four tables: no test can reach 0.05
# method -> its CSVs (fills/ below), its log, the log's prefix, what every row must say of how it was run
SOURCES: dict[str, tuple[str, str, str, dict[str, float]]] = {
    "macode": ("e266-macode/macode", "e266-macode", "macode_run", {"fold_preprocessing_fold": 1.0}),
    "remasker": ("e266-remasker/remasker", "e266-remasker", "remasker_run", {"fold_preprocessing_fold": 1.0, "remask_paper": 1.0}),
    "hyperimpute": ("e266-hyperimpute/csv", "e266-cpu", "hyperimpute", {"fold_preprocessing_fold": 1.0, "transductive": 1.0}),
    "gain": ("e266-gain/csv", "e266-cpu", "gain", {"fold_preprocessing_fold": 1.0, "transductive": 0.0}),
}
METRICS = ("impute_score", "rmse_num_z", "mae_num_z", "macro_f1_cat", "dist_score", "sw_score")
LABEL = {**e.NAMES, "sw_score": "sw_score"}


def variants_of(method: str) -> list[str]:
    return [v for v in VARIANTS if method != "remasker" or table_of(v) in NUMERICAL]


def coverage(root: Path) -> tuple[list[str], list[str], list[str]]:
    """Counts a method, the open items and the FAILED ones. A FAILED item of HyperImpute or GAIN may keep its good folds."""
    lines, still, lost = [], [], []
    for method, (directory, log, prefix, _) in SOURCES.items():
        status, whole = e.last_status(root, log), 0
        for v in variants_of(method):
            for s in e.SEEDS:
                name, path = f"{v}_s{s}", root / directory / f"{v}_s{s}.csv"
                word = status.get(f"{prefix}:{name}", "")
                folds = set(pd.read_csv(path, usecols=["fold"])["fold"]) if path.exists() else set()
                fills = all((root / directory / "fills" / f"{name}_fold{k}.csv").exists() for k in folds)
                if folds == set(FOLDS) and fills and word != "start":
                    whole += 1
                elif word == "FAILED" and fills:
                    lost.append(f"{method} {name}: {len(folds)} of 5 folds kept")
                else:
                    still.append(f"{method} {name}")
        lines.append(f"- {NAMES[method]}: {whole} / {len(variants_of(method)) * len(e.SEEDS)} items whole.")
    return lines, still, lost


def distances(task: panel.Task) -> panel.ItemResult:
    return panel.item_unit(task)


def with_distances(arm: e.Arm, csvs: Mapping[str, Mapping[str, pd.DataFrame]], root: Path, processes: int) -> tuple[e.Arm, list[str]]:
    """The arm with every method's ``dist_score`` and ``sw_score``, and what the panel's own checks refused."""
    runs, tasks = finished_runs(root, B2), []
    for (v, s), run in sorted(runs.items()):
        if v in arm and s in e.SEEDS:
            whole = {m: root / SOURCES[m][0] / "fills" for m, by in csvs.items() if v in by and set(by[v].loc[by[v]["seed"] == s, "fold"]) == set(FOLDS)}
            tasks.append(panel.Task(panel.Item(v, s, 1), run, whole))
    with ProcessPoolExecutor(processes) as pool:
        results = list(pool.map(distances, tasks))
    bad = [p for r in results for p in r.problems] + [f"{r.item.name} {row.method}: {row.check1}" for r in results for row in r.rows if row.check1]
    table = pd.DataFrame([{"variant": r.item.variant, "seed": r.item.seed, "fold": row.fold, "method": "model" if row.method == "b2" else row.method,
                           "dist_score": row.dist_score, "sw_score": row.sw_score} for r in results for row in r.rows])
    out = {}
    for v, frame in arm.items():
        for method, rows in table[table["variant"] == v].groupby("method"):
            named = rows[["seed", "fold", "dist_score", "sw_score"]].rename(columns={k: f"{method}/{k}" for k in ("dist_score", "sw_score")})
            frame = frame.drop(columns=[c for c in named.columns[2:] if c in frame]).merge(named, on=["seed", "fold"], how="left", validate="one_to_one")
        out[v] = frame
    return out, bad


def render(root: Path, distance: bool = True, processes: int = 12) -> str:
    lines, still, lost = coverage(root)
    if still:
        raise SystemExit(f"NOT READ: {len(still)} items open, e.g. {still[:4]}")
    arm = e.load_arm(root, B2, VARIANTS)
    if len(arm) != len(VARIANTS):
        raise SystemExit("NOT READ: E262's B2 runs are not all here")
    csvs, problems = {}, []
    for method, (directory, _, _, flags) in SOURCES.items():
        csvs[method] = e.read_offline(root / directory, variants_of(method))
        problems += [f"{NAMES[method]}, {why}" for why in e.tabpfn_mismatches({"B2": arm}, csvs[method]).values()]
        for v, frame in csvs[method].items():
            wrong = [f for f, wanted in flags.items() if (frame.get(f"impute/induced/baseline/{method}/{f}", frame.get(f"baseline/{method}/{f}", pd.Series([np.nan]))) != wanted).any()]
            problems += [f"{NAMES[method]}, {v}: {wrong} not as registered"] if wrong else []
        arm = e.attach(arm, csvs[method], method)
    if distance and not problems:
        arm, problems = with_distances(arm, csvs, root, processes)
    if problems:
        raise SystemExit("NOT READ, a check failed:\n" + "\n".join(problems[:20]))

    def pairs(method: str, variants: list[str], metric: str = "impute_score") -> dict[str, e.Pair]:
        return e.compare({v: arm[v] for v in variants}, "model", arm, method, metric)

    def tally(p: Mapping[str, e.Pair]) -> str:
        return " / ".join(map(str, e.counts(p)))

    out = ["# E266: B2 against four learned imputers on X37's eight tables", "",
           "Gap = (B2 − rival) / rival in paired fold means: in the error scores negative is B2 ahead, in macro-F1 positive is. Tallies are better / none / worse for "
           "B2 by the Nadeau–Bengio 95% interval at 1/4. A table's variants are averaged before the Wilcoxon test. B2's runs are E262's, read before these methods ran.", "",
           "## 1. Coverage", "", *lines, f"- FAILED: {lost or 'none'}.", "- Every CSV's mean/mode matches the B2 run's (1e-6), and every row says the registered settings.", "", "## 2. Calls", ""]
    main = {m: pairs(m, MCAR) for m in FAMILY}
    across = {m: e.across(p, "impute_score") for m, p in main.items()}
    adjusted = holm({m: across[m].p if across[m].tables == len(TABLES) and np.isfinite(across[m].p) else 1.0 for m in FAMILY})
    for m in FAMILY:
        out.append(f"- **MCAR, {NAMES[m]}: {e.opponent_call(adjusted[m], across[m].a_ahead, NAMES[m], 'B2')}** (Holm p over three = {adjusted[m]:.3g}, median gap "
                   f"{across[m].median:+.1%}, {tally(main[m])} of {len(main[m])})")
    for name, variants, methods in (("MCAR", MCAR, ("remasker",)), ("MAR", MAR, tuple(SOURCES)), ("MNAR (probit)", MNAR, tuple(SOURCES))):
        for m in methods:
            p = pairs(m, variants)
            better, _, worse = e.counts(p)
            out.append(f"- **{name}, {NAMES[m]}: {e.tally_call(better, worse, len(p)).upper()}** ({tally(p)} of {len(p)}, tally rule)")
    groups = {"MCAR": MCAR, "MAR": MAR, "MNAR (probit)": MNAR, "MCAR, numerical tables": [v for v in MCAR if table_of(v) in NUMERICAL],
              "MCAR, mixed tables": [v for v in MCAR if table_of(v) in MIXED], **{f"MCAR, {level}": [v for v in MCAR if v.endswith(level)] for level in e.MCAR}}
    out += ["", "## 3. Every score (descriptive beyond section 2; p uncorrected)"]
    for title, variants in groups.items():
        out += ["", f"### {title}", "", "| score | against | tables | variants | median gap | Wilcoxon p | better / none / worse |", "|---|---|---|---|---|---|---|"]
        for metric in METRICS if len(title.split(",")) == 1 else ("impute_score",):
            for m in SOURCES:
                if p := pairs(m, variants, metric):
                    a = e.across(p, metric)
                    out.append(f"| {LABEL[metric]} | {NAMES[m]} | {a.tables} | {len(p)} | {a.median:+.1%} | {a.p:.3g} | {tally(p)} |")
    out += ["", "## 4. Every variant (`impute_score`, fold means)", "", "| variant | B2 | " + " | ".join(f"{NAMES[m]} (gap, call)" for m in SOURCES) + " |", "|---|---|" + "---|" * len(SOURCES)]
    every = {m: pairs(m, VARIANTS) for m in SOURCES}
    for v in VARIANTS:
        cells = [f"{q.b:.3f} ({q.gap:+.1%}, {q.call})" if (q := every[m].get(v)) else e.DASH for m in SOURCES]
        out.append(f"| {v} | {arm[v]['model/impute_score'].mean():.3f} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def _fake(root: Path, method: str, v: str, s: int, score: float) -> None:
    directory, log, prefix, flags = SOURCES[method]
    e._fake_offline(root / directory, v, s, "tabpfn", score)
    path = root / directory / f"{v}_s{s}.csv"
    frame = pd.read_csv(path).rename(columns=lambda c: c.replace("/tabpfn/", f"/{method}/"))
    frame.assign(**{f"baseline/{method}/{f}": value for f, value in flags.items()}).to_csv(path, index=False)
    (root / directory / "fills").mkdir(exist_ok=True)
    for k in FOLDS:
        (root / directory / "fills" / f"{v}_s{s}_fold{k}.csv").touch()
    with (root / log / "progress.log").open("a") as stream:
        stream.write(f"x done {prefix}:{v}_s{s}\n")


def selftest() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for method, (where, *_rest) in SOURCES.items():
            (root / where).mkdir(parents=True)
        (root / "e266-cpu").mkdir()
        for v in VARIANTS:
            for s in e.SEEDS:
                e._fake_run(root, B2, v, s, 0.6)
                for method, score in (("macode", 0.9), ("hyperimpute", 0.4), ("gain", 0.9), ("remasker", 0.9)):
                    if v in variants_of(method):
                        _fake(root, method, v, s, score)
        text = render(root, distance=False)
        assert "MCAR, MaCoDE: B2 ahead of MaCoDE" in text and "MCAR, HyperImpute (transductive): B2 behind" in text, text[:2500]
        assert "MCAR, ReMasker: SUPPORTED** (16 / 0 / 0 of 16" in text and "MAR, HyperImpute (transductive): REFUTED** (0 / 0 / 8 of 8" in text
        path = root / SOURCES["gain"][0] / "satimage_20nan_s7001.csv"
        kept = path.read_text()

        def refused(why: str) -> None:
            try:
                render(root, distance=False)
            except SystemExit as stop:
                assert why in str(stop), stop
            else:
                raise AssertionError(f"read over: {why}")

        path.unlink()
        refused("1 items open, e.g. ['gain satimage_20nan_s7001']")
        path.write_text(kept.replace("\n", "\n", 1).replace("impute/induced/baseline/mean_mode/rmse_num_z", "impute/induced/baseline/mean_mode/acc_cat"))
        pd.read_csv(path).assign(**{"baseline/gain/transductive": 1.0}).to_csv(path, index=False)
        refused("GAIN, satimage_20nan")
        path.write_text("\n".join(kept.splitlines()[:4]) + "\n")
        refused("1 items open")
        with (root / "e266-cpu/progress.log").open("a") as stream:
            stream.write("x FAILED gain:satimage_20nan_s7001\n")
        assert "gain satimage_20nan_s7001: 3 of 5 folds kept" in render(root, distance=False)
    print("selftest ok")


if __name__ == "__main__":
    command = sys.argv[1:]
    if command == ["selftest"]:
        selftest()
    elif command == ["read"]:
        print(render(DEFAULT_ROOT), end="")
    elif command == ["coverage"]:
        counted, waiting, gone = coverage(DEFAULT_ROOT)
        print("\n".join([*counted, f"open {len(waiting)}, FAILED {len(gone)}"]))
    else:
        sys.exit(__doc__)

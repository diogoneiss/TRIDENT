"""E262 / X37 (ticket 131), read once: B2 on eight tables no run had read, against bar, missForest, strong_live and TabPFN v2.

    uv run --python 3.11 python -B scripts/explore/e262_read.py            # refuses while a cell is open
    uv run --python 3.11 python -B scripts/explore/e262_read.py selftest

Built from ``e236_read.py``'s functions: its loading, its mean/mode check of the TabPFN CSVs, its fold pairing (Nadeau-Bengio
95%, test/train 1/4), its per-table Wilcoxon and its tally rule. ``bar``, missForest and ``strong_live`` are scored inside each B2 run.
"""
import re
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from scripts.experiments.report_common import holm, table_of  # noqa: E402
from scripts.explore import e236_read as e  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, finished_runs  # noqa: E402

NUMERICAL = ("satimage", "theorem-proving", "gesture-phase", "taiwan-bankruptcy")
MIXED = ("ecommerce-shipping", "bank-churn", "good-customer", "online-shoppers")
TABLES = NUMERICAL + MIXED
MCAR = [f"{t}_{level}" for t in TABLES for level in e.MCAR]
MAR = [f"{t}_marf_60nan" for t in TABLES]
MNAR = [f"{t}_probit_60nan" for t in NUMERICAL]
VARIANTS = MCAR + MAR + MNAR
B2, TABPFN = "e262-b2", "e262-tabpfn"
OPPONENTS = ("bar", "missforest", "strong_live", "tabpfn")
WORSE = 4  # of 32: E237's 6 of 48 against bar, scaled


def primary(p: float, ahead: bool | None, better: int, worse: int) -> str:
    if not np.isfinite(p):
        return "NOT EVALUABLE"
    if (p < 0.05 and ahead is False) or worse > better:
        return "REFUTED"
    return "SUPPORTED" if p < 0.05 and ahead and worse <= WORSE else "MIXED"


def render(root: Path) -> str:
    status = e.last_status(root, B2)
    runs = finished_runs(root, B2)
    failed = [f"{v}_s{s}" for v in VARIANTS for s in e.SEEDS if (v, s) not in runs and status.get(f"{v}_s{s}") == "FAILED"]
    csvs = e.read_offline(root / TABPFN / "tabpfn", VARIANTS)
    # RUNNER=cmd's progress line names the command, not <variant>_s<seed>
    log = root / TABPFN / "progress.log"
    lines = [line for line in log.read_text().splitlines() if "FAILED" in line] if log.exists() else []
    lost = [f"{v}_s{s}" for v in VARIANTS for s in e.SEEDS if not (v in csvs and (csvs[v]["seed"] == s).any())
            and any(re.search(rf"\b{re.escape(v)}[ _]s?{s}\b", line) for line in lines)]
    still = [f"B2 {v}_s{s}" for v in VARIANTS for s in e.SEEDS if (v, s) not in runs and f"{v}_s{s}" not in failed]
    still += [f"TabPFN {v}_s{s}" for v in VARIANTS for s in e.SEEDS
              if not (v in csvs and (csvs[v]["seed"] == s).any()) and f"{v}_s{s}" not in lost]
    if still:
        raise SystemExit(f"NOT READ: {len(still)} items open, e.g. {still[:4]}")
    arm = e.load_arm(root, B2, VARIANTS)
    bad = e.tabpfn_mismatches({"B2": arm}, csvs)
    arm = e.attach(arm, csvs, "tabpfn", frozenset(bad))

    def pairs(opponent: str, variants: list[str], metric: str = "impute_score") -> dict[str, e.Pair]:
        return e.compare({v: arm[v] for v in variants if v in arm}, "model", arm, opponent, metric)

    def tally(p: dict[str, e.Pair]) -> str:
        return " / ".join(map(str, e.counts(p)))

    thin = {f"{v} ({o})": p.folds for o in OPPONENTS for v, p in pairs(o, VARIANTS).items() if p.folds < 15}
    out = ["# E262 (X37): B2 on eight tables no run had read", "",
           "Gap = (B2 − rival) / rival in paired fold means, negative is B2 ahead; tallies are better / none / worse for B2 by the "
           "Nadeau–Bengio 95% interval at 1/4. The numbers of a table are averaged over its variants before the Wilcoxon test.", "",
           "## 1. Coverage", "",
           f"- B2 {len([k for k in runs if k[0] in VARIANTS and k[1] in e.SEEDS])} / {len(VARIANTS) * 3} runs, FAILED: {failed or 'none'}. "
           f"TabPFN v2 {sum(f['seed'].nunique() for f in csvs.values())} / {len(VARIANTS) * 3} CSVs, FAILED: {lost or 'none'}.",
           f"- TabPFN's mean/mode against the run's own (1e-6): {bad or 'every shared fold matches'}.",
           f"- Read on fewer than 15 fold pairs: {thin or 'none'}.", "", "## 2. Calls", ""]
    main = {o: pairs(o, MCAR) for o in OPPONENTS}
    across = {o: e.across(p, "impute_score") for o, p in main.items()}
    better, _, worse = e.counts(main["bar"])
    enough = across["bar"].tables == len(TABLES)
    out += [f"- **P1, B2 against `bar`, MCAR: {primary(across['bar'].p if enough else float('nan'), across['bar'].a_ahead, better, worse)}** "
            f"(p = {across['bar'].p:.3g}, {across['bar'].tables} tables, {tally(main['bar'])} of {len(main['bar'])}; supported needs p < 0.05 with "
            f"B2 ahead and worse ≤ {WORSE}, refuted is p < 0.05 with `bar` ahead or worse > better)"]
    adjusted = holm({o: across[o].p if np.isfinite(across[o].p) else 1.0 for o in OPPONENTS[1:]})
    out += [f"- **P2, {e._name(o)}: {e.opponent_call(adjusted[o], across[o].a_ahead, e._name(o), 'B2')}** (Holm p over three = {adjusted[o]:.3g})"
            for o in OPPONENTS[1:]]
    for name, variants in (("MAR", MAR), ("MNAR (probit)", MNAR)):
        for o in ("bar", "tabpfn"):
            p = pairs(o, variants)
            b, _, w = e.counts(p)
            out.append(f"- **P3, {name}, B2 against {e._name(o)}: {e.tally_call(b, w, len(p)).upper()}** ({tally(p)} of {len(p)}, tally rule)")

    def table(title: str, variants: list[str], metrics: tuple[str, ...]) -> None:
        out.extend(["", title, "", "| metric | against | tables | variants | median gap | Wilcoxon p | better / none / worse |", "|---|---|---|---|---|---|---|"])
        for metric in metrics:
            for o in OPPONENTS:
                p = pairs(o, variants, metric)
                if p:
                    a = e.across(p, metric)
                    out.append(f"| {e._name(metric)} | {e._name(o)} | {a.tables} | {len(p)} | {a.median:+.1%} | {a.p:.3g} | {tally(p)} |")

    table("## 3. MCAR panel (no call beyond section 2)", MCAR, ("impute_score", "rmse_num_z", "mae_num_z", "macro_f1_cat", "dist_score"))
    subsets: dict[str, Callable[[str], bool]] = {
        "without `theorem-proving` (17% repeated rows)": lambda v: table_of(v) != "theorem-proving",
        "without `good-customer` and `online-shoppers` (TabPFN v2 capped at ten categories)": lambda v: table_of(v) not in ("good-customer", "online-shoppers"),
        "numerical tables": lambda v: table_of(v) in NUMERICAL, "mixed tables": lambda v: table_of(v) in MIXED}
    out += ["", "## 4. Subsets of the MCAR variants (`impute_score`, descriptive)"]
    for name, keep in subsets.items():
        table(f"### {name}", [v for v in MCAR if keep(v)], ("impute_score",))
    for level in e.MCAR:
        table(f"### {level}", [v for v in MCAR if v.endswith(level)], ("impute_score",))
    out += ["", "## 5. Every variant (`impute_score`, fold means)", "",
            "| variant | B2 | " + " | ".join(f"{e._name(o)} (gap, call)" for o in OPPONENTS) + " |", "|---|---|" + "---|" * len(OPPONENTS)]
    every = {o: pairs(o, VARIANTS) for o in OPPONENTS}
    for v in VARIANTS:
        if v in arm:
            cells = [f"{q.b:.3f} ({q.gap:+.1%}, {q.call})" if (q := every[o].get(v)) else e.DASH for o in OPPONENTS]
            out.append(f"| {v} | {arm[v]['model/impute_score'].mean():.3f} | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def selftest() -> None:
    assert len(VARIANTS) == len(set(VARIANTS)) == 44 and len(MCAR) == 32
    assert primary(0.01, True, 20, 4) == "SUPPORTED" and primary(0.01, True, 20, 5) == "MIXED" and primary(0.2, True, 9, 1) == "MIXED"
    assert primary(0.01, False, 3, 3) == "REFUTED" and primary(0.5, True, 2, 3) == "REFUTED" and primary(float("nan"), None, 0, 0) == "NOT EVALUABLE"
    for quality, call in ((0.6, "SUPPORTED"), (1.1, "REFUTED")):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for v in VARIANTS:
                for s in e.SEEDS:
                    e._fake_run(root, B2, v, s, quality)
                    e._fake_offline(root / TABPFN / "tabpfn", v, s, "tabpfn", 0.5)
            text = render(root)
            assert f"P1, B2 against `bar`, MCAR: {call}" in text and "every shared fold matches" in text, text[:1500]
            assert "TabPFN v2: B2 behind TabPFN v2" in text and f"MAR, B2 against bar: {call}" in text
            assert ("missForest: B2 ahead" in text) == (call == "SUPPORTED")
            path = root / TABPFN / "tabpfn" / "satimage_20nan_s7001.csv"
            path.unlink()
            try:
                render(root)
                raise AssertionError("an open item was read over")
            except SystemExit as stop:
                assert "1 items open" in str(stop)
            (root / TABPFN / "progress.log").write_text("x FAILED tabpfn_cell.py satimage_20nan 7001\n")
            assert "FAILED: ['satimage_20nan_s7001']" in render(root)
    print("selftest ok")


if __name__ == "__main__":
    selftest() if sys.argv[1:] == ["selftest"] else print(render(DEFAULT_ROOT), end="")

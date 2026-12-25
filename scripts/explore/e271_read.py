"""E271 (ticket 137), descriptive: each way to impute with TabPFN v3.5 against the wrapper's, on the exploration variants.

    uv run --no-sync --python 3.11 python -B scripts/explore/e271_read.py <directory with the CSVs> [<directory> ...]
    uv run --no-sync --python 3.11 python -B scripts/explore/e271_read.py selftest

Three draws of an arm are averaged score by score, fold by fold. Intervals are ``e236_read.compare``'s (Nadeau-Bengio at 1/4).
"""
from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from scripts.explore import e236_read as e  # noqa: E402
from scripts.explore.report import markdown  # noqa: E402

SCORES = {"impute_score": "impute_score", "mae_num_z": "MAE", "macro_f1_cat": "macro-F1", "dist_score": "dist_score", "sw_score": "sw_score"}
REFERENCE = "e8_alone_mean"
STEPS = {
    "This repository's way against OTBench's": [("e1_fed_near", REFERENCE)],
    "Where the gap comes from, one step at a time": [
        ("e1_alone_mean", REFERENCE), ("e1_fed_mean", "e1_alone_mean"), ("e1_alone_near", "e1_alone_mean"), ("e1_fed_near", "e1_alone_near")],
    "Other ways with 8 estimators": [
        ("e8_fed_mean", REFERENCE), ("e8_alone_median", REFERENCE), ("e8_alone_near", REFERENCE), ("e8_alone_draw", REFERENCE), ("e8_fed_near", REFERENCE)],
}


def arms_of(table: pd.DataFrame) -> pd.DataFrame:
    """The variant's folds, columns ``<arm>/<score>``, repetitions averaged."""
    out = table[["seed", "fold"]].copy()
    found: dict[str, list[str]] = {}
    for column in table.columns:
        parts = column.split("/")
        if len(parts) == 5 and parts[2] == "baseline" and parts[3].startswith("e") and parts[4] in SCORES:
            name = parts[3].rsplit("_", 1)[0] if parts[3][-1].isdigit() else parts[3]
            found.setdefault(f"{name}/{parts[4]}", []).append(column)
    for name, columns in found.items():
        out[name] = table[columns].mean(axis=1, skipna=False)
    return out


def render(arm: Mapping[str, pd.DataFrame]) -> str:
    lines = [f"{len(arm)} variants: {', '.join(sorted(arm))}.", ""]
    for title, steps in STEPS.items():
        rows = []
        for a, b in steps:
            row = [f"`{a}` against `{b}`"]
            for score in SCORES:
                pairs = e.compare(dict(arm), a, dict(arm), b, score)
                calls = [pair.call for pair in pairs.values()]
                gap = float(np.median([pair.gap for pair in pairs.values()])) if pairs else float("nan")
                row.append(f"{gap:+.1%} ({calls.count('better')} / {calls.count('none')} / {calls.count('worse')})" if pairs else "none")
            rows.append(row)
        lines += [f"## {title}", "", markdown(["", *SCORES.values()], rows), ""]
    rows = []
    for variant in sorted(arm):
        cells = [arm[variant].get(f"{name}/impute_score", pd.Series([np.nan])).mean() for name in (REFERENCE, "e1_alone_mean", "e1_fed_mean", "e1_alone_near", "e1_fed_near")]
        rows.append([variant, *(f"{value:.3f}" for value in cells)])
    lines += ["## `impute_score` by variant", "", markdown(["", f"`{REFERENCE}`", "`e1_alone_mean`", "`e1_fed_mean`", "`e1_alone_near`", "`e1_fed_near`"], rows)]
    return "\n".join(lines)


def selftest() -> None:
    folds = pd.DataFrame({"seed": 11, "fold": range(1, 6)})
    for name, value in {"e8_alone_mean": 0.5, "e1_fed_near_1": 0.6, "e1_fed_near_2": 0.7, "e1_fed_near_3": 0.8}.items():
        folds[f"impute/induced/baseline/{name}/impute_score"] = value + 0.001 * np.arange(5)
    got = arms_of(folds)
    assert np.allclose(got["e1_fed_near/impute_score"], 0.7 + 0.001 * np.arange(5)), "the draws' scores are averaged"
    pair = e.compare({"v": got}, "e1_fed_near", {"v": got}, REFERENCE, "impute_score")["v"]
    assert pair.call == "worse" and np.isclose(pair.gap, 0.2 / 0.502)
    print("selftest ok")


def main(argv: Sequence[str]) -> None:
    if not argv:
        sys.exit(__doc__)
    if argv[0] == "selftest":
        return selftest()
    arm: dict[str, pd.DataFrame] = {}
    for path in sorted(path for home in argv for path in Path(home).glob("*.csv")):
        table = pd.read_csv(path)
        variant = str(table["variant"].iloc[0])
        if variant in arm or len(table) != 5:
            sys.exit(f"{path}: a second file of {variant}, or not five folds")
        arm[variant] = arms_of(table)
    print(render(arm))


if __name__ == "__main__":
    main(sys.argv[1:])

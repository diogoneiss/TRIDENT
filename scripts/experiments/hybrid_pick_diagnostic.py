"""E213 (docs/tickets/imputation-protocol/100-hybrid-pick-diagnostic.md): where does ADR 0031 decision 6's hybrid
(``table_tabpfn``) lose to TabPFN? Descriptive, on E174's, E201's and E211's offline cells (outcomes already read); no
training, no call.

    uv run --python 3.11 python -B scripts/experiments/hybrid_pick_diagnostic.py --checks   # no score
    uv run --python 3.11 python -B scripts/experiments/hybrid_pick_diagnostic.py            # the one read

Per fold, three choices of the table's (numerical weight, categorical pick), each applied to the test cells:
``a`` ``table_rule`` on the validation cells (what the hybrid used), ``b`` the same rule on the test cells, ``c`` the best
of the 10 combinations (weight in the grid, pick model or TabPFN) by ``impute_score`` on the test cells. So
``a - tabpfn = (a - b) + (b - c) + (c - tabpfn)``: the validation sample, the rule's objective against the score, and
what no pick of this family reaches. ``a`` with ``b``'s categorical pick (and with ``b``'s weight) splits ``a - b`` by
kind. Beside: ties (a tie goes to the model), the validation margin in cells, each side's accuracy on validation cells
minus on test cells. Reads ``cells-mf`` under gorgona8's ``/scratch/diogoneiss`` copies; refuses unless every unit has
five folds; fold rows to ``OUT``. Run from the checkout root.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

from scripts.experiments import blend_weights as weights  # noqa: E402
from scripts.experiments import hybrid_selection_rules as rules  # noqa: E402
from scripts.experiments import missforest_hybrid as mh  # noqa: E402
from scripts.experiments import tabpfn_blend as tb  # noqa: E402

# study -> (cells-mf directory, unit count, the variants its read found worse than TabPFN)
STUDIES: dict[str, tuple[Path, int, tuple[str, ...]]] = {
    "E174": (Path("/scratch/diogoneiss/trident-2026-11-10-hybrid-thesis-seeds/cells-mf"), 78, ("credit-g_80nan",)),
    "E201": (Path("/scratch/diogoneiss/trident-2026-12-01-new-tables-hybrid/cells-mf"), 144,
             ("tic-tac-toe_20nan", "cmc_80nan", "splice_20nan")),
    "E211": (Path("/scratch/diogoneiss/trident-2026-12-07-categorical-hybrid/cells-mf"), 48,
             ("tic-tac-toe_60nan", "tic-tac-toe_80nan", "splice_20nan", "cmc_60nan")),
}
OUT = Path("/scratch2/diogoneiss/trident-2026-12-08-hybrid-pick-diagnostic")
PICKS = (1.0, 0.0)  # categorical: 1 the model's label, 0 TabPFN's (blend_weights.apply)


def units(study: str) -> list[Path]:
    root, count, _ = STUDIES[study]
    found = sorted(d for d in root.iterdir() if d.is_dir())
    complete = [d for d in found if all((d / f"{kind}_fold_{k}.csv").exists() for kind in ("test", "selection") for k in range(1, 6))]
    if len(found) != count or len(complete) != count:
        sys.exit(f"{study}: {len(found)} directories, {len(complete)} with five folds; expected {count}")
    return found


def _fill(cells: pd.DataFrame, w: float, pick: float) -> list[object]:
    kinds = cells.groupby("column")["kind"].first()
    return weights.apply(cells, {str(c): (pick if k != "numerical" else w) for c, k in kinds.items()}, weights.EQUAL)


def _accuracy(cells: pd.DataFrame, side: str) -> float:
    labels = cells[cells["kind"] != "numerical"]
    return float((labels[side] == labels["actual"]).mean()) if len(labels) else float("nan")


def fold_rows(directory: Path, study: str) -> list[dict[str, object]]:
    variant, seed = directory.name.rsplit("_s", 1)
    rows = []
    for k in range(1, 6):
        test = mh._typed_load(directory / f"test_fold_{k}.csv", ("actual", "model", "tabpfn", "missforest"))
        selection = mh._typed_load(directory / f"selection_fold_{k}.csv", ("actual", "model", "tabpfn", "missforest"))
        naive = json.loads((directory / f"naive_fold_{k}.json").read_text())
        scales = json.loads((directory / f"scale_fold_{k}.json").read_text())
        test_side, selection_side = mh._side(test, "tabpfn"), mh._side(selection, "tabpfn")

        def score(w: float, pick: float) -> float:
            return tb._score(test_side.assign(imputed=np.array(_fill(test_side, w, pick), dtype=object)), naive)

        grid = {(w, p): score(w, p) for w in weights.GRID for p in PICKS}
        h = tb._score(test_side.assign(imputed=test_side["model"].to_numpy(dtype=object)), naive)
        tabpfn = tb._score(test_side.assign(imputed=test_side["tabpfn"].to_numpy(dtype=object)), naive)
        assert grid[(1.0, 1.0)] == h and grid[(0.0, 0.0)] == tabpfn, (directory.name, k)
        wa, ca = rules.table_rule(selection_side, scales)
        wb, cb = rules.table_rule(test_side, scales)
        wc, cc = min(grid, key=lambda key: (grid[key], key != (wa, ca)))
        labels = selection_side[selection_side["kind"] != "numerical"]
        right_model, right_tabpfn = int((labels["model"] == labels["actual"]).sum()), int((labels["tabpfn"] == labels["actual"]).sum())
        rows.append({
            "study": study, "variant": variant, "seed": int(seed), "fold": k,
            "num_val": int((selection_side["kind"] == "numerical").sum()), "cat_val": len(labels),
            "num_test": int((test_side["kind"] == "numerical").sum()), "cat_test": int((test_side["kind"] != "numerical").sum()),
            "w_a": wa, "c_a": ca, "w_b": wb, "c_b": cb, "w_c": wc, "c_c": cc,
            "H": h, "tabpfn": tabpfn, "a": grid[(wa, ca)], "b": grid[(wb, cb)], "c": grid[(wc, cc)],
            "a_cat_b": grid[(wa, cb)], "a_num_b": grid[(wb, ca)],
            "tie": int(len(labels) > 0 and right_model == right_tabpfn), "margin": right_tabpfn - right_model,
            "shift_model": _accuracy(selection_side, "model") - _accuracy(test_side, "model"),
            "shift_tabpfn": _accuracy(selection_side, "tabpfn") - _accuracy(test_side, "tabpfn"),
        })
    return rows


def reproduce(study: str, frame: pd.DataFrame) -> float:
    """The largest fold difference from missforest_hybrid.both_sides for H, TabPFN and table_tabpfn."""
    worst = 0.0
    for directory in units(study):
        logged = mh.both_sides(directory)
        variant, seed = directory.name.rsplit("_s", 1)
        mine = frame[(frame["variant"] == variant) & (frame["seed"] == int(seed))].sort_values("fold")
        for theirs, ours in (("H", "H"), ("tabpfn", "tabpfn"), ("table_tabpfn", "a")):
            worst = max(worst, float(np.max(np.abs(np.asarray(logged[theirs]) - mine[ours].to_numpy()))))
    return worst


def _agree(group: pd.DataFrame, column: str, present: str) -> str:
    if (group[present] == 0).all():
        return "n/a"
    return f"{int((group[f'{column}_a'] == group[f'{column}_b']).sum())}/{len(group)}"


def describe(study: str, frame: pd.DataFrame) -> None:
    losses = STUDIES[study][2]
    print(f"\n## {study} ({frame['variant'].nunique()} variants, {len(frame)} folds; worse than TabPFN at its read: {', '.join(losses)})")
    print("variant | a−tabpfn | a−b (validation) | b−c (rule's objective) | c−tabpfn | a−a[cat b] | a−a[num b] | "
          "pick a=b | weight a=b | ties | median margin / cat val | shift model / tabpfn")
    order = [v for v in losses] + sorted(v for v in frame["variant"].unique() if v not in losses)
    for variant in order:
        g = frame[frame["variant"] == variant]
        d = {name: float((g[x] - g[y]).mean()) for name, x, y in
             (("at", "a", "tabpfn"), ("ab", "a", "b"), ("bc", "b", "c"), ("ct", "c", "tabpfn"), ("cat", "a", "a_cat_b"), ("num", "a", "a_num_b"))}
        cat = "n/a" if (g["cat_val"] == 0).all() else f"{g['margin'].median():+.0f} / {g['cat_val'].median():.0f}"
        shift = "n/a" if (g["cat_val"] == 0).all() else f"{g['shift_model'].mean():+.3f} / {g['shift_tabpfn'].mean():+.3f}"
        mark = " (loss)" if variant in losses else ""
        print(f"{variant}{mark} | {d['at']:+.4f} | {d['ab']:+.4f} | {d['bc']:+.4f} | {d['ct']:+.4f} | {d['cat']:+.4f} | {d['num']:+.4f} | "
              f"{_agree(g, 'c', 'cat_val')} | {_agree(g, 'w', 'num_val')} | {int(g['tie'].sum())} | {cat} | {shift}")
    for name, members in (("losses", frame[frame["variant"].isin(losses)]), ("the rest", frame[~frame["variant"].isin(losses)])):
        with_cat = members[members["cat_val"] > 0]
        print(f"- {name} ({members['variant'].nunique()} variants, {len(members)} folds): mean a−tabpfn {float((members['a'] - members['tabpfn']).mean()):+.4f}, "
              f"a−b {float((members['a'] - members['b']).mean()):+.4f}, b−c {float((members['b'] - members['c']).mean()):+.4f}, "
              f"c−tabpfn {float((members['c'] - members['tabpfn']).mean()):+.4f}; categorical pick a=b on "
              f"{int((with_cat['c_a'] == with_cat['c_b']).sum())} of {len(with_cat)} folds with categorical cells, ties {int(with_cat['tie'].sum())}, "
              f"a picked the model on {int((with_cat['c_a'] == 1.0).sum())}, b on {int((with_cat['c_b'] == 1.0).sum())}")


def main(read: bool) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    frames = {}
    for study in STUDIES:
        frame = pd.DataFrame([row for directory in units(study) for row in fold_rows(directory, study)])
        frame.to_csv(OUT / f"{study}_folds.csv", index=False)
        frames[study] = frame
        assert (frame["c"] <= frame[["a", "b", "tabpfn", "H"]].min(axis=1)).all(), study
        print(f"{study}: {len(frame) // 5} units, {len(frame)} folds; (1, model) = H and (0, TabPFN) = TabPFN on every fold; "
              f"largest difference from both_sides {reproduce(study, frame):.2e}", flush=True)
    if read:
        for study, frame in frames.items():
            describe(study, frame)


if __name__ == "__main__":
    if sys.argv[1:] == ["--checks"]:
        main(read=False)
    elif len(sys.argv) == 1:
        main(read=True)
    else:
        sys.exit(__doc__)

"""Independent recomputation of the 10-pair step-A contrasts. Imports nothing from the repository."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as student

ROOT = Path(sys.argv[1])
RUNS, DATA = ROOT / "runs", ROOT / "data" / "elec5kp"
DRAWS = (21, 22)
POP = {"pilot-b2": "induced", "pilot-null": "induced_column_wise", "pilot-chain5": "induced", "pilot-b0t": "induced"}
pd.set_option("display.width", 250)


def variant(slope: str, draw: int) -> str:
    return f"elec5kp_nsc{slope}_s{draw}_60nan"


def sidecar(slope: str, draw: int) -> dict[str, str]:
    return json.loads((DATA / f"{variant(slope, draw)}.nsc.json").read_text(encoding="utf-8"))["drivers"]


DRIVERS = sidecar("2p0", 21)
for s in ("2p0", "0p0"):
    for d in DRAWS:
        assert sidecar(s, d) == DRIVERS, (s, d)
MECH = list(DRIVERS)
print("mechanism columns:", MECH)


def load(exp: str, slope: str, draw: int, population: str | None = None) -> pd.DataFrame:
    """All five folds of one run: draw, fold, row, column, actual, imputed (+ original units when present)."""
    v = variant(slope, draw)
    stamps = [p for p in (RUNS / exp / f"{v}_s{draw}" / "results" / v).iterdir() if p.is_dir()]
    assert len(stamps) == 1, (exp, v, stamps)
    files = sorted((stamps[0] / "imputation").glob("imputation_fold_*_cells.csv"))
    assert len(files) == 5, (exp, v, files)
    parts = []
    for f in files:
        fold = int(f.name.split("_")[2])
        c = pd.read_csv(f)
        c = c[(c["population"] == (population or POP[exp])) & (c["kind"] == "numerical") & c["column"].isin(MECH)].copy()
        assert len(c), (exp, v, fold)
        assert not c.duplicated(["row", "column"]).any(), (exp, v, fold)
        assert np.isfinite(c[["actual", "imputed"]].to_numpy(float)).all()
        c["fold"], c["draw"] = fold, draw
        keep = ["draw", "fold", "row", "column", "actual", "imputed"] + [k for k in ("actual_original_units",) if k in c.columns]
        parts.append(c[keep])
    return pd.concat(parts, ignore_index=True)


KEY = ["draw", "fold", "row", "column"]
CACHE: dict[tuple[str, str, str], pd.DataFrame] = {}


def arm(exp: str, slope: str, population: str | None = None) -> pd.DataFrame:
    k = (exp, slope, population or POP[exp])
    if k not in CACHE:
        CACHE[k] = pd.concat([load(exp, slope, d, population) for d in DRAWS], ignore_index=True)
    return CACHE[k]


def paired(a: str, b: str, slope: str, pop_a: str | None = None, pop_b: str | None = None) -> pd.DataFrame:
    A, B = arm(a, slope, pop_a), arm(b, slope, pop_b)
    m = A.merge(B, on=KEY, how="outer", suffixes=("_a", "_b"), indicator=True, validate="one_to_one")
    bad = int((m["_merge"] != "both").sum())
    if bad:
        print(f"!! {a} vs {b} slope {slope}: {bad} cells not in both arms")
    m = m[m["_merge"] == "both"].copy()
    m["dtruth"] = (m["actual_a"] - m["actual_b"]).abs()
    scored = set(zip(m["draw"], m["fold"], m["row"], m["column"]))
    m["partner_missing"] = [(d, f, r, DRIVERS[c]) in scored for d, f, r, c in zip(m["draw"], m["fold"], m["row"], m["column"])]
    return m


def fold_logratio(m: pd.DataFrame) -> pd.Series:
    def one(g: pd.DataFrame) -> float:
        ra = np.sqrt(np.mean((g["imputed_a"] - g["actual_a"]) ** 2))
        rb = np.sqrt(np.mean((g["imputed_b"] - g["actual_b"]) ** 2))
        return float(np.log(ra / rb))
    return m.groupby(["draw", "fold"]).apply(one)


def nb(d, ratio: float = 0.25) -> tuple[float, float, float]:
    d = np.asarray(d, float)
    n = len(d)
    margin = student.ppf(0.975, n - 1) * np.sqrt((1 / n + ratio) * d.var(ddof=1))
    return float(np.expm1(d.mean())), float(np.expm1(d.mean() - margin)), float(np.expm1(d.mean() + margin))


def fmt(x: tuple[float, float, float]) -> str:
    return f"{x[0]:+.1%} [{x[1]:+.1%}, {x[2]:+.1%}]"


def fmt2(x: tuple[float, float, float]) -> str:
    return f"{x[0]:+.2%} [{x[1]:+.2%}, {x[2]:+.2%}]"


# ---------------------------------------------------------------- populations present
one = pd.read_csv(next((RUNS / "pilot-null" / "elec5kp_nsc2p0_s21_60nan_s21" / "results" / "elec5kp_nsc2p0_s21_60nan").iterdir()) / "imputation" / "imputation_fold_1_cells.csv")
print("\npilot-null fold 1 populations x kind:\n", one.groupby(["population", "kind"]).size())

# ---------------------------------------------------------------- cell and truth identity
print("\n== cell sets and truths (mechanism columns, numerical)")
for slope in ("2p0", "0p0"):
    ref = arm("pilot-b2", slope)
    for exp in ("pilot-null", "pilot-chain5", "pilot-b0t"):
        m = ref.merge(arm(exp, slope), on=KEY, how="outer", suffixes=("_a", "_b"), indicator=True, validate="one_to_one")
        both = m[m["_merge"] == "both"]
        dmax = float((both["actual_a"] - both["actual_b"]).abs().max())
        extra = ""
        if "actual_original_units_b" in both.columns:
            extra = f", max|d original units| {float((both['actual_original_units_a'] - both['actual_original_units_b']).abs().max()):.3g}"
        print(f"slope {slope} b2(induced) vs {exp}({POP[exp]}): b2 {len(ref)} cells, {exp} {len(arm(exp, slope))}, "
              f"in both {len(both)}, only one side {int((m['_merge'] != 'both').sum())}, max|d actual| {dmax:.3g}{extra}")
    # null headline vs null column-wise cells
    m = arm("pilot-null", slope, "induced").merge(arm("pilot-null", slope), on=KEY, how="outer", indicator=True, suffixes=("_a", "_b"))
    print(f"slope {slope} null induced vs null induced_column_wise: only one side {int((m['_merge'] != 'both').sum())}, "
          f"max|d actual| {float((m['actual_a'] - m['actual_b']).abs().max()):.3g}")

# scored cells against the tables' gaps
print("\n== scored cells against the variant tables' gaps (sum over 5 folds must equal the NaN count per column)")
complete = pd.read_csv(DATA / "elec5kp_00nan.csv")
for slope in ("2p0", "0p0"):
    for d in DRAWS:
        table = pd.read_csv(DATA / f"{variant(slope, d)}.csv")
        assert len(table) == 5000 == len(complete)
        nan = table[MECH].isna().sum()
        got = arm("pilot-b2", slope).query("draw == @d").groupby("column").size().reindex(MECH)
        per_fold = arm("pilot-b2", slope).query("draw == @d").groupby("fold").size().tolist()
        print(f"slope {slope} draw {d}: NaN per column {nan.tolist()} scored {got.tolist()} equal={bool((nan.to_numpy() == got.to_numpy()).all())}; "
              f"gap share {table[MECH].isna().to_numpy().mean():.3f}; cells per fold {per_fold}")

# independent row mapping: StratifiedKFold on the label with the run's seed (sklearn only, not repo code)
print("\n== truths against the complete table through an sklearn-derived fold split")
try:
    from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
    from sklearn.preprocessing import LabelEncoder
    enc = LabelEncoder().fit_transform(complete["class"].to_numpy())
    for slope in ("2p0", "0p0"):
        for d in DRAWS:
            table = pd.read_csv(DATA / f"{variant(slope, d)}.csv")
            cells = arm("pilot-b2", slope).query("draw == @d")
            ok_truth = ok_gap = 0
            sizes = []
            for fold, (rest, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=d).split(np.zeros(5000), enc), start=1):
                keep, val = next(StratifiedShuffleSplit(1, test_size=0.125, random_state=d).split(np.zeros(len(rest)), enc[rest]))
                sizes.append((len(keep), len(val), len(test)))
                c = cells[cells["fold"] == fold]
                rows = test[c["row"].to_numpy()]
                truth = np.array([complete[col].to_numpy()[r] for r, col in zip(rows, c["column"])])
                gap = np.array([pd.isna(table[col].to_numpy()[r]) for r, col in zip(rows, c["column"])])
                ok_truth += int(np.isclose(truth, c["actual_original_units"].to_numpy(), rtol=1e-6, atol=1e-9).sum())
                ok_gap += int(gap.sum())
            print(f"slope {slope} draw {d}: {len(cells)} cells, truth equals complete table at derived row {ok_truth}, cell is a gap in the variant {ok_gap}; (train, val, test) sizes {sorted(set(sizes))}")
    # overlap of test rows / scored cells across the two draws
    for slope in ("2p0",):
        sets = {}
        for d in DRAWS:
            cells = arm("pilot-b2", slope).query("draw == @d")
            s = set()
            for fold, (rest, test) in enumerate(StratifiedKFold(5, shuffle=True, random_state=d).split(np.zeros(5000), enc), start=1):
                c = cells[cells["fold"] == fold]
                s |= set(zip(test[c["row"].to_numpy()].tolist(), c["column"]))
            sets[d] = s
        inter = len(sets[21] & sets[22])
        print(f"slope {slope}: scored (table row, column) cells draw 21 {len(sets[21])}, draw 22 {len(sets[22])}, in both {inter} ({inter / len(sets[21]):.1%} of draw 21)")
except Exception as error:  # noqa: BLE001
    print("fold derivation failed:", repr(error))

# ---------------------------------------------------------------- contrasts
CONTRASTS = [
    ("ruler(chain5) vs null(column_wise)", "pilot-chain5", "pilot-null"),
    ("null(column_wise) vs b2", "pilot-null", "pilot-b2"),
    ("ruler(chain5) vs b2", "pilot-chain5", "pilot-b2"),
    ("ruler(chain5) vs b0t", "pilot-chain5", "pilot-b0t"),
    ("b0t vs null(column_wise)", "pilot-b0t", "pilot-null"),
]
LOGS: dict[str, dict[str, pd.Series]] = {}
print("\n== contrasts, 10 pairs, factor 1/10 + 0.25, df 9 (as the reader)")
for name, a, b in CONTRASTS:
    mech, twin = paired(a, b, "2p0"), paired(a, b, "0p0")
    assert mech["dtruth"].max() < 1e-6 and twin["dtruth"].max() < 1e-6
    dm, dt = fold_logratio(mech), fold_logratio(twin)
    assert list(dm.index) == list(dt.index) and len(dm) == 10
    LOGS[name] = {"mech": dm, "twin": dt, "net": dm - dt}
    print(f"\n-- {name}")
    rm = mech.groupby(["draw", "fold"]).apply(lambda g: pd.Series({
        "rmse_a": np.sqrt(np.mean((g.imputed_a - g.actual_a) ** 2)), "rmse_b": np.sqrt(np.mean((g.imputed_b - g.actual_b) ** 2))}))
    print(f"   mean fold RMSE arm {rm.rmse_a.mean():.4f}, ref {rm.rmse_b.mean():.4f}")
    print(f"   mechanism  {fmt(nb(dm))}    ({fmt2(nb(dm))})")
    print(f"   twin       {fmt(nb(dt))}    ({fmt2(nb(dt))})")
    print(f"   net        {fmt(nb(dm - dt))}    ({fmt2(nb(dm - dt))})")
    for label, frame in (("mechanism", mech), ("twin", twin)):
        for state, part in (("partner missing", frame[frame["partner_missing"]]), ("partner seen", frame[~frame["partner_missing"]])):
            print(f"   {label:9s} {state:15s} share {len(part) / len(frame):.0%}  {fmt(nb(fold_logratio(part)))}")
    pm = fold_logratio(mech[mech["partner_missing"]]) - fold_logratio(twin[twin["partner_missing"]])
    print(f"   net, partner missing only  {fmt(nb(pm))}")
    light = [c for c in MECH if c not in ("vicprice", "nswprice")]
    lm, lt = fold_logratio(mech[mech["column"].isin(light)]), fold_logratio(twin[twin["column"].isin(light)])
    print(f"   without vicprice/nswprice: mechanism {fmt(nb(lm))}, twin {fmt(nb(lt))}, net {fmt(nb(lm - lt))}")

# ---------------------------------------------------------------- deciding contrast in detail
name = "ruler(chain5) vs null(column_wise)"
print(f"\n== deciding contrast in detail: {name}")
for what in ("mech", "twin", "net"):
    d = LOGS[name][what]
    print(f"\n-- {what}: per-fold log-ratios")
    print("   " + "  ".join(f"d{dr}f{f}:{v:+.4f}" for (dr, f), v in d.items()))
    for dr in DRAWS:
        part = d.xs(dr, level="draw")
        print(f"   draw {dr} alone, n=5, 1/5+0.25, df 4: {fmt(nb(part))};   with 2/7: {fmt(nb(part, 2 / 7))};  mean log {part.mean():+.4f} sd {part.std(ddof=1):.4f}")
    means = d.groupby(level="draw").mean().to_numpy()
    within = float(np.sqrt(np.mean([d.xs(dr, level='draw').var(ddof=1) for dr in DRAWS])))
    print(f"   draw means {means.round(4).tolist()}; sd of the 2 draw means {means.std(ddof=1):.4f}; pooled within-draw sd of folds {within:.4f}; sd over all 10 {d.std(ddof=1):.4f}")
    print(f"   (a) as reported, 1/10+0.25, df 9:          {fmt(nb(d))}")
    print(f"   (b) 1/10 + 1000/3500, df 9:                {fmt(nb(d, 2 / 7))}")
    # (b2) repeated-CV NB with pooled within-draw variance, df 8
    n = len(d)
    for ratio, tag in ((0.25, "0.25"), (2 / 7, "2/7")):
        margin = student.ppf(0.975, 8) * np.sqrt((1 / n + ratio) * within**2)
        print(f"   (b') pooled within-draw variance, 1/10+{tag}, df 8: {fmt((float(np.expm1(d.mean())), float(np.expm1(d.mean() - margin)), float(np.expm1(d.mean() + margin))))}")
    # (c') conservative: variance factor as a single 5-fold repetition (no credit for the second repetition), df 4, variance over all 10
    for ratio, tag in ((0.25, "0.25"), (2 / 7, "2/7")):
        margin = student.ppf(0.975, 4) * np.sqrt((1 / 5 + ratio) * d.var(ddof=1))
        print(f"   (c) no credit for the 2nd repetition: 1/5+{tag}, df 4, var over 10: {fmt((float(np.expm1(d.mean())), float(np.expm1(d.mean() - margin)), float(np.expm1(d.mean() + margin))))}")
    # (d) t on two draw means
    m, s = means.mean(), means.std(ddof=1)
    margin = student.ppf(0.975, 1) * s / np.sqrt(2)
    print(f"   (d) t on the 2 draw means, df 1:           {fmt((float(np.expm1(m)), float(np.expm1(m - margin)), float(np.expm1(m + margin))))}")
    # plain paired t, no correction
    margin = student.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n)
    print(f"   (e) naive paired t, 1/10, df 9:            {fmt((float(np.expm1(d.mean())), float(np.expm1(d.mean() - margin)), float(np.expm1(d.mean() + margin))))}")
    print(f"   sign: {int((d < 0).sum())} of {n} folds negative")

# sensitivity of the other contrasts to the ratio
print("\n== every contrast with the ratio 1000/3500 instead of 0.25 (df 9)")
for cname, parts in LOGS.items():
    print(f"   {cname}: mechanism {fmt(nb(parts['mech'], 2 / 7))}; twin {fmt(nb(parts['twin'], 2 / 7))}; net {fmt(nb(parts['net'], 2 / 7))}")
print("\n== every contrast per draw (n=5, 1/5+0.25, df 4): mechanism | net")
for cname, parts in LOGS.items():
    row = []
    for dr in DRAWS:
        row.append(f"draw {dr}: {fmt(nb(parts['mech'].xs(dr, level='draw')))} | {fmt(nb(parts['net'].xs(dr, level='draw')))}")
    print(f"   {cname}: " + " ;  ".join(row))

# ruler against the null arm's headline (one pass) read, for reference
m, tw = paired("pilot-chain5", "pilot-null", "2p0", pop_b="induced"), paired("pilot-chain5", "pilot-null", "0p0", pop_b="induced")
dm, dt = fold_logratio(m), fold_logratio(tw)
print(f"\n== ruler vs null read on its headline (induced) instead of column-wise: mechanism {fmt(nb(dm))}, twin {fmt(nb(dt))}, net {fmt(nb(dm - dt))}")

# per-column contrast for the deciding pair
mech = paired("pilot-chain5", "pilot-null", "2p0")
print("\n== deciding contrast per column (mechanism variant): share of squared error (ref arm), pooled-over-10 mean log-ratio per column")
tot = float(((mech.imputed_b - mech.actual_b) ** 2).sum())
for col, g in mech.groupby("column"):
    d = fold_logratio(g)
    print(f"   {col:10s} cells {len(g):6d} share of ref SSE {float(((g.imputed_b - g.actual_b) ** 2).sum()) / tot:.1%}  {fmt(nb(d))}  negative folds {int((d < 0).sum())}/10")

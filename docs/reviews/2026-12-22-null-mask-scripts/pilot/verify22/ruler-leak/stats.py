import numpy as np, pandas as pd
from scipy.stats import t as tdist
from common import *

POP = {"pilot-null": "induced_column_wise"}

def cells(experiment, variant, seed, fold, population=None):
    L = ledger(experiment, variant, seed, fold)
    pop = population or POP.get(experiment, "induced")
    x = L[(L["population"] == pop) & (L["kind"] == "numerical") & L["column"].isin(MECH)]
    return pd.DataFrame({"row": x["row"].to_numpy(), "column": x["column"].to_numpy(), "actual": x["actual"].astype(float).to_numpy(), "imputed": x["imputed"].astype(float).to_numpy()})

def partner_missing(frame):
    scored = set(zip(frame["row"], frame["column"]))
    return np.array([(r, DRIVER[c]) in scored for r, c in zip(frame["row"], frame["column"])])

def rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))

def nb(d):
    d = np.asarray(d, float); n = len(d); m = d.mean()
    h = tdist.ppf(0.975, n - 1) * np.sqrt((1 / n + 0.25) * d.var(ddof=1))
    return m, m - h, m + h

def fmt(d):
    m, lo, hi = nb(d)
    return f"{np.expm1(m):+.1%} [{np.expm1(lo):+.1%}, {np.expm1(hi):+.1%}]"

def fold_logratio(get_a, get_b, variants, subset="all"):
    """get_x(variant, seed, fold) -> frame(row, column, actual, imputed). Returns dict[(draw, fold)] = log ratio."""
    out = {}
    for variant, seed in variants:
        for fold in range(1, 6):
            a, b = get_a(variant, seed, fold), get_b(variant, seed, fold)
            if a is None or b is None:
                continue
            m = a.merge(b, on=["row", "column"], suffixes=("_a", "_b"), validate="one_to_one")
            assert len(m) == len(a) == len(b) and np.allclose(m["actual_a"], m["actual_b"], atol=1e-6)
            pm = partner_missing(m)
            sel = {"all": np.ones(len(m), bool), "partner_missing": pm, "partner_seen": ~pm}[subset]
            out[(seed, fold)] = np.log(rmse((m["imputed_a"] - m["actual_a"])[sel]) / rmse((m["imputed_b"] - m["actual_b"])[sel]))
    return out

MECHV = [v for v in VARIANTS if "nsc2p0" in v[0]]
TWINV = [v for v in VARIANTS if "nsc0p0" in v[0]]

def contrast(name, get_a, get_b, draws=(21, 22), subsets=("all",)):
    mv = [v for v in MECHV if v[1] in draws]; tv = [v for v in TWINV if v[1] in draws]
    for s in subsets:
        dm = fold_logratio(get_a, get_b, mv, s); dt = fold_logratio(get_a, get_b, tv, s)
        keys = sorted(set(dm) & set(dt))
        line = f"{name} | {s} | n={len(dm)} mech {fmt(list(dm.values()))}"
        if dt:
            line += f" | twin {fmt(list(dt.values()))}"
        if len(keys) >= 2:
            line += f" | net {fmt([dm[k] - dt[k] for k in keys])}"
        print(line)

def L(experiment, population=None):
    def get(variant, seed, fold):
        try:
            return cells(experiment, variant, seed, fold, population)
        except (FileNotFoundError, AssertionError):
            return None
    return get

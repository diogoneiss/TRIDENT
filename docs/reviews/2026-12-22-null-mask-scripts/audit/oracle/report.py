import json, os, sys
from collections import defaultdict
import numpy as np
from scipy import stats

here = os.path.dirname(os.path.abspath(__file__))


def load(name):
    with open(os.path.join(here, f"res_{name}.json")) as fh:
        return json.load(fh)


def ci(v):
    v = np.asarray(v, float)
    m = v.mean()
    if len(v) < 2:
        return m, m, m
    h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return m, m - h, m + h


def rel_table(res, methods, base="hgb", title=""):
    groups = defaultdict(list)
    for r in res:
        groups[(r["mech"], r["slope"], r["pct"], r["skew"])].append(r)
    print(f"\n### {title} relative RMSE change vs {base} on truly missing test cells; mean [95% t-interval over seeds] (n seeds)")
    print("| mech | slope | rate | skew | " + base + " RMSE | " + base + " bias | " + " | ".join(methods) + " |")
    print("|---|---|---|---|---|---|" + "---|" * len(methods))
    for key in sorted(groups):
        rs = groups[key]
        row = [key[0], f"{key[1]:g}", f"{key[2]:g}", str(key[3]), f"{np.mean([r['rmse'][base] for r in rs]):.3f}",
               f"{np.mean([r['bias'][base] for r in rs]):+.3f}"]
        for m in methods:
            v = [r["rmse"][m] / r["rmse"][base] - 1 for r in rs if m in r["rmse"]]
            if not v:
                row.append("-")
                continue
            mean, lo, hi = ci(v)
            row.append(f"{mean:+.1%} [{lo:+.1%}, {hi:+.1%}]")
        print("| " + " | ".join(row) + " |")


def tier_table(res, methods, base="hgb"):
    groups = defaultdict(list)
    for r in res:
        groups[(r["mech"], r["slope"], r["pct"], r["skew"])].append(r)
    print("\n### by conditional-R2 tier of the column (full-context R2: low < 0.4, mid 0.4-0.7, high >= 0.7)")
    print("| mech | slope | rate | tier | " + " | ".join(methods) + " |")
    print("|---|---|---|---|" + "---|" * len(methods))
    for key in sorted(groups):
        if key[2] not in (0.2, 0.6):
            continue
        for tier in ("low", "mid", "high"):
            row = [key[0], f"{key[1]:g}", f"{key[2]:g}", tier]
            for m in methods:
                v = [r["rmse_tier"][f"{m}|{tier}"] / r["rmse_tier"][f"{base}|{tier}"] - 1 for r in groups[key]
                     if f"{m}|{tier}" in r["rmse_tier"]]
                row.append(f"{np.mean(v):+.1%}" if v else "-")
            print("| " + " | ".join(row) + " |")


def a_table(res, title):
    groups = defaultdict(list)
    for r in res:
        groups[(r["mech"], r["slope"], r["pct"], r["skew"])].append(r)
    print(f"\n### {title}: estimated slope a_hat against the probit fit on the true values (a_true), scaled units")
    print("| mech | slope | rate | skew | a_true mean | a_hat mean | a_hat sd over columns | a_hat min..max | share |a_hat| > 0.15 | "
          "per-seed mean a_hat min..max | resid skew mean |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for key in sorted(groups):
        at = np.array([c["a_true"] for r in groups[key] for c in r["cols"]])
        ah = np.array([c["a_hat"] for r in groups[key] for c in r["cols"]])
        sk = np.array([c["resid_skew"] for r in groups[key] for c in r["cols"]])
        ps = [np.mean([c["a_hat"] for c in r["cols"]]) for r in groups[key]]
        print(f"| {key[0]} | {key[1]:g} | {key[2]:g} | {key[3]} | {at.mean():+.3f} | {ah.mean():+.3f} | {ah.std():.3f} | "
              f"{ah.min():+.2f}..{ah.max():+.2f} | {np.mean(np.abs(ah) > 0.15):.0%} | {min(ps):+.3f}..{max(ps):+.3f} | {sk.mean():+.2f} |")


def skew_split(res):
    """Per column type in the skewed tables: relative MSE change of est_ab... not stored per column; use a_hat only."""
    groups = defaultdict(list)
    for r in res:
        groups[(r["mech"], r["pct"])].append(r)
    print("\n### skewed tables: a_hat by column type (odd columns lognormal, even Gaussian)")
    print("| mech | rate | type | a_true mean | a_hat mean | a_hat sd | resid skew |")
    print("|---|---|---|---|---|---|---|")
    for key in sorted(groups):
        for name, par in (("gaussian", 0), ("lognormal", 1)):
            cs = [c for r in groups[key] for c in r["cols"] if c["col"] % 2 == par]
            print(f"| {key[0]} | {key[1]:g} | {name} | {np.mean([c['a_true'] for c in cs]):+.3f} | {np.mean([c['a_hat'] for c in cs]):+.3f} | "
                  f"{np.std([c['a_hat'] for c in cs]):.3f} | {np.mean([c['resid_skew'] for c in cs]):+.2f} |")


M3 = ["mean", "naive", "oracle_ab", "est_ab", "est_pat", "const", "lim_sel", "mar_ideal", "bayes"]
main = load("main")
rel_table(main, M3, title="MAIN (Gaussian tables).")
tier_table(main, ["oracle_ab", "est_ab", "const", "bayes"])
a_table(main, "MAIN")
# Bayes against the population limit of the MAR-trained regressor: the pure mechanism-knowledge ceiling
rel_table(main, ["bayes", "mar_ideal"], base="lim_sel", title="MAIN, population level.")
dial = load("dial")
rel_table(dial, M3, title="DIAL (probit slopes at 60%, cross slope 2).")
a_table(dial, "DIAL")
rel_table(dial, ["bayes", "mar_ideal"], base="lim_sel", title="DIAL, population level.")
skew = load("skew")
rel_table(skew, M3, title="SKEW (odd columns lognormal).")
a_table(skew, "SKEW")
skew_split(skew)
item4 = load("item4")
rel_table(item4, ["nanaware", "pihat_in", "ipw_hat", "ipw_true", "hgb", "oracle_ab", "est_ab", "bayes"], base="blind",
          title="ITEM 4 (single fits).")
groups = defaultdict(list)
for r in item4:
    groups[(r["mech"], r["slope"], r["pct"])].append(r)
print("\n| mech | slope | rate | corr(pi_hat, M) | ESS share ipw_hat | ESS share ipw_true |")
print("|---|---|---|---|---|---|")
for key in sorted(groups):
    cs = [c for r in groups[key] for c in r["cols"]]
    print(f"| {key[0]} | {key[1]:g} | {key[2]:g} | {np.mean([c['pihat_auc_like'] for c in cs]):+.3f} | {np.mean([c['ess_hat'] for c in cs]):.2f} | {np.mean([c['ess_true'] for c in cs]):.2f} |")

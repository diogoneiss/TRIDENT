import numpy as np, pandas as pd
from common import *

for variant, seed in VARIANTS:
    cf, vf = load(variant)
    feats = [c for c in cf.columns if c != "class"]
    assert list(cf.columns) == list(vf.columns) and len(cf) == len(vf) == 5000
    assert (cf["class"] == vf["class"]).all() and vf["class"].notna().all(), "class differs"
    C = cf[feats].to_numpy(float); V = vf[feats].to_numpy(float); G = np.isnan(V)
    assert not np.isnan(C).any()
    assert np.array_equal(V[~G], C[~G]), "variant observed != complete"
    print(f"\n== {variant} seed {seed}: gap rate per column", dict(zip(feats, G.mean(0).round(3))), "rows with no observed cell:", int(G.all(1).sum()))
    folds = my_folds(vf["class"].to_numpy(), seed)
    alltest = np.concatenate([f[2] for f in folds]); assert len(set(alltest)) == 5000
    for fi, (tr, va, te) in enumerate(folds, 1):
        assert (len(tr), len(va), len(te)) == (3500, 500, 1000), (len(tr), len(va), len(te))
        assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
        assert (np.diff(te) > 0).all()
        b2 = ledger("pilot-b2", variant, seed, fi); nu = ledger("pilot-null", variant, seed, fi)
        c5 = ledger("pilot-chain5", variant, seed, fi); b0t = ledger("pilot-b0t", variant, seed, fi)
        sets = {}
        for name, L, pop in (("b2", b2, "induced"), ("null", nu, "induced_column_wise"), ("null_head", nu, "induced"), ("chain5", c5, "induced"), ("b0t", b0t, "induced")):
            x = L[(L["population"] == pop) & (L["kind"] == "numerical")]
            x = x.assign(actual=x["actual"].astype(float), imputed=x["imputed"].astype(float)).sort_values(["column", "row"]).reset_index(drop=True)
            sets[name] = x
        ref = sets["b2"]
        # every numerical induced cell of b2: truth equals complete table at derived row, and is a gap in variant
        ar = te[ref["row"].to_numpy()]; ac = np.array([feats.index(c) for c in ref["column"]])
        tru = ref["actual_original_units"].astype(float).to_numpy()
        assert np.allclose(C[ar, ac], tru, rtol=1e-9, atol=1e-12), "truth mismatch"
        assert G[ar, ac].all()
        numcols = sorted(ref["column"].unique())
        # gap count of the test rows per column == ledger count
        for c in numcols:
            assert int(G[te, feats.index(c)].sum()) == int((ref["column"] == c).sum()), c
        # exact set equality of cells: test-row gaps vs ledger
        want = {(int(r), feats[j]) for r, j in zip(*np.nonzero(G[te])) if feats[j] in numcols}
        got = set(zip(ref["row"], ref["column"]))
        assert want == got
        for name in ("null", "null_head", "chain5", "b0t"):
            x = sets[name]
            assert len(x) == len(ref) and (x["row"].to_numpy() == ref["row"].to_numpy()).all() and (x["column"].to_numpy() == ref["column"].to_numpy()).all(), name
            d = np.abs(x["actual"].to_numpy() - ref["actual"].to_numpy()).max()
            assert d < 1e-6, (name, d)
        # wrong-fold control: would the truth check pass with seed+1 folds? (discriminating power)
        wrong = my_folds(vf["class"].to_numpy(), seed + 1)[fi - 1][2]
        ok_wrong = np.allclose(C[wrong[ref["row"].to_numpy()], ac], tru, rtol=1e-9, atol=1e-12)
        # unit check: mean/std on 3500 train rows' observed values; alternatives
        obs = np.where(G, np.nan, C)
        sc = ref["actual"].to_numpy()
        res = {}
        for label, rows in (("train3500", tr), ("train+val4000", np.concatenate([tr, va])), ("all5000", np.arange(5000))):
            worst = 0.0
            for c in numcols:
                j = feats.index(c); m = ref["column"].to_numpy() == c
                mu, sd = np.nanmean(obs[rows, j]), np.nanstd(obs[rows, j])
                worst = max(worst, np.abs((tru[m] - mu) / sd - sc[m]).max())
            res[label] = worst
        # complete-table (leaky) scaler on train rows
        worst = 0.0
        for c in numcols:
            j = feats.index(c); m = ref["column"].to_numpy() == c
            worst = max(worst, np.abs((tru[m] - C[tr, j].mean()) / C[tr, j].std() - sc[m]).max())
        res["train3500_complete_values"] = worst
        mech = ref["column"].isin(MECH).sum()
        print(f" fold {fi}: 3500/500/1000 ok; numerical induced cells {len(ref)} (mechanism cols {mech}); numeric cols {numcols}; cells identical in b2/null(cw)/null(headline)/chain5/b0t; wrong-seed folds pass truth check: {ok_wrong}; max |unit err|: " + ", ".join(f"{k}={v:.2e}" for k, v in res.items()))
print("\nALL ASSERTIONS PASSED")

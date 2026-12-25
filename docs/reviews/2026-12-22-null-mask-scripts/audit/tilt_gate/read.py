import sys, numpy as np, pandas as pd
df = pd.read_csv(sys.argv[1])
df["d_mu"] = df.ll_base - df.ll_mu      # OOF gain of mu0-only over base rate (nats/row)
df["d_ctx"] = df.ll_mu - df.ll_ctx      # OOF gain of full context over mu0-only
def score(g, pick):
    out = []
    for (s, f), h in g.groupby(["seed", "fold"]):
        n = h.n.sum()
        use = pick(h)
        sse = np.where(use, h.sse_tilt, h.sse_hgb).sum(); sae = np.where(use, h.sae_tilt, h.sae_hgb).sum(); se = np.where(use, h.se_tilt, h.se_hgb).sum()
        out.append((np.sqrt(sse / h.sse_hgb.sum()) - 1, sae / h.sae_hgb.sum() - 1, se / n, h.se_hgb.sum() / n, use.mean()))
    o = np.array(out)
    return f"rmse {np.median(o[:,0]):+.2%} (mean {o[:,0].mean():+.2%}, max {o[:,0].max():+.2%}) mae {np.median(o[:,1]):+.2%} bias {o[:,2].mean():+.3f} (hgb {o[:,3].mean():+.3f}) on {o[:,4].mean():.0%} cols"
gates = {
 "ungated": lambda h: np.ones(len(h), bool),
 "LR>10.8": lambda h: (h.lr > 10.8).to_numpy(),
 "LR>10.8 & ess>.2": lambda h: ((h.lr > 10.8) & (h.ess > 0.2)).to_numpy(),
 "LR & d_ctx<0.01": lambda h: ((h.lr > 10.8) & (h.d_ctx < 0.01)).to_numpy(),
 "LR & d_ctx<0.02": lambda h: ((h.lr > 10.8) & (h.d_ctx < 0.02)).to_numpy(),
 "LR & d_ctx<d_mu": lambda h: ((h.lr > 10.8) & (h.d_ctx < h.d_mu)).to_numpy(),
 "LR & d_ctx<0.5d_mu": lambda h: ((h.lr > 10.8) & (h.d_ctx < 0.5 * h.d_mu)).to_numpy(),
 "LR & b>0?no; d_ctx<0.5d_mu & ess>.2": lambda h: ((h.lr > 10.8) & (h.d_ctx < 0.5 * h.d_mu) & (h.ess > 0.2)).to_numpy(),
}
for v, g in df.groupby("variant"):
    print(f"\n## {v}: b median {g.b.median():+.3f} IQR [{g.b.quantile(.25):+.3f},{g.b.quantile(.75):+.3f}]; LR>10.8 on {np.mean(g.lr>10.8):.0%}; d_mu median {g.d_mu.median():+.4f}; d_ctx median {g.d_ctx.median():+.4f} [{g.d_ctx.quantile(.1):+.4f},{g.d_ctx.quantile(.9):+.4f}]; ess median {g.ess.median():.2f}")
    cc = []
    for (s, f), h in g.groupby(["seed", "fold"]):
        cc.append(np.sqrt(h.sse_const.sum() / h.sse_hgb.sum()) - 1)
    print(f"   const (truth) rmse median {np.median(cc):+.2%}; hgb/mean rmse {np.sqrt(g.sse_hgb.sum()/g.mean_sse.sum()):.3f}")
    for name, pick in gates.items():
        print(f"   {name:38s} {score(g, pick)}")

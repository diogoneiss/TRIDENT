import sys
import numpy as np, pandas as pd
f = pd.read_csv(sys.argv[1]).sample(15000, random_state=0)
X = f.drop(columns=["class", "day"])
names = list(X.columns)
print(names, len(X))
Z = ((X - X.mean()) / X.std(ddof=0)).to_numpy()
d = Z.shape[1]
def partial(a, b):
    rest = [c for c in range(d) if c not in (a, b)]
    A = np.column_stack([np.ones(len(Z)), Z[:, rest]])
    ra = Z[:, a] - A @ np.linalg.lstsq(A, Z[:, a], rcond=None)[0]
    rb = Z[:, b] - A @ np.linalg.lstsq(A, Z[:, b], rcond=None)[0]
    return np.corrcoef(ra, rb)[0, 1], ra.std()
print("pearson / partial (residual-on-residual) for every pair, sorted by |partial|:")
rows = []
for a in range(d):
    for b in range(a + 1, d):
        pc, _ = partial(a, b)
        rows.append((abs(pc), names[a], names[b], np.corrcoef(Z[:, a], Z[:, b])[0, 1], pc))
for r in sorted(rows, reverse=True):
    print(f"  {r[1]:>10} {r[2]:>10} pearson {r[3]:+.3f} partial {r[4]:+.3f}")
print("largest single-value share:", {n: round(float(X[n].value_counts(normalize=True).iloc[0]), 3) for n in names})

"""Partial correlations of electricity's numerical columns on the FULL table (elec_dep.py used a 15,000-row sample), on all
rows and only on the rows outside the start-of-series regime, where transfer, vicprice and vicdemand each hold one value.
Fixes the dependent pairs of the audit's 5.3 before any server variant is drawn.

    python elec_dep_full.py datasets/processed_datasets/electricity/electricity_00nan.csv
"""
import sys

import numpy as np
import pandas as pd

frame = pd.read_csv(sys.argv[1])
X = frame.drop(columns=["class", "day"])
names = list(X.columns)
mass = ["transfer", "vicprice", "vicdemand"]
at_mode = pd.DataFrame({name: X[name] == X[name].mode()[0] for name in mass})


def partials(rows: pd.DataFrame) -> dict[tuple[str, str], float]:
    kept = [name for name in names if rows[name].std() > 0]
    inverse = np.linalg.inv(np.corrcoef(rows[kept].to_numpy(dtype=float), rowvar=False))
    scale = np.sqrt(np.outer(np.diag(inverse), np.diag(inverse)))
    return {(a, b): float(-inverse[i, j] / scale[i, j]) for i, a in enumerate(kept) for j, b in enumerate(kept) if i < j}


regime = at_mode.all(axis=1)
print(f"{len(X)} rows; share at the mode: {at_mode.mean().round(3).to_dict()}; all three at once: {regime.mean():.3f}")
everything, varying = partials(X), partials(X[~regime])
print(f"{'pair':<24}{'all rows':>10}{'varying':>10}   (varying = the {int((~regime).sum())} rows outside the regime)")
for pair in sorted(everything, key=lambda p: -abs(varying[p])):
    print(f"{pair[0] + ':' + pair[1]:<24}{everything[pair]:>+10.3f}{varying[pair]:>+10.3f}")

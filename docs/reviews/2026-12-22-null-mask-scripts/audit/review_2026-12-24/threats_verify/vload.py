"""Independent loader (verifier): raw ledgers -> cells, keeping original units. Read-only on the repo."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(sys.argv[1]); OUT = sys.argv[2]
RUNS, DATA = ROOT / "runs", ROOT / "data" / "elec5kp"
drivers = json.loads((DATA / "elec5kp_nsc2p0_s21_60nan.nsc.json").read_text())["drivers"]
print("drivers", drivers)
ARMS = {"b2": ("pilot-b2", "induced"), "null": ("pilot-null", "induced_column_wise"), "chain5": ("pilot-chain5", "induced"), "b0t": ("pilot-b0t", "induced")}
out = []
for slope in ("2p0", "0p0"):
    for d in (21, 22):
        v = f"elec5kp_nsc{slope}_s{d}_60nan"
        for fold in range(1, 6):
            base = None
            for arm, (exp, pop) in ARMS.items():
                rd = sorted((RUNS / exp / f"{v}_s{d}" / "results" / v).iterdir())
                assert len(rd) == 1
                c = pd.read_csv(rd[0] / "imputation" / f"imputation_fold_{fold}_cells.csv")
                c = c[(c.population == pop) & c.column.isin(list(drivers))]
                assert (c.kind == "numerical").all()
                keep = ["row", "column", "actual", "imputed"] + (["actual_original_units"] if arm == "b2" else [])
                c = c[keep].rename(columns={k: f"{k}_{arm}" for k in keep[2:]})
                base = c if base is None else base.merge(c, on=["row", "column"], how="outer", validate="one_to_one")
            assert not base.isna().any().any()
            base["slope"], base["draw"], base["fold"] = slope, d, fold
            out.append(base)
cells = pd.concat(out, ignore_index=True)
for a in ARMS:
    assert np.allclose(cells.actual_b2, cells[f"actual_{a}"], atol=1e-6), a
    cells[f"e_{a}"] = cells[f"imputed_{a}"] - cells["actual_b2"]
cells["actual"] = cells.actual_b2; cells["orig"] = cells.actual_original_units_b2
key = set(zip(cells.slope, cells.draw, cells.fold, cells.row, cells.column))
cells["pm"] = [(s, d, f, r, drivers[c]) in key for s, d, f, r, c in zip(cells.slope, cells.draw, cells.fold, cells.row, cells.column)]
cells.to_pickle(OUT)
print(len(cells), cells.groupby(["slope", "draw"]).size().to_dict(), cells.groupby("slope").pm.mean().to_dict())

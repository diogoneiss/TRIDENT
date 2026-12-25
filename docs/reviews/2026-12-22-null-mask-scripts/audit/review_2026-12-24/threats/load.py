"""Load every scored mechanism-column cell of the four arms into one parquet-like pickle (read-only on the repo)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

ROOT = Path("results/explore-pilots-2026-12-22"); RUNS, DATA = ROOT / "runs", ROOT / "data" / "elec5kp"
OUT = Path(sys.argv[1])
DRIVERS = json.loads((DATA / "elec5kp_nsc2p0_s21_60nan.nsc.json").read_text())["drivers"]
MECH = list(DRIVERS)
complete = pd.read_csv(DATA / "elec5kp_00nan.csv")
enc = LabelEncoder().fit_transform(complete["class"].to_numpy())
ARMS = {"b2": ("pilot-b2", "induced"), "null": ("pilot-null", "induced_column_wise"), "chain5": ("pilot-chain5", "induced"), "b0t": ("pilot-b0t", "induced")}
frames = []
for slope in ("2p0", "0p0"):
    for d in (21, 22):
        v = f"elec5kp_nsc{slope}_s{d}_60nan"
        tests = [te for _, te in StratifiedKFold(5, shuffle=True, random_state=d).split(np.zeros(5000), enc)]
        for fold in range(1, 6):
            base = None
            for arm, (exp, pop) in ARMS.items():
                runs = list((RUNS / exp / f"{v}_s{d}" / "results" / v).iterdir())
                assert len(runs) == 1, runs
                c = pd.read_csv(runs[0] / "imputation" / f"imputation_fold_{fold}_cells.csv")
                c = c[(c.population == pop) & (c.kind == "numerical") & c.column.isin(MECH)][["row", "column", "actual", "imputed"]]
                c = c.rename(columns={"imputed": f"imp_{arm}", "actual": f"act_{arm}"})
                base = c if base is None else base.merge(c, on=["row", "column"], how="outer", validate="one_to_one")
            assert not base.isna().any().any(), (v, fold)
            for arm in ARMS:
                assert np.allclose(base["act_b2"], base[f"act_{arm}"], atol=1e-6)
            base["actual"] = base["act_b2"]
            base = base.drop(columns=[f"act_{a}" for a in ARMS])
            base["trow"] = tests[fold - 1][base["row"].to_numpy()]
            # truth check against the complete table: standardised actual must be an affine map of the table value per column
            for col in MECH:
                m = base.column == col
                r = np.corrcoef(base.loc[m, "actual"], complete[col].to_numpy()[base.loc[m, "trow"]])[0, 1]
                assert r > 0.999999, (v, fold, col, r)
            scored = set(zip(base["row"], base["column"]))
            base["pm"] = [(r, DRIVERS[c]) in scored for r, c in zip(base["row"], base["column"])]
            base["slope"], base["draw"], base["fold"] = slope, d, fold
            frames.append(base)
cells = pd.concat(frames, ignore_index=True)
for arm in ARMS:
    cells[f"e_{arm}"] = cells[f"imp_{arm}"] - cells["actual"]
cells.to_pickle(OUT)
print(cells.groupby(["slope", "draw"]).size(), cells.groupby("slope").pm.mean())

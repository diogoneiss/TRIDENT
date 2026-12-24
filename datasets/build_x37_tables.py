"""X37, stage 2: builds the eight chosen tables (``x37_tables.json``) like every other table.

    uv run --python 3.11 python datasets/build_x37_tables.py <dir>     # ARFFs in <dir> (md5 checked, downloaded if absent)

Writes <dir>/<base>.csv (not tracked: this script rebuilds it), categorical_columns/<base>.txt, the split and the variants at 00/20/40/60/80nan (``generate_splits.py``'s
own functions and seed), ``<base>_marf_60nan`` (``generate_mar_family.py``'s mechanism, seed 4060 and checks) and, on the numerical
tables, ``<base>_probit_60nan`` (``generate_mnar.py``'s). OpenML's names become ``BASE``'s: a variant's table is what precedes its first underscore. A True/False
column is written yes/no, since pandas would read it as boolean. No row or column is dropped. ``x37_build.json`` records shapes,
repeated rows, constant columns and hashes. An existing file is never replaced by a different one.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

import generate_mar_family as mar
import generate_mnar as mnar
import generate_splits as g
from select_new_tables import API, _get

HERE = Path(__file__).resolve().parent
BASE = {"satimage": "satimage", "hazelnut-spread-contaminant-detection": "hazelnut", "GesturePhaseSegmentationProcessed": "gesture-phase",
        "taiwanese_bankruptcy_prediction": "taiwan-bankruptcy", "E-CommereShippingData": "ecommerce-shipping",
        "Bank_Customer_Churn": "bank-churn", "Is-this-a-good-customer": "good-customer", "online_shoppers_intention": "online-shoppers"}


def write(path: Path, text: str) -> str:
    if path.exists():
        assert path.read_text() == text, f"{path} exists and differs"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def load(p: dict, directory: Path) -> tuple[pd.DataFrame, list[str]]:
    description = json.loads(_get(f"{API}/data/{p['did']}"))["data_set_description"]
    path = directory / f"{p['did']}.arff"
    if not path.exists():
        path.write_bytes(_get(description["url"]))
    assert hashlib.md5(path.read_bytes()).hexdigest() == description["md5_checksum"], f"{path} is not OpenML's file"
    data, meta = arff.loadarff(path)
    df, target = pd.DataFrame(data), description["default_target_attribute"]
    nominal = [n for n, t in zip(meta.names(), meta.types()) if t == "nominal"]
    for column in nominal:
        df[column] = df[column].str.decode("utf-8")
        if set(df[column]) <= {"True", "False"}:
            df[column] = df[column].map({"True": "yes", "False": "no"})
    categorical = [n for n in nominal if n != target]
    assert target in nominal and not df.isna().any().any() and not (df[nominal] == "?").any().any(), p["name"]
    assert (len(df), df.shape[1] - 1 - len(categorical), len(categorical)) == (p["rows"], p["numerical"], p["categorical"]), (p["name"], df.shape)
    assert not any("," in c or c != c.strip() for c in df.columns) and g.TARGET_COLUMN not in df.columns.drop(target), p["name"]
    df = df.rename(columns={target: g.TARGET_COLUMN})
    return df[[c for c in df.columns if c != g.TARGET_COLUMN] + [g.TARGET_COLUMN]], categorical


def main(directory: Path) -> None:
    record = json.loads((HERE / "x37_tables.json").read_text())
    built = {}
    for s, order in record["order"].items():
        for p in [p for p in order if p["name"] in record["chosen"][s]]:
            base, (df, categorical) = BASE[p["name"]], load(p, directory)
            root, hashes = HERE / "processed_datasets", {}
            raw = directory / f"{base}.csv"
            write(raw, df.to_csv(index=False))
            if categorical:
                write(HERE / "categorical_columns" / f"{base}.txt", ",".join(categorical))
            df = pd.read_csv(raw)
            split = g.stratified_split_indices(df, g.TARGET_COLUMN)
            hashes[f"splits/{base}_split.json"] = write(root / "splits" / f"{base}_split.json", json.dumps(split, indent=4))
            for pct in (0.0, *g.NAN_PERCENTAGES):
                holed = g.inject_nans(df, pct, g.TARGET_COLUMN, seed=g.RANDOM_SEED + int(pct * 100))
                assert holed is not None
                name = f"{base}/{base}_{int(pct * 100):02d}nan.csv"
                hashes[name] = write(root / name, holed.to_csv(index=False))
            complete = pd.read_csv(root / base / f"{base}_00nan.csv")
            family, _, drivers, shifts, control = mar.family(complete, set(categorical), 0.6, (mar.SLOPE,))
            shift = float(np.mean(shifts[mar.SLOPE]))
            assert shift >= mar.MIN_SHIFT and abs(float(np.mean(control))) < mar.MAX_CONTROL_SHIFT, f"{base}: MAR shift {shift}"
            others = {f"{base}_marf_60nan": family[mar.SLOPE]}
            if not categorical:
                others[f"{base}_probit_60nan"] = mnar.tilted(complete, 0.6, slope=mnar.SLOPE)
            for name, holed in others.items():
                seen = holed.notna().to_numpy()
                assert (holed.to_numpy()[seen] == complete.to_numpy()[seen]).all(), f"{name}: an observed cell moved"
                hashes[f"{base}/{name}.csv"] = write(root / base / f"{name}.csv", holed.to_csv(index=False))
            features = df.drop(columns=[g.TARGET_COLUMN])
            built[base] = {
                "did": p["did"], "openml_name": p["name"], "stratum": s, "rows": len(df), "numerical": p["numerical"], "categorical": len(categorical),
                "classes": {str(k): int(v) for k, v in df[g.TARGET_COLUMN].value_counts().items()},
                "rows_with_a_twin": round(float(features.duplicated(keep=False).mean()), 4),
                "mar_drivers": len(drivers), "mar_shift": round(shift, 3),
                "constant_columns": [c for c in features if features[c].nunique() == 1],
                "columns_mostly_one_value": [c for c in features if features[c].value_counts(normalize=True).iloc[0] >= 0.99],
                "largest_abs_z": round(float(np.nanmax(np.abs((n := features.drop(columns=categorical)).sub(n.mean()).div(n.std().replace(0, 1)).to_numpy()))), 1),
                "sha256": hashes}
            print(base, {k: v for k, v in built[base].items() if k != "sha256"}, flush=True)
    (HERE / "x37_build.json").write_text(json.dumps(built, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1])) if len(sys.argv) == 2 else sys.exit(__doc__)

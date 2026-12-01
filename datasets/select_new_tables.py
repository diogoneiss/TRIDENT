"""E197's tables (docs/tickets/imputation-protocol/86): three OpenML-CC18 tables never run, chosen by the ticket's
rule from OpenML's metadata alone, then built like every other table.

    uv run --python 3.11 python datasets/select_new_tables.py select          # metadata -> datasets/new_tables.json, prints the whole pool
    uv run --python 3.11 python datasets/select_new_tables.py build <dir>     # ARFFs into <dir> (md5 checked) -> datasets_raw, categorical_columns, variants
    uv run --python 3.11 python datasets/select_new_tables.py build <dir> S=2 C=2   # only the named strata, each at that position of its order

``select`` reads no table, only the suite's list and each dataset's qualities. ``build`` removes no row and no
column the metadata counts (E200's ``splice`` loses the instance name OpenML marks to ignore and does not count as a
feature); it refuses a table with a missing value. Run from ``datasets/``'s parent or anywhere: paths are the file's.
"""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import arff

import generate_splits as g

HERE = Path(__file__).resolve().parent
API = "https://www.openml.org/api/v1/json"
SUITE = 99  # OpenML-CC18
ORDER_SEED = 20261130
EXCLUDED = {"kr-vs-kp", "spambase", "credit-g", "vehicle", "qsar-biodeg", "kc2", "pendigits", "letter", "electricity",
            "gas-drift", "nomao", "kc1", "pc1", "pc3", "pc4", "jm1"}
RECORD = HERE / "new_tables.json"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=120) as response:
        return bytes(response.read())


def stratum(rows: int, categorical: int) -> str | None:
    if categorical >= 3:
        return "C"
    if categorical == 0:
        return "S" if rows <= 2000 else "M"
    return None


def eligible(name: str, q: dict[str, float]) -> str:
    """'' when eligible, else the first rule that fails."""
    if name in EXCLUDED:
        return "in the repository or of kc2's family"
    if q["NumberOfMissingValues"] != 0:
        return "missing values"
    if not 500 <= q["NumberOfInstances"] <= 6000:
        return "rows"
    if not 8 <= q["NumberOfFeatures"] - 1 <= 60:
        return "features"
    if q["MinorityClassSize"] < 20:
        return "smallest class"
    return ""


def select() -> None:
    ids = sorted(int(i) for i in json.loads(_get(f"{API}/study/{SUITE}"))["study"]["data"]["data_id"])
    listed = json.loads(_get(f"{API}/data/list/data_id/{','.join(map(str, ids))}/limit/1000"))["data"]["dataset"]
    assert sorted(int(d["did"]) for d in listed) == ids, "the listing does not cover the suite"
    pool = []
    for d in sorted(listed, key=lambda d: int(d["did"])):
        q = {x["name"]: float(x["value"]) for x in d["quality"]}
        why = eligible(d["name"], q)
        categorical = int(q["NumberOfSymbolicFeatures"]) - 1  # the label is nominal
        pool.append({"did": int(d["did"]), "name": d["name"], "rows": int(q["NumberOfInstances"]), "features": int(q["NumberOfFeatures"]) - 1,
                     "categorical": categorical, "classes": int(q["NumberOfClasses"]), "smallest_class": int(q["MinorityClassSize"]),
                     "missing": int(q["NumberOfMissingValues"]), "refused": why,
                     "stratum": None if why else stratum(int(q["NumberOfInstances"]), categorical)})
    candidates = [p for p in pool if not p["refused"]]
    order = [candidates[i] for i in np.random.default_rng(ORDER_SEED).permutation(len(candidates))]
    for p in pool:
        print(f"{p['did']:>6} {p['name']:<40} rows {p['rows']:>6} features {p['features']:>4} categorical {p['categorical']:>3} "
              f"classes {p['classes']:>3} -> {p['refused'] or 'eligible, stratum ' + str(p['stratum'])}")
    print(f"\n{len(pool)} datasets in the suite, {len(candidates)} eligible; the order (seed {ORDER_SEED}):")
    print(", ".join(f"{p['name']}[{p['stratum']}]" for p in order))
    chosen = {s: [p for p in order if p["stratum"] == s] for s in "SMC"}
    for s in "SMC":
        print(f"stratum {s}: " + ", ".join(p["name"] for p in chosen[s]) + (" (first is selected)" if chosen[s] else " EMPTY"))
    RECORD.write_text(json.dumps({"suite": SUITE, "order_seed": ORDER_SEED, "strata": chosen}, indent=1) + "\n")


def build(directory: Path, picks: dict[str, int]) -> None:
    """``picks``: stratum -> position in its order; with none, the first of every stratum."""
    record = json.loads(RECORD.read_text())
    for s in picks or "SMC":
        p = record["strata"][s][picks.get(s, 0)]
        description = json.loads(_get(f"{API}/data/{p['did']}"))["data_set_description"]
        path = directory / f"{p['name']}.arff"
        if not path.exists():
            path.write_bytes(_get(description["url"]))
        assert hashlib.md5(path.read_bytes()).hexdigest() == description["md5_checksum"], f"{path} is not OpenML's file"
        data, meta = arff.loadarff(path)
        df = pd.DataFrame(data)
        target = description["default_target_attribute"]
        nominal = [n for n, t in zip(meta.names(), meta.types()) if t == "nominal"]
        ignored = description.get("ignore_attribute") or []
        if df.shape[1] > p["features"] + 1:  # a column OpenML marks to ignore and its feature count leaves out (splice's instance name)
            ignored = [ignored] if isinstance(ignored, str) else list(ignored)
            df, nominal = df.drop(columns=ignored), [n for n in nominal if n not in ignored]
            print(f"{p['name']}: dropped {ignored}, outside the metadata's {p['features']} features")
        for column in nominal:
            df[column] = df[column].str.decode("utf-8")
        assert target in nominal and not df.isna().any().any() and not (df[nominal] == "?").any().any(), p["name"]
        df = df.rename(columns={target: g.TARGET_COLUMN})
        df = df[[c for c in df.columns if c != g.TARGET_COLUMN] + [g.TARGET_COLUMN]]
        categorical = [n for n in nominal if n != target]
        assert df.shape == (p["rows"], p["features"] + 1) and len(categorical) == p["categorical"], (p["name"], df.shape, len(categorical))
        base = p["name"]
        if categorical:
            (HERE / "categorical_columns" / f"{base}.txt").write_text(",".join(categorical))
        df.to_csv(HERE / "datasets_raw" / f"{base}.csv", index=False)
        df = pd.read_csv(HERE / "datasets_raw" / f"{base}.csv")
        root = HERE / "processed_datasets"
        (root / base).mkdir(parents=True, exist_ok=True)
        (root / "splits" / f"{base}_split.json").write_text(json.dumps(g.stratified_split_indices(df, g.TARGET_COLUMN), indent=4))
        df.to_csv(root / base / f"{base}_00nan.csv", index=False)
        for pct in g.NAN_PERCENTAGES:
            holed = g.inject_nans(df, pct, g.TARGET_COLUMN, seed=g.RANDOM_SEED + int(pct * 100))
            assert holed is not None
            holed.to_csv(root / base / f"{base}_{int(pct * 100):02d}nan.csv", index=False)
        features = df.drop(columns=[g.TARGET_COLUMN])
        twins = float(features.duplicated(keep=False).mean())
        constant = [c for c in features.columns if features[c].nunique() == 1]
        print(f"{s} {base} (OpenML {p['did']}): {df.shape}, categorical {len(categorical)}, classes {df[g.TARGET_COLUMN].value_counts().to_dict()}, "
              f"rows with a twin {twins:.1%}, constant columns {constant}")
        for f in sorted((root / base).glob("*.csv")) + [HERE / "datasets_raw" / f"{base}.csv"]:
            print(f"  sha256 {hashlib.sha256(f.read_bytes()).hexdigest()[:16]}  {f.relative_to(HERE)}")


if __name__ == "__main__":
    if sys.argv[1:] == ["select"]:
        select()
    elif len(sys.argv) >= 3 and sys.argv[1] == "build":
        build(Path(sys.argv[2]), {a.split("=")[0]: int(a.split("=")[1]) for a in sys.argv[3:]})
    else:
        sys.exit(__doc__)

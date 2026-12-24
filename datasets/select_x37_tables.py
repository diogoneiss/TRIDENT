"""X37, stage 1: eight tables no TRIDENT run has read, chosen from OpenML's metadata alone (no table is downloaded).

    uv run --python 3.11 python datasets/select_x37_tables.py        # prints the pool and the draw, writes datasets/x37_tables.json

Pool: OpenML-CC18 (study 99) and TabArena-v0.1 (study 457). A table is eligible when, in this order:
  1. it is not one already used, nor another version, a source sibling or a subset of one (``USED``, ``SIBLINGS``);
  2. it is a classification task, its smallest class with at least 20 rows (E197's rule);
  3. 500 <= rows <= 20,000 and 8 <= features <= 100, the label apart;
  4. no missing value, declared or written as a level (``HIDDEN``) or as a code in the source's documentation (``CODED``);
  5. no row identifier and no free text: no column named as an ID, no non-numerical column of more than 50 levels;
  6. purely numerical (stratum N, no nominal column) or with at least 3 categorical ones (stratum C, E197's rule);
  7. of two tables of one family in the pool, the lower OpenML ID (``FAMILY``).
Draw: each stratum sorted by OpenML ID, permuted by ``default_rng(SEED)`` (N first, then C), its first four taken. The rest of
each order is the reserve list, used in order if a table fails when it is built or is withdrawn (``WITHDRAWN``, after the draw).
"""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from select_new_tables import API, _get

SUITES = {99: "OpenML-CC18", 457: "TabArena-v0.1"}
SEED = 20261224
PER_STRATUM = 4
RECORD = Path(__file__).resolve().parent / "x37_tables.json"
USED = {"kr-vs-kp", "spambase", "credit-g", "vehicle", "qsar-biodeg", "kc2", "pendigits", "letter", "electricity",  # the original nine
        "climate-model-simulation-crashes", "mfeat-zernike", "diabetes", "steel-plates-fault", "wdbc", "wall-robot-navigation", "segment",
        "texture", "tic-tac-toe", "cmc", "splice", "churn", "gas-drift", "nomao"}  # Block 1, then the two large ones; MIMIC is not on OpenML
SIBLINGS = {"kc1": "NASA MDP, as kc2", "pc1": "NASA MDP, as kc2", "pc3": "NASA MDP, as kc2", "pc4": "NASA MDP, as kc2", "jm1": "NASA MDP, as kc2",
            **{f"mfeat-{v}": "the digits of mfeat-zernike" for v in ("factors", "fourier", "karhunen", "morphological", "pixel")}}
CODED = {"heloc": "FICO's data dictionary codes missing as -7, -8 and -9"}
HIDDEN = {"?", "unknown", "na", "n/a", "nan", "none", "missing", "null", ""}
FAMILY = {"website_phishing": "PhishingWebsites"}
WITHDRAWN = {"PhishingWebsites": "by the user on 2026-12-24, after the draw and before any download; many repeated rows were expected",
             "first-order-theorem-proving": "by the user on 2026-12-24, after it was built and before any registered run; 17.3% repeated rows"}
ID = re.compile(r"(^|_)id$|(?<=[a-z])ID$")


def levels(column: dict) -> list[str]:
    value = column.get("nominal_value", [])
    return [str(v) for v in (value if isinstance(value, list) else [value])]


def first_refusal(name: str, q: dict[str, float]) -> str:
    """The first of rules 1 to 3 and the declared part of 4 that fails, else ''."""
    if name in USED or name in SIBLINGS:
        return "used: " + SIBLINGS.get(name, "itself or another version")
    if q.get("NumberOfClasses", 0) < 2:
        return "regression"
    if q["MinorityClassSize"] < 20:
        return "smallest class"
    if not 500 <= q["NumberOfInstances"] <= 20_000:
        return "rows"
    if not 8 <= q["NumberOfFeatures"] - 1 <= 100:
        return "features"
    return "missing values" if q["NumberOfMissingValues"] else ""


def main() -> None:
    suites = {s: {int(i) for i in json.loads(_get(f"{API}/study/{s}"))["study"]["data"]["data_id"]} for s in SUITES}
    ids = sorted(set().union(*suites.values()))
    listed = json.loads(_get(f"{API}/data/list/data_id/{','.join(map(str, ids))}/limit/1000"))["data"]["dataset"]
    assert sorted(int(d["did"]) for d in listed) == ids, "the listing does not cover the suites"
    pool = []
    for d in sorted(listed, key=lambda d: int(d["did"])):
        q = {x["name"]: float(x["value"]) for x in d["quality"]}
        pool.append({"did": int(d["did"]), "name": d["name"], "version": int(d["version"]), "suites": [SUITES[s] for s in SUITES if int(d["did"]) in suites[s]],
                     "rows": int(q["NumberOfInstances"]), "classes": int(q.get("NumberOfClasses", 0)), "refused": first_refusal(d["name"], q), "stratum": None})
    left = [p for p in pool if not p["refused"]]
    with ThreadPoolExecutor(4) as threads:
        found = list(threads.map(lambda p: (json.loads(_get(f"{API}/data/{p['did']}"))["data_set_description"],
                                            json.loads(_get(f"{API}/data/features/{p['did']}"))["data_features"]["feature"]), left))
    names = {p["name"] for p in left}
    for p, (description, columns) in zip(left, found):
        features = [c for c in columns if c["name"] != description["default_target_attribute"]]
        nominal = [c for c in features if c["data_type"] != "numeric"]
        p |= {"numerical": len(features) - len(nominal), "categorical": len(nominal), "licence": description.get("licence")}
        hidden = [c["name"] for c in nominal if any(v.strip().lower() in HIDDEN for v in levels(c))]
        named = [c["name"] for c in features if ID.search(c["name"]) or c["name"] == description.get("row_id_attribute")]
        long = [c["name"] for c in nominal if len(levels(c)) > 50]
        if hidden or p["name"] in CODED:
            p["refused"] = "hidden missing values: " + (CODED.get(p["name"]) or ", ".join(hidden))
        elif named or long:
            p["refused"] = "identifier or text: " + ", ".join(named + long)
        elif 0 < len(nominal) < 3:
            p["refused"] = "1 or 2 categorical columns"
        elif FAMILY.get(p["name"]) in names:
            p["refused"] = f"family of {FAMILY[p['name']]}"
        else:
            p["stratum"] = "C" if nominal else "N"
    rng = np.random.default_rng(SEED)
    order = {}
    for s in "NC":
        members = [p for p in pool if p["stratum"] == s]
        order[s] = [members[i] for i in rng.permutation(len(members))]
    chosen = {s: [p["name"] for p in members if p["name"] not in WITHDRAWN][:PER_STRATUM] for s, members in order.items()}
    for p in pool:
        print(f"{p['did']:>6} {p['name']:<42} {p['refused'] or 'eligible, stratum ' + str(p['stratum'])}")
    for s, members in order.items():
        print(f"\nstratum {s}, {len(members)} eligible, seed {SEED}:")
        for p in members:
            print(f"  {'CHOSEN ' if p['name'] in chosen[s] else 'out    ' if p['name'] in WITHDRAWN else 'reserve'} {p['did']:>6} {p['name']:<40} rows {p['rows']:>6} num {p['numerical']:>3} cat {p['categorical']:>3} "
                  f"classes {p['classes']:>2} {p['licence']} {p['suites']}")
    RECORD.write_text(json.dumps({"suites": SUITES, "seed": SEED, "per_stratum": PER_STRATUM, "chosen": chosen, "withdrawn": WITHDRAWN, "order": order,
                                  "refused": {str(p["did"]): f"{p['name']}: {p['refused']}" for p in pool if p["refused"]}}, indent=1) + "\n")


if __name__ == "__main__":
    main()

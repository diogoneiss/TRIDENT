"""Censored (MNAR, deterministic) variants of complete tables: E261, ticket imputation-protocol/130.

    TRIDENT_DATASETS_ROOT=<root> uv run --python 3.11 python datasets/generate_censor.py count --bases letter --pct 0.4 0.6
    TRIDENT_DATASETS_ROOT=<root> uv run --python 3.11 python datasets/generate_censor.py like --bases mimic-wide-donor --like mcar_20nan
    TRIDENT_DATASETS_ROOT=<root> uv run --python 3.11 python datasets/generate_censor.py quantile --bases letter

Written from the text of the MissBench paper's "Censoring-MNAR" (arXiv 2510.02625, appendix A.2.4 in v3 and v4); its code
was not read. Each numerical column is censored on one side: left (its lowest values hidden) or right (its highest).

  count     ``<base>_censor_<pp>nan``: every column loses its round(n * pct) most extreme values, its MCAR sibling's count
  like      ``<base>_censor_<pp>nan``: the counts, column by column, of the existing variant ``<base>_<like>``
  quantile  ``<base>_censorq25_25nan``: the paper's rule at q = 0.25, x < Q(0.25) or x > Q(0.75), both strict, so ties
            hide fewer than a quarter; and ``<base>_censorq25ctl_25nan``, uniform gaps at the same realised counts

Unlike the paper, which flips a coin per column, the sides are balanced: the columns are ordered by a draw keyed only by
(seed, table, column) and the first floor(d/2) are left. So a column keeps its side in every variant. Ties at the count's
boundary are broken by one permutation per column, keyed the same way, so a lower rate's gaps are inside a higher one's.

A column is left complete, and listed as excluded, when the cut would hide none of its cells or leave its observed part
constant. Categorical columns, the label and ``INTACT`` (MIMIC's age, not a measurement) are never touched, rows keep their order and every other cell keeps its text.
An existing file is never overwritten if it differs. The data are outside git: this script and ``censor_manifest.json``
are the record. The manifest holds no cell value (the cut points are not written).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.training.data import dataset_directory, declared_column_types  # noqa: E402

TARGET = "class"
SEED = 8060
Q = 0.25
MANIFEST = REPO / "datasets" / "censor_manifest.json"
INTACT = {"mimic-wide-donor": ("age",)}
SIDE, TIES, CONTROL = 0, 1, 2  # what a column's stream is for

Bools = NDArray[np.bool_]
Floats = NDArray[np.float64]


def stream(table: str, column: str, purpose: int, seed: int = SEED) -> np.random.Generator:
    return np.random.default_rng([seed, zlib.crc32(table.encode()), zlib.crc32(column.encode()), purpose])


def sides(table: str, columns: Sequence[str], seed: int = SEED) -> dict[str, str]:
    """Column -> left or right, floor(d/2) of them left; ``columns`` is the table's whole censored set, always the same."""
    order = sorted(columns, key=lambda c: (stream(table, c, SIDE, seed).random(), c))
    left = set(order[: len(columns) // 2])
    return {c: "left" if c in left else "right" for c in columns}


def extremes(values: Floats, count: int, side: str, ties: NDArray[np.int64]) -> Bools:
    """The ``count`` lowest (left) or highest (right) values; equal values in the order of ``ties``."""
    order = np.lexsort((ties, values if side == "left" else -values))
    hidden = np.zeros(len(values), dtype=bool)
    hidden[order[:count]] = True
    return hidden


def beyond(values: Floats, side: str, q: float = Q) -> Bools:
    """The paper's rule: strictly outside the quantile (numpy's linear interpolation)."""
    out: Bools = values < np.quantile(values, q) if side == "left" else values > np.quantile(values, 1 - q)
    return out


def describe(values: Floats, hidden: Bools, side: str) -> dict[str, float | int]:
    """One censored column: counts, ties and shift. ``boundary_ties`` are the hidden cells equal to the most extreme
    observed value: which of the equal cells is hidden was a draw, not the mechanism."""
    seen, gone = values[~hidden], values[hidden]
    edge = seen.min() if side == "left" else seen.max()
    ties = int((gone == edge).sum())
    return {"hidden": int(hidden.sum()), "boundary_ties": ties, "tie_share": round(ties / int(hidden.sum()), 4),
            "shift_sd": round(float((gone.mean() - seen.mean()) / values.std()), 4)}


def cut(complete: pd.DataFrame, masks: Mapping[str, Bools]) -> pd.DataFrame:
    """The table, read as text, with the masked cells emptied."""
    out = complete.copy()
    for column, hidden in masks.items():
        out[column] = complete[column].mask(hidden, "")
    return out


def write_if_new(path: Path, frame: pd.DataFrame) -> str:
    """The file's sha256; an existing file must be identical."""
    text = frame.to_csv(index=False, lineterminator="\n").encode()
    if path.exists():
        if path.read_bytes() != text:
            sys.exit(f"{path} exists and differs; refusing to overwrite")
    else:
        partial = path.with_suffix(".partial")
        partial.write_bytes(text)
        partial.rename(path)
    return hashlib.sha256(text).hexdigest()


def rows_entry(masks: Mapping[str, Bools], features: int) -> dict[str, object]:
    """How many features each row keeps: {observed features: rows}, and the rows that keep none."""
    kept = features - np.sum(list(masks.values()), axis=0)
    counts = np.unique(kept, return_counts=True)
    return {"observed_per_row": {str(int(k)): int(n) for k, n in zip(*counts)}, "empty_rows": int((kept == 0).sum())}


def censor(table: str, values: Mapping[str, Floats], counts: Mapping[str, int] | None, seed: int = SEED) -> tuple[dict[str, Bools], dict[str, object]]:
    """The masks and the manifest's column entries: ``counts`` extreme values per column, or the quantile rule if None."""
    side = sides(table, list(values), seed)
    masks: dict[str, Bools] = {}
    columns: dict[str, object] = {}
    excluded: dict[str, str] = {}
    for name, x in values.items():
        if counts is None:
            hidden = beyond(x, side[name])
        else:
            hidden = extremes(x, counts[name], side[name], stream(table, name, TIES, seed).permutation(len(x)))
        if not hidden.any():
            excluded[name] = f"{side[name]}: the cut hides no cell"
        elif len(np.unique(x[~hidden])) < 2:
            excluded[name] = f"{side[name]}: the observed part is constant"
        else:
            masks[name] = hidden
            columns[name] = {"side": side[name], **describe(x, hidden, side[name])}
    if not masks:
        sys.exit(f"{table}: no column can be censored")
    return masks, {"columns": columns, "excluded": excluded}


def uniform(table: str, counts: Mapping[str, int], rows: int, seed: int = SEED) -> dict[str, Bools]:
    masks = {}
    for name, count in counts.items():
        hidden = np.zeros(rows, dtype=bool)
        hidden[stream(table, name, CONTROL, seed).choice(rows, count, replace=False)] = True
        masks[name] = hidden
    return masks


def generate(base: str, mode: str, pct: float = 0.0, like: str = "") -> dict[str, dict[str, object]]:
    """Write one base's variants of one mode; variant -> manifest entry."""
    directory = dataset_directory(base)
    complete = pd.read_csv(directory / f"{base}_00nan.csv", dtype=str, keep_default_na=False)
    numerical = [c for c in declared_column_types(list(complete.columns), TARGET, base)[1] if c not in INTACT.get(base, ())]
    counts: dict[str, int] | None = None
    if mode == "like":
        gaps = pd.read_csv(directory / f"{base}_{like}.csv").isna().sum()
        counts = {c: int(gaps[c]) for c in numerical}
        if int(gaps.sum()) != sum(counts.values()) or not all(counts.values()):
            sys.exit(f"{base}_{like}: its gaps are not on exactly the columns this table censors")
        name = f"{base}_censor_{like.rsplit('_', 1)[-1]}"
    elif mode == "count":
        counts = {c: int(round(len(complete) * pct)) for c in numerical}
        name = f"{base}_censor_{round(pct * 100):02d}nan"
    else:
        name = f"{base}_censorq{round(Q * 100)}_{round(Q * 100)}nan"
    values = {c: complete[c].to_numpy().astype(np.float64) for c in numerical}
    if any(np.isnan(x).any() for x in values.values()):
        raise ValueError(f"{base}_00nan has gaps")
    masks, entry = censor(base, values, counts)
    features = complete.shape[1] - 1

    def save(variant: str, chosen: Mapping[str, Bools], extra: Mapping[str, object]) -> dict[str, object]:
        digest = write_if_new(directory / f"{variant}.csv", cut(complete, chosen))
        cells = int(sum(m.sum() for m in chosen.values()))
        return {"rows": len(complete), "features": features, "hidden_share": round(cells / (len(complete) * features), 4),
                **extra, **rows_entry(chosen, features), "sha256": digest}

    out = {name: save(name, masks, {"rule": mode if mode != "like" else f"like {like}", **entry})}
    if mode == "quantile":
        control = uniform(base, {c: int(m.sum()) for c, m in masks.items()}, len(complete))
        out[f"{base}_censorq{round(Q * 100)}ctl_{round(Q * 100)}nan"] = save(
            f"{base}_censorq{round(Q * 100)}ctl_{round(Q * 100)}nan", control, {"rule": f"uniform gaps at {name}'s counts"})
    return out


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("mode", choices=("count", "like", "quantile"))
    parser.add_argument("--bases", nargs="+", required=True)
    parser.add_argument("--pct", nargs="+", type=float, default=[])
    parser.add_argument("--like", default="")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    options = parser.parse_args(argv)
    if (options.mode == "count") != bool(options.pct) or (options.mode == "like") != bool(options.like):
        parser.error("count needs --pct, like needs --like, and neither takes the other's")
    manifest = json.loads(options.manifest.read_text()) if options.manifest.exists() else {"seed": SEED, "variants": {}}
    if manifest["seed"] != SEED:
        sys.exit(f"{options.manifest} was written under seed {manifest['seed']}")
    for base in options.bases:
        for pct in options.pct or [0.0]:
            for variant, entry in generate(base, options.mode, pct, options.like).items():
                manifest["variants"][variant] = entry
                print(f"{variant}: {entry['hidden_share']:.1%} of feature cells hidden, {entry['empty_rows']} empty rows, "
                      f"excluded {entry.get('excluded', {})}")
    manifest["variants"] = dict(sorted(manifest["variants"].items()))
    options.manifest.write_text(json.dumps(manifest, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

"""E279's read (ticket imputation-protocol/145): E264's signed bias with TabPFN v3.5 beside v2. No model runs and there is no call.

    uv run --python 3.11 python -B scripts/explore/e279_bias.py coverage | read | selftest

Run from the checkout root with ``TRIDENT_DATASETS_ROOT`` set and everything committed. E264's own code (``e263_read.item_unit``) works out every
bias, once on a mirror of the explore directory with v2's fills and once with v3.5's (``e272_read.mirror``), so each fill passes E264's checks.
``E279_PROCESSES`` (default 6). Exit 3 while an item is missing, 1 when a check fails; no bias is printed either way.
"""

from __future__ import annotations

import os

if __name__ == "__main__":  # one BLAS thread per worker, before numpy loads
    for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[_variable] = "1"

import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.explore import e238_panel as panel, e263_read as e263, e270_read as e270, e272_read as e272  # noqa: E402
from scripts.explore.e236_read import SEEDS  # noqa: E402
from scripts.explore.e261_read import MANIFEST  # noqa: E402
from scripts.explore.report import DEFAULT_ROOT, markdown, nadeau_bengio_interval  # noqa: E402

VARIANTS = tuple(f"{t}_{mechanism}" for mechanism in e263.MECHANISMS for t in e263.ORDERED)
NEW = "tabpfn35"
PUBLISHED = REPO / "docs" / "reports" / "e264-mnar.md"
Files = dict[str, tuple[Path, Path]]


def new_files(root: Path) -> tuple[Files, list[str]]:
    """v3.5's fills directory and record per item, and the items that are not whole."""
    items = [e272.Item(v, s, 0) for v in VARIANTS for s in SEEDS]
    found = {i.name: e270.new(i, root, e270.HOMES) for i in items}
    return {name: files for name, files in found.items() if files}, [name for name, files in found.items() if not files]


def frame_of(root: Path, files: Files | None, processes: int) -> tuple[pd.DataFrame, list[str]]:
    """E264's rows on the MNAR variants, with v2's TabPFN (None) or v3.5's in its place."""
    kept: dict[str, tuple[Path, Path] | None] = {f"{v}_s{s}": None for v in (*e263.variants_of("e264"), *e263.mcar_of("e264")) for s in SEEDS}
    with tempfile.TemporaryDirectory() as tmp:
        e272.mirror(root, Path(tmp), kept | (files or {}), [])
        covered = e263.coverage("e264", Path(tmp), json.loads(MANIFEST.read_text())["variants"])
        if covered.missing:
            return pd.DataFrame(), [f"E264's coverage: {covered.missing} missing"]
        results = e263.run_tasks([t for t in covered.tasks if t.item.variant in VARIANTS], processes)
    return e263.indexed([row for r in results for row in r.rows]), [p for r in results for p in r.problems]


def joined(old: pd.DataFrame, new: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """v2's rows and v3.5's under its own name; every other method must have the same bias in both."""
    a, b = (f["bias"].dropna().sort_index() for f in (old, new))
    others = a.index.get_level_values("method") != "tabpfn"
    if not a.index.equals(b.index) or not np.array_equal(a[others], b[others]):
        return old, ["the two mirrors differ outside TabPFN"]
    if (a[~others].groupby("variant").agg(list) == b[~others].groupby("variant").agg(list)).any():
        return old, ["v3.5's fills are v2's on a variant"]
    return pd.concat([old, new.xs("tabpfn", level="method", drop_level=False).rename(index={"tabpfn": NEW}, level="method")]).sort_index(), []


def published(mechanism: str) -> dict[str, float]:
    """E264's published mean over tables, per method."""
    page = PUBLISHED.read_text().split("## 2. Signed bias", 1)[1].split(f"### `{mechanism}`", 1)[1].split("\n\n- ", 1)[0].split("### ", 1)[0]
    return {m[1]: float(m[2]) for m in re.finditer(r"(?m)^\| ([^|]+?) \|.*\| ([+-]\d\.\d+) \|$", page)}


def means(frame: pd.DataFrame, mechanism: str) -> pd.DataFrame:
    """Mean aligned bias per method and table."""
    rows = frame[frame.index.get_level_values("variant").str.endswith(mechanism)]["bias"].dropna()
    return rows.groupby(["method", "variant"]).mean().unstack().reindex(columns=[f"{t}_{mechanism}" for t in e263.ORDERED])


def report(frame: pd.DataFrame, head: str) -> str:
    label = e263.LABEL | {NEW: "TabPFN v3.5"}
    out = ["# E279: the signed bias of TabPFN v3.5 under MNAR (ticket 145)", head,
           "E264's measure: fill − truth on the hidden cells, averaged within a column, over the column's standard deviation in the complete training rows, positive toward the "
           "observed side, averaged over the columns the mechanism touches. 0 is no bias. Descriptive, no call. Mean over 15 folds a table."]
    for mechanism in e263.MECHANISMS:
        table = means(frame, mechanism)
        ranked = table.mean(axis=1).sort_values(key=abs)
        out += [f"## `{mechanism}`", markdown(["rank", "method", *e263.ORDERED, "mean of the tables"],
                [[str(n), label[m], *(f"{x:+.3f}" for x in table.loc[m]), f"{ranked[m]:+.3f}"] for n, m in enumerate(ranked.index, start=1)])]
        rows = []
        for other in ("tabpfn", "b2", "hgb", "hyperimpute", "notmiwae_mean"):
            words, cells = [], []
            for variant in table.columns:
                a, b = (e263.own(frame, variant, m, "bias").abs() for m in (NEW, other))
                gap = (a - b).dropna()
                mean, low, high = nadeau_bengio_interval(gap, 0.25) if len(gap) == e263.FULL else (np.nan,) * 3
                words.append("smaller" if high < 0 else "larger" if low > 0 else "none" if np.isfinite(mean) else "short")
                cells.append(f"{mean:+.3f} [{low:+.3f}, {high:+.3f}]")
            rows.append([label[other], *cells, " / ".join(str(words.count(w)) for w in ("smaller", "none", "larger")), str(words.count("short"))])
        out += ["|bias| of v3.5 minus the other's, paired by fold, Nadeau-Bengio 95% interval at 1/4; below 0, v3.5 is nearer the truth.".replace("|bias|", "Absolute bias"),
                markdown(["against", *e263.ORDERED, "smaller / none / larger", "short of folds"], rows)]
    return "\n\n".join(out).replace("—", "-") + "\n"


def read(root: Path, processes: int, head: str) -> tuple[str, int]:
    files, missing = new_files(root)
    if missing:
        return f"NOT READ: {len(missing)} v3.5 items are not whole, e.g. {missing[:4]}\n", 3
    (old, a), (new, b) = (frame_of(root, f, processes) for f in (None, files))
    if a or b:
        return "NOT READ: " + "; ".join([*a, *b][:8]) + "\n", 1
    frame, off = joined(old, new)
    for mechanism in e263.MECHANISMS:
        mine, said = means(frame, mechanism).mean(axis=1), published(mechanism)
        off += [f"{mechanism}: {m} is not E264's published mean" for m in ("b2", "tabpfn", "hgb", "hyperimpute", "notmiwae_mean") if abs(mine[m] - said[e263.LABEL[m]]) > 0.00051]
    return ("NOT READ: " + "; ".join(off) + "\n", 1) if off else (report(frame, head), 0)


def _toy(shift: float) -> pd.DataFrame:
    wave = 0.004 * np.array([-1.0, 1.0, -1.0, 1.0, 0.0])
    size = {"b2": 0.3, "tabpfn": shift, "hgb": 0.28, "hyperimpute": 0.25, "notmiwae_mean": -0.1}
    return e263.indexed([{"variant": v, "method": m, "seed": s, "fold": k, "bias": x + wave[(k + n) % 5]}
                         for v in VARIANTS for n, (m, x) in enumerate(size.items()) for s in SEEDS for k in range(1, 6)])


def selftest() -> None:
    old, new = _toy(0.26), _toy(0.2)
    frame, off = joined(old, new)
    assert not off and joined(old, old)[1] and joined(old, new.assign(bias=new["bias"] + 1))[1]
    page = report(frame, "")
    first = page.split("## `probit_60nan`", 1)[1].split("Absolute", 1)[0]
    assert [line.split(" | ")[1] for line in first.splitlines() if re.match(r"\| \d", line)] == ["not-MIWAE", "TabPFN v3.5", e263.LABEL["hyperimpute"], "TabPFN v2", "HGB", "B2"], first
    said = {line.split(" | ")[0].strip("| "): line.split(" | ")[-2:] for line in page.split("Absolute", 1)[1].split("## ", 1)[0].splitlines() if line.startswith("|")}
    assert said["B2"][0] == said["TabPFN v2"][0] == "8 / 0 / 0" and said["not-MIWAE"][0] == "0 / 0 / 8", "the size of the bias counts, not its sign"
    assert published("probit_60nan")["TabPFN v2"] == 0.265 and published("censor_60nan")["not-MIWAE"] == 0.657 and published("censor_60nan")["B2"] == 1.275
    print("selftest ok")


def main(argv: list[str]) -> int:
    if argv == ["selftest"]:
        selftest()
        return 0
    if argv == ["coverage"]:
        files, missing = new_files(DEFAULT_ROOT)
        print(f"{len(files)} of {len(files) + len(missing)} v3.5 items whole; missing: {missing or 'none'}")
        return 3 if missing else 0
    if argv != ["read"]:
        sys.exit(__doc__)
    head, refused = panel.provenance(["e279_bias.py", *argv])
    if refused:
        sys.exit(f"read refused: {refused}")
    text, code = read(DEFAULT_ROOT, int(os.environ.get("E279_PROCESSES", "6")), head.split("\n\n", 1)[1])
    print(text, end="")
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

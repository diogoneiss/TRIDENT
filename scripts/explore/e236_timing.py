"""E236's timing pass, read (ticket imputation-protocol/118, descriptive, no call).

    uv run --python 3.11 python -B scripts/explore/e236_timing.py [--root DIR] > docs/reports/e236-timing.md
    uv run --python 3.11 python -B scripts/explore/e236_timing.py --selftest

Reads the per-fold CSVs `scripts/explore/timing_cell.py` left in DIR (default /scratch/diogoneiss/explore/e236-timing):
each arm on each table as its median fold, as pre-registered (fold 1 carries one-off start-up costs). TRIDENT's inference
is the bracket [forward passes alone (`impute_seconds`), impute window (`impute_window_seconds`)]; TabPFN v2's and
ReMasker's `impute_seconds` is their own predict step. Exits 1, writing no report, unless all 20 items hold 5 folds.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.explore.report import markdown  # noqa: E402

ROOT = Path("/scratch/diogoneiss/explore/e236-timing")
ARMS = ("v1", "b2", "v2", "tabpfn", "remasker")
LABEL = {"v1": "v1", "b2": "B2", "v2": "v2", "tabpfn": "TabPFN v2", "remasker": "ReMasker"}
TABLES = ("vehicle_60nan", "biodeg_60nan", "pendigits_60nan", "letter_60nan")
COLUMNS = ("fit_seconds", "pretrain_seconds", "decode_train_seconds", "impute_seconds", "impute_window_seconds",
           "total_seconds")


def load(root: Path) -> pd.DataFrame:
    return pd.concat([pd.read_csv(f) for f in sorted(root.glob("*_s7001.csv"))], ignore_index=True)


def medians(frame: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    counts = frame.groupby(["arm", "variant"]).size()
    bad = [f"{a} {t}: {counts.get((a, t), 0)} folds" for a in ARMS for t in TABLES if counts.get((a, t), 0) != 5]
    med = frame.groupby(["arm", "variant"])[list(COLUMNS)].median()
    med["exclusive"] = frame.groupby(["arm", "variant"])["exclusive"].all()
    return med, bad


def _v(med: pd.DataFrame, arm: str, table: str, column: str) -> float:
    return float(med[column].astype(float).to_dict()[(arm, table)])


def _s(x: float) -> str:
    return "—" if pd.isna(x) else (f"{x:.4f}" if x < 1 else f"{x:.1f}")


def _r(a: float, b: float) -> str:
    return f"{a / b:.2f}×" if b > 0 else "—"


def render(med: pd.DataFrame) -> str:
    rows = [[LABEL[a], t, *(_s(_v(med, a, t, c)) for c in COLUMNS),
             "true" if bool(med["exclusive"].to_dict()[(a, t)]) else "false"] for t in TABLES for a in ARMS]
    train = [[t, *(_r(_v(med, x, t, "fit_seconds"), _v(med, y, t, "fit_seconds"))
                   for x, y in (("b2", "v1"), ("v2", "v1"), ("b2", "v2"), ("remasker", "b2")))] for t in TABLES]
    infer = [[t, *(_r(_v(med, x, t, "impute_seconds"), _v(med, "b2", t, c))
                   for x in ("tabpfn", "remasker") for c in ("impute_seconds", "impute_window_seconds")),
              _r(_v(med, "tabpfn", t, "total_seconds"), _v(med, "b2", t, "total_seconds"))]
             for t in TABLES]
    out = [
        "# E236 timing pass (descriptive, no call)",
        "Computed with `uv run --python 3.11 python -B scripts/explore/e236_timing.py > docs/reports/e236-timing.md` "
        "from `/scratch/diogoneiss/explore/e236-timing/` (`scripts/explore/timing_cell.py`). Block 2's four tables at "
        "60nan, seed 7001, five folds each, one process at a time on card 0 of medusa1 (RTX 5090), 2026-12-19 00:34–05:07 "
        "GMT-3. `exclusive` = no other process on card 0 at any poll of the item (start, every 30 s, end). Host "
        "condition (ticket 118, amendment of 2026-12-19 00:57 GMT-3): from 00:57 GMT-3, E237's cells ran on card 1 "
        "beside the pass; the first item (B2, `pendigits_60nan`) and most of the second ran with the host otherwise idle.",
        "Each value is the arm's median fold in seconds. `fit_seconds`: TRIDENT's pre-training plus decoder training to "
        "the kept checkpoint (`pretrain_seconds` + `decode_train_seconds`, each its own median), TabPFN v2's fit "
        "(storing its context), ReMasker's training. `impute_seconds`: producing the fills for the scored test cells "
        "alone (TRIDENT: the forward passes with the kept model loaded; TabPFN v2 and ReMasker: their predict step). "
        "`impute_window_seconds`: TRIDENT's wider window, the upper end of its inference bracket. Every clock read is "
        "synchronised (`torch.cuda.synchronize()`).",
        "## Per item",
        markdown(["arm", "table", *COLUMNS, "exclusive"], rows),
        "## Training cost (ratio of median `fit_seconds`)",
        markdown(["table", "B2 / v1", "v2 / v1", "B2 / v2", "ReMasker / B2"], train),
        "## Inference cost (ratio of median `impute_seconds` to B2's)",
        markdown(["table", "TabPFN v2 / B2 forward", "TabPFN v2 / B2 window", "ReMasker / B2 forward",
                  "ReMasker / B2 window", "TabPFN v2 total / B2 total"], infer),
        "TabPFN v2 has no training: its `total_seconds` (fit + predict) against B2's (training + imputing) is the cost "
        "of imputing one table from scratch.",
    ]
    return "\n\n".join(out) + "\n"


def selftest() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for a in ARMS:
            for t in TABLES:
                rows = [{"arm": a, "variant": t, "seed": 7001, "fold": f, "fit_seconds": 10.0 * (1 + (a == "remasker"))
                         + (100.0 if f == 1 else 0.0), "pretrain_seconds": 0.0, "decode_train_seconds": 10.0,
                         "impute_seconds": 2.0 if a == "tabpfn" else 0.01, "impute_window_seconds": 0.05,
                         "total_seconds": 12.0, "exclusive": True} for f in range(1, 6)]
                pd.DataFrame(rows).to_csv(root / f"{a}_{t}_s7001.csv", index=False)
        med, bad = medians(load(root))
        assert not bad and _v(med, "b2", "letter_60nan", "fit_seconds") == 10.0  # fold 1's 110 s ignored
        text = render(med)
        assert "| letter_60nan | 1.00× | 1.00× | 1.00× | 2.00× |" in text, text
        assert "| letter_60nan | 200.00× | 40.00× | 1.00× | 0.20× | 1.00× |" in text, text
        (root / "v1_vehicle_60nan_s7001.csv").unlink()
        assert medians(load(root))[1] == ["v1 vehicle_60nan: 0 folds"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        print("selftest ok")
        return
    med, bad = medians(load(args.root))
    if bad:
        sys.exit("incomplete timing pass, no report:\n" + "\n".join(bad))
    print(render(med), end="")


if __name__ == "__main__":
    main()

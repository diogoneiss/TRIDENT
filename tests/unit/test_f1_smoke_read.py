"""The F1 smoke reader (scripts/explore/f1_smoke_read.py) on a fabricated run tree, SW left out (it needs real tables)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2]))

from scripts.explore import f1_smoke_read  # noqa: E402
from scripts.explore.e236_read import Pair, _fake_offline, _fake_run  # noqa: E402

VARIANTS = ["kc2_20nan", "spambase_20nan", "kc2_60nan"]


def test_read_signs_and_tabpfn_exclusion(tmp_path: Path) -> None:
    for variant in VARIANTS[:2]:
        _fake_run(tmp_path, "a", variant, 11, 0.8, ledgers=True)
        _fake_run(tmp_path, "b", variant, 11, 0.9, ledgers=True)
    _fake_offline(tmp_path / "tabpfn", "kc2_20nan", 11, "tabpfn", 0.85)
    _fake_offline(tmp_path / "tabpfn", "spambase_20nan", 11, "tabpfn", 0.85, mean_mode_rmse_shift=0.1)
    _fake_offline(tmp_path / "tabpfn", "kc2_20nan", 12, "tabpfn", 0.85)  # another seed's CSV must not exclude kc2_20nan
    raw = next((tmp_path / "a" / "spambase_20nan_s11").glob("results/*/*/metrics/raw_fold_metrics.csv"))
    frame = pd.read_csv(raw)
    frame.loc[frame["fold"] == 2, "impute/induced/impute_score"] = np.nan
    frame.to_csv(raw, index=False)
    text = f1_smoke_read.read(tmp_path / "a", tmp_path / "b", tmp_path / "tabpfn", 11, VARIANTS, sw=False)
    assert "2 of 3 finished; missing kc2_60nan" in text
    # A's impute_score is ~11% lower (better), but the fake's MAE runs against quality: the MAE gate trips.
    assert "**Keep rule (README, A vs B, 2 variants): DROP**" in text
    assert "impute_score median -11.1% (≤ −1.0%) ok" in text and "MAE median +18.0% (≤ 0) FAILS" in text
    assert "excluded spambase_20nan:" in text and "1 mismatched, 0 unchecked" in text
    against = text.split("### a vs TabPFN v2")[1]
    assert "| kc2_20nan |" in against and "| spambase_20nan |" not in against
    assert "- a/spambase_20nan: 5 folds, impute_score [" in text and "nan" in text.split("Runs with a missing")[1]


def test_keep_rule() -> None:
    def pairs(gaps: dict[str, float]) -> dict[str, Pair]:
        return {v: Pair(1.0, 1.0, g, "none", 5, (11,)) for v, g in gaps.items()}
    score = pairs({"x_20nan": -0.02, "y_20nan": -0.01, "z_20nan": 0.025})
    good = {"impute_score": score, "mae_num_z": pairs({"x_20nan": -0.01}), "dist_score": pairs({"x_20nan": 0.0})}
    assert ": KEEP**" in f1_smoke_read.keep_rule(good)
    worst = {**good, "impute_score": {**score, "w_20nan": Pair(1.0, 1.0, 0.031, "none", 5, (11,))}}
    assert ": DROP**" in f1_smoke_read.keep_rule(worst) and "w_20nan +3.1%" in f1_smoke_read.keep_rule(worst)
    assert "not evaluable" in f1_smoke_read.keep_rule({"impute_score": score})

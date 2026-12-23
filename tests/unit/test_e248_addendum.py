import numpy as np
import pandas as pd

from scripts.explore.e236_read import SEEDS
from scripts.explore.e247_read import E248_VARIANTS, LOSS, SW
from scripts.explore.e248_addendum import MEASURES, RIVALS, STRONG_BASELINES, render, same_rivals, with_best


def _frame(model: float) -> pd.DataFrame:
    """Rivals at 0.5, classics at 0.6 but one per seed at 0.4; B2 at ``model`` plus a little noise."""
    frame = pd.DataFrame({"seed": np.repeat(SEEDS, 5), "fold": [1, 2, 3, 4, 5] * 3})
    for score in MEASURES:
        frame[f"model/{score}"] = model + np.tile([-1.0, 1.0, -1.0, 1.0, 0.0], 3) / 1000
        for rival in RIVALS:
            frame[f"{rival}/{score}"] = 0.6 if rival in STRONG_BASELINES else 0.5
        for seed, winner in zip(SEEDS, STRONG_BASELINES):
            frame.loc[frame["seed"] == seed, f"{winner}/{score}"] = 0.4
    return frame


def test_best_classic_is_picked_per_seed() -> None:
    best = with_best(_frame(0.45))
    assert (best["best/sw_score"] == 0.4).all()
    assert list(best.groupby("seed")["best/sw_score/pick"].first()) == list(STRONG_BASELINES[:3])


def test_page_shows_each_arm_against_each_opponent() -> None:
    arms = {LOSS: {v: _frame(0.6) for v in E248_VARIANTS}, SW: {v: _frame(0.45) for v in E248_VARIANTS}}
    text = render(arms, "# t").split("## sw_score")[1].split("## dist_score")[0]
    rows = [[c.strip() for c in line.split("|")[1:-1]] for line in text.splitlines() if line.startswith("| ")][1:]
    assert len(rows) == 8
    against = {(row[0].split(",")[0], "E248" in row[1]): row[2:5] for row in rows}
    assert against["best strong classic", False] == ["+50.0%", "0 / 0 / 24", "0 / 0 / 24"]
    assert against["best strong classic", True] == ["+12.5%", "0 / 0 / 24", "0 / 0 / 24"]
    assert against["TabPFN v2", False] == ["+20.0%", "0 / 0 / 24", "0 / 0 / 24"]
    assert against["TabPFN v2", True] == ["-10.0%", "24 / 0 / 0", "24 / 0 / 0"]
    assert "- TabPFN v2: worse → better 24." in text


def test_rivals_must_agree_between_the_two_runs() -> None:
    arms = {LOSS: {"x_60nan": _frame(0.6)}, SW: {"x_60nan": _frame(0.45)}}
    assert not same_rivals(arms)
    arms[SW]["x_60nan"].loc[3, "macode/sw_score"] += 1e-3
    assert same_rivals(arms)

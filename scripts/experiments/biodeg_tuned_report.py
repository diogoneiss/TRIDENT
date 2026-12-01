"""E199's one read (docs/tickets/imputation-protocol/88-biodeg-tuned-bar.md): E195's twelve runs on ``biodeg``
against the tuned bar, E42's offline pass on the same folds.

    uv run --python 3.11 python -B scripts/experiments/baseline_budget_run.py <STATE>/tuned_bar <variant> <seed> ...   # CPU, OMP_NUM_THREADS=4
    uv run --python 3.11 python -B scripts/experiments/biodeg_tuned_report.py              # the read; refuses a missing tuned-bar file
    uv run --python 3.11 python -B scripts/experiments/biodeg_tuned_report.py --selftest   # the study call and the summary line
    uv run --python 3.11 python -B scripts/experiments/biodeg_tuned_report.py --jobs       # "variant seed seed seed" lines for the tuned bar

The blocks are ``new_tables_report.py``'s (E197's), pointed at E195's state: the decoder against the bar (read by
E195 already), against the tuned bar (new) and, beside, against the strong tier. No other study's script may import
this one. Run from the checkout root.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path.cwd()
if not (ROOT / "train.py").exists():
    sys.exit(f"run from the TRIDENT checkout root, not {ROOT}")
sys.path.insert(0, str(ROOT))

STATE = Path("/scratch2/diogoneiss/trident-2026-11-30-biodeg-confirmation")
os.environ["QUEUE_STATE"], os.environ["WIDE_TABLE"] = str(STATE), "biodeg"

from scripts.experiments import new_tables_report as e197  # noqa: E402
from scripts.experiments import new_tables_run  # noqa: E402
from scripts.experiments import wide_table_run as e195  # noqa: E402

new_tables_run.TUNED = STATE / "tuned_bar"  # where e197.tuned_bar() looks; E197's own files are untouched
assert len(e195.VARIANTS) == 4 and e195.SEEDS == (1123, 5813, 2917)


def study(outcomes: list[str]) -> str:
    """Ticket 84's counts over the four levels, on the outcome against both bars."""
    wins = outcomes.count("win")
    return "supported" if wins == len(outcomes) else "refuted" if wins == 0 else "mixed"


def summary(outcomes: dict[str, str]) -> str:
    call = study(list(outcomes.values()))
    print(f"\nOVER {len(outcomes)} VARIANTS: {e197.counts(outcomes.values())} -> {call}")
    return call


def main() -> None:
    outcomes = {}
    for variant in e195.VARIANTS:
        frames, tuned = [], []
        for seed in e195.SEEDS:
            runs = e195.finished(variant, seed)
            assert len(runs) == 1, (variant, seed, len(runs))
            frames.append(e197.fold_table(runs[0]))
            tuned.append(e197.tuned_bar(variant, seed, frames[-1]))
        outcomes[variant] = e197.block(variant, frames, tuned)
    summary(outcomes)


def selftest() -> None:
    for wins, losses, expected in ((4, 0, "supported"), (3, 1, "mixed"), (3, 0, "mixed"), (0, 0, "refuted"), (0, 4, "refuted")):
        assert study(["win"] * wins + ["loss"] * losses + ["neither"] * (4 - wins - losses)) == expected, (wins, losses)
    assert summary({variant: "win" for variant in e195.VARIANTS}) == "supported"  # the read's own line
    print("selftest passed: the study call and the summary line")


if __name__ == "__main__":
    if sys.argv[1:] == ["--selftest"]:
        selftest()
    elif sys.argv[1:] == ["--jobs"]:
        for variant in e195.VARIANTS:
            print(variant, *e195.SEEDS)
    elif len(sys.argv) == 1:
        main()
    else:
        sys.exit(__doc__)

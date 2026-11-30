"""More draws of the MAR family on one table (E193): ``generate_mar_family.py``'s mechanism, slope and checks
under other seeds, so the drivers, each column's driver combination, the MAR draws and the uniform control are
all drawn again.

    uv run --python 3.11 python datasets/generate_mar_draws.py

Draw ``d<k>`` uses seed ``generate_mar_family.SEED + k - 1`` (the family's own files are draw 1) and writes
``<base>_marfd<k>_<pp>nan`` and its control ``<base>_marfctld<k>_<pp>nan``. The checks are the family's; a draw
that fails one stops the script. An existing file is rewritten only if identical. The data directory is
gitignored; this script is the record.
"""

from __future__ import annotations

import sys

import numpy as np

import generate_mar_family as g

BASE = "kr-vs-kp"
DRAWS = (2, 3, 4)


def main() -> int:
    complete = g.pd.read_csv(g.ROOT / BASE / f"{BASE}_00nan.csv")
    family_seed = g.SEED
    for k in DRAWS:
        g.SEED = family_seed + k - 1  # family() reads the module's seed
        for pct in g.RATES:
            pp = round(pct * 100)
            mar, control, drivers, shifts, control_shifts = g.family(complete, g._categorical(BASE), pct, (g.SLOPE,))
            count = int(round(len(complete) * pct))
            for frame in (mar[g.SLOPE], control):
                gaps = frame.drop(columns=[g.TARGET]).isna().sum()
                assert (gaps[drivers] == 0).all() and (gaps.drop(index=drivers) == count).all(), f"d{k} {pp}: counts"
                observed = frame.notna().to_numpy()
                assert (frame.to_numpy()[observed] == complete.to_numpy()[observed]).all(), f"d{k} {pp}: an observed cell moved"
            shift, ctl = float(np.mean(shifts[g.SLOPE])), float(np.mean(control_shifts))
            if shift < g.MIN_SHIFT or abs(ctl) >= g.MAX_CONTROL_SHIFT:
                sys.exit(f"d{k} {pp}: the manipulation check failed (MAR {shift:.3f}, control {ctl:.3f})")
            g._write(mar[g.SLOPE], g.ROOT / BASE / f"{BASE}_marfd{k}_{pp:02d}nan.csv")
            g._write(control, g.ROOT / BASE / f"{BASE}_marfctld{k}_{pp:02d}nan.csv")
            share = control.drop(columns=[g.TARGET]).isna().to_numpy().mean()
            print(f"{BASE} d{k} (seed {g.SEED}) {pp}nan: drivers {drivers}; {count} gaps per other column, "
                  f"{share:.3f} of feature cells; shift MAR {shift:+.3f}; control {ctl:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

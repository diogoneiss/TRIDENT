# 82 · E193: does E192's `kr-vs-kp` call hold on new gap draws?

T69's follow-up (T70). The user's go: 2026-11-30 ("sim, lance"). Pre-registered 2026-11-30 00:16 GMT-3; no cell run before
this commit.

## Why

E192 ([ticket 81](81-off-mcar-utility.md)) called one change among three tables: on `kr-vs-kp` the fill's gain
over the gaps left missing is lower under MAR than under the matched uniform control, −0.0068 [−0.0126, −0.0010],
below the 0.01 margin, fragile under the corrected interval, settled at no single level. Each variant had one gap
draw, and the three levels shared one set of driver columns, so the call could be a property of that draw. This
study repeats the comparison on three new draws.

## Design and rule

- **Variants:** `kr-vs-kp_marfd<k>_<pp>nan` and its control `kr-vs-kp_marfctld<k>_<pp>nan` for draws k = 2, 3, 4 at
  20, 40 and 60nan: 18 variants, 9 pairs. They are `datasets/generate_mar_draws.py`'s: the family's mechanism
  (slope 1.5), rates and checks under seeds 4061, 4062 and 4063 (E192's draw is seed 4060).
- **What a draw is:** everything the generator draws. The driver columns (11 of 36, fully observed), each other
  column's combination of drivers, the MAR gap positions and the uniform control are all new, and the three levels
  of one draw share its drivers. The four draws' driver sets differ (printout below).
- **Arm and seeds:** the imputation default (arm K), seeds 1618/3398/8749, five folds: 54 runs. These seeds have
  never run on a `kr-vs-kp` variant (2718 was considered and dropped: the store holds six runs of it).
- **Configuration:** every cell trains with the configuration E192 trained `kr-vs-kp_marf_<pp>nan` with
  (`off_mcar_draws_run.py --check`, run before the launch: all 18 resolve to it, the nine controls pinned to their
  sibling's; the gate checks the same from the finished runs).
- **Downstream read:** E192's, unchanged (E189's forest and seven tables, macro-F1 on the test fold, CPU, from the
  fold ledgers).
- **Primary:** D = [F1(K) − F1(missing)] on the MAR variants minus the same on their controls, each side pooled
  over the nine pairs (draw and level) per (seed, fold): 15 replicates on the same test rows on both sides. Called
  by `report_common.verdict` with a margin of 0.01 macro-F1, judged on the plain 95% t interval:
  - **confirmed on these draws** when the interval lies below zero, every seed's mean D is below zero and every
    draw's mean D is below zero. Marked fragile when the interval corrected for fold dependence includes zero, and
    "smaller than the margin" when the plain interval lies within ±0.01.
  - **not confirmed: lowers on the pool, but not every draw's mean is below zero** when the first two hold and the
    third does not.
  - **contradicted** when the interval lies above zero with every seed agreeing.
  - **not confirmed: equivalent** when none of those holds and the interval lies within ±0.01.
  - **not settled** otherwise.
- **What the thresholds allow:** E192's half-width was 0.0058 on three pairs (0.010 on one), so about 0.0034 is
  expected on nine. A "lowers" call then needs D below about −0.0034, and "equivalent" needs |D| under about
  0.0066. An effect of E192's size would be called; one half its size might be neither.
- **Secondary, one:** [F1(K) − F1(naive)] under MAR minus the control, same pooling and rule. In E192 the printed
  levels put it near −0.0074 with no interval: mean/mode kept pace with the gaps left missing under MAR and K's
  fill did not. This asks whether the fill loses to mean/mode under MAR, not only to the gaps.
- **Beside, no call of the study's:** each draw's own D (15 replicates over its three levels) and each pair's;
  per mechanism the seven tables' levels, E192's contrasts and E189's rule for the flags; each draw's levels; the
  other contrasts under MAR minus the control; logistic regression on the primary's and the secondary's contrasts;
  the imputation side per variant.
- **Expectation, written before the first cell:** D is negative and smaller in size than E192's (between −0.0068
  and 0), because E192's call was the one change among three tables and its interval ended at −0.0010. I do not
  predict which of "confirmed" and "equivalent" the rule returns. The secondary is negative.
- **What this cannot say:**
  - "Confirmed" is about these three draws: the replicates are folds and the draws are fixed. It is not a claim
    about MAR in general, nor about other slopes or tables.
  - The draw check is weak: three negative draw means happen one time in eight with no effect, and with a real
    effect near −0.003 one draw's mean can turn positive from noise alone. The rule tests no heterogeneity
    between draws.
  - E192's draw is not pooled in: its seeds differ, so its replicates do not pair with these.
  - One untuned forest; nothing corrected for the primary and the secondary being two readings.
- **What follows:** no default change and no ADR either way.
- **Read once, only with all 54 cells computed,** by
  `uv run --python 3.11 python -B scripts/experiments/off_mcar_draws.py --tally`, which refuses a partial set, a
  failed gate (a pair's two runs logging different hyperparameters, a missing fold ledger, hyperparameters
  different from E192's), a cell computed before its run's last fold ledger, and a pair whose test folds differ.
  The reader was written before the first cell, and its whole report but the imputation side was run on
  fabricated cells of the real shape (`--selftest`: an effect on every draw, one carried by a single draw, none).

## Prior looks

- **E192's read** (2026-11-29 20:55 GMT-3) is the reason for this study; every number of it was seen.
- **The new variants were generated before this registration** (2026-11-30, data only, no training), and the
  generator's printout was seen: driver sets, gap counts and the manipulation check. Unedited:

```
kr-vs-kp d2 (seed 4061) 20nan: drivers ['bkxcr', 'blxwp', 'dwipd', 'mulch', 'r2ar8', 'reskr', 'rkxwp', 'skach', 'spcop', 'wkcti', 'wkna8']; 639 gaps per other column, 0.139 of feature cells; shift MAR +0.517; control +0.002
kr-vs-kp d2 (seed 4061) 40nan: drivers ['bkxcr', 'blxwp', 'dwipd', 'mulch', 'r2ar8', 'reskr', 'rkxwp', 'skach', 'spcop', 'wkcti', 'wkna8']; 1278 gaps per other column, 0.278 of feature cells; shift MAR +0.616; control +0.002
kr-vs-kp d2 (seed 4061) 60nan: drivers ['bkxcr', 'blxwp', 'dwipd', 'mulch', 'r2ar8', 'reskr', 'rkxwp', 'skach', 'spcop', 'wkcti', 'wkna8']; 1918 gaps per other column, 0.417 of feature cells; shift MAR +0.792; control +0.010
kr-vs-kp d3 (seed 4062) 20nan: drivers ['bkblk', 'bkon8', 'bkona', 'bkspr', 'bkxcr', 'cntxt', 'r2ar8', 'reskd', 'spcop', 'wkcti', 'wkna8']; 639 gaps per other column, 0.139 of feature cells; shift MAR +0.475; control -0.006
kr-vs-kp d3 (seed 4062) 40nan: drivers ['bkblk', 'bkon8', 'bkona', 'bkspr', 'bkxcr', 'cntxt', 'r2ar8', 'reskd', 'spcop', 'wkcti', 'wkna8']; 1278 gaps per other column, 0.278 of feature cells; shift MAR +0.572; control +0.019
kr-vs-kp d3 (seed 4062) 60nan: drivers ['bkblk', 'bkon8', 'bkona', 'bkspr', 'bkxcr', 'cntxt', 'r2ar8', 'reskd', 'spcop', 'wkcti', 'wkna8']; 1918 gaps per other column, 0.417 of feature cells; shift MAR +0.704; control +0.006
kr-vs-kp d4 (seed 4063) 20nan: drivers ['bkxbq', 'blxwp', 'bxqsq', 'hdchk', 'r2ar8', 'rimmx', 'rkxwp', 'simpl', 'spcop', 'stlmt', 'wkovl']; 639 gaps per other column, 0.139 of feature cells; shift MAR +0.541; control -0.017
kr-vs-kp d4 (seed 4063) 40nan: drivers ['bkxbq', 'blxwp', 'bxqsq', 'hdchk', 'r2ar8', 'rimmx', 'rkxwp', 'simpl', 'spcop', 'stlmt', 'wkovl']; 1278 gaps per other column, 0.278 of feature cells; shift MAR +0.649; control +0.002
kr-vs-kp d4 (seed 4063) 60nan: drivers ['bkxbq', 'blxwp', 'bxqsq', 'hdchk', 'r2ar8', 'rimmx', 'rkxwp', 'simpl', 'spcop', 'stlmt', 'wkovl']; 1918 gaps per other column, 0.417 of feature cells; shift MAR +0.803; control +0.008
```

  E192's draw, by the same functions: drivers `bkblk`, `bknwy`, `bkon8`, `bkxwp`, `blxwp`, `reskr`, `rxmsq`,
  `skrxp`, `stlmt`, `wkna8`, `wtoeg`; shift +0.533, +0.627 and +0.800 at 20, 40 and 60nan.
- **No model has been trained on these variants,** and no downstream score computed on them.

## Run

- Runner `scripts/experiments/off_mcar_draws_run.py` through `c15_queue.sh`, four queues on gorgona8 (medusa1 runs
  nothing), 2 threads a cell. State directory `/scratch2/diogoneiss/trident-2026-11-30-off-mcar-draws`. Tracked in
  MLflow on the leader, `experiment = off-mcar-draws-2026-11-30`. About 5 h: 54 cells at E192's measured 23
  minutes a `kr-vs-kp` cell with four at once.
- The downstream cells are computed on the CPU as runs finish (`off_mcar_draws.py --jobs`), and no F1 is looked at
  before the tally. The gate runs once, at the end, before the read and inside it.
- A cell that fails is rerun and the failure recorded here.

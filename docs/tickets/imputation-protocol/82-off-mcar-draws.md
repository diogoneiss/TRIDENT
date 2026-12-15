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

## Outcome (read once 2026-11-30 05:52 GMT-3; written 2026-11-30 05:55 GMT-3)

**Note of 2026-12-01 08:26 GMT-3:** the contrast E194 printed beside its read (draw 1 minus draws 2 to 4) was tested by rule on fresh seeds as E196 ([ticket 85](85-off-mcar-contrast.md)): −0.0097 [−0.0183, −0.0011], corrected [−0.0295, +0.0101], one seed of three positive: not settled. On those seeds draw 1's own D reads −0.0051 [−0.0138, +0.0035] (not settled), draws 2 to 4 together +0.0045 [+0.0016, +0.0075] ("MAR raises", fragile) and the four draws together +0.0021 [−0.0013, +0.0055] (equivalent within 0.01).

**Note of 2026-11-30 12:52 GMT-3:** E192's draw was rerun on E193's seeds as E194 ([ticket 83](83-off-mcar-reseed.md)): D =
−0.0043 [−0.0089, +0.0004], equivalent within 0.01, so the draw and the seeds stay unseparated. Beside and without
a call, the draw minus E193's three draws on the same seeds and folds reads −0.0114 [−0.0163, −0.0065], the
corrected interval ending at zero.

**Contradicted by the registered rule, fragile: E192's call on `kr-vs-kp` did not repeat, and its sign reversed.**
On the three new draws the fill's gain over the gaps left missing is higher under MAR than under the control, not
lower. Both expectations written before the first cell failed: D is positive and about E192's size, and the
secondary is "equivalent", not negative.

D is [F1(K) − F1(missing)] under MAR minus the same under the control, forest, macro-F1, 15 replicates:

| | D [95%] | corrected for fold dependence | by seed (1618, 3398, 8749) | call |
|---|---|---|---|---|
| pooled, nine pairs | +0.0071 [+0.0035, +0.0108] | [−0.0013, +0.0156] | +0.0065, +0.0079, +0.0070 | MAR raises the fill's standing (fragile) |
| draw 2 | +0.0151 [+0.0073, +0.0229] | [−0.0028, +0.0331] | +0.0145, +0.0220, +0.0088 | MAR raises (fragile) |
| draw 3 | +0.0043 [−0.0032, +0.0118] | [−0.0129, +0.0215] | +0.0015, +0.0029, +0.0084 | not settled |
| draw 4 | +0.0020 [−0.0025, +0.0065] | [−0.0084, +0.0124] | +0.0034, −0.0012, +0.0038 | equivalent within 0.01 |
| E192's draw, other seeds (ticket 81) | −0.0068 [−0.0126, −0.0010] | [−0.0202, +0.0066] | −0.0067, −0.0057, −0.0080 | MAR lowers (fragile) |

- **The call has the limits E192's had.** The estimate is below the 0.01 margin and the plain interval reaches
  past it; the corrected interval includes zero (the pooled line prints "fragile", which the ticket had defined
  for "confirmed" only). Draw 2 carries it (+0.0151, its 60nan pair +0.0277); draws 3 and 4 alone read "not
  settled" and "equivalent".
- **What this is not.**
  - Not "no MAR effect on `kr-vs-kp`": no margin was registered for that, and a mean over the four draws is not a
    registered reading. What can be said is that the sign did not repeat.
  - Not "the draw flips the sign": E192's draw ran on other seeds, so its difference from these three is not
    separated from the seeds. Inside this study, on the same seeds, the draws' D runs from +0.0020 to +0.0151.
- **A draw changes more than the gap positions:** it also changes which 11 columns are fully observed. The levels
  show it: with gaps left missing the forest scores 0.8272 and 0.8232 under MAR on draws 2 and 3, and 0.9107 on
  draw 4.
- **What moved, from the printed levels** (MAR minus control; derived by script from the printout, no interval):

| | gaps left missing | mean/mode | K's fill | truth |
|---|---|---|---|---|
| draw 2 | −0.0114 | −0.0033 | +0.0037 | +0.0000 |
| draw 3 | −0.0108 | −0.0106 | −0.0065 | +0.0000 |
| draw 4 | +0.0127 | +0.0158 | +0.0147 | +0.0000 |
| pooled | −0.0032 | +0.0006 | +0.0041 | +0.0000 |

  In E192 the table with gaps rose by 0.010 under MAR and the fill by 0.0035. Here the table with gaps falls on
  draws 2 and 3 and rises on draw 4, and nothing about the direction repeats across draws. The pooled lines
  F1(naive) − F1(missing) (+0.0038) and F1(truth) − F1(missing) (+0.0031) carry the label "MAR raises the fill's
  standing" because the rule's label is reused: they say the table with gaps scores lower under MAR against
  mean/mode and against the truth.
- **Secondary, K against mean/mode:** +0.0034 [−0.0002, +0.0070], equivalent within 0.01. E192's printed levels
  had suggested −0.0074; that did not repeat either.
- **What did repeat.**
  - The fill loses to the gaps left missing on both sides: −0.0155 under MAR and −0.0226 under the control (E192:
    −0.0262 and −0.0194).
  - E189's rule reads "accounts for the loss" for the flag columns on both sides (share of the loss 1.04 under
    MAR, 0.90 under the control); under MAR it is again fragile, with "no read" by the corrected intervals.
- **Logistic regression, beside, disagrees with the forest and with its own E192 reading:** +0.0005 [−0.0030,
  +0.0041], equivalent within 0.01 (E192: −0.0065, fragile). Its "missing" on `kr-vs-kp` is a gap coded as its
  own level.
- **Imputation side, beside:** K's output is better than the bar's best baseline on 13 of 18 variants (7 of 9
  under MAR, 6 of 9 under the control), not on all as in E192. The five uncalled variants are all at 20nan, and
  on `kr-vs-kp_marfd2_20nan` the decoder's estimate is behind the bar (+0.0090 [−0.0058, +0.0238], not called).
  The `nan` is the mean fill's `rmse_num_z` on a table with no numerical column.

**What this does not say**

- Three fixed draws, one MAR mechanism at one slope, one table, one untuned forest; the primary and the secondary
  are two readings, uncorrected.
- Whether E192's negative D belongs to its draw or to its seeds is not known: that needs E192's draw on these
  seeds, a new study and the user's decision.

**Run record**

- 54 runs on gorgona8, 2026-11-30 00:17 to 05:52 GMT-3, four queues, no failed cell and no rerun. The store holds
  54 `FINISHED` parents under `experiment = off-mcar-draws-2026-11-30`, one per variant and seed.
- The downstream cells were computed on the CPU while runs finished; no F1 was looked at before 05:52 GMT-3. The
  gate ran once, inside the tally (54 cells against their sibling and against E192's hyperparameters, 0
  failures), with the tally's check that no cell was computed before its run's last fold ledger.
- No default change and no ADR.

**The registered printout, unedited** (`off_mcar_draws.py --tally`, 94 lines):

```
gate: 54 finished cells with a finished sibling checked, 0 failures
gate: 54 finished cells checked against E192's hyperparameters
## E193: macro-F1 of a forest fitted on each table's own rows; 18 variants of kr-vs-kp (draws 2/3/4 of marf and its control marfctl at 20/40/60nan), seeds 1618/3398/8749; 54 cells, every pair on the same test folds

### Primary: [F1(K) − F1(missing)] under MAR minus the same under the control, pooled over the nine pairs (draw and level) per (seed, fold), 15 replicates; plain 95% t interval with every seed agreeing in sign, margin 0.01 (NB: corrected)
- pooled over 3 draws and 3 levels: +0.0071 [+0.0035, +0.0108] (NB [-0.0013, +0.0156]), by seed +0.0065, +0.0079, +0.0070 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
  - marf, F1(K) − F1(missing): -0.0155 [-0.0187, -0.0122] (NB [-0.0229, -0.0080]) -> missing
  - marfctl, F1(K) − F1(missing): -0.0226 [-0.0262, -0.0190] (NB [-0.0309, -0.0143]) -> missing
- draw 2: +0.0151 [+0.0073, +0.0229] (NB [-0.0028, +0.0331]), by seed +0.0145, +0.0220, +0.0088 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- draw 3: +0.0043 [-0.0032, +0.0118] (NB [-0.0129, +0.0215]), by seed +0.0015, +0.0029, +0.0084 -> not settled
- draw 4: +0.0020 [-0.0025, +0.0065] (NB [-0.0084, +0.0124]), by seed +0.0034, -0.0012, +0.0038 -> equivalent within 0.01
E193: contradicted: MAR raises the fill's standing on the new draws

### Secondary: [F1(K) − F1(naive)] under MAR minus the same under the control, the same pooling and rule (the calls' labels are the rule's)
- pooled: +0.0034 [-0.0002, +0.0070] (NB [-0.0049, +0.0117]), by seed +0.0043, +0.0037, +0.0022 -> equivalent within 0.01
  - marf, F1(K) − F1(naive): +0.0022 [-0.0002, +0.0046] (NB [-0.0032, +0.0077]) -> no difference
  - marfctl, F1(K) − F1(naive): -0.0012 [-0.0038, +0.0015] (NB [-0.0072, +0.0049]) -> no difference
- draw 2: +0.0070 [+0.0008, +0.0132] (NB [-0.0072, +0.0212]), by seed +0.0080, +0.0110, +0.0019 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- draw 3: +0.0042 [-0.0026, +0.0109] (NB [-0.0113, +0.0197]), by seed +0.0040, +0.0027, +0.0059 -> not settled
- draw 4: -0.0010 [-0.0061, +0.0040] (NB [-0.0127, +0.0106]), by seed +0.0009, -0.0027, -0.0013 -> equivalent within 0.01

### Beside, per pair (draw and level), 15 fold values: [F1(K) − F1(missing)] under MAR minus the control
- draw 2 20nan: +0.0063 [-0.0029, +0.0155] (NB [-0.0148, +0.0275]), by seed +0.0077, +0.0157, -0.0044 -> not settled
- draw 2 40nan: +0.0113 [+0.0022, +0.0204] (NB [-0.0096, +0.0322]), by seed +0.0081, +0.0118, +0.0141 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- draw 2 60nan: +0.0277 [+0.0155, +0.0399] (NB [-0.0003, +0.0557]), by seed +0.0279, +0.0385, +0.0167 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- draw 3 20nan: -0.0026 [-0.0106, +0.0054] (NB [-0.0209, +0.0157]), by seed -0.0031, -0.0036, -0.0011 -> not settled
- draw 3 40nan: +0.0090 [+0.0015, +0.0165] (NB [-0.0082, +0.0263]), by seed +0.0055, +0.0040, +0.0176 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- draw 3 60nan: +0.0064 [-0.0101, +0.0230] (NB [-0.0316, +0.0445]), by seed +0.0022, +0.0084, +0.0088 -> not settled
- draw 4 20nan: +0.0026 [-0.0040, +0.0091] (NB [-0.0126, +0.0177]), by seed -0.0004, +0.0015, +0.0065 -> equivalent within 0.01
- draw 4 40nan: +0.0093 [+0.0041, +0.0145] (NB [-0.0027, +0.0212]), by seed +0.0104, +0.0049, +0.0125 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- draw 4 60nan: -0.0058 [-0.0155, +0.0039] (NB [-0.0281, +0.0164]), by seed +0.0002, -0.0101, -0.0076 -> not settled

### Beside, per mechanism (pooled over the nine pairs per (seed, fold)): levels and contrasts; then each draw's levels
- marf: missing 0.8537, naive 0.8360, K 0.8383, truth 0.9915, naive+ind 0.8483, K+ind 0.8544, truth+ind 0.9708
  - F1(K) − F1(missing): -0.0155 [-0.0187, -0.0122] (NB [-0.0229, -0.0080]) -> missing
  - F1(K+ind) − F1(K): +0.0161 [+0.0135, +0.0187] (NB [+0.0102, +0.0221]) -> K+ind
  - F1(K+ind) − F1(missing): +0.0007 [-0.0017, +0.0030] (NB [-0.0047, +0.0061]) -> no difference
  - F1(naive) − F1(missing): -0.0177 [-0.0203, -0.0151] (NB [-0.0236, -0.0118]) -> missing
  - F1(naive+ind) − F1(missing): -0.0054 [-0.0070, -0.0039] (NB [-0.0090, -0.0018]) -> missing
  - F1(truth) − F1(missing): +0.1378 [+0.1336, +0.1420] (NB [+0.1281, +0.1475]) -> truth
  - F1(K) − F1(naive): +0.0022 [-0.0002, +0.0046] (NB [-0.0032, +0.0077]) -> no difference
  - E189's rule: loss +0.0155 (lower end +0.0122); gate F1(naive+ind) − F1(missing) lower end -0.0070 against -0.0077; F1(K+ind) − F1(K) +0.0161 [+0.0135, +0.0187], as a share of the loss +1.04 [+0.88, +1.21]; F1(K+ind) − F1(missing) upper end +0.0030 -> accounts for the loss (fragile; corrected: no read (flags do not stand in for the gaps: mean/mode with flags is not within half the loss of the gaps left missing))
- marfctl: missing 0.8569, naive 0.8354, K 0.8342, truth 0.9915, naive+ind 0.8499, K+ind 0.8546, truth+ind 0.9732
  - F1(K) − F1(missing): -0.0226 [-0.0262, -0.0190] (NB [-0.0309, -0.0143]) -> missing
  - F1(K+ind) − F1(K): +0.0204 [+0.0169, +0.0239] (NB [+0.0123, +0.0285]) -> K+ind
  - F1(K+ind) − F1(missing): -0.0022 [-0.0045, +0.0000] (NB [-0.0074, +0.0030]) -> no difference
  - F1(naive) − F1(missing): -0.0214 [-0.0244, -0.0185] (NB [-0.0282, -0.0147]) -> missing
  - F1(naive+ind) − F1(missing): -0.0070 [-0.0084, -0.0055] (NB [-0.0103, -0.0037]) -> missing
  - F1(truth) − F1(missing): +0.1347 [+0.1302, +0.1392] (NB [+0.1243, +0.1451]) -> truth
  - F1(K) − F1(naive): -0.0012 [-0.0038, +0.0015] (NB [-0.0072, +0.0049]) -> no difference
  - E189's rule: loss +0.0226 (lower end +0.0190); gate F1(naive+ind) − F1(missing) lower end -0.0084 against -0.0113; F1(K+ind) − F1(K) +0.0204 [+0.0169, +0.0239], as a share of the loss +0.90 [+0.75, +1.06]; F1(K+ind) − F1(missing) upper end +0.0000 -> accounts for the loss
- draw 2 marf: missing 0.8272, naive 0.8044, K 0.8105, truth 0.9915, naive+ind 0.8217, K+ind 0.8310, truth+ind 0.9707
- draw 2 marfctl: missing 0.8386, naive 0.8077, K 0.8068, truth 0.9915, naive+ind 0.8289, K+ind 0.8357, truth+ind 0.9741
- draw 3 marf: missing 0.8232, naive 0.7956, K 0.8023, truth 0.9915, naive+ind 0.8177, K+ind 0.8240, truth+ind 0.9725
- draw 3 marfctl: missing 0.8340, naive 0.8062, K 0.8088, truth 0.9915, naive+ind 0.8253, K+ind 0.8315, truth+ind 0.9724
- draw 4 marf: missing 0.9107, naive 0.9081, K 0.9019, truth 0.9915, naive+ind 0.9055, K+ind 0.9083, truth+ind 0.9692
- draw 4 marfctl: missing 0.8980, naive 0.8923, K 0.8872, truth 0.9915, naive+ind 0.8955, K+ind 0.8967, truth+ind 0.9729

### Beside: the other contrasts under MAR minus the control, pooled (the primary's rule and labels, no study role)
- F1(K+ind) − F1(K): -0.0042 [-0.0075, -0.0010] (NB [-0.0116, +0.0032]), by seed -0.0044, -0.0028, -0.0055 -> MAR lowers the fill's standing (fragile: the corrected interval includes 0)
- F1(K+ind) − F1(missing): +0.0029 [+0.0002, +0.0056] (NB [-0.0032, +0.0090]), by seed +0.0021, +0.0051, +0.0015 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- F1(naive) − F1(missing): +0.0038 [+0.0014, +0.0061] (NB [-0.0017, +0.0093]), by seed +0.0022, +0.0042, +0.0048 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- F1(naive+ind) − F1(missing): +0.0015 [-0.0003, +0.0034] (NB [-0.0028, +0.0059]), by seed +0.0013, +0.0011, +0.0023 -> equivalent within 0.01
- F1(truth) − F1(missing): +0.0031 [+0.0001, +0.0062] (NB [-0.0038, +0.0101]), by seed +0.0024, +0.0042, +0.0027 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)

### Beside: logistic regression fitted on each table's own rows, the primary's and the secondary's contrasts, pooled
- F1(K) − F1(missing): +0.0005 [-0.0030, +0.0041] (NB [-0.0077, +0.0088]), by seed -0.0025, +0.0023, +0.0018 -> equivalent within 0.01
  - marf, F1(K) − F1(missing): +0.0044 [+0.0009, +0.0079] (NB [-0.0037, +0.0125]) -> K
  - marfctl, F1(K) − F1(missing): +0.0039 [+0.0007, +0.0070] (NB [-0.0034, +0.0111]) -> K
- F1(K) − F1(naive): +0.0011 [-0.0022, +0.0043] (NB [-0.0064, +0.0085]), by seed -0.0010, +0.0023, +0.0018 -> equivalent within 0.01
  - marf, F1(K) − F1(naive): +0.0107 [+0.0074, +0.0141] (NB [+0.0031, +0.0184]) -> K
  - marfctl, F1(K) − F1(naive): +0.0097 [+0.0074, +0.0119] (NB [+0.0044, +0.0149]) -> K

### Beside, the imputation side: K's induced impute_score minus the bar's best baseline, 15 fold pairs, margin 1% of the bar
- kr-vs-kp_marfd2_20nan: decoder 0.6297, bar's best 0.6207 (['lgbm']): +0.0090 [-0.0058, +0.0238], by seed +0.0049, +0.0062, +0.0159 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld2_20nan: decoder 0.5905, bar's best 0.6008 (['hgb', 'lgbm']): -0.0103 [-0.0252, +0.0046], by seed -0.0120, -0.0105, -0.0083 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd2_40nan: decoder 0.6786, bar's best 0.7040 (['hgb', 'lgbm']): -0.0254 [-0.0386, -0.0122], by seed -0.0255, -0.0167, -0.0339 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld2_40nan: decoder 0.6715, bar's best 0.7128 (['hgb', 'lgbm']): -0.0413 [-0.0551, -0.0274], by seed -0.0514, -0.0335, -0.0390 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd2_60nan: decoder 0.7825, bar's best 0.8158 (['lgbm']): -0.0332 [-0.0468, -0.0197], by seed -0.0249, -0.0426, -0.0322 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld2_60nan: decoder 0.7582, bar's best 0.7973 (['hgb', 'lgbm']): -0.0391 [-0.0452, -0.0330], by seed -0.0381, -0.0451, -0.0341 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd3_20nan: decoder 0.5984, bar's best 0.6138 (['hgb', 'lgbm']): -0.0154 [-0.0282, -0.0026], by seed -0.0154, -0.0140, -0.0167 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld3_20nan: decoder 0.6192, bar's best 0.6204 (['hgb', 'lgbm']): -0.0012 [-0.0179, +0.0156], by seed -0.0006, +0.0011, -0.0040 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd3_40nan: decoder 0.6853, bar's best 0.7207 (['hgb', 'lgbm']): -0.0354 [-0.0465, -0.0243], by seed -0.0336, -0.0416, -0.0311 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld3_40nan: decoder 0.6890, bar's best 0.7155 (['lgbm']): -0.0266 [-0.0349, -0.0182], by seed -0.0280, -0.0204, -0.0313 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd3_60nan: decoder 0.7840, bar's best 0.8182 (['lgbm']): -0.0342 [-0.0419, -0.0266], by seed -0.0401, -0.0356, -0.0269 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld3_60nan: decoder 0.7852, bar's best 0.8220 (['hgb', 'lgbm']): -0.0368 [-0.0462, -0.0273], by seed -0.0449, -0.0351, -0.0303 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd4_20nan: decoder 0.5617, bar's best 0.5702 (['hgb', 'lgbm']): -0.0085 [-0.0212, +0.0043], by seed -0.0191, +0.0061, -0.0123 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld4_20nan: decoder 0.5955, bar's best 0.6006 (['hgb', 'lgbm']): -0.0051 [-0.0196, +0.0094], by seed -0.0036, -0.0126, +0.0009 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd4_40nan: decoder 0.6563, bar's best 0.6900 (['hgb', 'lgbm']): -0.0337 [-0.0439, -0.0235], by seed -0.0210, -0.0380, -0.0420 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld4_40nan: decoder 0.6531, bar's best 0.6896 (['lgbm']): -0.0365 [-0.0498, -0.0231], by seed -0.0348, -0.0480, -0.0266 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd4_60nan: decoder 0.7496, bar's best 0.7870 (['hgb', 'lgbm']): -0.0374 [-0.0474, -0.0274], by seed -0.0368, -0.0373, -0.0381 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld4_60nan: decoder 0.7604, bar's best 0.8008 (['lgbm']): -0.0404 [-0.0473, -0.0335], by seed -0.0388, -0.0462, -0.0362 -> better; mean fill's rmse_num_z at most nan in a fold
marf: better 7 / no difference 2 / worse 0 (fold-pair t, seed agreement)
marfctl: better 6 / no difference 3 / worse 0 (fold-pair t, seed agreement)
```

# 83 · E194: does E192's `kr-vs-kp` call repeat on its own gap draw under E193's seeds?

T70's follow-up (T71). The user's go: 2026-11-30 ("vamos no 1"). Pre-registered 2026-11-30 10:43 GMT-3; no cell run before
this commit.

## Why

E192 ([ticket 81](81-off-mcar-utility.md)) read, on one gap draw of `kr-vs-kp` and seeds 3141/5926/8979, that the
fill's gain over the gaps left missing is lower under MAR than under the matched control: D = −0.0068
[−0.0126, −0.0010], fragile. E193 ([ticket 82](82-off-mcar-draws.md)) read the opposite sign on three new draws and
seeds 1618/3398/8749: +0.0071 [+0.0035, +0.0108], fragile. The draw and the seeds changed together, so E192's sign
may belong to its draw or to its seeds. This study runs E192's draw on E193's seeds.

## Design and rule

- **Variants:** E192's six `kr-vs-kp` variants, `kr-vs-kp_marf_<pp>nan` and its control `kr-vs-kp_marfctl_<pp>nan`
  at 20, 40 and 60nan: the files E192 trained on (written 2026-11-03 15:18 GMT-3, before E192; sha1 below).
- **Arm and seeds:** the imputation default (arm K), seeds 1618/3398/8749 (E193's), five folds: 18 runs. By the
  store, these seeds have never run on these six variants. A seed sets the folds as well as the training, so
  "seeds" below means both.
- **Configuration:** E192's (`off_mcar_reseed_run.py --check`, run before the launch: the three controls pinned to
  their sibling's; the gate requires every finished run's hyperparameters to equal those of E192's run of the same
  variant).
- **Downstream read:** E192's, unchanged (E189's forest and seven tables, macro-F1 on the test fold, CPU, from the
  fold ledgers).
- **Primary:** E192's per-table call, unchanged. D = [F1(K) − F1(missing)] on the MAR variants minus the same on
  their controls, each side pooled over the three levels per (seed, fold): 15 replicates on the same test rows on
  both sides. Called by `report_common.verdict` with a margin of 0.01 macro-F1 on the plain 95% t interval:
  - **repeated on new seeds** when the interval lies below zero with every seed's mean below zero. Then E192's
    sign held on its draw under two disjoint sets of seeds, and with E193 the record reads: on `kr-vs-kp` the sign
    of D differs between gap draws.
  - **reversed on new seeds** when the interval lies above zero with every seed agreeing. Then E192's call did not
    survive new seeds on its own draw.
  - **not repeated: equivalent** when neither holds and the interval lies within ±0.01, and **not settled**
    otherwise. In both, the draw and the seeds stay unseparated and the record says so.
  - "Repeated" and "reversed" are marked fragile when the interval corrected for fold dependence includes zero,
    and "smaller than the margin" when the plain interval lies within ±0.01.
- **What the thresholds allow:** E192's half-width on these three pairs was 0.0058. "Repeated" then needs D below
  about −0.006 and "equivalent" needs |D| under about 0.004. An effect of E192's own size would be called little
  better than half the time, and E192's estimate was the selected one of three tables, so "not settled" is a likely
  return even if the sign is the draw's.
- **Beside, across studies, no call (decided before the first cell).** These reuse cells read before this study,
  so they carry intervals and no call of the study's:
  - E192's `kr-vs-kp` cells on its own seeds next to the new ones: other folds, so two lines side by side, no
    difference taken.
  - E192's draw minus E193's draws 2 to 4, paired by (seed, fold) on the same test rows (the reader asserts the
    fold signatures match across the two studies).
  - The four draws on these seeds, twelve pairs.
- **Beside, inside the study, no call of the study's:** each level's own D; per mechanism the seven tables'
  levels, E192's contrasts, F1(K) − F1(naive) and E189's rule for the flags; the other contrasts under MAR minus
  the control; logistic regression on the primary's contrast; the imputation side per variant.
- **Expectation, written before the first cell:** D is negative and smaller in size than E192's (between −0.0068
  and 0). Inside each study the three seeds agreed closely (E192: −0.0067, −0.0057, −0.0080; E193: +0.0065,
  +0.0079, +0.0070), which points at the draw rather than the seeds. I do not predict whether the rule calls it.
  The paired difference from draws 2 to 4 is negative.
- **What this cannot say:**
  - It is about one draw under two sets of seeds: nothing about MAR in general, other slopes or other tables.
  - "No MAR effect on `kr-vs-kp`" stays unclaimed: no margin is registered for it, and the four-draw line reuses
    cells already read.
  - "Repeated" does not say why draws differ: a draw changes the driver columns, the gap positions and the
    control at once.
  - One untuned forest.
- **What follows:** no default change and no ADR either way.
- **Read once, only with all 18 cells computed and the queues ended,** by
  `uv run --python 3.11 python -B scripts/experiments/off_mcar_reseed.py --tally`, which refuses a partial set, a
  failed gate, a cell computed before its run's last fold ledger, a pair whose test folds differ, folds that are
  not E193's, and E192's or E193's cells not giving the D their tickets record. The reader was written before the
  first cell, and its whole report but the imputation side was run on fabricated cells of the real names
  (`--selftest`: MAR lowers, raises, neither).

## Prior looks

- **E192's and E193's reads** are the reason for this study; every number of them was seen.
- **Their cells through this reader** (`off_mcar_reseed.py --prior`, 2026-11-30, before this commit): it
  reproduces the two recorded lines. Unedited:

```
- E192's draw on E192's seeds: -0.0068 [-0.0126, -0.0010] (NB [-0.0202, +0.0066]), by seed -0.0067, -0.0057, -0.0080
- draws 2 to 4 on E193's seeds: +0.0071 [+0.0035, +0.0108] (NB [-0.0013, +0.0156]), by seed +0.0065, +0.0079, +0.0070
```

- **The store was listed for the seeds already run on the six variants:** 3141, 5926 and 8979 on all six; 404, 505
  and 606 at 20 and 60nan; 13, 42, 7, 5151, 6262 and 7373 on `kr-vs-kp_marf_60nan`. None of 1618, 3398, 8749.
- **The draw's files** (sha1, `datasets/processed_datasets/kr-vs-kp/`, all written 2026-11-03 15:18 GMT-3):

```
a17288b4528983c07e1f22dd3f94e1c01c65be39  kr-vs-kp_marf_20nan.csv
ed8a688ecf571ae4626000adfaf0471b422816a9  kr-vs-kp_marf_40nan.csv
40869b21e4fad4a733d10c4915731d1ed01ab526  kr-vs-kp_marf_60nan.csv
e72df3c847d0b6f7d8bd6a6e0965f55f2d00eddd  kr-vs-kp_marfctl_20nan.csv
d72bdad8e9b2e28ec206c56871bec320b94ed70f  kr-vs-kp_marfctl_40nan.csv
d49f16ddb789f827ce2bbf1f75fda20e9c086dbe  kr-vs-kp_marfctl_60nan.csv
```

- **No model has been trained on these variants with these seeds,** and no downstream score computed on them.

## Run

- Runner `scripts/experiments/off_mcar_reseed_run.py` through `c15_queue.sh`, four queues on gorgona8 (medusa1 runs
  nothing), 2 threads a cell. State directory `/scratch2/diogoneiss/trident-2026-11-30-off-mcar-reseed`. Tracked in
  MLflow on the leader, `experiment = off-mcar-reseed-2026-11-30`. About 2 h: 18 cells dealt 5, 5, 4 and 4 at the
  measured 23 minutes a `kr-vs-kp` cell with four at once.
- The downstream cells are computed on the CPU as runs finish (`off_mcar_reseed.py --jobs`), and no F1 is looked
  at before the tally. The gate runs once, at the end, before the read and inside it.
- A cell that fails is rerun and the failure recorded here.

## Outcome (read once 2026-11-30 12:49 GMT-3; written 2026-11-30 12:52 GMT-3)

**Note of 2026-12-01 08:26 GMT-3:** the contrast E194 printed beside its read (draw 1 minus draws 2 to 4) was tested by rule on fresh seeds as E196 ([ticket 85](85-off-mcar-contrast.md)): −0.0097 [−0.0183, −0.0011], corrected [−0.0295, +0.0101], one seed of three positive: not settled. On those seeds draw 1's own D reads −0.0051 [−0.0138, +0.0035] (not settled), draws 2 to 4 together +0.0045 [+0.0016, +0.0075] ("MAR raises", fragile) and the four draws together +0.0021 [−0.0013, +0.0055] (equivalent within 0.01).

**Correction of 2026-11-30 12:55 GMT-3** (wording only; the result and every number of the read stand). As first written at
12:52 GMT-3 this Outcome (a) stated the margin claim without saying it holds by the plain interval only, (b) said
E192's call was "smaller than the margin", which by this ticket's definition it was not (its plain interval reached
−0.0126), (c) said E193's flags reading held "on its three draws" where it was pooled over them, and (d) quoted
E192's level differences subtracted by hand (+0.0102 for +0.0103). The four sentences below are corrected.

**Not repeated by the registered rule: "equivalent within 0.01; the draw and the seeds stay unseparated".** On
E192's draw under E193's seeds D reads −0.0043 [−0.0089, +0.0004]: E192's sign and about two thirds of its size,
but the plain interval includes zero and one seed of three is positive.

D is [F1(K) − F1(missing)] under MAR minus the same under the control, forest, macro-F1, 15 replicates:

| | D [95%] | corrected for fold dependence | by seed | call |
|---|---|---|---|---|
| this study: E192's draw, seeds 1618/3398/8749 | −0.0043 [−0.0089, +0.0004] | [−0.0150, +0.0065] | −0.0061, +0.0022, −0.0089 | equivalent within 0.01 |
| E192: the same draw, seeds 3141/5926/8979 (other folds) | −0.0068 [−0.0126, −0.0010] | [−0.0202, +0.0066] | −0.0067, −0.0057, −0.0080 | MAR lowers (fragile) |
| E193: draws 2 to 4, seeds 1618/3398/8749 | +0.0071 [+0.0035, +0.0108] | [−0.0013, +0.0156] | +0.0065, +0.0079, +0.0070 | MAR raises (fragile) |
| beside, no call: E192's draw minus draws 2 to 4, paired by (seed, fold) | −0.0114 [−0.0163, −0.0065] | [−0.0228, −0.0000] | −0.0126, −0.0057, −0.0159 | none registered |
| beside, no call: the four draws, twelve pairs | +0.0043 [+0.0010, +0.0076] | [−0.0033, +0.0119] | +0.0034, +0.0065, +0.0030 | none registered |

- **What the call says:** on this draw and these seeds, the effect of MAR on the fill's gain over the gaps left
  missing is smaller than the 0.01 margin by the plain interval only: the corrected interval reaches −0.0150, past
  the margin. E192's estimate was below the margin too; its plain interval was not (it reached −0.0126).
- **Not a contradiction of E192.** The estimate has E192's sign, and each study's estimate lies inside the other's
  plain interval. The two lines stand side by side with no test: their folds differ.
- **What this is not.**
  - Not "E192's call belonged to its seeds": the rule returned "equivalent", which leaves the draw and the seeds
    unseparated, as registered.
  - Not "no MAR effect on this draw": the claim is the margin's, no smaller.
- **The paired line is beside and carries no call,** as registered before the first cell, because E193's cells
  were read before this study. On the same seeds and test rows, D on E192's draw is 0.0114 lower than on E193's
  three draws together: the plain interval lies below zero, every seed is negative, and the corrected interval
  ends at zero (upper end −0.00003). It is not split per draw: draw 2 carried E193's line, and that was known.
- **The four-draw line (+0.0043) carries no call** and is not a statement about MAR on `kr-vs-kp`.
- **Expectation, written before the first cell:** both point estimates fit it (D negative and smaller in size than
  E192's; the paired difference negative). The reason given did not hold: the seeds disagree here (−0.0061,
  +0.0022, −0.0089), where they had agreed closely inside E192 and inside E193.
- **The fill loses to the gaps left missing on both sides:** F1(K) − F1(missing) is −0.0281 under MAR and −0.0238
  under the control, both by the corrected intervals too.
- **What moved, from the levels** (MAR minus control, by script after the read, no interval): the gaps left
  missing +0.0093, mean/mode +0.0055, K's fill +0.0051, the truth +0.0000. The table with its gaps gains under MAR
  and the two fills gain about half as much. On E192's seeds the same levels read +0.0103, +0.0109 and +0.0035
  (E192's cells, by script after the read): there mean/mode kept pace with the gaps and K's fill did not.
- **Two beside lines carry a label that misreads them.** The reader prints the primary's labels on every contrast:
  - "F1(truth) − F1(missing)": −0.0093 [−0.0151, −0.0035], every seed near −0.009, fragile. The truth scores the
    same on both sides (0.9915), so this says the gaps left missing score 0.0093 higher under MAR than under the
    control on this draw.
  - "F1(K+ind) − F1(missing)": −0.0087 [−0.0125, −0.0049], fragile. The fill with flag columns falls further
    behind the gaps left missing under MAR.
- **The flags, by E189's rule:** under MAR they account for part of the loss (share 0.75 [0.65, 0.84]), and the
  fill with flags stays below the gaps left missing (−0.0071, corrected [−0.0125, −0.0018]). Under the control
  they account for the loss (share 1.06). E193 read "accounts for the loss" on both sides, pooled over its three draws (under MAR by the plain intervals only).
- **Per level, beside:** 20nan alone reads −0.0128 [−0.0190, −0.0066], "lowers", fragile; 40nan −0.0002 and 60nan
  +0.0002, not settled. One level of three is no call of the study's.
- **Logistic regression, beside:** −0.0036 [−0.0086, +0.0013], equivalent.
- **The imputation side, beside:** better than the bar's best baseline on 6 of 6 variants.

### What this does not say

- Nothing about MAR in general, other slopes, other tables or other learners: one draw of one table under two
  sets of seeds, one untuned forest.
- Nothing about why draws differ: a draw changes the driver columns, the gap positions and the control at once.
- No default change and no ADR.

### Run record

- Launched 2026-11-30 10:43 GMT-3, last cell done 12:47 GMT-3, four queues on gorgona8; medusa1 ran nothing.
  18 runs `FINISHED` in the store (`experiment = off-mcar-reseed-2026-11-30`), no cell failed, no rerun.
- The downstream cells were computed on the CPU as runs finished; no F1 was looked at before the tally. The read
  ran once, at 12:49 GMT-3, after the four queues had ended: both gates 0 failures, the tally's own checks passed
  (ledger order, pairs on the same test folds, folds equal to E193's, E192's and E193's recorded D reproduced).
- After the read, by script: the store's run statuses, the paired line's corrected upper end (−0.000025) and the
  level differences quoted above, this study's and E192's.
- No deviation from the registration.

### The read, unedited

```
gate: 18 finished cells with a finished sibling checked, 0 failures
gate: 18 finished cells checked against E192's hyperparameters
## E194: macro-F1 of a forest fitted on each table's own rows; E192's 6 variants of kr-vs-kp (marf and its control marfctl at 20/40/60nan), seeds 1618/3398/8749; 18 cells, every pair on the same test folds

### Primary: [F1(K) − F1(missing)] under MAR minus the same under the control, pooled over the three levels per (seed, fold), 15 replicates; plain 95% t interval with every seed agreeing in sign, margin 0.01 (NB: corrected)
- kr-vs-kp: -0.0043 [-0.0089, +0.0004] (NB [-0.0150, +0.0065]), by seed -0.0061, +0.0022, -0.0089 -> equivalent within 0.01
  - marf, F1(K) − F1(missing): -0.0281 [-0.0321, -0.0241] (NB [-0.0373, -0.0189]) -> missing
  - marfctl, F1(K) − F1(missing): -0.0238 [-0.0287, -0.0190] (NB [-0.0350, -0.0126]) -> missing
E194: not repeated: equivalent within 0.01; the draw and the seeds stay unseparated

### Beside, per level, 15 fold values: [F1(K) − F1(missing)] under MAR minus the control
- 20nan: -0.0128 [-0.0190, -0.0066] (NB [-0.0272, +0.0016]), by seed -0.0170, -0.0094, -0.0120 -> MAR lowers the fill's standing (fragile: the corrected interval includes 0)
- 40nan: -0.0002 [-0.0119, +0.0116] (NB [-0.0271, +0.0268]), by seed +0.0004, +0.0043, -0.0052 -> not settled
- 60nan: +0.0002 [-0.0109, +0.0113] (NB [-0.0253, +0.0257]), by seed -0.0017, +0.0118, -0.0095 -> not settled

### Beside, per mechanism (pooled over the three levels per (seed, fold)): levels and contrasts
- marf: missing 0.8419, naive 0.8196, K 0.8138, truth 0.9915, naive+ind 0.8328, K+ind 0.8348, truth+ind 0.9709
  - F1(K) − F1(missing): -0.0281 [-0.0321, -0.0241] (NB [-0.0373, -0.0189]) -> missing
  - F1(K+ind) − F1(K): +0.0210 [+0.0182, +0.0237] (NB [+0.0147, +0.0272]) -> K+ind
  - F1(K+ind) − F1(missing): -0.0071 [-0.0095, -0.0048] (NB [-0.0125, -0.0018]) -> missing
  - F1(naive) − F1(missing): -0.0223 [-0.0275, -0.0172] (NB [-0.0342, -0.0104]) -> missing
  - F1(naive+ind) − F1(missing): -0.0091 [-0.0105, -0.0077] (NB [-0.0124, -0.0059]) -> missing
  - F1(truth) − F1(missing): +0.1496 [+0.1425, +0.1567] (NB [+0.1334, +0.1659]) -> truth
  - F1(K) − F1(naive): -0.0058 [-0.0105, -0.0010] (NB [-0.0167, +0.0052]) -> naive
  - E189's rule: loss +0.0281 (lower end +0.0241); gate F1(naive+ind) − F1(missing) lower end -0.0105 against -0.0140; F1(K+ind) − F1(K) +0.0210 [+0.0182, +0.0237], as a share of the loss +0.75 [+0.65, +0.84]; F1(K+ind) − F1(missing) upper end -0.0048 -> accounts for part of the loss
- marfctl: missing 0.8326, naive 0.8141, K 0.8088, truth 0.9915, naive+ind 0.8249, K+ind 0.8341, truth+ind 0.9730
  - F1(K) − F1(missing): -0.0238 [-0.0287, -0.0190] (NB [-0.0350, -0.0126]) -> missing
  - F1(K+ind) − F1(K): +0.0254 [+0.0210, +0.0297] (NB [+0.0154, +0.0354]) -> K+ind
  - F1(K+ind) − F1(missing): +0.0015 [-0.0015, +0.0045] (NB [-0.0054, +0.0085]) -> no difference
  - F1(naive) − F1(missing): -0.0185 [-0.0224, -0.0146] (NB [-0.0275, -0.0095]) -> missing
  - F1(naive+ind) − F1(missing): -0.0077 [-0.0092, -0.0062] (NB [-0.0111, -0.0043]) -> missing
  - F1(truth) − F1(missing): +0.1589 [+0.1545, +0.1633] (NB [+0.1489, +0.1690]) -> truth
  - F1(K) − F1(naive): -0.0053 [-0.0098, -0.0009] (NB [-0.0155, +0.0049]) -> naive
  - E189's rule: loss +0.0238 (lower end +0.0190); gate F1(naive+ind) − F1(missing) lower end -0.0092 against -0.0119; F1(K+ind) − F1(K) +0.0254 [+0.0210, +0.0297], as a share of the loss +1.06 [+0.88, +1.25]; F1(K+ind) − F1(missing) upper end +0.0045 -> accounts for the loss

### Beside: the other contrasts under MAR minus the control (the primary's rule and labels, no study role)
- F1(K+ind) − F1(K): -0.0044 [-0.0083, -0.0006] (NB [-0.0133, +0.0044]), by seed -0.0048, -0.0096, +0.0011 -> equivalent within 0.01
- F1(K+ind) − F1(missing): -0.0087 [-0.0125, -0.0049] (NB [-0.0174, +0.0001]), by seed -0.0108, -0.0073, -0.0079 -> MAR lowers the fill's standing (fragile: the corrected interval includes 0)
- F1(naive) − F1(missing): -0.0038 [-0.0094, +0.0018] (NB [-0.0167, +0.0091]), by seed -0.0086, -0.0048, +0.0021 -> equivalent within 0.01
- F1(naive+ind) − F1(missing): -0.0014 [-0.0036, +0.0007] (NB [-0.0063, +0.0034]), by seed -0.0026, -0.0004, -0.0013 -> equivalent within 0.01
- F1(truth) − F1(missing): -0.0093 [-0.0151, -0.0035] (NB [-0.0226, +0.0040]), by seed -0.0095, -0.0094, -0.0090 -> MAR lowers the fill's standing (fragile: the corrected interval includes 0)
- F1(K) − F1(naive): -0.0005 [-0.0069, +0.0060] (NB [-0.0153, +0.0143]), by seed +0.0025, +0.0071, -0.0110 -> equivalent within 0.01

### Beside: logistic regression fitted on each table's own rows, the primary's contrast
- kr-vs-kp: -0.0036 [-0.0086, +0.0013] (NB [-0.0151, +0.0078]), by seed -0.0046, +0.0004, -0.0066 -> equivalent within 0.01
  - marf, F1(K) − F1(missing): +0.0016 [-0.0028, +0.0061] (NB [-0.0086, +0.0118]) -> no difference
  - marfctl, F1(K) − F1(missing): +0.0053 [+0.0011, +0.0094] (NB [-0.0043, +0.0148]) -> K

### Beside, across studies: the primary's D, no call (E192's and E193's cells were read before this study)
- E192's draw on E192's seeds (its cells; other folds, so beside this study's line only): -0.0068 [-0.0126, -0.0010] (NB [-0.0202, +0.0066]), by seed -0.0067, -0.0057, -0.0080
- E192's draw on these seeds (the primary's D): -0.0043 [-0.0089, +0.0004] (NB [-0.0150, +0.0065]), by seed -0.0061, +0.0022, -0.0089
- draws 2 to 4 on these seeds (E193's cells, nine pairs): +0.0071 [+0.0035, +0.0108] (NB [-0.0013, +0.0156]), by seed +0.0065, +0.0079, +0.0070
- E192's draw minus draws 2 to 4, paired by (seed, fold): -0.0114 [-0.0163, -0.0065] (NB [-0.0228, -0.0000]), by seed -0.0126, -0.0057, -0.0159
- the four draws on these seeds, twelve pairs: +0.0043 [+0.0010, +0.0076] (NB [-0.0033, +0.0119]), by seed +0.0034, +0.0065, +0.0030

### Beside, the imputation side: K's induced impute_score minus the bar's best baseline, 15 fold pairs, margin 1% of the bar
- kr-vs-kp_marf_20nan: decoder 0.5780, bar's best 0.5993 (['hgb', 'lgbm']): -0.0213 [-0.0388, -0.0038], by seed -0.0324, -0.0209, -0.0106 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctl_20nan: decoder 0.5626, bar's best 0.5801 (['lgbm']): -0.0175 [-0.0318, -0.0033], by seed -0.0220, -0.0117, -0.0190 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marf_40nan: decoder 0.6699, bar's best 0.6949 (['lgbm']): -0.0250 [-0.0356, -0.0145], by seed -0.0153, -0.0334, -0.0264 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctl_40nan: decoder 0.6675, bar's best 0.6918 (['hgb', 'lgbm']): -0.0243 [-0.0357, -0.0130], by seed -0.0298, -0.0243, -0.0188 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marf_60nan: decoder 0.7403, bar's best 0.7846 (['hgb', 'lgbm']): -0.0443 [-0.0533, -0.0354], by seed -0.0439, -0.0430, -0.0461 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctl_60nan: decoder 0.7501, bar's best 0.7929 (['hgb', 'lgbm']): -0.0429 [-0.0577, -0.0281], by seed -0.0294, -0.0538, -0.0455 -> better; mean fill's rmse_num_z at most nan in a fold
marf: better 3 / no difference 0 / worse 0 (fold-pair t, seed agreement)
marfctl: better 3 / no difference 0 / worse 0 (fold-pair t, seed agreement)
```

# Does the fill's downstream standing against the gaps left missing change off MCAR? (E192, T69; pre-registered 2026-11-29 12:28 GMT-3)

## Why

E186 to E189 ([75](75-sliced-utility.md), [76](76-sliced-fresh-seeds.md), [77](77-uncalibrated-utility.md),
[78](78-indicator-utility.md)) read what a classifier gains from the default's fill against the gaps left missing,
and every one of them on uniformly cut gaps (MCAR): the fill helps a forest on the numerical tables and costs it on
`kr-vs-kp` and `credit-g` from 40nan up, and on `kr-vs-kp` a flag column per feature recovers the loss. Whether any
of this holds when the gaps depend on other columns was never read.

The user's go: 2026-11-29, "vamos no 1", to my proposal of the same day (first made 2026-11-24): the default on the
MAR variants and their controls of `kr-vs-kp`, `credit-g` and `pendigits`, 54 runs, 8 to 9 h.

- **Question:** on each table, is the fill's standing against the gaps left missing different under MAR from what
  it is under the matched uniform control?
- **Expectation, written before the first cell (low confidence):** no "changes" call on any table; `pendigits`
  equivalent; `kr-vs-kp` equivalent or not settled; `credit-g` not settled.

## Design and rule (fixed before the first cell)

- **Variants (18):** `<table>_marf_<level>nan` and its control `<table>_marfctl_<level>nan` for `credit-g`, `kr-vs-kp`
  and `pendigits` at 20, 40 and 60nan, as `datasets/generate_mar_family.py` writes them. In a pair the same columns
  hold the same number of gaps and the driver columns are fully observed in both; under `marf` a column's hidden
  rows are drawn with weights that follow a score of the drivers (slope 1.5), under `marfctl` uniformly. The overall
  gap rate is 14%, 28% and 42%. Checked before the launch: no numerical column's scale collapses on any of the 18
  (the farthest hidden cell is 6.1 standard deviations out on the variant's own scale).
- **Arm:** `K`, the imputation default, tag `experiment = off-mcar-utility-2026-11-29`. **One deviation from "the
  checkout's default":** `pendigits`'s `marf` variants have a promoted configuration file (ADR 0018 and ADR 0037:
  the bigger encoder, batch 1024, 600 decode epochs) and their controls have none, so each `pendigits` control is
  trained with its `marf` sibling's resolved configuration, passed as an override (`large_batch.py`'s way). The two
  variants of a pair then differ in the gap pattern only. `off_mcar_utility_run.py --check` resolved all 18 before
  the launch: every pair trains with one configuration; on `credit-g` and `kr-vs-kp` the override equals the
  control's own resolution, on `pendigits` it changes `BATCH`, `DIM_FEED`, `ENCODER_FINAL_NORM`, `EPOCHS_DECODE`,
  `LAYERS`, `LR_DECODE` and `LR_PRE`.
- **Cells:** 18 variants × seeds 3141/5926/8979, five folds: 54 runs. These seeds have never run on these variants.
- **Downstream read (E189's, unchanged):** per cell, a random forest (500 trees, untuned) fitted on each table's own
  rows outside the test fold and scored by macro-F1 on the test fold, on seven tables: the gaps left missing,
  mean/mode, K's fill (each row filled by the fold in which it is a test row), the truth, and the last three again
  with one 0/1 flag column per feature. Logistic regression beside. CPU only, from the runs' fold ledgers.
- **Primary, per table:** D = [F1(K) − F1(missing)] on the `marf` variants minus the same on their controls, each
  side pooled over the three levels per (seed, fold): 15 replicates, on the same test rows on both sides (the pair
  shares rows, labels and folds; the reader asserts it). Called by `report_common.verdict` with a margin of 0.01
  macro-F1:
  - **MAR lowers the fill's standing** (or **raises** it) when the plain 95% t interval of D lies below (above)
    zero and every seed's mean D agrees in sign. Marked fragile when the interval corrected for fold dependence
    (Nadeau and Bengio) includes zero.
  - **equivalent** when neither holds and the plain interval lies within ±0.01.
  - **not settled** otherwise.
- **No study-level verdict.** The three per-table calls are the result. From E187's stored cells (MCAR, 20 to 60nan)
  I estimated the half-width D can reach before the first cell: about 0.003 on `pendigits`, 0.009 to 0.010 on
  `kr-vs-kp`, 0.015 to 0.022 on `credit-g`. So `credit-g` cannot come out equivalent by construction (its outcomes
  are a "changes" call or not settled), and `kr-vs-kp` is borderline.
- **Printed beside each primary line:** each side's own F1(K) − F1(missing). An "equivalent" where the control shows
  no loss is not "the loss carries over".
- **Beside, no call of the study's:** per pair (table and level) the same contrast over its 15 fold values; per
  table and mechanism the seven tables' levels, E189's contrasts and E189's rule for the flags; the other contrasts
  (flags against the fill alone, mean/mode and the truth against the gaps) under MAR minus the control; the
  primary's contrast for logistic regression; and the imputation side, K's induced `impute_score` minus the bar's
  best baseline per variant by the project's rule with a 1% margin, with the mean fill's worst fold.
- **What this cannot say:**
  - One gap draw per variant: seeds change the folds, the model and the forest, not the pattern. A call is about
    three draw pairs a table.
  - The control is not E186's MCAR: its driver columns are fully observed and its gap rates are lower, so nothing
    here is worded against E186 to E189's numbers.
  - One MAR mechanism at one slope, no MNAR, three tables, one untuned forest.
  - `pendigits`'s controls run a configuration the checkout would not give them.
  - Nothing here is corrected for the three tables.
- **What follows:** no default change and no ADR either way.
- **Read once, only with all 54 cells computed,** by
  `uv run --python 3.11 python -B scripts/experiments/off_mcar_utility.py --tally`, which refuses a partial set, a
  failed gate (a pair's two runs logging different hyperparameters, or a missing fold ledger) and a pair whose test
  folds differ. The reader was written before the first cell and its primary was run on fabricated cells
  (`--selftest`: a table where MAR lowers the fill by 0.03, one with no effect, one too noisy to call).

## Prior looks

- **No downstream read of a fill against the gaps left missing has been made on an off-MCAR variant** that I know
  of: E186 to E189 read MCAR variants only.
- **E187's stored cells (MCAR, seeds 1717/8484/9595, forest)** were read on 2026-11-29 to size the margin:
  F1(K) − F1(missing) pooled over 20, 40 and 60nan is +0.0045 on `credit-g` (SD over the 15 replicates 0.0193),
  −0.0185 on `kr-vs-kp` (0.0108) and +0.0386 on `pendigits` (0.0041).
- **The imputation side of these variants was seen before** on other seeds (E64 and E65 on 404/505/606; E84, E119,
  E121 and the hybrid studies on 101/202/303, 42/7/13 and three single seeds), never on 3141, 5926 or 8979.

## Run

- Runner `scripts/experiments/off_mcar_utility_run.py` through `c15_queue.sh`, four queues on gorgona8 (medusa1 runs
  nothing), shortest tables first, 2 threads a cell. State directory
  `/scratch2/diogoneiss/trident-2026-11-29-off-mcar-utility`. Tracked in MLflow on the leader.
- The downstream cells are computed on the CPU as runs finish (`off_mcar_utility.py --jobs`), and no F1 is looked
  at before the tally. When the first pinned `pendigits` control ends, `--gate` is run to confirm its ledgers
  exist and its hyperparameters equal its sibling's.
- A cell that fails is rerun and the failure recorded here.

## Outcome (read once 2026-11-29 20:55 GMT-3; written 2026-11-29 20:58 GMT-3)

**Note of 2026-12-01 08:26 GMT-3:** the contrast E194 printed beside its read (draw 1 minus draws 2 to 4) was tested by rule on fresh seeds as E196 ([ticket 85](85-off-mcar-contrast.md)): −0.0097 [−0.0183, −0.0011], corrected [−0.0295, +0.0101], one seed of three positive: not settled. On those seeds draw 1's own D reads −0.0051 [−0.0138, +0.0035] (not settled), draws 2 to 4 together +0.0045 [+0.0016, +0.0075] ("MAR raises", fragile) and the four draws together +0.0021 [−0.0013, +0.0055] (equivalent within 0.01).

**Note of 2026-11-30 12:52 GMT-3:** E192's draw was rerun on E193's seeds as E194 ([ticket 83](83-off-mcar-reseed.md)): D =
−0.0043 [−0.0089, +0.0004], equivalent within 0.01, so the draw and the seeds stay unseparated. Beside and without
a call, the draw minus E193's three draws on the same seeds and folds reads −0.0114 [−0.0163, −0.0065], the
corrected interval ending at zero.

**Note of 2026-11-30 05:55 GMT-3:** the `kr-vs-kp` call did not repeat. On three new gap draws and fresh seeds
(E193, [ticket 82](82-off-mcar-draws.md)) the same contrast reads +0.0071 [+0.0035, +0.0108], the opposite sign,
also fragile. The Outcome below is left as written.

**Three per-table calls, no study verdict.** `kr-vs-kp`: MAR lowers the fill's standing, fragile. `pendigits`:
equivalent within 0.01. `credit-g`: not settled. The expectation written before the first cell (no "changes" call)
failed on `kr-vs-kp` and held on the other two.

D is [F1(K) − F1(missing)] under MAR minus the same under the control, 15 replicates, forest, macro-F1:

| table | D [95%] | corrected for fold dependence | by seed (3141, 5926, 8979) | K − missing, MAR | K − missing, control | call |
|---|---|---|---|---|---|---|
| `credit-g` | +0.0050 [−0.0142, +0.0243] | [−0.0391, +0.0492] | −0.0176, +0.0269, +0.0057 | +0.0153 | +0.0103 | not settled |
| `kr-vs-kp` | −0.0068 [−0.0126, −0.0010] | [−0.0202, +0.0066] | −0.0067, −0.0057, −0.0080 | −0.0262 | −0.0194 | MAR lowers the fill's standing (fragile) |
| `pendigits` | +0.0008 [−0.0005, +0.0021] | [−0.0022, +0.0038] | +0.0011, +0.0009, +0.0005 | +0.0088 | +0.0080 | equivalent within 0.01 |

- **`kr-vs-kp`, what the call is and is not.**
  - It is small: the point estimate is below the 0.01 margin, and the interval runs from a tenth of the margin to
    just past it, so it excludes neither a negligible effect nor one at the margin. The corrected interval
    includes zero, and no single level settles (−0.0080, −0.0021, −0.0103, each "not settled").
  - The fill loses to the gaps left missing on both sides (−0.0262 under MAR, −0.0194 under the control), the
    direction E186 and E187 saw under MCAR.
  - From the printed levels, MAR against the control: the gaps left missing score 0.8414 against 0.8312 (+0.0102),
    mean/mode 0.8214 against 0.8105 (+0.0109), K's fill 0.8153 against 0.8118 (+0.0035), the truth 0.9920 on both.
    So under this MAR draw the forest does better on the table with gaps, mean/mode keeps pace with it
    (F1(naive) − F1(missing), MAR minus control: +0.0007, equivalent), and K's fill rises by less. The call is
    "the fill gains less than the gaps do", not "the fill gets worse". These level differences carry no interval.
  - The line F1(truth) − F1(missing) (−0.0103, labelled "MAR lowers the fill's standing") is the rule's label
    reused: with the truth equal on both sides, it measures the rise of the table with gaps.
  - One gap draw per variant, so the call does not separate the mechanism from these three draw pairs. It is not
    a general claim about MAR.
- **`pendigits`.** Equivalent at the table and at each level (−0.0003, +0.0007, +0.0021). The fill is ahead of the
  gaps left missing by almost the same on both sides (+0.0088 and +0.0080). The controls ran their `marf`
  sibling's configuration, as registered.
- **`credit-g`.** Not settled, as it had to be unless a "changes" call came: half-width 0.019, seeds disagreeing
  in sign. The fill is ahead of the gaps under MAR (+0.0153, called "K") and "no difference" under the control
  (+0.0103); the difference between those two lines is D, and D is not called.
- **Logistic regression, beside, disagrees with the forest on `pendigits`:** −0.0069 [−0.0094, −0.0043], corrected
  [−0.0128, −0.0010], the only "MAR lowers" in the printout that is not fragile. Its plain interval lies inside
  ±0.01 and the corrected one reaches past −0.01: a called difference whose estimate is smaller than the margin. For logistic regression "missing" is not the gaps left missing
  (`sliced_utility._learner`): a categorical gap is its own level and a numerical gap is filled by the column's
  mean with a flag column. On `pendigits`, all numerical, the contrast is K's fill against the mean fill with
  flags, where the fill leads by +0.0578 under MAR and +0.0647 under the control. On `kr-vs-kp` it reads −0.0065
  (fragile), the forest's size and sign (K ahead of the own-level coding by +0.0007 under MAR, +0.0072 under the
  control). No study role.
- **E189's flags, beside.** On `kr-vs-kp` E189's rule reads "accounts for the loss" on both sides by the plain
  intervals (share of the loss 0.85 under MAR, 1.29 under the control); under MAR it is fragile, and by the
  corrected intervals it prints "no read" there, because mean/mode with flags is not within half the loss of the
  gaps left missing. What the flags add to the fill does not differ between MAR and the
  control (`kr-vs-kp` −0.0028 and `pendigits` +0.0001, both equivalent; `credit-g` not settled). The fill with
  flags against the gaps on `kr-vs-kp`: −0.0040 under MAR ("no difference"), +0.0056 under the control, MAR minus
  control −0.0096 (fragile).
- **Imputation side, beside.** K's output is better than the bar's best baseline on 18 of 18 variants (9 of 9
  under MAR, 9 of 9 under the control). The `nan` on `kr-vs-kp` is the mean fill's `rmse_num_z` on a table with
  no numerical column.

**What this does not say**

- One gap draw per variant, one MAR mechanism at one slope, three tables, one untuned forest, nothing corrected
  for the three tables. Confirming the `kr-vs-kp` call needs new gap draws: a new study, the user's decision.
- The control is not E186 and E187's MCAR (driver columns fully observed, per-column gap counts matched to the MAR
  variant), so its `credit-g` and `kr-vs-kp` numbers neither replicate nor contradict those studies.
- `credit-g` gives no evidence either way; "not settled" is not "no change".

**Run record**

- 54 runs on gorgona8, 2026-11-29 12:29 to 20:55 GMT-3, four queues, no failed cell and no rerun. The store holds
  54 `FINISHED` parents under `experiment = off-mcar-utility-2026-11-29`, one per variant and seed.
- The downstream cells were computed on the CPU while runs finished; no F1 was looked at before 20:55 GMT-3. A
  cell was computed as soon as its run's `cv_summary.json` existed, so possibly while the run was still logging;
  checked by script after the read: in 54 of 54 runs the newest fold ledger is not newer than `cv_summary.json`
  and the cell's CSV is not older than it, so every cell read final ledgers. The tally ran after the last run
  ended (20:55:29).
- Checked by script after writing: the 54 four-decimal numbers of this Outcome that are not derived appear in the
  printout; the three derived ones are the level differences +0.0102, +0.0109 and +0.0035. `kr-vs-kp`'s 36
  features are all in its categorical list.
- **Deviation from the Run section:** `--gate` was to be run when the first pinned `pendigits` control ended. It
  was run only at the end (20:54 GMT-3, and again inside the tally): 54 cells checked, 0 failures. A failure
  would have cost GPU hours, not the read.
- No default change and no ADR.

**The registered printout, unedited** (`off_mcar_utility.py --tally`, 128 lines):

```
gate: 54 finished cells with a finished sibling checked, 0 failures
## E192: macro-F1 of a forest fitted on each table's own rows; 18 variants (marf and its control marfctl at 20/40/60nan on credit-g, kr-vs-kp, pendigits), seeds 3141/5926/8979; 54 cells, every pair on the same test folds

### Primary, per table: [F1(K) − F1(missing)] under MAR minus the same under the control, pooled over the three levels per (seed, fold), 15 replicates; plain 95% t interval with every seed agreeing in sign, margin 0.01 (NB: corrected)
- credit-g: +0.0050 [-0.0142, +0.0243] (NB [-0.0391, +0.0492]), by seed -0.0176, +0.0269, +0.0057 -> not settled
  - marf, F1(K) − F1(missing): +0.0153 [+0.0047, +0.0260] (NB [-0.0092, +0.0398]) -> K
  - marfctl, F1(K) − F1(missing): +0.0103 [-0.0029, +0.0235] (NB [-0.0201, +0.0407]) -> no difference
- kr-vs-kp: -0.0068 [-0.0126, -0.0010] (NB [-0.0202, +0.0066]), by seed -0.0067, -0.0057, -0.0080 -> MAR lowers the fill's standing (fragile: the corrected interval includes 0)
  - marf, F1(K) − F1(missing): -0.0262 [-0.0314, -0.0210] (NB [-0.0381, -0.0142]) -> missing
  - marfctl, F1(K) − F1(missing): -0.0194 [-0.0229, -0.0159] (NB [-0.0274, -0.0113]) -> missing
- pendigits: +0.0008 [-0.0005, +0.0021] (NB [-0.0022, +0.0038]), by seed +0.0011, +0.0009, +0.0005 -> equivalent within 0.01
  - marf, F1(K) − F1(missing): +0.0088 [+0.0077, +0.0100] (NB [+0.0062, +0.0115]) -> K
  - marfctl, F1(K) − F1(missing): +0.0080 [+0.0067, +0.0094] (NB [+0.0049, +0.0111]) -> K
MAR lowers the fill's standing: kr-vs-kp
MAR raises the fill's standing: none
equivalent within 0.01: pendigits
not settled: credit-g

### Beside, per pair (table and level), 15 fold values: [F1(K) − F1(missing)] under MAR minus the control
- credit-g 20nan: +0.0017 [-0.0181, +0.0215] (NB [-0.0438, +0.0472]), by seed -0.0242, +0.0202, +0.0091 -> not settled
- credit-g 40nan: +0.0237 [-0.0049, +0.0523] (NB [-0.0421, +0.0895]), by seed +0.0002, +0.0378, +0.0330 -> not settled
- credit-g 60nan: -0.0102 [-0.0391, +0.0187] (NB [-0.0767, +0.0562]), by seed -0.0287, +0.0228, -0.0249 -> not settled
- kr-vs-kp 20nan: -0.0080 [-0.0167, +0.0008] (NB [-0.0281, +0.0122]), by seed -0.0065, -0.0063, -0.0110 -> not settled
- kr-vs-kp 40nan: -0.0021 [-0.0131, +0.0089] (NB [-0.0275, +0.0232]), by seed -0.0059, +0.0034, -0.0039 -> not settled
- kr-vs-kp 60nan: -0.0103 [-0.0213, +0.0007] (NB [-0.0357, +0.0151]), by seed -0.0076, -0.0141, -0.0092 -> not settled
- pendigits 20nan: -0.0003 [-0.0018, +0.0013] (NB [-0.0039, +0.0034]), by seed -0.0017, +0.0014, -0.0006 -> equivalent within 0.01
- pendigits 40nan: +0.0007 [-0.0016, +0.0030] (NB [-0.0046, +0.0059]), by seed +0.0017, +0.0011, -0.0008 -> equivalent within 0.01
- pendigits 60nan: +0.0021 [-0.0011, +0.0053] (NB [-0.0053, +0.0095]), by seed +0.0032, +0.0001, +0.0029 -> equivalent within 0.01

### Beside, per table and mechanism (pooled over the three levels per (seed, fold)): levels and E189's contrasts
- credit-g marf: missing 0.6260, naive 0.6356, K 0.6414, truth 0.6623, naive+ind 0.6135, K+ind 0.6186, truth+ind 0.6348
  - F1(K) − F1(missing): +0.0153 [+0.0047, +0.0260] (NB [-0.0092, +0.0398]) -> K
  - F1(K+ind) − F1(K): -0.0227 [-0.0328, -0.0127] (NB [-0.0459, +0.0004]) -> K
  - F1(K+ind) − F1(missing): -0.0074 [-0.0177, +0.0029] (NB [-0.0310, +0.0162]) -> no difference
  - F1(naive) − F1(missing): +0.0096 [+0.0023, +0.0168] (NB [-0.0072, +0.0263]) -> naive
  - F1(naive+ind) − F1(missing): -0.0126 [-0.0229, -0.0023] (NB [-0.0363, +0.0111]) -> missing
  - F1(truth) − F1(missing): +0.0362 [+0.0246, +0.0478] (NB [+0.0096, +0.0629]) -> truth
  - E189's rule: loss -0.0153 (lower end -0.0260); gate F1(naive+ind) − F1(missing) lower end -0.0229 against +0.0077; F1(K+ind) − F1(K) -0.0227 [-0.0328, -0.0127]; F1(K+ind) − F1(missing) upper end +0.0029 -> no read (the loss F1(missing) − F1(K) is not above 0)
- credit-g marfctl: missing 0.6129, naive 0.6268, K 0.6232, truth 0.6626, naive+ind 0.5975, K+ind 0.5944, truth+ind 0.6336
  - F1(K) − F1(missing): +0.0103 [-0.0029, +0.0235] (NB [-0.0201, +0.0407]) -> no difference
  - F1(K+ind) − F1(K): -0.0289 [-0.0379, -0.0198] (NB [-0.0497, -0.0080]) -> K
  - F1(K+ind) − F1(missing): -0.0186 [-0.0278, -0.0093] (NB [-0.0399, +0.0028]) -> missing
  - F1(naive) − F1(missing): +0.0138 [+0.0048, +0.0229] (NB [-0.0069, +0.0346]) -> naive
  - F1(naive+ind) − F1(missing): -0.0154 [-0.0223, -0.0085] (NB [-0.0313, +0.0006]) -> missing
  - F1(truth) − F1(missing): +0.0497 [+0.0361, +0.0632] (NB [+0.0185, +0.0808]) -> truth
  - E189's rule: loss -0.0103 (lower end -0.0235); gate F1(naive+ind) − F1(missing) lower end -0.0223 against +0.0052; F1(K+ind) − F1(K) -0.0289 [-0.0379, -0.0198]; F1(K+ind) − F1(missing) upper end -0.0093 -> no read (the loss F1(missing) − F1(K) is not above 0)
- kr-vs-kp marf: missing 0.8414, naive 0.8214, K 0.8153, truth 0.9920, naive+ind 0.8335, K+ind 0.8375, truth+ind 0.9712
  - F1(K) − F1(missing): -0.0262 [-0.0314, -0.0210] (NB [-0.0381, -0.0142]) -> missing
  - F1(K+ind) − F1(K): +0.0222 [+0.0182, +0.0262] (NB [+0.0130, +0.0313]) -> K+ind
  - F1(K+ind) − F1(missing): -0.0040 [-0.0084, +0.0005] (NB [-0.0142, +0.0063]) -> no difference
  - F1(naive) − F1(missing): -0.0200 [-0.0245, -0.0156] (NB [-0.0303, -0.0098]) -> missing
  - F1(naive+ind) − F1(missing): -0.0079 [-0.0114, -0.0044] (NB [-0.0160, +0.0002]) -> missing
  - F1(truth) − F1(missing): +0.1505 [+0.1448, +0.1563] (NB [+0.1373, +0.1637]) -> truth
  - E189's rule: loss +0.0262 (lower end +0.0210); gate F1(naive+ind) − F1(missing) lower end -0.0114 against -0.0131; F1(K+ind) − F1(K) +0.0222 [+0.0182, +0.0262], as a share of the loss +0.85 [+0.70, +1.00]; F1(K+ind) − F1(missing) upper end +0.0005 -> accounts for the loss (fragile; corrected: no read (flags do not stand in for the gaps: mean/mode with flags is not within half the loss of the gaps left missing))
- kr-vs-kp marfctl: missing 0.8312, naive 0.8105, K 0.8118, truth 0.9920, naive+ind 0.8246, K+ind 0.8368, truth+ind 0.9736
  - F1(K) − F1(missing): -0.0194 [-0.0229, -0.0159] (NB [-0.0274, -0.0113]) -> missing
  - F1(K+ind) − F1(K): +0.0250 [+0.0215, +0.0285] (NB [+0.0169, +0.0331]) -> K+ind
  - F1(K+ind) − F1(missing): +0.0056 [+0.0021, +0.0091] (NB [-0.0024, +0.0137]) -> K+ind
  - F1(naive) − F1(missing): -0.0207 [-0.0246, -0.0168] (NB [-0.0298, -0.0117]) -> missing
  - F1(naive+ind) − F1(missing): -0.0065 [-0.0078, -0.0053] (NB [-0.0094, -0.0037]) -> missing
  - F1(truth) − F1(missing): +0.1608 [+0.1559, +0.1657] (NB [+0.1495, +0.1720]) -> truth
  - E189's rule: loss +0.0194 (lower end +0.0159); gate F1(naive+ind) − F1(missing) lower end -0.0078 against -0.0097; F1(K+ind) − F1(K) +0.0250 [+0.0215, +0.0285], as a share of the loss +1.29 [+1.11, +1.47]; F1(K+ind) − F1(missing) upper end +0.0091 -> accounts for the loss
- pendigits marf: missing 0.9678, naive 0.9650, K 0.9767, truth 0.9920, naive+ind 0.9612, K+ind 0.9756, truth+ind 0.9898
  - F1(K) − F1(missing): +0.0088 [+0.0077, +0.0100] (NB [+0.0062, +0.0115]) -> K
  - F1(K+ind) − F1(K): -0.0010 [-0.0015, -0.0006] (NB [-0.0021, -0.0000]) -> K
  - F1(K+ind) − F1(missing): +0.0078 [+0.0066, +0.0090] (NB [+0.0051, +0.0105]) -> K+ind
  - F1(naive) − F1(missing): -0.0028 [-0.0039, -0.0018] (NB [-0.0052, -0.0004]) -> missing
  - F1(naive+ind) − F1(missing): -0.0066 [-0.0076, -0.0056] (NB [-0.0090, -0.0043]) -> missing
  - F1(truth) − F1(missing): +0.0241 [+0.0228, +0.0255] (NB [+0.0210, +0.0273]) -> truth
  - E189's rule: loss -0.0088 (lower end -0.0100); gate F1(naive+ind) − F1(missing) lower end -0.0076 against +0.0044; F1(K+ind) − F1(K) -0.0010 [-0.0015, -0.0006]; F1(K+ind) − F1(missing) upper end +0.0090 -> no read (the loss F1(missing) − F1(K) is not above 0)
- pendigits marfctl: missing 0.9675, naive 0.9637, K 0.9755, truth 0.9919, naive+ind 0.9607, K+ind 0.9743, truth+ind 0.9900
  - F1(K) − F1(missing): +0.0080 [+0.0067, +0.0094] (NB [+0.0049, +0.0111]) -> K
  - F1(K+ind) − F1(K): -0.0012 [-0.0016, -0.0007] (NB [-0.0023, -0.0000]) -> K
  - F1(K+ind) − F1(missing): +0.0069 [+0.0057, +0.0080] (NB [+0.0042, +0.0095]) -> K+ind
  - F1(naive) − F1(missing): -0.0037 [-0.0045, -0.0029] (NB [-0.0055, -0.0019]) -> missing
  - F1(naive+ind) − F1(missing): -0.0068 [-0.0075, -0.0061] (NB [-0.0084, -0.0052]) -> missing
  - F1(truth) − F1(missing): +0.0245 [+0.0234, +0.0256] (NB [+0.0220, +0.0270]) -> truth
  - E189's rule: loss -0.0080 (lower end -0.0094); gate F1(naive+ind) − F1(missing) lower end -0.0075 against +0.0040; F1(K+ind) − F1(K) -0.0012 [-0.0016, -0.0007]; F1(K+ind) − F1(missing) upper end +0.0080 -> no read (the loss F1(missing) − F1(K) is not above 0)

### Beside: the other contrasts under MAR minus the control, per table (the primary's rule, no study role)
- F1(K+ind) − F1(K), credit-g: +0.0061 [-0.0093, +0.0216] (NB [-0.0294, +0.0417]), by seed +0.0274, -0.0104, +0.0014 -> not settled
- F1(K+ind) − F1(K), kr-vs-kp: -0.0028 [-0.0083, +0.0027] (NB [-0.0154, +0.0098]), by seed -0.0024, -0.0068, +0.0008 -> equivalent within 0.01
- F1(K+ind) − F1(K), pendigits: +0.0001 [-0.0006, +0.0008] (NB [-0.0015, +0.0017]), by seed -0.0000, +0.0006, -0.0002 -> equivalent within 0.01
- F1(K+ind) − F1(missing), credit-g: +0.0112 [-0.0036, +0.0259] (NB [-0.0227, +0.0450]), by seed +0.0098, +0.0165, +0.0071 -> not settled
- F1(K+ind) − F1(missing), kr-vs-kp: -0.0096 [-0.0149, -0.0043] (NB [-0.0217, +0.0025]), by seed -0.0091, -0.0124, -0.0072 -> MAR lowers the fill's standing (fragile: the corrected interval includes 0)
- F1(K+ind) − F1(missing), pendigits: +0.0009 [-0.0002, +0.0021] (NB [-0.0017, +0.0036]), by seed +0.0010, +0.0014, +0.0003 -> equivalent within 0.01
- F1(naive) − F1(missing), credit-g: -0.0043 [-0.0189, +0.0104] (NB [-0.0379, +0.0294]), by seed +0.0015, +0.0038, -0.0182 -> not settled
- F1(naive) − F1(missing), kr-vs-kp: +0.0007 [-0.0058, +0.0072] (NB [-0.0142, +0.0156]), by seed +0.0000, +0.0009, +0.0011 -> equivalent within 0.01
- F1(naive) − F1(missing), pendigits: +0.0009 [-0.0005, +0.0023] (NB [-0.0023, +0.0041]), by seed +0.0008, +0.0013, +0.0007 -> equivalent within 0.01
- F1(naive+ind) − F1(missing), credit-g: +0.0028 [-0.0093, +0.0149] (NB [-0.0249, +0.0305]), by seed +0.0012, -0.0023, +0.0094 -> not settled
- F1(naive+ind) − F1(missing), kr-vs-kp: -0.0014 [-0.0054, +0.0027] (NB [-0.0107, +0.0079]), by seed +0.0003, +0.0014, -0.0057 -> equivalent within 0.01
- F1(naive+ind) − F1(missing), pendigits: +0.0001 [-0.0013, +0.0015] (NB [-0.0031, +0.0033]), by seed +0.0009, -0.0002, -0.0003 -> equivalent within 0.01
- F1(truth) − F1(missing), credit-g: -0.0134 [-0.0258, -0.0011] (NB [-0.0418, +0.0149]), by seed -0.0185, -0.0030, -0.0189 -> MAR lowers the fill's standing (fragile: the corrected interval includes 0)
- F1(truth) − F1(missing), kr-vs-kp: -0.0103 [-0.0155, -0.0050] (NB [-0.0223, +0.0018]), by seed -0.0092, -0.0096, -0.0119 -> MAR lowers the fill's standing (fragile: the corrected interval includes 0)
- F1(truth) − F1(missing), pendigits: -0.0003 [-0.0018, +0.0011] (NB [-0.0036, +0.0029]), by seed -0.0002, +0.0002, -0.0010 -> equivalent within 0.01

### Beside: logistic regression fitted on each table's own rows, the primary's contrast
- credit-g: +0.0029 [-0.0101, +0.0158] (NB [-0.0269, +0.0327]), by seed +0.0050, +0.0065, -0.0029 -> not settled
  - marf, F1(K) − F1(missing): +0.0022 [-0.0104, +0.0149] (NB [-0.0269, +0.0313]) -> no difference
  - marfctl, F1(K) − F1(missing): -0.0007 [-0.0087, +0.0074] (NB [-0.0191, +0.0178]) -> no difference
- kr-vs-kp: -0.0065 [-0.0111, -0.0019] (NB [-0.0171, +0.0041]), by seed -0.0037, -0.0116, -0.0042 -> MAR lowers the fill's standing (fragile: the corrected interval includes 0)
  - marf, F1(K) − F1(missing): +0.0007 [-0.0034, +0.0047] (NB [-0.0086, +0.0100]) -> no difference
  - marfctl, F1(K) − F1(missing): +0.0072 [+0.0031, +0.0112] (NB [-0.0021, +0.0165]) -> K
- pendigits: -0.0069 [-0.0094, -0.0043] (NB [-0.0128, -0.0010]), by seed -0.0057, -0.0082, -0.0067 -> MAR lowers the fill's standing
  - marf, F1(K) − F1(missing): +0.0578 [+0.0563, +0.0592] (NB [+0.0544, +0.0611]) -> K
  - marfctl, F1(K) − F1(missing): +0.0647 [+0.0625, +0.0669] (NB [+0.0596, +0.0697]) -> K

### Beside, the imputation side: K's induced impute_score minus the bar's best baseline, 15 fold pairs, margin 1% of the bar
- credit-g_marf_20nan: decoder 0.9199, bar's best 0.9410 (['hgb', 'lgbm']): -0.0211 [-0.0396, -0.0025], by seed -0.0199, -0.0166, -0.0267 -> better; mean fill's rmse_num_z at most 1.058 in a fold
- credit-g_marfctl_20nan: decoder 0.8869, bar's best 0.9100 (['hgb']): -0.0231 [-0.0418, -0.0044], by seed -0.0215, -0.0361, -0.0117 -> better; mean fill's rmse_num_z at most 1.182 in a fold
- credit-g_marf_40nan: decoder 0.9093, bar's best 0.9507 (['hgb', 'knn10']): -0.0414 [-0.0561, -0.0268], by seed -0.0335, -0.0422, -0.0486 -> better; mean fill's rmse_num_z at most 1.071 in a fold
- credit-g_marfctl_40nan: decoder 0.9068, bar's best 0.9344 (['hgb', 'knn10']): -0.0276 [-0.0402, -0.0150], by seed -0.0139, -0.0359, -0.0330 -> better; mean fill's rmse_num_z at most 1.123 in a fold
- credit-g_marf_60nan: decoder 0.9261, bar's best 0.9633 (['knn10']): -0.0372 [-0.0471, -0.0273], by seed -0.0355, -0.0361, -0.0402 -> better; mean fill's rmse_num_z at most 1.097 in a fold
- credit-g_marfctl_60nan: decoder 0.9312, bar's best 0.9496 (['knn10']): -0.0184 [-0.0290, -0.0078], by seed -0.0161, -0.0169, -0.0221 -> better; mean fill's rmse_num_z at most 1.060 in a fold
- kr-vs-kp_marf_20nan: decoder 0.5795, bar's best 0.5939 (['hgb', 'lgbm']): -0.0144 [-0.0241, -0.0048], by seed -0.0219, -0.0079, -0.0136 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctl_20nan: decoder 0.5659, bar's best 0.5908 (['hgb', 'lgbm']): -0.0249 [-0.0386, -0.0112], by seed -0.0257, -0.0255, -0.0234 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marf_40nan: decoder 0.6653, bar's best 0.6956 (['lgbm']): -0.0303 [-0.0411, -0.0195], by seed -0.0342, -0.0291, -0.0277 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctl_40nan: decoder 0.6552, bar's best 0.6904 (['hgb', 'lgbm']): -0.0352 [-0.0453, -0.0251], by seed -0.0283, -0.0381, -0.0392 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marf_60nan: decoder 0.7408, bar's best 0.7893 (['hgb', 'lgbm']): -0.0485 [-0.0585, -0.0385], by seed -0.0348, -0.0532, -0.0576 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctl_60nan: decoder 0.7512, bar's best 0.7897 (['lgbm']): -0.0385 [-0.0464, -0.0307], by seed -0.0445, -0.0396, -0.0315 -> better; mean fill's rmse_num_z at most nan in a fold
- pendigits_marf_20nan: decoder 0.2818, bar's best 0.3008 (['knn5']): -0.0190 [-0.0245, -0.0135], by seed -0.0159, -0.0195, -0.0215 -> better; mean fill's rmse_num_z at most 1.056 in a fold
- pendigits_marfctl_20nan: decoder 0.2806, bar's best 0.3047 (['knn5']): -0.0241 [-0.0273, -0.0209], by seed -0.0259, -0.0234, -0.0231 -> better; mean fill's rmse_num_z at most 1.014 in a fold
- pendigits_marf_40nan: decoder 0.3160, bar's best 0.3561 (['knn5']): -0.0400 [-0.0431, -0.0370], by seed -0.0353, -0.0431, -0.0417 -> better; mean fill's rmse_num_z at most 1.112 in a fold
- pendigits_marfctl_40nan: decoder 0.3224, bar's best 0.3731 (['hgb']): -0.0507 [-0.0548, -0.0466], by seed -0.0516, -0.0499, -0.0506 -> better; mean fill's rmse_num_z at most 1.010 in a fold
- pendigits_marf_60nan: decoder 0.3498, bar's best 0.4115 (['knn5']): -0.0618 [-0.0647, -0.0588], by seed -0.0630, -0.0614, -0.0609 -> better; mean fill's rmse_num_z at most 1.183 in a fold
- pendigits_marfctl_60nan: decoder 0.3724, bar's best 0.4301 (['hgb', 'lgbm']): -0.0577 [-0.0609, -0.0546], by seed -0.0574, -0.0586, -0.0572 -> better; mean fill's rmse_num_z at most 1.005 in a fold
marf: better 9 / no difference 0 / worse 0 (fold-pair t, seed agreement)
marfctl: better 9 / no difference 0 / worse 0 (fold-pair t, seed agreement)
```

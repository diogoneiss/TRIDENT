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

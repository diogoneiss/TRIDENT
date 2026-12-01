# Does the default's standing against the bar hold on `biodeg`, the confirmation table, on fresh seeds? (E195, T73; pre-registered 2026-11-30 22:29 GMT-3)

## Why

ADR 0026 (the confirmation protocol and its splits, 2026-11-30) made `biodeg` a confirmation table, whole: nothing
is tuned, chosen or developed on it from that date. This is the first read of it in that role: the unchanged
default against the bar's best baseline at every MCAR level, on seeds nothing has run.

The user's go: 2026-11-30, "Rode 1 2 e 3", to my proposal of the same day (study 2: `biodeg` on fresh seeds, 12
cells, about 1 h).

- **Hypothesis:** on `biodeg` the default decoder's fills are better than the best baseline of the bar's at every
  level of gaps.
- **Expectation, written before the first cell:** better on all four, with 80nan the closest. In E44 (seeds
  707/808/909) the decoder minus the bar's best was −0.0759 at 40nan and −0.0288 at 80nan.

## Design and rule (fixed before the first cell)

E190's and E191's (tickets [79](79-wide-table-standing.md) and [80](80-wide-table-nomao.md)), on this table.

- **Table:** `biodeg` (1,055 rows, 41 numerical features, 2 classes), variants `biodeg_20nan`, `_40nan`,
  `_60nan`, `_80nan`: the MCAR files in the checkout, unchanged.
- **Arm:** `K`, the imputation defaults of the checkout with no other flag. `biodeg` has no promoted file; the
  four variants resolve to one configuration (printed below). The baselines are scored by the run itself on the
  same cells.
- **Cells:** 4 variants × seeds 1123/5813/2917, five folds each: 12 runs on gorgona8, four at a time. The seeds
  appear in no store parameter, document, script or state directory (checked by script on this date).
- **Splits:** ADR 0026's, the development set's: `StratifiedKFold` with 5 folds by the run's seed, no grouped
  splits.
- **Population and readout:** the induced cells; the run's headline `impute/induced/impute_score` (calibrated from
  40nan up by ADR 0027, the uncalibrated output at 20nan).
- **Primary:** per variant, the decoder's `impute_score` minus the bar's best baseline's
  (`report_common.opponent(frame, "bar")`: the best of mean/mode, kNN-5, kNN-10, HGB and LightGBM, chosen once per
  run on its cross-validation mean), paired per (seed, fold), 15 replicates, by `report_common.verdict`: **better**
  (or **worse**) when the plain 95% t interval lies below (above) zero and every seed's mean agrees in sign;
  **equivalent** when neither holds and the interval lies within 1% of the opponent's mean; otherwise no difference.
- **Study-level call:** **supported** with "better" on all four variants, **refuted** with "better" on none,
  **mixed** otherwise.
- **Beside, same rule, no study-level call:** the decoder against the strong tier the runs log
  (`report_common.opponent(frame, "strong_live")`). Descriptive: every scored imputer's means and the wall times.
- **What this cannot say:**
  - **It is the untuned bar.** E44's primary was the bar tuned on the validation gaps, a harder opponent: there
    `biodeg_80nan` was "neither" (+0.0025 against the tuned bar). "Supported" here says nothing about the tuned bar.
  - **`biodeg` is not a table the defaults never saw.** Its 20 and 60nan levels were development variants and the
    other two were read by later studies (ADR 0026). A result here is a confirmation on fresh seeds, on a table the
    defaults have seen. The clean test is E197's, on tables never run.
  - MCAR only, one seed set, no TabPFN.
  - **ADR 0026's twin split is not read:** E44 found 0.5% of `biodeg`'s scored cells to be twins and no fold with
    enough of them to score.
- **What follows:** no default change and no ADR either way.
- **Read once, only with all 12 runs done,** by
  `WIDE_TABLE=biodeg QUEUE_STATE=/scratch2/diogoneiss/trident-2026-11-30-biodeg-confirmation uv run --python 3.11 python -B scripts/experiments/wide_table_report.py`,
  which refuses a missing cell. The report is E191's, unchanged; the runner gained the table and its seeds (the two
  wide tables keep 42/7/13). Its code was not run on a `biodeg` run before this commit.

## Resolved configuration (by script, before the first cell)

All four variants resolve to the same configuration (sha256 of the sorted JSON starts `4e9b95103659`):

```
{"BATCH": 256, "DECODER_HEADS": "batched", "DECODE_CALIBRATION": "auto", "DECODE_CHECKPOINT": "induced", "DECODE_ENCODER_LR_SCALE": 1.0, "DECODE_FREEZE_EPOCHS": 0, "DECODE_GAP_TOKEN": "mask", "DECODE_MASK_WEIGHTING": "uniform", "DECODE_METRIC": "impute_score", "DECODE_PATIENCE": 0, "DECODE_SW_WEIGHT": 0.0, "DIM": 128, "DIM_FEED": 32, "DROPOUT": 0.2, "EMBEDDING_LOOKUP": "per_column", "ENCODER_FINAL_NORM": "none", "EPOCHS_DECODE": 450, "EPOCHS_PRE": 300, "EVAL_MASK_RATE": 0.2, "HEADS": 16, "HIDDEN_DIM": 16, "LAMBDA_NUM": 1.0, "LAYERS": 2, "LR_DECODE": 0.001, "LR_PRE": 0.00034, "LR_SCHEDULER": "cosine", "MIN_STEPS_PER_EPOCH": 0, "PRETRAIN_GAP_TOKEN": "null", "PRETRAIN_OBJECTIVE": "embedding_normalized", "PROB_MASCARA": 0.5, "TRAIN_ROWS": 0, "WEIGHT_DECAY_DECODE": 0.0019, "WEIGHT_DECAY_PRE": 0.005}
```

## Outcome

Not read yet.

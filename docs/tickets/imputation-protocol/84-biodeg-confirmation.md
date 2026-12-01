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

## Outcome (read 2026-12-01 00:38 GMT-3, written 2026-12-01 00:40 GMT-3): supported

Read once, with the 12 runs done (queues complete 00:30 GMT-3, no failed cell). The reader exited 0 with nothing on
its error stream; its printout is below, unedited and whole.

**Checked before the read, with no score shown:** 12 `cv_summary.json` and five fold ledgers per run; 12 finished
parent runs under `biodeg-confirmation-2026-11-30` in the store, four per seed, all on gorgona8. The runs'
`hyperparameters.json` are equal within a level; `biodeg_20nan`'s differ from the other three levels' in
`DECODE_CALIBRATION` only (`none` against `gaps`), which is the default's `auto` resolved per level (ADR 0027).
Four runs carry commit 1d05f6c and eight c44db31 (E196's and E197's pre-registrations were committed while the
cells ran); `git diff 1d05f6c c44db31 -- src train.py main.py` is empty.

```
biodeg_20nan: decoder 0.5935 over 15 folds
  decoder - bar (0.6416, best by run: ['hgb', 'lgbm']): -0.0480 [-0.0687, -0.0274], by seed -0.0580, -0.0279, -0.0582 -> better
  decoder - strong_live (0.6257, best by run: ['missforest']): -0.0322 [-0.0561, -0.0082], by seed -0.0419, -0.0199, -0.0347 -> better
  mean impute_score: decoder 0.5935, missforest 0.6257, hgb 0.6418, lgbm 0.6425, ice 0.6486, condexp 0.6975, knn5 0.7200, knn10 0.7429, softimpute 0.7594, mean_mode 1.0000
  mean rmse_num_z: decoder 0.8842, missforest 0.9206, ice 0.9369, hgb 0.9407, lgbm 0.9414, condexp 0.9934, knn5 1.0278, knn10 1.0517, softimpute 1.0604, mean_mode 1.3289
  mean mae_num_z: missforest 0.2433, decoder 0.2459, lgbm 0.2770, hgb 0.2775, ice 0.3042, knn5 0.3079, knn10 0.3351, condexp 0.3432, softimpute 0.3717, mean_mode 0.6316
  mean fill's rmse_num_z per fold: 0.9330 to 2.6031
biodeg_40nan: decoder 0.6695 over 15 folds
  decoder - bar (0.7466, best by run: ['hgb']): -0.0771 [-0.0984, -0.0557], by seed -0.0792, -0.0695, -0.0825 -> better
  decoder - strong_live (0.6998, best by run: ['missforest']): -0.0303 [-0.0417, -0.0190], by seed -0.0302, -0.0259, -0.0349 -> better
  mean impute_score: decoder 0.6695, missforest 0.6998, ice 0.7442, hgb 0.7466, lgbm 0.7485, knn5 0.8165, condexp 0.8191, knn10 0.8214, softimpute 0.8835, mean_mode 1.0000
  mean rmse_num_z: decoder 0.8409, missforest 0.8757, ice 0.9173, hgb 0.9255, lgbm 0.9278, condexp 0.9966, knn5 1.0061, knn10 1.0116, softimpute 1.0716, mean_mode 1.2053
  mean mae_num_z: missforest 0.2922, decoder 0.3002, knn5 0.3689, hgb 0.3691, lgbm 0.3703, knn10 0.3812, ice 0.3888, condexp 0.4443, softimpute 0.4642, mean_mode 0.6129
  mean fill's rmse_num_z per fold: 0.9237 to 1.9097
biodeg_60nan: decoder 0.7561 over 15 folds
  decoder - bar (0.8586, best by run: ['hgb']): -0.1025 [-0.1163, -0.0887], by seed -0.0989, -0.1051, -0.1036 -> better
  decoder - strong_live (0.7638, best by run: ['missforest']): -0.0077 [-0.0196, +0.0043], by seed -0.0020, -0.0097, -0.0113 -> none
  mean impute_score: decoder 0.7561, missforest 0.7638, ice 0.8530, hgb 0.8586, lgbm 0.8610, condexp 0.8652, knn10 0.9300, knn5 0.9769, mean_mode 1.0000, softimpute 1.1392
  mean rmse_num_z: decoder 0.7631, missforest 0.7705, ice 0.8602, hgb 0.8661, lgbm 0.8684, condexp 0.8722, knn10 0.9386, knn5 0.9854, mean_mode 1.0089, softimpute 1.1493
  mean mae_num_z: missforest 0.3578, decoder 0.3717, ice 0.4715, condexp 0.4825, hgb 0.4834, lgbm 0.4862, knn10 0.4970, knn5 0.5280, mean_mode 0.5955, softimpute 0.6385
  mean fill's rmse_num_z per fold: 0.9230 to 1.1209
biodeg_80nan: decoder 0.9494 over 15 folds
  decoder - bar (1.0000, best by run: ['mean_mode']): -0.0506 [-0.0579, -0.0433], by seed -0.0487, -0.0498, -0.0534 -> better
  decoder - strong_live (0.9264, best by run: ['missforest']): +0.0230 [+0.0147, +0.0312], by seed +0.0185, +0.0320, +0.0184 -> worse
  mean impute_score: missforest 0.9264, condexp 0.9456, decoder 0.9494, ice 0.9930, mean_mode 1.0000, softimpute 1.0180, hgb 1.0182, lgbm 1.0200, knn10 1.0252, knn5 1.0760
  mean rmse_num_z: missforest 0.9630, condexp 0.9827, decoder 0.9868, ice 1.0321, mean_mode 1.0397, softimpute 1.0572, hgb 1.0578, lgbm 1.0596, knn10 1.0654, knn5 1.1179
  mean mae_num_z: missforest 0.4603, decoder 0.5189, condexp 0.5320, ice 0.5742, mean_mode 0.5837, softimpute 0.5900, knn10 0.5927, hgb 0.6157, lgbm 0.6173, knn5 0.6259
  mean fill's rmse_num_z per fold: 0.9436 to 1.1663
AGAINST THE BAR over 4 variants: better 4 / no difference 0 / worse 0 (fold-pair t, seed agreement) -> supported
wall time per cell, hours (from progress.log): K_biodeg_20nan_s1123 0.76, K_biodeg_40nan_s1123 0.76, K_biodeg_20nan_s5813 0.76, K_biodeg_20nan_s2917 0.86, K_biodeg_40nan_s5813 0.65, K_biodeg_40nan_s2917 0.67, K_biodeg_60nan_s5813 0.66, K_biodeg_60nan_s1123 0.56, K_biodeg_60nan_s2917 0.60, K_biodeg_80nan_s5813 0.58, K_biodeg_80nan_s2917 0.55, K_biodeg_80nan_s1123 0.58
```

**The call: supported.** The default's output is better than the bar's best baseline on all four levels of
`biodeg`, every seed agreeing in sign at every level. The numbers are the printout's "decoder - bar" lines.

**Against the expectation** (better on all four, 80nan the closest): better on all four held; the closest
difference was at 20nan, not 80nan.

**What the call rests on at 80nan:** the bar's best baseline there is the mean fill (1.0000): kNN, HGB and LightGBM
all score worse than it. So 80nan's "better" is a call against the mean fill alone. In E44 `biodeg_80nan` was
"neither" against the tuned bar; nothing here revisits that.

**Beside, no study-level call:** against the strong tier the runs log (missForest on every level) the decoder is
better at 20 and 40nan, no difference at 60nan and worse at 80nan. By mean absolute error in z units missForest
is ahead at every level.

**Not examined:** at 20nan the mean fill's `rmse_num_z` ranges from 0.93 to 2.60 across folds, so some test folds
hold extreme values; which rows and columns was not looked at.

**Limits, as stated before the first cell:** the untuned bar; a table the defaults have seen (ADR 0026), so a
confirmation on fresh seeds only; MCAR only, one seed set, no TabPFN; the twin split not read.

**Cost:** 2 h 01 min of wall time for the 12 cells (22:29 to 00:30 GMT-3) against the hour estimated, with up to
14 trainings sharing the GPU and the machine's CPU oversubscribed (ticket 86's note of 2026-12-01).

**What follows:** no default change and no ADR.

**Correction (2026-12-01 00:44 GMT-3), two sentences of this Outcome; the call does not change:**

- **The store query was run after the read, not before it.** Before the read: the 12 `cv_summary.json`, the fold
  ledgers, the `hyperparameters.json` comparison and the source diff. After the read, showing no score: the 12
  finished parent runs, their seeds, host and commits. Also after the read: a 40nan run's `hyperparameters.json`
  differs from the pre-registered JSON in `DECODE_CALIBRATION` only (`auto` resolved to `gaps`), and
  `git diff --name-status 1d05f6c c44db31 -- scripts datasets` lists added files only.
- **"The closest difference was at 20nan, not 80nan" is overstated.** In absolute terms the two are not separated
  (−0.0480 [−0.0687, −0.0274] and −0.0506 [−0.0579, −0.0433]). Relative to the bar's mean, the scale the margin
  uses, 80nan is the closest, as expected (by script from the printout: −7.5%, −10.3%, −11.9% and −5.1% from 20
  to 80nan). The expectation is not contradicted.

**Pointer (2026-12-01 02:33 GMT-3):** E197 (ticket 86, three tables never run) read refuted, and its tuned bar moved three calls
of twelve. This Outcome's call stands as stated: against the untuned bar, on a table the defaults have seen.

**Pointer (2026-12-01 14:29 GMT-3):** the tuned bar was computed for these twelve runs as E199 ([ticket 88](88-biodeg-tuned-bar.md)): the decoder is better than it at all four levels (−0.0438, −0.0764, −0.0858, −0.0206), so by E44's reading against both bars the four are wins. This Outcome's call and limits stand as written; the limit "the untuned bar" is what E199 addresses.

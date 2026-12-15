# Does the default decoder at H, the deployable readout, beat the bar, tuned or not, on the twelve new OpenML tables? (E216; pre-registered 2026-12-09 15:39 GMT-3)

This ticket was written and committed before the first tuned-bar file of the study. It trains nothing: the runs are
E201's, finished on 2026-12-02; the only new computation is the tuned bar on their seeds, on the CPU.

- **Why:** the default's standing on the twelve OpenML tables nothing was developed on was read three times, each on
  K or KC, the oracle readouts: E197 ([86](86-new-tables-confirmation.md)) refuted, 2 wins, 4 neither and 6 losses
  of 12; E198 ([87](87-new-tables-second-set.md)) supported at the threshold, 7 / 5 / 0 of 12; E200
  ([89](89-new-tables-remaining.md)) mixed, 16 / 3 / 5 of 24. A deployed model has neither the oracle epoch nor
  the oracle calibration. E201 ([90](90-new-tables-hybrid.md)) trained H, the loss checkpoint with no calibration,
  on all 48 variants and three seeds of its own, and read it only as one side of the hybrid.
- **The user's go (2026-12-09):** "quero replicar os experimentos relevantes anteriores em H para ter suas metricas
  comparativas", then "concordo com tudo, va" to the plan
  [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md), whose step 0c this is.
- **Task:** T86.
- **Code:** `scripts/experiments/new_tables_h_report.py` (new; `--selftest` passes, mypy clean). It reuses
  `new_tables_report`'s block, outcome and study functions unchanged. No training code and no store write.

## What this study is and is not (disclosures)

- **The runs are E201's and their headline is H.** 144 run directories under
  `/scratch/diogoneiss/trident-2026-12-01-new-tables-hybrid/results`, seeds 7311 (trained on gorgona8), 8039 and
  7969 (trained on medusa1). `--checks`, run before this ticket and printing no score: 48 variants by 3 seeds, one
  finished run each, five folds, `DECODE_CHECKPOINT = loss` and `DECODE_CALIBRATION = none` in every
  `hyperparameters.json`, every other resolved hyperparameter equal to the K study's run of the
  variant, a bar and a strong tier in every fold file; 12, 12 and 24 variants in the tables of E197,
  E198 and E200.
- **Half of every outcome is already seen.** Ticket 90 printed, beside and with no call, H minus the untuned bar over
  the 48 variants: lower on 31, equivalent on 0, no call on 4, higher on 13, with some variants' lines (`cmc`,
  `climate-model-simulation-crashes`, `tic-tac-toe` among them). Under the rule below a loss is "worse than either"
  and a win is "better than both", so over the 48 variants there are at most 31 wins and at least 13 losses before
  the tuned bar is computed. Counted by script from ticket 90's committed lines, by table set (better / no call /
  worse): tables of E197 4 / 1 / 7, of E198 9 / 2 / 1, of E200 18 / 1 / 5. **So two things are forced before any
  tuned-bar file exists:** the block of E197's tables is "refuted" (7 losses, the rule needs 4), and the block of
  E200's tables cannot be "supported" (5 losses, the rule allows 3). Only E198's block is fully open. E213 ([100](100-hybrid-pick-diagnostic.md))
  read E201's cells against TabPFN, not against the bar. **Not seen:** any tuned-bar number on these seeds; the
  tuned-bar files do not exist yet.
- **Also seen: the K studies' whole outcomes** on other seeds (E197, E198, E200 above, with every per-variant line).
  **Never pooled with them and never differenced against them** (E197, E198, E200 and E201 stay separate); K and H
  here come from different runs on different seeds, so H minus K is not read.
- **The tuned bar is tuned with an oracle, H is not.** `baseline_budget_run.py`'s `tuned_bar` takes each family's
  setting chosen on the validation rows' own gaps against the complete table (ADR 0022), the signal K uses. The rule
  below keeps it because it is E197's rule; it is the harder opponent for a deployable readout. Beside, with no
  call: H against the same weak tier tuned on the fixed validation mask (`<family>_tuned_masked`, best member by
  the file's mean), whose settings a deployed model could tune; its best member is still picked by the test folds'
  mean, as the bar's is.
- **Confirmation tables** (ADR 0026): nothing is tuned or chosen on them here; no setting follows from this read.
- **Three blocks, three calls, never one.** The tables of E197, of E198 and of E200 are read as separate blocks,
  each with the thresholds its K study used (12, 12 and 24 variants). The count over the 48 is printed beside with
  no call: I write no threshold for 48.
- **MCAR only, one seed set, the default configuration as E201 resolved it.** GBDT baselines are members of the bar
  as in every run; the study makes no statement about them by name.
- **The rule is E197's**, unchanged but for the readout. Applying it to E201's runs is my choice, written before
  the first tuned-bar file.
- **Expectation, written before the first file:** tables of E197: refuted, forced. Tables of E198: mixed about 55,
  supported about 25, refuted about 20. Tables of E200: mixed about 65, refuted about 35. I expect H to lose wins to the tuned bar on the small tables and to keep them on `texture`
  and `mfeat-zernike`.

## Design and rule (fixed before the first tuned-bar file)

- **Runs:** E201's 144, as they are. No rerun.
- **Tuned bar:** `baseline_budget_run.py`, unchanged, default families (kNN, HGB, LightGBM), four threads a
  process, one file per variant and seed: 144 files. As in E200, a seed's files are computed on the machine its
  runs trained on: seed 7311 on gorgona8 (48 files, six lanes), seeds 8039 and 7969 on medusa1 (96 files, six
  lanes). State `/scratch2/diogoneiss/trident-2026-12-09-new-tables-h` and
  `/scratch/diogoneiss/trident-2026-12-09-new-tables-h`; medusa1's files are copied into gorgona8's `tuned_bar`
  before the read. Each file is checked to be on its run's folds and mask by the mean fill's scores (within 1e-6).
- **Readout:** induced cells, `impute_score`, the run's headline, which is H. Per variant, H minus the bar's best
  baseline by run and H minus the tuned bar, 15 fold pairs each, `report_common.verdict`, margin 1% of the
  opponent's mean.
- **Per variant (E44's and E197's):** a **win** is "better" against both; a **loss** is "worse" against either;
  otherwise **neither**.
- **Per block (the thresholds of its K study, `new_tables_report.study`):**
  - 12 variants (tables of E197; tables of E198): **supported** with at least 7 wins and at most 1 loss;
    **refuted** with at least 4 losses or at most 3 wins; **mixed** otherwise.
  - 24 variants (tables of E200): **supported** with at least 13 wins and at most 3 losses; **refuted** with at
    least 8 losses or at most 6 wins; **mixed** otherwise.
- **What each call would mean, written now:** supported, on those tables the deployable decoder is ahead of the
  simple imputers even when they are tuned with an oracle; refuted, it is not (nothing here says why: H and K come
  from different runs and seeds); mixed, no reading for the block. Whatever the calls, the thesis
  sentence on the new tables (T75) is the user's.
- **Beside, no call:** H against the strong tier's best by run; H against the weak tier tuned on the validation
  mask; the means of every baseline as `new_tables_report.block` prints them; the count over the 48 variants.
- **Checks before the read, no score:** `--checks` (the list above, with 144 of 144 tuned-bar files on their runs'
  folds); the lanes' progress logs with no `FAILED`; medusa1's files copied and counted. Read once.

## Cost

No GPU. E200's 72 tuned-bar files took about 3.5 h on eleven lanes over the two machines. Here 144 files on twelve
lanes, with E215's trainings on the same machines: about 4 h on gorgona8 and 6 to 8 h on medusa1.

## Notes
- **2026-12-09 17:13 GMT-3, launched (no score).** Lanes started 17:12:55 GMT-3 from the same `lane.sh` (sha256 `0fc6389a8952`,
  in each state directory) over the 48 variants, largest tables first: gorgona8 seed 7311 on **five** lanes, medusa1
  seeds 8039 and 7969 on six. **Deviation from the ticket's "six lanes" on gorgona8:** five, because the machine has
  32 cores and E215's two cells hold up to 30 threads; lanes change the wall time, not any file. medusa1's checkout
  is at f028729, before this ticket's commit: it runs only `baseline_budget_run.py`, which no commit since 43c1a31
  touched, and `src/` stays frozen there for E215. The launch came 93 minutes after the pre-registration commit
  (5169571, 15:39 GMT-3): my session was interrupted in between; no file existed before 17:12.
- **2026-12-09 23:27 GMT-3, tuned bar complete, checks passed (no score).** Both machines' lanes ended by 23:24: gorgona8
  48 files (seed 7311), medusa1 96 (seeds 8039 and 7969), 0 failed on either. medusa1's `tuned_bar/{csv,choices}` copied
  to gorgona8's `tuned_bar` with `rsync --ignore-existing` (no seed overlaps); the 96 copied csv files equal medusa1's by
  md5. `new_tables_h_report.py --checks` exit 0, stderr empty: "checks passed: 48 variants by 3 seeds, one finished run
  each, five folds, loss checkpoint and no calibration in every run, every other resolved hyperparameter equal to the K
  study's run of the variant, a bar and a strong tier in every run; variants by set {'E197': 12, 'E198': 12, 'E200':
  24}; tuned-bar files on the runs' folds: 144 of 144". The read waits for the morning, after the advisor.

## Outcome (read once 2026-12-10 11:39 GMT-3; written 2026-12-10 12:57 GMT-3)

Read once at 11:39 GMT-3 on 2026-12-10, at HEAD 3d16c20, after `--checks` of 2026-12-09 23:25 GMT-3 (144 of 144
tuned-bar files on their runs' folds), with `new_tables_h_report.py` at 5169571; `git diff --stat 5169571 3d16c20` empty on `new_tables_h_report.py`,
`new_tables_report.py`, `report_common.py`, `new_tables_hybrid.py` and `new_tables_run.py`, working tree clean on
them. Exit 0, stderr empty. Printout: `/scratch2/diogoneiss/trident-2026-12-09-new-tables-h/read.out` (460 lines),
copied unedited below. The counts were reported in chat at the read; this Outcome was held until E219's
pre-registration (9dfa575), whose build was editing the log.

**Calls, by the rule fixed above:**

| Block | Variants | Win / neither / loss | Call |
|---|---|---|---|
| Tables of E197 | 12 | 1 / 3 / 8 | refuted |
| Tables of E198 | 12 | 7 / 4 / 1 | supported |
| Tables of E200 | 24 | 13 / 4 / 7 | mixed |

- **Tables of E197: refuted.** Forced before the read by ticket 90's published H − bar (4 better, 1 no call, 7
  worse): it adds nothing beyond what was disclosed.
- **Tables of E198: supported, at both edges of the threshold**: exactly 7 wins (the minimum) and exactly 1 loss
  (the maximum).
- **Tables of E200: mixed**, one loss short of refuted (7 against 8) and at exactly 13 wins, the threshold of
  supported, held back by the losses.
- **Consistency check, no new read:** counted by script from this printout, H against the untuned bar per block is
  4/1/7, 9/2/1 and 18/1/5 (better / no call / worse), equal to ticket 90's.
- **Beside, no call:** over the 48 variants win 21 / neither 11 / loss 16; H against the strong tier's best and against the weak tier tuned
  on the validation mask, per variant, and every baseline's mean, in the printout.
- **What it means, as written before the read:** on the tables of E198 the deployable decoder is ahead of the simple
  imputers even when they are tuned with an oracle (ADR 0022: the tuned bar is tuned on the gaps' truth); on the
  tables of E197 it is not; on the tables of E200 there is no reading. Nothing here says why: H and K come from
  different runs and seeds, so these counts are not set beside E197's, E198's or E200's as an effect of the readout.
- No ADR or default change. The thesis sentence on the new tables (T75) is the user's.

<details><summary>Printout (unedited)</summary>

```
checks passed: 48 variants by 3 seeds, one finished run each, five folds, loss checkpoint and no calibration in every run, every other resolved hyperparameter equal to the K study's run of the variant, a bar and a strong tier in every run; variants by set {'E197': 12, 'E198': 12, 'E200': 24}; tuned-bar files on the runs' folds: 144 of 144

=== the tables of E197 at H, E201's seeds [7311, 7969, 8039]: 12 variants ===
climate-model-simulation-crashes_20nan: decoder 1.0050 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0050 [+0.0010, +0.0091], by seed +0.0024, +0.0069, +0.0057 -> worse
  decoder - tuned bar (1.0000): +0.0050 [+0.0010, +0.0091], by seed +0.0024, +0.0069, +0.0057 -> worse
  decoder - strong tier (beside), best by run ['ice'] (1.0008): +0.0042 [-0.0000, +0.0085], by seed +0.0010, +0.0067, +0.0051 -> equivalent
  mean impute_score: mean_mode 1.0000, ice 1.0008, decoder 1.0050, condexp 1.0385, missforest 1.0386, knn10 1.0625, hgb 1.1046, lgbm 1.1048, knn5 1.1065, softimpute 1.5116
  mean rmse_num_z: mean_mode 0.9929, ice 0.9937, decoder 0.9980, condexp 1.0312, missforest 1.0313, knn10 1.0550, hgb 1.0968, lgbm 1.0970, knn5 1.0987, softimpute 1.5008
  mean mae_num_z: mean_mode 0.8547, ice 0.8552, decoder 0.8574, missforest 0.8831, condexp 0.8833, knn10 0.8954, knn5 0.9242, hgb 0.9281, lgbm 0.9282, softimpute 1.2314
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0050 [+0.0010, +0.0091], by seed +0.0024, +0.0069, +0.0057 -> worse
climate-model-simulation-crashes_40nan: decoder 1.0105 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0105 [+0.0070, +0.0141], by seed +0.0102, +0.0083, +0.0131 -> worse
  decoder - tuned bar (1.0000): +0.0105 [+0.0070, +0.0141], by seed +0.0102, +0.0083, +0.0131 -> worse
  decoder - strong tier (beside), best by run ['ice'] (1.0048): +0.0057 [+0.0018, +0.0096], by seed +0.0043, +0.0035, +0.0092 -> worse
  mean impute_score: mean_mode 1.0000, ice 1.0048, decoder 1.0105, condexp 1.0485, knn10 1.0583, missforest 1.0773, knn5 1.1068, lgbm 1.1187, hgb 1.1193, softimpute 1.3281
  mean rmse_num_z: mean_mode 0.9860, ice 0.9908, decoder 0.9964, condexp 1.0338, knn10 1.0434, missforest 1.0621, knn5 1.0912, lgbm 1.1031, hgb 1.1036, softimpute 1.3092
  mean mae_num_z: mean_mode 0.8503, ice 0.8538, decoder 0.8577, condexp 0.8852, knn10 0.8883, missforest 0.9009, knn5 0.9170, lgbm 0.9274, hgb 0.9295, softimpute 1.0703
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0105 [+0.0070, +0.0141], by seed +0.0102, +0.0083, +0.0131 -> worse
climate-model-simulation-crashes_60nan: decoder 1.0369 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0369 [+0.0148, +0.0591], by seed +0.0465, +0.0309, +0.0334 -> worse
  decoder - tuned bar (1.0000): +0.0369 [+0.0148, +0.0591], by seed +0.0465, +0.0309, +0.0334 -> worse
  decoder - strong tier (beside), best by run ['ice'] (1.0140): +0.0229 [-0.0024, +0.0482], by seed +0.0334, +0.0172, +0.0182 -> none
  mean impute_score: mean_mode 1.0000, ice 1.0140, decoder 1.0369, knn10 1.0462, condexp 1.0805, knn5 1.1008, missforest 1.1402, hgb 1.1438, lgbm 1.1446, softimpute 1.2462
  mean rmse_num_z: mean_mode 0.9987, ice 1.0127, decoder 1.0355, knn10 1.0448, condexp 1.0791, knn5 1.0993, missforest 1.1387, hgb 1.1423, lgbm 1.1431, softimpute 1.2447
  mean mae_num_z: mean_mode 0.8631, ice 0.8723, decoder 0.8868, knn10 0.8916, condexp 0.9142, knn5 0.9286, missforest 0.9545, lgbm 0.9564, hgb 0.9567, softimpute 1.0281
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0369 [+0.0148, +0.0591], by seed +0.0465, +0.0309, +0.0334 -> worse
climate-model-simulation-crashes_80nan: decoder 1.0297 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0297 [+0.0091, +0.0503], by seed +0.0350, +0.0172, +0.0369 -> worse
  decoder - tuned bar (1.0000): +0.0297 [+0.0091, +0.0503], by seed +0.0350, +0.0172, +0.0369 -> worse
  decoder - strong tier (beside), best by run ['ice'] (1.0803): -0.0506 [-0.0790, -0.0222], by seed -0.0396, -0.0516, -0.0606 -> better
  mean impute_score: mean_mode 1.0000, decoder 1.0297, knn10 1.0444, ice 1.0803, knn5 1.0955, condexp 1.1129, lgbm 1.1177, hgb 1.1203, softimpute 1.1767, missforest 1.2067
  mean rmse_num_z: mean_mode 1.0019, decoder 1.0317, knn10 1.0464, ice 1.0823, knn5 1.0975, condexp 1.1150, lgbm 1.1198, hgb 1.1224, softimpute 1.1789, missforest 1.2090
  mean mae_num_z: mean_mode 0.8638, decoder 0.8835, knn10 0.8932, ice 0.9136, knn5 0.9282, condexp 0.9331, lgbm 0.9401, hgb 0.9415, softimpute 0.9771, missforest 1.0003
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0297 [+0.0091, +0.0503], by seed +0.0350, +0.0172, +0.0369 -> worse
wall-robot-navigation_20nan: decoder 0.6164 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.6095): +0.0069 [+0.0012, +0.0126], by seed +0.0067, +0.0071, +0.0069 -> worse
  decoder - tuned bar (0.6013): +0.0151 [+0.0103, +0.0199], by seed +0.0146, +0.0149, +0.0157 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.5971): +0.0192 [+0.0137, +0.0248], by seed +0.0187, +0.0196, +0.0194 -> worse
  mean impute_score: missforest 0.5971, lgbm 0.6095, hgb 0.6109, decoder 0.6164, knn5 0.6578, knn10 0.6665, condexp 0.8149, ice 0.8194, mean_mode 1.0000, softimpute 1.0412
  mean rmse_num_z: missforest 0.5939, lgbm 0.6061, hgb 0.6075, decoder 0.6131, knn5 0.6542, knn10 0.6629, condexp 0.8104, ice 0.8149, mean_mode 0.9946, softimpute 1.0353
  mean mae_num_z: missforest 0.3191, decoder 0.3272, knn5 0.3314, lgbm 0.3383, hgb 0.3388, knn10 0.3657, condexp 0.5506, ice 0.5517, mean_mode 0.7452, softimpute 0.7517
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.6019): +0.0145 [+0.0089, +0.0201], by seed +0.0158, +0.0147, +0.0130 -> worse
wall-robot-navigation_40nan: decoder 0.6685 over 15 folds
  decoder - bar, best by run ['knn5'] (0.6629): +0.0056 [+0.0015, +0.0096], by seed +0.0080, +0.0027, +0.0060 -> worse
  decoder - tuned bar (0.6645): +0.0039 [-0.0007, +0.0086], by seed +0.0060, -0.0003, +0.0060 -> none
  decoder - strong tier (beside), best by run ['missforest'] (0.6852): -0.0167 [-0.0210, -0.0125], by seed -0.0170, -0.0196, -0.0136 -> better
  mean impute_score: knn5 0.6629, decoder 0.6685, knn10 0.6721, lgbm 0.6787, hgb 0.6802, missforest 0.6852, condexp 0.8412, ice 0.9194, mean_mode 1.0000, softimpute 1.1271
  mean rmse_num_z: knn5 0.6611, decoder 0.6667, knn10 0.6703, lgbm 0.6768, hgb 0.6783, missforest 0.6833, condexp 0.8389, ice 0.9168, mean_mode 0.9973, softimpute 1.1240
  mean mae_num_z: knn5 0.3567, decoder 0.3737, knn10 0.3910, missforest 0.3984, lgbm 0.4134, hgb 0.4150, condexp 0.5780, ice 0.6399, mean_mode 0.7474, softimpute 0.8121
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.6629): +0.0056 [+0.0015, +0.0096], by seed +0.0080, +0.0027, +0.0060 -> worse
wall-robot-navigation_60nan: decoder 0.7719 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.7792): -0.0073 [-0.0127, -0.0018], by seed -0.0098, -0.0036, -0.0085 -> better
  decoder - tuned bar (0.7745): -0.0026 [-0.0079, +0.0028], by seed -0.0054, +0.0015, -0.0038 -> none
  decoder - strong tier (beside), best by run ['missforest'] (0.8460): -0.0741 [-0.0840, -0.0643], by seed -0.0737, -0.0724, -0.0763 -> better
  mean impute_score: decoder 0.7719, lgbm 0.7792, hgb 0.7800, knn10 0.8187, missforest 0.8460, condexp 0.8776, knn5 0.8801, ice 0.9201, softimpute 0.9968, mean_mode 1.0000
  mean rmse_num_z: decoder 0.7726, lgbm 0.7798, hgb 0.7806, knn10 0.8194, missforest 0.8466, condexp 0.8783, knn5 0.8808, ice 0.9209, softimpute 0.9975, mean_mode 1.0008
  mean mae_num_z: decoder 0.4678, lgbm 0.5139, hgb 0.5148, missforest 0.5287, knn10 0.5564, knn5 0.5929, condexp 0.6155, ice 0.6476, softimpute 0.7189, mean_mode 0.7469
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.7770): -0.0051 [-0.0094, -0.0008], by seed -0.0071, -0.0040, -0.0041 -> better
wall-robot-navigation_80nan: decoder 0.9238 over 15 folds
  decoder - bar, best by run ['hgb'] (0.9281): -0.0043 [-0.0080, -0.0006], by seed -0.0048, -0.0045, -0.0035 -> better
  decoder - tuned bar (0.8987): +0.0251 [+0.0212, +0.0290], by seed +0.0245, +0.0253, +0.0254 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (0.9389): -0.0151 [-0.0198, -0.0105], by seed -0.0178, -0.0157, -0.0119 -> better
  mean impute_score: decoder 0.9238, hgb 0.9281, lgbm 0.9310, condexp 0.9389, knn10 0.9397, knn5 0.9851, ice 0.9896, softimpute 0.9904, mean_mode 1.0000, missforest 1.0066
  mean rmse_num_z: decoder 0.9290, hgb 0.9333, lgbm 0.9362, condexp 0.9442, knn10 0.9450, knn5 0.9906, ice 0.9952, softimpute 0.9960, mean_mode 1.0057, missforest 1.0123
  mean mae_num_z: decoder 0.6451, hgb 0.6580, lgbm 0.6612, missforest 0.6671, knn10 0.6697, condexp 0.6780, knn5 0.6976, softimpute 0.7271, ice 0.7301, mean_mode 0.7484
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.9026): +0.0212 [+0.0158, +0.0266], by seed +0.0201, +0.0234, +0.0200 -> worse
tic-tac-toe_20nan: decoder 0.7277 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.8413): -0.1136 [-0.1400, -0.0872], by seed -0.1157, -0.1058, -0.1193 -> better
  decoder - tuned bar (0.7861): -0.0584 [-0.0912, -0.0257], by seed -0.0538, -0.0435, -0.0779 -> better
  decoder - strong tier (beside), best by run ['ice'] (0.7396): -0.0119 [-0.0393, +0.0155], by seed +0.0058, -0.0182, -0.0232 -> none
  mean impute_score: decoder 0.7277, ice 0.7396, lgbm 0.8414, hgb 0.8521, knn10 0.9509, missforest 0.9607, condexp 1.0000, mean_mode 1.0000, softimpute 1.0000, knn5 1.0387
  mean acc_cat: knn5 0.3839, mean_mode 0.4064, condexp 0.4064, softimpute 0.4064, missforest 0.4304, knn10 0.4362, hgb 0.4954, lgbm 0.5016, ice 0.5612, decoder 0.5685
  mean macro_f1_cat: mean_mode 0.1906, condexp 0.1906, softimpute 0.1906, knn5 0.3577, missforest 0.3626, knn10 0.3869, hgb 0.4388, lgbm 0.4434, decoder 0.4537, ice 0.4829
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.7651): -0.0374 [-0.0583, -0.0165], by seed -0.0314, -0.0243, -0.0565 -> better
tic-tac-toe_40nan: decoder 0.8821 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.9470): -0.0648 [-0.0822, -0.0475], by seed -0.0725, -0.0511, -0.0709 -> better
  decoder - tuned bar (0.8911): -0.0090 [-0.0286, +0.0106], by seed -0.0034, -0.0137, -0.0099 -> none
  decoder - strong tier (beside), best by run ['ice'] (0.9519): -0.0698 [-0.0934, -0.0461], by seed -0.0726, -0.0577, -0.0790 -> better
  mean impute_score: decoder 0.8821, hgb 0.9497, ice 0.9519, lgbm 0.9544, condexp 1.0000, mean_mode 1.0000, softimpute 1.0000, missforest 1.0000, knn10 1.0037, knn5 1.0730
  mean acc_cat: knn5 0.3755, knn10 0.4159, mean_mode 0.4178, condexp 0.4178, softimpute 0.4178, missforest 0.4181, lgbm 0.4445, ice 0.4463, hgb 0.4473, decoder 0.4867
  mean macro_f1_cat: mean_mode 0.1958, condexp 0.1958, softimpute 0.1958, missforest 0.3490, knn5 0.3560, knn10 0.3685, ice 0.3894, decoder 0.3918, lgbm 0.4005, hgb 0.4042
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9077): -0.0256 [-0.0412, -0.0100], by seed -0.0216, -0.0304, -0.0248 -> better
tic-tac-toe_60nan: decoder 0.9888 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): -0.0112 [-0.0341, +0.0118], by seed -0.0223, -0.0239, +0.0127 -> none
  decoder - tuned bar (0.9668): +0.0220 [-0.0020, +0.0459], by seed +0.0161, -0.0025, +0.0524 -> none
  decoder - strong tier (beside), best by run ['condexp'] (1.0000): -0.0112 [-0.0341, +0.0118], by seed -0.0223, -0.0239, +0.0127 -> none
  mean impute_score: decoder 0.9888, mean_mode 1.0000, condexp 1.0000, softimpute 1.0000, lgbm 1.0137, missforest 1.0296, hgb 1.0299, ice 1.0374, knn10 1.0435, knn5 1.0915
  mean acc_cat: knn5 0.3621, knn10 0.3900, ice 0.3935, missforest 0.3979, hgb 0.3980, lgbm 0.4074, condexp 0.4151, mean_mode 0.4151, softimpute 0.4151, decoder 0.4220
  mean macro_f1_cat: mean_mode 0.1946, condexp 0.1946, softimpute 0.1946, decoder 0.3095, missforest 0.3098, ice 0.3343, knn5 0.3423, knn10 0.3445, hgb 0.3582, lgbm 0.3627
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9794): +0.0094 [-0.0300, +0.0489], by seed -0.0079, +0.0066, +0.0296 -> none
tic-tac-toe_80nan: decoder 1.0409 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0409 [+0.0270, +0.0548], by seed +0.0496, +0.0402, +0.0329 -> worse
  decoder - tuned bar (1.0000): +0.0409 [+0.0270, +0.0548], by seed +0.0496, +0.0402, +0.0329 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (1.0000): +0.0409 [+0.0270, +0.0548], by seed +0.0496, +0.0402, +0.0329 -> worse
  mean impute_score: mean_mode 1.0000, condexp 1.0000, softimpute 1.0000, lgbm 1.0119, decoder 1.0409, missforest 1.0428, knn10 1.0479, ice 1.0623, hgb 1.0721, knn5 1.0852
  mean acc_cat: knn5 0.3653, hgb 0.3731, ice 0.3788, knn10 0.3872, missforest 0.3901, decoder 0.3911, lgbm 0.4082, mean_mode 0.4151, condexp 0.4151, softimpute 0.4151
  mean macro_f1_cat: mean_mode 0.1948, condexp 0.1948, softimpute 0.1948, decoder 0.2510, missforest 0.2600, ice 0.2896, lgbm 0.2900, knn10 0.3232, hgb 0.3274, knn5 0.3308
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0409 [+0.0270, +0.0548], by seed +0.0496, +0.0402, +0.0329 -> worse
H ON THE TABLES OF E197: win 1 / neither 3 / loss 8 of 12 -> refuted

=== the tables of E198 at H, E201's seeds [7311, 7969, 8039]: 12 variants ===
mfeat-zernike_20nan: decoder 0.2875 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.3283): -0.0408 [-0.0450, -0.0365], by seed -0.0400, -0.0469, -0.0354 -> better
  decoder - tuned bar (0.3236): -0.0360 [-0.0403, -0.0318], by seed -0.0350, -0.0417, -0.0313 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.3174): -0.0299 [-0.0337, -0.0260], by seed -0.0317, -0.0324, -0.0254 -> better
  mean impute_score: decoder 0.2875, missforest 0.3174, lgbm 0.3285, hgb 0.3291, condexp 0.3500, ice 0.3518, knn5 0.4594, softimpute 0.4632, knn10 0.4635, mean_mode 1.0000
  mean rmse_num_z: decoder 0.2849, missforest 0.3146, lgbm 0.3256, hgb 0.3261, condexp 0.3468, ice 0.3487, knn5 0.4552, softimpute 0.4591, knn10 0.4593, mean_mode 0.9910
  mean mae_num_z: decoder 0.1849, ice 0.1871, missforest 0.1893, lgbm 0.1987, hgb 0.1996, condexp 0.2300, softimpute 0.3201, knn5 0.3389, knn10 0.3446, mean_mode 0.7940
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.3235): -0.0360 [-0.0401, -0.0318], by seed -0.0353, -0.0415, -0.0311 -> better
mfeat-zernike_40nan: decoder 0.3850 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.4622): -0.0773 [-0.0800, -0.0746], by seed -0.0773, -0.0780, -0.0766 -> better
  decoder - tuned bar (0.4578): -0.0729 [-0.0754, -0.0704], by seed -0.0723, -0.0731, -0.0732 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.4128): -0.0279 [-0.0310, -0.0247], by seed -0.0265, -0.0279, -0.0292 -> better
  mean impute_score: decoder 0.3850, missforest 0.4128, ice 0.4623, lgbm 0.4623, hgb 0.4624, condexp 0.4714, knn10 0.5347, knn5 0.5365, softimpute 0.5457, mean_mode 1.0000
  mean rmse_num_z: decoder 0.3841, missforest 0.4119, ice 0.4613, lgbm 0.4614, hgb 0.4615, condexp 0.4704, knn10 0.5335, knn5 0.5353, softimpute 0.5445, mean_mode 0.9979
  mean mae_num_z: decoder 0.2551, missforest 0.2579, ice 0.2853, lgbm 0.3064, hgb 0.3071, condexp 0.3324, softimpute 0.3644, knn5 0.3963, knn10 0.3984, mean_mode 0.7959
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.4591): -0.0741 [-0.0769, -0.0714], by seed -0.0726, -0.0756, -0.0742 -> better
mfeat-zernike_60nan: decoder 0.5411 over 15 folds
  decoder - bar, best by run ['hgb'] (0.6251): -0.0840 [-0.0885, -0.0795], by seed -0.0824, -0.0853, -0.0843 -> better
  decoder - tuned bar (0.6204): -0.0793 [-0.0832, -0.0753], by seed -0.0790, -0.0802, -0.0785 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.5536): -0.0125 [-0.0182, -0.0068], by seed -0.0121, -0.0108, -0.0146 -> better
  mean impute_score: decoder 0.5411, missforest 0.5536, condexp 0.5920, hgb 0.6251, lgbm 0.6262, ice 0.6478, knn10 0.7406, softimpute 0.7460, knn5 0.7823, mean_mode 1.0000
  mean rmse_num_z: decoder 0.5447, missforest 0.5573, condexp 0.5959, hgb 0.6292, lgbm 0.6304, ice 0.6521, knn10 0.7455, softimpute 0.7510, knn5 0.7875, mean_mode 1.0067
  mean mae_num_z: missforest 0.3717, decoder 0.3805, condexp 0.4367, hgb 0.4503, lgbm 0.4512, ice 0.4729, softimpute 0.4882, knn10 0.5594, knn5 0.5884, mean_mode 0.8038
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.6239): -0.0828 [-0.0870, -0.0787], by seed -0.0818, -0.0846, -0.0820 -> better
mfeat-zernike_80nan: decoder 0.7983 over 15 folds
  decoder - bar, best by run ['hgb'] (0.8650): -0.0667 [-0.0717, -0.0616], by seed -0.0666, -0.0678, -0.0655 -> better
  decoder - tuned bar (0.8392): -0.0409 [-0.0455, -0.0364], by seed -0.0410, -0.0422, -0.0395 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.7602): +0.0381 [+0.0323, +0.0439], by seed +0.0383, +0.0370, +0.0389 -> worse
  mean impute_score: condexp 0.7602, missforest 0.7815, decoder 0.7983, softimpute 0.8591, hgb 0.8650, lgbm 0.8660, ice 0.9458, knn10 0.9587, mean_mode 1.0000, knn5 1.0115
  mean rmse_num_z: condexp 0.7571, missforest 0.7783, decoder 0.7951, softimpute 0.8556, hgb 0.8614, lgbm 0.8624, ice 0.9420, knn10 0.9549, mean_mode 0.9960, knn5 1.0074
  mean mae_num_z: missforest 0.5641, condexp 0.5792, decoder 0.5999, softimpute 0.6409, hgb 0.6600, lgbm 0.6607, ice 0.7419, knn10 0.7457, knn5 0.7859, mean_mode 0.7968
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.8444): -0.0461 [-0.0535, -0.0386], by seed -0.0453, -0.0464, -0.0465 -> better
segment_20nan: decoder 0.5476 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.5588): -0.0112 [-0.0314, +0.0090], by seed -0.0171, -0.0261, +0.0096 -> none
  decoder - tuned bar (0.5532): -0.0056 [-0.0253, +0.0142], by seed -0.0109, -0.0179, +0.0121 -> none
  decoder - strong tier (beside), best by run ['missforest'] (0.5428): +0.0048 [-0.0189, +0.0286], by seed -0.0036, -0.0133, +0.0314 -> none
  mean impute_score: missforest 0.5428, decoder 0.5476, lgbm 0.5588, hgb 0.5633, knn5 0.6148, knn10 0.6242, ice 0.6285, condexp 0.6416, softimpute 0.8143, mean_mode 1.0000
  mean rmse_num_z: missforest 0.5789, decoder 0.5872, lgbm 0.5968, hgb 0.6015, knn5 0.6585, ice 0.6685, knn10 0.6698, condexp 0.6835, softimpute 0.8603, mean_mode 1.0599
  mean mae_num_z: missforest 0.1776, lgbm 0.2015, hgb 0.2028, knn5 0.2077, decoder 0.2118, knn10 0.2148, ice 0.2632, condexp 0.3015, softimpute 0.4119, mean_mode 0.6525
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.5599): -0.0123 [-0.0325, +0.0080], by seed -0.0185, -0.0290, +0.0107 -> none
segment_40nan: decoder 0.5452 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.5892): -0.0440 [-0.0634, -0.0246], by seed -0.0455, -0.0564, -0.0302 -> better
  decoder - tuned bar (0.5811): -0.0359 [-0.0558, -0.0159], by seed -0.0363, -0.0457, -0.0257 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.5351): +0.0101 [-0.0101, +0.0304], by seed +0.0143, +0.0031, +0.0130 -> none
  mean impute_score: missforest 0.5351, decoder 0.5452, hgb 0.5893, lgbm 0.5914, condexp 0.6196, ice 0.6647, knn10 0.6771, knn5 0.7238, softimpute 0.8623, mean_mode 1.0000
  mean rmse_num_z: missforest 0.5140, decoder 0.5230, hgb 0.5664, lgbm 0.5683, condexp 0.5935, ice 0.6355, knn10 0.6510, knn5 0.6946, softimpute 0.8238, mean_mode 0.9582
  mean mae_num_z: missforest 0.1922, decoder 0.2219, hgb 0.2353, lgbm 0.2357, ice 0.3020, knn10 0.3047, condexp 0.3099, knn5 0.3382, softimpute 0.4150, mean_mode 0.6241
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.5846): -0.0394 [-0.0594, -0.0195], by seed -0.0467, -0.0465, -0.0250 -> better
segment_60nan: decoder 0.6839 over 15 folds
  decoder - bar, best by run ['hgb'] (0.7112): -0.0273 [-0.0453, -0.0093], by seed -0.0348, -0.0368, -0.0102 -> better
  decoder - tuned bar (0.7071): -0.0232 [-0.0413, -0.0051], by seed -0.0286, -0.0299, -0.0110 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6850): -0.0010 [-0.0199, +0.0178], by seed -0.0031, -0.0094, +0.0095 -> none
  mean impute_score: decoder 0.6839, missforest 0.6850, hgb 0.7112, lgbm 0.7135, condexp 0.7239, ice 0.7634, softimpute 0.8438, knn10 0.9765, mean_mode 1.0000, knn5 1.0397
  mean rmse_num_z: decoder 0.6914, missforest 0.6917, hgb 0.7190, lgbm 0.7213, condexp 0.7303, ice 0.7701, softimpute 0.8485, knn10 0.9844, mean_mode 1.0083, knn5 1.0474
  mean mae_num_z: missforest 0.2822, decoder 0.2870, hgb 0.3341, lgbm 0.3359, condexp 0.3677, ice 0.3992, softimpute 0.4247, knn10 0.5887, knn5 0.6324, mean_mode 0.6341
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.7059): -0.0220 [-0.0407, -0.0033], by seed -0.0283, -0.0307, -0.0070 -> better
segment_80nan: decoder 0.8511 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.8773): -0.0261 [-0.0356, -0.0166], by seed -0.0350, -0.0230, -0.0203 -> better
  decoder - tuned bar (0.8651): -0.0140 [-0.0231, -0.0048], by seed -0.0202, -0.0112, -0.0105 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.8407): +0.0105 [+0.0017, +0.0193], by seed +0.0019, +0.0125, +0.0171 -> worse
  mean impute_score: condexp 0.8407, decoder 0.8511, missforest 0.8675, hgb 0.8776, lgbm 0.8796, softimpute 0.8906, ice 0.9477, knn10 0.9729, mean_mode 1.0000, knn5 1.0033
  mean rmse_num_z: condexp 0.9254, decoder 0.9374, missforest 0.9545, hgb 0.9660, lgbm 0.9680, softimpute 0.9795, ice 1.0411, knn10 1.0686, mean_mode 1.0982, knn5 1.1012
  mean mae_num_z: missforest 0.4307, decoder 0.4591, condexp 0.4782, hgb 0.5034, lgbm 0.5064, softimpute 0.5339, knn10 0.5901, ice 0.5941, knn5 0.6094, mean_mode 0.6532
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.8710): -0.0199 [-0.0298, -0.0100], by seed -0.0290, -0.0140, -0.0167 -> better
cmc_20nan: decoder 0.8916 over 15 folds
  decoder - bar, best by run ['hgb'] (0.9612): -0.0695 [-0.0960, -0.0430], by seed -0.0875, -0.0665, -0.0546 -> better
  decoder - tuned bar (0.9006): -0.0089 [-0.0303, +0.0125], by seed -0.0097, +0.0033, -0.0204 -> none
  decoder - strong tier (beside), best by run ['ice'] (0.8948): -0.0031 [-0.0251, +0.0188], by seed +0.0045, +0.0028, -0.0167 -> none
  mean impute_score: decoder 0.8916, ice 0.8948, hgb 0.9612, condexp 0.9729, lgbm 0.9735, missforest 0.9762, softimpute 0.9792, mean_mode 1.0000, knn10 1.0013, knn5 1.0695
  mean rmse_num_z: missforest 0.8673, ice 0.8715, condexp 0.8735, decoder 0.8742, lgbm 0.8993, softimpute 0.8997, hgb 0.9088, knn10 0.9780, mean_mode 0.9953, knn5 1.0351
  mean mae_num_z: ice 0.6729, missforest 0.6778, decoder 0.6817, lgbm 0.6885, condexp 0.6921, hgb 0.6959, softimpute 0.7020, knn10 0.7842, mean_mode 0.8120, knn5 0.8240
  mean acc_cat: knn5 0.5915, knn10 0.6184, missforest 0.6189, mean_mode 0.6202, condexp 0.6202, softimpute 0.6202, lgbm 0.6229, hgb 0.6298, ice 0.6583, decoder 0.6602
  mean macro_f1_cat: mean_mode 0.2859, condexp 0.2859, softimpute 0.2859, knn5 0.3965, knn10 0.3998, decoder 0.4225, lgbm 0.4323, missforest 0.4357, ice 0.4402, hgb 0.4501
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9021): -0.0105 [-0.0332, +0.0122], by seed -0.0136, -0.0089, -0.0090 -> none
cmc_40nan: decoder 0.9278 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): -0.0722 [-0.0939, -0.0505], by seed -0.0788, -0.0550, -0.0828 -> better
  decoder - tuned bar (0.9295): -0.0017 [-0.0212, +0.0178], by seed -0.0069, +0.0189, -0.0171 -> none
  decoder - strong tier (beside), best by run ['condexp', 'ice'] (0.9775): -0.0497 [-0.0710, -0.0284], by seed -0.0598, -0.0302, -0.0591 -> better
  mean impute_score: decoder 0.9278, ice 0.9804, condexp 0.9811, softimpute 0.9861, mean_mode 1.0000, lgbm 1.0145, knn10 1.0221, missforest 1.0299, hgb 1.0322, knn5 1.0999
  mean rmse_num_z: decoder 0.9361, condexp 0.9487, missforest 0.9710, softimpute 0.9712, lgbm 0.9990, ice 1.0047, hgb 1.0103, mean_mode 1.0378, knn10 1.0607, knn5 1.1181
  mean mae_num_z: decoder 0.7212, condexp 0.7352, missforest 0.7463, softimpute 0.7483, lgbm 0.7633, ice 0.7698, hgb 0.7737, knn10 0.8293, mean_mode 0.8335, knn5 0.8764
  mean acc_cat: knn5 0.5913, missforest 0.6094, hgb 0.6123, lgbm 0.6194, knn10 0.6221, mean_mode 0.6299, condexp 0.6299, softimpute 0.6299, ice 0.6366, decoder 0.6543
  mean macro_f1_cat: mean_mode 0.2878, condexp 0.2878, softimpute 0.2878, knn10 0.3753, knn5 0.3762, missforest 0.4028, decoder 0.4107, hgb 0.4167, ice 0.4304, lgbm 0.4337
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9515): -0.0237 [-0.0536, +0.0061], by seed -0.0190, -0.0127, -0.0395 -> none
cmc_60nan: decoder 0.9835 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): -0.0165 [-0.0347, +0.0016], by seed -0.0153, -0.0166, -0.0178 -> none
  decoder - tuned bar (0.9790): +0.0045 [-0.0160, +0.0249], by seed +0.0032, +0.0050, +0.0052 -> none
  decoder - strong tier (beside), best by run ['condexp'] (0.9867): -0.0032 [-0.0214, +0.0149], by seed -0.0019, -0.0034, -0.0044 -> none
  mean impute_score: decoder 0.9835, condexp 0.9867, softimpute 0.9922, mean_mode 1.0000, ice 1.0243, knn10 1.0429, missforest 1.0591, lgbm 1.0607, hgb 1.0753, knn5 1.1041
  mean rmse_num_z: condexp 0.9194, softimpute 0.9434, decoder 0.9463, lgbm 0.9482, missforest 0.9734, hgb 0.9748, mean_mode 0.9781, knn10 0.9893, knn5 1.0403, ice 1.0502
  mean mae_num_z: condexp 0.7395, lgbm 0.7446, decoder 0.7480, softimpute 0.7520, missforest 0.7640, hgb 0.7660, knn10 0.7965, mean_mode 0.8028, ice 0.8234, knn5 0.8323
  mean acc_cat: knn5 0.5870, hgb 0.5939, lgbm 0.5979, missforest 0.6015, knn10 0.6107, ice 0.6262, condexp 0.6297, mean_mode 0.6297, softimpute 0.6297, decoder 0.6342
  mean macro_f1_cat: mean_mode 0.2863, condexp 0.2863, softimpute 0.2863, knn10 0.3647, knn5 0.3701, missforest 0.3896, decoder 0.3934, lgbm 0.3936, hgb 0.3983, ice 0.4023
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9901): -0.0066 [-0.0240, +0.0108], by seed -0.0071, +0.0051, -0.0178 -> none
cmc_80nan: decoder 1.0318 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0318 [+0.0198, +0.0438], by seed +0.0336, +0.0283, +0.0336 -> worse
  decoder - tuned bar (1.0000): +0.0318 [+0.0198, +0.0438], by seed +0.0336, +0.0283, +0.0336 -> worse
  decoder - strong tier (beside), best by run ['condexp', 'softimpute'] (0.9916): +0.0402 [+0.0291, +0.0513], by seed +0.0417, +0.0365, +0.0423 -> worse
  mean impute_score: condexp 0.9919, softimpute 0.9920, mean_mode 1.0000, decoder 1.0318, ice 1.0352, knn10 1.0356, lgbm 1.0562, hgb 1.0601, missforest 1.0753, knn5 1.0769
  mean rmse_num_z: condexp 0.9297, softimpute 0.9301, decoder 0.9604, lgbm 0.9621, mean_mode 0.9653, hgb 0.9882, knn10 0.9912, missforest 1.0059, knn5 1.0221, ice 1.0412
  mean mae_num_z: softimpute 0.7468, condexp 0.7483, lgbm 0.7694, decoder 0.7765, mean_mode 0.7789, hgb 0.7863, missforest 0.7924, knn10 0.7958, knn5 0.8189, ice 0.8254
  mean acc_cat: missforest 0.5919, knn5 0.5929, lgbm 0.5962, hgb 0.5973, decoder 0.6079, knn10 0.6095, ice 0.6150, mean_mode 0.6237, condexp 0.6237, softimpute 0.6237
  mean macro_f1_cat: mean_mode 0.2848, condexp 0.2848, softimpute 0.2848, decoder 0.3129, lgbm 0.3362, knn10 0.3362, missforest 0.3401, ice 0.3422, knn5 0.3464, hgb 0.3601
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0318 [+0.0198, +0.0438], by seed +0.0336, +0.0283, +0.0336 -> worse
H ON THE TABLES OF E198: win 7 / neither 4 / loss 1 of 12 -> supported

=== the tables of E200 at H, E201's seeds [7311, 7969, 8039]: 24 variants ===
diabetes_20nan: decoder 0.8819 over 15 folds
  decoder - bar, best by run ['hgb', 'knn10'] (0.9265): -0.0446 [-0.0619, -0.0272], by seed -0.0410, -0.0612, -0.0314 -> better
  decoder - tuned bar (0.8832): -0.0012 [-0.0137, +0.0112], by seed +0.0046, -0.0191, +0.0109 -> none
  decoder - strong tier (beside), best by run ['missforest'] (0.8792): +0.0028 [-0.0060, +0.0115], by seed +0.0161, -0.0094, +0.0016 -> none
  mean impute_score: missforest 0.8792, decoder 0.8819, ice 0.8877, condexp 0.8895, hgb 0.9351, knn10 0.9352, lgbm 0.9422, knn5 0.9716, mean_mode 1.0000, softimpute 1.0458
  mean rmse_num_z: missforest 0.8833, decoder 0.8861, ice 0.8912, condexp 0.8933, hgb 0.9391, knn10 0.9401, lgbm 0.9461, knn5 0.9768, mean_mode 1.0051, softimpute 1.0486
  mean mae_num_z: decoder 0.6480, missforest 0.6481, ice 0.6595, condexp 0.6664, hgb 0.6974, knn10 0.6979, lgbm 0.7028, knn5 0.7270, softimpute 0.7775, mean_mode 0.7794
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.8861): -0.0041 [-0.0195, +0.0112], by seed +0.0031, -0.0263, +0.0109 -> none
diabetes_40nan: decoder 0.9330 over 15 folds
  decoder - bar, best by run ['knn10', 'mean_mode'] (0.9954): -0.0624 [-0.0729, -0.0519], by seed -0.0664, -0.0596, -0.0612 -> better
  decoder - tuned bar (0.9429): -0.0099 [-0.0170, -0.0028], by seed -0.0124, -0.0052, -0.0121 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.9334): -0.0004 [-0.0097, +0.0089], by seed +0.0015, -0.0027, -0.0000 -> none
  mean impute_score: decoder 0.9330, condexp 0.9334, missforest 0.9473, knn10 0.9957, mean_mode 1.0000, lgbm 1.0129, hgb 1.0138, knn5 1.0463, ice 1.0796, softimpute 1.1552
  mean rmse_num_z: decoder 0.9477, condexp 0.9481, missforest 0.9622, knn10 1.0114, mean_mode 1.0156, lgbm 1.0284, hgb 1.0294, knn5 1.0629, ice 1.0964, softimpute 1.1732
  mean mae_num_z: decoder 0.6942, missforest 0.6991, condexp 0.7031, knn10 0.7569, hgb 0.7636, lgbm 0.7642, mean_mode 0.7800, ice 0.7943, knn5 0.7949, softimpute 0.8550
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.9496): -0.0166 [-0.0255, -0.0077], by seed -0.0186, -0.0190, -0.0121 -> better
diabetes_60nan: decoder 0.9940 over 15 folds
  decoder - bar, best by run ['knn10', 'mean_mode'] (0.9973): -0.0033 [-0.0144, +0.0078], by seed +0.0013, +0.0036, -0.0146 -> none
  decoder - tuned bar (0.9621): +0.0319 [+0.0245, +0.0393], by seed +0.0367, +0.0371, +0.0219 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (0.9526): +0.0414 [+0.0329, +0.0499], by seed +0.0462, +0.0433, +0.0347 -> worse
  mean impute_score: condexp 0.9526, decoder 0.9940, knn10 0.9976, mean_mode 1.0000, missforest 1.0170, hgb 1.0222, lgbm 1.0245, ice 1.0268, knn5 1.0460, softimpute 1.0610
  mean rmse_num_z: condexp 0.9861, decoder 1.0290, knn10 1.0325, mean_mode 1.0350, missforest 1.0531, hgb 1.0582, lgbm 1.0604, ice 1.0630, knn5 1.0825, softimpute 1.0981
  mean mae_num_z: condexp 0.7378, decoder 0.7753, knn10 0.7778, missforest 0.7786, hgb 0.7889, lgbm 0.7906, ice 0.7916, mean_mode 0.7929, softimpute 0.8104, knn5 0.8146
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.9648): +0.0292 [+0.0204, +0.0380], by seed +0.0334, +0.0365, +0.0177 -> worse
diabetes_80nan: decoder 1.0193 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0193 [+0.0132, +0.0255], by seed +0.0171, +0.0184, +0.0226 -> worse
  decoder - tuned bar (0.9943): +0.0251 [+0.0177, +0.0324], by seed +0.0232, +0.0253, +0.0266 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (0.9968): +0.0225 [+0.0152, +0.0298], by seed +0.0185, +0.0264, +0.0227 -> worse
  mean impute_score: condexp 0.9968, mean_mode 1.0000, knn10 1.0040, decoder 1.0193, hgb 1.0348, lgbm 1.0362, knn5 1.0381, ice 1.0408, softimpute 1.0445, missforest 1.0780
  mean rmse_num_z: condexp 1.0239, mean_mode 1.0272, knn10 1.0314, decoder 1.0471, hgb 1.0631, lgbm 1.0645, knn5 1.0662, ice 1.0691, softimpute 1.0728, missforest 1.1074
  mean mae_num_z: condexp 0.7672, knn10 0.7778, mean_mode 0.7842, decoder 0.7934, hgb 0.7979, ice 0.8007, lgbm 0.8017, knn5 0.8021, softimpute 0.8028, missforest 0.8257
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.9961): +0.0233 [+0.0161, +0.0305], by seed +0.0226, +0.0210, +0.0263 -> worse
steel-plates-fault_20nan: decoder 0.4500 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.4698): -0.0198 [-0.0304, -0.0092], by seed -0.0168, -0.0196, -0.0231 -> better
  decoder - tuned bar (0.4741): -0.0241 [-0.0422, -0.0061], by seed -0.0181, -0.0194, -0.0348 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.4942): -0.0443 [-0.0538, -0.0348], by seed -0.0406, -0.0429, -0.0494 -> better
  mean impute_score: decoder 0.4500, lgbm 0.4698, hgb 0.4716, missforest 0.4942, ice 0.5638, knn5 0.5973, knn10 0.5999, condexp 0.6092, softimpute 0.6733, mean_mode 1.0000
  mean rmse_num_z: decoder 0.5337, lgbm 0.5548, hgb 0.5564, missforest 0.5798, ice 0.6489, knn5 0.6889, knn10 0.6914, condexp 0.6933, softimpute 0.7592, mean_mode 1.1046
  mean mae_num_z: decoder 0.1771, lgbm 0.1776, hgb 0.1782, missforest 0.1867, ice 0.2652, knn5 0.2954, knn10 0.3082, condexp 0.3252, softimpute 0.3642, mean_mode 0.7796
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.4670): -0.0170 [-0.0280, -0.0060], by seed -0.0170, -0.0148, -0.0193 -> better
steel-plates-fault_40nan: decoder 0.5522 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.5913): -0.0392 [-0.0492, -0.0291], by seed -0.0331, -0.0433, -0.0410 -> better
  decoder - tuned bar (0.5902): -0.0380 [-0.0487, -0.0274], by seed -0.0314, -0.0424, -0.0404 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6103): -0.0581 [-0.0728, -0.0434], by seed -0.0539, -0.0606, -0.0598 -> better
  mean impute_score: decoder 0.5522, lgbm 0.5913, hgb 0.5920, missforest 0.6103, condexp 0.6594, ice 0.6724, knn10 0.7006, knn5 0.7140, softimpute 0.7951, mean_mode 1.0000
  mean rmse_num_z: decoder 0.8440, lgbm 0.8876, hgb 0.8883, missforest 0.9080, condexp 0.9521, ice 0.9657, knn10 1.0066, knn5 1.0192, softimpute 1.0901, mean_mode 1.3135
  mean mae_num_z: decoder 0.2500, missforest 0.2651, lgbm 0.2781, hgb 0.2786, ice 0.3752, condexp 0.3827, knn10 0.3962, knn5 0.3979, softimpute 0.4405, mean_mode 0.7818
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.5900): -0.0379 [-0.0485, -0.0273], by seed -0.0305, -0.0428, -0.0403 -> better
steel-plates-fault_60nan: decoder 0.6766 over 15 folds
  decoder - bar, best by run ['hgb'] (0.7119): -0.0353 [-0.0446, -0.0260], by seed -0.0414, -0.0256, -0.0390 -> better
  decoder - tuned bar (0.7058): -0.0293 [-0.0371, -0.0214], by seed -0.0358, -0.0187, -0.0333 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.7039): -0.0273 [-0.0357, -0.0189], by seed -0.0331, -0.0179, -0.0310 -> better
  mean impute_score: decoder 0.6766, missforest 0.7039, hgb 0.7119, lgbm 0.7136, condexp 0.7296, ice 0.7721, knn10 0.8557, softimpute 0.8780, knn5 0.9135, mean_mode 1.0000
  mean rmse_num_z: decoder 0.9053, missforest 0.9343, hgb 0.9430, lgbm 0.9448, condexp 0.9551, ice 0.9987, knn10 1.0941, softimpute 1.1067, knn5 1.1530, mean_mode 1.2428
  mean mae_num_z: missforest 0.3629, decoder 0.3732, hgb 0.4132, lgbm 0.4151, condexp 0.4674, ice 0.5089, softimpute 0.5378, knn10 0.5841, knn5 0.6271, mean_mode 0.7853
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.7089): -0.0323 [-0.0412, -0.0234], by seed -0.0376, -0.0224, -0.0370 -> better
steel-plates-fault_80nan: decoder 0.8716 over 15 folds
  decoder - bar, best by run ['hgb'] (0.8893): -0.0177 [-0.0247, -0.0107], by seed -0.0143, -0.0198, -0.0190 -> better
  decoder - tuned bar (0.8589): +0.0128 [+0.0050, +0.0205], by seed +0.0176, +0.0099, +0.0108 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (0.8333): +0.0383 [+0.0311, +0.0455], by seed +0.0476, +0.0334, +0.0340 -> worse
  mean impute_score: condexp 0.8333, decoder 0.8716, missforest 0.8795, hgb 0.8893, lgbm 0.8906, softimpute 0.9208, knn10 0.9318, ice 0.9500, knn5 0.9784, mean_mode 1.0000
  mean rmse_num_z: condexp 0.8116, decoder 0.8491, missforest 0.8570, hgb 0.8665, lgbm 0.8676, softimpute 0.8967, knn10 0.9081, ice 0.9252, knn5 0.9532, mean_mode 0.9741
  mean mae_num_z: missforest 0.5313, decoder 0.5615, condexp 0.5748, hgb 0.5979, lgbm 0.5993, softimpute 0.6190, knn10 0.6467, knn5 0.6700, ice 0.6912, mean_mode 0.7474
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.8661): +0.0055 [-0.0006, +0.0116], by seed +0.0141, +0.0020, +0.0004 -> none
wdbc_20nan: decoder 0.4637 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.5145): -0.0509 [-0.0613, -0.0405], by seed -0.0575, -0.0429, -0.0522 -> better
  decoder - tuned bar (0.5149): -0.0512 [-0.0594, -0.0430], by seed -0.0546, -0.0454, -0.0536 -> better
  decoder - strong tier (beside), best by run ['ice'] (0.4750): -0.0113 [-0.0339, +0.0113], by seed -0.0188, +0.0020, -0.0172 -> none
  mean impute_score: decoder 0.4637, ice 0.4750, softimpute 0.4965, missforest 0.5112, lgbm 0.5146, hgb 0.5185, condexp 0.5278, knn5 0.6063, knn10 0.6136, mean_mode 1.0000
  mean rmse_num_z: decoder 0.4846, ice 0.4958, softimpute 0.5173, missforest 0.5354, lgbm 0.5374, hgb 0.5414, condexp 0.5515, knn5 0.6335, knn10 0.6421, mean_mode 1.0382
  mean mae_num_z: ice 0.2535, decoder 0.2736, missforest 0.2850, softimpute 0.2988, lgbm 0.2994, hgb 0.3017, condexp 0.3249, knn5 0.3744, knn10 0.3756, mean_mode 0.7555
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.5178): -0.0542 [-0.0637, -0.0446], by seed -0.0604, -0.0437, -0.0584 -> better
wdbc_40nan: decoder 0.5365 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.6072): -0.0706 [-0.0880, -0.0532], by seed -0.0613, -0.0637, -0.0868 -> better
  decoder - tuned bar (0.6023): -0.0658 [-0.0827, -0.0488], by seed -0.0575, -0.0573, -0.0825 -> better
  decoder - strong tier (beside), best by run ['ice'] (0.5022): +0.0343 [+0.0214, +0.0472], by seed +0.0320, +0.0397, +0.0312 -> worse
  mean impute_score: ice 0.5022, decoder 0.5365, missforest 0.5480, softimpute 0.5686, hgb 0.6078, lgbm 0.6079, knn10 0.6706, knn5 0.6779, condexp 0.7188, mean_mode 1.0000
  mean rmse_num_z: ice 0.5062, decoder 0.5407, missforest 0.5526, softimpute 0.5727, hgb 0.6128, lgbm 0.6129, knn10 0.6766, knn5 0.6837, condexp 0.7230, mean_mode 1.0071
  mean mae_num_z: ice 0.3088, missforest 0.3216, decoder 0.3317, softimpute 0.3450, lgbm 0.3771, hgb 0.3775, knn10 0.4159, knn5 0.4215, condexp 0.4791, mean_mode 0.7471
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.6053): -0.0688 [-0.0846, -0.0530], by seed -0.0625, -0.0592, -0.0847 -> better
wdbc_60nan: decoder 0.6506 over 15 folds
  decoder - bar, best by run ['hgb'] (0.7422): -0.0916 [-0.1045, -0.0787], by seed -0.0919, -0.0892, -0.0937 -> better
  decoder - tuned bar (0.7371): -0.0864 [-0.0980, -0.0749], by seed -0.0903, -0.0866, -0.0825 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6124): +0.0382 [+0.0257, +0.0506], by seed +0.0393, +0.0381, +0.0371 -> worse
  mean impute_score: missforest 0.6124, decoder 0.6506, ice 0.6570, condexp 0.7209, hgb 0.7422, lgbm 0.7449, softimpute 0.7461, knn10 0.7897, knn5 0.8317, mean_mode 1.0000
  mean rmse_num_z: missforest 0.6306, decoder 0.6696, ice 0.6757, condexp 0.7408, hgb 0.7639, lgbm 0.7666, softimpute 0.7672, knn10 0.8136, knn5 0.8563, mean_mode 1.0289
  mean mae_num_z: missforest 0.3874, decoder 0.4291, ice 0.4428, softimpute 0.4918, condexp 0.5061, hgb 0.5095, lgbm 0.5118, knn10 0.5280, knn5 0.5654, mean_mode 0.7602
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.7396): -0.0889 [-0.1014, -0.0765], by seed -0.0894, -0.0881, -0.0893 -> better
wdbc_80nan: decoder 0.8584 over 15 folds
  decoder - bar, best by run ['knn10'] (0.8929): -0.0344 [-0.0494, -0.0195], by seed -0.0348, -0.0408, -0.0277 -> better
  decoder - tuned bar (0.8951): -0.0366 [-0.0511, -0.0221], by seed -0.0350, -0.0437, -0.0311 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.7727): +0.0857 [+0.0710, +0.1004], by seed +0.0939, +0.0767, +0.0866 -> worse
  mean impute_score: missforest 0.7727, condexp 0.7958, decoder 0.8584, knn10 0.8929, ice 0.9121, knn5 0.9254, softimpute 0.9360, hgb 0.9686, lgbm 0.9749, mean_mode 1.0000
  mean rmse_num_z: missforest 0.7986, condexp 0.8227, decoder 0.8872, knn10 0.9229, ice 0.9427, knn5 0.9563, softimpute 0.9666, hgb 1.0003, lgbm 1.0068, mean_mode 1.0332
  mean mae_num_z: missforest 0.5250, condexp 0.5683, decoder 0.6096, knn10 0.6290, knn5 0.6577, softimpute 0.6649, ice 0.6673, hgb 0.7261, lgbm 0.7319, mean_mode 0.7597
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.9018): -0.0433 [-0.0596, -0.0271], by seed -0.0410, -0.0540, -0.0349 -> better
texture_20nan: decoder 0.1089 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.1367): -0.0278 [-0.0306, -0.0251], by seed -0.0282, -0.0272, -0.0281 -> better
  decoder - tuned bar (0.1313): -0.0224 [-0.0251, -0.0196], by seed -0.0224, -0.0219, -0.0227 -> better
  decoder - strong tier (beside), best by run ['ice'] (0.1119): -0.0030 [-0.0060, +0.0001], by seed -0.0020, -0.0014, -0.0055 -> none
  mean impute_score: decoder 0.1089, ice 0.1119, missforest 0.1205, lgbm 0.1367, hgb 0.1381, knn5 0.1528, knn10 0.1597, condexp 0.1598, softimpute 0.2787, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1090, ice 0.1119, missforest 0.1206, lgbm 0.1369, hgb 0.1383, knn5 0.1529, knn10 0.1599, condexp 0.1599, softimpute 0.2788, mean_mode 1.0009
  mean mae_num_z: ice 0.0714, decoder 0.0757, missforest 0.0771, lgbm 0.0895, hgb 0.0897, knn5 0.1082, knn10 0.1127, condexp 0.1162, softimpute 0.2090, mean_mode 0.7919
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.1313): -0.0224 [-0.0250, -0.0197], by seed -0.0226, -0.0214, -0.0231 -> better
texture_40nan: decoder 0.1290 over 15 folds
  decoder - bar, best by run ['knn5'] (0.1817): -0.0527 [-0.0555, -0.0500], by seed -0.0525, -0.0521, -0.0535 -> better
  decoder - tuned bar (0.1816): -0.0526 [-0.0557, -0.0496], by seed -0.0525, -0.0521, -0.0532 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.1481): -0.0191 [-0.0216, -0.0166], by seed -0.0193, -0.0181, -0.0199 -> better
  mean impute_score: decoder 0.1290, missforest 0.1481, ice 0.1764, knn5 0.1817, knn10 0.1862, lgbm 0.1880, hgb 0.1893, condexp 0.2091, softimpute 0.2649, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1294, missforest 0.1487, ice 0.1771, knn5 0.1824, knn10 0.1870, lgbm 0.1888, hgb 0.1901, condexp 0.2099, softimpute 0.2659, mean_mode 1.0038
  mean mae_num_z: decoder 0.0898, missforest 0.0935, ice 0.1108, lgbm 0.1247, hgb 0.1250, knn5 0.1253, knn10 0.1284, condexp 0.1556, softimpute 0.1959, mean_mode 0.7941
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.1829): -0.0539 [-0.0570, -0.0509], by seed -0.0544, -0.0537, -0.0537 -> better
texture_60nan: decoder 0.1710 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.2687): -0.0976 [-0.1004, -0.0949], by seed -0.0990, -0.0947, -0.0992 -> better
  decoder - tuned bar (0.2638): -0.0927 [-0.0954, -0.0900], by seed -0.0940, -0.0899, -0.0943 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.2338): -0.0628 [-0.0663, -0.0592], by seed -0.0649, -0.0604, -0.0630 -> better
  mean impute_score: decoder 0.1710, missforest 0.2338, lgbm 0.2687, hgb 0.2694, ice 0.2801, condexp 0.2833, softimpute 0.2856, knn10 0.3449, knn5 0.3886, mean_mode 1.0000
  mean rmse_num_z: decoder 0.1693, missforest 0.2314, lgbm 0.2659, hgb 0.2666, ice 0.2773, condexp 0.2803, softimpute 0.2826, knn10 0.3414, knn5 0.3846, mean_mode 0.9896
  mean mae_num_z: decoder 0.1179, missforest 0.1402, lgbm 0.1827, hgb 0.1830, ice 0.1867, softimpute 0.2067, condexp 0.2107, knn10 0.2269, knn5 0.2568, mean_mode 0.7861
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.2650): -0.0940 [-0.0963, -0.0916], by seed -0.0948, -0.0923, -0.0948 -> better
texture_80nan: decoder 0.3048 over 15 folds
  decoder - bar, best by run ['hgb'] (0.4571): -0.1523 [-0.1572, -0.1474], by seed -0.1479, -0.1536, -0.1555 -> better
  decoder - tuned bar (0.4541): -0.1493 [-0.1541, -0.1446], by seed -0.1455, -0.1501, -0.1524 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.4076): -0.1028 [-0.1079, -0.0977], by seed -0.1005, -0.1016, -0.1064 -> better
  mean impute_score: decoder 0.3048, condexp 0.4076, hgb 0.4571, lgbm 0.4580, missforest 0.4598, softimpute 0.4937, knn10 0.5960, knn5 0.6445, ice 0.8268, mean_mode 1.0000
  mean rmse_num_z: decoder 0.3021, condexp 0.4039, hgb 0.4530, lgbm 0.4539, missforest 0.4557, softimpute 0.4892, knn10 0.5907, knn5 0.6388, ice 0.8194, mean_mode 0.9910
  mean mae_num_z: decoder 0.2115, missforest 0.2966, condexp 0.2995, hgb 0.3208, lgbm 0.3215, softimpute 0.3445, knn10 0.4292, knn5 0.4661, ice 0.6132, mean_mode 0.7855
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.4559): -0.1511 [-0.1560, -0.1463], by seed -0.1470, -0.1516, -0.1548 -> better
splice_20nan: decoder 0.8862 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.8522): +0.0340 [+0.0294, +0.0385], by seed +0.0379, +0.0329, +0.0311 -> worse
  decoder - tuned bar (0.8487): +0.0375 [+0.0333, +0.0417], by seed +0.0375, +0.0398, +0.0352 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.8419): +0.0443 [+0.0375, +0.0511], by seed +0.0485, +0.0407, +0.0438 -> worse
  mean impute_score: missforest 0.8419, lgbm 0.8532, hgb 0.8556, decoder 0.8862, knn5 0.9122, knn10 0.9252, ice 0.9274, mean_mode 1.0000, condexp 1.0000, softimpute 1.0000
  mean acc_cat: mean_mode 0.2991, condexp 0.2991, softimpute 0.2991, ice 0.3500, knn10 0.3515, knn5 0.3606, decoder 0.3789, hgb 0.4004, lgbm 0.4020, missforest 0.4099
  mean macro_f1_cat: mean_mode 0.1136, condexp 0.1136, softimpute 0.1136, knn10 0.3195, ice 0.3325, knn5 0.3333, decoder 0.3469, hgb 0.3586, missforest 0.3720, lgbm 0.3751
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.8475): +0.0387 [+0.0341, +0.0434], by seed +0.0415, +0.0377, +0.0369 -> worse
splice_40nan: decoder 0.9360 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.9191): +0.0169 [+0.0102, +0.0236], by seed +0.0061, +0.0237, +0.0210 -> worse
  decoder - tuned bar (0.9174): +0.0186 [+0.0131, +0.0240], by seed +0.0113, +0.0243, +0.0201 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.8994): +0.0366 [+0.0290, +0.0441], by seed +0.0316, +0.0394, +0.0386 -> worse
  mean impute_score: missforest 0.8994, lgbm 0.9191, hgb 0.9206, knn5 0.9322, knn10 0.9351, decoder 0.9360, ice 0.9723, mean_mode 1.0000, condexp 1.0000, softimpute 1.0000
  mean acc_cat: mean_mode 0.2971, condexp 0.2971, softimpute 0.2971, ice 0.3165, decoder 0.3421, knn10 0.3427, knn5 0.3447, hgb 0.3529, lgbm 0.3540, missforest 0.3678
  mean macro_f1_cat: mean_mode 0.1119, condexp 0.1119, softimpute 0.1119, decoder 0.2894, ice 0.2990, knn10 0.3076, knn5 0.3150, hgb 0.3179, lgbm 0.3241, missforest 0.3249
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.9198): +0.0162 [+0.0076, +0.0248], by seed +0.0051, +0.0233, +0.0202 -> worse
splice_60nan: decoder 0.9946 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.9669): +0.0277 [+0.0205, +0.0350], by seed +0.0296, +0.0211, +0.0326 -> worse
  decoder - tuned bar (0.9643): +0.0303 [+0.0231, +0.0376], by seed +0.0307, +0.0256, +0.0346 -> worse
  decoder - strong tier (beside), best by run ['missforest'] (0.9771): +0.0175 [+0.0117, +0.0233], by seed +0.0192, +0.0140, +0.0194 -> worse
  mean impute_score: lgbm 0.9669, hgb 0.9698, knn10 0.9739, knn5 0.9767, missforest 0.9771, decoder 0.9946, mean_mode 1.0000, condexp 1.0000, softimpute 1.0000, ice 1.0019
  mean acc_cat: ice 0.2946, mean_mode 0.2959, softimpute 0.2959, condexp 0.2959, decoder 0.2997, missforest 0.3121, knn5 0.3123, knn10 0.3143, hgb 0.3172, lgbm 0.3192
  mean macro_f1_cat: mean_mode 0.1111, condexp 0.1111, softimpute 0.1111, decoder 0.1951, missforest 0.2539, ice 0.2754, knn10 0.2778, knn5 0.2823, hgb 0.2838, lgbm 0.2891
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (0.9678): +0.0268 [+0.0188, +0.0348], by seed +0.0294, +0.0206, +0.0305 -> worse
splice_80nan: decoder 1.0190 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): +0.0190 [+0.0163, +0.0217], by seed +0.0198, +0.0194, +0.0178 -> worse
  decoder - tuned bar (0.9990): +0.0200 [+0.0170, +0.0231], by seed +0.0203, +0.0218, +0.0180 -> worse
  decoder - strong tier (beside), best by run ['condexp'] (1.0000): +0.0190 [+0.0163, +0.0217], by seed +0.0198, +0.0194, +0.0178 -> worse
  mean impute_score: mean_mode 1.0000, condexp 1.0000, softimpute 1.0000, missforest 1.0078, hgb 1.0155, lgbm 1.0157, decoder 1.0190, ice 1.0244, knn10 1.0250, knn5 1.0368
  mean acc_cat: knn5 0.2705, knn10 0.2788, ice 0.2793, decoder 0.2830, lgbm 0.2854, hgb 0.2855, missforest 0.2909, mean_mode 0.2964, condexp 0.2964, softimpute 0.2964
  mean macro_f1_cat: mean_mode 0.1100, condexp 0.1100, softimpute 0.1100, decoder 0.1369, missforest 0.2108, lgbm 0.2190, knn5 0.2401, knn10 0.2414, ice 0.2537, hgb 0.2559
  -> loss
  beside, no call:  decoder - the bar tuned on the validation mask (1.0000): +0.0190 [+0.0163, +0.0217], by seed +0.0198, +0.0194, +0.0178 -> worse
churn_20nan: decoder 0.7681 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.8050): -0.0370 [-0.0430, -0.0309], by seed -0.0353, -0.0364, -0.0391 -> better
  decoder - tuned bar (0.7708): -0.0028 [-0.0063, +0.0007], by seed -0.0020, -0.0005, -0.0057 -> equivalent
  decoder - strong tier (beside), best by run ['ice'] (0.7672): +0.0008 [-0.0009, +0.0026], by seed +0.0015, +0.0009, +0.0001 -> equivalent
  mean impute_score: ice 0.7672, decoder 0.7681, missforest 0.7991, lgbm 0.8050, hgb 0.8090, condexp 0.8205, knn10 0.9299, knn5 0.9708, mean_mode 1.0000, softimpute 1.1062
  mean rmse_num_z: ice 0.7417, decoder 0.7420, hgb 0.7695, lgbm 0.7707, missforest 0.7724, condexp 0.7738, knn10 0.9041, knn5 0.9492, mean_mode 0.9977, softimpute 1.1302
  mean mae_num_z: ice 0.4436, decoder 0.4769, hgb 0.4809, lgbm 0.4821, missforest 0.4922, condexp 0.5175, softimpute 0.6851, knn10 0.6860, knn5 0.7166, mean_mode 0.8014
  mean acc_cat: knn5 0.5991, knn10 0.6081, mean_mode 0.6169, condexp 0.6169, softimpute 0.6169, hgb 0.6327, lgbm 0.6420, missforest 0.6558, decoder 0.6683, ice 0.6693
  mean macro_f1_cat: mean_mode 0.2954, condexp 0.2954, softimpute 0.2954, knn10 0.4104, ice 0.4179, knn5 0.4196, decoder 0.4214, missforest 0.4380, hgb 0.4498, lgbm 0.4518
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.7706): -0.0025 [-0.0052, +0.0001], by seed -0.0012, -0.0006, -0.0057 -> equivalent
churn_40nan: decoder 0.8419 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.8897): -0.0478 [-0.0517, -0.0438], by seed -0.0501, -0.0453, -0.0478 -> better
  decoder - tuned bar (0.8444): -0.0025 [-0.0046, -0.0003], by seed -0.0010, -0.0025, -0.0039 -> better
  decoder - strong tier (beside), best by run ['condexp'] (0.8731): -0.0311 [-0.0343, -0.0280], by seed -0.0300, -0.0316, -0.0317 -> better
  mean impute_score: decoder 0.8419, condexp 0.8731, ice 0.8806, lgbm 0.8897, hgb 0.8931, missforest 0.9189, softimpute 0.9948, mean_mode 1.0000, knn10 1.0039, knn5 1.0536
  mean rmse_num_z: decoder 0.8314, condexp 0.8477, hgb 0.8702, lgbm 0.8706, ice 0.8762, missforest 0.9050, knn10 0.9986, softimpute 1.0011, mean_mode 1.0076, knn5 1.0540
  mean mae_num_z: ice 0.5679, decoder 0.5745, hgb 0.5972, lgbm 0.5975, condexp 0.6001, missforest 0.6171, softimpute 0.6610, knn10 0.7785, mean_mode 0.8100, knn5 0.8208
  mean acc_cat: knn5 0.5852, knn10 0.5959, hgb 0.6129, missforest 0.6164, condexp 0.6172, mean_mode 0.6172, softimpute 0.6172, lgbm 0.6201, ice 0.6461, decoder 0.6519
  mean macro_f1_cat: mean_mode 0.2955, condexp 0.2955, softimpute 0.2955, knn10 0.3596, knn5 0.3799, missforest 0.4036, decoder 0.4047, ice 0.4087, lgbm 0.4292, hgb 0.4295
  -> win
  beside, no call:  decoder - the bar tuned on the validation mask (0.8446): -0.0027 [-0.0048, -0.0006], by seed -0.0010, -0.0031, -0.0040 -> better
churn_60nan: decoder 0.9100 over 15 folds
  decoder - bar, best by run ['lgbm'] (0.9705): -0.0605 [-0.0647, -0.0563], by seed -0.0571, -0.0635, -0.0609 -> better
  decoder - tuned bar (0.9121): -0.0021 [-0.0059, +0.0017], by seed +0.0010, -0.0049, -0.0024 -> equivalent
  decoder - strong tier (beside), best by run ['condexp'] (0.9218): -0.0118 [-0.0155, -0.0081], by seed -0.0090, -0.0135, -0.0130 -> better
  mean impute_score: decoder 0.9100, condexp 0.9218, ice 0.9580, softimpute 0.9621, lgbm 0.9705, hgb 0.9752, mean_mode 1.0000, missforest 1.0122, knn10 1.0513, knn5 1.0986
  mean rmse_num_z: decoder 0.8954, condexp 0.9017, ice 0.9465, lgbm 0.9514, softimpute 0.9520, hgb 0.9522, mean_mode 0.9994, missforest 1.0043, knn10 1.0379, knn5 1.0873
  mean mae_num_z: decoder 0.6615, condexp 0.6695, ice 0.6713, softimpute 0.6831, lgbm 0.7018, hgb 0.7023, missforest 0.7223, mean_mode 0.8032, knn10 0.8235, knn5 0.8603
  mean acc_cat: knn5 0.5717, knn10 0.5863, hgb 0.6002, lgbm 0.6078, missforest 0.6090, ice 0.6240, condexp 0.6246, mean_mode 0.6246, softimpute 0.6246, decoder 0.6375
  mean macro_f1_cat: mean_mode 0.2962, condexp 0.2962, softimpute 0.2962, knn10 0.3356, knn5 0.3547, decoder 0.3861, missforest 0.3939, ice 0.3950, lgbm 0.4074, hgb 0.4093
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9141): -0.0041 [-0.0073, -0.0008], by seed -0.0035, -0.0063, -0.0024 -> better
churn_80nan: decoder 0.9816 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): -0.0184 [-0.0227, -0.0141], by seed -0.0169, -0.0253, -0.0130 -> better
  decoder - tuned bar (0.9775): +0.0041 [-0.0008, +0.0089], by seed +0.0064, -0.0040, +0.0098 -> equivalent
  decoder - strong tier (beside), best by run ['condexp'] (0.9683): +0.0133 [+0.0090, +0.0177], by seed +0.0150, +0.0063, +0.0186 -> worse
  mean impute_score: condexp 0.9683, decoder 0.9816, softimpute 0.9940, mean_mode 1.0000, ice 1.0123, knn10 1.0551, lgbm 1.0585, hgb 1.0588, missforest 1.0825, knn5 1.1033
  mean rmse_num_z: condexp 0.9624, decoder 0.9701, softimpute 0.9946, mean_mode 1.0021, ice 1.0082, knn10 1.0423, lgbm 1.0457, hgb 1.0465, knn5 1.0917, missforest 1.0931
  mean mae_num_z: condexp 0.7497, decoder 0.7594, softimpute 0.7658, ice 0.7828, mean_mode 0.8060, lgbm 0.8118, hgb 0.8120, missforest 0.8227, knn10 0.8300, knn5 0.8665
  mean acc_cat: knn5 0.5646, lgbm 0.5797, hgb 0.5804, knn10 0.5812, missforest 0.6058, ice 0.6103, decoder 0.6109, mean_mode 0.6243, condexp 0.6243, softimpute 0.6243
  mean macro_f1_cat: mean_mode 0.2953, condexp 0.2953, softimpute 0.2953, knn10 0.3343, knn5 0.3488, decoder 0.3607, ice 0.3644, missforest 0.3691, lgbm 0.3830, hgb 0.3858
  -> neither
  beside, no call:  decoder - the bar tuned on the validation mask (0.9803): +0.0013 [-0.0045, +0.0072], by seed +0.0029, -0.0062, +0.0073 -> equivalent
H ON THE TABLES OF E200: win 13 / neither 4 / loss 7 of 24 -> mixed

beside, no call: over the 48 variants win 21 / neither 11 / loss 16
```

</details>

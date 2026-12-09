# Does a Huber numerical loss close the decoder's absolute-error gap to missForest on `gas-drift`? (E212; pre-registered 2026-12-08 14:05 GMT-3)

This ticket was written and committed before the study's first cell. The smoke runs on seeds 9901 and 9902 under its
own tag and directory, with five decode epochs, and prints no score.

- **Why:** on `gas-drift`, the wide development table, the default decoder is ahead of every logged baseline by the
  squared-error score but behind missForest by absolute error at 20 to 60nan (E190, [79](79-wide-table-standing.md):
  `mae_num_z` 0.0492 against 0.0337, 0.0581 against 0.0409, 0.0713 against 0.0664; E210, [97](97-wide-table-tabpfn.md),
  read the decoder behind TabPFN v2 by `mae_num_z` at 20 to 60nan, beside, while ahead of it by `impute_score`). The decoder trains its numerical heads on the squared error, whose minimiser is the
  conditional mean; an absolute-error loss targets the median. This study changes only the numerical loss.
- **The user's go (2026-12-08):** the answer "1. Loss Huber no gas-drift, 2. Diagnóstico do híbrido, 3. T17, teste
  ponta a ponta" to my backlog proposals, then "na verdade comece pelo 3" (T17 done first, 9fec99b and 1d14f79), then
  "vá". The code change was authorized as a flag off by default, with a tag.
- **Task:** T84 (new).
- **Code:** `--decode_huber_delta` (`DECODE_HUBER_DELTA`), imputation only, default 0.0: above 0 the decode stage's
  numerical loss is twice the Huber loss at that delta, `r²` for `|r| <= delta` and `2 delta |r| - delta²` beyond, in
  the scaled units the model trains in; both head paths (`TridentDecoder._numerical_sums`). At 0 the loss is the same
  `mse_loss` tensor as before. The logged `mse` stays the squared error at every delta. Tag `decode_huber_delta` on every
  imputation parent and trial; `scripts/backfill_decode_huber_delta_tag.py` stamps "0.0" on earlier runs (written and
  tested, **not applied**: applying it is the user's go). One T17 case. Runner
  `scripts/experiments/wide_huber_run.py` (`--selftest` passes).

## What this study is and is not (disclosures)

- **The validation loss changes with the training loss.** The decode stage's validation loss is the same forward, so
  under HU it is the Huber loss too: the loss checkpoint, the plateau scheduler and patience read it. The default
  checkpoint is the induced one (ADR 0015, chosen on validation gaps by `impute_score`), which does not read the loss,
  so the default output's checkpoint rule is unchanged; the epoch it lands on can differ.
- **Checked in the store before this ticket (no GPU):** the deficit is the same at every readout the runs log: the
  headline, the uncalibrated output and the masked cells (20nan 0.0492 / – / 0.0506 against missForest 0.0337 / 0.0357;
  40nan 0.0581 / 0.0577 / 0.0594 against 0.0409 / 0.0442; 60nan 0.0713 / 0.0708 / 0.0725 against 0.0664 / 0.0732; E190's
  12 parents). Calibration and the scored population do not cause it. **Not checked:** the loss checkpoint against the
  induced one; no metric key holds it.
- **How delta was chosen (the rule, written before computing it):** the median of `|imputed - actual|` over every
  numerical induced cell of E190's nine runs at 20, 40 and 60nan (`imputation_fold_*_cells.csv`, the model's training
  units: StandardScaler on the training fold; E190's final `decode/val_loss` 0.0146 to 0.0226 against `rmse_num_z`²
  0.020 to 0.027, the same scale; the cells' `imputed` is the headline output, calibrated at 40 and 60nan, whose
  `mae_num_z` is within 0.0005 of the uncalibrated one), rounded to two figures. The loss sees training cells: E190's
  final `decode/train_loss` is 0.0151, 0.0162 and 0.0202 against `decode/val_loss` 0.0146, 0.0185 and 0.0226 at 20,
  40 and 60nan, so training residuals are on the same scale and delta leaves a comparable share of them linear. Computed 2026-12-08 13:42 GMT-3: **0.03589 → delta 0.036**.
  The quantiles (25/50/75/90/99%) were 0.012/0.028/0.057/0.105/0.330 at 20nan, 0.015/0.034/0.068/0.124/0.381 at 40nan,
  0.018/0.041/0.083/0.154/0.473 at 60nan; 0.1 to 0.2% of cells beyond 1, so a delta of 1 would have left the loss the
  squared error on almost every cell. One setting, no second try.
- **Seen before this ticket:** E190's and E210's whole outcomes on this table (seeds 42/7/13). Nothing on the new seeds.
  **Never pooled with or differenced against E190 or E210.**
- **80nan is outside the study** (there the decoder is already ahead of missForest by absolute error, 0.1104 against
  0.1995): a cost of HU there goes unseen.
- **One development table, MCAR.** Whatever the call, it says nothing about `nomao` or the other tables; no default
  change and no ADR follows from it; a flag change of default is the user's.
- **The rule is mine**, written here before the first cell.
- **Expectation, written before the first cell:** supported about 30, trades about 35, mixed about 20, refuted about
  15. I expect HU's gain by absolute error to be largest at 20nan and its cost by `impute_score` to show at 60nan.

## Design and rule (fixed before the first cell)

- **Arms:** `K`, the imputation defaults with no flag (tag `decode_huber_delta = 0.0`), and `HU`, the same with
  `--decode_huber_delta 0.036`. MLflow tag `experiment = wide-huber-2026-12-08`, `arm = K | HU`.
- **Variants:** `gas-drift_20nan`, `_40nan`, `_60nan` (MCAR), five folds.
- **Seeds:** 7346, 3918, 5207, chosen by me and checked by script in no `SEED`/`seed` parameter or tag value in the
  live store (the same query finds 42 and 5741),
  in no state directory name on either machine, and by `git grep -w` in no tracked file outside the data
  except as unrelated numbers (a row count, score digits). Smoke seeds 9901 and 9902, checked the same way.
- **Units and machines (ADR 0035):** a unit is one variant and seed: its K cell, then its HU cell, in the same queue, so
  the pair is on one machine and HU reads the fold's baselines from the cache K wrote (the cache key holds the machine,
  data and cells, never the model's flags). gorgona8 (RTX 3090 Ti, two queues): 20nan and 40nan of seed 7346. medusa1
  (two RTX 5090, two queues per card): 60nan of seed 7346 and all three levels of seeds 3918 and 5207. 18 runs.
  Within each variant, the comparison the rule reads, the cells split by seed (ADR 0035): at 20 and 40nan seed 7346 is
  on gorgona8 and the other two on medusa1; 60nan is all on medusa1.
- **Readout:** induced cells, the run's headline output (`impute/induced/...`; calibrated at 40 and 60nan by ADR 0027,
  uncalibrated at 20nan). Per variant, HU minus K over the 15 fold pairs by `report_common.verdict` (plain 95% t interval
  excluding zero with every seed agreeing in sign; equivalence margin 1% of K's mean).
- **Primary:** per variant, HU − K on `mae_num_z` and on `impute_score`.
  - **supported:** HU better by `mae_num_z` on 2 or 3 of the 3 variants, and worse by `impute_score` on none;
  - **trades:** HU better by `mae_num_z` on 2 or 3, and worse by `impute_score` on at least one;
  - **refuted:** HU better by `mae_num_z` on none;
  - **mixed:** otherwise (better on exactly one).
- **What each call would mean, written now:** supported, the squared-error loss costs absolute error on this table and
  a robust loss recovers some at no squared-error cost, a candidate for `nomao` under its own pre-registration;
  trades, the loss moves the fill along the mean-to-median line, a choice of metric rather than a gain; refuted, the
  absolute-error gap is not the loss's; mixed, no reading.
- **Beside, no call:** HU − missForest and K − missForest by `mae_num_z` on the same cells (whether HU closes the gap);
  HU − K on `rmse_num_z` and on the uncalibrated readouts; HU − K on the masked cells; wall time and the decode epoch
  each fold's checkpoint lands on.
- **Report:** `scripts/experiments/wide_huber_report.py`, committed with this ticket: `--checks` prints no score (one
  finished run per cell, five folds each, each arm's delta from its `hyperparameters.json`, units by machine); without
  it, the checks, the primary and the things beside, then the call. Run against the smoke's directories with
  `--checks` only. medusa1's run directories are copied into `<gorgona8 state>/medusa1/results` before the read. Before
  it, in the store: 18 parents `FINISHED`, none `RUNNING`, any `FAILED` under the tag listed and explained, mirrors,
  the `decode_huber_delta` tag per arm, hosts. Read once.

## Smoke (before the launch)

- medusa1 card 0, two queues at once: seed 9901 and seed 9902 at 20nan, each K then HU, `--decode_epochs 5`, tag
  `wide-huber-smoke-2026-12-08`, state `/scratch/diogoneiss/e212-smoke`. Checks, no score: four runs `FINISHED` in the
  leader's store with mirrors; `decode_huber_delta` 0.0 on K and 0.036 on HU; peak memory of two cells on one card; the
  tag `baseline_cache = on`, and in each lane HU's wall time against K's (HU reads the baselines K wrote); HU's
  first-epoch `decode/train_loss` differs from K's on the same seed (the flag reaches the model; compared as an
  inequality only); the decode epoch's pace with two cells per card, which sets the projection. If the projection
  passes 15 h, I return to the user before the launch. gorgona8 is not in the smoke: its memory with two cells is
  watched in the first minutes after the launch.

## Notes

- **2026-12-08 17:12 GMT-3, smoke done (no score read).** medusa1 card 0, two queues, 14:05 to 17:10 GMT-3, no
  `FAILED`. Four parents `FINISHED` in the leader's store, each with its mirror; tag `decode_huber_delta` 0.0 on both
  K and 0.036 on both HU; `baseline_cache = on` on all four; host medusa. HU's first-epoch `cv/decode/train_loss/mean`
  (step 0) differs from K's on both seeds (inequality only). Peak memory of two cells on card 0: 22,735 MiB of 32,607.
  Wall time per lane: K 2.30 h and 2.45 h, HU 0.46 h and 0.46 h; per fold, `finetune_seconds` (which holds the
  baselines) 1340 s and 1446 s for K against 10 s and 12 s for HU, so HU read K's cached baselines;
  `pretrain_seconds` 314 to 315 s per fold in every run. Decode pace with two cells on one card: at most about 2 s
  per epoch per fold (HU's 10 to 12 s hold five epochs plus loading and scoring). **Projection** at the 450-epoch cap
  with no early stop: on medusa1 a K cell about 0.44 h pretraining + 1.9 h baselines + 1.25 h decoding, about 3.6 h,
  an HU cell about 1.7 h; with four queues (queues 1 and 3 on card 0, 2 and 4 on card 1) the longest queue holds two
  units, about 10.6 h. gorgona8 runs one unit per queue; E190's cells there took 3.95 to 4.96 h two at a time, so
  K plus HU is about 7.5 h. Under 15 h: launch follows. gorgona8 has a 24 GB card and the smoke peaked at 22.7 GB on
  a 32 GB one, so its memory is watched in the first minutes.
- **2026-12-08 17:21 GMT-3, launched.** Before it, on the smoke and no score read: `wide_huber_report.py --checks` passed on
  medusa1 (4 runs, five folds, delta per arm); every column the read uses is in the smoke's `raw_fold_metrics.csv`
  (`impute/induced/uncalibrated/{mae_num_z,impute_score}` checked in an E190 40nan run instead, the smoke being 20nan);
  the missForest column of HU equals K's on both smoke seeds (True/False only). `--todo` in the launch environment:
  gorgona8 lists the two 7346 units, medusa1 the seven others (no smoke seed), both GPUs idle. Six queues started
  17:21 GMT-3 at 43c1a31's code (421f7e2 adds only notes): gorgona8 two queues on its 3090 Ti, 15 threads each,
  state `/scratch2/diogoneiss/trident-2026-12-08-wide-huber`; medusa1 four queues from `bash -lc` (tracking URI the
  leader's tunnel), queues 1 and 3 on card 0, 2 and 4 on card 1, 8 threads each, state
  `/scratch/diogoneiss/trident-2026-12-08-wide-huber`. No `src/` change is pulled on either machine until the study
  ends (the baseline cache key holds module sources). gorgona8's memory is watched through the first fold.
- **2026-12-08 18:30 GMT-3, gorgona8's memory through fold 1 (no score).** Both K cells on gorgona8 reached fold 2 by 18:29 GMT-3
  (about 68 min for fold 1, baselines included); peak memory on its card 22,085 MiB of 24,564 from the launch to then,
  no out-of-memory and no `FAILED`. At that pace a gorgona8 K cell takes about 5.7 h, so its unit runs about 8 h,
  still under 15 h.
- **2026-12-09 01:59 GMT-3, all 18 cells done; checks before the read (no score).** Last cells: gorgona8 01:27 GMT-3
  (K 5.1 and 5.2 h, HU 2.9 and 2.85 h), medusa1 01:56 GMT-3; no `FAILED` in either progress log. medusa1's run
  directories copied to `<gorgona8 state>/medusa1/results` (14). In the store: 18 parents under the tag, all
  `FINISHED`, none `RUNNING` or `FAILED`, each with exactly one mirror (`source_run_id`); `decode_huber_delta` 0.0 on
  the 9 K and 0.036 on the 9 HU; host gorgona8 on the four seed-7346 runs at 20 and 40nan, medusa on the other 14;
  `baseline_cache = on` on all 18. Within each of the 9 units the per-fold missForest column of HU equals K's
  (True/False only), and K and HU differ in no parameter but `DECODE_HUBER_DELTA` and in no configuration tag but
  `decode_huber_delta`. Every column the report reads has five non-null values in all 18 `raw_fold_metrics.csv`,
  except the separate `uncalibrated/*` columns at 20nan, which do not exist there (20nan's headline is uncalibrated;
  the report reads them only when present). Code: medusa1's 14 runs at 43c1a31; gorgona8's K at 421f7e2 and HU at
  39f962f, commits after 43c1a31 that change only docs (`git diff --stat 43c1a31 HEAD -- src train.py main.py opt.py`
  empty). `wide_huber_report.py --checks`: exit 0, "checks passed: 18 runs, five folds each, delta per arm K 0.0,
  HU 0.036; units by machine: gorgona8 2, medusa1 7". The read follows, once.

## Outcome (2026-12-09 02:01 GMT-3): supported

Read once at 2026-12-09 02:00:22 GMT-3 (`wide_huber_report.py`, exit 0, stderr empty), the printout unedited:

```text
checks passed: 18 runs, five folds each, delta per arm K 0.0, HU 0.036; units by machine: gorgona8 2, medusa1 7

gas-drift_20nan (seeds [3918, 5207, 7346], 15 fold pairs; headline output, induced cells)
  PRIMARY HU − K mae_num_z: 0.0405 against 0.0500, -0.0094 [-0.0114, -0.0075], by seed -0.0099, -0.0093, -0.0091 -> better
  PRIMARY HU − K impute_score: 0.1508 against 0.1454, +0.0054 [-0.0049, +0.0157], by seed -0.0013, +0.0117, +0.0058 -> none
  beside, no call:
  HU − K rmse_num_z: 0.1519 against 0.1463, +0.0056 [-0.0049, +0.0161], by seed -0.0012, +0.0119, +0.0061 -> none
  HU − K masked cells mae_num_z: 0.0421 against 0.0514, -0.0093 [-0.0112, -0.0074], by seed -0.0099, -0.0091, -0.0089 -> better
  HU − missForest mae_num_z: 0.0405 against 0.0336, +0.0069 [+0.0060, +0.0079], by seed +0.0066, +0.0064, +0.0077 -> worse
  K − missForest mae_num_z: 0.0500 against 0.0336, +0.0164 [+0.0147, +0.0180], by seed +0.0166, +0.0157, +0.0168 -> worse
  K: induced checkpoint epoch per fold 194 to 421 (median 374); 3.81 h per run (folds' total_seconds)
  HU: induced checkpoint epoch per fold 224 to 413 (median 380); 1.76 h per run (folds' total_seconds)

gas-drift_40nan (seeds [3918, 5207, 7346], 15 fold pairs; headline output, induced cells)
  PRIMARY HU − K mae_num_z: 0.0463 against 0.0570, -0.0107 [-0.0128, -0.0086], by seed -0.0111, -0.0118, -0.0092 -> better
  PRIMARY HU − K impute_score: 0.1600 against 0.1573, +0.0027 [-0.0031, +0.0085], by seed +0.0028, +0.0054, -0.0001 -> none
  beside, no call:
  HU − K rmse_num_z: 0.1608 against 0.1581, +0.0027 [-0.0031, +0.0085], by seed +0.0029, +0.0052, -0.0001 -> none
  HU − K uncalibrated mae_num_z: 0.0457 against 0.0568, -0.0111 [-0.0133, -0.0089], by seed -0.0116, -0.0123, -0.0094 -> better
  HU − K uncalibrated impute_score: 0.1597 against 0.1572, +0.0024 [-0.0035, +0.0084], by seed +0.0024, +0.0049, +0.0000 -> none
  HU − K masked cells mae_num_z: 0.0469 against 0.0582, -0.0113 [-0.0134, -0.0093], by seed -0.0119, -0.0126, -0.0096 -> better
  HU − missForest mae_num_z: 0.0463 against 0.0411, +0.0052 [+0.0048, +0.0057], by seed +0.0058, +0.0048, +0.0051 -> worse
  K − missForest mae_num_z: 0.0570 against 0.0411, +0.0160 [+0.0138, +0.0181], by seed +0.0169, +0.0166, +0.0143 -> worse
  K: induced checkpoint epoch per fold 174 to 449 (median 365); 3.45 h per run (folds' total_seconds)
  HU: induced checkpoint epoch per fold 333 to 436 (median 391); 1.65 h per run (folds' total_seconds)

gas-drift_60nan (seeds [3918, 5207, 7346], 15 fold pairs; headline output, induced cells)
  PRIMARY HU − K mae_num_z: 0.0580 against 0.0707, -0.0127 [-0.0135, -0.0119], by seed -0.0127, -0.0132, -0.0122 -> better
  PRIMARY HU − K impute_score: 0.1633 against 0.1652, -0.0019 [-0.0062, +0.0023], by seed -0.0001, -0.0001, -0.0056 -> none
  beside, no call:
  HU − K rmse_num_z: 0.1635 against 0.1654, -0.0019 [-0.0062, +0.0023], by seed -0.0001, -0.0001, -0.0056 -> none
  HU − K uncalibrated mae_num_z: 0.0572 against 0.0701, -0.0129 [-0.0136, -0.0122], by seed -0.0131, -0.0134, -0.0122 -> better
  HU − K uncalibrated impute_score: 0.1629 against 0.1647, -0.0018 [-0.0060, +0.0023], by seed -0.0001, -0.0004, -0.0050 -> none
  HU − K masked cells mae_num_z: 0.0579 against 0.0714, -0.0135 [-0.0142, -0.0128], by seed -0.0134, -0.0140, -0.0130 -> better
  HU − missForest mae_num_z: 0.0580 against 0.0667, -0.0086 [-0.0093, -0.0080], by seed -0.0087, -0.0086, -0.0086 -> better
  K − missForest mae_num_z: 0.0707 against 0.0667, +0.0041 [+0.0031, +0.0051], by seed +0.0040, +0.0046, +0.0036 -> worse
  K: induced checkpoint epoch per fold 371 to 435 (median 402); 2.45 h per run (folds' total_seconds)
  HU: induced checkpoint epoch per fold 320 to 436 (median 395); 1.25 h per run (folds' total_seconds)

E212 PRIMARY over 3 variants: HU better by mae_num_z on 3, worse by impute_score on 0 -> supported
  (supported: better on 2 or 3 and worse on none; trades: better on 2 or 3 and worse on 1 or more; refuted: better on none; mixed: better on 1; fold-pair t, seed agreement; margin 1% of K's mean)
```

- **Call: supported** by the rule fixed before the first cell. HU is better than K by `mae_num_z` at all three levels
  (−0.0094, −0.0107, −0.0127; every seed agrees, every interval excludes zero) and worse by `impute_score` at none.
  The ticket's meaning, written before the launch: "the squared-error loss costs absolute error on this table and a
  robust loss recovers some at no squared-error cost, a candidate for `nomao` under its own pre-registration".
- **"No squared-error cost" is not shown as equivalence.** All three `impute_score` calls are `none`, not
  `equivalent`: the intervals are [−0.0049, +0.0157] at 20nan, [−0.0031, +0.0085] at 40nan and [−0.0062, +0.0023] at
  60nan against margins near 0.0015, and two of three seeds are positive at 20 and 40nan. The study found no cost by
  its rule; it cannot exclude one at 20 and 40nan. `rmse_num_z` moves with `impute_score` (all-numerical table).
- **Beside, no call.** The masked cells and the uncalibrated readouts (40 and 60nan) move like the headline. Against
  missForest by `mae_num_z`: HU still behind at 20nan (+0.0069) and 40nan (+0.0052), ahead at 60nan (−0.0086); K
  behind at all three. Checkpoint epochs overlap between the arms. Wall time is not an arm comparison: HU read the
  baselines K had cached, so its hours exclude the baselines.
- **Scope.** `gas-drift` is the development table (ADR 0026), and delta 0.036 came from E190's `gas-drift` cells, so
  the delta is tuned to this table. The rule is mine. No default change, no ADR change, no backfill applied; nothing
  is pooled with or differenced against E190 or E210. The split ran as designed: seed 7346 at 20 and 40nan on
  gorgona8, the rest on medusa1, each K/HU pair on one machine.
- **Next, for the user to decide:** HU on `nomao` (confirmation table) under its own pre-registration, with delta kept
  at 0.036 or re-derived by the same rule on `nomao`'s cells.

## Correction (2026-12-09 02:03 GMT-3)

- **Code identity.** The 01:59 note said gorgona8's commits after 43c1a31 "change only docs". The range 43c1a31 to
  39f962f also adds `scripts/experiments/hybrid_pick_diagnostic.py` (142ff3e, E213's script), which no training or
  runner module imports; `git diff --stat 43c1a31 39f962f -- . ':!docs' ':!graphify-out'` lists that file only, and
  nothing under `src`, `train.py`, `main.py` or `opt.py` changed. 421f7e2 changes no file outside `docs`.
- **Next step.** Re-deriving delta on `nomao`'s cells would set a hyperparameter from the confirmation table's scored
  cells, which ADR 0026 decision 2 rules out ("nothing is tuned or chosen on `nomao`"). The confirmation keeps delta
  0.036, fixed on `gas-drift`; re-deriving it is not an option under that ADR.

# Does the default's standing on `biodeg` hold against the tuned bar? (E199, T77; pre-registered 2026-12-01 13:00 GMT-3)

## Why

E195 ([ticket 84](84-biodeg-confirmation.md)) read the default on `biodeg` on fresh seeds as supported, better
than the bar's best baseline on 4 of 4 levels. Its stated limit: the untuned bar. In E197
([ticket 86](86-new-tables-confirmation.md)) the tuned bar moved three calls of twelve. This study computes the
tuned bar for E195's twelve runs and reads them against it. It trains nothing and uses no GPU.

The user's go: 2026-12-01, "ok, rode!", to my proposal of the same day (the tuned bar on `biodeg`, CPU only,
about 1 h).

- **Hypothesis:** the default decoder's fills on `biodeg` are better than the tuned bar's at every level.
- **Expectation, written before the tuned bar is computed:** wins at 20, 40 and 60nan and "neither" at 80nan, so
  "mixed". From the prior looks below: the untuned margins are 5% to 12% of the bar, E197's largest swing from
  tuning was about 3%, and E44 read `biodeg_80nan` as "neither" against the tuned bar on other seeds.

## Prior looks (what is already seen)

- **E195 read these twelve runs:** the decoder against the untuned bar (−0.0480, −0.0771, −0.1025 and −0.0506 at
  20 to 80nan, "better" on all four; the bar's best at 80nan is the mean fill) and against missForest (better at
  20 and 40nan, no difference at 60nan, worse at 80nan). Every scored imputer's means were printed.
- **E44 read `biodeg_80nan` against the tuned bar on other seeds:** "neither" (+0.0025), per ticket 84.
- **Not seen:** the tuned bar's scores on these seeds' folds. They do not exist yet.

## Design and rule (fixed before the tuned bar is computed)

- **Runs:** E195's, unchanged: `biodeg_20nan`, `_40nan`, `_60nan`, `_80nan` × seeds 1123/5813/2917, in
  `/scratch2/diogoneiss/trident-2026-11-30-biodeg-confirmation`.
- **The tuned bar:** E42's validation-only tuning of kNN, HGB and LightGBM on each run's folds, by
  `baseline_budget_run.py`, unchanged, on gorgona8's CPU with `OMP_NUM_THREADS=4`, written to
  `<state>/tuned_bar`. Its `impute/induced/baseline/tuned_bar/impute_score`. The reader asserts that its mean fill
  scores equal the run's within 1e-6: the same folds and mask.
- **ADR 0026:** `biodeg` is a confirmation table. Tuning the baselines on each fold's validation rows is the
  opponent's procedure, as in E197; nothing of TRIDENT's is tuned or chosen.
- **Per variant** (E44's, as in E197): each difference (decoder minus opponent, 15 fold pairs) by
  `report_common.verdict` with a margin of 1% of the opponent's mean. **Win:** "better" against both the bar and
  the tuned bar. **Loss:** "worse" against either. **Neither** otherwise. The calls against the untuned bar are
  E195's, already "better" on all four, so a variant's outcome here turns on the tuned bar alone.
- **Study-level call, ticket 84's counts over the four levels:** **supported** with a win on all four,
  **refuted** with a win on none, **mixed** otherwise.
- **Beside, no call:** the block reprints what E195 read (the untuned bar, the strong tier, the means).
- **What it cannot say:** `biodeg` is a table the defaults have seen (ADR 0026), so this is a confirmation on fresh
  seeds, not on a new table; MCAR only; one seed set; the decoder's scores were seen before this rule was written.
- **What follows:** no default change and no ADR. E195's Outcome is untouched; a dated pointer is added to it.
- **Read once,** with the twelve tuned-bar files done, by
  `uv run --python 3.11 python -B scripts/experiments/biodeg_tuned_report.py`, which refuses a missing file.

## Before the tuned bar (by script)

- `biodeg_tuned_report.py --selftest`: passed (the study call on five fabricated counts and the summary line).

## Outcome (read once 2026-12-01 14:28 GMT-3; written 2026-12-01 14:29 GMT-3)

**Correction of 2026-12-01 14:33 GMT-3** (wording only; the call and every number of the read stand). As first written at 14:29 GMT-3 this Outcome (a) said E44 read `biodeg_80nan` "with the defaults of its date": whether the defaults differ between the two studies was not checked. What E44's ticket ([04](04-confirmation.md)) prints for that variant is decoder 0.9712, bar 1.0000, tuned bar 0.9687, +0.0025 against the tuned bar; here they are 0.9494, 1.0000 and 0.9700. Side by side, on other seeds and untested, the tuned bar is about where it was and the decoder's score is lower. (b) left out of the run record a check made at 13:01 GMT-3, before the tuned bar was computed: the twelve runs were loaded and each has five folds, a count only.

**Supported: a win on 4 of 4 levels.** The decoder is "better" than the tuned bar at every level, every seed
agreeing, and E195's calls against the untuned bar reproduce exactly:

| variant | bar's mean | decoder − bar | tuned bar's mean | decoder − tuned bar | outcome |
|---|---|---|---|---|---|
| `biodeg_20nan` | 0.6416 | −0.0480 [−0.0687, −0.0274] | 0.6373 | −0.0438 [−0.0658, −0.0218] | win |
| `biodeg_40nan` | 0.7466 | −0.0771 [−0.0984, −0.0557] | 0.7459 | −0.0764 [−0.0971, −0.0558] | win |
| `biodeg_60nan` | 0.8586 | −0.1025 [−0.1163, −0.0887] | 0.8420 | −0.0858 [−0.0979, −0.0737] | win |
| `biodeg_80nan` | 1.0000 | −0.0506 [−0.0579, −0.0433] | 0.9700 | −0.0206 [−0.0274, −0.0137] | win |

- **The tuned bar's mean is below the untuned bar's at every level** on these folds (by 0.0043, 0.0007, 0.0166
  and 0.0300), so it was the harder opponent here, most at 80nan, where the untuned bar's best is the mean fill.
- **The expectation failed at 80nan.** I expected "neither" there and "mixed" overall; the margin shrinks from
  −0.0506 to −0.0206 and stays "better".
- **Side by side, no test:** E44 read `biodeg_80nan` as "neither" against the tuned bar (+0.0025) on other seeds
  and with the defaults of its date; here it is −0.0206. Nothing here explains the difference.
- **Beside, reprinted from E195:** against missForest the decoder is better at 20 and 40nan, no difference at
  60nan and worse at 80nan (+0.0230). The lines are E195's, digit for digit.

### What this does not say

- `biodeg` is a table the defaults have seen (ADR 0026): a confirmation on fresh seeds, not on a new table. E197,
  on tables never run, stays refuted.
- The decoder's scores were seen before this rule was written; only the tuned bar was new.
- MCAR only, one seed set; missForest is ahead at 80nan.
- No default change, no ADR. E195's Outcome is untouched; a dated pointer is added to it.

### Run record

- **The tuned bar:** twelve files by `baseline_budget_run.py` on gorgona8's CPU, four lanes with
  `OMP_NUM_THREADS=4`, from 13:04 to 14:00 GMT-3 on 2026-12-01, no failure; 447 s to 1,244 s a seed. Only the
  `DONE` lines of its logs were read (durations).
- **Before the read, no score printed (14:28 GMT-3):** the twelve files' shape (five rows, the tuned-bar column
  filled), the reader's mean-fill assert on all twelve (the offline pass is on the runs' folds and mask), and
  `block()` on E195's real frames with fabricated tuned arrays, its output discarded. A count and an exit code
  were seen.
- **The read:** 14:28:41 GMT-3, exit 0, nothing on stderr, the output opened once. It is below, whole.
- **After the read:** E195's printout was searched for its lines against the bar and the strong tier, to compare.

### The read, unedited

```
biodeg_20nan: decoder 0.5935 over 15 folds
  decoder - bar, best by run ['hgb', 'lgbm'] (0.6416): -0.0480 [-0.0687, -0.0274], by seed -0.0580, -0.0279, -0.0582 -> better
  decoder - tuned bar (0.6373): -0.0438 [-0.0658, -0.0218], by seed -0.0551, -0.0177, -0.0587 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6257): -0.0322 [-0.0561, -0.0082], by seed -0.0419, -0.0199, -0.0347 -> better
  mean impute_score: decoder 0.5935, missforest 0.6257, hgb 0.6418, lgbm 0.6425, ice 0.6486, condexp 0.6975, knn5 0.7200, knn10 0.7429, softimpute 0.7594, mean_mode 1.0000
  mean rmse_num_z: decoder 0.8842, missforest 0.9206, ice 0.9369, hgb 0.9407, lgbm 0.9414, condexp 0.9934, knn5 1.0278, knn10 1.0517, softimpute 1.0604, mean_mode 1.3289
  mean mae_num_z: missforest 0.2433, decoder 0.2459, lgbm 0.2770, hgb 0.2775, ice 0.3042, knn5 0.3079, knn10 0.3351, condexp 0.3432, softimpute 0.3717, mean_mode 0.6316
  -> win
biodeg_40nan: decoder 0.6695 over 15 folds
  decoder - bar, best by run ['hgb'] (0.7466): -0.0771 [-0.0984, -0.0557], by seed -0.0792, -0.0695, -0.0825 -> better
  decoder - tuned bar (0.7459): -0.0764 [-0.0971, -0.0558], by seed -0.0776, -0.0725, -0.0792 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.6998): -0.0303 [-0.0417, -0.0190], by seed -0.0302, -0.0259, -0.0349 -> better
  mean impute_score: decoder 0.6695, missforest 0.6998, ice 0.7442, hgb 0.7466, lgbm 0.7485, knn5 0.8165, condexp 0.8191, knn10 0.8214, softimpute 0.8835, mean_mode 1.0000
  mean rmse_num_z: decoder 0.8409, missforest 0.8757, ice 0.9173, hgb 0.9255, lgbm 0.9278, condexp 0.9966, knn5 1.0061, knn10 1.0116, softimpute 1.0716, mean_mode 1.2053
  mean mae_num_z: missforest 0.2922, decoder 0.3002, knn5 0.3689, hgb 0.3691, lgbm 0.3703, knn10 0.3812, ice 0.3888, condexp 0.4443, softimpute 0.4642, mean_mode 0.6129
  -> win
biodeg_60nan: decoder 0.7561 over 15 folds
  decoder - bar, best by run ['hgb'] (0.8586): -0.1025 [-0.1163, -0.0887], by seed -0.0989, -0.1051, -0.1036 -> better
  decoder - tuned bar (0.8420): -0.0858 [-0.0979, -0.0737], by seed -0.0821, -0.0887, -0.0866 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.7638): -0.0077 [-0.0196, +0.0043], by seed -0.0020, -0.0097, -0.0113 -> none
  mean impute_score: decoder 0.7561, missforest 0.7638, ice 0.8530, hgb 0.8586, lgbm 0.8610, condexp 0.8652, knn10 0.9300, knn5 0.9769, mean_mode 1.0000, softimpute 1.1392
  mean rmse_num_z: decoder 0.7631, missforest 0.7705, ice 0.8602, hgb 0.8661, lgbm 0.8684, condexp 0.8722, knn10 0.9386, knn5 0.9854, mean_mode 1.0089, softimpute 1.1493
  mean mae_num_z: missforest 0.3578, decoder 0.3717, ice 0.4715, condexp 0.4825, hgb 0.4834, lgbm 0.4862, knn10 0.4970, knn5 0.5280, mean_mode 0.5955, softimpute 0.6385
  -> win
biodeg_80nan: decoder 0.9494 over 15 folds
  decoder - bar, best by run ['mean_mode'] (1.0000): -0.0506 [-0.0579, -0.0433], by seed -0.0487, -0.0498, -0.0534 -> better
  decoder - tuned bar (0.9700): -0.0206 [-0.0274, -0.0137], by seed -0.0183, -0.0195, -0.0240 -> better
  decoder - strong tier (beside), best by run ['missforest'] (0.9264): +0.0230 [+0.0147, +0.0312], by seed +0.0185, +0.0320, +0.0184 -> worse
  mean impute_score: missforest 0.9264, condexp 0.9456, decoder 0.9494, ice 0.9930, mean_mode 1.0000, softimpute 1.0180, hgb 1.0182, lgbm 1.0200, knn10 1.0252, knn5 1.0760
  mean rmse_num_z: missforest 0.9630, condexp 0.9827, decoder 0.9868, ice 1.0321, mean_mode 1.0397, softimpute 1.0572, hgb 1.0578, lgbm 1.0596, knn10 1.0654, knn5 1.1179
  mean mae_num_z: missforest 0.4603, decoder 0.5189, condexp 0.5320, ice 0.5742, mean_mode 0.5837, softimpute 0.5900, knn10 0.5927, hgb 0.6157, lgbm 0.6173, knn5 0.6259
  -> win

OVER 4 VARIANTS: win 4 / neither 0 / loss 0 -> supported
```

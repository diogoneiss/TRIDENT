# Do E201's losses of the deployable hybrid to TabPFN on categorical tables repeat on fresh seeds? (E211; pre-registered 2026-12-07 21:56 GMT-3)

This ticket was written and committed before the study's first cell. The smoke units run on seed 999 under their own
tag and directory, and print no score.

- **Why:** E201 ([90](90-new-tables-hybrid.md)) read ADR 0031 decision 6's deployable hybrid (`table_tabpfn`: H and
  TabPFN v2 blended by E89's `table` rule, chosen on hidden observed validation cells) on twelve tables nothing was
  developed on. It was worse than H on none of 48 variants and worse than TabPFN on 3 (`tic-tac-toe_20nan`,
  `cmc_80nan`, `splice_20nan`), one more than its rule allowed: mixed, no call. All three losses sit on mostly
  categorical tables. This study asks whether that repeats on fresh seeds, which is what a narrower decision 6 would
  need.
- **The user's go (2026-12-07):** the answer "Híbrido nas categóricas (Recomendado)" to my question of about 21:20
  GMT-3 (asked twice; the same answer both times), after the user classed E206 to E210 complete and chose to leave
  decision 6 untouched ("Manter sem tocar na ADR").
- **Task:** T83 (new).
- **Code:** `scripts/experiments/categorical_hybrid.py`, new: E201's runner (`new_tables_hybrid.py`) unchanged, with its
  study globals replaced (experiment tag, state directory, seeds, variants, table costs) and its own rule, summary,
  check and self-test. `E211_SMOKE=1` switches to seed 999, the tag `categorical-hybrid-smoke-2026-12-07` and
  `/scratch/diogoneiss/e211-smoke`. `--selftest` passes. Two annotations widened to `tuple[int, ...]` (`SEEDS` in `new_tables_hybrid.py` and
  `deployable_hybrid.py`), no behaviour change, so the replaced seeds type-check. The unit suite passes (547, with the
  mypy strict gate).

## What this study is and is not (disclosures)

- **The tables were chosen after seeing E201:** they are the tables where it lost. Regression to the mean favours
  "does not repeat" or "not settled"; a "repeats" here is the stronger reading.
- **Confirmation tables (ADR 0026):** `tic-tac-toe`, `splice` and `cmc` are confirmation tables, never tuned on. Using
  them to decide an exclusion from decision 6 spends that role for this rule; the user accepted it with the go.
- **`kr-vs-kp`** is a development table, already read under decision 6 in E174 on three seed sets. It is beside, no
  call. `kr-vs-kp_20nan` resolves to its promoted file (`datasets/hiperparams/kr-vs-kp/kr-vs-kp_20nan.imputation.json`,
  unchanged since 2026-10-03, so E174 ran it the same way); the other 15 variants resolve to the defaults (hash
  `960d39b627d0`, E201's).
- **Never pooled with E201**, which stands as read. **No change to decision 6 follows** from this study by itself; that
  is the user's decision.
- **The rule is mine**, written here before the first cell; it is not a scaling of E174's limits (scaled to 12
  variants they round to "any loss refutes").
- **Seen before this ticket:** E201's whole outcome on these twelve variants (seeds 7311/8039/7969), and E174's on
  `kr-vs-kp`. Nothing on the new seeds.
- **Expectation, written before the first cell:** "not settled" about 45, "does not repeat" about 30, "repeats" about
  25. I expect `splice_20nan` worse again more than the other two.

## Design and rule (fixed before the first cell)

- **Variants:** `tic-tac-toe`, `splice`, `cmc` (primary, 12) and `kr-vs-kp` (beside, 4) at 20, 40, 60 and 80nan, the
  variants already in `datasets/` (MCAR): 16 variants.
- **Seeds:** 5741, 3325, 4470: the first three of `numpy.random.default_rng(202612072140).integers(1000, 10000, 12)`
  found by `git grep -w` in no tracked file outside `datasets/datasets_raw/`, in no parameter or tag with "seed" in its
  key in the live store, and in no state directory name (6225, 6503, 8438, 5834, 2656, 6887, 5521, 7836 and 4092 were
  passed over for repository hits; by script on this date). Five folds.
- **Runs:** E201's unit unchanged: `deployable_hybrid.train` (arm H, `--decode_checkpoint loss --decode_calibration
  none`, MLflow tag `experiment = categorical-hybrid-2026-12-07`), then offline `hybrid_selection_rules.cells` (TabPFN v2
  refit per training fold) and `missforest_hybrid.add_missforest`: 48 units.
- **Readout and verdicts:** E201's: induced `impute_score`, lower better; each pair over 15 fold pairs by
  `report_common.verdict`, margin 1% of the opponent's mean.
- **Primary, on the 12 confirmation variants:** count the variants where `table_tabpfn` is worse than TabPFN and where
  it is worse than H.
  - **repeats:** worse than TabPFN on 2 or more of 12;
  - **does not repeat:** worse than TabPFN on none and worse than H on none;
  - **not settled:** otherwise.
- **What each call would mean, written now:**
  - **repeats:** the hybrid's losses to TabPFN on these mostly categorical tables are not one seed set's accident;
    narrowing decision 6 away from such tables has a basis. Any 2 of 12 count, not E201's same three.
  - **does not repeat:** E201's losses are not confirmed on fresh seeds. This reads "not confirmed", not "the hybrid
    is safe on categorical tables": a per-variant "no verdict" counts toward it, and no margin is claimed.
  - **not settled:** no call; the per-table counts are the result.
- **Beside, no call:** E201's three variants, each with its verdict against TabPFN on the new seeds; `kr-vs-kp`'s four
  with both primary pairs; E201's secondary pairs (`table_missforest − H`, `crossfit − table_tabpfn`, `H − tabpfn`);
  H, TabPFN and `table_tabpfn` each against the untuned bar as the runs score it; counts per table and at 80nan.
- **What it cannot say:** four tables, MCAR only, one seed set, the untuned bar only; TabPFN v2 as pinned.
- **Read once,** with 48 units done, by `uv run --python 3.11 python -B scripts/experiments/categorical_hybrid.py
  --tally` on medusa1, which refuses a partial set. Before it, no score printed: the shape of every unit's files and
  `grep -c` on the logs (an H log has its score on the `CELL_DONE` line; a failed offline assert prints one).
- **A crashed unit** is fixed and rerun from the start, with a dated note. A table the offline step cannot run is
  dropped with a dated note; the rule's counts stay as written on the variants left.

## Machine and cost (fixed before the first cell)

- **medusa1 only** (ADR 0035 by construction), state `/scratch/diogoneiss/trident-2026-12-07-categorical-hybrid`. All
  three seeds over both cards: 5 training queues a card (10 trainings logging at once, below the pool exhaustion E201
  hit at about forty), 2 offline lanes a card, 4 BLAS/OpenMP threads per offline lane and 2 per queue, as E201. Runs log
  through the leader (`MLFLOW_TRACKING_URI`, a login shell); an offline unit starts 15 minutes after its run is logged
  done, as E201's lane script does.
- **Before the first cell:** medusa1's checkout pulled to this commit; the 16 variant files compared by sha256 with
  gorgona8; `--check` and `--selftest` there.
- **Smoke first:** `splice_20nan` and `kr-vs-kp_20nan` at seed 999, one per card, then their offline cells. It checks
  that the replaced globals reach every step: the run carries the smoke tag, and nothing new appears in E201's state
  directory. Clocks only.
- **Cost:** the user approved "about 3 h" from E208's pace, a different pipeline. Re-based on E201's medusa1 lines
  (`splice` H cells about 35 min and refits 20 to 27 min with six queues a card; `cmc` and `tic-tac-toe` H cells 20 to
  45 min), 48 units on 10 queues come to about 3 to 4.5 h; `kr-vs-kp` is unmeasured. The smoke settles it; if it
  projects above 5 h, I go back to the user before the full launch.
- **Fallback, on scheduling grounds only, with a dated note:** a unit not started may move between cards; if a card
  drops, its unfinished units rerun from the start on the other. No score is read to decide any of this.


## Note (2026-12-07 22:53 GMT-3): smoke passed, full study launched

- **Before the first cell:** medusa1's checkout pulled to 0f1e46e; the 16 variants' files, column-type files and the
  three tables' split files compared by sha256 with gorgona8, identical (`tic-tac-toe_split.json` is absent on medusa1
  and unused: with `cv_folds=5` the folds are built, not read, as in E201); `--selftest` passed there and `--check`
  printed `960d39b627d0` for the 12 confirmation variants.
- **Smoke (seed 999, clocks only, no score printed):** H cells alone on a card: `kr-vs-kp_20nan` 11 min, `splice_20nan`
  21 min; offline cells 5.5 and 13 min (missForest equal to the run's on 5 folds); no traceback; `CELL_DONE` once in
  each H log. The leader's store holds 4 FINISHED runs under the smoke tag (two runs and their mirrors); E201's state
  directory holds 8105 files before and after. Projection: 48 H cells on 10 queues, about 3 h with the offline tail,
  under the 5 h that would have sent it back to the user.
- **Launched 22:53 GMT-3** by `launch.sh` in the state directory: 10 training queues (odd on GPU 0, even on GPU 1),
  2 threads each, and 4 offline lanes (2 a card), 4 threads each; the lane script is E201's with the state directory
  and runner changed. Card memory 8.7 and 8.3 GB with ten cells; load 19.


## Note (2026-12-08 01:04 GMT-3): all 48 units done; checks before the read (no score)

- Training 22:48:59 to the last offline unit at 01:00:55 GMT-3 (2 h 12 min); 10/10 queues and 4/4 lanes complete,
  no `FAILED` line, nothing set aside, no traceback in any log.
- 48 H logs, each with `CELL_DONE` exactly once (counted, not printed); 48 offline logs ending `DONE` (missForest equal
  to the run's); every unit has exactly one finished run and `cells-mf/.../selection_fold_5.csv`.
- The leader's store: 48 parent runs (`is_mirror = false`) under `categorical-hybrid-2026-12-07`, 96 with mirrors, all
  FINISHED. E201's state directory still 8105 files. medusa1's checkout at 0f1e46e; no code change since.


## Outcome (2026-12-08 01:09 GMT-3): repeats (4 of 12 worse than TabPFN, none worse than H)

Read once on medusa1 at 01:07 GMT-3 (the printout's file time), `--tally` exit 0, nothing on stderr.

- **The call, by the registered rule: repeats.** On the 12 confirmation variants `table_tabpfn` is worse than TabPFN on
  4 (`tic-tac-toe_60nan` +0.0270, `tic-tac-toe_80nan` +0.0180, `splice_20nan` +0.0095, `cmc_60nan` +0.0120) and worse
  than H on none. "Worse" is the project's rule: the fold-pair interval above zero with every seed agreeing, no margin.
  Only `tic-tac-toe_60nan`'s lower end (+0.0111) lies beyond 1% of TabPFN's mean (0.0093); the other three are small
  losses (lower ends +0.0042, +0.0031, +0.0017).
- **Which variants:** of E201's three, only `splice_20nan` is worse again; `tic-tac-toe_20nan` and `cmc_80nan` read no
  verdict. Three of the four are other variants; the rule counts any 2 of 12, as registered.
- **No single table removes the call:** worse by table `tic-tac-toe` 2, `splice` 1, `cmc` 1; without any one table, 2
  or 3 remain. `tic-tac-toe` alone reaches 2.
- **The hybrid's position on the 12, as printed (no "why"):** against TabPFN better 0, equivalent 3, no verdict 5, worse
  4; against H better 9, worse 0; H against TabPFN worse on 9. The hybrid improves on H wherever they differ and passes
  TabPFN nowhere on these tables. Exact zeros (`splice_40nan`, and `kr-vs-kp_80nan` beside) are folds where the rule
  took TabPFN whole.
- **Beside, no call:** `kr-vs-kp`, the most categorical table here and a development table, has `table_tabpfn` worse
  than TabPFN on none (2 equivalent, 2 no verdict), so this design does not separate "categorical" from "never developed
  on"; the claim is about these three tables. The bar and missForest lines are in the printout as printed, without win
  or loss words (on `splice` at 20–40nan missForest's fill has the lowest score).
- **Against my expectation:** I wrote "repeats" as the least likely call (about 25).
- Never pooled with E201. No default change; **ADR 0031 decision 6 untouched**: whether this narrows it is the user's
  decision. Complete or partial is the user's call; the study ran as registered with no incident.

```
- `tic-tac-toe_20nan` (confirmation): H 0.7070, tabpfn 0.7148, table_tabpfn 0.7086, missforest 0.9749, table_missforest 0.7070, crossfit 0.7151, bar 0.8318; bar's best by run ['hgb']; cross-fit picked missForest on 5 of 15 folds
  - table_tabpfn − H +0.0016 [-0.0142, +0.0175], by seed +0.0160, -0.0273, +0.0162 -> none
  - table_tabpfn − tabpfn -0.0061 [-0.0200, +0.0078], by seed -0.0058, -0.0173, +0.0048 -> none
  - table_missforest − H +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - crossfit − table_tabpfn +0.0065 [-0.0063, +0.0192], by seed +0.0000, +0.0273, -0.0079 -> none
  - H − tabpfn -0.0077 [-0.0287, +0.0132], by seed -0.0218, +0.0100, -0.0115 -> none
  - H − bar -0.1248 [-0.1452, -0.1044], by seed -0.1299, -0.1037, -0.1408 -> better
  - tabpfn − bar -0.1170 [-0.1436, -0.0905], by seed -0.1081, -0.1137, -0.1293 -> better
  - table_tabpfn − bar -0.1232 [-0.1442, -0.1022], by seed -0.1139, -0.1310, -0.1246 -> better
- `tic-tac-toe_40nan` (confirmation): H 0.8741, tabpfn 0.8635, table_tabpfn 0.8705, missforest 1.0013, table_missforest 0.8741, crossfit 0.8711, bar 0.9523; bar's best by run ['lgbm']; cross-fit picked missForest on 3 of 15 folds
  - table_tabpfn − H -0.0036 [-0.0119, +0.0047], by seed -0.0142, -0.0020, +0.0054 -> none
  - table_tabpfn − tabpfn +0.0069 [-0.0039, +0.0178], by seed -0.0094, +0.0221, +0.0081 -> none
  - table_missforest − H +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - crossfit − table_tabpfn +0.0007 [-0.0007, +0.0020], by seed +0.0000, +0.0020, +0.0000 -> equivalent
  - H − tabpfn +0.0105 [-0.0025, +0.0236], by seed +0.0048, +0.0240, +0.0028 -> none
  - H − bar -0.0783 [-0.1007, -0.0558], by seed -0.0603, -0.0791, -0.0955 -> better
  - tabpfn − bar -0.0888 [-0.1080, -0.0696], by seed -0.0651, -0.1031, -0.0982 -> better
  - table_tabpfn − bar -0.0819 [-0.1009, -0.0629], by seed -0.0745, -0.0810, -0.0901 -> better
- `tic-tac-toe_60nan` (confirmation): H 0.9857, tabpfn 0.9297, table_tabpfn 0.9567, missforest 1.0173, table_missforest 0.9884, crossfit 0.9634, bar 0.9989; bar's best by run ['lgbm', 'mean_mode']; cross-fit picked missForest on 6 of 15 folds
  - table_tabpfn − H -0.0289 [-0.0503, -0.0076], by seed -0.0375, -0.0215, -0.0278 -> better
  - table_tabpfn − tabpfn +0.0270 [+0.0111, +0.0429], by seed +0.0221, +0.0459, +0.0132 -> worse
  - table_missforest − H +0.0027 [-0.0031, +0.0086], by seed +0.0000, +0.0000, +0.0082 -> equivalent
  - crossfit − table_tabpfn +0.0067 [-0.0044, +0.0178], by seed +0.0200, +0.0000, +0.0000 -> none
  - H − tabpfn +0.0560 [+0.0420, +0.0700], by seed +0.0596, +0.0674, +0.0409 -> worse
  - H − bar -0.0132 [-0.0335, +0.0071], by seed -0.0152, -0.0063, -0.0182 -> none
  - tabpfn − bar -0.0692 [-0.0868, -0.0516], by seed -0.0748, -0.0736, -0.0591 -> better
  - table_tabpfn − bar -0.0422 [-0.0640, -0.0203], by seed -0.0527, -0.0278, -0.0460 -> better
- `tic-tac-toe_80nan` (confirmation): H 1.0377, tabpfn 0.9909, table_tabpfn 1.0089, missforest 1.0397, table_missforest 1.0318, crossfit 1.0167, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 5 of 15 folds
  - table_tabpfn − H -0.0289 [-0.0447, -0.0131], by seed -0.0234, -0.0399, -0.0233 -> better
  - table_tabpfn − tabpfn +0.0180 [+0.0042, +0.0317], by seed +0.0292, +0.0081, +0.0166 -> worse
  - table_missforest − H -0.0060 [-0.0116, -0.0003], by seed -0.0008, -0.0117, -0.0054 -> better
  - crossfit − table_tabpfn +0.0079 [-0.0016, +0.0173], by seed +0.0000, +0.0096, +0.0140 -> none
  - H − tabpfn +0.0468 [+0.0369, +0.0568], by seed +0.0526, +0.0480, +0.0399 -> worse
  - H − bar +0.0377 [+0.0246, +0.0509], by seed +0.0499, +0.0380, +0.0253 -> worse
  - tabpfn − bar -0.0091 [-0.0188, +0.0006], by seed -0.0028, -0.0100, -0.0145 -> none
  - table_tabpfn − bar +0.0089 [-0.0108, +0.0286], by seed +0.0265, -0.0019, +0.0020 -> none
- `splice_20nan` (confirmation): H 0.8819, tabpfn 0.8620, table_tabpfn 0.8715, missforest 0.8416, table_missforest 0.8416, crossfit 0.8416, bar 0.8522; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 15 of 15 folds
  - table_tabpfn − H -0.0104 [-0.0174, -0.0034], by seed -0.0162, -0.0109, -0.0041 -> better
  - table_tabpfn − tabpfn +0.0095 [+0.0031, +0.0159], by seed +0.0096, +0.0071, +0.0119 -> worse
  - table_missforest − H -0.0403 [-0.0461, -0.0346], by seed -0.0482, -0.0370, -0.0358 -> better
  - crossfit − table_tabpfn -0.0299 [-0.0362, -0.0237], by seed -0.0320, -0.0262, -0.0317 -> better
  - H − tabpfn +0.0199 [+0.0149, +0.0249], by seed +0.0257, +0.0179, +0.0160 -> worse
  - H − bar +0.0297 [+0.0245, +0.0348], by seed +0.0373, +0.0307, +0.0210 -> worse
  - tabpfn − bar +0.0098 [+0.0059, +0.0137], by seed +0.0116, +0.0127, +0.0051 -> worse
  - table_tabpfn − bar +0.0193 [+0.0133, +0.0253], by seed +0.0212, +0.0198, +0.0169 -> worse
- `splice_40nan` (confirmation): H 0.9457, tabpfn 0.9219, table_tabpfn 0.9219, missforest 0.8969, table_missforest 0.8969, crossfit 0.8969, bar 0.9198; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 15 of 15 folds
  - table_tabpfn − H -0.0239 [-0.0297, -0.0180], by seed -0.0251, -0.0208, -0.0256 -> better
  - table_tabpfn − tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - table_missforest − H -0.0488 [-0.0569, -0.0408], by seed -0.0427, -0.0506, -0.0531 -> better
  - crossfit − table_tabpfn -0.0250 [-0.0318, -0.0181], by seed -0.0176, -0.0298, -0.0275 -> better
  - H − tabpfn +0.0239 [+0.0180, +0.0297], by seed +0.0251, +0.0208, +0.0256 -> worse
  - H − bar +0.0259 [+0.0195, +0.0323], by seed +0.0253, +0.0250, +0.0275 -> worse
  - tabpfn − bar +0.0021 [-0.0013, +0.0054], by seed +0.0002, +0.0042, +0.0018 -> equivalent
  - table_tabpfn − bar +0.0021 [-0.0013, +0.0054], by seed +0.0002, +0.0042, +0.0018 -> equivalent
- `splice_60nan` (confirmation): H 0.9958, tabpfn 0.9713, table_tabpfn 0.9715, missforest 0.9781, table_missforest 0.9773, crossfit 0.9738, bar 0.9692; bar's best by run ['lgbm']; cross-fit picked missForest on 5 of 15 folds
  - table_tabpfn − H -0.0243 [-0.0327, -0.0160], by seed -0.0218, -0.0193, -0.0318 -> better
  - table_tabpfn − tabpfn +0.0002 [-0.0002, +0.0006], by seed +0.0006, +0.0000, +0.0000 -> equivalent
  - table_missforest − H -0.0185 [-0.0265, -0.0105], by seed -0.0129, -0.0143, -0.0284 -> better
  - crossfit − table_tabpfn +0.0023 [-0.0005, +0.0050], by seed +0.0042, +0.0004, +0.0022 -> equivalent
  - H − tabpfn +0.0245 [+0.0163, +0.0327], by seed +0.0224, +0.0193, +0.0318 -> worse
  - H − bar +0.0267 [+0.0185, +0.0348], by seed +0.0248, +0.0220, +0.0332 -> worse
  - tabpfn − bar +0.0022 [-0.0015, +0.0059], by seed +0.0024, +0.0027, +0.0014 -> equivalent
  - table_tabpfn − bar +0.0023 [-0.0015, +0.0062], by seed +0.0030, +0.0027, +0.0014 -> equivalent
- `splice_80nan` (confirmation): H 1.0148, tabpfn 0.9971, table_tabpfn 0.9984, missforest 1.0065, table_missforest 1.0087, crossfit 0.9995, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 3 of 15 folds
  - table_tabpfn − H -0.0164 [-0.0213, -0.0115], by seed -0.0215, -0.0112, -0.0164 -> better
  - table_tabpfn − tabpfn +0.0013 [-0.0008, +0.0034], by seed +0.0000, +0.0038, +0.0000 -> equivalent
  - table_missforest − H -0.0061 [-0.0105, -0.0017], by seed -0.0088, -0.0058, -0.0037 -> better
  - crossfit − table_tabpfn +0.0010 [-0.0007, +0.0028], by seed +0.0025, +0.0007, +0.0000 -> equivalent
  - H − tabpfn +0.0176 [+0.0138, +0.0215], by seed +0.0215, +0.0150, +0.0164 -> worse
  - H − bar +0.0148 [+0.0110, +0.0186], by seed +0.0183, +0.0124, +0.0136 -> worse
  - tabpfn − bar -0.0029 [-0.0039, -0.0018], by seed -0.0032, -0.0026, -0.0028 -> better
  - table_tabpfn − bar -0.0016 [-0.0043, +0.0011], by seed -0.0032, +0.0012, -0.0028 -> equivalent
- `cmc_20nan` (confirmation): H 0.8936, tabpfn 0.8904, table_tabpfn 0.8834, missforest 0.9687, table_missforest 0.8973, crossfit 0.8839, bar 0.9567; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 7 of 15 folds
  - table_tabpfn − H -0.0102 [-0.0270, +0.0066], by seed -0.0279, +0.0034, -0.0061 -> none
  - table_tabpfn − tabpfn -0.0070 [-0.0167, +0.0028], by seed -0.0101, -0.0040, -0.0068 -> none
  - table_missforest − H +0.0036 [-0.0079, +0.0151], by seed -0.0012, -0.0020, +0.0140 -> none
  - crossfit − table_tabpfn +0.0005 [-0.0093, +0.0103], by seed +0.0088, +0.0009, -0.0083 -> none
  - H − tabpfn +0.0032 [-0.0157, +0.0222], by seed +0.0178, -0.0075, -0.0006 -> none
  - H − bar -0.0631 [-0.0905, -0.0357], by seed -0.0367, -0.0897, -0.0629 -> better
  - tabpfn − bar -0.0663 [-0.0937, -0.0390], by seed -0.0545, -0.0822, -0.0622 -> better
  - table_tabpfn − bar -0.0733 [-0.0996, -0.0470], by seed -0.0646, -0.0863, -0.0690 -> better
- `cmc_40nan` (confirmation): H 0.9317, tabpfn 0.8971, table_tabpfn 0.9051, missforest 1.0240, table_missforest 0.9283, crossfit 0.9137, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 8 of 15 folds
  - table_tabpfn − H -0.0266 [-0.0402, -0.0130], by seed -0.0196, -0.0194, -0.0408 -> better
  - table_tabpfn − tabpfn +0.0079 [-0.0002, +0.0161], by seed +0.0092, +0.0081, +0.0065 -> none
  - table_missforest − H -0.0033 [-0.0057, -0.0010], by seed -0.0032, -0.0054, -0.0014 -> better
  - crossfit − table_tabpfn +0.0086 [-0.0035, +0.0207], by seed +0.0046, -0.0012, +0.0224 -> none
  - H − tabpfn +0.0346 [+0.0228, +0.0463], by seed +0.0287, +0.0276, +0.0474 -> worse
  - H − bar -0.0683 [-0.0823, -0.0543], by seed -0.0728, -0.0726, -0.0596 -> better
  - tabpfn − bar -0.1029 [-0.1119, -0.0938], by seed -0.1015, -0.1001, -0.1070 -> better
  - table_tabpfn − bar -0.0949 [-0.1070, -0.0829], by seed -0.0923, -0.0920, -0.1004 -> better
- `cmc_60nan` (confirmation): H 0.9893, tabpfn 0.9380, table_tabpfn 0.9500, missforest 1.0574, table_missforest 0.9864, crossfit 0.9508, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 3 of 15 folds
  - table_tabpfn − H -0.0393 [-0.0607, -0.0179], by seed -0.0172, -0.0269, -0.0739 -> better
  - table_tabpfn − tabpfn +0.0120 [+0.0017, +0.0223], by seed +0.0265, +0.0086, +0.0009 -> worse
  - table_missforest − H -0.0029 [-0.0046, -0.0011], by seed -0.0013, -0.0025, -0.0048 -> better
  - crossfit − table_tabpfn +0.0009 [-0.0002, +0.0019], by seed +0.0018, +0.0008, +0.0000 -> equivalent
  - H − tabpfn +0.0513 [+0.0328, +0.0698], by seed +0.0437, +0.0355, +0.0748 -> worse
  - H − bar -0.0107 [-0.0276, +0.0061], by seed -0.0123, -0.0266, +0.0067 -> none
  - tabpfn − bar -0.0620 [-0.0699, -0.0542], by seed -0.0559, -0.0621, -0.0681 -> better
  - table_tabpfn − bar -0.0500 [-0.0645, -0.0356], by seed -0.0294, -0.0535, -0.0672 -> better
- `cmc_80nan` (confirmation): H 1.0561, tabpfn 0.9930, table_tabpfn 1.0097, missforest 1.0774, table_missforest 1.0450, crossfit 1.0128, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 3 of 15 folds
  - table_tabpfn − H -0.0464 [-0.0715, -0.0212], by seed -0.0656, -0.0444, -0.0291 -> better
  - table_tabpfn − tabpfn +0.0167 [-0.0059, +0.0393], by seed +0.0033, +0.0041, +0.0426 -> none
  - table_missforest − H -0.0111 [-0.0318, +0.0095], by seed -0.0271, +0.0025, -0.0088 -> none
  - crossfit − table_tabpfn +0.0031 [-0.0031, +0.0093], by seed +0.0000, +0.0086, +0.0006 -> equivalent
  - H − tabpfn +0.0631 [+0.0352, +0.0909], by seed +0.0690, +0.0485, +0.0717 -> worse
  - H − bar +0.0561 [+0.0262, +0.0860], by seed +0.0643, +0.0393, +0.0646 -> worse
  - tabpfn − bar -0.0070 [-0.0147, +0.0007], by seed -0.0047, -0.0092, -0.0071 -> none
  - table_tabpfn − bar +0.0097 [-0.0150, +0.0343], by seed -0.0013, -0.0051, +0.0355 -> none
- `kr-vs-kp_20nan` (development): H 0.5916, tabpfn 0.5862, table_tabpfn 0.5865, missforest 0.6638, table_missforest 0.5916, crossfit 0.5860, bar 0.6104; bar's best by run ['lgbm']; cross-fit picked missForest on 4 of 15 folds
  - table_tabpfn − H -0.0051 [-0.0105, +0.0003], by seed -0.0046, -0.0057, -0.0050 -> none
  - table_tabpfn − tabpfn +0.0003 [-0.0044, +0.0051], by seed +0.0001, +0.0036, -0.0027 -> equivalent
  - table_missforest − H +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - crossfit − table_tabpfn -0.0005 [-0.0016, +0.0006], by seed +0.0000, -0.0016, +0.0000 -> equivalent
  - H − tabpfn +0.0054 [-0.0017, +0.0125], by seed +0.0047, +0.0093, +0.0023 -> none
  - H − bar -0.0187 [-0.0292, -0.0083], by seed -0.0121, -0.0162, -0.0278 -> better
  - tabpfn − bar -0.0242 [-0.0322, -0.0161], by seed -0.0169, -0.0255, -0.0301 -> better
  - table_tabpfn − bar -0.0238 [-0.0313, -0.0164], by seed -0.0167, -0.0220, -0.0328 -> better
- `kr-vs-kp_40nan` (development): H 0.7293, tabpfn 0.7136, table_tabpfn 0.7197, missforest 0.8093, table_missforest 0.7293, crossfit 0.7204, bar 0.7630; bar's best by run ['lgbm']; cross-fit picked missForest on 3 of 15 folds
  - table_tabpfn − H -0.0096 [-0.0203, +0.0010], by seed -0.0040, -0.0184, -0.0065 -> none
  - table_tabpfn − tabpfn +0.0061 [-0.0015, +0.0136], by seed +0.0025, +0.0098, +0.0059 -> none
  - table_missforest − H +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - crossfit − table_tabpfn +0.0008 [-0.0009, +0.0024], by seed +0.0023, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0157 [+0.0042, +0.0272], by seed +0.0066, +0.0282, +0.0123 -> worse
  - H − bar -0.0337 [-0.0443, -0.0231], by seed -0.0431, -0.0261, -0.0319 -> better
  - tabpfn − bar -0.0494 [-0.0569, -0.0419], by seed -0.0497, -0.0543, -0.0443 -> better
  - table_tabpfn − bar -0.0433 [-0.0541, -0.0326], by seed -0.0471, -0.0445, -0.0384 -> better
- `kr-vs-kp_60nan` (development): H 0.8775, tabpfn 0.8265, table_tabpfn 0.8303, missforest 0.9388, table_missforest 0.8821, crossfit 0.8303, bar 0.9033; bar's best by run ['hgb', 'lgbm']; cross-fit picked missForest on 1 of 15 folds
  - table_tabpfn − H -0.0472 [-0.0560, -0.0383], by seed -0.0535, -0.0538, -0.0342 -> better
  - table_tabpfn − tabpfn +0.0039 [-0.0044, +0.0121], by seed +0.0000, +0.0000, +0.0116 -> none
  - table_missforest − H +0.0046 [-0.0052, +0.0144], by seed +0.0000, +0.0138, +0.0000 -> none
  - crossfit − table_tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - H − tabpfn +0.0510 [+0.0458, +0.0563], by seed +0.0535, +0.0538, +0.0458 -> worse
  - H − bar -0.0258 [-0.0340, -0.0177], by seed -0.0271, -0.0175, -0.0330 -> better
  - tabpfn − bar -0.0769 [-0.0827, -0.0710], by seed -0.0805, -0.0713, -0.0788 -> better
  - table_tabpfn − bar -0.0730 [-0.0831, -0.0629], by seed -0.0805, -0.0713, -0.0672 -> better
- `kr-vs-kp_80nan` (development): H 1.0151, tabpfn 0.9436, table_tabpfn 0.9436, missforest 1.0119, table_missforest 1.0039, crossfit 0.9450, bar 1.0000; bar's best by run ['mean_mode']; cross-fit picked missForest on 1 of 15 folds
  - table_tabpfn − H -0.0715 [-0.0938, -0.0491], by seed -0.0581, -0.1009, -0.0554 -> better
  - table_tabpfn − tabpfn +0.0000 [+0.0000, +0.0000], by seed +0.0000, +0.0000, +0.0000 -> equivalent
  - table_missforest − H -0.0111 [-0.0290, +0.0067], by seed +0.0004, -0.0338, +0.0000 -> none
  - crossfit − table_tabpfn +0.0014 [-0.0016, +0.0043], by seed +0.0000, +0.0041, +0.0000 -> equivalent
  - H − tabpfn +0.0715 [+0.0491, +0.0938], by seed +0.0581, +0.1009, +0.0554 -> worse
  - H − bar +0.0151 [-0.0076, +0.0377], by seed +0.0005, +0.0449, -0.0002 -> none
  - tabpfn − bar -0.0564 [-0.0599, -0.0529], by seed -0.0577, -0.0559, -0.0555 -> better
  - table_tabpfn − bar -0.0564 [-0.0599, -0.0529], by seed -0.0577, -0.0559, -0.0555 -> better

E211 PRIMARY `table_tabpfn` on the 12 confirmation variants: worse than TabPFN on ['tic-tac-toe_60nan', 'tic-tac-toe_80nan', 'splice_20nan', 'cmc_60nan'], worse than H on none -> repeats
  (repeats: 2 or more worse than TabPFN; does not repeat: none worse than TabPFN and none worse than H; not settled otherwise; fold-pair t, seed agreement; margin 1% of the opponent's mean)
  E201's three losses, again worse than TabPFN: tic-tac-toe_20nan none, cmc_80nan none, splice_20nan worse

PRIMARY's pairs (better / equivalent / none / worse for the first of each pair):
  table_tabpfn − H:
    confirmation (12): better 9 / equivalent 0 / none 3 / worse 0
    kr-vs-kp (development, beside) (4): better 2 / equivalent 0 / none 2 / worse 0
    tic-tac-toe (4): better 2 / equivalent 0 / none 2 / worse 0
    splice (4): better 4 / equivalent 0 / none 0 / worse 0
    cmc (4): better 3 / equivalent 0 / none 1 / worse 0
    80nan (4): better 4 / equivalent 0 / none 0 / worse 0
  table_tabpfn − tabpfn:
    confirmation (12): better 0 / equivalent 3 / none 5 / worse 4
    kr-vs-kp (development, beside) (4): better 0 / equivalent 2 / none 2 / worse 0
    tic-tac-toe (4): better 0 / equivalent 0 / none 2 / worse 2
    splice (4): better 0 / equivalent 3 / none 0 / worse 1
    cmc (4): better 0 / equivalent 0 / none 3 / worse 1
    80nan (4): better 0 / equivalent 2 / none 1 / worse 1

SECONDARY, no call (better / equivalent / none / worse for the first of each pair):
  table_missforest − H:
    confirmation (12): better 7 / equivalent 3 / none 2 / worse 0
    kr-vs-kp (development, beside) (4): better 0 / equivalent 2 / none 2 / worse 0
    tic-tac-toe (4): better 1 / equivalent 3 / none 0 / worse 0
    splice (4): better 4 / equivalent 0 / none 0 / worse 0
    cmc (4): better 2 / equivalent 0 / none 2 / worse 0
    80nan (4): better 2 / equivalent 0 / none 2 / worse 0
  crossfit − table_tabpfn:
    confirmation (12): better 2 / equivalent 5 / none 5 / worse 0
    kr-vs-kp (development, beside) (4): better 0 / equivalent 4 / none 0 / worse 0
    tic-tac-toe (4): better 0 / equivalent 1 / none 3 / worse 0
    splice (4): better 2 / equivalent 2 / none 0 / worse 0
    cmc (4): better 0 / equivalent 2 / none 2 / worse 0
    80nan (4): better 0 / equivalent 3 / none 1 / worse 0
  H − tabpfn:
    confirmation (12): better 0 / equivalent 0 / none 3 / worse 9
    kr-vs-kp (development, beside) (4): better 0 / equivalent 0 / none 1 / worse 3
    tic-tac-toe (4): better 0 / equivalent 0 / none 2 / worse 2
    splice (4): better 0 / equivalent 0 / none 0 / worse 4
    cmc (4): better 0 / equivalent 0 / none 1 / worse 3
    80nan (4): better 0 / equivalent 0 / none 0 / worse 4

BESIDE, the untuned bar as the runs score it, no call (better / equivalent / none / worse for the first of each pair):
  H − bar:
    confirmation (12): better 4 / equivalent 0 / none 2 / worse 6
    kr-vs-kp (development, beside) (4): better 3 / equivalent 0 / none 1 / worse 0
    tic-tac-toe (4): better 2 / equivalent 0 / none 1 / worse 1
    splice (4): better 0 / equivalent 0 / none 0 / worse 4
    cmc (4): better 2 / equivalent 0 / none 1 / worse 1
    80nan (4): better 0 / equivalent 0 / none 1 / worse 3
  tabpfn − bar:
    confirmation (12): better 7 / equivalent 2 / none 2 / worse 1
    kr-vs-kp (development, beside) (4): better 4 / equivalent 0 / none 0 / worse 0
    tic-tac-toe (4): better 3 / equivalent 0 / none 1 / worse 0
    splice (4): better 1 / equivalent 2 / none 0 / worse 1
    cmc (4): better 3 / equivalent 0 / none 1 / worse 0
    80nan (4): better 2 / equivalent 0 / none 2 / worse 0
  table_tabpfn − bar:
    confirmation (12): better 6 / equivalent 3 / none 2 / worse 1
    kr-vs-kp (development, beside) (4): better 4 / equivalent 0 / none 0 / worse 0
    tic-tac-toe (4): better 3 / equivalent 0 / none 1 / worse 0
    splice (4): better 0 / equivalent 3 / none 0 / worse 1
    cmc (4): better 3 / equivalent 0 / none 1 / worse 0
    80nan (4): better 1 / equivalent 1 / none 2 / worse 0
```


## Correction (2026-12-08 01:11 GMT-3) to the Outcome of 01:09 and its log, Index and TASKS lines (commit message left as pushed)

1. **"`kr-vs-kp`, the most categorical table here" was unchecked and is wrong.** By script, categorical columns over
   features: `tic-tac-toe` 9 of 9, `splice` 60 of 60, `kr-vs-kp` 36 of 36, `cmc` 7 of 9. Three of the four tables are
   wholly categorical; what separates `kr-vs-kp` is that it is the development table (and that E174 read it before).
   The design does not separate "categorical" from "never developed on", as the Outcome says.
2. **"Improves on H wherever they differ" claims more than printed.** As printed: better than H on 9, no verdict on 3
   (`tic-tac-toe_20nan` mean +0.0016), worse on none. The log's "improves on H" reads the same way.
3. **"Exact zeros are folds where the rule took TabPFN whole" was not checked from the selection files.** As printed:
   `table_tabpfn − tabpfn` is zero on every fold for `splice_40nan` and `kr-vs-kp_80nan`.
4. Added, as printed: `cmc_60nan` is the thinnest of the four (seed means +0.0265, +0.0086, +0.0009; lower end +0.0017);
   without it 3 of 12 remain and the call holds.

## Decision (2026-12-08 08:45 GMT-3)

The user classes E211 complete ("Completo"). ADR 0031 decision 6 stays silent on it ("Manter calada"): asked after the
read, with the option of a dated limits line citing E201 and E211; decision 6's scope never included these three tables.

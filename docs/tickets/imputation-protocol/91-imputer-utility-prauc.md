# Does E147's downstream picture of TRIDENT's fill against the strong imputers change under PR AUC? (E203; pre-registered 2026-12-04 20:34 GMT-3)

This ticket was written and committed before the study's first unit. The three smoke units below wrote to a scratch
directory and printed no PR AUC.

- **Why:** E147 ([53](53-imputer-utility.md)) scored every imputer's fill by the macro-F1 of a classifier fitted on
  complete rows and scored on the test fold as the imputer filled it. On that measure TRIDENT's default fill (arm A)
  trailed the best strong imputer under all three mechanisms. Macro-F1 is thresholded. PR AUC reads how the
  classifier ranks the rows. The question is whether the comparison of TRIDENT's fill with the strong imputers reads
  the same under it.
- **The user's go:** "Queria estudar colocar pr auc além de f1 pros testes de classificação com imputação, comparando
  com os baselines com ela invés de macro f1" (2026-12-02). Then, on 2026-12-04, "pode ser so o cpu" to my
  proposal of E147's design without TabPFN, CPU only. This is part B; part A is E202
  ([classification-step-zero/17](../classification-step-zero/17-prauc.md)).
- **Code:** `imputer_utility.run` also records each learner's PR AUC beside its macro-F1 (`prauc_complete_<learner>`,
  `prauc_own_<learner>`; nothing else changes, and E147's F1 values are reproduced exactly on the smoke units);
  `scripts/experiments/imputer_prauc.py` (`--units`, `--check`, `--tally`, `--selftest`).

## Design (fixed before the first unit)

- **Variants, seeds, folds:** E147's: 12 MCAR (`kr-vs-kp`, `spambase`, `credit-g` at 40/60/80nan; `vehicle`, `biodeg`,
  `kc2` at 60nan), 6 MAR (`marf_60nan` on the six tables), 4 MNAR (`probit_60nan` on the four numerical ones); seeds
  42/7/13; five folds. TRIDENT's fills are E145's and E147's fold ledgers, read unchanged.
- **Imputers:** TRIDENT, E145's arm A (the checkpoint by `impute_score`, `--decode_calibration none`) and arm B
  (by `dist_score`, beside); the mean/mode fill; the strong tier without TabPFN: missForest, condexp, SoftImpute, ICE,
  refitted on each fold's training rows exactly as E147 did. **TabPFN is left out**, because it needs the GPU (the
  user's "só o cpu"). knn, hgb and lgbm are not rerun.
- **Learners:** E146's logistic regression and MLP, fitted on the truth-filled rows outside the test fold (`complete`,
  the primary) or on the imputer's own filled rows (`own`, beside), and scored on the test fold as the imputer filled it.
- **Units:** 198 (22 variants × 3 seeds × groups `trident`, `missforest`, `linear`), CPU only on gorgona8, five
  processes of four threads beside E202's GPU lanes. Output `/scratch2/diogoneiss/trident-2026-12-04-imputer-prauc`.
  Cost: about 1 to 2 h (a missForest unit on `spambase_60nan` took 6.4 min; trident and linear units take seconds).

## Measures and rule, fixed now (`imputer_prauc.py --tally`)

- **PR AUC** of a fold: E202's definition, the macro one-vs-rest average precision over the classes present in the
  test fold. A class the learner never saw in training scores zero on every row. Each fold's value is the mean of
  the two learners, as E147 averaged their F1.
- **Primary, the twelve PR AUC calls:** per mechanism and strong imputer (3 × 4 = 12 pairs), TRIDENT A − imputer,
  PR AUC (`complete`), paired by (variant, seed, fold): MCAR 180 pairs, MAR 90, MNAR 60. The project's rule
  (`report_common.verdict`, 95% interval with every seed's mean on the same side, no margin) gives each pair TRIDENT
  higher, lower or no verdict.
- **Call, per mechanism:** TRIDENT **leads** the strong tier if higher than 2 or more of the 4 imputers and lower than
  none; **trails** it if lower than 2 or more and higher than none; **neither** otherwise. No pooled call over the
  mechanisms.
- **Macro-F1 beside:** the same twelve pairs on macro-F1 from the same fits. This half was read in E147 (against the
  best imputer of each variant, not each imputer). Only the PR AUC half is new. Pairs whose calls differ between the
  two measures are listed as description.
- **Meaning, fixed now:**
  - A **reversal**, TRIDENT higher than an imputer on one measure and lower on the other, means a sentence on
    downstream use against that imputer must name its measure.
  - A call with no verdict on the other measure is not a disagreement, since the two measures have different variance.
  - The calls speak about these twelve pairs, each imputer separately and without TabPFN, not about E147's
    best-of reading.
  - No default and no ADR changes.
- **Beside, no call:** PR AUC with the `own` learners; mean PR AUC by mechanism and imputer, arm B and the mean/mode fill included.
- **Checks before the read, no score (`--check`):** all 198 units present, with 2,640 rows (40 per variant and
  seed, since a killed unit could leave a short file); every imputer present. For each group, how
  many (fold, imputer) rows reproduce E147's four F1 values exactly, and the largest difference. A difference is
  reported, not a stop, because this study's F1 and PR AUC come from the same fits.

## What it cannot say

- **It does not replace E147.** E147 compared against the best strong imputer of each variant, picked on the folds
  it was compared on. This study compares against each strong imputer separately, and without TabPFN, which was the
  classifier's most frequent best fill under MCAR in E147.
- **Thin evidence off MCAR.** One seed set. MAR and MNAR are read at 60nan only.
- **The learners are fixed.** Two small learners, fitted on complete rows, neither tuned for PR AUC.
- **The fills are transductive.** They are computed on the features, and no imputer saw a label.
- **biodeg** was in E147, before its confirmation role (ADR 0026, the user 2026-11-30). Nothing is tuned or chosen
  here, so this rereading spends nothing of that role.

## Fallback

A unit that fails is rerun from the start, with a dated note. Nothing else changes after the first unit.

## Smoke units (2026-12-04, scratch directory, no PR AUC printed)

- `kc2_60nan`, seed 42, groups `trident` (3.6 s) and `linear` (4.1 s): E147's F1 values reproduced exactly on all
  20 and 15 rows; the four PR AUC columns written.
- `spambase_60nan`, seed 42, `missforest` (382 s): the largest difference from E147's F1 is 0.0 on all 5 rows.

## Notes

- **2026-12-04 21:27 GMT-3, run and checks before the read (no PR AUC seen).** All 198 units ran on gorgona8 from 20:34:48 to
  21:24:51 GMT-3, and none failed. `--check`, unedited:

  ```text
  units 198/198
  trident: 1318/1320 rows reproduce E147's four F1 values exactly; largest difference 1.69e-03
  missforest: 328/330 rows reproduce E147's four F1 values exactly; largest difference 6.01e-03
  linear: 940/990 rows reproduce E147's four F1 values exactly; largest difference 1.81e-01
  imputers present: condexp, ice, missforest, naive, softimpute, trident_A, trident_B, truth
  ```

  2,586 of 2,640 rows reproduce E147's F1. The 54 that do not, by protocol:
  - `complete`, the primary's: 42 rows, all ICE (`kr-vs-kp` at 40, 60 and 80nan, 15 rows each less three, and
    `credit-g_40nan`), largest difference 0.036.
  - `own`: 50 ICE rows, 2 missForest and 2 `trident_A` (`kr-vs-kp` 60 and 80nan), largest 0.181.

  In 43 of the 54 the imputer's own `impute_score` differs too, so the ICE fill itself changed.
  - `src/training/linear_baselines.py` and `imputation_baselines.py` have no commit since 2026-11-05.
  - A rerun of `kr-vs-kp_40nan` seed 42 `linear` on gorgona8 gives tonight's ICE scores exactly, and condexp and
    SoftImpute equal E147's.
  - Ticket 53's amendment says E147's MCAR CPU imputers were fitted on medusa1. Every differing ICE row is an MCAR
    variant.
  - So the change is consistent with ICE's fit differing between the two machines. It is not verified there.

  The primary's MCAR pairs against ICE therefore rest on fills that are not E147's for `kr-vs-kp` and
  `credit-g_40nan`, and for those rows the macro-F1 beside is a new number. The design is unchanged: ICE stays in, and
  no pair is dropped or reweighted.
  - No NaN in `prauc_complete` or `f1_complete` for `trident_A` and the four imputers.
  - **Sanity anchor, fixed now:** in the Levels table the truth should be highest and the mean/mode fill (`naive`)
    lowest in each mechanism. If not, the read is not trusted.
- **Correction (2026-12-04 21:27 GMT-3):** "E147's F1 values are reproduced exactly" in the Code line holds for the three smoke
  units only. Across the study it is 2,586 of 2,640 rows, as above.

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

## Outcome

**Written 2026-12-04 21:29 GMT-3. Read once on 2026-12-04, 21:27:54 to 21:27:56 GMT-3, at commit 0837060. The exit code was 0,
stderr was empty, and the printout has 63 lines.**

**By the registered rule, TRIDENT's arm A leads the four strong imputers by downstream PR AUC under all three
mechanisms.** The four are missForest, condexp, SoftImpute and ICE, each compared separately, without TabPFN.
- **MCAR:** higher than 4 of 4.
- **MAR:** higher than 4 of 4.
- **MNAR:** higher than 3, with no verdict against missForest.

These are three calls, one per mechanism. There is no pooled verdict.

- **MNAR against missForest:** TRIDENT is not ahead on either measure. By PR AUC there is no verdict (−0.0009
  [−0.0071, +0.0052]). By macro-F1 from the same fits it is lower (−0.0076 [−0.0147, −0.0004]).
- **PR AUC against macro-F1:** no pair reverses. Two pairs move between a call and no verdict, both against
  missForest:
  - MCAR: no verdict by macro-F1, TRIDENT higher by PR AUC.
  - MNAR: lower by macro-F1, no verdict by PR AUC.
- **The sanity anchor holds:** the truth is highest and the mean/mode fill lowest in each mechanism. Pair counts
  are 180, 90 and 60 on every line.

| mechanism | imputer | PR AUC, TRIDENT A − imputer | call | macro-F1, same fits | call |
|---|---|---|---|---|---|
| MCAR | missforest | +0.0086 [+0.0050, +0.0122] | TRIDENT higher | +0.0006 [-0.0032, +0.0044] | no verdict |
| MCAR | condexp | +0.0103 [+0.0065, +0.0141] | TRIDENT higher | +0.0203 [+0.0165, +0.0241] | TRIDENT higher |
| MCAR | softimpute | +0.0195 [+0.0147, +0.0244] | TRIDENT higher | +0.0328 [+0.0276, +0.0380] | TRIDENT higher |
| MCAR | ice | +0.0221 [+0.0183, +0.0259] | TRIDENT higher | +0.0158 [+0.0104, +0.0211] | TRIDENT higher |
| MAR | missforest | +0.0069 [+0.0032, +0.0106] | TRIDENT higher | +0.0064 [+0.0010, +0.0119] | TRIDENT higher |
| MAR | condexp | +0.0425 [+0.0275, +0.0574] | TRIDENT higher | +0.0555 [+0.0411, +0.0700] | TRIDENT higher |
| MAR | softimpute | +0.0331 [+0.0225, +0.0437] | TRIDENT higher | +0.0477 [+0.0375, +0.0579] | TRIDENT higher |
| MAR | ice | +0.0138 [+0.0096, +0.0179] | TRIDENT higher | +0.0187 [+0.0133, +0.0240] | TRIDENT higher |
| MNAR | missforest | -0.0009 [-0.0071, +0.0052] | no verdict | -0.0076 [-0.0147, -0.0004] | TRIDENT lower |
| MNAR | condexp | +0.0405 [+0.0319, +0.0491] | TRIDENT higher | +0.0499 [+0.0393, +0.0605] | TRIDENT higher |
| MNAR | softimpute | +0.0612 [+0.0522, +0.0702] | TRIDENT higher | +0.0527 [+0.0436, +0.0618] | TRIDENT higher |
| MNAR | ice | +0.0343 [+0.0286, +0.0401] | TRIDENT higher | +0.0359 [+0.0289, +0.0429] | TRIDENT higher |

### What it means, as registered

- **The threshold:** no pair reverses, so no sentence on downstream use against these four imputers has to change
  its measure to survive the threshold. Against missForest, a sentence must name its measure under MCAR and MNAR,
  since the call moves.
- **No change:** no default and no ADR changes.

### What it does not say

- **E147 is not overturned.** E147's "A trails the best strong baseline" was against the best of five imputers per
  variant, TabPFN included, picked on the folds it was compared on. Here each of four is compared separately,
  without TabPFN. The macro-F1 column above is E147's own rows cut per imputer: identical on 2,586 of 2,640 rows,
  with the ICE exception below. Under MNAR, E147's best imputer by F1 was missForest, the one pair here where
  TRIDENT is not ahead.
- **Not two confirmations.** PR AUC and macro-F1 come from the same fits and fills.
- **No B against A.** The Levels table shows arm B, but no paired B − A was registered or computed, so it is read
  for nothing.
- **ICE under MCAR** rests partly on fills that are not E147's (`kr-vs-kp` at three levels and `credit-g_40nan`).
  The MCAR call does not depend on that pair, since the other three are higher. The cause is consistent with the
  fit differing between machines, and is not verified.
- **Multiplicity:** the twelve calls carry no correction. E147 used Holm on its primaries.
- **The `own` protocol** is beside. There, three pairs have no verdict (MCAR condexp, MAR missForest, MNAR missForest),
  and no tier call was registered for it.
- **Scope:** one seed set; MAR and MNAR at 60nan only; two small learners fitted on complete rows; fills transductive
  on the features.

### Deviations, in one place

- **Reproduction:** 54 of 2,640 rows did not reproduce E147's F1. The 42 in the primary are ICE rows whose fill
  changed. Noted before the read, with the design unchanged.
- **A scratch rerun** of one ICE unit (`kr-vs-kp_40nan` seed 42 `linear`) was made between the run and the read,
  to tell run-to-run variation from a change. It wrote outside the study's directory.
- **What the pre-read diagnosis looked at:** F1 and `impute_score` differences only, no PR AUC.
- **A correction:** "reproduced exactly" held for the smoke units only.

### Run record

198 units on gorgona8's CPU, five at a time, from 20:34:48 to 21:24:51 GMT-3, none failed. Outputs, the printout and
this table are in `/scratch2/diogoneiss/trident-2026-12-04-imputer-prauc`.

### The read, unedited (`imputer_prauc.py --tally`)

```text

## PR AUC (primary): TRIDENT A − baseline, mean of logistic regression and the MLP, paired by (variant, seed, fold)
- MCAR − missforest: +0.0086 [+0.0050, +0.0122] seeds +0.0075, +0.0092, +0.0092 (180 pairs) -> TRIDENT higher
- MCAR − condexp: +0.0103 [+0.0065, +0.0141] seeds +0.0109, +0.0111, +0.0088 (180 pairs) -> TRIDENT higher
- MCAR − softimpute: +0.0195 [+0.0147, +0.0244] seeds +0.0182, +0.0195, +0.0209 (180 pairs) -> TRIDENT higher
- MCAR − ice: +0.0221 [+0.0183, +0.0259] seeds +0.0190, +0.0219, +0.0254 (180 pairs) -> TRIDENT higher
- MAR − missforest: +0.0069 [+0.0032, +0.0106] seeds +0.0077, +0.0069, +0.0062 (90 pairs) -> TRIDENT higher
- MAR − condexp: +0.0425 [+0.0275, +0.0574] seeds +0.0431, +0.0416, +0.0427 (90 pairs) -> TRIDENT higher
- MAR − softimpute: +0.0331 [+0.0225, +0.0437] seeds +0.0371, +0.0324, +0.0298 (90 pairs) -> TRIDENT higher
- MAR − ice: +0.0138 [+0.0096, +0.0179] seeds +0.0134, +0.0126, +0.0153 (90 pairs) -> TRIDENT higher
- MNAR − missforest: -0.0009 [-0.0071, +0.0052] seeds -0.0013, -0.0052, +0.0037 (60 pairs) -> no verdict
- MNAR − condexp: +0.0405 [+0.0319, +0.0491] seeds +0.0356, +0.0409, +0.0450 (60 pairs) -> TRIDENT higher
- MNAR − softimpute: +0.0612 [+0.0522, +0.0702] seeds +0.0593, +0.0597, +0.0646 (60 pairs) -> TRIDENT higher
- MNAR − ice: +0.0343 [+0.0286, +0.0401] seeds +0.0312, +0.0365, +0.0353 (60 pairs) -> TRIDENT higher

## macro-F1, the same fits (the reading compared against): TRIDENT A − baseline, mean of logistic regression and the MLP, paired by (variant, seed, fold)
- MCAR − missforest: +0.0006 [-0.0032, +0.0044] seeds -0.0017, +0.0012, +0.0022 (180 pairs) -> no verdict
- MCAR − condexp: +0.0203 [+0.0165, +0.0241] seeds +0.0177, +0.0208, +0.0225 (180 pairs) -> TRIDENT higher
- MCAR − softimpute: +0.0328 [+0.0276, +0.0380] seeds +0.0301, +0.0331, +0.0351 (180 pairs) -> TRIDENT higher
- MCAR − ice: +0.0158 [+0.0104, +0.0211] seeds +0.0151, +0.0157, +0.0164 (180 pairs) -> TRIDENT higher
- MAR − missforest: +0.0064 [+0.0010, +0.0119] seeds +0.0072, +0.0092, +0.0029 (90 pairs) -> TRIDENT higher
- MAR − condexp: +0.0555 [+0.0411, +0.0700] seeds +0.0589, +0.0568, +0.0509 (90 pairs) -> TRIDENT higher
- MAR − softimpute: +0.0477 [+0.0375, +0.0579] seeds +0.0526, +0.0526, +0.0378 (90 pairs) -> TRIDENT higher
- MAR − ice: +0.0187 [+0.0133, +0.0240] seeds +0.0238, +0.0181, +0.0140 (90 pairs) -> TRIDENT higher
- MNAR − missforest: -0.0076 [-0.0147, -0.0004] seeds -0.0038, -0.0109, -0.0080 (60 pairs) -> TRIDENT lower
- MNAR − condexp: +0.0499 [+0.0393, +0.0605] seeds +0.0610, +0.0439, +0.0448 (60 pairs) -> TRIDENT higher
- MNAR − softimpute: +0.0527 [+0.0436, +0.0618] seeds +0.0562, +0.0489, +0.0529 (60 pairs) -> TRIDENT higher
- MNAR − ice: +0.0359 [+0.0289, +0.0429] seeds +0.0385, +0.0318, +0.0373 (60 pairs) -> TRIDENT higher

## PR AUC, learner fitted on each imputer's own rows (beside, no call): TRIDENT A − baseline, mean of logistic regression and the MLP, paired by (variant, seed, fold)
- MCAR − missforest: +0.0111 [+0.0070, +0.0152] seeds +0.0123, +0.0100, +0.0110 (180 pairs) -> TRIDENT higher
- MCAR − condexp: +0.0040 [-0.0004, +0.0083] seeds +0.0034, +0.0042, +0.0043 (180 pairs) -> no verdict
- MCAR − softimpute: +0.0155 [+0.0101, +0.0208] seeds +0.0135, +0.0148, +0.0181 (180 pairs) -> TRIDENT higher
- MCAR − ice: +0.0224 [+0.0185, +0.0263] seeds +0.0211, +0.0198, +0.0263 (180 pairs) -> TRIDENT higher
- MAR − missforest: +0.0042 [-0.0008, +0.0091] seeds +0.0084, +0.0009, +0.0032 (90 pairs) -> no verdict
- MAR − condexp: +0.0166 [+0.0076, +0.0257] seeds +0.0190, +0.0175, +0.0135 (90 pairs) -> TRIDENT higher
- MAR − softimpute: +0.0182 [+0.0099, +0.0265] seeds +0.0196, +0.0171, +0.0179 (90 pairs) -> TRIDENT higher
- MAR − ice: +0.0138 [+0.0087, +0.0188] seeds +0.0118, +0.0099, +0.0196 (90 pairs) -> TRIDENT higher
- MNAR − missforest: +0.0020 [-0.0079, +0.0119] seeds +0.0017, -0.0066, +0.0110 (60 pairs) -> no verdict
- MNAR − condexp: +0.0312 [+0.0220, +0.0404] seeds +0.0265, +0.0253, +0.0418 (60 pairs) -> TRIDENT higher
- MNAR − softimpute: +0.0467 [+0.0366, +0.0568] seeds +0.0443, +0.0375, +0.0583 (60 pairs) -> TRIDENT higher
- MNAR − ice: +0.0293 [+0.0199, +0.0387] seeds +0.0291, +0.0256, +0.0333 (60 pairs) -> TRIDENT higher

## Call per mechanism (PR AUC, the four strong imputers)
- MCAR: TRIDENT higher than 4, lower than 0, no verdict 0 -> leads the strong tier
- MAR: TRIDENT higher than 4, lower than 0, no verdict 0 -> leads the strong tier
- MNAR: TRIDENT higher than 3, lower than 0, no verdict 1 -> leads the strong tier

## PR AUC against macro-F1, the same twelve pairs (description)
- reversed (TRIDENT higher on one measure, lower on the other): none
- a call on one measure, no verdict on the other: [('MCAR', 'missforest'), ('MNAR', 'missforest')]

## Levels, mean PR AUC (complete) by mechanism and imputer (descriptive)
mechanism     MCAR     MAR    MNAR
method                            
condexp     0.7501  0.7686  0.7481
ice         0.7382  0.7973  0.7543
missforest  0.7517  0.8041  0.7895
naive       0.7293  0.7460  0.6749
softimpute  0.7408  0.7780  0.7274
trident_A   0.7603  0.8111  0.7886
trident_B   0.7573  0.8098  0.7909
truth       0.8789  0.8655  0.8672
```

## Corrections after the Outcome

- **2026-12-04 21:31 GMT-3, a sentence withdrawn.** Under "What it means, as registered" the Outcome said that against missForest
  "a sentence must name its measure under MCAR and MNAR, since the call moves". The registration gives that meaning
  to a reversal only, and says a call against no verdict "is not a disagreement". No pair reverses, so the sentence
  is withdrawn. What stands is the plain fact: under MNAR TRIDENT is not ahead of missForest on either measure (no
  verdict by PR AUC, lower by macro-F1).
- **2026-12-04 21:31 GMT-3, a citation narrowed.** "Under MNAR, E147's best imputer by F1 was missForest" overstates ticket 53. Its
  best strong baseline was picked per variant. What it supports is its Levels sentence: under MNAR missForest had the
  highest mean F1 among the fills (0.715; B 0.712, A 0.707, TabPFN 0.702).
- Every call and number of the read stands.

## Pointer

- **2026-12-05 12:42 GMT-3:** E205 ([92](92-imputer-prauc-tabpfn.md)) added TabPFN, the strong imputer this study left out. By
  downstream PR AUC TRIDENT A is lower than TabPFN under MCAR and MAR and has no verdict under MNAR, so this study's
  lead covers the four imputers it names. This Outcome is unchanged.

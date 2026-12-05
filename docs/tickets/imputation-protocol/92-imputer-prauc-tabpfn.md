# By downstream PR AUC, is TRIDENT's fill ahead of TabPFN's, the strong imputer E203 left out? (E205; pre-registered 2026-12-05 11:58 GMT-3)

This ticket was written and committed before the study's first unit. The smoke units below wrote to scratch
directories and printed no PR AUC.

- **Why:** E203 ([91](91-imputer-utility-prauc.md)) found TRIDENT's fill (arm A) ahead of missForest, condexp,
  SoftImpute and ICE by downstream PR AUC under MCAR and MAR, and of three of them under MNAR. It left out TabPFN, E147's
  fifth strong imputer (ADR 0028), because it ran on the CPU only. E147's best-of reading, which includes TabPFN, was
  therefore not overturned. This study adds TabPFN.
- **The user's go:** 2026-12-05, "vamos 1 2 e 3. voce pode rodar na medusa1 tb", then "vc pode fazer a frente na
  medusa1 tb, otimize a divisão de trabalho pra alguma coisa rodar la".
- **Code:** `imputer_utility.run` with group `tabpfn` (exists since E147; records PR AUC since E203);
  `imputer_prauc.py --units-e205`, `--check-tabpfn`, `--tally-tabpfn` (new).

## Design (fixed before the first unit)

- **Variants, seeds, folds, learners:** E203's (E147's 22 variants: 12 MCAR, 6 MAR, 4 MNAR; seeds 42/7/13; five folds;
  E146's logistic regression and MLP, `complete` the primary, `own` beside).
- **Groups:** `tabpfn` (TabPFN v2 as imputer, refitted on each fold's training rows as E147 did, the GPU) and
  `trident` (arms A and B from the same fold ledgers as E203, the mean/mode fill, the truth), **both on medusa1**.
  TRIDENT's group is rerun there, rather than read from E203 (gorgona8), so that each TRIDENT-against-TabPFN pair is
  scored by learners on one machine (ADR 0035). 132 units (22 × 3 × 2).
- **Machine:** medusa1, the user's go. The ledgers are copied unchanged to `/scratch/diogoneiss/e205-ledgers`; the
  CSVs are written to `/scratch/diogoneiss/trident-2026-12-05-imputer-prauc-tabpfn` and copied back to
  `/scratch2/diogoneiss/trident-2026-12-05-imputer-prauc-tabpfn` for the read. TabPFN units run one lane per card
  (both cards were idle at 11:47 GMT-3); TRIDENT's units on the CPU, five at a time. E204 (classification-step-zero/18)
  runs meanwhile on gorgona8.
- **Cost (estimate):** E147's TabPFN group took about 8 h on one lane; two cards about 4 h. The smoke units below
  give the measured pace.

## Measures and rule, fixed now (`imputer_prauc.py --tally-tabpfn`)

- **PR AUC** as in E203 (macro one-vs-rest average precision over the test fold's classes; a class the learner never
  saw scores zero), averaged over the two learners.
- **Primary:** per mechanism, TRIDENT A − TabPFN over the (variant, seed, fold) pairs (MCAR 180, MAR 90, MNAR 60), the
  project's rule. **Three calls, one per mechanism**: TRIDENT higher, lower, or no verdict. No overall call.
- **Beside, no call:** macro-F1 on the same pairs; PR AUC with the learner fitted on each imputer's own rows; mean PR
  AUC by mechanism for TRIDENT A, TabPFN and E203's four imputers (descriptive; those four were scored on gorgona8).
- **Meaning, fixed now:** under a mechanism where TRIDENT is higher, E203's lead extends to the whole strong tier by
  PR AUC. Where it is lower, TabPFN stays ahead of TRIDENT's fill by PR AUC as E147 found by macro-F1, and E203's
  sentence for that mechanism must name the four imputers it covers. No verdict leaves E203's sentence as it is,
  limited to four imputers. No default and no ADR changes.
- **Checks before the read, no score (`--check-tabpfn`):** 132 units; 25 rows per (variant, seed) (TRIDENT A, B, the mean/mode fill, the truth and TabPFN on five folds); how many TabPFN rows
  reproduce E147's four F1 values exactly, and how many TRIDENT-group rows reproduce E203's. A miss is **reported as a
  deviation and does not stop the read**: E86 found that fits differ between machines, and E147's TabPFN and E203's
  TRIDENT group ran elsewhere. A missing or short unit stops it.

## What it cannot say

- **Seen scores:** E203's PR AUC for TRIDENT A and the four imputers, and E147's macro-F1 for TabPFN, are read. TabPFN's
  PR AUC is not.
- TRIDENT A's PR AUC here comes from medusa1's learners and may differ slightly from E203's gorgona8 numbers; the
  primary never mixes the two.
- Nothing was tuned for PR AUC.

## Fallback

- A unit that fails is rerun from the start with a dated note. If medusa1 stops (its card 0 fell off the bus in
  November), unstarted units move whole to gorgona8 **with both groups of that (variant, seed)**, with a dated note.

## Smoke units (scratch directories, no PR AUC printed)

- 2026-12-05 11:40 GMT-3, gorgona8: `kc2_60nan`, seed 42, `tabpfn`: 38 s; its four F1 values reproduce E147's
  exactly on the five folds.
- 2026-12-05 about 11:55 GMT-3, medusa1 (code at b95ab69): `kc2_60nan`, seed 42. `tabpfn` on card 1: 23 s; its F1
  values equal E147's on 2 of 5 rows (TabPFN's fill differs between machines, as E86 found for fits). `trident`: 2 s;
  its F1 values equal E203's (gorgona8) on 20 of 20 rows.

## Notes

- **2026-12-05 12:41 GMT-3, run and checks before the read (no PR AUC seen).** All 132 units ran on medusa1 from 11:59 to 12:38 GMT-3
  (three lanes: TabPFN on cards 0 and 1, TRIDENT's group on the CPU), none failed: about 40 minutes against the 4 h
  estimate. The CSVs were copied back to gorgona8. `--check-tabpfn` (exit 0):
  - **TRIDENT's group:** 1,318 of 1,320 rows reproduce E203's (gorgona8) four F1 values exactly; largest difference 1.7e-03.
  - **TabPFN: a deviation, as registered, not a stop.** 28 of 330 rows reproduce E147's four F1 values exactly. On the
    primary protocol (`complete`) the largest difference is 0.03 and the mean absolute difference about 0.003; the
    signed mean, medusa1 minus E147, is +0.0002 (MCAR, 180 folds), +0.0002 (MAR, 90), +0.0001 (MNAR, 60), so no shift.
    The large differences are in the own-rows MLP (12 rows above 0.05, largest 0.20). The fills' `impute_score`
    differs by at most 0.018. This is consistent with the machine (E147's TabPFN ran on gorgona8, whose smoke unit
    reproduced it exactly; medusa1's reproduced 2 of 5 rows), not shown to be it.
  - No NaN in the PR AUC columns of TRIDENT A's 330 rows or TabPFN's 330.

## Corrections

- **2026-12-05 12:41 GMT-3, before the read.** "Meaning" says that where TRIDENT is lower, "TabPFN stays ahead of TRIDENT's fill by PR
  AUC as E147 found by macro-F1". E147 ([53](53-imputer-utility.md)) made no per-mechanism call of TRIDENT A against
  TabPFN; its levels put TabPFN's mean F1 above A's under MCAR (0.689 against 0.682) and MAR (0.743 against 0.741) and
  below it under MNAR (0.702 against 0.707). The words "as E147 found by macro-F1" are withdrawn; the rest of the
  sentence stands.

# Does TabPFN v2 still lead TRIDENT's classification when scored by PR AUC, on E202's folds? (E204; pre-registered 2026-12-05 11:58 GMT-3)

This ticket was written and committed before the study's first cell. The one smoke cell below wrote to a scratch
directory and printed no score.

- **Why:** E83 ([03](03-tabpfn-classifier.md)) and E92 ([05](05-tabpfn-tenfold.md)) found TabPFN v2's classifier
  ahead of TRIDENT by macro-F1 at every level, and E92 traced TRIDENT's few wins to its class-weighted loss against an
  unbalanced TabPFN. E202 ([17](17-prauc.md)) left TabPFN out and offered it as this later ticket. Macro-F1 is
  thresholded and PR AUC is not, so the question is whether TabPFN's lead also holds when the rows' ranking is scored.
- **The user's go:** 2026-12-05, "vamos 1 2 e 3. voce pode rodar na medusa1 tb", to my proposal (1: PR AUC logged in
  every classification run; 2: this study; 3: E205, TabPFN as imputer in E203).
- **Code:** `scripts/experiments/prauc_tabpfn.py` (new). It fits TabPFN as E83's `tabpfn_classification.run_pair`
  does and saves each fold's test rows, labels and class probabilities, plain and with `balance_probabilities`.

## Design (fixed before the first cell)

- **Variants:** E202's 27 minus `letter` (26 classes; v2 allows 10): 24 variants, 8 tables at 40, 60 and 80nan.
  **Seeds and folds:** E202's (6047, 9461, 2738; ten folds, `build_folds(frame, 'class', 10, seed)`).
- **TabPFN:** v2's checkpoints, 8 estimators, `random_state` 0, untuned, on the GPU. The context is the training
  split, capped at 10,000 rows by a stratified fixed-seed subsample, and categorical features are vocabulary indices
  (E83's settings). One fit per fold gives both arms: **plain** (the primary, as E83 fitted it) and **balanced**
  (`balance_probabilities` on, beside). On a binary table balancing is a monotone map of each row's probability, so
  it cannot change that table's PR AUC; it can on the multiclass ones.
- **TRIDENT:** E202's saved probabilities, read as they are. Nothing of TRIDENT reruns.
- **Units:** 72 (variant × seed), ten folds each. **Machine: gorgona8 only.** E202's TRIDENT ran there, and ADR 0035
  keeps a comparison's pairs on one machine, so medusa1, though allowed, is not used.
- **First cells alone, before the lanes:** `electricity_40nan` (the 10,000-row context and chunked prediction),
  `kr-vs-kp_40nan` (categorical features) and `pendigits_40nan` (ten classes), seed 6047. For each: ten files, test
  rows and labels equal to E202's, rows summing to one, and how many test rows' balanced probabilities differ from
  plain (zero would mean the switch is not taking effect). No score. Then one lane; E205 runs after E204 on the same GPU.
- **State:** `/scratch2/diogoneiss/trident-2026-12-05-prauc-tabpfn`.
- **Cost (measured on the smoke cell, kc2: 13 s for ten folds):** under an hour for the 72 units, a guess for the
  larger tables.

## Measures and rule, fixed now (`prauc_tabpfn.py --tally`)

- **PR AUC** as in E202: the macro one-vs-rest average precision over the classes present in the test fold.
- **Primary:** per level, TabPFN (plain) − TRIDENT over 240 fold pairs (8 tables × 3 seeds × 10 folds), paired by seed
  and fold, with the project's rule (`report_common.verdict`). TabPFN **leads** if higher at 2 or more of the 3
  levels and lower at none; **trails** if lower at 2 or more.
- **Call:** **holds** (E83's lead holds by PR AUC) if TabPFN leads; **reversed** if it trails; **mixed** otherwise,
  which is no call.
- **Beside, no call:** macro-F1 from the same probabilities; the balanced arm by PR AUC and by macro-F1; TabPFN −
  TRIDENT per table.
- **Checks before the read, no score (`--check`):** 72 units of ten files; on every fold TabPFN's test rows and labels
  equal E202's TRIDENT files; every probability finite with rows summing to one. A failed check stops the read.
- **Meaning, fixed now:** "holds" means TabPFN's lead over TRIDENT is not an artefact of where the threshold falls.
  "Reversed" means TRIDENT ranks better on these folds and a thesis sentence on the lead must say macro-F1. No default
  and no ADR changes either way; ADR 0032 already keeps TabPFN in a separate strong tier.

## What it cannot say

- **The TRIDENT arm differs from E83's and E92's.** E83 compared TabPFN with TRIDENT under the fork's defaults (E71's
  arm A), E92 with E87's arm A. Here TRIDENT runs E98's tuned configurations (E202). So this is not a reproduction of
  E83 by another measure; it is TabPFN against the tuned TRIDENT that E202 compared with MLP and SAINT.
- `letter` is out, so the scope is 8 of E202's 9 tables.
- Nothing was tuned for PR AUC on either side.
- **Seen scores:** E202's TRIDENT PR AUC and macro-F1 are read (its Outcome), as are E83's and E92's TabPFN macro-F1.
  TabPFN's PR AUC on these folds is not.
- `biodeg` is a confirmation table for imputation (ADR 0026); nothing is tuned here, so nothing of it is spent.

## Fallback

- A unit that fails is rerun from the start with a dated note. An out-of-memory failure on the GPU is rerun alone.

## Smoke run (2026-12-05 about 11:35 GMT-3, scratch directory, no score printed)

- `kc2_40nan`, seed 6047, ten folds: 13 s; ten files; test rows and labels equal to E202's TRIDENT files; plain and
  balanced rows sum to one.

## Notes

- **2026-12-05 12:03 GMT-3, the first three cells (no score).** `electricity_40nan`, `kr-vs-kp_40nan` and `pendigits_40nan`,
  seed 6047, ran alone from 11:59 to 12:02 GMT-3. Each wrote ten files whose test rows and labels equal E202's; every
  probability is finite with rows summing to one; the balanced probabilities differ from the plain ones on every test
  row, so the switch takes effect; `electricity`'s context is capped at 10,000 rows. The other 69 units started at
  once on one lane (`list_main.txt`). E205 runs on medusa1 meanwhile.

## Outcome (written 2026-12-05 12:45 GMT-3)

**Holds.** By PR AUC, TabPFN v2 (plain, as fitted) is higher than TRIDENT at 40nan (+0.0224 [+0.0183, +0.0264]),
60nan (+0.0267 [+0.0212, +0.0323]) and 80nan (+0.0276 [+0.0220, +0.0333]), 240 pairs each, every seed's mean on the
same side. TabPFN's lead over TRIDENT is not an artefact of where the threshold falls, on these 8 tables, these seeds
and gorgona8, with nothing tuned for PR AUC. **The TRIDENT arm is E98-tuned (E202's), not E83's or E92's**, so this
reads TabPFN against the TRIDENT that leads MLP and SAINT. No default and no ADR changes; ADR 0032 already keeps
TabPFN in a separate strong tier.

Beside, no call:
- Macro-F1 from the same fits: TabPFN higher at 40 and 60nan, no verdict at 80nan.
- The balanced arm: PR AUC within 0.0001 of plain at every level (on the six binary tables balancing cannot change
  PR AUC; any difference comes from `pendigits` and `vehicle`); by macro-F1 TabPFN higher at all three levels.
- Per table, TabPFN's PR AUC is below TRIDENT's on `electricity_60nan`, `electricity_80nan` and
  `pendigits_80nan`; descriptive only.

Run record: 72 units on gorgona8, none failed; the first three alone 11:59 to 12:02 GMT-3, the other 69 on one lane
until 12:43. Checks before the read: 72/72 units, pairing with E202's files, finite probabilities summing to one, on
2,160 rows. The read ran once at 12:45 GMT-3 (exit 0, stderr empty); the printout below is unedited
(`/scratch2/diogoneiss/trident-2026-12-05-prauc-tabpfn/e204_read.txt`).

```text

## PR AUC, TabPFN as fitted (primary): TabPFN − TRIDENT, paired by (variant, seed, fold)
- 40nan: +0.0224 [+0.0183, +0.0264] seeds +0.0239, +0.0219, +0.0213 (240 pairs) -> TabPFN higher
- 60nan: +0.0267 [+0.0212, +0.0323] seeds +0.0256, +0.0283, +0.0263 (240 pairs) -> TabPFN higher
- 80nan: +0.0276 [+0.0220, +0.0333] seeds +0.0282, +0.0253, +0.0294 (240 pairs) -> TabPFN higher

## macro-F1, the same fits (beside, no call): TabPFN − TRIDENT, paired by (variant, seed, fold)
- 40nan: +0.0155 [+0.0083, +0.0227] seeds +0.0140, +0.0158, +0.0168 (240 pairs) -> TabPFN higher
- 60nan: +0.0137 [+0.0048, +0.0226] seeds +0.0149, +0.0133, +0.0128 (240 pairs) -> TabPFN higher
- 80nan: +0.0070 [-0.0007, +0.0147] seeds +0.0093, +0.0063, +0.0053 (240 pairs) -> no verdict

## PR AUC, TabPFN with balance_probabilities (beside, no call): TabPFN − TRIDENT, paired by (variant, seed, fold)
- 40nan: +0.0224 [+0.0183, +0.0264] seeds +0.0239, +0.0219, +0.0213 (240 pairs) -> TabPFN higher
- 60nan: +0.0268 [+0.0212, +0.0323] seeds +0.0257, +0.0282, +0.0264 (240 pairs) -> TabPFN higher
- 80nan: +0.0277 [+0.0220, +0.0334] seeds +0.0283, +0.0254, +0.0294 (240 pairs) -> TabPFN higher

## macro-F1, TabPFN with balance_probabilities (beside, no call): TabPFN − TRIDENT, paired by (variant, seed, fold)
- 40nan: +0.0231 [+0.0178, +0.0285] seeds +0.0208, +0.0240, +0.0245 (240 pairs) -> TabPFN higher
- 60nan: +0.0286 [+0.0224, +0.0348] seeds +0.0298, +0.0265, +0.0294 (240 pairs) -> TabPFN higher
- 80nan: +0.0352 [+0.0286, +0.0417] seeds +0.0329, +0.0352, +0.0375 (240 pairs) -> TabPFN higher

## Call (PR AUC, E99's rule)
- TabPFN leads TRIDENT -> E204: holds

## Per table, PR AUC, TabPFN − TRIDENT, mean over seeds and folds (descriptive)
- biodeg_40nan: +0.0437
- biodeg_60nan: +0.0358
- biodeg_80nan: +0.0468
- credit-g_40nan: +0.0126
- credit-g_60nan: +0.0083
- credit-g_80nan: +0.0504
- electricity_40nan: +0.0062
- electricity_60nan: -0.0113
- electricity_80nan: -0.0002
- kc2_40nan: +0.0210
- kc2_60nan: +0.0309
- kc2_80nan: +0.0162
- kr-vs-kp_40nan: +0.0085
- kr-vs-kp_60nan: +0.0156
- kr-vs-kp_80nan: +0.0179
- pendigits_40nan: +0.0048
- pendigits_60nan: +0.0083
- pendigits_80nan: -0.0132
- spambase_40nan: +0.0140
- spambase_60nan: +0.0125
- spambase_80nan: +0.0174
- vehicle_40nan: +0.0682
- vehicle_60nan: +0.1137
- vehicle_80nan: +0.0858
```

## Corrections

- **2026-12-05 12:50 GMT-3, after the Outcome.** The design and the Outcome say that on a binary table balancing "cannot change" PR AUC.
  Checked on the 540 binary folds: it changes it on 31, by at most 3.5e-07 (rounding). The words "cannot change" read
  "changes by rounding only (at most 3.5e-07)". The call and the numbers stand.
- **2026-12-05 12:50 GMT-3, front 1 in the deep baselines.** One MLP fold (`kc2_40nan`, seed 6047) refitted with the new code writes
  `pr_auc`, equal to E202's `pr_auc` on its own probabilities. Its probabilities differ from E202's saved fold by up
  to 0.19, as much as two refits today differ from each other (0.19; kept epoch 5 against 4): the widedeep baselines'
  GPU training is not run-to-run deterministic, independently of this change. E202's read used the saved files only.

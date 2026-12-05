# Does the by-table split of E186 and E187 (fill or leave the gaps) hold when scored by PR AUC? (E206; pre-registered 2026-12-05 14:49 GMT-3)

This ticket was written and committed before the study's first cell. Two study cells were run before it as a smoke
(below); their PR AUC was never printed and their files were deleted.

- **Why:** E186 ([75](75-sliced-utility.md)) and E187 ([76](76-sliced-fresh-seeds.md)) found, by macro-F1, that
  filling the gaps with TRIDENT's fill (arm K, the default run) helps a random forest on the numerical tables and
  hurts on `kr-vs-kp` and `credit-g`, compared with leaving the gaps for the forest; E187 replicated that split on
  fresh seeds (12 of E186's 14 calls). Macro-F1 depends on where the threshold falls; PR AUC scores the ranking of
  the rows. T80 named this rescoring as a separate ticket, on the CPU.
- **The user's go:** 2026-12-05, "ok, vá, gosto da ideia de reavaliar", to my proposal to rescore E186 and E187 by
  PR AUC on the CPU.
- **Code:** [scripts/experiments/sliced_utility_prauc.py](../../../scripts/experiments/sliced_utility_prauc.py)
  (new). Each cell refits E186's learners (`sliced_utility._learner`, same seeds) on the same tables
  (`sliced_utility._tables`, each study's fold ledgers) and records macro-F1 and PR AUC. Nothing of TRIDENT's is
  trained, no GPU is used.

## Design (fixed before the first cell)

- **Cells:** 156 (study × variant × seed): E186's 26 MCAR variants × seeds 101/202/303 with tables `missing`,
  `naive`, K, S, L, LS, `truth`; E187's 26 × seeds 1717/8484/9595 with `missing`, `naive`, K, S, `truth`. Five
  folds; the forest (500 trees, primary) and logistic regression (beside); protocols `own` (primary) and `complete`
  (beside), all as in E186.
- **PR AUC** as in E202 (`prauc_classification.pr_auc`): the macro one-vs-rest average precision over the classes
  present in the test fold, from the learner's `predict_proba`, a class absent from the training rows scoring 0.
- **Machine:** gorgona8's CPUs only (both studies' ledgers and CSVs are there): six lanes of four threads.
  **Cost** (smoke: 33 s for `credit-g_40nan`, 23 s for `kc2_20nan`; E186 took 15 minutes): under an hour, a guess
  for `letter`, `pendigits` and `electricity`.
- **State:** `/scratch2/diogoneiss/trident-2026-12-05-sliced-utility-prauc`.

## Measures and rule, fixed now (`--tally`)

- **Primary: the by-table split by PR AUC.** Per variant, PR AUC(K) − PR AUC(missing), forest, `own`, 15 fold values,
  plain 95% t interval: K, missing or no difference. Counted against E186's 14 macro-F1 calls (K on `pendigits`
  20/40/60nan, `letter_20nan`, `vehicle` 20/40nan, `electricity` 20/40nan, `biodeg_40nan`; missing on `kr-vs-kp`
  40/60/80nan, `credit-g` 60/80nan) with E187's rule, once per seed set: **replicated** if at least 10 repeat and none
  takes the opposite call; **not replicated** if fewer than 7 repeat or two or more take the opposite call;
  **partly** otherwise.
- **Call:** **holds** if both seed sets are "replicated"; **does not hold** if either is "not replicated"; **partly**
  otherwise.
- **Beside, no call:** the same count by macro-F1 (it must print E186's 14 of 14 and E187's 12 of 14); the 26
  variants' PR AUC calls and values; pooled S − K, K − missing, S − missing and naive − missing by PR AUC and by
  macro-F1 (15 replicates, Nadeau–Bengio beside); the levels; logistic regression and `complete` by PR AUC.
- **Checks before the read, no score (`--check`):** 156 files; macro-F1 equal to each study's saved CSV on every row
  (within 1e-12), so the fits are the studies' own; every PR AUC finite. A failed check stops the read.
- **Meaning, fixed now:**
  - **E186's seeds are not a fresh test.** The 14 calls came from these same fits, so that half isolates the change
    of measure. E187's half changes measure and seeds; its macro-F1 count (12 of 14) is the reference for telling
    the two apart.
  - "Holds": whether to fill or leave the gaps for a forest depends on the table by PR AUC too, the same way.
  - "Does not hold" means **not confirmed under PR AUC**, not that the split is absent: no equivalence margin is
    registered.
  - No default and no ADR changes either way.

## What it cannot say

- **Ceiling.** Several tables sit near the PR AUC ceiling under a forest (`pendigits`, `kr-vs-kp`, `letter`); a call
  falling to "no difference" there may be compression rather than a changed ordering.
- MCAR only; two untuned learners; nothing tuned for PR AUC.
- **Seen scores:** both studies' macro-F1 printouts are read (tickets 75 and 76). PR AUC on these fits is not.
- `biodeg` is a confirmation table (ADR 0026, table roles); nothing is tuned here, so nothing of it is spent.

## Smoke and dry run (2026-12-05, before this commit)

- **Smoke, 14:45 GMT-3:** `e186 credit-g_40nan 101` (33 s) and `e187 kc2_20nan 1717` (23 s), study cells run once
  in a scratch directory for the mechanics: 140 and 100 rows, macro-F1 equal to the studies' CSVs on every row (0
  differ), PR AUC finite. No PR AUC printed; the files were deleted.
- **Dry run, 14:48 GMT-3:** `--tally` on the studies' saved CSVs with random numbers in place of PR AUC: `--check`
  passed (10,920 and 7,800 rows, 0 differ), and the macro-F1 blocks printed E186's 14 of 14 (K 9, missing 5;
  S − K +0.0035 [+0.0009, +0.0061]) and E187's 12 of 14 (K 10, missing 4; S − K +0.0018 [−0.0013, +0.0049]), as in
  tickets 75 and 76.

## Notes

- **2026-12-05 15:26 GMT-3, the check failed; all cells rerun (no PR AUC seen).** The 156 cells ran 14:50 to 15:24 GMT-3, all
  exit 0, and the six `kc2` cells reproduced the studies' macro-F1 alone. `--check` then failed on 3 of 10,920 E186
  rows, all logistic regression, `own`, the `missing` table of `pendigits_80nan` (seed 101 fold 2, seed 202 folds 3
  and 5), by 0.0004 to 0.0005 of macro-F1; the forest's rows and all of E187's reproduced. Cause: the logistic fit
  depends on the BLAS thread count (the lanes left it at the machine's 32). Refitting seed 101 fold 2 gives E186's
  value exactly with one BLAS thread, three times, and other values with 4 or 32. Under the fallback every cell is
  rerun from the start with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` set to 1 (the forest
  keeps its four `n_jobs`). The first run's files are kept unread under `superseded/`; the check and the read use the
  rerun only.
- **2026-12-05 15:55 GMT-3, the second check: E186 reproduces, E187 does not on one row; E187's cells rerun (no PR AUC seen).**
  The rerun with one BLAS thread (15:26 to 15:54 GMT-3, all exit 0) reproduces all 10,920 E186 rows, and E187 on
  7,799 of 7,800: logistic regression, `own`, `missing`, `pendigits_80nan` seed 9595 fold 4, by 0.0004. E187's cells
  reproduced every row in the first run, with the machine's default BLAS threads (32), so the two studies ran their
  logistic fits with different thread counts (E186 one, E187 the default). E187's 78 cells are rerun from the start
  with the BLAS thread variables unset, as in the first run; its one-thread files are kept unread under
  `superseded/e187-blas1/`. The read uses E186's one-thread files and E187's default-thread files, each the setting
  that reproduces its study. The forest's rows reproduced in every run.

## Fallback

- A cell that fails is rerun from the start with a dated note.

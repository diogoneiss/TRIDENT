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
- **2026-12-05 16:12 GMT-3, correction to the note above.** "E186 one, E187 the default" reads "one BLAS thread is the setting that
  reproduces E186's rows, the default (32) the one that reproduces E187's". Only 1, 4 and 32 threads were tried, on
  one row; how the studies' own queues set the threads was not checked.

## Fallback

- A cell that fails is rerun from the start with a dated note.

## Outcome (written 2026-12-05 16:12 GMT-3)

**Holds.** Under PR AUC, filling the gaps with TRIDENT's fill (K) or leaving them for the forest still splits by
table, the same way as by macro-F1: of E186's 14 calls on PR AUC(K) − PR AUC(missing), 14 repeat on E186's seeds and
13 on E187's, none takes the opposite call (`credit-g_80nan` falls to no difference on E187's seeds, +0.0078). **This
is not "filling helps":** pooled over the 26 variants, K − missing by PR AUC has no verdict on either seed set (+0.0012
[−0.0006, +0.0030] and +0.0021 [−0.0005, +0.0048]), and no margin was registered, so this is no verdict, not a null.
On E186's seeds the measure alone changed, so that half shows the split does not depend on the threshold; E187's
half (13 of 14, against 12 of 14 by macro-F1) also changes the seeds. No default and no ADR changes.

Beside, no call:
- **S − K (the selector by `sw_score` against the default) changes sign between the seed sets:** +0.0028 [+0.0013,
  +0.0043] on E186's, −0.0018 [−0.0029, −0.0007] on E187's, both fragile under the corrected interval. Not pooled,
  not read as reversed. By macro-F1 the same lines are +0.0035 and +0.0018.
- The mean/mode fill is below the gaps left missing by PR AUC on both seed sets (−0.0092, −0.0099), as by macro-F1.
- Logistic regression and the classifier fitted on complete rows: K and S above `missing` on both seed sets.

**After the read, descriptive (`e206_after_read.txt`, computed by script after the printout):** outside the 14 calls,
PR AUC calls more variants than macro-F1 does. Both seed sets add K on `kc2_80nan`, `vehicle_80nan`,
`pendigits_80nan` and `electricity_80nan`, and missing on `credit-g_40nan` and `kr-vs-kp_20nan`; E186's seeds also add
K on `biodeg_20nan`, E187's on `biodeg_80nan`, `electricity_40nan` and missing on `credit-g_60nan`, and drop
`credit-g_20nan` (K) and `credit-g_80nan` (missing) to no difference. At 80nan K is called better on 4 and 5 of the 7
variants by PR AUC, on none by macro-F1, so E187's beside observation that K's fill is better on none of the 80nan
variants does not hold under PR AUC. Some of the new K calls are small effects in tight intervals (`pendigits_20nan`
+0.004, `electricity_20nan` +0.004); no cause is claimed.

Run record: three runs of the cells, all exit 0, none failed. The first (14:50 to 15:24 GMT-3, default BLAS threads)
failed `--check` on 3 E186 rows; the second (15:26 to 15:54, one BLAS thread) reproduced E186 on every row and E187 on
all but one; E187's cells were rerun a third time with the default threads (15:55 to 16:09). The read used E186's
one-thread files and E187's third-run files, chosen by the registered macro-F1 check alone, with no PR AUC seen;
the other files are kept unread under `superseded/`. Only macro-F1 was compared across runs; the forest's PR AUC
across runs was not. Checks before the read: 156 files; macro-F1 equal to the studies' CSVs on all 18,720 rows; PR AUC
finite. The read ran once at 16:09 GMT-3 (exit 0, stderr empty); the printout below is unedited
(`/scratch2/diogoneiss/trident-2026-12-05-sliced-utility-prauc/e206_read.txt`).

```text
e186: 78/78 files
  macro-F1 against the study's CSVs: 10920 rows, 0 unmatched, 0 differ by more than 1e-12; PR AUC finite on every row: True
e187: 78/78 files
  macro-F1 against the study's CSVs: 7800 rows, 0 unmatched, 0 differ by more than 1e-12; PR AUC finite on every row: True

# E186 rescored (seeds 101/202/303), forest on each table's own rows unless stated

## PR AUC: K − missing per variant against E186's 14 macro-F1 calls (15 fold values, plain interval)
- E186 called K on 9: 9 repeat, 0 opposite [], no difference []
- E186 called missing on 5: 5 repeat, 0 opposite [], no difference []
- all 26: K 14, no difference 5, missing 7
- 14 of 14 repeat, 0 opposite -> replicated

## PR AUC: pooled over the 26 variants per (seed, fold), 15 replicates (NB: corrected)
- S − K: +0.0028 [+0.0013, +0.0043] (NB [-0.0006, +0.0063]) -> S
- K − missing: +0.0012 [-0.0006, +0.0030] (NB [-0.0029, +0.0054]) -> no difference
- S − missing: +0.0041 [+0.0020, +0.0061] (NB [-0.0006, +0.0087]) -> S
- naive − missing: -0.0092 [-0.0109, -0.0074] (NB [-0.0132, -0.0051]) -> missing
- levels: missing 0.7858, naive 0.7766, K 0.7870, S 0.7898, L 0.7859, LS 0.7868, truth 0.9044

## PR AUC per variant, K − missing (forest, own): mean [plain interval]
- kc2_20nan: -0.0060 [-0.0143, +0.0023] -> no difference
- kc2_40nan: +0.0038 [-0.0048, +0.0124] -> no difference
- kc2_80nan: +0.0549 [+0.0328, +0.0770] -> K
- vehicle_20nan: +0.0218 [+0.0129, +0.0307] -> K
- vehicle_40nan: +0.0281 [+0.0178, +0.0384] -> K
- vehicle_80nan: +0.0341 [+0.0152, +0.0530] -> K
- biodeg_20nan: +0.0117 [+0.0084, +0.0151] -> K
- biodeg_40nan: +0.0234 [+0.0129, +0.0338] -> K
- biodeg_80nan: +0.0173 [-0.0083, +0.0430] -> no difference
- credit-g_20nan: -0.0040 [-0.0145, +0.0066] -> no difference
- credit-g_40nan: -0.0382 [-0.0498, -0.0266] -> missing
- credit-g_60nan: -0.0477 [-0.0590, -0.0364] -> missing
- credit-g_80nan: -0.0234 [-0.0433, -0.0036] -> missing
- kr-vs-kp_20nan: -0.0370 [-0.0427, -0.0314] -> missing
- kr-vs-kp_40nan: -0.0657 [-0.0741, -0.0572] -> missing
- kr-vs-kp_60nan: -0.0957 [-0.1081, -0.0832] -> missing
- kr-vs-kp_80nan: -0.0535 [-0.0648, -0.0423] -> missing
- spambase_20nan: -0.0004 [-0.0021, +0.0012] -> no difference
- pendigits_20nan: +0.0042 [+0.0036, +0.0048] -> K
- pendigits_40nan: +0.0200 [+0.0181, +0.0219] -> K
- pendigits_60nan: +0.0506 [+0.0479, +0.0533] -> K
- pendigits_80nan: +0.0596 [+0.0550, +0.0642] -> K
- electricity_20nan: +0.0038 [+0.0029, +0.0047] -> K
- electricity_40nan: +0.0069 [+0.0049, +0.0090] -> K
- electricity_80nan: +0.0292 [+0.0269, +0.0315] -> K
- letter_20nan: +0.0340 [+0.0327, +0.0353] -> K

## Beside, PR AUC, logistic regression, own
- S − K: +0.0012 [-0.0005, +0.0029] (NB [-0.0027, +0.0051]) -> no difference
- K − missing: +0.0381 [+0.0359, +0.0402] (NB [+0.0331, +0.0430]) -> K
- S − missing: +0.0393 [+0.0372, +0.0414] (NB [+0.0344, +0.0441]) -> S

## Beside, PR AUC, forest fitted on the complete rows
- S − K: +0.0026 [+0.0010, +0.0043] (NB [-0.0011, +0.0064]) -> S
- K − missing: +0.0199 [+0.0182, +0.0215] (NB [+0.0161, +0.0236]) -> K
- S − missing: +0.0225 [+0.0210, +0.0240] (NB [+0.0191, +0.0259]) -> S

## Beside, PR AUC, logistic regression fitted on the complete rows
- S − K: +0.0018 [-0.0004, +0.0041] (NB [-0.0033, +0.0070]) -> no difference
- K − missing: +0.1023 [+0.0985, +0.1061] (NB [+0.0936, +0.1110]) -> K
- S − missing: +0.1041 [+0.1002, +0.1080] (NB [+0.0952, +0.1130]) -> S

## macro-F1 (the study's own, beside): K − missing per variant against E186's 14 macro-F1 calls (15 fold values, plain interval)
- E186 called K on 9: 9 repeat, 0 opposite [], no difference []
- E186 called missing on 5: 5 repeat, 0 opposite [], no difference []
- all 26: K 9, no difference 12, missing 5
- 14 of 14 repeat, 0 opposite -> replicated

## macro-F1 (the study's own, beside): pooled over the 26 variants per (seed, fold), 15 replicates (NB: corrected)
- S − K: +0.0035 [+0.0009, +0.0061] (NB [-0.0024, +0.0095]) -> S
- K − missing: +0.0033 [+0.0002, +0.0064] (NB [-0.0038, +0.0104]) -> K
- S − missing: +0.0068 [+0.0031, +0.0105] (NB [-0.0017, +0.0154]) -> S
- naive − missing: -0.0107 [-0.0136, -0.0077] (NB [-0.0175, -0.0039]) -> missing
- levels: missing 0.7140, naive 0.7033, K 0.7173, S 0.7208, L 0.7165, LS 0.7191, truth 0.8515

# E187 rescored (seeds 1717/8484/9595), forest on each table's own rows unless stated

## PR AUC: K − missing per variant against E186's 14 macro-F1 calls (15 fold values, plain interval)
- E186 called K on 9: 9 repeat, 0 opposite [], no difference []
- E186 called missing on 5: 4 repeat, 0 opposite [], no difference ['credit-g_80nan']
- all 26: K 15, no difference 5, missing 6
- 13 of 14 repeat, 0 opposite -> replicated

## PR AUC: pooled over the 26 variants per (seed, fold), 15 replicates (NB: corrected)
- S − K: -0.0018 [-0.0029, -0.0007] (NB [-0.0043, +0.0008]) -> K
- K − missing: +0.0021 [-0.0005, +0.0048] (NB [-0.0040, +0.0083]) -> no difference
- S − missing: +0.0004 [-0.0025, +0.0033] (NB [-0.0063, +0.0070]) -> no difference
- naive − missing: -0.0099 [-0.0121, -0.0076] (NB [-0.0150, -0.0048]) -> missing
- levels: missing 0.7864, naive 0.7765, K 0.7885, S 0.7868, truth 0.9046

## PR AUC per variant, K − missing (forest, own): mean [plain interval]
- kc2_20nan: -0.0078 [-0.0232, +0.0077] -> no difference
- kc2_40nan: -0.0006 [-0.0090, +0.0077] -> no difference
- kc2_80nan: +0.0301 [+0.0090, +0.0513] -> K
- vehicle_20nan: +0.0170 [+0.0080, +0.0260] -> K
- vehicle_40nan: +0.0284 [+0.0167, +0.0401] -> K
- vehicle_80nan: +0.0460 [+0.0277, +0.0643] -> K
- biodeg_20nan: +0.0085 [+0.0029, +0.0142] -> K
- biodeg_40nan: +0.0220 [+0.0159, +0.0280] -> K
- biodeg_80nan: +0.0215 [+0.0056, +0.0373] -> K
- credit-g_20nan: +0.0083 [-0.0055, +0.0221] -> no difference
- credit-g_40nan: -0.0527 [-0.0705, -0.0348] -> missing
- credit-g_60nan: -0.0373 [-0.0573, -0.0174] -> missing
- credit-g_80nan: +0.0078 [-0.0093, +0.0250] -> no difference
- kr-vs-kp_20nan: -0.0355 [-0.0432, -0.0279] -> missing
- kr-vs-kp_40nan: -0.0639 [-0.0711, -0.0568] -> missing
- kr-vs-kp_60nan: -0.0903 [-0.1009, -0.0798] -> missing
- kr-vs-kp_80nan: -0.0419 [-0.0488, -0.0351] -> missing
- spambase_20nan: -0.0007 [-0.0022, +0.0009] -> no difference
- pendigits_20nan: +0.0042 [+0.0036, +0.0048] -> K
- pendigits_40nan: +0.0193 [+0.0177, +0.0210] -> K
- pendigits_60nan: +0.0496 [+0.0450, +0.0543] -> K
- pendigits_80nan: +0.0533 [+0.0477, +0.0589] -> K
- electricity_20nan: +0.0037 [+0.0026, +0.0047] -> K
- electricity_40nan: +0.0065 [+0.0042, +0.0089] -> K
- electricity_80nan: +0.0264 [+0.0237, +0.0290] -> K
- letter_20nan: +0.0339 [+0.0330, +0.0348] -> K

## Beside, PR AUC, logistic regression, own
- S − K: -0.0005 [-0.0019, +0.0010] (NB [-0.0038, +0.0029]) -> no difference
- K − missing: +0.0388 [+0.0362, +0.0415] (NB [+0.0327, +0.0450]) -> K
- S − missing: +0.0384 [+0.0358, +0.0410] (NB [+0.0325, +0.0443]) -> S

## Beside, PR AUC, forest fitted on the complete rows
- S − K: +0.0009 [-0.0010, +0.0028] (NB [-0.0035, +0.0053]) -> no difference
- K − missing: +0.0209 [+0.0186, +0.0232] (NB [+0.0156, +0.0262]) -> K
- S − missing: +0.0218 [+0.0195, +0.0241] (NB [+0.0165, +0.0271]) -> S

## Beside, PR AUC, logistic regression fitted on the complete rows
- S − K: +0.0009 [-0.0009, +0.0027] (NB [-0.0031, +0.0050]) -> no difference
- K − missing: +0.1047 [+0.1020, +0.1075] (NB [+0.0984, +0.1110]) -> K
- S − missing: +0.1056 [+0.1032, +0.1081] (NB [+0.1000, +0.1112]) -> S

## macro-F1 (the study's own, beside): K − missing per variant against E186's 14 macro-F1 calls (15 fold values, plain interval)
- E186 called K on 9: 8 repeat, 0 opposite [], no difference ['electricity_40nan']
- E186 called missing on 5: 4 repeat, 0 opposite [], no difference ['credit-g_60nan']
- all 26: K 10, no difference 12, missing 4
- 12 of 14 repeat, 0 opposite -> replicated

## macro-F1 (the study's own, beside): pooled over the 26 variants per (seed, fold), 15 replicates (NB: corrected)
- S − K: +0.0018 [-0.0013, +0.0049] (NB [-0.0054, +0.0090]) -> no difference
- K − missing: +0.0036 [-0.0005, +0.0077] (NB [-0.0057, +0.0129]) -> no difference
- S − missing: +0.0054 [+0.0010, +0.0098] (NB [-0.0048, +0.0156]) -> S
- naive − missing: -0.0088 [-0.0113, -0.0062] (NB [-0.0145, -0.0030]) -> missing
- levels: missing 0.7142, naive 0.7054, K 0.7178, S 0.7195, truth 0.8521

## Call: the by-table split under PR AUC, E186's seeds replicated, E187's seeds replicated -> E206: holds
```

After the read (`e206_after_read.txt`, unedited):

```text
e186 macro-F1 call -> PR AUC call, where they differ:
  - kc2_80nan: no difference -> K
  - vehicle_80nan: no difference -> K
  - biodeg_20nan: no difference -> K
  - credit-g_40nan: no difference -> missing
  - kr-vs-kp_20nan: no difference -> missing
  - pendigits_80nan: no difference -> K
  - electricity_80nan: no difference -> K
  80nan (7): PR AUC K on 4 , macro-F1 K on 0
e187 macro-F1 call -> PR AUC call, where they differ:
  - kc2_80nan: no difference -> K
  - vehicle_80nan: no difference -> K
  - biodeg_80nan: no difference -> K
  - credit-g_20nan: K -> no difference
  - credit-g_40nan: no difference -> missing
  - credit-g_60nan: no difference -> missing
  - credit-g_80nan: missing -> no difference
  - kr-vs-kp_20nan: no difference -> missing
  - pendigits_80nan: no difference -> K
  - electricity_40nan: no difference -> K
  - electricity_80nan: no difference -> K
  80nan (7): PR AUC K on 5 , macro-F1 K on 0
```

## Decision (2026-12-07 21:24 GMT-3)

The user classes E206 complete ("Completo"): the one-BLAS-thread rerun came before any PR AUC was seen and left the rule unchanged.

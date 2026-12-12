# Does H's fill help a downstream forest more than leaving the gaps, and does E186's split by table hold at H? (E227; pre-registered 2026-12-12 09:12 GMT-3)

This ticket was written and committed before any fit. Nothing is trained: CPU only, on gorgona8, from files already
on its disk. The checks below ran before the commit and print no score (Notes).

- **Why:** E186 ([75](75-sliced-utility.md)) fitted a forest and logistic regression on each table with its gaps
  left missing, mean/mode-filled, filled by the decoder, and complete, on the 26 MCAR variants at seeds 101/202/303.
  Its decoder arm was K, the induced checkpoint, calibrated from 40nan (the default output then). It found K's fill
  more useful than the gaps left, pooled, small and fragile, with a split by table: filling helps on 9 variants
  (numerical tables) and hurts on 5 (`kr-vs-kp` 40 to 80nan, `credit-g` 60 to 80nan). H, the loss checkpoint with
  no calibration (ADR 0024 as amended on 2026-12-09), is the deployable readout; step 0b of the plan
  [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md) lists "F1 of H's fills against gaps left
  missing on the sliced grid (E174's ledgers)" as unread. The draft `sliced_h_report.py` (untracked until this
  commit) held it.
- **The user's decision (2026-12-12, about 08:44 GMT-3), verbatim: "quero fazer isso"**, in answer to the option "A
  parte downstream do sliced do passo 0b, que é a célula do E186 em H." That option was listed among GPU options by
  mistake: this study is CPU only (about 15 min, E186's clock); the user was told so before the commit.
- **Task:** T86 (state the imputation results on H), step 0b's downstream part. E226 (ticket
  [112](112-tabpfn-sliced-h.md)) read step 0b's sliced level; this ticket does not rescore `sw_score`.
- **Code:** `scripts/experiments/sliced_h_report.py` (the draft, cut to the downstream part and given the rule
  below): `--selftest`, `--checks`, `--jobs`, `fit <variant> <seed>` and `--read`. `fit` is E186's
  `sliced_utility.run` unchanged, with `sliced_utility._fill` pointed at E174's H ledger for the decoder arm (the
  fills `missing`, `naive`, `H`, `truth`; learners forest and logistic; protocols `own` and `complete`). Nothing under
  `src/`, `train.py`, `datasets/`, `pyproject.toml` or `uv.lock` changes, and no existing script changes. mypy
  strict and `--selftest` pass; a review workflow's 7 verified findings (selftest gaps and leftovers, none changing
  a result) are fixed (Notes).

## What is already seen (no score was read for this ticket)

- **E186's printout (ticket 75):** pooled F1(K) − F1(missing), forest, `own`, +0.0033 [+0.0002, +0.0064] (NB
  [−0.0038, +0.0104]) -> K, fragile; its 14 per-variant calls (9 K, 5 missing, 12 no difference); E187 (ticket 76)
  repeated the split on fresh seeds (12 of 14, none opposite); E206 (ticket 93) by PR AUC (14/14 and 13/14).
- **H and K are one trajectory on these cells** (`--checks`, below): H's runs (E174) and the K runs E186 read (E184,
  E185) have equal per-epoch losses and the same loss epoch; only the readout and K's calibration differ. So H's
  fill is K's model read at another epoch, uncalibrated; the expectation was written knowing E186's split.
- **E188 (ticket 77)** undid the calibration of K on the six core variants (`kr-vs-kp`, `credit-g` at 40 to
  80nan): on fresh seeds 2718/6464/7272 the forest moved by −0.0003 [−0.0047, +0.0041]; beside, on E76's runs at
  these seeds 101/202/303 (other trainings than E184/E185's), by −0.0046. H differs from K in the epoch as well, so
  E188 does not predict this read.
- **E208 (ticket 95)** fitted logistic regression and an MLP (E147's learners, not the forest) on H's fill of its own
  trainings, E147's 22 variants at seeds 5311/6823/7457, with H − TabPFN beside: other runs, other seeds, other
  learners and contrast.
- **E226 (ticket 112)** read H's `sw_score` on these ledgers; E174 (ticket 67) read H's `impute_score` here. No
  downstream fit on E174's H ledgers has been run or read.

## What this study is and is not (disclosures)

- **A second readout of E186's trainings, not a replication.** Same seeds, same trainings, same cells: a "holds" on
  call 2 says the split survives the change of readout, not that it repeats on new data. It is never pooled with
  E186, E187 or E206, and never called "replicated".
- **`biodeg` is a confirmation table (ADR 0026)** and three of the 26 variants are `biodeg`'s (one of E186's 14
  calls, `biodeg_40nan`). The calls keep E186's 26 variants so they stay comparable; the same lines without
  `biodeg` are printed beside, with no call.
- **H − K is printed with no call:** two readouts of one trajectory, and K's output is calibrated from 40nan.
- MCAR only; one seed set; two untuned learners; macro-F1 only. No default and no ADR change whatever the result.

## Hypothesis and expectation (the lead's guess, written before any fit)

- **Call 1:** H's fill is more useful to a forest than the gaps left, pooled (as K's was). Expectation: fill about
  40 (most of it fragile), no difference about 50, missing about 10.
- **Call 2:** E186's split by table holds at H. Expectation: holds about 65, partly about 30, does not hold about 5.

## Design and rule (fixed before any fit)

- **Cells:** E186's 26 MCAR variants × seeds 101/202/303 × five folds: 78 (variant, seed) files. Each row's gaps
  are filled from the fold in which it is a test row (E186's rule); the fills `missing`, `naive` (the fold's
  mean/mode), `H` (E174's ledger), `truth`.
- **Learners and protocols, E186's unchanged:** primary a random forest (500 trees, categories as ordinal codes) on
  each table's own rows (`own`); beside logistic regression and the `complete` protocol.
- **Call 1, E186's rule:** F1(H) − F1(missing), forest, `own`, pooled over the 26 variants per (seed, fold)
  replicate, 15 replicates, plain 95% t interval: above 0 **fill**, below 0 **missing**, otherwise **no difference**;
  the Nadeau–Bengio interval beside, and a call it does not share is labelled fragile.
- **Call 2, E187's thresholds (ticket 76):** per variant, F1(H) − F1(missing) by the plain interval on its 15 fold
  values (E186's per-variant call). Of E186's 14 calls (K on its 9, missing on its 5), H's fill **repeats** a call
  when it takes the same side, is **opposite** when it takes the other. **Holds** if at least 10 repeat and none is
  opposite; **does not hold** if fewer than 7 repeat or two or more are opposite; **partly** otherwise.
- **Beside, no call:** E186's whole printout with H in K's place (`sliced_utility.tally`: levels, by missingness
  level, logistic, `complete`, per variant); per variant the fold-pair rule with seed agreement, E186's K − missing
  and F1(H) − F1(K); the calls' lines without `biodeg` (23 variants, 13 of E186's calls).
- **What each call means, written now:**
  - Call 1 **fill**: at the deployable readout, filling with the decoder helps a forest on these tables pooled, as
    K's fill did; **no difference**: at H the pooled gain of filling is not shown; **missing**: at H, leaving the
    gaps serves a forest better pooled.
  - Call 2 **holds**: the by-table split (fill on numerical tables, leave on `kr-vs-kp` and `credit-g` at the higher
    levels) is the same at H; **partly** or **does not hold**: the split depends on the readout, and the per-variant
    lines say where.
- **Read once,** on gorgona8, when all 78 files are in: `--read`, which reruns the checks and refuses a partial set.

## Checks (no score)

`--checks` exits 0 only when: E174's 78 source parents are FINISHED (none running) and each run on disk is the
store's (fold table byte for byte), H (`loss`/`none` in tags, parameters and `hyperparameters.json`), host gorgona8,
patience 0, H the headline with no other readout, the ledger's cells counted equal to the run's; H's, E184/E185's K
and E181's Kc ledgers hold the same cells and truths, every gap with one ledger cell; H's run and E186's K run differ
only in the readout parameters, with equal per-epoch loss series and the same loss epoch on every kept fold (at
least one kept and one shared fold); E186's 78 files are whole and the per-variant rule on them gives ticket 75's
calls; and, for this study's fits, the forest rows of `missing`, `naive` and `truth` equal E186's on every row.

## Machines and schedule

gorgona8 only, CPU, BLAS at one thread (E186's logistic rows reproduce only so, ticket 93), six lanes; about 15 to 30
min. Both GPUs are not used.

## Notes

- **2026-12-12 09:12 GMT-3, before the commit (no score).** `--selftest` passed and mypy strict is clean. `--checks`
  (state `/scratch2/diogoneiss/trident-2026-12-12-sliced-utility-h`, empty) exit 0, stderr empty: 78 finished source
  parents (three FAILED `pendigits_20nan` parents of a lost first attempt, not read); 78 of 78 runs H on both sides;
  the ledgers hold E186's cells; the trajectory equal to E186's K run on 78 of 78 pairs, 156 of 156 kept folds at
  the K run's loss epoch, 115 shared kept folds equal fold by fold; ticket 75's calls reproduced on E186's files; 0
  of 78 fits. A review workflow (three dimensions, each finding verified adversarially) confirmed 7 findings, all
  selftest coverage or leftovers: the fragile branch of call 1 never tested, call 2's counting tested on one side
  only, the biodeg-less count and call 1's pooling not tied to E186's tally, the kept-fold check able to pass on
  nothing, dead code; all fixed, and the selftest now asserts call 1's interval against the tally's primary line.
- **2026-12-12 10:00 GMT-3, fits done, full checks (no score).** First cell `kc2_20nan` seed 101 fitted alone at 09:12 (20 s),
  then `--checks` exit 0: its forest rows of missing, naive and truth equal E186's on every row, logistic rows that
  differ 0. The other 77 on six detached lanes (BLAS one thread, forest four), 09:14 to 09:22, 77 exit 0, stderr
  empty. `--checks` on the 78 exit 0, stderr empty: "78 of 78 fits; their forest rows of missing, naive and truth
  equal E186's on every row; logistic rows that differ: 0", the other lines as at the commit.

## Outcome (2026-12-12 10:03 GMT-3): call 1 no difference, call 2 holds

Read once on gorgona8 (leader), launched 10:00 GMT-3 at `acb07c9` with `SLICED_H_STATE` set: exit 0, stderr empty,
stdout 125 lines, sha256 `4e5599b0d1a054770eb7169877cba6437bc9e21ec40c669e8d4c2010f84b8a5b`. The printout, unedited
(its hash is that of the block below):

```
store, hybrid-thesis-seeds-2026-11-10: 78 finished source parents, none running; not finished and not read: ['impute_pendigits_20nan_20261111_003846 FAILED', 'impute_pendigits_20nan_20261111_003846 FAILED', 'impute_pendigits_20nan_20261111_003846 FAILED']
runs: 78 cells, one finished run directory each, its fold table the store parent's byte for byte, five folds; decode_checkpoint loss and decode_calibration none in the tags, the parameters and hyperparameters.json; host gorgona8; H is the headline (impute/induced/impute_score), no other readout in the fold table; each fold ledger's induced cells counted equal to the run's n_num_cells and n_cat_cells
cells: on all 78 cells the H ledgers, E184/E185's K ledgers and E181's Kc ledgers hold the same (row, column) cells and truths in every fold, and every gap of the table has one ledger cell (sliced_utility._tables)
trajectory against the K run E186 read: on 78 of 78 pairs the parameters differ in at most ['DECODE_CALIBRATION', 'DECODE_CHECKPOINT', 'DECODE_SW_WEIGHT', 'TRAIN_ROWS'], both runs train every decode epoch (patience 0), and the store's mean and 95% bounds over the five folds of ['pretrain/train_loss', 'pretrain/val_loss', 'decode/train_loss', 'decode/val_loss'] are equal at every epoch; on the 115 kept folds both runs share those four series are equal fold by fold; on 156 of 156 of H's kept folds the epoch of its lowest validation loss is the K run's decode/loss_checkpoint_epoch. In the K runs the loss epoch equals the induced epoch on 7 of 390 folds
recorded files: E186's 78 downstream files (141 lines each); the read's per-variant rule on E186's own files reproduces ticket 75's calls (K on its 9 variants, missing on its 5, no difference on 12)
this study's files under /scratch2/diogoneiss/trident-2026-12-12-sliced-utility-h: 78 of 78 fits; their forest rows of missing, naive and truth equal E186's on every row; logistic rows that differ: 0
## Downstream utility of the sliced selector (E227: H, the loss checkpoint with no calibration): macro-F1 on the test folds of 26 MCAR variants, seeds 101/202/303; a difference is pooled over the variants per (seed, fold) replicate, 15 replicates, plain 95% t interval (NB: corrected)
Primary, forest fitted on each table's own rows, F1(H) − F1(missing): -0.0016 [-0.0063, +0.0031] (NB [-0.0124, +0.0092]) -> no difference
  beside, F1(naive) − F1(missing): -0.0107 [-0.0136, -0.0077] (NB [-0.0175, -0.0039]) -> missing
  beside, F1(truth) − F1(missing): +0.1375 [+0.1327, +0.1422] (NB [+0.1266, +0.1484]) -> truth
Levels (forest, own): missing 0.7140, naive 0.7033, H 0.7123, truth 0.8515

### By missingness level (forest, own)
- 20nan (9 variants): missing 0.8096, naive 0.8054, H 0.8211, truth 0.8635
  - F1(H) − F1(missing): +0.0115 [+0.0075, +0.0154] (NB [+0.0024, +0.0206]) -> H
- 40nan (7 variants): missing 0.7425, naive 0.7328, H 0.7499, truth 0.8365
  - F1(H) − F1(missing): +0.0074 [-0.0004, +0.0152] (NB [-0.0105, +0.0253]) -> no difference
- 60nan (3 variants): missing 0.6758, naive 0.6497, H 0.6666, truth 0.8833
  - F1(H) − F1(missing): -0.0092 [-0.0191, +0.0008] (NB [-0.0319, +0.0136]) -> no difference
- 80nan (7 variants): missing 0.5788, naive 0.5656, H 0.5546, truth 0.8372
  - F1(H) − F1(missing): -0.0242 [-0.0350, -0.0134] (NB [-0.0490, +0.0006]) -> missing

### Beside: logistic regression, own (a gap is the mean with an indicator, or its own category)
- F1(H) − F1(missing): +0.0330 [+0.0307, +0.0353] (NB [+0.0277, +0.0383]) -> H
- Levels: missing 0.6722, naive 0.6588, H 0.7052, truth 0.8226

### Beside: forest fitted on the complete rows, scored on each table's test fold
- F1(H) − F1(missing): +0.0428 [+0.0386, +0.0470] (NB [+0.0331, +0.0524]) -> H
- Levels: missing 0.6777, naive 0.6183, H 0.7204, truth 0.8515

### Beside: logistic regression fitted on the complete rows
- F1(H) − F1(missing): +0.1168 [+0.1116, +0.1220] (NB [+0.1048, +0.1287]) -> H
- Levels: missing 0.5839, naive 0.5852, H 0.7007, truth 0.8226

### Per variant (forest, own), 15 fold values a variant
- kc2_20nan: missing 0.7096, naive 0.7079, H 0.7030, truth 0.7093
  - F1(H) − F1(missing): -0.0066 [-0.0280, +0.0148] (NB [-0.0559, +0.0427]) -> no difference
- kc2_40nan: missing 0.7195, naive 0.7067, H 0.6974, truth 0.7056
  - F1(H) − F1(missing): -0.0220 [-0.0474, +0.0033] (NB [-0.0803, +0.0362]) -> no difference
- kc2_80nan: missing 0.6988, naive 0.7080, H 0.6974, truth 0.7128
  - F1(H) − F1(missing): -0.0014 [-0.0245, +0.0217] (NB [-0.0546, +0.0518]) -> no difference
- vehicle_20nan: missing 0.6976, naive 0.6894, H 0.7241, truth 0.7387
  - F1(H) − F1(missing): +0.0265 [+0.0137, +0.0394] (NB [-0.0030, +0.0561]) -> H
- vehicle_40nan: missing 0.6530, naive 0.6403, H 0.6784, truth 0.7404
  - F1(H) − F1(missing): +0.0254 [+0.0075, +0.0432] (NB [-0.0157, +0.0664]) -> H
- vehicle_80nan: missing 0.4410, naive 0.4416, H 0.4173, truth 0.7397
  - F1(H) − F1(missing): -0.0237 [-0.0358, -0.0117] (NB [-0.0514, +0.0040]) -> missing
- biodeg_20nan: missing 0.8360, naive 0.8334, H 0.8490, truth 0.8510
  - F1(H) − F1(missing): +0.0130 [-0.0011, +0.0271] (NB [-0.0194, +0.0453]) -> no difference
- biodeg_40nan: missing 0.7976, naive 0.7895, H 0.8228, truth 0.8508
  - F1(H) − F1(missing): +0.0252 [+0.0104, +0.0400] (NB [-0.0088, +0.0593]) -> H
- biodeg_80nan: missing 0.6728, naive 0.6519, H 0.6405, truth 0.8508
  - F1(H) − F1(missing): -0.0322 [-0.0815, +0.0170] (NB [-0.1454, +0.0809]) -> no difference
- credit-g_20nan: missing 0.5784, naive 0.5935, H 0.5911, truth 0.6677
  - F1(H) − F1(missing): +0.0127 [-0.0075, +0.0328] (NB [-0.0336, +0.0590]) -> no difference
- credit-g_40nan: missing 0.5495, naive 0.5853, H 0.5522, truth 0.6699
  - F1(H) − F1(missing): +0.0027 [-0.0210, +0.0265] (NB [-0.0519, +0.0574]) -> no difference
- credit-g_60nan: missing 0.5322, naive 0.5252, H 0.5134, truth 0.6668
  - F1(H) − F1(missing): -0.0187 [-0.0448, +0.0073] (NB [-0.0787, +0.0412]) -> no difference
- credit-g_80nan: missing 0.5389, naive 0.4980, H 0.4795, truth 0.6682
  - F1(H) − F1(missing): -0.0594 [-0.0823, -0.0365] (NB [-0.1121, -0.0067]) -> missing
- kr-vs-kp_20nan: missing 0.8932, naive 0.8770, H 0.8892, truth 0.9910
  - F1(H) − F1(missing): -0.0040 [-0.0098, +0.0018] (NB [-0.0174, +0.0093]) -> no difference
- kr-vs-kp_40nan: missing 0.8130, naive 0.7730, H 0.7906, truth 0.9910
  - F1(H) − F1(missing): -0.0223 [-0.0319, -0.0128] (NB [-0.0443, -0.0003]) -> missing
- kr-vs-kp_60nan: missing 0.7114, naive 0.6770, H 0.6514, truth 0.9910
  - F1(H) − F1(missing): -0.0600 [-0.0726, -0.0474] (NB [-0.0890, -0.0311]) -> missing
- kr-vs-kp_80nan: missing 0.6040, naive 0.5887, H 0.5614, truth 0.9910
  - F1(H) − F1(missing): -0.0426 [-0.0541, -0.0311] (NB [-0.0690, -0.0162]) -> missing
- spambase_20nan: missing 0.9225, naive 0.9190, H 0.9213, truth 0.9506
  - F1(H) − F1(missing): -0.0012 [-0.0048, +0.0023] (NB [-0.0095, +0.0070]) -> no difference
- pendigits_20nan: missing 0.9682, naive 0.9602, H 0.9826, truth 0.9919
  - F1(H) − F1(missing): +0.0145 [+0.0126, +0.0163] (NB [+0.0103, +0.0186]) -> H
- pendigits_40nan: missing 0.9103, naive 0.8873, H 0.9513, truth 0.9920
  - F1(H) − F1(missing): +0.0409 [+0.0367, +0.0452] (NB [+0.0312, +0.0507]) -> H
- pendigits_60nan: missing 0.7837, naive 0.7468, H 0.8350, truth 0.9920
  - F1(H) − F1(missing): +0.0513 [+0.0457, +0.0569] (NB [+0.0385, +0.0642]) -> H
- pendigits_80nan: missing 0.5030, naive 0.4797, H 0.4942, truth 0.9919
  - F1(H) − F1(missing): -0.0088 [-0.0148, -0.0028] (NB [-0.0225, +0.0050]) -> missing
- electricity_20nan: missing 0.8230, naive 0.8191, H 0.8299, truth 0.9062
  - F1(H) − F1(missing): +0.0069 [+0.0051, +0.0088] (NB [+0.0027, +0.0112]) -> H
- electricity_40nan: missing 0.7547, naive 0.7472, H 0.7565, truth 0.9061
  - F1(H) − F1(missing): +0.0018 [-0.0006, +0.0043] (NB [-0.0038, +0.0074]) -> no difference
- electricity_80nan: missing 0.5932, naive 0.5909, H 0.5920, truth 0.9062
  - F1(H) − F1(missing): -0.0012 [-0.0065, +0.0040] (NB [-0.0133, +0.0108]) -> no difference
- letter_20nan: missing 0.8580, naive 0.8489, H 0.8993, truth 0.9651
  - F1(H) − F1(missing): +0.0413 [+0.0389, +0.0438] (NB [+0.0357, +0.0470]) -> H
Variants, F1(H) − F1(missing): H 8, no difference 12, missing 6

### E227, per variant (forest, own): the call on F1(H) − F1(missing) by E186's rule; beside, the fold-pair rule with seed agreement, E186's K on its own files, and H − K with no call (two readouts of one trajectory; K's output is calibrated from 40nan)
- kc2_20nan: no difference; fold pairs with seed agreement: no call; E186's K − missing: no difference; F1(H) − F1(K) +0.0018 [-0.0136, +0.0172] (NB [-0.0336, +0.0372])
- kc2_40nan: no difference; fold pairs with seed agreement: no call; E186's K − missing: no difference; F1(H) − F1(K) -0.0140 [-0.0285, +0.0005] (NB [-0.0474, +0.0193])
- kc2_80nan: no difference; fold pairs with seed agreement: no call; E186's K − missing: no difference; F1(H) − F1(K) -0.0086 [-0.0315, +0.0143] (NB [-0.0613, +0.0440])
- vehicle_20nan: H (fragile: the corrected interval includes 0); fold pairs with seed agreement: H better; E186's K − missing: K; F1(H) − F1(K) +0.0004 [-0.0081, +0.0088] (NB [-0.0191, +0.0198])
- vehicle_40nan: H (fragile: the corrected interval includes 0); fold pairs with seed agreement: H better; E186's K − missing: K; F1(H) − F1(K) -0.0037 [-0.0118, +0.0044] (NB [-0.0223, +0.0149])
- vehicle_80nan: missing (fragile: the corrected interval includes 0); fold pairs with seed agreement: H worse; E186's K − missing: no difference; F1(H) − F1(K) -0.0273 [-0.0488, -0.0057] (NB [-0.0769, +0.0223])
- biodeg_20nan: no difference; fold pairs with seed agreement: no call; E186's K − missing: no difference; F1(H) − F1(K) +0.0039 [-0.0032, +0.0110] (NB [-0.0124, +0.0202])
- biodeg_40nan: H (fragile: the corrected interval includes 0); fold pairs with seed agreement: H better; E186's K − missing: K; F1(H) − F1(K) -0.0017 [-0.0101, +0.0067] (NB [-0.0211, +0.0177])
- biodeg_80nan: no difference; fold pairs with seed agreement: no call; E186's K − missing: no difference; F1(H) − F1(K) -0.0286 [-0.0864, +0.0291] (NB [-0.1615, +0.1042])
- credit-g_20nan: no difference; fold pairs with seed agreement: no call; E186's K − missing: no difference; F1(H) − F1(K) -0.0038 [-0.0203, +0.0128] (NB [-0.0418, +0.0343])
- credit-g_40nan: no difference; fold pairs with seed agreement: no call; E186's K − missing: no difference; F1(H) − F1(K) -0.0126 [-0.0316, +0.0064] (NB [-0.0562, +0.0311])
- credit-g_60nan: no difference; fold pairs with seed agreement: no call; E186's K − missing: missing; F1(H) − F1(K) +0.0205 [-0.0081, +0.0492] (NB [-0.0454, +0.0864])
- credit-g_80nan: missing; fold pairs with seed agreement: H worse; E186's K − missing: missing; F1(H) − F1(K) +0.0037 [-0.0113, +0.0187] (NB [-0.0308, +0.0382])
- kr-vs-kp_20nan: no difference; fold pairs with seed agreement: no call; E186's K − missing: no difference; F1(H) − F1(K) -0.0022 [-0.0083, +0.0038] (NB [-0.0161, +0.0116])
- kr-vs-kp_40nan: missing; fold pairs with seed agreement: H worse; E186's K − missing: missing; F1(H) − F1(K) -0.0042 [-0.0123, +0.0040] (NB [-0.0229, +0.0146])
- kr-vs-kp_60nan: missing; fold pairs with seed agreement: H worse; E186's K − missing: missing; F1(H) − F1(K) -0.0170 [-0.0284, -0.0057] (NB [-0.0431, +0.0090])
- kr-vs-kp_80nan: missing; fold pairs with seed agreement: H worse; E186's K − missing: missing; F1(H) − F1(K) -0.0146 [-0.0299, +0.0007] (NB [-0.0498, +0.0206])
- spambase_20nan: no difference; fold pairs with seed agreement: no call; E186's K − missing: no difference; F1(H) − F1(K) -0.0003 [-0.0036, +0.0029] (NB [-0.0078, +0.0071])
- pendigits_20nan: H; fold pairs with seed agreement: H better; E186's K − missing: K; F1(H) − F1(K) -0.0006 [-0.0012, +0.0000] (NB [-0.0019, +0.0008])
- pendigits_40nan: H; fold pairs with seed agreement: H better; E186's K − missing: K; F1(H) − F1(K) -0.0022 [-0.0035, -0.0009] (NB [-0.0052, +0.0008])
- pendigits_60nan: H; fold pairs with seed agreement: H better; E186's K − missing: K; F1(H) − F1(K) -0.0054 [-0.0088, -0.0020] (NB [-0.0132, +0.0024])
- pendigits_80nan: missing (fragile: the corrected interval includes 0); fold pairs with seed agreement: H worse; E186's K − missing: no difference; F1(H) − F1(K) -0.0084 [-0.0149, -0.0019] (NB [-0.0234, +0.0065])
- electricity_20nan: H; fold pairs with seed agreement: H better; E186's K − missing: K; F1(H) − F1(K) +0.0005 [-0.0006, +0.0017] (NB [-0.0021, +0.0032])
- electricity_40nan: no difference; fold pairs with seed agreement: no call; E186's K − missing: K; F1(H) − F1(K) -0.0021 [-0.0040, -0.0002] (NB [-0.0065, +0.0023])
- electricity_80nan: no difference; fold pairs with seed agreement: no call; E186's K − missing: no difference; F1(H) − F1(K) -0.0017 [-0.0065, +0.0031] (NB [-0.0128, +0.0094])
- letter_20nan: H; fold pairs with seed agreement: H better; E186's K − missing: K; F1(H) − F1(K) +0.0005 [-0.0005, +0.0016] (NB [-0.0019, +0.0029])
Variants, F1(H) − F1(missing): H 8, no difference 12, missing 6; fold pairs with seed agreement: better 8 / no difference 12 / worse 6 (fold-pair t, seed agreement)
Variants, F1(E186's K) − F1(missing): K 9, no difference 12, missing 5; fold pairs with seed agreement: better 9 / no difference 12 / worse 5 (fold-pair t, seed agreement)
Of the 9 variants E186 called K: H's fill takes the same side on 8, the opposite on [], no difference on ['electricity_40nan']
Of the 5 variants E186 called missing: H's fill takes the same side on 4, the opposite on [], no difference on ['credit-g_60nan']
Calls on variants E186 left at no difference: ['vehicle_80nan (missing)', 'pendigits_80nan (missing)']

CALL 1, pooled F1(H) − F1(missing), forest, own, 26 variants, 15 replicates: -0.0016 [-0.0063, +0.0031] (NB [-0.0124, +0.0092]) -> no difference
CALL 2, the by-table split, of E186's 14 calls: H's fill repeats 12, opposite 0, no difference 2 -> holds (holds: at least 10 repeat and none opposite; does not hold: fewer than 7 repeat or two or more opposite)
Beside, no call, without biodeg (23 variants): pooled F1(H) − F1(missing) -0.0021 [-0.0056, +0.0015] (NB [-0.0102, +0.0061]); of E186's 13 calls on them, H's fill repeats 11, opposite 0, no difference 2
```

- **Call 1: no difference** (expectation: no difference about 50). Pooled F1(H) − F1(missing), forest, `own`,
  −0.0016 [−0.0063, +0.0031] (NB [−0.0124, +0.0092]). As written before the read: at H the pooled gain of filling
  is not shown. E186's K, beside as printed, was +0.0033 [+0.0002, +0.0064], K, fragile; the two are not differenced.
- **Call 2: holds** (expectation: holds about 65). Of E186's 14 per-variant calls, H's fill repeats 12, takes the
  opposite of none, and leaves 2 at no difference (`electricity_40nan`, `credit-g_60nan`). Three of the 12 repeats
  are fragile by the corrected interval (`vehicle_20nan`, `vehicle_40nan`, `biodeg_40nan`). The split by table is
  the same at H: the fill helps on `pendigits` 20 to 60nan, `letter_20nan`, `vehicle` 20/40nan, `electricity_20nan`
  and `biodeg_40nan`, and leaving the gaps is better on `kr-vs-kp` 40 to 80nan and `credit-g_80nan`. This is a second
  readout of E186's trainings, not a replication.
- **Outside the rule, as printed:** `vehicle_80nan` and `pendigits_80nan`, at no difference in E186, read "missing"
  here, both fragile.
- **Without `biodeg`, beside:** pooled −0.0021 [−0.0056, +0.0015]; 11 of E186's 13 calls repeat, none opposite.
- **Beside, no sentence:** the by-level lines (the levels hold different tables, as ticket 75's correction says),
  logistic regression (its `missing` arm is a naive fill with indicators) and the `complete` protocol, and the
  per-variant H − K intervals (two readouts of one trajectory).
- No default and no ADR change. Step 0b's sliced grid is now read (E226's level and this downstream part); the
  other 0b blocks stay open.

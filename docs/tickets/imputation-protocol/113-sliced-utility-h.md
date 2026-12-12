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

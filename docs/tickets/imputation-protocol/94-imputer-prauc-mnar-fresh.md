# Under MNAR, by downstream PR AUC, is TRIDENT's fill ahead of TabPFN's on fresh seeds? (E207; pre-registered 2026-12-05 17:48 GMT-3)

This ticket was written and committed before the study's first cell. The smoke cells below ran on seed 42 (a seed
E147 and E205 already used), wrote to a scratch directory, and printed no PR AUC.

- **Why:** E205 ([92](92-imputer-prauc-tabpfn.md)) found TRIDENT's fill (arm A) lower than TabPFN's by downstream PR AUC
  under MCAR and MAR, and had **no verdict under MNAR** (+0.0044 [−0.0016, +0.0104], 60 pairs, seeds +0.0018, −0.0003,
  +0.0116). This study reruns that arm on three new seeds.
- **The user's go:** 2026-12-05, "rode", on the proposal "repetir o MNAR do E205 em seeds novos ... umas 2 horas de GPU".
- **Code:** `imputer_prauc_mnar.py` (new: `--lanes`, `--units`, `--check`, `--tally`); E147's cell wrapper
  `imputer_utility_cells.py train` and `imputer_utility.run` with groups `trident` and `tabpfn`, both unchanged.

## Design (fixed before the first cell)

- **Variants:** E147's four MNAR variants, `spambase`, `vehicle`, `biodeg` and `kc2` at `probit_60nan`. `biodeg` is a
  confirmation table (ADR 0026, table roles); nothing here is tuned.
- **Seeds:** 1717, 8484, 9595, none of them used by E147 or E205. Five folds.
- **Cells (GPU):** E145's two arms through `imputer_utility_cells.py train`, the checkout's default imputation run with
  `--decode_calibration none`, five fold ledgers each; arm A keeps the checkpoint by `impute_score`, arm B by
  `dist_score`. **Arm B is trained only because the `trident` group asserts its ledger exists**; it is not read.
  24 cells (4 × 3 × 2), driven from `--lanes 4` only (four lanes, two per card, both arms of a pair in one lane), not
  from the wrapper's `--todo`, which lists other seeds and variants.
- **Downstream units:** `imputer_utility.run`, groups `tabpfn` (TabPFN v2 refitted on each fold's training rows, GPU)
  and `trident` (arms A and B, the mean/mode fill, the truth), 24 units. Environment copied from E205's medusa1 lane:
  `.venv/bin/python` (with the `tabpfn` extra), `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=IMPUTER_THREADS=4`.
  Learners as E205: logistic regression and the MLP, `complete` the primary, `own` beside.
- **Machine:** medusa1 for everything (gorgona8's GPU is down: driver and library version mismatch). One machine per
  pair (ADR 0035). State `/scratch/diogoneiss/trident-2026-12-05-mnar-fresh`; the CSVs are copied back to
  `/scratch2/diogoneiss/trident-2026-12-05-mnar-fresh` for the read.

## Measures and rule, fixed now (`imputer_prauc_mnar.py --tally`)

- **PR AUC** as in E203 and E205: macro one-vs-rest average precision over the test fold's classes, averaged over the
  two learners, `complete` protocol.
- **Primary, E207's 60 pairs alone:** TRIDENT A − TabPFN over (variant, seed, fold), the project's rule (95% t
  interval of the pooled pairs, every seed's mean on the same side). **One call:** TRIDENT higher, lower, or no
  verdict. No equivalence margin is fixed, so a no verdict does not read "equal".
- **Beside, no call:** macro-F1 on the same fits; PR AUC with the learner fitted on each imputer's own rows; per-variant
  means; mean PR AUC by imputer.
- **Meaning, fixed now:**
  - *TRIDENT higher:* on fresh seeds TRIDENT's fill is ahead of TabPFN's under MNAR by downstream PR AUC, where E205 had
    no verdict; a sentence must name both studies (one call, one no verdict), not "replicated".
  - *TRIDENT lower:* TabPFN's fill is ahead under MNAR too on these seeds; with E205, TRIDENT is never ahead of TabPFN by
    this measure under any of the three mechanisms.
  - *No verdict:* the MNAR comparison stays unsettled on six seeds; nothing is claimed either way.
  - No default and no ADR changes in any case.
- **Checks before the read, no score (`--check`):** 24 units present; 25 rows per (variant, seed); `trident_A` and
  `tabpfn` present; PR AUC finite on their rows. Every cell has five ledgers. A missing or short unit stops the read.

## What it cannot say

- **Seen scores:** E205's MNAR result (+0.0044, no verdict) was read and is the reason this arm was chosen. The two
  seed sets are **not pooled** for any call.
- **Power:** E205's interval half-width on 60 pairs was about 0.006; a gap of E205's size would again give no verdict.
  More seeds would be a cost change needing the user's go before the read.
- TRIDENT's cells are trained on today's checkout. Against E147's cells (2026-11-05) the smoke cell's resolved
  hyperparameters are equal but for two keys added since, both off (`DECODE_SW_WEIGHT` 0.0, `TRAIN_ROWS` 0), and its
  five ledgers hold the same (row, column, actual) cells.
- Nothing was tuned for PR AUC. Four variants, one level (60nan), one MNAR family (probit).

## Fallback

- A cell or unit that fails is rerun from the start with a dated note. If medusa1 stops, nothing moves to gorgona8
  while its GPU is down; the study waits, with a dated note.

## Smoke cells (scratch directory `/scratch/diogoneiss/e207-smoke`, seed 42, arm A, no PR AUC)

- 2026-12-05 17:34 GMT-3, medusa1 (code at 4bb6b9d), one cell per card at the same time:
  - `kc2_probit_60nan` on card 1: 2.5 min; five ledgers, `CELL_DONE`, no traceback. Against E147's
    `kc2_probit_60nan_s42_A`: `hyperparameters.json` equal but for the two keys above; the five ledgers hold the same
    (row, column, actual) cells (1,476, 1,496, 1,425, 1,412, 1,413).
  - `spambase_probit_60nan` on card 0: 12.9 min; five ledgers, no traceback.
- **Cost (estimate from these):** three lanes carry a spambase pair (A and B, about 26 min on a card alone), two lanes
  share each card, so the cells should take about 1 h; the 24 downstream units (E205 ran 132 in 40 min) about 15 min.
  About 1 to 1.5 h in all, within the 2 h proposed.

## Notes

- **2026-12-06 00:51 GMT-3, the cells stalled; stopped and relaunched (no PR AUC seen, no ledger read).** From 17:48 the four
  cell lanes kept medusa1's 64 cores full (about 15 cores per process, load about 125) with both GPUs at 0%. Each
  fold's pre-training and decoding ran at the smoke cell's pace (about 35 s and 65 s), but a cell then stalled after
  decoding: `spambase_probit_60nan` seed 1717 arm A wrote fold 1's ledger at 22:42, folds 2 and 3 five minutes apart,
  and nothing more by 00:49. Four cells had finished (`biodeg` 1717 and `kc2` 8484, both arms, five ledgers each); four
  were unfinished. Read as thread oversubscription: each process starts its OpenMP/BLAS pools at the machine's 64
  threads (not shown otherwise). At 00:50 the chain and the four running cells were stopped; the unfinished cells'
  directories moved to `superseded/` unread. `chain2.sh` reruns the remaining 20 cells from the start with
  `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=12` per cell and keeps the four finished ones; the downstream
  units are unchanged. Cells, variants, seeds, measures and rule are unchanged.

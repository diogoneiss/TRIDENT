# Is the occlusion map faithful on H, the deployable model? E78's and E88's designs read at H (E228; pre-registered 2026-12-12 10:20 GMT-3)

This ticket was written and committed before the study's first cell. One off-record smoke ran before the commit (two
cells, Notes). All 66 cells train fresh on gorgona8.

- **Why:** the interpretability results (T38) were all measured on K, the induced checkpoint: E78 (ticket
  [01](01-occlusion-map.md), 40nan MCAR: faithful on 9 of 9, synthetic AUROC 0.979), E79 (60nan), E85 (20 and 80nan)
  and E88 (ticket [06](06-occlusion-map-mechanisms.md), MNAR and MAR at 60nan: faithful on 11 of 12). Ticket 01 says
  "K only… H is not read. A claim from this study says K". ADR 0024 as amended on 2026-12-09 makes H, the loss
  checkpoint with no calibration, the headline of every claim, and its decision 2 already required H off MCAR, which
  is E88's case. The H replication plan ([2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md)) had no
  step for the map.
- **The user's decision (2026-12-12, about 09:59 GMT-3), label verbatim: "1 na gorgona8, 2 na medusa1
  (Recomendado)".** Option 1 read: "Mapa de oclusão em H: o capítulo de interpretabilidade (E78/E88 …) foi medido só
  em K; refazer os blocos do E78 e do E88 em H, 66 células, ~7 h na gorgona8." Option 2 is E229 (its own ticket).
  E79 and E85 are not in this study.
- **Task:** T38 (interpretability), T86 (the results on H).
- **Code:** `scripts/experiments/occlusion_map.py` gains `--study e228a` (E78's cells) and `--study e228b` (E88's
  cells), each with its own tag and state: the runs take ADR 0024's recipe (`--decode_checkpoint loss
  --decode_calibration none --score_induced_checkpoint --score_calibrated`, so K and KC are logged beside), drop
  `--score_remask` (E78's spread, never read), and write each fold's mapped test fill (`ledger_fold_<k>.csv`);
  `--check-h` shows that fill equal to the run's own fold ledger, H's fill, cell by cell. The tally's synthetic floor
  reads the study's readout (H here, K for the earlier modes). `run_occlusion_queue.sh` gains the two states;
  `occlusion_h_chain.sh` (new) runs block a then block b, four queues each. The earlier modes are unchanged:
  `--tally` in the default and `--study e88` modes prints, line for line, the printouts published in tickets 01 and
  06 (39 and 38 lines; the only other line is a numpy warning). mypy strict passes. Nothing under `src/`, `train.py`, `datasets/`, `pyproject.toml` or `uv.lock` changes.

## What is already seen (no score of this study was read)

- E78's and E88's printouts on K (tickets 01 and 06), including every variant's D and the synthetic AUROC.
- **The two smoke cells (Notes) printed their runs' `impute_score` at H, KC, K and K calibrated** (`kc2_40nan`
  seed 707 and `credit-g_40nan` seed 101, both cells of block a, MLflow off, a scratch directory). Their occlusion
  and deletion files were not opened. The primary measure here is D, not `impute_score`. The smoke wrote these two
  cells' baselines to the checkout's baseline cache (`results/baseline_cache/`), so the study's two cells hit it
  (a cached refit is bit-equal, E218).

## What this study is and is not (disclosures)

- **Fresh trainings, not second readouts.** E78 to E88 ran on torch 2.5.1, before 2026-10-28; these run on 2.11.0
  with the H recipe. The tally's "K against the earlier run" line is informational.
- **H against K is not a test here.** The calls are H's counts by the earlier rules; K's counts are printed beside
  from tickets 01 and 06, never differenced or pooled.
- **"Today's default" is not E78's configuration on every table.** On `pendigits_40nan` and `letter_40nan` it is
  now P600 and the bigger encoder (ADR 0036 and ADR 0037, both after E78), so on those two K's counts beside differ
  in configuration as well as readout and torch, and the map's attention averages over four layers there. Block b's
  12 variants (`biodeg`, `vehicle`, `kc2`, `spambase`, `credit-g` under probit or `marf`) hold no `pendigits` or
  `letter` variant.
- `biodeg` is in block a (E78's set): it is read, as in E78, and nothing is chosen from it (ADR 0026).
- MCAR at 40nan (block a) and E84's MNAR and MAR variants at 60nan (block b) only. No default and no ADR change.

## Hypothesis and expectation (the lead's guess, written before the first cell)

- Block a: the map is faithful on H at 40nan (supported), and the synthetic gate recovers the blocks. Expectation:
  supported about 80, mixed 15, refuted 5; gate yes about 85.
- Block b: the map is faithful on H under MNAR and MAR at 60nan. Expectation: supported about 65, mixed 30, refuted
  5 (H's earlier epochs and the 60nan level could thin D).

## Design and rule (fixed before the first cell; E78's and E88's, word for word but for the readout)

- **Block a (`occlusion-h-40nan-2026-12-12`, 30 cells):** `synthblock_40nan` and the six confirmation tables'
  40nan at seeds 707/808/909, `kr-vs-kp`, `spambase`, `credit-g` 40nan at 101/202/303 (E78's `SEEDS`).
- **Block b (`occlusion-h-mechanisms-2026-12-12`, 36 cells):** E84's
  12 shifted variants at 60nan (`spread_mechanisms.SHIFTED`), seeds 101/202/303.
- **Per cell:** today's default imputation configuration, five folds, the H recipe above. After each fold's decode
  stage the run's own model, H, is read in place (E78's code): the occlusion map on validation and test, deletion of
  the top 3 (and 1) sources by the validation map against 3 (and 1) drawn at random (20 draws), and the training
  split's |Spearman|.
- **B (primary), per real variant:** D = mean over targets of (top-k error − random-k error) / base error, per fold;
  `report_common.verdict` over the seeds; **faithful** if the 95% t interval lies above the 1% SESOI and every
  seed's mean is above 0; **not faithful** if it lies below the SESOI; otherwise inconclusive.
  - Block a: **supported** if faithful on 7 or more of 9 and not faithful on none; **refuted** if faithful on 4 or
    fewer; **mixed** otherwise (E78's).
  - Block b: **supported** if faithful on 10 or more of 12 and not faithful on none; **refuted** if faithful on 5
    or fewer; **mixed** otherwise (E88's).
- **C (gate, block a only):** on `synthblock_40nan`, the mean over the 12 block columns of the AUROC of the test
  map for in-block sources; recovers the blocks if its interval lies above 0.8 and every seed is above it;
  inconclusive if H is not below the mean/mode fill on the synthetic table.
- **Beside, no call:** D top 1, seed stability, attention and |Spearman| against the map, top sources, K's counts
  from tickets 01 and 06.
- **What each call means, written now:**
  - **Supported:** the thesis can say the occlusion map is faithful to the deployable decoder (H) at 40nan MCAR
    (block a) or under MNAR and MAR at 60nan (block b); with block a's gate, it also recovers known structure.
  - **Mixed or refuted:** the map is not used as an explanation of H in that setting; the tables where it fails
    are named, and K's claim stays K's.
- **Read once** per block on gorgona8 after its 30 or 36 cells: `--check-h` (all cells, must pass) then `--tally`.

## Checks (no score)

`--check-h`: one finished parent per cell, five folds, and every fold's `ledger_fold_<k>.csv` equal to the run's
`imputation_fold_<k>_cells.csv` (induced population) on the same (row, column) cells, numbers within 1e-5 in scaled
units and categories exactly. Each queue logs every cell done or FAILED; a failed cell reruns alone, unchanged.

## Frozen until the chain logs "chain end"

`scripts/experiments/occlusion_map.py`, `run_occlusion_queue.sh`, `occlusion_h_chain.sh`, `report_common.py`,
`spread_mechanisms.py`, `src/`, `train.py`, `datasets/`, `pyproject.toml`, `uv.lock` and the promoted hyperparameter
files: no commit touches them while a cell can start. E229's code is new files only.

## Machines and schedule

gorgona8 only (its RTX 3090 Ti), four queues, block a then block b; about 4 to 5 h and 3 h from E78's and E88's
clocks (4 h 13 min and 2 h 42 min), so about 7 to 8 h.

## Notes

- **2026-12-12 10:05 to 10:17 GMT-3, smoke before the commit (off-record).** `kc2_40nan` seed 707 through `train`
  with the e228a mode, MLflow off, state `/scratch2/diogoneiss/e228-smoke`: exit 0 in 5 min 16 s; resolved `DECODE_CHECKPOINT loss`,
  `DECODE_CALIBRATION none`, `DECODE_PATIENCE 0`; the fold table holds the headline and the three readouts beside;
  on 5 of 5 folds the mapped test fill (856 to 895 cells) equals the run's induced ledger on the same cells (numbers
  within 1e-5, categories exactly), so the map is read on H. The cell's `CELL_DONE` line printed its four
  `impute_score` readouts (disclosed above). kc2 has no categorical column, so a second cell, `credit-g_40nan`
  seed 101 (13 categorical columns), ran the same way: on 5 of 5 folds the mapped fill equals the run's ledger on
  1577 to 1625 cells, 1025 to 1050 of them categorical, exactly. `check_h` was rewritten after the smoke to read the
  ledgers from the cell's run directory (they are not MLflow artifacts), shown to be the store parent's run by its
  fold table byte for byte, and to refuse a partial set unless `--partial`.
- **Review before the commit.** A review workflow (three dimensions, each finding verified adversarially) found
  that the model read in place is H and the recipe reaches the run, and confirmed two minor findings, both fixed:
  the cell log's "resolved" line printed the configuration without the H recipe (now passed through), and a STOP in
  block b's state could not be written before block b started (the chain now creates both states and stops before
  block b when block a's STOP is there).
- **2026-12-12 10:20 GMT-3, launched (no score).** Commit 36f2266 pushed; `occlusion_h_chain.sh` from gorgona8 at
  10:20:53, block a's four queues started 10:20 to 10:21 (first cells `electricity_40nan` 707/808/909 and
  `letter_40nan` 707); the card at 2,420 MiB and 100%. The store holds 4 RUNNING source parents under
  `occlusion-h-40nan-2026-12-12`, host gorgona8, `loss`/`none`; the cell log's resolved line shows `DECODE_CHECKPOINT
  loss`, `DECODE_CALIBRATION none` and, on `letter_40nan`, 4 layers.
- **2026-12-12 11:48 GMT-3, first cell (no score).** `letter_40nan` seed 707 done 11:46 (86 min, four cells on the card).
  `--study e228a --check-h --partial` exit 0, stderr empty: "1 of 30 cells … finished (partial); on each, one finished
  run directory whose fold table is the store parent's byte for byte, decode_checkpoint loss, and every fold's mapped
  test fill equal to the run's induced ledger cell by cell …: the map is read on H". The queues' `progress.log` lines
  carry each cell's `CELL_DONE` scores, so it is read only by its first 80 characters until the read.
- **Amendment (2026-12-13 21:25 GMT-3): gorgona8 lost mid-block a (no score read).** gorgona8 stopped answering on
  2026-12-12 at about 12:14 GMT-3. In the leader's last copy (11:57 GMT-3) one cell of block a had finished
  (`letter_40nan` seed 707, 11:36) and four were training (`electricity_40nan` seeds 707, 808, 909 since 10:21;
  `letter_40nan` seed 808 since 11:48). The study's state and ledgers live on gorgona8's disk only, so what happened
  after 11:57 is unknown until it answers. medusa1 now leads (epoch 6). The cells cannot move to medusa1 (another GPU
  model than the recording one). Not relaunched; no change to design, seeds or rule.
- **Correction (2026-12-14 00:25 GMT-3).** The amendment above is wrong where it says "The cells cannot move to
  medusa1 (another GPU model than the recording one)". E228's cells are fresh trainings, not second readouts (this
  ticket, "Fresh trainings, not second readouts"); the tally's K line against the earlier runs is informational
  (`occlusion_map.py`, the `reproduced` line). Moving the study to medusa1 would need the user's go, a new tag and
  new state paths (the code writes under `/scratch2`), and all 66 cells retrained there. Nothing launched.
- **Amendment (2026-12-14 00:48 GMT-3): the study moves to medusa1, all 66 cells retrained there (no score read).**
  The user's go, verbatim: "ok, faça o 1 a 4. dou o ok para mover o e228 pra ca" (2026-12-14, about 00:45 GMT-3).
  - **The gorgona8 attempt is abandoned and never read.** Every run under the tags `occlusion-h-40nan-2026-12-12` and
    `occlusion-h-mechanisms-2026-12-12`, including any that arrives with the reconcile and the one cell finished at
    11:36 on 2026-12-12 (`letter_40nan` seed 707), is not counted, read or skipped as done. gorgona8 led its own
    store, so its queues may have kept training after it lost the network; when it answers, its a state's `STOP` is
    touched before anything else.
  - **New tags and states:** `occlusion-h-40nan-2026-12-14` and `occlusion-h-mechanisms-2026-12-14`, states
    `/scratch/diogoneiss/trident-2026-12-14-occlusion-h-a` and `-b`. New files only, so the freeze above holds:
    `scripts/experiments/occlusion_h_medusa.py` (calls `occlusion_map.py`'s `--study e228a|e228b` mode unchanged, with
    the new tag and state) and `run_occlusion_h_medusa_queue.sh` (`run_occlusion_queue.sh` with that runner and state,
    logging to medusa1's own store, which leads). The queue no longer copies the `CELL_DONE` line, which carries
    scores, into `progress.log`.
  - **Machines and schedule:** medusa1's two RTX 5090, block a on card 0 and block b on card 1, four queues each, in
    parallel; about 4.5 to 5.5 h at the 3090 Ti's pace, the 5090's unmeasured. The read, once per block, runs on
    medusa1 with the wrapper: `--check-h` (all cells, must pass), then `--tally`.
  - **Disclosed:** the informational "K against the earlier run" line now also crosses GPU models (RTX 5090 against
    the earlier runs' 3090 Ti), beside torch 2.11.0 against 2.5.1. The baseline cache is keyed by host, so medusa1
    fits its own baselines (time only). The two gorgona8 smoke cells' and the abandoned cell's `CELL_DONE` scores
    were printed in their logs and never read.
  - **Smoke on medusa1 before this commit (off-record, MLflow off, scratch states `/scratch/diogoneiss/e228m-smoke-a`
    and `-b`):** `kc2_40nan` seed 707 (block a, card 0) and
    `kc2_probit_60nan` seed 101 (block b, card 1) through the wrapper's `train`, together, 00:46 to 00:48 GMT-3: exit 0,
    no traceback, one `CELL_DONE` line each (not read); resolved `DECODE_CHECKPOINT loss`, `DECODE_CALIBRATION none`,
    `DECODE_PATIENCE 0`; the four files a fold under `attribution/`; on 5 of 5 folds of each the mapped test fill
    equals the run's induced ledger on the same cells (856 to 895 and 1288 to 1336 cells, largest difference 0.0).
    `--todo` deals 30 and 36 cells over four queues a block; mypy strict clean, `bash -n` on the queue.
  - No change to the cells, seeds, recipe or rule.
- **2026-12-14 00:50 GMT-3, launched (no score).** Commit 3fe40fa pushed; eight queues from 00:49 GMT-3, block a's
  four on card 0 (first cells `electricity_40nan` 707/808/909 and `letter_40nan` 707), block b's four on card 1
  (`spambase_marf_60nan` 101/202/303, `spambase_probit_60nan` 101); the store holds 4 RUNNING parents under each new
  tag. The amendment's stamp was first written as 01:10, ahead of the clock, and is corrected to 00:48.

## Outcome, block b (2026-12-14 02:44 GMT-3, read once on medusa1): supported

Block b's 36 cells finished between 00:49 and 02:43 GMT-3 on card 1, none failed. The frozen paths are unchanged
since 3fe40fa. `occlusion_h_medusa.py b --check-h` exit 0: "36 of 36 cells of occlusion-h-mechanisms-2026-12-14
finished; on each, one finished run directory whose fold table is the store parent's byte for byte, decode_checkpoint
loss, and every fold's mapped test fill equal to the run's induced ledger cell by cell (numbers within 1e-5 in scaled
units, 18000 categorical cells exactly): the map is read on H". Then `--tally`, exit 0; the unedited printout is
`/scratch/diogoneiss/trident-2026-12-14-occlusion-h-b/tally.txt`.

- **Primary (B): faithful on 11 of 12, not faithful on none → supported** (E88's rule: 10 or more and none not
  faithful).
  - Faithful, D top 3: `vehicle_marf` +0.437, `biodeg_marf` +0.294, `vehicle_probit` +0.275, `biodeg_probit0p25`
    +0.124, `biodeg_probit` +0.098, `biodeg_probit1p0` +0.084, `biodeg_probit2p0` +0.062, `kc2_marf` +0.060,
    `spambase_marf` +0.040, `spambase_probit` +0.023, `credit-g_marf` +0.023 (all at 60nan).
  - Inconclusive: `kc2_probit_60nan`, −0.001 [−0.020, +0.018], seeds of both signs (D top 1 not faithful, −0.004).
- **Beside:** on `biodeg`'s probit family D is +0.124 at slope 0.25, +0.084 at 1.0 and +0.062 at 2.0 (`probit`, the
  default slope, +0.098), falling with the slope as at K; and MAR's D is above its table's probit D on `biodeg`, `vehicle`, `kc2` and `spambase`;
  seed stability 0.68 to 0.92. K's counts (E88, ticket 06): faithful on 11 of 12, `kc2_probit` inconclusive, the same
  pattern. The informational K line: largest fold difference 8.26e-02 over 36 cells (fresh trainings, other GPU model
  and torch).

**Reading.** The occlusion map is faithful to the deployable decoder (H) under MNAR and MAR at 60nan on 11 of the 12
shifted variants, as it was to K; the thesis can say so for block b's setting. `kc2_probit_60nan` stays
inconclusive at H as at K. Block a is still training (card 0); the study's Outcome closes after its read.

## Outcome, block a (2026-12-14 03:37 GMT-3, read once on medusa1): supported

Block a's 30 cells finished between 00:49 and 03:37 GMT-3 on card 0, none failed; the frozen paths unchanged since
3fe40fa. `occlusion_h_medusa.py a --check-h` exit 0: "30 of 30 cells of occlusion-h-40nan-2026-12-14 finished; on
each, one finished run directory whose fold table is the store parent's byte for byte, decode_checkpoint loss, and
every fold's mapped test fill equal to the run's induced ledger cell by cell (numbers within 1e-5 in scaled units,
218799 categorical cells exactly): the map is read on H". Then `--tally`, exit 0; the unedited printout is
`/scratch/diogoneiss/trident-2026-12-14-occlusion-h-a/tally.txt` (two numpy warnings on all-categorical
`kr-vs-kp`, whose |Spearman| line is undefined, beside only).

- **Gate C, `synthblock_40nan`:** AUROC of the test map for in-block sources 0.968 [0.956, 0.981], seeds 0.968,
  0.965, 0.972, every seed above 0.8; H 0.7260 against the mean/mode fill's 1.0000 → recovers the blocks (K, E78:
  0.979).
- **Primary (B): faithful on 8 of 9, not faithful on none → supported** (E78's rule: 7 or more and none not faithful).
  - Faithful, D top 3: `vehicle` +0.387, `kr-vs-kp` +0.273, `pendigits` +0.267, `biodeg` +0.257, `letter` +0.215,
    `electricity` +0.205, `spambase` +0.077, `credit-g` +0.066 (all 40nan).
  - Inconclusive: `kc2_40nan`, +0.008 [−0.007, +0.022], every seed above 0 but the interval reaching below the SESOI.
- **Beside:** K's counts (E78, ticket 01): faithful on 9 of 9, so `kc2_40nan` moves from faithful to inconclusive at
  H. Seed stability 0.73 (`kc2`) to 0.997; attention against occlusion 0.60 to 0.94. The informational K line:
  largest fold difference 8.35e-02 over 27 cells.

**Reading.** At 40nan MCAR the occlusion map is faithful to H on 8 of the 9 real tables and recovers the synthetic
blocks; the thesis can say both of the deployable decoder. `kc2_40nan`, faithful at K, is inconclusive at H.

## Outcome (2026-12-14 03:37 GMT-3): supported on both blocks

Block a supported (8 of 9, gate C passed), block b supported (11 of 12). With the abandoned gorgona8 attempt never
read, this is the whole study. The occlusion map's faithfulness, read on K in E78 and E88, holds on H, the deployable
model, at 40nan MCAR and at 60nan under MNAR and MAR; the two `kc2` variants are the exceptions (`kc2_40nan`
inconclusive at H only, `kc2_probit_60nan` inconclusive at both). No default and no ADR change.

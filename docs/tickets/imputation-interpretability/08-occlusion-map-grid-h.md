# Does the occlusion map hold on H at 20nan and 80nan? E85's design read at H (E233; pre-registered 2026-12-14 11:55 GMT-3)

This ticket was written and committed before the study's first cell. One off-record smoke ran before the commit
(Notes). All 60 cells train fresh on medusa1.

- **Why:** E228 (ticket [07](07-occlusion-map-h.md)) put the map on H at 40nan MCAR (faithful on 8 of 9) and at
  60nan off MCAR (11 of 12). The grid's two ends, E85 (ticket [05](05-occlusion-map-grid.md): 20nan supported, 8 of
  9; 80nan refuted, 4 of 9), are still K only, so the thesis's per-rate claim ("20 to 60nan, MCAR") is K's at 20nan.
  E79 (60nan MCAR) is not in this study either.
- **The user's go (2026-12-14):** after the lead wrote "ainda há candidatos, como o mapa de oclusão em H a 20 e
  80nan", the user answered "Ok, rode" (about 11:33 GMT-3); with both cards held by another user's job, the lead
  offered "1. Faço o pré-registro agora … e deixo as filas armadas, esperando as placas liberarem" and the user
  answered "sim, siga" (about 11:40 GMT-3).
- **Task:** T38 (interpretability), T86 (the results on H).
- **Code, new files only:** `scripts/experiments/occlusion_h_grid.py` sets `occlusion_map.py`'s E85 cells
  (`_use_grid`, unchanged) and then E228's H readout, ledger and recipe (as `_use_h` does), with this study's tag
  `occlusion-h-grid-2026-12-14`, state `/scratch/diogoneiss/trident-2026-12-14-occlusion-h-grid` and eight queues;
  `run_occlusion_h_grid_queue.sh` is E228's medusa1 queue with that runner and state (logs to medusa1's own store,
  no `CELL_DONE` line in `progress.log`); `e233_wait_and_launch.sh` waits until both cards hold no compute process
  for 10 consecutive minutes, then starts the eight queues, four a card. Nothing under `src/`, `train.py`,
  `datasets/`, `pyproject.toml` or `uv.lock` changes, and `occlusion_map.py` is unchanged.

## What is already seen (no score of this study was read)

- E85's printouts on K (ticket 05) and E228's on H (ticket 07).
- **The smoke cell (Notes) printed its run's `impute_score` at H, KC, K and K calibrated** in its log (`kc2_80nan`
  seed 707, CPU, MLflow off, a scratch directory); not read. Its occlusion and deletion files were not opened. The
  primary measure here is D, not `impute_score`. The smoke wrote this cell's baselines to the checkout's baseline
  cache, so the study's cell hits it (a cached refit is bit-equal, E218).

## What this study is and is not (disclosures)

- **Fresh trainings, not second readouts.** E85 ran on gorgona8's RTX 3090 Ti; these run on medusa1's RTX 5090 with
  the H recipe. The tally's "K against the earlier run" line is informational.
- **H against K is not a test here.** The calls are H's counts by E85's rule; K's counts are printed beside from
  ticket 05, never differenced or pooled.
- **"Today's default" is not E85's configuration on every table:** where ADR 0036 and ADR 0037 changed
  `pendigits` and `letter` after E85, K's counts beside differ in configuration as well as readout, GPU and torch.
  The cell log's resolved line records each cell's configuration.
- `biodeg` is in the set (E85's): it is read, as in E85, and nothing is chosen from it (ADR 0026).
- MCAR at 20nan and 80nan only. No default and no ADR change.

## Hypothesis and expectation (the lead's guess, written before the first cell)

- 20nan: the map is faithful on H (supported), and the synthetic gate recovers the blocks. Expectation: supported
  about 75, mixed 20, refuted 5; gate yes about 85.
- 80nan: K's refutation repeats on H. Expectation: refuted about 55, mixed 35, supported 10 (H's earlier epochs
  could thin D further, or a less overfit decoder could lean more on its sources).

## Design and rule (fixed before the first cell; E85's, word for word but for the readout)

- **Cells (`occlusion-h-grid-2026-12-14`, 60):** E85's `SEEDS`: the nine real tables at 20nan at 101/202/303;
  `pendigits`, `letter`, `electricity`, `vehicle`, `biodeg`, `kc2` at 80nan at 707/808/909 and `kr-vs-kp`,
  `spambase`, `credit-g` at 80nan at 101/202/303; `synthblock` at 707/808/909 at both rates.
- **Per cell:** today's default imputation configuration, five folds, ADR 0024's recipe (`--decode_checkpoint loss
  --decode_calibration none --score_induced_checkpoint --score_calibrated`, K and KC logged beside), no
  `--score_remask`. After each fold's decode stage the run's own model, H, is read in place (E78's code): the
  occlusion map on validation and test, deletion of the top 3 (and 1) sources by the validation map against 3 (and
  1) drawn at random (20 draws), and the training split's |Spearman|; the mapped test fill is written beside.
- **B (primary), per real variant:** D = mean over targets of (top-k error − random-k error) / base error, per fold;
  `report_common.verdict` over the seeds; **faithful** if the 95% t interval lies above the 1% SESOI and every
  seed's mean is above 0; **not faithful** if it lies below the SESOI; otherwise inconclusive. **Per rate, on its
  own:** supported if faithful on 7 or more of 9 and not faithful on none; refuted if faithful on 4 or fewer; mixed
  otherwise.
- **C (gate, per rate):** on `synthblock_<rate>`, the mean over the 12 block columns of the AUROC of the test map
  for in-block sources; recovers the blocks if its interval lies above 0.8 and every seed is above it; inconclusive
  if H is not below the mean/mode fill on the synthetic table.
- **E85's thin-support note holds:** a target needs 10 cells; a variant with no usable target reads inconclusive.
- **Beside, no call:** D top 1, seed stability, attention and |Spearman| against the map, top sources, K's counts
  from ticket 05.
- **What each call means, written now:**
  - **Supported at 20nan:** the thesis's "20 to 60nan" claim is stated on H at 20nan too (with E228 at 40nan; 60nan
    MCAR stays K's, E79).
  - **Refuted at 80nan:** the 80nan limit is H's as well as K's; the tables where it fails are named.
  - **Any other call:** the map is not used as an explanation of H at that rate; K's claim stays K's.
- **Read once** on medusa1 after all 60 cells: `occlusion_h_grid.py --check-h` (all cells, must pass), then `--tally`.

## Checks (no score)

`--check-h`: one finished parent per cell, five folds, and every fold's mapped test fill equal to the run's
induced ledger on the same (row, column) cells, numbers within 1e-5 in scaled units and categories exactly. Each
queue logs every cell done or FAILED; a failed cell reruns alone, unchanged.

## Frozen until all eight queues log "queue complete"

`scripts/experiments/occlusion_map.py`, `occlusion_h_grid.py`, `run_occlusion_h_grid_queue.sh`,
`e233_wait_and_launch.sh`, `report_common.py`, `src/`, `train.py`, `datasets/`, `pyproject.toml`, `uv.lock` and
the promoted hyperparameter files: no commit touches them while a cell can start.

## Machines and schedule

medusa1's two RTX 5090, four queues a card, started by the watcher when both cards are free: at 11:33 GMT-3 both
were held by another user's job (a vLLM server across both cards, from a queue that itself waits for free cards),
so the start time is unknown. About 3 to 4 h once started, from E228's 66 cells in 3 h 16 min on the same eight
queues. medusa1 leads (epoch 6); gorgona8 does not answer.

## Notes

- **2026-12-14 11:44 to 11:54 GMT-3, smoke before the commit (off-record).** `kc2_80nan` seed 707 through
  `occlusion_h_grid.py train` with `E233_SMOKE=1`, MLflow off, on the CPU (`CUDA_VISIBLE_DEVICES=""`, both cards
  held), state `/scratch/diogoneiss/e233-smoke`: exit 0, one `CELL_DONE` line (not read); resolved
  `DECODE_CHECKPOINT loss`, `DECODE_CALIBRATION none`, `DECODE_PATIENCE 0`; the four files a fold under
  `attribution/`; on 5 of 5 folds the mapped test fill equals the run's induced ledger on the same cells (1728 to
  1786 cells, largest difference 0.0), so the map is read on H. `--todo 1..8` deals 60 cells; mypy strict clean on
  the runner, `bash -n` on both shell files. The CPU smoke proves the plumbing only; the study's cells run on the
  cards.
- **Amendment (2026-12-15 08:12 GMT-3): the watcher launches at the first gap (no score; no cell had started).** From
  11:55 GMT-3 on 2026-12-14 to 08:11 GMT-3 on 2026-12-15 the other user's queue held both cards, job after job, never
  10 minutes free. The user, verbatim: "nao precisa esperar 10min de placas livres! assim que o processo dele parar
  por uns momentos pode lançar". `e233_wait_and_launch.sh` gains `POLL` (seconds between checks, default 60, so the
  default run is unchanged); the watcher is restarted with `QUIET=1 POLL=5`: it launches the eight queues the first
  time a 5-second check sees both cards with no compute process. Disclosed: if the other user's next job starts in
  the same gap, the two share the cards, and a cell that runs out of memory logs FAILED and is rerun alone,
  unchanged. No change to cells, seeds, recipe or rule.

## Outcome (2026-12-15 15:31 GMT-3, read once on medusa1): 20nan supported, 80nan refuted

All 60 cells finished between 09:20 and 15:17 GMT-3 on 2026-12-15, none failed. Since ddaf00e the frozen paths are
unchanged but for the watcher's `POLL` (the amendment at 2921a2c). `occlusion_h_grid.py --check-h` exit 0: "60 of 60
cells of occlusion-h-grid-2026-12-14 finished; on each, one finished run directory whose fold table is the store
parent's byte for byte, decode_checkpoint loss, and every fold's mapped test fill equal to the run's induced ledger
cell by cell (numbers within 1e-5 in scaled units, 547104 categorical cells exactly): the map is read on H". Then
`--tally`, exit 0 (stderr only numpy's "Mean of empty slice" on `kr-vs-kp`, which has no numerical pair); the
unedited printout is `/scratch/diogoneiss/trident-2026-12-14-occlusion-h-grid/tally.txt`, its `--check-h` line
`check_h.txt` beside it.

- **20nan: faithful on 9 of 9, not faithful on none → supported** (E85's rule per rate).
  - D top 3: `kr-vs-kp` +0.863, `vehicle` +0.403, `biodeg` +0.347, `pendigits` +0.322, `electricity` +0.249,
    `letter` +0.237, `spambase` +0.105, `credit-g` +0.091, `kc2` +0.050 [+0.018, +0.082] (seeds +0.073, +0.032,
    +0.045).
  - **Gate C at 20nan: recovers the blocks**, AUROC 0.991 [0.984, 0.998], every seed above 0.98; H 0.646 against
    `mean_mode` 1.000.
- **80nan: faithful on 4 of 9 → refuted.**
  - Faithful: `pendigits` +0.087, `letter` +0.069, `electricity` +0.053, `vehicle` +0.020 [+0.011, +0.029].
  - Not faithful: `spambase` −0.030, `kc2` −0.017, `credit-g` −0.011, `biodeg` −0.010.
  - Inconclusive: `kr-vs-kp` +0.012 [+0.009, +0.016] (seeds +0.008 to +0.015, the lower bound below the 1% SESOI).
  - **Gate C at 80nan: recovers the blocks**, AUROC 0.840 [0.814, 0.866], every seed above 0.8; H 0.940 against
    `mean_mode` 1.000.
- **K beside (E85, ticket 05), never differenced:** 20nan faithful on 8 of 9 (`kc2` inconclusive, +0.016), AUROC
  0.994; 80nan faithful on 4 of 9 with the same four not faithful and `kr-vs-kp` inconclusive (+0.008), AUROC 0.853.
- **Informational K line:** largest fold difference 1.76e-01 over 54 cells. The printout's parenthesis ("torch 2.11.0,
  the earlier ones on 2.5.1") is the reader's fixed text and is wrong for E85, which already ran on 2.11.0; here the
  cells differ from E85's by GPU model (RTX 5090 against 3090 Ti), the H recipe and, on `pendigits` and `letter`,
  today's configuration.

**Reading.** On H the map's per-rate pattern is K's: faithful at 20nan (now on all nine tables, `kc2` included) and
refuted at 80nan on the same four tables, with the synthetic blocks recovered at both rates. With E228 (40nan), the
thesis can state the map's faithfulness on H at 20 and 40nan MCAR; 60nan MCAR is E234's (running). The 80nan limit
is H's as well as K's. No default and no ADR change.


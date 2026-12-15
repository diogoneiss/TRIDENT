# Does the occlusion map hold on H at 60nan MCAR? E79's design read at H (E234; pre-registered 2026-12-15 11:31 GMT-3)

This ticket was written and committed before the study's first cell. One off-record smoke ran before the commit
(Notes). All 30 cells train fresh on medusa1, chained after E233.

- **Why:** with E228 (40nan MCAR, 60nan off MCAR) and E233 (20nan and 80nan, ticket
  [08](08-occlusion-map-grid-h.md), running), E79 (ticket [02](02-occlusion-map-60nan.md): 60nan MCAR, supported at
  the bar, 7 of 9) is the one rate of the map's MCAR grid still read on K only, so the thesis's "20 to 60nan" claim
  would be K's at 60nan.
- **The user's go (2026-12-15):** asked "você tem coisas pra rodar depois disso? encadeado em sequência pra não
  perdermos as gpus" (about 11:00 GMT-3), the lead proposed "E234: o E79 (mapa de oclusão a 60nan, MCAR) lido em H …
  pré-registro o E234 agora e deixo uma corrente pronta"; the user answered "sim" (about 11:15 GMT-3).
- **Task:** T38 (interpretability), T86 (the results on H).
- **Code, new files only:** `scripts/experiments/occlusion_h_sixty.py` sets `occlusion_map.py`'s E79 cells
  (`_use_sixty`, unchanged) and then E228's H readout, ledger and recipe, as E233's runner does, with this study's tag
  `occlusion-h-60nan-2026-12-15`, state `/scratch/diogoneiss/trident-2026-12-15-occlusion-h-60` and eight queues;
  `run_occlusion_h_sixty_queue.sh` is E233's queue with that runner and state; `e234_after_e233.sh` waits until
  E233's eight queues have ended and none runs, then starts E234's eight, four a card. Nothing under `src/`,
  `train.py`, `datasets/`, `pyproject.toml` or `uv.lock` changes, and neither `occlusion_map.py` nor E233's files.

## What is already seen (no score of this study was read)

- E79's printout on K (ticket 02), E228's on H (ticket 07). E233's cells are running and none of its scores is read.
- **The smoke cell (Notes) printed its run's `impute_score` at H, KC, K and K calibrated** in its log (`kc2_60nan`
  seed 101, MLflow off, a scratch directory); not read. Its occlusion and deletion files were not opened. The primary
  measure here is D, not `impute_score`. The smoke wrote this cell's baselines to the checkout's baseline cache, so
  the study's cell hits it (a cached refit is bit-equal, E218).

## What this study is and is not (disclosures)

- **Fresh trainings, not second readouts.** E79 ran on gorgona8's RTX 3090 Ti on torch 2.5.1; these run on
  medusa1's RTX 5090 on 2.11.0 with the H recipe. The tally's "K against the earlier run" line is informational.
- **H against K is not a test here.** The calls are H's counts by E79's rule; K's counts are printed beside from
  ticket 02, never differenced or pooled.
- **"Today's default" is not E79's configuration on every table:** where ADR 0036 and ADR 0037 changed `pendigits`
  and `letter` after E79, K's counts beside differ in configuration as well as readout, GPU and torch. The cell log's
  resolved line records each cell's configuration.
- `biodeg` is in the set (E79's): it is read, as in E79, and nothing is chosen from it (ADR 0026).
- MCAR at 60nan only. No default and no ADR change.

## Hypothesis and expectation (the lead's guess, written before the first cell)

The map is faithful on H at 60nan MCAR (supported), and the synthetic gate recovers the blocks. Expectation:
supported about 55, mixed 40, refuted 5 (E79 was exactly at the bar, kc2 and credit-g inconclusive); gate yes about
80.

## Design and rule (fixed before the first cell; E79's, word for word but for the readout)

- **Cells (`occlusion-h-60nan-2026-12-15`, 30):** E79's `SEEDS`: `synthblock_60nan`, `pendigits`, `letter` and
  `electricity` at 707/808/909; `vehicle`, `biodeg`, `kc2`, `kr-vs-kp`, `spambase` and `credit-g` at 101/202/303.
- **Per cell:** today's default imputation configuration, five folds, ADR 0024's recipe (`--decode_checkpoint loss
  --decode_calibration none --score_induced_checkpoint --score_calibrated`, K and KC logged beside), no
  `--score_remask`. After each fold's decode stage the run's own model, H, is read in place (E78's code), the mapped
  test fill written beside.
- **B (primary), per real variant:** D = mean over targets of (top-k error − random-k error) / base error, per fold;
  `report_common.verdict` over the seeds; **faithful** if the 95% t interval lies above the 1% SESOI and every
  seed's mean is above 0; **not faithful** if it lies below the SESOI; otherwise inconclusive. **Supported** if
  faithful on 7 or more of 9 and not faithful on none; **refuted** if faithful on 4 or fewer; **mixed** otherwise.
- **C (gate):** on `synthblock_60nan`, the mean over the 12 block columns of the AUROC of the test map for in-block
  sources; recovers the blocks if its interval lies above 0.8 and every seed is above it; inconclusive if H is not
  below the mean/mode fill on the synthetic table.
- **Beside, no call:** D top 1, seed stability, attention and |Spearman| against the map, top sources, K's counts
  from ticket 02.
- **What each call means, written now:**
  - **Supported:** with E228 at 40nan and E233 at 20nan (if supported there), the thesis states the map's
    faithfulness on H as "20 to 60nan, MCAR".
  - **Mixed or refuted:** the H claim stops below 60nan; the tables where it fails are named; K's claim stays K's.
- **Read once** on medusa1 after all 30 cells: `occlusion_h_sixty.py --check-h` (all cells, must pass), then
  `--tally`. E233 is read on its own, never pooled with this.

## Checks (no score)

`--check-h`: one finished parent per cell, five folds, and every fold's mapped test fill equal to the run's induced
ledger on the same (row, column) cells, numbers within 1e-5 in scaled units and categories exactly. Each queue logs
every cell done or FAILED; a failed cell reruns alone, unchanged.

## Frozen until all eight queues log "queue complete"

`scripts/experiments/occlusion_map.py`, `occlusion_h_sixty.py`, `run_occlusion_h_sixty_queue.sh`,
`e234_after_e233.sh`, `report_common.py`, `src/`, `train.py`, `datasets/`, `pyproject.toml`, `uv.lock` and the
promoted hyperparameter files: no commit touches them while a cell can start. (E233's freeze covers its own files.)

## Machines and schedule

medusa1's two RTX 5090, four queues a card, started by the chain as soon as E233's queues end (E233 started 09:19
GMT-3 and had 17 of 60 cells at 10:29). About 1.5 to 2 h after that, from E79's 30 cells in 4 h 11 min on four
3090 Ti queues and E228's pace on the 5090. medusa1 leads (epoch 6); gorgona8 does not answer.

## Notes

- **2026-12-15 11:17 to 11:31 GMT-3, smoke before the commit (off-record).** `kc2_60nan` seed 101 through
  `occlusion_h_sixty.py train` with `E234_SMOKE=1`, MLflow off, on card 1 beside E233's four queues there, state
  `/scratch/diogoneiss/e234-smoke`: exit 0, no traceback, one `CELL_DONE` line (not read); resolved
  `DECODE_CHECKPOINT loss`, `DECODE_CALIBRATION none`, `DECODE_PATIENCE 0`; the four files a fold under
  `attribution/`; on 5 of 5 folds the mapped test fill equals the run's induced ledger on the same cells (1294 to 1331
  cells, largest difference 0.0), so the map is read on H. `--todo 1..8` deals 30 cells; mypy strict clean on the
  runner, `bash -n` on both shell files.
- **Amendment (2026-12-15 11:45 GMT-3): queues 1 to 3 start now on card 0 (no score; no cell of this study had
  started).** The user, verbatim: "a gpu 0 esta subutilizada, voce ja nao pode começar a disparar coisas nela?". At
  11:45 GMT-3 E233's queues 1 to 3 had ended and card 0 held only its queue 4. `e234_after_e233.sh` gains `QUEUES`
  (the queues it starts, default all eight, so the default run is unchanged); the chain is restarted with
  `QUEUES="4 5 6 7 8"`, and E234's queues 1 to 3 (`electricity_60nan` 707/808/909, one cell each) start by hand on
  card 0 with the same command the chain runs. Same cells, seeds, recipe, queues and rule.
- **2026-12-15 12:29 GMT-3 (no score):** E233's four card-0 queues had all ended (its queue 4 at 12:01), so E234's
  queue 4 starts by hand on card 0 under the amendment above, and the chain is restarted with `QUEUES="5 6 7 8"`.
- **2026-12-15 13:02 GMT-3 (no score):** card 0 held only E234's queue 4 (queues 1 to 3 had each finished their one
  cell) and card 1 only E233's queues 7 and 8, so the chain is stopped and E234's queues 5 and 6 start by hand on
  card 0, 7 and 8 on card 1. Both cards are the same model (RTX 5090), the cells are fresh trainings, and which card
  a queue runs on is not part of the design. No queue is left to the chain.

## Outcome (2026-12-15 18:02 GMT-3, read once on medusa1): supported, 8 of 9

All 30 cells finished between 11:45 and 17:29 GMT-3 on 2026-12-15, none failed. Since c53ef90 no code path changed but
`e234_after_e233.sh` (its `QUEUES`, the amendment at 6501e72); nothing under `src/`, `train.py`, `datasets/`,
`pyproject.toml`, `uv.lock` or the promoted hyperparameter files. `occlusion_h_sixty.py --check-h` exit 0, stderr
empty: "30 of 30 cells of occlusion-h-60nan-2026-12-15 finished; on each, one finished run directory whose fold table
is the store parent's byte for byte, decode_checkpoint loss, and every fold's mapped test fill equal to the run's
induced ledger cell by cell (numbers within 1e-5 in scaled units, 328305 categorical cells exactly): the map is read
on H". Then `--tally`, exit 0 (stderr only numpy's "Mean of empty slice" on `kr-vs-kp`, which has no numerical pair);
the unedited printout is `/scratch/diogoneiss/trident-2026-12-15-occlusion-h-60/tally.txt`, `check_h.txt` beside it.

- **B, primary: faithful on 8 of 9, not faithful on none → supported** (E79's rule).
  - D top 3: `vehicle` +0.214, `pendigits` +0.186, `letter` +0.151, `biodeg` +0.140, `electricity` +0.126,
    `kr-vs-kp` +0.074, `spambase` +0.046 [+0.033, +0.059], `credit-g` +0.019 [+0.010, +0.028] (seeds +0.017,
    +0.023, +0.017).
  - **Inconclusive:** `kc2` +0.008 [−0.008, +0.024] (seeds +0.014, +0.000, +0.009); its top-1 D −0.000
    [−0.013, +0.013] (descriptive).
- **C, gate: recovers the blocks**, AUROC 0.916 [0.905, 0.928], seeds 0.914, 0.924, 0.911; H 0.818 against
  `mean_mode` 1.000. |Spearman| (numerical pairs) 0.864.
- **Beside, no call:** seed stability 0.73 (`spambase`) to 0.995; attention against occlusion 0.67 (`kc2`) to 0.96.
- **K beside (E79, ticket 02), never differenced:** faithful on 7 of 9, `kc2` (+0.012) and `credit-g` (+0.019, lower
  bound under the SESOI) inconclusive; AUROC 0.914. On H `credit-g`'s lower bound is at +0.010, so it counts faithful;
  `kc2` stays inconclusive.
- **Informational K line:** largest fold difference 8.98e-02 over 27 cells. Its parenthesis (torch 2.11.0 against
  2.5.1) is right for E79, which ran on gorgona8's RTX 3090 Ti on 2.5.1; the cells also differ by GPU model, the H
  recipe and, on `pendigits` and `letter`, today's configuration.

**Reading.** On H the map is faithful at 60nan MCAR on eight tables, gate passed. With E228 (40nan) and E233 (20nan),
the thesis can state the map's faithfulness on H as "20 to 60nan, MCAR", by rules fixed before each ran; 80nan stays
refuted on H as on K (E233). `kc2`, the smallest table, is the one not shown at 60nan on either readout (ticket 02's
resolution caveat holds). No default and no ADR change.

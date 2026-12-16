# Does a decoder that can tell a real gap from its own masks read the gap pattern under MNAR, on H? E81's design read at H (E235; pre-registered 2026-12-15 18:41 GMT-3)

This ticket was written and committed before the study's first cell. One off-record smoke ran before the commit
(Notes). All 66 cells train fresh on medusa1.

- **Why:** ADR 0014 (gaps shown as `[MASK]` in the decode stage) rests under MNAR on E81 alone (ticket
  [04](04-gap-reliance.md)): the null arm was less accurate than the mask arm on all 11 variants, MNAR included, but
  on K. ADR 0024 asks for H off MCAR, and E81 has no H readout. Among the K-only studies surveyed on 2026-12-15 it is
  the one whose rerun on H a standing decision depends on.
- **The user's go (2026-12-15):** the lead wrote "Recomendo pré-registrar só o E81 e encadeá-lo depois do E234 …
  Sigo com o E81?" (about 15:35 GMT-3), repeated after E234's read ("O E81 … continua esperando o seu ok"); the user
  answered "rode!" (about 18:05 GMT-3).
- **Task:** T38 (interpretability), T86 (the results on H).
- **Code, new files only:** `scripts/experiments/gap_reliance_h.py` reuses `gap_reliance.py`'s cells, dealing and S
  read (unchanged), with this study's tag `gap-reliance-h-2026-12-15`, state
  `/scratch/diogoneiss/trident-2026-12-15-gap-reliance-h`, eight queues and ADR 0024's recipe; on the null arm it
  also writes, before E81's read and with random states restored, the read model's own test fill (its induced
  ledger), so `--check-h` can show S is read on H. Its tally is E81's with H first and K and KC beside, plus call B.
  `run_gap_reliance_h_queue.sh` is E234's queue with that runner, state and the arm (logs to medusa1's own store, no
  `CELL_DONE` line in `progress.log`). Nothing under `src/`, `train.py`, `datasets/`, `pyproject.toml` or `uv.lock`
  changes, and `gap_reliance.py` and `occlusion_map.py` are unchanged.

## What is already seen (no score of this study was read)

- E81's printout on K (ticket 04): primary mixed (S at slope 2.0 +0.0049, at MCAR −0.0022); dial −0.002, +0.020,
  +0.035, +0.070, +0.005; null − mask worse on 11 of 11 under K (+0.005 to +0.097) and KC.
- E234's printout on H (ticket 09), whose cells include this study's four MCAR twins at 101/202/303 on the mask arm
  (same recipe, card model and torch): the overlap is used only for the informational reproduction line below.
- **The smoke cell (Notes) printed its run's `impute_score` at H, KC, K and K calibrated** in its log
  (`kc2_probit_60nan` seed 101, arm null, MLflow off, a scratch directory); not read. Its reliance files were not
  opened. The smoke wrote this cell's baselines to the checkout's baseline cache, so the study's cell hits it (a
  cached refit is bit-equal, E218).

## What this study is and is not (disclosures)

- **Fresh trainings, not second readouts.** E81 ran on gorgona8's RTX 3090 Ti on torch 2.5.1; these run on medusa1's
  RTX 5090 on 2.11.0 with the H recipe (`--decode_checkpoint loss --decode_calibration none
  --score_induced_checkpoint --score_calibrated`).
- **H against K is not a test here.** The calls are H's; K's E81 results are printed beside from ticket 04, never
  differenced or pooled. The cell log's resolved line records each cell's configuration, which may differ from E81's
  where defaults moved after 2026-10-27.
- **The data:** the seven MNAR variants on medusa1 are not tracked in git; on 2026-12-15 each was regenerated in
  memory by `datasets/generate_mnar.py` (unchanged since 2026-10-17, before E81) and equals the file on disk cell by
  cell, missing pattern and values, so the draws are E81's. The four MCAR twins are E234's files.
- `biodeg` is in the set (E81's dial): it is read, as in E81, and nothing is chosen from it (ADR 0026).
- Self-masking (probit) MNAR at 60nan only. No default and no ADR change by this study.

## Hypothesis and expectation (the lead's guess, written before the first cell)

On H as on K, the null arm reads the gap pattern under moderate self-masking and not under MCAR, and is less accurate
than the mask arm everywhere. Expectation: A mixed about 55, supported 25, refuted 20 (K's slope 2.0 was +0.0049, just
above 0); B "stands" about 85.

## Design and rule (fixed before the first cell; E81's, word for word but for the readout, plus call B)

- **Cells (`gap-reliance-h-2026-12-15`, 66):** E81's: biodeg at 60nan at MCAR (`biodeg_60nan`) and probit slopes
  0.25, 0.5, 1.0, 2.0; `vehicle`, `kc2` and `spambase` `_probit_60nan` (slope 0.5) with their MCAR `_60nan` twins;
  arms null (`--decode_gap_token null`) and mask (today's default); seeds 101/202/303; five folds; MLflow tags
  `experiment` and `arm`.
- **Per cell:** today's default imputation configuration but for the arm, ADR 0024's recipe as above (K and KC logged
  beside). On arm null, after each fold's decode stage the run's own model, H, is read in place (E81's code): S as in
  ticket 04 (per (j, d) pair with |Spearman| ≥ 0.2 on the training split and at least 10 rows where both are gaps,
  the mean of sign(ρ) × (fill with d as `[NULL]` − fill with d as `[MASK]`), in scaled units; a fold's S is the mean
  over its pairs).
- **A (primary, E81's rule, on the dial, arm null, SESOI 0.01 scaled units):** **supported** if at slope 2.0 S's 95%
  t interval over 15 folds lies above +0.01 with every seed's mean above 0 and at MCAR S's interval does not lie above
  +0.01; **refuted** if at slope 2.0 S's interval does not lie above 0; **mixed** otherwise.
- **B (ADR 0014 under MNAR, on H; written now because it is why this study runs):** per variant, null − mask on H's
  induced `impute_score`, fold-paired over 15 folds, `report_common.verdict` with a 1% SESOI of the mask arm's mean
  (lower is better: "better" means null's interval lies below 0 with every seed agreeing). Over the seven MNAR
  variants: **stands** if null is better on none; otherwise **back to the user**, naming the variants where null is
  better. The four MCAR twins are printed, no call.
- **Beside, no call:** S along the dial and whether it rises strictly; S on the three probit pairs beside their MCAR
  twins; null − mask under K and KC; K's E81 results from ticket 04; the mask arm's H against E234's run of the same
  cell on the four MCAR twins (informational: E234's run also had the occlusion read in place, random states
  restored).
- **What each call means, written now:**
  - **A supported:** the thesis can say a decoder able to read the gap pattern uses it under MNAR and not MCAR, on H.
    **Mixed or refuted:** stated as such on H, beside K's mixed.
  - **B stands:** ADR 0014's mask default holds under MNAR on H as on K. **Back to the user:** the variants are named
    and the user decides whether ADR 0014 is reopened; this study changes nothing.
- **Read once** on medusa1 after all 66 cells: `gap_reliance_h.py --check-h` (all cells, must pass), then `--tally`.

## Checks (no score)

`--check-h`: one finished parent per cell and arm, every one with `decode_checkpoint loss`; on every null-arm cell,
one finished run directory whose fold table is the store parent's byte for byte, and every fold's read model's test
fill equal to the run's induced ledger on the same (row, column) cells, numbers within 1e-5 in scaled units and
categories exactly. E81's own assert (the unhidden all-`[MASK]` view equals the read model's ledger) runs in every
fold. Each queue logs every cell done or FAILED; a failed cell reruns alone, unchanged, on the user's word.

## Frozen until all eight queues log "queue complete"

`scripts/experiments/gap_reliance.py`, `gap_reliance_h.py`, `run_gap_reliance_h_queue.sh`,
`e235_card1_when_free.sh`, `occlusion_map.py`,
`report_common.py`, `src/`, `train.py`, `datasets/`, `pyproject.toml`, `uv.lock` and the promoted hyperparameter
files: no commit touches them while a cell can start.

## Machines and schedule

medusa1's two RTX 5090, four queues a card (`--todo 1..8` deals 6, 6, 7, 7, 10, 10, 10, 10 cells by rows). E81 took
about 4 h on four 3090 Ti queues; about 2 to 2.5 h here with both cards. Card 1 held another user's process (about
3.4 GB, busy) at pre-registration, so queues 1 to 4 start by hand on card 0 after the commit, and
`e235_card1_when_free.sh` (new) starts 5 to 8 on card 1 once it holds no compute process for two checks of 30 s, or
on card 0 if queues 1 to 4 all end first. Which card a queue runs on is not part of the design (both RTX 5090).
medusa1 leads (epoch 6); gorgona8 does not answer.

## Notes

- **2026-12-15 18:33 to 18:35 GMT-3, smoke before the commit (off-record).** `kc2_probit_60nan` seed 101, arm null,
  through `gap_reliance_h.py train` with `E235_SMOKE=1`, MLflow off, on card 0, state `/scratch/diogoneiss/e235-smoke`:
  exit 0, no traceback, one `CELL_DONE` line (not read); resolved `DECODE_GAP_TOKEN null`, `DECODE_CHECKPOINT loss`,
  `DECODE_CALIBRATION none`, `DECODE_PATIENCE 0`; on 5 of 5 folds the kept test fill equals the run's induced ledger
  on the same cells (1288 to 1336 cells, largest difference 0.0) and E81's in-read assert passed; the reliance files'
  shapes only were printed (396 to 420 pairs over 21 targets a fold, every pair with at least 25 rows), no value.
  `--todo 1..8` deals 66 cells (6, 6, 7, 7, 10, 10, 10, 10); mypy strict clean on the runner, `bash -n` on both shell
  files.
- **Before the commit, an adversarial review (three read-only agents: code, operations, pre-registration; no score,
  no state directory opened)** found no defect in the runner or the rule. In the watcher it found four, fixed before
  the commit: a failing `nvidia-smi` counted as "card 1 free"; old `progress.log` lines could trigger the card-0
  fallback; a queue ending on "queue read FAILED" was not counted; `pgrep` matched any command line naming the queue.
  The queue now also unsets `E235_SMOKE`.

## Outcome (2026-12-15 21:15 GMT-3, read once on medusa1): A supported, B stands

All 66 cells finished between 18:41 and 21:05 GMT-3 on 2026-12-15, none failed; queues 5 to 8 ran on card 0 (the
watcher's fallback at 19:43, card 1 still held). Since 0636df2 no frozen path changed. `gap_reliance_h.py --check-h`
exit 0, stderr empty: "66 of 66 cells of gap-reliance-h-2026-12-15 finished, every parent decode_checkpoint loss; on
each null-arm cell, one finished run directory whose fold table is the store parent's byte for byte, and every fold's
read model's test fill equal to the run's induced ledger cell by cell (numbers within 1e-5 in scaled units, 0
categorical cells exactly): S is read on H". Then `--tally`, exit 0, stderr empty; the unedited printout is
`/scratch/diogoneiss/trident-2026-12-15-gap-reliance-h/tally.txt`, `check_h.txt` beside it.

- **A, primary: supported.** S at slope 2.0 +0.1112 [+0.1036, +0.1189] (seeds +0.1026, +0.1190, +0.1122), above the
  0.01 SESOI; at MCAR −0.0023 [−0.0038, −0.0009], not above.
- **B (ADR 0014 under MNAR, on H): stands.** Null − mask on H over the seven MNAR variants: better 0, no difference
  0, worse 7 (+0.0197 on `spambase_probit` to +0.1185 on `kc2_probit`). The MCAR twins, no call: worse on
  `biodeg`, `vehicle`, `kc2`; `spambase_60nan` +0.0838 [−0.0075, +0.1752], no call.
- **Beside (descriptive):** the dial on H is −0.002, +0.020, +0.035, +0.078, +0.111, strictly rising (K in E81:
  rising to slope 1.0, then +0.005 at 2.0). The pairs as in E81: S above the SESOI on `vehicle_probit` (+0.046) and
  `kc2_probit` (+0.027), on neither MCAR twin, and on neither `spambase` variant (+0.008, +0.001). Under K and KC null
  is worse than mask on all 11, as in E81.
- **Informational:** the mask arm's H equals E234's run of the same cell to 0.0 on all 12 MCAR-twin cells (same
  recipe, card model and torch; E234's in-place read restores the random states).

**Reading.** On H, a decoder that can tell a real gap from its own masks reads the gap pattern under self-masking,
more the steeper the tilt, and not under MCAR: E81's mixed call on K came from slope 2.0 alone, where K's S
collapsed (+0.005) and H's does not (+0.111). Why K collapses there is not tested (post hoc: K's early,
gap-truth-chosen epoch near the mean fill at the strongest tilt). Reading the pattern still does not pay: null is
less accurate than mask on every MNAR variant on H, so ADR 0014's mask default stands under MNAR on H as on K. No
default and no ADR change.

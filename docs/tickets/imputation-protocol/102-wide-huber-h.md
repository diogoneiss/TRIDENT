# Does the Huber loss's absolute-error gain on `gas-drift` hold on H, the deployable readout? (E215; pre-registered 2026-12-09 15:25 GMT-3)

This ticket was written and committed before the study's first cell. The smoke runs under its own tag and directory,
with five decode epochs, and prints no score.

- **Why:** E212 ([99](99-wide-huber.md)) read the Huber numerical loss (`--decode_huber_delta 0.036`) better than
  the default by `mae_num_z` at 20, 40 and 60nan on `gas-drift`, with no call on `impute_score`. Every number of that
  read is on K or KC: the epoch is chosen, and from 40nan the output calibrated, on the validation gaps' truth
  (ADR 0015, ADR 0027). H, the epoch of the lowest validation loss with no calibration (ADR 0024), is the only
  readout a deployed model can use, and E212 logged nothing on it but the loss checkpoint's epoch.
- **The user's go (2026-12-09):** "Pq nao H, se ele é o 'entregável' válido do projeto?", "quero replicar os
  experimentos relevantes anteriores em H para ter suas metricas comparativas", then "concordo com tudo, va" to the
  plan [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md), whose step 1a this is. First study under
  ADR 0024's amendment of 2026-12-09.
- **Task:** T86 (new).
- **Code:** no training code changes. `scripts/experiments/wide_huber_run.py` gains `WIDE_HUBER_H=1`: E212's units
  with `--decode_checkpoint loss --decode_calibration none --score_induced_checkpoint --score_calibrated` on every
  cell (`--selftest` asserts the resolved checkpoint and calibration per variant). `wide_huber_report.py` gains the H
  readouts and `--gate`. E212's path prints the same numbers as its recorded read (checked by `diff`: only the rule's
  wording line differs).

## What this study is and is not (disclosures)

- **It is a second readout of E212's trainings, not a replication.** Same variants, seeds and machines as E212, and
  the decode stage trains all 450 epochs whatever the checkpoint (`DECODE_PATIENCE` 0 in E212's
  `hyperparameters.json`), so each cell is expected to retrain E212's trajectory and score it at another epoch. No
  model was saved, so the trajectory has to be trained again. The 15 fold pairs are E212's; this study adds no
  independent evidence that the Huber loss helps, only what the effect is at the deployable epoch.
- **E212's whole outcome on these seeds is seen** (K and KC: better by `mae_num_z` on 3 of 3, `impute_score` no
  call on 3). Also seen: E212's per-fold induced checkpoint epochs as ranges in its printout. **Not seen:** any score
  at the loss checkpoint on this table, and E212's `decode/loss_checkpoint_epoch` values (the column exists in its
  fold files; I read its name only).
- **The contrast moves two things at once.** Under HU the validation loss is the Huber loss too (ticket 99), so HU's
  loss checkpoint is the epoch of the lowest Huber validation loss and the default arm's the epoch of the lowest
  squared error. HU − SQ on H is the training loss and the selector together; both are what a user of the flag
  would get. At K the selector is the same rule in both arms.
- **Arm names.** `SQ` is the default squared-error loss (E212's arm `K`, renamed here because K is a readout);
  `HU` is the Huber arm. H, K and KC are readouts of one run.
- **One development table, MCAR, 20 to 60nan** (80nan outside, as in E212). It says nothing about `nomao` (E214,
  deferred by the user) or other tables. No default change and no ADR follows from any call; a change of default is
  the user's.
- **Never pooled with E212, E190 or E210, and never differenced against E190 or E210.** Against E212 the only
  comparison is the gate below, which prints equalities, and the H − K contrasts are read inside each run.
- **The rule is E212's**, kept word for word but for the readout. Mine, written before the first cell.
- **Expectation, written before the first cell:** supported about 50, trades about 10, mixed about 25, refuted
  about 15. I expect the gain by `mae_num_z` to survive at H, since it comes from training and not from the epoch,
  and H − K to be small and positive (H worse) in both arms.

## Design and rule (fixed before the first cell)

- **Arms:** `SQ` (no loss flag) and `HU` (`--decode_huber_delta 0.036`, E212's delta, not re-derived). Every cell
  also passes the recipe above. MLflow tag `experiment = wide-huber-h-2026-12-09`, `arm = SQ | HU`.
- **Variants, seeds, units, machines:** E212's. `gas-drift_20nan`, `_40nan`, `_60nan`, seeds 7346, 3918, 5207, five
  folds, 18 runs. A unit is one variant and seed, SQ then HU in one queue. gorgona8 (two queues): 20 and 40nan of
  seed 7346. medusa1 (four queues, two per card): the other seven units. Pairs stay on one machine (ADR 0035).
- **Baselines:** read from the cache E212's cells wrote on the same machine (the key holds the machine, data, cells
  and module sources). No `src/` change is pulled on either machine until the study ends. Both checkouts hold
  43c1a31's `src/` (`git diff --stat 43c1a31 HEAD -- src train.py main.py opt.py` empty on both, checked today).
- **Readout:** induced cells, the run's headline, which is H: loss checkpoint, uncalibrated at every level. Per
  variant, HU − SQ over the 15 fold pairs by `report_common.verdict` (plain 95% t interval excluding zero with every
  seed agreeing in sign; equivalence margin 1% of SQ's mean).
- **Primary:** per variant, HU − SQ on `mae_num_z` and on `impute_score`, at H.
  - **supported:** HU better by `mae_num_z` on at least 2 of the 3 variants, and worse by `impute_score` on none;
  - **trades:** HU better by `mae_num_z` on at least 2, and worse by `impute_score` on at least one;
  - **refuted:** HU better by `mae_num_z` on none;
  - **mixed:** otherwise (better on exactly one).
- **What each call would mean, written now:** supported, E212's reading holds at the readout a deployed model uses;
  trades, at H the Huber loss buys absolute error with squared error; refuted, the gain E212 read needs the oracle
  epoch or calibration; mixed, no reading.
- **Beside, no call:** HU − SQ at K and at KC (`mae_num_z`, `impute_score`), which the gate expects to equal E212's
  numbers; per arm, H − K and H − KC on the same trajectory (what deployability costs here); each arm at H against
  the bar's best baseline and against missForest by `impute_score`, and against missForest by `mae_num_z`; HU − SQ
  on `rmse_num_z` and on the masked cells; the loss and induced checkpoint epochs; wall time. The default arm at H
  against the bar and missForest is the first deployable statement on this table; it is beside, has no rule, and
  E190's standing is not restated from it.
- **Gate (no score, before the read and after the first cells):** `wide_huber_report.py --gate` with
  `E212_STATE`: for every finished cell against E212's run of the same arm, variant and seed, whether these are equal
  per fold, printed as counts of cells: the loss checkpoint's epoch, the induced checkpoint's epoch, K beside (E212's
  headline at 20nan, its `uncalibrated` family at 40 and 60nan), K beside on the masked cells, KC beside (E212's
  headline at 40 and 60nan), every baseline column. **If the gate passes,** the K and KC columns of this study are
  E212's and the note says so. **If it fails on any cell,** the study stands on its own runs (H, K and KC come from
  one trajectory inside each run), the note lists what differed, K and KC beside are then this study's own and not
  E212's, and the plan's assumption that a same-machine rerun reproduces a recorded run is dropped for its later
  steps. The gate changes neither the rule nor the read.
- **Report:** `wide_huber_report.py` with `WIDE_HUBER_H=1`, committed with this ticket. `--checks` prints no score:
  one finished run per cell, five folds, each arm's delta, and `DECODE_CHECKPOINT = loss` with
  `DECODE_CALIBRATION = none` in every `hyperparameters.json`. medusa1's run directories are copied into
  `<gorgona8 state>/medusa1/results` before the read. Before it, in the store: 18 parents `FINISHED`, none
  `RUNNING`, any `FAILED` listed and explained, mirrors, tags, hosts. Read once.

## Smoke (with the launch)

- medusa1, four cells at once by direct command, two per card: `SQ` and `HU` on seeds 9901 and 9902 at 20nan
  (E212's smoke seeds, whose baselines are cached there), `E212_SMOKE=1 WIDE_HUBER_H=1`, five decode epochs, tag
  `wide-huber-h-smoke-2026-12-09`, state `/scratch/diogoneiss/e215-smoke`. Checks, no score: four parents `FINISHED`
  with mirrors; `--checks` passes; every column the read uses exists; the baselines were read from the cache
  (`finetune_seconds`); `--gate` against `/scratch/diogoneiss/e212-smoke`, whose result is noted whatever it is.
- **gorgona8's two queues start with the smoke**, not after it: its cells are the memory check on a 24 GB card
  (E212's two cells peaked at 22,085 MiB), they resume, and nothing reads a score. If the smoke shows a fault in the
  runner, gorgona8's queues are stopped, their run directories moved aside and the cells run again.
- medusa1's four queues start when the smoke's checks pass.
- **Projection:** with the baselines cached, a cell took 2.85 to 2.9 h on gorgona8 and about 1.7 h on medusa1 in
  E212 (its HU cells). gorgona8: two cells per queue, about 6 h. medusa1: the longest queue holds four cells, about
  7 h. If the first cell on either machine misses the cache (a first fold taking over 40 minutes), I stop and
  return to the user.

## Notes
- **2026-12-09 15:30 GMT-3, launched (no score).** Pre-registration at f028729. gorgona8: `--todo` listed the two seed-7346
  units (SQ then HU at 20nan in queue 1, at 40nan in queue 2); two queues started 15:26:59 GMT-3 on its 3090 Ti, 15
  threads each, state `/scratch2/diogoneiss/trident-2026-12-09-wide-huber-h`. medusa1: pulled f028729
  (`git diff --stat 43c1a31 HEAD -- src train.py main.py opt.py` empty there too), `--selftest` passed, and the smoke's
  four cells started 15:27 GMT-3 by direct command from `bash -l`, two per card, state
  `/scratch/diogoneiss/e215-smoke`, tracking URI the leader's tunnel. In the store at 15:28 GMT-3: two parents under
  `wide-huber-h-2026-12-09` (arm SQ, host gorgona8) and four under the smoke's tag (two SQ, two HU, host medusa),
  all `RUNNING`, every one with parameters `DECODE_CHECKPOINT = loss` and `DECODE_CALIBRATION = none`, the tags
  `decode_checkpoint = loss`, `decode_calibration = none` and `baseline_cache = on`, and `DECODE_HUBER_DELTA` 0.0 on
  SQ and 0.036 on HU. `src/` is frozen on both machines until the study ends. medusa1's four queues wait for the
  smoke's checks.
- **2026-12-09 15:39 GMT-3, amendment before any cell finished (no score): the cache-miss check.** The ticket's "a first fold
  taking over 40 minutes" would misfire: a cached cell took 2.85 to 2.9 h on gorgona8 in E212, about 35 minutes a
  fold, and the CPU is busier today. A miss is read instead from `results/baseline_cache`: 96,820 files on each
  machine at 15:38 GMT-3; a count that grows is a miss. gorgona8's card memory is logged every 20 s to
  `<state>/gpu_mem.log` from 15:38 GMT-3 (5,107 MiB then, both cells in fold 1's pre-training).
- **2026-12-09 17:13 GMT-3, smoke done and medusa1 launched (no score).** The smoke's four cells ended 16:14 GMT-3, each with
  `CELL_DONE` and no traceback; four parents `FINISHED` under `wide-huber-h-smoke-2026-12-09`, each with its mirror.
  On medusa1: `--checks` exit 0 ("4 runs, five folds each, delta per arm SQ 0.0, HU 0.036; loss checkpoint and no
  calibration in every run"); every column the read uses is in the fold files by name (`induced_checkpoint/*`,
  `induced_checkpoint_calibrated/*`, `calibrated/*`, both epoch columns), 96 columns with no null; baselines read
  from the cache (`finetune_seconds` 12 to 13 s a fold). **`--gate` against E212's smoke
  (`/scratch/diogoneiss/e212-smoke`): 4 finished cells of 4, equal on 4 of 4 for the loss epoch, the induced epoch,
  K beside, K beside on the masked cells and every baseline column, exactly and within 1e-9.** So on medusa1 a
  rerun of a recorded cell reproduced it bit for bit at five decode epochs. The smoke is at 20nan, where E212's
  headline is uncalibrated: the KC comparison is untested until the first 40nan cell. medusa1's four queues started
  17:12:06 GMT-3 at f028729 (queues 1 and 3 on card 0, 2 and 4 on card 1, 8 threads each, state
  `/scratch/diogoneiss/trident-2026-12-09-wide-huber-h`), `--todo` listing its seven units. **Its cards were idle
  from 16:14 to 17:12 GMT-3**: my session was interrupted between the smoke's end and its checks. gorgona8 through
  17:13 GMT-3: both SQ cells in fold 4, about 33 minutes a fold; `results/baseline_cache` still 96,820 files (the
  cache is read); peak card memory 22,099 MiB of 24,564 through three folds' scoring, no out-of-memory, no
  `FAILED`. Unit suite, run at f028729 plus the uncommitted report of E216: 597 passed, 2 deselected.
- **2026-12-09 18:30 GMT-3, gate on the first two cells (no score).** gorgona8's two SQ cells ended 18:28 GMT-3 (3.0 h each);
  both HU cells started at once. `--gate` with `E212_STATE=/scratch2/diogoneiss/trident-2026-12-08-wide-huber`, exit
  0, stderr empty: 2 finished cells of 18; equal on 2 of 2 for the loss epoch, the induced epoch, K beside, K beside on
  the masked cells and every baseline column, and **KC beside equal on 1 of 1** (the 40nan cell, against E212's
  calibrated headline), exactly and within 1e-9. So KC logged beside an H run equals a default run's calibrated
  headline on this cell, the comparison the smoke could not test. Peak card memory 22,099 MiB, unchanged.
- **2026-12-10 00:01 GMT-3, all 18 cells done, checks and gate (no score).** gorgona8's two queues completed at 21:26 and
  21:27 on 2026-12-09 (4 cells), medusa1's four at 20:36, 22:30, 23:56 and 23:56 (14 cells); 0 failed. medusa1's
  `results` copied to `<gorgona8 state>/medusa1/results` with `rsync --ignore-existing` (14 cell directories).
  `WIDE_HUBER_H=1 wide_huber_report.py --checks` exit 0, stderr empty: "checks passed: 18 runs, five folds each, delta
  per arm SQ 0.0, HU 0.036; loss checkpoint and no calibration in every run; units by machine: gorgona8 2, medusa1 7".
  `--gate` with `E212_STATE=/scratch2/diogoneiss/trident-2026-12-08-wide-huber`, exit 0, stderr empty: 18 finished
  cells of 18; loss epoch, induced epoch, K beside, K beside on masked cells and baselines equal on 18 of 18 (exactly
  and within 1e-9); KC beside equal on 12 of 12. So the H read is a second readout of E212's trainings. `STOPMEM`
  touched. The read waits for the morning, after the advisor.

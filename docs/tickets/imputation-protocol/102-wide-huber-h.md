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

## Outcome (read once 2026-12-10 14:35 GMT-3; written 2026-12-10 14:38 GMT-3): supported

Read once at 14:35:31 GMT-3 at 2332586, with `WIDE_HUBER_H=1` and `QUEUE_STATE=/scratch2/diogoneiss/trident-2026-12-09-wide-huber-h`;
`git diff --stat f028729 2332586` empty on `wide_huber_report.py`, `wide_huber_run.py` and `report_common.py`,
working tree clean on them. Before it: `--checks` exit 0, stderr empty ("checks passed: 18 runs, five folds each,
delta per arm SQ 0.0, HU 0.036; loss checkpoint and no calibration in every run; units by machine: gorgona8 2,
medusa1 7"); in the store, 18 parents `FINISHED` and active (gorgona8 2 SQ and 2 HU, `medusa` 7 and 7), `loss`/`none`,
none `RUNNING`, 18 mirrors. The read came after E220's pre-registration (7870ebc, 14:24) and ticket 106's freeze
line (f969a56, 14:24:47), as ticket 106 requires. Exit 0, stderr empty, 91 lines,
`/scratch2/diogoneiss/trident-2026-12-09-wide-huber-h/read.out`, copied unedited below.

**Call, by the rule fixed above:** HU better by `mae_num_z` on 3 of 3 variants, worse by `impute_score` on 0:
**supported.**

| Variant | HU − SQ `mae_num_z` at H | HU − SQ `impute_score` at H |
|---|---|---|
| `gas-drift_20nan` | −0.0105 [−0.0124, −0.0085], better | +0.0049 [−0.0045, +0.0143], none |
| `gas-drift_40nan` | −0.0111 [−0.0122, −0.0100], better | +0.0009 [−0.0048, +0.0066], none |
| `gas-drift_60nan` | −0.0149 [−0.0163, −0.0136], better | −0.0053 [−0.0083, −0.0023], better |

- **What it means, as written before the first cell:** E212's reading holds at the readout a deployed model uses.
- **A second readout, not a replication.** These are E212's trainings on E212's seeds (the gate found their epochs, K
  and KC equal to E212's runs; by script from the two printouts, this read's "at K" lines at 20nan and "at KC" lines
  at 40 and 60nan equal E212's primary lines in ticket 99, six of six). E212 and E215 are one experiment read twice.
- **"Worse on none" is weak at 20nan:** the point estimate is against HU (+0.0049, two seeds of three positive) and
  the interval is far wider than the 1% margin; nothing shows equivalence there.
- **The margin** is 1% of SQ's mean (the code passes the second arm's mean; the printout's footer says "K", E212's
  name for this arm). The call counts only better and worse, so it does not move.
- **The expectation held in part.** The call and the `mae_num_z` gain at H went as guessed. "H − K small and positive
  (H worse) in both arms" failed for HU, whose H is at or below K at every level, and held for SQ only at 60nan.
- **Beside, no call:** at 60nan the `impute_score` gain appears at H but not at K or KC, where SQ's H is worse than its
  K and HU's is not; nothing here says why. Each arm at H against the bar and missForest is in the printout; E190's
  standing on `gas-drift` is not restated from it. No H − K here is set beside E220's band (that is E219's read).
- No ADR or default change: whether the Huber loss becomes a default is the user's.

<details><summary>Printout (unedited)</summary>

```
checks passed: 18 runs, five folds each, delta per arm SQ 0.0, HU 0.036; loss checkpoint and no calibration in every run; units by machine: gorgona8 2, medusa1 7

gas-drift_20nan (seeds [3918, 5207, 7346], 15 fold pairs; H: loss checkpoint, no calibration, induced cells)
  PRIMARY HU − SQ mae_num_z: 0.0395 against 0.0500, -0.0105 [-0.0124, -0.0085], by seed -0.0119, -0.0098, -0.0097 -> better
  PRIMARY HU − SQ impute_score: 0.1496 against 0.1447, +0.0049 [-0.0045, +0.0143], by seed -0.0026, +0.0115, +0.0058 -> none
  beside, no call:
  HU − SQ rmse_num_z: 0.1506 against 0.1455, +0.0051 [-0.0045, +0.0146], by seed -0.0025, +0.0117, +0.0060 -> none
  HU − SQ at K mae_num_z: 0.0405 against 0.0500, -0.0094 [-0.0114, -0.0075], by seed -0.0099, -0.0093, -0.0091 -> better
  HU − SQ at K impute_score: 0.1508 against 0.1454, +0.0054 [-0.0049, +0.0157], by seed -0.0013, +0.0117, +0.0058 -> none
  HU − SQ at KC mae_num_z: 0.0411 against 0.0504, -0.0092 [-0.0111, -0.0074], by seed -0.0097, -0.0089, -0.0091 -> better
  HU − SQ at KC impute_score: 0.1513 against 0.1458, +0.0055 [-0.0047, +0.0158], by seed -0.0011, +0.0118, +0.0058 -> none
  SQ: H − K mae_num_z: 0.0500 against 0.0500, +0.0000 [-0.0026, +0.0026], by seed +0.0013, -0.0001, -0.0012 -> none
  SQ: H − K impute_score: 0.1447 against 0.1454, -0.0008 [-0.0043, +0.0028], by seed +0.0008, -0.0003, -0.0028 -> none
  SQ: H − KC mae_num_z: 0.0500 against 0.0504, -0.0004 [-0.0029, +0.0021], by seed +0.0009, -0.0005, -0.0016 -> none
  SQ: H − KC impute_score: 0.1447 against 0.1458, -0.0011 [-0.0045, +0.0023], by seed +0.0005, -0.0005, -0.0033 -> none
  SQ at H − bar (lgbm) impute_score: 0.1447 against 0.1676, -0.0229 [-0.0299, -0.0160], by seed -0.0170, -0.0252, -0.0266 -> better
  SQ at H − missForest impute_score: 0.1447 against 0.1480, -0.0033 [-0.0119, +0.0053], by seed +0.0022, -0.0080, -0.0041 -> none
  HU: H − K mae_num_z: 0.0395 against 0.0405, -0.0010 [-0.0018, -0.0003], by seed -0.0007, -0.0006, -0.0017 -> better
  HU: H − K impute_score: 0.1496 against 0.1508, -0.0013 [-0.0027, +0.0002], by seed -0.0005, -0.0004, -0.0029 -> none
  HU: H − KC mae_num_z: 0.0395 against 0.0411, -0.0016 [-0.0023, -0.0009], by seed -0.0013, -0.0013, -0.0022 -> better
  HU: H − KC impute_score: 0.1496 against 0.1513, -0.0017 [-0.0031, -0.0003], by seed -0.0011, -0.0008, -0.0033 -> better
  HU at H − bar (lgbm) impute_score: 0.1496 against 0.1676, -0.0180 [-0.0258, -0.0102], by seed -0.0196, -0.0136, -0.0209 -> better
  HU at H − missForest impute_score: 0.1496 against 0.1480, +0.0016 [-0.0022, +0.0054], by seed -0.0004, +0.0035, +0.0017 -> none
  HU − SQ masked cells mae_num_z: 0.0411 against 0.0514, -0.0103 [-0.0126, -0.0081], by seed -0.0121, -0.0095, -0.0093 -> better
  HU − missForest mae_num_z: 0.0395 against 0.0336, +0.0059 [+0.0056, +0.0062], by seed +0.0059, +0.0058, +0.0060 -> worse
  SQ − missForest mae_num_z: 0.0500 against 0.0336, +0.0164 [+0.0143, +0.0185], by seed +0.0179, +0.0156, +0.0157 -> worse
  SQ: loss checkpoint epoch per fold 99 to 435 (median 390); 2.02 h per run (folds' total_seconds)
  SQ: induced checkpoint epoch per fold 194 to 421 (median 374); 2.02 h per run (folds' total_seconds)
  HU: loss checkpoint epoch per fold 422 to 449 (median 436); 2.01 h per run (folds' total_seconds)
  HU: induced checkpoint epoch per fold 224 to 413 (median 380); 2.01 h per run (folds' total_seconds)

gas-drift_40nan (seeds [3918, 5207, 7346], 15 fold pairs; H: loss checkpoint, no calibration, induced cells)
  PRIMARY HU − SQ mae_num_z: 0.0451 against 0.0562, -0.0111 [-0.0122, -0.0100], by seed -0.0121, -0.0110, -0.0102 -> better
  PRIMARY HU − SQ impute_score: 0.1592 against 0.1583, +0.0009 [-0.0048, +0.0066], by seed +0.0026, +0.0011, -0.0010 -> none
  beside, no call:
  HU − SQ rmse_num_z: 0.1600 against 0.1591, +0.0009 [-0.0049, +0.0067], by seed +0.0027, +0.0009, -0.0011 -> none
  HU − SQ at K mae_num_z: 0.0457 against 0.0568, -0.0111 [-0.0133, -0.0089], by seed -0.0116, -0.0123, -0.0094 -> better
  HU − SQ at K impute_score: 0.1597 against 0.1572, +0.0024 [-0.0035, +0.0084], by seed +0.0024, +0.0049, +0.0000 -> none
  HU − SQ at KC mae_num_z: 0.0463 against 0.0570, -0.0107 [-0.0128, -0.0086], by seed -0.0111, -0.0118, -0.0092 -> better
  HU − SQ at KC impute_score: 0.1600 against 0.1573, +0.0027 [-0.0031, +0.0085], by seed +0.0028, +0.0054, -0.0001 -> none
  SQ: H − K mae_num_z: 0.0562 against 0.0568, -0.0005 [-0.0026, +0.0015], by seed -0.0003, -0.0017, +0.0004 -> none
  SQ: H − K impute_score: 0.1583 against 0.1572, +0.0011 [-0.0010, +0.0031], by seed -0.0009, +0.0037, +0.0004 -> none
  SQ: H − KC mae_num_z: 0.0562 against 0.0570, -0.0008 [-0.0028, +0.0012], by seed -0.0006, -0.0018, +0.0001 -> none
  SQ: H − KC impute_score: 0.1583 against 0.1573, +0.0010 [-0.0012, +0.0032], by seed -0.0010, +0.0039, +0.0001 -> none
  SQ at H − bar (knn5, lgbm) impute_score: 0.1583 against 0.2076, -0.0493 [-0.0598, -0.0389], by seed -0.0532, -0.0490, -0.0459 -> better
  SQ at H − missForest impute_score: 0.1583 against 0.1693, -0.0110 [-0.0176, -0.0043], by seed -0.0118, -0.0109, -0.0102 -> better
  HU: H − K mae_num_z: 0.0451 against 0.0457, -0.0006 [-0.0008, -0.0003], by seed -0.0009, -0.0003, -0.0004 -> better
  HU: H − K impute_score: 0.1592 against 0.1597, -0.0005 [-0.0009, -0.0001], by seed -0.0007, -0.0001, -0.0007 -> better
  HU: H − KC mae_num_z: 0.0451 against 0.0463, -0.0012 [-0.0015, -0.0009], by seed -0.0016, -0.0010, -0.0009 -> better
  HU: H − KC impute_score: 0.1592 against 0.1600, -0.0008 [-0.0012, -0.0004], by seed -0.0012, -0.0003, -0.0009 -> better
  HU at H − bar (knn5, lgbm) impute_score: 0.1592 against 0.2076, -0.0484 [-0.0562, -0.0407], by seed -0.0505, -0.0479, -0.0469 -> better
  HU at H − missForest impute_score: 0.1592 against 0.1693, -0.0101 [-0.0123, -0.0078], by seed -0.0092, -0.0098, -0.0113 -> better
  HU − SQ masked cells mae_num_z: 0.0464 against 0.0577, -0.0113 [-0.0125, -0.0102], by seed -0.0125, -0.0112, -0.0103 -> better
  HU − missForest mae_num_z: 0.0451 against 0.0411, +0.0041 [+0.0039, +0.0043], by seed +0.0042, +0.0039, +0.0042 -> worse
  SQ − missForest mae_num_z: 0.0562 against 0.0411, +0.0152 [+0.0140, +0.0163], by seed +0.0163, +0.0148, +0.0144 -> worse
  SQ: loss checkpoint epoch per fold 238 to 419 (median 373); 1.79 h per run (folds' total_seconds)
  SQ: induced checkpoint epoch per fold 174 to 449 (median 365); 1.79 h per run (folds' total_seconds)
  HU: loss checkpoint epoch per fold 412 to 446 (median 432); 1.78 h per run (folds' total_seconds)
  HU: induced checkpoint epoch per fold 333 to 436 (median 391); 1.78 h per run (folds' total_seconds)

gas-drift_60nan (seeds [3918, 5207, 7346], 15 fold pairs; H: loss checkpoint, no calibration, induced cells)
  PRIMARY HU − SQ mae_num_z: 0.0568 against 0.0717, -0.0149 [-0.0163, -0.0136], by seed -0.0161, -0.0152, -0.0135 -> better
  PRIMARY HU − SQ impute_score: 0.1626 against 0.1679, -0.0053 [-0.0083, -0.0023], by seed -0.0049, -0.0046, -0.0064 -> better
  beside, no call:
  HU − SQ rmse_num_z: 0.1628 against 0.1681, -0.0053 [-0.0083, -0.0023], by seed -0.0049, -0.0046, -0.0064 -> better
  HU − SQ at K mae_num_z: 0.0572 against 0.0701, -0.0129 [-0.0136, -0.0122], by seed -0.0131, -0.0134, -0.0122 -> better
  HU − SQ at K impute_score: 0.1629 against 0.1647, -0.0018 [-0.0060, +0.0023], by seed -0.0001, -0.0004, -0.0050 -> none
  HU − SQ at KC mae_num_z: 0.0580 against 0.0707, -0.0127 [-0.0135, -0.0119], by seed -0.0127, -0.0132, -0.0122 -> better
  HU − SQ at KC impute_score: 0.1633 against 0.1652, -0.0019 [-0.0062, +0.0023], by seed -0.0001, -0.0001, -0.0056 -> none
  SQ: H − K mae_num_z: 0.0717 against 0.0701, +0.0016 [+0.0003, +0.0029], by seed +0.0028, +0.0014, +0.0006 -> worse
  SQ: H − K impute_score: 0.1679 against 0.1647, +0.0032 [+0.0007, +0.0057], by seed +0.0048, +0.0038, +0.0010 -> worse
  SQ: H − KC mae_num_z: 0.0717 against 0.0707, +0.0010 [-0.0002, +0.0022], by seed +0.0022, +0.0008, -0.0000 -> none
  SQ: H − KC impute_score: 0.1679 against 0.1652, +0.0027 [+0.0004, +0.0051], by seed +0.0044, +0.0034, +0.0004 -> worse
  SQ at H − bar (knn5) impute_score: 0.1679 against 0.2416, -0.0736 [-0.0792, -0.0681], by seed -0.0740, -0.0743, -0.0726 -> better
  SQ at H − missForest impute_score: 0.1679 against 0.1998, -0.0318 [-0.0358, -0.0278], by seed -0.0330, -0.0309, -0.0315 -> better
  HU: H − K mae_num_z: 0.0568 against 0.0572, -0.0004 [-0.0008, -0.0000], by seed -0.0002, -0.0004, -0.0008 -> better
  HU: H − K impute_score: 0.1626 against 0.1629, -0.0003 [-0.0007, +0.0002], by seed -0.0000, -0.0004, -0.0004 -> equivalent
  HU: H − KC mae_num_z: 0.0568 against 0.0580, -0.0012 [-0.0016, -0.0009], by seed -0.0012, -0.0011, -0.0013 -> better
  HU: H − KC impute_score: 0.1626 against 0.1633, -0.0007 [-0.0013, -0.0001], by seed -0.0005, -0.0012, -0.0004 -> better
  HU at H − bar (knn5) impute_score: 0.1626 against 0.2416, -0.0789 [-0.0835, -0.0744], by seed -0.0789, -0.0789, -0.0790 -> better
  HU at H − missForest impute_score: 0.1626 against 0.1998, -0.0371 [-0.0401, -0.0342], by seed -0.0380, -0.0356, -0.0379 -> better
  HU − SQ masked cells mae_num_z: 0.0575 against 0.0730, -0.0155 [-0.0169, -0.0141], by seed -0.0165, -0.0156, -0.0142 -> better
  HU − missForest mae_num_z: 0.0568 against 0.0667, -0.0099 [-0.0104, -0.0093], by seed -0.0099, -0.0097, -0.0099 -> better
  SQ − missForest mae_num_z: 0.0717 against 0.0667, +0.0051 [+0.0038, +0.0064], by seed +0.0062, +0.0054, +0.0036 -> worse
  SQ: loss checkpoint epoch per fold 257 to 430 (median 371); 1.58 h per run (folds' total_seconds)
  SQ: induced checkpoint epoch per fold 371 to 435 (median 402); 1.58 h per run (folds' total_seconds)
  HU: loss checkpoint epoch per fold 380 to 449 (median 419); 1.57 h per run (folds' total_seconds)
  HU: induced checkpoint epoch per fold 320 to 436 (median 395); 1.57 h per run (folds' total_seconds)

E215 PRIMARY over 3 variants: HU better by mae_num_z on 3, worse by impute_score on 0 -> supported
  (supported: better on at least 2 of 3 and worse on none; trades: better on at least 2 and worse on 1 or more; refuted: better on none; mixed: better on 1; fold-pair t, seed agreement; margin 1% of K's mean)
```

</details>

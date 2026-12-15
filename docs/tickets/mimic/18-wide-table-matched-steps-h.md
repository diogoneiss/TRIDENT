# At H, is the 10,000-row decoder's loss on `mimic-wide` still rows, not steps? E180's three arms read at the deployable readout (E225; pre-registered 2026-12-11 23:48 GMT-3)

This ticket was written and committed before the study's first cell. One off-record smoke ran before the commit (two
cells at 2 and 3 epochs, MLflow off, a scratch directory on medusa1; only column names, fold counts and GPU memory
were read, Notes). Every cell's resolved configuration was checked against its E180 run on gorgona8's disk (runner
`--selftest`, 27 of 27). medusa1 holds no E180 run, so the chain's own `--selftest` there checks the deal, the
refusals and the arms against one another. All 27 cells train fresh on medusa1. No cell is a second readout of a
recorded run.

- **Why:** E180 ([mimic/17](17-wide-table-matched-steps.md), T57) trained TRIDENT on `mimic-wide` under three arms:
  the full table (F), 10,000 rows of each fold (C, E177's arm), and 10,000 rows for the full table's optimizer steps
  (S). It read "rows" on both primaries: the capped arm's loss is the rows, not the steps (refuted). It read the masked
  checkpoint (M) on the natural table and K on the donor variants, oracle or table-specific readouts. H, the loss
  checkpoint with no calibration (ADR 0024 as amended on 2026-12-09), is the deployable readout. Step 2 of the plan
  [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md) lists "mimic-wide's capped arms (27 cells)". A
  contrast between trainings cannot be estimated from K (the plan, "What can and cannot be estimated"), so it is
  measured.
- **The user's go:** "concordo com tudo, va" (2026-12-09 15:24 GMT-3) to the plan, whose decision 5 amended ADR 0024:
  every new imputation study runs H as headline with calibration none, K and KC beside.
- **The user's decision (2026-12-11, about 23:04 GMT-3), label verbatim: "mimic-wide em H".** Asked what runs
  overnight, the option read: "Projetar e pré-registrar os braços do E180 em H; o lançamento sairia por volta de
  00h30 a 01h00, na medusa1 com todos os braços do zero. São vários dias de GPU, não uma noite." The question said E180
  was recorded on gorgona8 and that on medusa1 every arm would be trained fresh. "Several days of GPU" was written from
  E180's gorgona8 walls (one card, contended); medusa1's walls give about 10 to 20 h (Schedule). The same family had been offered
  at about 16:38 GMT-3 the same day, when the user chose "E196 em H" (E224) instead.
- **Task:** T86 (state the imputation results on H, the deployable readout), Step 2's last optional family.
- **How this family was chosen (disclosure):** the family and its 27 cells were fixed in the plan on 2026-12-09
  (674bae0), before any H read of the plan. The user picked when it runs after E214 to E224's outcomes. The arms,
  variants and seeds are E180's, all of them; none was chosen on a read.
- **Code:** no training code changes, flags only. No file under `src/`, `train.py`, `datasets/`, `pyproject.toml` or
  `uv.lock` changes, and no script of E176, E177, E180, E219 or E224 changes. The new scripts import them.
  - `scripts/experiments/mimic_wide_steps_h_run.py` (new): E180's 27 cells (`mimic_wide_steps_run`'s arms over
    `mimic_wide_run.CELLS` and `mimic_run.SEEDS`), each with E180's flags but `--decode_checkpoint loss
    --decode_calibration none`. Beside H on the same trajectory: on the donor variants E219's score flags
    (`--score_induced_checkpoint --score_calibrated`: K and KC); on the natural table, which has no complete sibling,
    `--score_checkpoints` (M, E180's readout there). `train` refuses any host but medusa1, any thread count but 2 and a
    machine with no CUDA device. `--todo <q> 8` deals the 27 cells one by one, longest first by their expected medusa1
    wall, to the least-loaded of eight queues. `arguments` builds the Namespace `train` hands `train.main`; every
    configuration check resolves that same Namespace.
  - `scripts/experiments/mimic_wide_steps_h_report.py` (new): `--checks [--partial]`, `--selftest` and the read, which
    restates E180's reading (`mimic_report.loss_belongs_to`, imported) at H.
  - `scripts/experiments/mimic_wide_steps_h_chain.sh` (new): the medusa1 chain, from E223's, launched by hand after the
    push and a `git pull` on medusa1 (its checkout at c5680ab).
  - Both Python files pass mypy strict; both `--selftest` pass (Notes).

## What is already seen (no score was read for this ticket)

- E180's read (mimic/17's Outcome): every contrast at its readout, on gorgona8; E176's and E177's reads (mimic/14,
  15) on medusa1; E178's read (mimic/16), including H's mean on the full arm (`mimic-wide_natural` 0.6653, the
  others in its printout) and TabPFN v2's means, which E180 printed beside and this read prints beside again.
- Walls only, from `progress.log`: E176's and E177's on medusa1 (full cells about 75 to 105 min, capped about 20 min,
  two queues), E180's on gorgona8.
- E180's `hyperparameters.json` files (configurations, no score), and the column names of one of its fold tables.
- The smoke's column names (Notes). Nothing else of this study is read before the read.

## What this study is and is not (disclosures)

- **Fresh trainings on another machine.** E180's 27 runs are gorgona8's; these are medusa1's, same configurations
  but the checkpoint. A difference between E180's reading and this one mixes the readout, the machine and the
  retraining. The readouts beside (M, K, KC) come from these cells' own trajectories, so they separate the readout
  on medusa1; E180's printed reading is beside, never tested.
- **The natural table's readout changes population of nothing:** it is scored on its masked population as before
  (no complete sibling, no induced cells); only the kept epoch changes, from the best masked score to the lowest
  validation loss. On the donor variants the induced cells are scored, as before.
- **`--score_checkpoints` on the natural table** watches every criterion and scores the test split at each one's
  epoch, on the trajectory the run trains anyway (`src/training/decoding.py`); E180 did not set it. Every arm of a
  variant sets the same flags, so no contrast differs in it.
- **Seeds 42/7/13, three seeds, no extension.** One machine (ADR 0035: every contrast within medusa1); both cards are
  RTX 5090s, so cells are dealt one by one across cards.
- **Not in this study:** TabPFN (not refit; E178's means beside only), other caps, `nomao`.

## Hypothesis and expectation (the lead's guess, written before the first cell)

- **Hypothesis:** E180's, at H: part of the capped arm's loss is steps (S better than C on both primaries).
- **Expectation (percent):** refuted ("rows" on both primaries) about 75, mixed about 20, supported about 5. Reasons:
  at E180's readouts S was worse than C on every variant with every seed agreeing (+0.0021 to +0.0023), and H's mean
  on the full arm (E178, 0.6653; seven of its nine runs on medusa1, two on gorgona8) sat within 0.0002 of E180's full
  arm at M (0.6651, gorgona8), two studies on different machines and readouts; H keeps the lowest
  validation loss, which on S's longer runs may come earlier, so S − C could shrink, which would make "mixed" or
  "no loss to split" possible on one primary.

## Design and rule (fixed before the first cell)

- **Arms, per variant:** E180's F (`M`, `D`), C (`M10k`, `D10k`: `--train_rows 10000`) and S (`M10kS`, `D10kS`:
  10,000 rows, epochs 1343/2014 on the natural table, 960/1440 on the donor variants). Variants:
  `mimic-wide_natural` (masked population), `mimic-wide-donor_tmatch_20nan`, `mimic-wide-donor_mcar_20nan` (induced
  cells). Seeds 42, 7, 13. 27 cells, five folds each. MLflow tag `experiment = mimic-wide-steps-h-2026-12-11`,
  `arm` E180's name. State on medusa1 `/scratch/diogoneiss/trident-2026-12-11-mimic-wide-steps-h`, cells under
  `results/<variant>_s<seed>_<arm>`; gorgona8's copy under
  `/scratch2/diogoneiss/trident-2026-12-11-mimic-wide-steps-h/medusa1/results`. Tables from
  `TRIDENT_DATASETS_ROOT=/scratch/diogoneiss/trident-data` (`SHA256SUMS` byte-equal on both machines and every file
  passing it on both, 2026-12-11 23:17 GMT-3).
- **Source freeze:** on a first start HEAD is the launch commit; on a relaunch, to rerun a failed cell, the launch
  commit is in HEAD's history. Always `git diff --quiet <launch> -- src train.py datasets pyproject.toml uv.lock
  <runner> h_sentinel_run.py mimic_run.py mimic_wide_run.py mimic_wide_steps_run.py c15_queue.sh` holds. The chain
  checks it again at its end and logs it. The report is not frozen; its `--checks` print no score.
- **Copy:** after the chain ends, on gorgona8: `rsync -a medusa1:<state>/results/ <gorgona8 state>/medusa1/results/`,
  then the md5 lists of both sides compared, `--checks`, and the artifacts' `raw_fold_metrics.csv` sha256 against the
  copy's.
- **Measures and rule (E180's, mimic/17, unchanged but for the readout):** `impute_score` per fold at H, lower is
  better. Per variant, on the 15 (seed, fold) pairs, by the fold-pair rule (95% t interval, every seed agreeing),
  margin 1% of F's mean: C − F (the premise), S − C (the steps), S − F (the rows), and E180's table of readings
  (`mimic_report.loss_belongs_to`: no loss to split, steps, both, rows, unclear). **Primaries:** `mimic-wide_natural`
  and `mimic-wide-donor_tmatch_20nan`. **Supported** if both read "steps" or "both"; **refuted** if both read "rows";
  **mixed** otherwise. The study's line prints the primaries' readings and the call.
- **Secondary, no rule:** `mcar`'s reading; the share of C − F the steps recover, (C − S) / (C − F) on the means;
  each arm's mean minus E178's TabPFN v2 mean (0.7644, 0.9662, 0.7216; gorgona8; not fold-paired).
- **Beside, no call:** the same contrasts and readings on these cells at E180's readouts (M on the natural table, K on
  the donor variants) and at KC on the donor variants (not an E180 readout); E180's printed readings (all "rows").
- **What each call means, written now:**
  - **refuted:** at H too, the 10,000-row decoder's loss is the rows; E180's sentence holds at the deployable readout.
  - **supported:** at H, the full table's steps recover part of the loss on both primaries; E180's "rows" was the
    readout's, and the thesis sentence on E176/E177 is the user's to reword.
  - **mixed:** any other pair of readings (they differ by table, or one or both read "no loss to split" or "unclear");
    each primary's reading is reported as it is, no table-level sentence.
  - Whatever the call: `mimic-wide` only, seeds 42/7/13, one machine (medusa1); no default change and no ADR.
- **Read once,** on gorgona8 after the copy, while it leads the store: `uv run --python 3.11 python -B
  scripts/experiments/mimic_wide_steps_h_report.py` with no argument, `QUEUE_STATE` set to gorgona8's state. It runs
  the full checks (refuses a partial set) and prints the read.
- **Lost cells.** A cell that fails reruns alone and unchanged until it finishes (the chain relaunched). No cell is
  dropped by choice. If one cannot finish, a dated amendment says so and the read refuses the incomplete set; what
  then is the user's.
- **A dead parent.** A cell killed by a signal, or one that loses the leader's server through the tunnel (as four of
  E180's did), can leave its MLflow parent `RUNNING` for good, and the store is never hand-written. After the chain
  has ended and no trainer holds the run, a dated amendment names any such parent
  with a line `KILLED <run id>` (32 hex characters) at column 0; only parents so named are ignored. The cell still
  needs exactly one `FINISHED` parent and one finished run directory.

## Checks (no score)

`mimic_wide_steps_h_report.py --checks` exits 0 only when, for every cell (`--partial`: every finished one):

- one finished run, five folds; `loss`, `none` and `DECODE_PATIENCE` 0 in `hyperparameters.json`;
- H and the readouts beside (M on the natural table; K and KC on the donor variants) resolve
  (`report_common.readout_key`) with no null;
- a (variant, seed)'s three arms: the capped arm's configuration differing from the full one's in `TRAIN_ROWS` only,
  the matched-steps arm's in `TRAIN_ROWS`, `EPOCHS_PRE` and `EPOCHS_DECODE` only, and equal cell counts per fold;
- where E180's runs are on the disk (gorgona8): each configuration equal to its E180 run's but for `DECODE_CHECKPOINT`
  and the keys added since at their defaults (`DECODE_HUBER_DELTA` 0.0, `DECODE_SW_WEIGHT` 0.0), and its cell counts
  per fold equal to that run's;
- on gorgona8 while it leads the store (`sync/role.json`): each cell's one `FINISHED` source parent under the tag and
  its arm with host `medusa`, tags `loss`, `none` and patience 0, none `RUNNING` but those a `KILLED` line of the
  committed ticket names, and its mirror.

Run while trainings log, they can catch a cell between its parent and its mirror (ticket 106's 13:32 note); rerun
them once the queue logs the cell done. `--selftest` covers E180's reading and the rule on the primaries, the read's
contrasts on 27 fabricated cells, the readouts beside by variant, and the store rule on fabricated rows. It does not
cover the checks on real files or the store query.

## Machines, queues and schedule (2026-12-11 and 12, GMT-3)

- **medusa1 only:** two RTX 5090s, eight queues, four a card (1, 3, 5 and 7 on card 0; 2, 4, 6 and 8 on card 1), 2
  threads a cell. The smoke's natural cell held about 4.9 GB on its card with its baselines scored, so four cells a
  card fit in 32 GB.
- **gorgona8** trains nothing here: E224 holds its card until about 01:20 and its CPU until about 02:30. The copy,
  the checks and the read run there after medusa1's chain ends.
- **Expected end:** E176's and E177's medusa1 walls (two queues) give about 2,200 cell-minutes uncontended (full
  75 to 105 min a cell, taken as 105, 85 and 80 by variant; capped 20; matched-steps 1.5 times the full arm). Those walls include the baseline fits of
  the first cell to score each fold (E177's capped cells read E176's cache entries); here the cache holds no entry of
  these folds but the smoke's (Notes), so the first arm to reach a fold fits its baselines and the others read them. Four cells a card contend, so about 10 to
  20 h after launch, with no measured bound for eight queues on this table.

## Notes

- **2026-12-11 23:48 GMT-3, before the commit (no score; nothing launched).**
  - **Smoke, off-record:** on medusa1 from 23:08 to about 23:47, the runner's `arguments` for `M` on
    `mimic-wide_natural` (card 0) and `D` on `mimic-wide-donor_tmatch_20nan` (card 1), seed 42, with
    `EPOCHS_PRE` 2, `EPOCHS_DECODE` 3, MLflow off, output under `/scratch/diogoneiss/e225-smoke` (a copy of the
    runner placed in medusa1's checkout, untracked, removed before the pull; it was the runner before the mypy fix
    and the stamp edits, the same `arguments`). Both finished five folds. Read: the fold tables' column names, the
    fold count, `hyperparameters.json` and the cell counts, no score. The natural cell logs H
    (`impute/masked/impute_score`) and M (`impute/masked/masked_checkpoint/*`); the donor cell H
    (`impute/induced/impute_score`), K (`impute/induced/induced_checkpoint/*`) and KC
    (`impute/induced/induced_checkpoint_calibrated/*`), with no `uncalibrated` family. The report's `keys`,
    `counts`, fold and configuration asserts ran on these two real fold tables on gorgona8: every key resolved with no
    null, `loss`/`none`/0, and the cell counts per fold equal to E180's seed-42 `M` and `D` runs'. GPU memory at
    fold 1: 4,866 MiB on card 0 (natural) and 3,720 MiB on card 1 (donor).
  - **Disclosure:** the smoke fitted baselines on seed 42's folds of both variants and wrote them to medusa1's
    baseline cache (`results/baseline_cache`); the study's cells on those folds read those entries. Same code,
    machine, tables and folds as a cell's own fit.
  - **Review:** a workflow of three reviewers (configuration, read, ticket) and one verifier a finding, on the three
    files and this ticket: 10 findings, all confirmed, all fixed before the commit. Two major: the read now refuses
    unless gorgona8 leads the store with E180's runs on its disk (it would have read with the store and E180 checks
    skipped). Minor: the selftest gives M, K and KC distinct offsets and asserts each read from its own column; the
    chain checks the tables against the tracked `datasets/external_tables.sha256` before the queues; "mixed" covers
    "no loss to split" and "unclear"; the expectation's 0.6651 credited to E180 (gorgona8), not E178; KC labelled as
    not an E180 readout; the cell-minutes 2,200; the dead-parent rule covers a lost tunnel; the title's date stamped
    at the commit.
  - **Data:** `SHA256SUMS` byte-equal on both machines and every file passing it on both (23:17); `bash
    datasets/tables_manifest.sh check` passes on gorgona8.
  - Rerun on the final files, every command exit 0:

  ```
  $ uv run --python 3.11 python -B scripts/experiments/mimic_wide_steps_h_run.py --selftest
  selftest passed: 27 cells (E180's arms ['D', 'D10k', 'D10kS', 'M', 'M10k', 'M10kS'], variants ['mimic-wide_natural', 'mimic-wide-donor_tmatch_20nan', 'mimic-wide-donor_mcar_20nan'], seeds [42, 7, 13]); 8 queues dealt cell by cell, longest first by expected medusa1 minutes, loads [262, 262, 278, 272, 272, 292, 260, 305]; refusals (host, threads, cell, queue) with the hostname stubbed, --todo resuming; from train's own Namespace, loss checkpoint, no calibration, DECODE_PATIENCE 0, and per variant the capped arm differing from the full one in TRAIN_ROWS only and the matched-steps arm in TRAIN_ROWS, EPOCHS_PRE and EPOCHS_DECODE only; 27 cells with the configuration equal to E180's run's but for DECODE_CHECKPOINT and ['DECODE_HUBER_DELTA', 'DECODE_SW_WEIGHT'] at their defaults
  $ uv run --python 3.11 python -B scripts/experiments/mimic_wide_steps_h_report.py --selftest
  selftest passed: E180's reading (rows, steps, both, no loss to split) and mimic/17's rule on the primaries (supported, refuted, mixed); on 27 fabricated cells the read's contrasts come out rows and refuted, M beside on the natural table only, K and KC on the donor variants only, each read from its own column; the store rule refuses a RUNNING parent unless a KILLED line (column 0) names it
  $ uv run --python 3.11 python -m mypy --config-file pyproject.toml scripts/experiments/mimic_wide_steps_h_run.py scripts/experiments/mimic_wide_steps_h_report.py
  Success: no issues found in 2 source files
  $ bash -n scripts/experiments/mimic_wide_steps_h_chain.sh
  (no output, exit 0)
  $ uv run --python 3.11 pytest tests/unit/test_typing_gate.py tests/unit/test_experimentation_log_index.py -q -p no:cacheprovider
  3 passed
  ```
- **2026-12-11 23:49 GMT-3, launched (no score).** Commit 643ca4b pushed; medusa1's untracked runner copy and smoke
  script removed, then `git pull` to 643ca4b (cards at 2 MiB). Chain started from a login shell: "source freeze at
  643ca4b against 643ca4b, the tables match the tracked list, runner --selftest passed; cards 2 2 MiB" and "queues 1
  to 8 start" at 23:48:16; the eight first cells are the matched-steps arms (`M10kS`, `D10kS`). Both cards at 3,494
  MiB and 99%. The leader's store holds 8 `RUNNING` source parents under the tag, host `medusa`, `loss`/`none`.
- **2026-12-12 01:20 GMT-3, first cell, early check (no score).** The first cell logged done at 01:15:49
  (`D10kS_mimic-wide-donor_tmatch_20nan_s42`, queue 6, 87 min with seven others on the cards). `rsync -a` of medusa1's
  `results/` to gorgona8's copy exit 0; `--checks --partial` there exit 0, stderr empty: "checks passed: 1 of 27
  cells; …; 1 against E180's runs' configuration and cell counts; store: one FINISHED parent per cell with host medusa,
  tags loss, none and 0, none RUNNING but a KILLED line's, its mirror". The store query and the E180 checks met a
  real cell for the first time. The checks print the cell's fold walls only (15 to 18 min a fold).
- **2026-12-12 05:02 GMT-3, chain ended, full checks (no score).** medusa1's chain logged at 04:59: "queues ended: 27
  done, 0 failed", `--checks --partial` exit 0 there, "source freeze still holds at the end", "chain end". On
  gorgona8 (leader, epoch 5): `rsync -a` of medusa1's `results/` exit 0; the md5 lists of both sides, 486 files each,
  equal. `--checks` with `QUEUE_STATE` set to gorgona8's state exit 0, stderr empty: "checks passed: 27 of 27 cells;
  one finished run each, five folds, loss checkpoint, no calibration, DECODE_PATIENCE 0; H and the readouts beside with
  no null; a (variant, seed)'s arms configured as E180's and with equal cell counts per fold; 27 against E180's runs'
  configuration and cell counts; store: one FINISHED parent per cell with host medusa, tags loss, none and 0, none
  RUNNING but a KILLED line's, its mirror". The store's parents under the tag: 27, all FINISHED, host medusa,
  `loss`/`none` (M, M10k, M10kS 3 each; D, D10k, D10kS 6 each), each with one mirror. The artifacts live on
  medusa1's disk (`/scratch/diogoneiss/TRIDENT/mlruns/20/...`): their `raw_fold_metrics.csv` sha256, taken there over
  ssh, equal to the copy's on 27 of 27. No dead parent, so no amendment for one. Fold walls 3 to 36 min (the
  matched-steps arms 15 to 36).

## Outcome (2026-12-12 05:05 GMT-3): refuted, at H too the loss is rows

The 27 cells ran on medusa1 between 23:48 GMT-3 on 2026-12-11 and 04:59 GMT-3 on 2026-12-12, none failed; the
copy, the full checks and the artifacts' sha256 passed on gorgona8 (note of 05:02). Read once on gorgona8 (leader,
epoch 5), launched 05:04 GMT-3 at `ddc47ad` with `QUEUE_STATE` set to gorgona8's state: exit 0, stderr empty, stdout
80 lines, sha256 `1fed1b44466a2e60b575abd19f0062dc7662c38f236719947e27dad951c1825e`. The printout, unedited (its hash
is that of the block below):

```
  D mimic-wide-donor_mcar_20nan s7: total minutes per fold 12 to 17
  D10k mimic-wide-donor_mcar_20nan s7: total minutes per fold 4 to 5
  D10kS mimic-wide-donor_mcar_20nan s7: total minutes per fold 24 to 26
  D mimic-wide-donor_mcar_20nan s13: total minutes per fold 14 to 16
  D10k mimic-wide-donor_mcar_20nan s13: total minutes per fold 3 to 6
  D10kS mimic-wide-donor_mcar_20nan s13: total minutes per fold 24 to 26
  D mimic-wide-donor_mcar_20nan s42: total minutes per fold 9 to 12
  D10k mimic-wide-donor_mcar_20nan s42: total minutes per fold 5 to 12
  D10kS mimic-wide-donor_mcar_20nan s42: total minutes per fold 15 to 26
  D mimic-wide-donor_tmatch_20nan s7: total minutes per fold 12 to 16
  D10k mimic-wide-donor_tmatch_20nan s7: total minutes per fold 5 to 6
  D10kS mimic-wide-donor_tmatch_20nan s7: total minutes per fold 21 to 26
  D mimic-wide-donor_tmatch_20nan s13: total minutes per fold 13 to 16
  D10k mimic-wide-donor_tmatch_20nan s13: total minutes per fold 5 to 6
  D10kS mimic-wide-donor_tmatch_20nan s13: total minutes per fold 21 to 26
  D mimic-wide-donor_tmatch_20nan s42: total minutes per fold 14 to 17
  D10k mimic-wide-donor_tmatch_20nan s42: total minutes per fold 4 to 5
  D10kS mimic-wide-donor_tmatch_20nan s42: total minutes per fold 15 to 18
  M mimic-wide_natural s7: total minutes per fold 18 to 24
  M10k mimic-wide_natural s7: total minutes per fold 3 to 5
  M10kS mimic-wide_natural s7: total minutes per fold 32 to 34
  M mimic-wide_natural s13: total minutes per fold 20 to 24
  M10k mimic-wide_natural s13: total minutes per fold 3 to 6
  M10kS mimic-wide_natural s13: total minutes per fold 30 to 36
  M mimic-wide_natural s42: total minutes per fold 19 to 22
  M10k mimic-wide_natural s42: total minutes per fold 4 to 6
  M10kS mimic-wide_natural s42: total minutes per fold 23 to 24
checks passed: 27 of 27 cells; one finished run each, five folds, loss checkpoint, no calibration, DECODE_PATIENCE 0; H and the readouts beside with no null; a (variant, seed)'s arms configured as E180's and with equal cell counts per fold; 27 against E180's runs' configuration and cell counts; store: one FINISHED parent per cell with host medusa, tags loss, none and 0, none RUNNING but a KILLED line's, its mirror

# E225 read: E180's arms at H (loss checkpoint, no calibration), medusa1, seeds 42/7/13
mimic-wide_natural (masked cells, H): full F 0.6654, capped C 0.6818, capped at the full table's steps S 0.6854
  C - F (E177's contrast): +0.0164 [+0.0157, +0.0171], by seed +0.0172, +0.0156, +0.0164 -> worse
  S - C (steps, rows fixed): +0.0036 [+0.0026, +0.0047], by seed +0.0024, +0.0051, +0.0033 -> worse
  S - F (rows, steps fixed): +0.0200 [+0.0192, +0.0209], by seed +0.0197, +0.0208, +0.0197 -> worse
  share of C - F the steps recover: -22% -> the loss belongs to: rows
  beside, means only (not fold-paired), against E178's TabPFN v2 on gorgona8: F -0.0990, C -0.0826, S -0.0790
mimic-wide-donor_tmatch_20nan (induced cells, H): full F 0.9087, capped C 0.9195, capped at the full table's steps S 0.9215
  C - F (E177's contrast): +0.0108 [+0.0096, +0.0120], by seed +0.0116, +0.0102, +0.0106 -> worse
  S - C (steps, rows fixed): +0.0019 [+0.0005, +0.0033], by seed +0.0022, +0.0024, +0.0012 -> worse
  S - F (rows, steps fixed): +0.0127 [+0.0114, +0.0141], by seed +0.0137, +0.0126, +0.0118 -> worse
  share of C - F the steps recover: -18% -> the loss belongs to: rows
  beside, means only (not fold-paired), against E178's TabPFN v2 on gorgona8: F -0.0575, C -0.0467, S -0.0447
mimic-wide-donor_mcar_20nan (induced cells, H): full F 0.7176, capped C 0.7312, capped at the full table's steps S 0.7335
  C - F (E177's contrast): +0.0136 [+0.0118, +0.0154], by seed +0.0134, +0.0145, +0.0130 -> worse
  S - C (steps, rows fixed): +0.0023 [+0.0009, +0.0037], by seed +0.0037, +0.0009, +0.0023 -> worse
  S - F (rows, steps fixed): +0.0159 [+0.0144, +0.0174], by seed +0.0170, +0.0154, +0.0153 -> worse
  share of C - F the steps recover: -17% -> the loss belongs to: rows
  beside, means only (not fold-paired), against E178's TabPFN v2 on gorgona8: F -0.0040, C +0.0096, S +0.0119
PRIMARIES (natural, tmatch) at H: ['rows', 'rows'] -> refuted (fold-pair t, seed agreement, margin 1% of the full arm's mean; supported: both steps or both; refuted: both rows; mixed: otherwise)

Beside, no call: the same contrasts at E180's readout on these cells (M on the natural table, K on the donor variants; KC beside, not an E180 readout)
mimic-wide_natural (masked cells, M): full F 0.6652, capped C 0.6811, capped at the full table's steps S 0.6839
  C - F (E177's contrast): +0.0158 [+0.0153, +0.0163], by seed +0.0155, +0.0156, +0.0164 -> worse
  S - C (steps, rows fixed): +0.0028 [+0.0022, +0.0034], by seed +0.0031, +0.0029, +0.0024 -> worse
  S - F (rows, steps fixed): +0.0186 [+0.0178, +0.0194], by seed +0.0186, +0.0185, +0.0188 -> worse
  share of C - F the steps recover: -18% -> the loss belongs to: rows
  readings at M: {'mimic-wide_natural': 'rows'}
mimic-wide-donor_tmatch_20nan (induced cells, K): full F 0.9086, capped C 0.9188, capped at the full table's steps S 0.9204
  C - F (E177's contrast): +0.0103 [+0.0093, +0.0112], by seed +0.0108, +0.0098, +0.0102 -> worse
  S - C (steps, rows fixed): +0.0016 [+0.0006, +0.0026], by seed +0.0020, +0.0020, +0.0009 -> worse
  S - F (rows, steps fixed): +0.0119 [+0.0109, +0.0129], by seed +0.0128, +0.0117, +0.0111 -> worse
  share of C - F the steps recover: -16% -> the loss belongs to: rows
mimic-wide-donor_mcar_20nan (induced cells, K): full F 0.7171, capped C 0.7303, capped at the full table's steps S 0.7321
  C - F (E177's contrast): +0.0132 [+0.0120, +0.0143], by seed +0.0137, +0.0125, +0.0133 -> worse
  S - C (steps, rows fixed): +0.0018 [+0.0005, +0.0032], by seed +0.0015, +0.0024, +0.0016 -> worse
  S - F (rows, steps fixed): +0.0150 [+0.0138, +0.0162], by seed +0.0152, +0.0149, +0.0149 -> worse
  share of C - F the steps recover: -14% -> the loss belongs to: rows
  readings at K: {'mimic-wide-donor_tmatch_20nan': 'rows', 'mimic-wide-donor_mcar_20nan': 'rows'}
mimic-wide-donor_tmatch_20nan (induced cells, KC): full F 0.9086, capped C 0.9185, capped at the full table's steps S 0.9198
  C - F (E177's contrast): +0.0100 [+0.0090, +0.0110], by seed +0.0106, +0.0094, +0.0099 -> worse
  S - C (steps, rows fixed): +0.0013 [+0.0003, +0.0023], by seed +0.0014, +0.0018, +0.0008 -> worse
  S - F (rows, steps fixed): +0.0113 [+0.0105, +0.0121], by seed +0.0119, +0.0111, +0.0107 -> worse
  share of C - F the steps recover: -13% -> the loss belongs to: rows
mimic-wide-donor_mcar_20nan (induced cells, KC): full F 0.7171, capped C 0.7302, capped at the full table's steps S 0.7317
  C - F (E177's contrast): +0.0130 [+0.0120, +0.0141], by seed +0.0137, +0.0123, +0.0131 -> worse
  S - C (steps, rows fixed): +0.0015 [+0.0003, +0.0027], by seed +0.0012, +0.0021, +0.0013 -> worse
  S - F (rows, steps fixed): +0.0146 [+0.0136, +0.0155], by seed +0.0149, +0.0144, +0.0144 -> worse
  share of C - F the steps recover: -12% -> the loss belongs to: rows
  readings at KC: {'mimic-wide-donor_tmatch_20nan': 'rows', 'mimic-wide-donor_mcar_20nan': 'rows'}
Beside, no test: E180's readings at its readout (gorgona8, mimic/17): {'mimic-wide_natural': 'rows', 'mimic-wide-donor_tmatch_20nan': 'rows', 'mimic-wide-donor_mcar_20nan': 'rows'}; at H here: {'mimic-wide_natural': 'rows', 'mimic-wide-donor_tmatch_20nan': 'rows', 'mimic-wide-donor_mcar_20nan': 'rows'}
```

- **Call: refuted** (expectation written before the first cell: refuted about 75, mixed about 20, supported about 5).
  Both primaries read "rows" at H. The premise holds on all three variants: the capped arm is worse than the full
  one at H by +0.0164 (natural), +0.0108 (`tmatch`) and +0.0136 (`mcar`), every seed agreeing. Giving it the full
  table's optimizer steps recovers none of it: S is slightly worse than C, by +0.0036 (natural) and +0.0019
  (`tmatch`), every seed agreeing, so it is further from F (+0.0200, +0.0127); the share recovered is −22% and −18%.
- **Meaning, as written before the first cell:** at H too, the 10,000-row decoder's loss is the rows; E180's
  sentence holds at the deployable readout. `mimic-wide` only, seeds 42/7/13, one machine (medusa1); no default
  change and no ADR.
- **Secondary, no rule:** `mcar` reads "rows" too (S − C +0.0023, share −17%).
- **Beside, no call:** on these cells the reading is "rows" at every readout printed, M on the natural table and K
  and KC on the donor variants. These share the cells and the trajectory with H, so they are not independent of it,
  and they are not ranked against it.
- **E180's readings beside, no test:** "rows" on all three at its readout. E180's runs carry host `gorgona8` and
  these `medusa`, so the comparison crosses the machine as well as the readout; the readings are set side by side as
  the last line prints them, and no number is differenced.
- **TabPFN v2 beside:** the arms' means minus E178's TabPFN v2 means as printed (gorgona8, not fold-paired, another
  machine): F −0.0990, C −0.0826, S −0.0790 (natural); −0.0575, −0.0467, −0.0447 (`tmatch`); −0.0040, +0.0096,
  +0.0119 (`mcar`). No claim is made from them. On `mcar` the capped arms' means sit above TabPFN's at K too (C
  0.7303 against 0.7216), so that is not an H finding.
- **2026-12-12 05:07 GMT-3, after the Outcome (no new score):** the 45 numbers of the log's E225 Results table were
  checked by script against `read.out`: all present; the Index row's six values are these, rounded to three places.

# Do the large-table defaults hold at H under MCAR? E104's, E116's and E109's trainings read again at the deployable readout (E229; pre-registered 2026-12-12 10:48 GMT-3)

This ticket was written and committed before the study's first cell. The smoke runs inside the chain, after the
commit, on its own tag and state, and prints no score (Design). Every cell retrains a recorded cell on the machine
that recorded it.

- **Why:** pendigits' and letter's promoted files carry three decisions read on K or KC, never on H:
  - ADR 0036 (P600: batch 1024, both learning rates ×4, 600 decode epochs, at 20 and 40nan), from E104 (ticket
    [41](41-large-batch-rule.md)), and its amendment to `pendigits_60nan`, from E109 (ticket
    [44](44-large-batch-pendigits-60nan.md));
  - ADR 0037 (the bigger encoder, 4 layers, feed-forward 256, final norm, at 40 and 60nan), from E116 (ticket
    [47](47-bigger-encoder-confirmation.md)).
  - ADR 0024 as amended on 2026-12-09 makes H, the loss checkpoint with no calibration, the headline of every claim.
    E218 (ticket [105](105-encoder-off-mcar-h.md)) read ADR 0037's evidence off MCAR at H; under MCAR, the
    mechanism the files are promoted for, nothing was read at H. The plan says a contrast between two trainings
    cannot be estimated ([2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md)).
- **The user's decision (2026-12-12, about 09:59 GMT-3), label verbatim: "1 na gorgona8, 2 na medusa1
  (Recomendado)".** Option 2 read: "Configuração das tabelas grandes em H sob MCAR: os defaults promovidos de
  pendigits e letter (ADR 0036, lote grande P600; ADR 0037/0018, encoder maior) foram aceitos lendo K; segunda leitura
  em H dos treinos do E104 e do E116 com portão de igualdade, 54 células, ~4-5 h na medusa1 mais ~6-7 h na gorgona8."
  E109 is added as block Q (6 cells, about 20 min on medusa1): `pendigits_60nan`'s P600 rests on it alone, and it is
  ADR 0036's. ADR 0018 at 20nan (E38) cannot be read again (before the torch bump of 2026-10-28, no paired arm) and is
  not in this study.
- **Task:** T86 (the results on H).
- **Code (new files only; no existing file changes):** `scripts/experiments/large_tables_h_run.py` (the runner:
  blocks keyed by seed, each cell's recorded `hyperparameters.json` as `hyperparams_override` plus ADR 0024's recipe
  `--decode_checkpoint loss --decode_calibration none --score_induced_checkpoint --score_calibrated`; refuses a unit
  on the wrong machine, threads other than 4, or no CUDA), `large_tables_h_report.py` (`--selftest`, `--checks
  [--partial]`, `--gate`, the read), `large_tables_h_chain.sh` (freeze, CSV md5, selftests, the smoke on medusa1,
  queues). Forked from E218's runner and report. mypy strict passes; both selftests pass on gorgona8 in both modes
  (Notes). Built by a subagent from a scoping workflow's design, then reviewed (Notes).

## What is already seen (no score of this study was read)

- **The recorded verdicts:** E104 replicated (P600 better on 4 of 4), E109 supported, E113 and E116 better on 4 of 4
  (tickets 41, 44, 47, and ADR 0036 and 0037), all on K at 20nan and KC at 40 and 60nan. The scoping workflow
  printed ticket 41's and 47's verdict lines and E101 to E103's and E113's relative ranges while reading them.
- **E218 (ticket 105):** the bigger encoder at H under MAR and MNAR, 12 of 12, its lead smaller at H on block A.
- No H readout of these 54 trainings exists: `large_batch.py` ran them with MLflow off and its fold files hold K and
  the uncalibrated K only.

## What this study is and is not (disclosures)

- **A second readout of the recorded trainings, if the gate passes.** Same machine, card model, threads, torch
  2.11.0, recorded configuration, decode patience 0, so one trajectory whatever the checkpoint. If a model line of the
  gate differs on any cell, the study stands on its own runs, a rerun on the recorded seeds, and a dated note lists
  what differed (E218's consequences, ticket 105).
- **The baselines:** the baseline cache predates part of the record, so the first arm may refit them; a refit was
  bit-equal in E218. A baseline-only difference leaves the primary untouched.
- **Never pooled** with E101 to E121 or E218; K's and KC's arm differences are printed beside, never differenced
  against H's.
- **Configuration:** each arm is pinned to its record, not to today's promoted files (at 40nan E104's two arms use
  the small encoder, before ADR 0037). The read speaks of the recorded configurations at H.
- MCAR only; pendigits and letter; no default and no ADR change by this study.

## Hypothesis and expectation (the lead's guess, written before the first cell)

- **Block P (ADR 0036, E104):** P600 better than M450 at H. Expectation: holds about 60, partial 30, does not hold 10
  (H may sit at an earlier epoch where 600 epochs matter less).
- **Block E (ADR 0037, E116):** BIG better than SMALL at H. Expectation: holds about 70, partial 25, does not hold 5
  (E218 held off MCAR at H).
- **Block Q (E109):** P600 better at H on `pendigits_60nan`. Expectation: supported about 60.

## Design and rule (fixed before the first cell)

- **Block P (E104, 24 cells):** `pendigits` and `letter` at 20 and 40nan; arms `M450` (batch 256, base learning
  rates, decode 450) and `P600` (batch 1024, learning rates ×4, decode 600), each with its recorded encoder (the big
  one at 20nan, the small one at 40nan); seeds 1357 (gorgona8), 2468 and 3579 (medusa1).
- **Block E (E116, 24 cells):** `pendigits` and `letter` at 40 and 60nan; arms `SMALL` (2 layers, feed-forward 32,
  no final norm) and `BIG` (4, 256, layer norm) over E116's recorded configuration; seeds 6161 (gorgona8), 7171 and
  8181 (medusa1).
- **Block Q (E109, 6 cells):** `pendigits_60nan`; arms `M450` and `P600`, small encoder; seeds 2121, 3232, 4343
  (medusa1).
- **Per cell:** both arms of a (block, variant, seed) in one queue on the machine that recorded it (ADR 0035). The
  resolved configuration must equal the record on every key but `DECODE_CHECKPOINT` (induced to loss) and
  `DECODE_CALIBRATION` (to none), and the keys added since must be today's defaults (`DECODE_HUBER_DELTA` 0,
  `DECODE_SW_WEIGHT` 0, `TRAIN_ROWS` 0, `DECODE_METRIC impute_score`).
- **The gate (no score, counts only, never blocks):** per fold, the loss and induced checkpoint epochs, K beside
  against the recorded K (the headline at 20nan, the recorded uncalibrated family at 40 and 60nan), K on masked cells,
  every baseline column apart, and KC beside against the recorded headline at 40 and 60nan; within 1e-9.
- **Per variant:** second arm minus first on the induced `impute_score` at H, relative to the first arm, 15 fold pairs,
  `report_common.verdict`, 1% SESOI (E104's, E109's and E116's rule, readout changed).
- **Calls (quoted from tickets 41, 47 and 44, "replicated" read as "holds"):**
  - **Block P and block E:** **holds** if better on 3 or more of the 4 variants and worse on none; **does not
    hold** if better on 1 or fewer or worse on any; **partial** otherwise.
  - **Block Q:** **supported** if better; **not supported** otherwise.
- **Beside, no call:** the same difference on the masked cells at H; the arm difference at K and at KC (the recorded
  study's readout named; by the gate, its numbers); per arm H − K and H − KC; each arm at H against the bar's best
  baseline (margin 1% of its mean, the member named in the report only); checkpoint epochs per arm; wall time.
- **What each call means, written now:**
  - **holds / supported:** ADR 0036's (or 0037's) statement is also found at the deployable readout.
  - **does not hold / not supported:** the gain was read only with the oracle epoch (20nan, K) or the oracle epoch and
    calibration (40 and 60nan, KC); whether the ADR's scope stays, is marked as an oracle-readout result or is
    narrowed, and whether the promoted files keep P600 or the bigger encoder, is the user's decision.
  - **partial:** the per-variant lines go to the user as they are. Nothing changes without the user.
- **Read once,** on gorgona8, after all 54 cells, with medusa1's results copied to `<state>/medusa1/results`: the
  report with no argument, which runs the full checks and refuses a partial set, and refuses unless medusa1's own
  last `--checks` (copied to `<state>/medusa1/checks.out`) passed on its 38 cells against their records.

## Checks (no score)

`--checks [--partial]`: one finished run per cell; the recipe, patience 0 and the configuration rule above against
each cell's record (medusa1's cells against their records on medusa1, by its own `--checks`); on gorgona8 the store:
one FINISHED parent per cell under `experiment = large-tables-h-2026-12-12`, host `medusa` or `gorgona8` as the unit
says, `loss`/`none`, none RUNNING, each with its mirror.

## Frozen until both machines' chains end

`src/`, `train.py`, `datasets/`, `pyproject.toml`, `uv.lock`, `c15_queue.sh`, the three new files, `report_common.py`,
`large_batch.py` and the `scripts` packages' `__init__.py`; by md5 (equal on both machines) the six MCAR CSVs and
their two complete siblings (`pendigits_00nan`, `letter_00nan`, the gaps' truth). The launch commit is written to
each state's `launch` on the first start; a relaunch, and gorgona8's start, refuse any other.

## Machines and schedule

- **medusa1 (first):** the smoke (one unit a card, seed 9904, five decode epochs, its own tag and state; `--checks`
  on it must exit 0), then four queues, 1 and 3 on card 0, 2 and 4 on card 1, four threads a cell: 19 units, 38
  cells, about 464 recorded cell-minutes, so about 2 to 3 h.
- **gorgona8 (after E228's chain ends):** two queues, 8 units, 16 cells, about 598 recorded cell-minutes, so about 5
  to 6.5 h. Its chain refuses while E228's trainers hold the card.
- **Cost stop (E218's):** if a queue's first first-arm cell takes more than twice its recorded time on that machine,
  that machine's queues stop between cells and the user is asked.

## Notes

- **2026-12-12 10:48 GMT-3, before the commit (no score).** On gorgona8: the runner's and the report's `--selftest` pass in the
  normal and the smoke mode (54 cells, units medusa1 19 and gorgona8 8 each once in its machine's queues; gorgona8's 8
  units against their recorded files: the pair differences, the recipe resolved, patience 0, the configuration rule;
  medusa1's 19 structural from the copied fold tables; the rules as truth tables; a made-up full read gives
  holds/holds/supported and does not hold/does not hold/not supported where built to); mypy strict clean; `bash -n`
  on the chain. The builder also ran the runner's selftest as medusa1 on medusa1's 38 recorded `hyperparameters.json`
  copied read-only (19 of 19 units) and found medusa1's six CSV md5s equal to gorgona8's.
- **Review before the launch (2026-12-12 10:48 GMT-3).** A review workflow (three dimensions, each finding verified adversarially)
  confirmed four low findings, all fixed before commit 672d202: on gorgona8 medusa1's 38 cells were checked only by
  the recipe and the pair rule, not against their records (the read now requires medusa1's own passed `--checks`);
  the freeze did not pin the complete siblings every induced score is computed against (their md5 added, equal on
  both machines); the launch commit was not recorded (now written on the first start, and gorgona8 refuses any
  commit but medusa1's); a failed smoke's cells could be reused after a fix (the smoke state is tied to the launch
  commit). Selftests and mypy pass again. Commit 672d202 went out with the stamp unfilled and without this note;
  this commit fills both (docs only, no frozen path changes).
- **2026-12-12 11:11 GMT-3, launched on medusa1, smoke passed (no score).** `git pull` to 11b37d1; the chain from a login shell at
  10:49: "source freeze at 11b37d1 against 11b37d1…, the eight CSVs' md5 and the runner's and report's --selftest
  passed", cards at 2 MiB. Smoke (seed 9904, five decode epochs, one unit a card) 10:49 to 11:11, 4 done, 0 failed;
  its `--checks` exit 0: "4 of 4 cells, five folds each; 4 against their recorded configuration but for the readout
  …; the 15 columns the read uses present with no null, H, K and KC keys as report_common resolves them …; baselines
  equal within the pair on 2 of 2 complete pairs". Four queues started 11:11 (1 and 3 on card 0, 2 and 4 on card 1).
- **Amendment (2026-12-13 21:25 GMT-3): gorgona8 lost, medusa1's 32 failed cells relaunched (no score read).**
  gorgona8 stopped answering on 2026-12-12 at about 12:14 GMT-3 (the leader's last good copy is of 11:57; since then
  `No route to host`). medusa1's trainings logged to gorgona8's store through the tunnel, so from 12:32 every cell
  failed on `ConnectionError` to `127.0.0.1:47731` (the chain ended at 13:16 with 6 done and 32 failed). The 4 cells
  done between 12:11 and 12:27 (`M450_letter_20nan` 2468 and 3579, `BIG_letter_60nan` 7171 and 8181) have their
  files here; their MLflow parents finished only in gorgona8's store, and reach this one at `reconcile`. medusa1
  promoted itself to leader on 2026-12-13 11:58 GMT-3 (epoch 6, after 24 h without contact). On the user's order
  ("ok, relance, nao vamos desperdiçar tempo de gpu") the four queues were relaunched by hand at 21:21 GMT-3 as
  designed (1 and 3 on card 0, 2 and 4 on card 1, four threads a cell, the same launch commit 11b37d1, the freeze
  intact), logging to this store; the 32 failed cells rerun unchanged and the 6 done are kept. gorgona8's 8 units
  wait for it. No change to design, seeds or rule.
- **2026-12-14 00:40 GMT-3, medusa1's half done (no score).** The 32 relaunched cells finished between 21:49 and
  00:33 GMT-3, none failed: 38 of 38 medusa1 cells are in. `--checks --partial` exit 0 (38 of 54, five folds each,
  against their recorded configuration but for the readout, baselines equal within the pair on 19 of 19) and `--gate`
  exit 0 (K beside equal on 38 of 38, KC on 30 of 30, baselines and configuration equal on 38 of 38); stderr empty.
  Its "store: left to gorgona8's checks (this store is a replica)" is stale: medusa1 leads since 2026-12-13. The read
  waits for gorgona8's 16 cells and the reconcile (four parents finished only in gorgona8's store).

# Does ADR 0018's bigger encoder at 20nan under MCAR hold at H? SMALL against BIG on fresh seeds (E231, T86; pre-registered 2026-12-14 01:23 GMT-3)

This ticket is written and committed before the study's first cell. There is no smoke and no gate (Design), and nothing
here prints a score.

- **Why:** ADR 0018 (the bigger encoder, 4 layers, feed-forward 256, final norm, on `pendigits_20nan` and
  `letter_20nan`) rests on E38, read on K at the 256/450 configuration of 2026-10-06. ADR 0024 as amended on 2026-12-09
  makes H (the loss checkpoint, no calibration) the headline of every claim.
  - E229 (ticket [114](114-large-tables-h.md)) reads ADR 0037's encoder at H under MCAR at 40 and 60nan (block E). It
    states that "ADR 0018 at 20nan (E38) cannot be read again (before the torch bump of 2026-10-28, no paired arm) and
    is not in this study".
  - E218 (ticket [105](105-encoder-off-mcar-h.md)) read ADR 0018's decision 4 (MAR and MNAR at 20nan) at H, block B.
  - So the bigger encoder at 20nan under MCAR, the case ADR 0018's decision 1 was made for, has no H reading and no
    recorded pair that could be read again. It has to be trained fresh.
- **The user's go (2026-12-14, about 00:45 GMT-3), verbatim: "ok, faça o 1 a 4. dou o ok para mover o e228 pra ca".**
  Item 3 of the list it answers: "Encoder grande contra pequeno a 20nan sob MCAR, em H (ADR 0018), GPU ~2 h, 12
  células: o E229 não cobre esse caso, e o E38 não pode ser relido". The design details below (seeds, queues, rule
  adaptation, schedule, no gate, no smoke) are the agent's proposal, built by a subagent, and are disclosed as such. The
  projection below is about 3 to 3.5 h, not the list's ~2 h (Machines and schedule).
- **Task:** T86 (the results on H), as tickets 102 to 114.
- **Code (new file only; no existing file changes):** `scripts/experiments/encoder_20nan_h_run.py`, which holds the
  runner, the checks and the read:
  - `train <arm> <variant> <seed>`, `--todo <q> 2` and `--units`, for `c15_queue.sh` with `QUEUE_RUNNER`,
    `QUEUE_STATE` and `QUEUE_THREADS=4`;
  - `--checks [--partial]` and `--read`, the one read;
  - `--selftest`.
  - It imports E229's frozen `large_tables_h_run.py` for its constants (`SMALL`, `BIG`, `RECIPE`, `THREADS`) and its
    two configuration checks (`pair_check`, `check_configuration`). It imports `large_tables_h_report.py` lazily for
    the fold-table reader, the column list and the arithmetic (`relative`, `absolute`), so the read is E229's
    arithmetic. Neither file is changed.
  - mypy strict passes, and `--selftest` passes on medusa1 (Notes).

## What is already seen (no score of this study was read)

- **E38's numbers (ADR 0018, the log's E38 entry):** on K at 256/450, ALL − R was −3.8% on pendigits and −5.6% on
  letter. These come from unpaired arms (ALL against E34's K on the same seeds).
- **E37's screening (the log's E37 entry):** ALL − R on `pendigits_20nan` at K, −0.0133, better (seeds 42, 7, 13,
  the configuration of 2026-10-05). letter was not in it.
- **E59's H line (ticket 14):** ALL − G at H at 40 to 80nan only, better on 2 of 6. There is no H line at 20nan in
  E37's, E38's or E59's tickets or in ADR 0018 (grepped).
- **E121's numbers at 20nan off MCAR (ADR 0018 decision 4):** BIG − M was −4.59% to −6.50% on the four variants, on
  P600. ADR 0036's and 0037's tables (E101 to E104, E109, E113, E116) were read this session.
- **E218 at H:** only the line in ticket 114: "the bigger encoder at H under MAR and MNAR, 12 of 12, its lead smaller at
  H on block A". Ticket 105's Outcome was not opened for this ticket.
- **Timings, not scores:**
  - medusa1's `progress.log` of E229 and of E218, for the cell wall times;
  - the `pretrain_seconds`, `finetune_seconds` and `total_seconds` columns (only those) of the fold tables of E229's
    20nan cells and E218's 20nan cells, for the projection.
- **The store's seed listing** (seeds only) of every run on any `pendigits` or `letter` variant.
- **E229 block P's P600 cells at 20nan** (seeds 2468 and 3579, medusa1, and 1357 on gorgona8) train BIG's exact
  configuration (asserted by `--selftest`, below) at H, on other seeds. Their scores are unread. E229's read waits for
  gorgona8 and may print them before or after this study's read. They are never pooled with this study, and E229 has
  no SMALL arm at 20nan.

## What this study is and is not (disclosures)

- **A fresh-seed study at H, not a second readout.** There is no recorded pair to retrain, so no record exists to gate
  against. The 15 fold pairs a variant are new.
- **It tests the encoder on top of P600, not E38's contrast.** Today's promoted 20nan files carry ADR 0036's P600
  (batch 1024, learning rates ×4, 600 decode epochs) and ADR 0018's encoder. BIG is that file, and SMALL is the same
  with the encoder undone (LAYERS 2, DIM_FEED 32, ENCODER_FINAL_NORM none), as E218 and E121 built their arms. E38 had
  both arms at 256/450, so a "holds" here speaks to the promoted configuration, not to ADR 0018's context at the time.
  - This is the first MCAR pair at 20nan with P600 in both arms. E121 had P600 in both arms off MCAR.
  - **P600 was chosen at 20nan with BIG in place.** E104 ran both its arms on the promoted 20nan files, which already
    carried ADR 0018's encoder (E229's `pair_check`, block P). SMALL therefore trains at a batch and learning rates
    chosen for BIG. A "holds" cannot separate the encoder from that co-tuning, and a "does not hold" is not weakened
    by it.
- **E38's rule is not used.** It covered three large variants (with electricity), unpaired against E34's K. The rule
  here is E121's two-variant rule, the one ADR 0018 decision 4 was taken on and E218 block B read at H. It is quoted
  word for word but for the readout.
  - E38's rule cut to these two variants ("supported if better on both and worse on none; refuted if worse on any;
    mixed otherwise") differs from E121's in one case only: no call on either variant is "mixed" there and "does not
    hold" here.
- **The SESOI is relative.** It is 0.01 on the per-fold relative difference (BIG − SMALL)/SMALL, as E229's, E104's and
  E116's `relative`, not an absolute margin of 1% of the opponent's mean. The absolute margin (1% of the second's mean)
  is used only on the lines beside: H − K, H − KC and arm against the bar.
- **Tables (ADR 0026).** `pendigits_20nan` and `letter_20nan` are development variants, the ones ADR 0018 was decided
  on. No confirmation table (`biodeg`, `nomao`, the twelve new OpenML tables) is read, and nothing is tuned or chosen
  here.
- **One machine.** medusa1 only (gorgona8 unreachable since 2026-12-12 12:14 GMT-3). Every cell runs on the RTX 5090s.
  E38 ran on gorgona8's RTX 3090 Ti, so the two are not comparable across hardware either.
- **MLflow is on.** Tag `experiment = encoder-20nan-h-2026-12-14` and `arm`; ADR 0034's `host` is `medusa`. medusa1
  leads (epoch 6), so the cells write its own store, `sqlite:///mlflow.db`, directly. The launch must come from a
  login shell started since medusa1 took the lead: `~/.bashrc` then unsets `MLFLOW_TRACKING_URI`, while a shell from
  the follower days still exports the dead tunnel (`http://127.0.0.1:47731`) and every cell would fail.
- **Never pooled with, and never differenced against,** E38, E121, E218, E229 or E104. K's and KC's arm differences are
  printed beside, never differenced against H's.
- MCAR only, two variants, no default and no ADR change by this study.

## Hypothesis and expectation (the lead's guess, written before the first cell)

- **BIG better than SMALL at H on both variants.**
- **Expectation:** holds about 70, partial 25, does not hold 5. E38 and E121 found −3.8% to −6.5% at K. E218 held off
  MCAR at H, with BIG's lead smaller at H in its block A. At 20nan, `auto` never calibrated, so H differs from the
  recorded K in the epoch only.

## Design and rule (fixed before the first cell)

- **Arms:**
  - `SMALL`: LAYERS 2, DIM_FEED 32, ENCODER_FINAL_NORM none.
  - `BIG`: LAYERS 4, DIM_FEED 256, ENCODER_FINAL_NORM layer.
  - Both are E229 block E's (`large_tables_h_run.SMALL` and `BIG`), each an override over the variant's own promoted
    file as resolved today (`datasets/hiperparams/{pendigits,letter}/<variant>.imputation.json`: BATCH 1024, LR_PRE
    0.00136, LR_DECODE 0.004, EPOCHS_DECODE 600, DECODE_PATIENCE 0).
  - Every cell also passes ADR 0024's recipe: `--decode_checkpoint loss --decode_calibration none
    --score_induced_checkpoint --score_calibrated`.
  - `--selftest` asserts that:
    - both arms resolve as `override`, with loss, none, patience 0 and both score flags;
    - the arms differ in the three encoder keys only (E229's `pair_check`, block E);
    - BIG equals the promoted file resolved with no override;
    - BIG equals E104's recorded P600 configuration at 20nan (s2468 and s3579 on medusa1's disk) on every key but the
      readout, with the four newer keys at their off values (E229's `check_configuration`).
- **Variants:** `pendigits_20nan` and `letter_20nan` (MCAR).
- **Seeds:** 2342, 3453 and 4564; five folds; 12 runs.
  - No run in medusa1's store has any of them on any variant: 88 distinct seeds over all runs, and `--selftest` counts
    0 runs on these variants at these seeds outside this study's tag.
  - They appear in no file under `docs/`, `scripts/`, `src/` or `datasets/hiperparams/`.
  - No directory on medusa1's `/scratch/diogoneiss` names them.
  - This matters because the store alone is not proof: studies run with MLflow off (E104's 1357, for one) are missing
    from it.
  - **Not checkable:** gorgona8's disk, and its store after the leader's last good copy of 2026-12-12 11:57 GMT-3.
    Those studies are in the tickets, which were grepped.
- **Units and queues:**
  - A unit is one variant and seed, SMALL then BIG in one queue on one card, so BIG reads the fold's baselines from
    the cache SMALL wrote. ADR 0035 asks for one machine; one card is stricter.
  - 6 units in two queues (`--todo <q> 2`): queue 1 `letter_20nan` 2342, `letter_20nan` 3453, `pendigits_20nan` 4564;
    queue 2 `pendigits_20nan` 2342, `letter_20nan` 4564, `pendigits_20nan` 3453. Queue 2 opens on pendigits, so the
    first complete pair (for the first `--checks --partial`) lands after about 25 min.
  - Four threads a cell (`QUEUE_THREADS=4`). `train` refuses another machine, another `QUEUE_STATE`, other threads
    and a missing CUDA device.
  - State: `/scratch/diogoneiss/trident-2026-12-14-encoder-20nan-h`.
- **Readout:** induced cells, the run's headline, which is H.
- **Primary:** per variant, BIG − SMALL on the induced `impute_score` at H, relative to SMALL (per-fold (BIG −
  SMALL)/SMALL), 15 fold pairs, the project's rule (`report_common.verdict`: 95% t interval of the fold differences
  excluding zero with every seed agreeing in sign), SESOI 1%.
- **Call (E121's rule, quoted from ticket 105 block B, "BIG" and "SMALL" as there):** **holds** if BIG is better on
  both and worse on none; **does not hold** if better on neither, or worse on any; **partial** otherwise (better on
  exactly one, worse on none). An "equivalent" or "no difference" counts as not better.
- **Secondary, no call:** per variant, BIG − SMALL on the masked cells' `impute_score` at H, relative, the mean of the
  seeds' fold means.
- **Beside, no call:**
  - BIG − SMALL at K and at KC, the same arithmetic.
  - Per arm, H − K and H − KC on the same trajectory.
  - Each arm at H against the bar's best baseline by `impute_score` (absolute, margin 1% of the bar's mean). The bar's
    member is named in the printout only; no thesis-facing sentence names a GBDT.
  - The loss and induced checkpoint epochs per arm, and the hours a run.
- **What each call means, written now:**
  - **holds:** ADR 0018's decision 1 is also found at the deployable readout, on the configuration the promoted
    files train today (with P600). The user may have ADR 0018 say which readout each of its numbers is on.
  - **does not hold:** at 20nan under MCAR, the gain was read only with the oracle epoch (K). Whether ADR 0018's scope
    stays, is marked as an oracle-readout result or is narrowed, and whether the two 20nan files keep the bigger
    encoder, is the user's decision.
  - **partial:** the per-variant lines go to the user as they are.
  - Nothing changes without the user.
- **No gate.** There is no recorded run at these seeds to compare with. The one tie to a record is configurational:
  BIG equals E104's P600 at 20nan, asserted by `--selftest` before the first cell.
- **No smoke.** The training path (an override plus the recipe, `train.main`, `c15_queue.sh`, four threads, MLflow to
  this store) is the one E229 ran on medusa1 between 2026-12-13 21:21 and 2026-12-14 00:33 GMT-3, 32 cells, none
  failed. `--selftest` resolves each cell's exact namespace. The first finished pair is checked instead: once queue
  2's first unit (`pendigits_20nan` 2342) ends, `--checks --partial` must exit 0 (no score), or both queues stop
  between cells. This is a manual step, since there is no chain script.
  - Before the commit, the store part of `--checks` was run on four real E229 parents (Notes).
- **Read once,** on medusa1, after all 12 cells: `--read` runs the full checks (refusing a partial set) and the store
  checks, then the per-variant lines and the call.

## Checks (no score)

`--checks [--partial]`:

- one finished run per cell (a cell with no summary is missing; `--partial` skips it), five folds;
- its `hyperparameters.json` equal to what `train` resolves for that cell (loss, none, patience 0, the arm's encoder,
  everything else the promoted file);
- the pair's arms differing in the encoder only;
- every column the read uses present with no null, and the H, K and KC keys as `report_common.readout_key` resolves
  them;
- `report_common.opponent(frame, "bar")` called on every run, printing nothing;
- a count of pairs whose baselines are equal;
- the store, read-only: one FINISHED parent per cell under the tag, host `medusa`, `decode_checkpoint = loss`,
  `decode_calibration = none`, `decode_patience = 0`, none RUNNING, each with its mirror.

## Frozen until the last cell

The following do not change until E231's last cell ends: `src/`, `train.py`, `datasets/`, `pyproject.toml`, `uv.lock`,
`c15_queue.sh`, `encoder_20nan_h_run.py`, `large_tables_h_run.py`, `large_tables_h_report.py`, `report_common.py` and
the `scripts` packages' `__init__.py`. E228 and E229 freeze most of these already.

## Machines and schedule

- **medusa1, card 1, after E228's block b.** E228 holds card 0 (block a, about 4 to 5 h) and card 1 (block b, about
  3 h), four queues a card, from 00:49 GMT-3 on 2026-12-14 (its `progress.log`). E231 starts when block b's four
  queues have each written `queue complete` to `/scratch/diogoneiss/trident-2026-12-14-occlusion-h-b/progress.log`,
  about 03:50 GMT-3 at the 3090 Ti's pace (the 5090's is unmeasured). It runs two queues on card 1, beside E228's
  block a on card 0. From a login shell, at the checkout root:

  ```
  for q in 1 2; do CUDA_VISIBLE_DEVICES=1 QUEUE_RUNNER=scripts/experiments/encoder_20nan_h_run.py \
    QUEUE_STATE=/scratch/diogoneiss/trident-2026-12-14-encoder-20nan-h QUEUE_THREADS=4 \
    setsid nohup bash scripts/experiments/c15_queue.sh $q 2 > /dev/null 2>&1 & done
  ```
- **What the projection rests on:** medusa1's `progress.log` of E229's relaunch and of E218. Both ran four queues, two
  a card, which is about the load here: two E231 queues on card 1 and E228's block a on card 0.
  - BIG's configuration is E229's `P600_*_20nan`, which read cached baselines: `letter_20nan` 42.7 and 43.5 min,
    `pendigits_20nan` 9.7 and 9.4 min.
  - SMALL at 20nan under MCAR with P600 has no record.
    - On MCAR letter, E229's own block E pair at 40nan (the same P600 base and encoders, SMALL fitting the baselines)
      ran SMALL about as long as BIG: 32.0 against 31.5 min at s7171.
    - E218's off-MCAR 20nan pairs show the same on letter (SMALL 17 to 18 min against BIG 15 to 23) and SMALL somewhat
      longer on pendigits (11 to 17 against 11 to 12 min).
    - So SMALL is taken at BIG's time on letter, 40 to 45 min, and at 11 to 17 min on pendigits.
  - A letter unit is then about 85 to 90 min, and a pendigits unit about 20 to 27 min.
  - Queue 1 (two letter units and one pendigits) takes about 190 to 207 min. Queue 2 takes about 125 to 145 min.
  - **Load moves a cell about 2x.** E229's letter_40nan pair at s8181 ran 15.5 and 15.7 min after the other card's
    queues had ended, half its s7171 time. MCAR letter_20nan's BIG (E229) also cost more than E218's off-MCAR letter
    20nan BIG. The plan takes the loaded MCAR numbers: 3.5 h, with about 2 h as the low end if card 0 is quiet.
- **About 3.2 to 3.5 h, ending about 07:05 to 07:20 GMT-3** on 2026-12-14, if block b ends at 03:50 GMT-3. That is
  more than the ~2 h of the user's list: letter's unit dominates and cannot be split, since a pair stays in one queue.
  The split is uneven because the units are.
- **Cost stop (E218's):** both queues stop between cells (`touch <state>/STOP`) and the user is asked if either of
  these takes more than twice its projection:
  - queue 2's first SMALL cell (pendigits, projected 11 to 17 min, so 35 min);
  - queue 1's first SMALL cell (letter, projected about 45 min, so 90 min).

## Notes

- **2026-12-14 00:59 GMT-3, before the commit (builder; no score).** On medusa1:
  - The store part of `--checks` was run, read-only, against E229's tag on its four `P600_*_20nan` parents.
    - It passed on `pendigits_20nan` 2468 and 3579: one FINISHED parent each, host `medusa`, loss/none/0, a mirror.
    - It refused both `letter_20nan` cells. Each has a FINISHED parent and a second parent still `RUNNING`, started
      2026-12-12 12:11 GMT-3, the run cut off when gorgona8 was lost.
    - E229's tag holds four such orphans: also `BIG_letter_60nan` 7171 and 8181, started 11:52 and 11:53. They are
      for E229's reconcile, not this study's. This study's check is right to refuse them.
  - The four real `hyperparameters.json` of those cells equal `expected("BIG", variant, seed)` exactly, so the exact
    equality `--checks` asserts holds on a real file.
  - `--selftest` passed: 6 units, 12 cells, each once in two queues; the seeds in no store run on these variants; both
    arms resolve as override with loss, none, patience 0 and both score flags; the arms apart in the encoder only;
    BIG equal to the promoted file and, on 12 of 12 unit-record pairs, to E104's P600 record at 20nan but for the
    readout; E121's rule as a truth table; the refusals of `train` and `todo`, each by its message, with `train.main`
    replaced by a function that raises; `--checks` refuses an empty state.
  - On made-up scores in a scratch directory, with a dead run beside each SMALL, the read gives holds, partial and
    does not hold where built to.
  - mypy strict is clean.
  - `--todo 1 2` and `--todo 2 2` print the six cells each, and refuse without `QUEUE_STATE`.
  - The state directory does not exist yet.
- **2026-12-14 01:09 GMT-3, adversarial review before the commit (no score).** On medusa1:
  - Re-run and passed: mypy strict on the file and on the whole tree (291 files), and `--selftest`.
  - The seeds are in no store run on any variant (tags and params). They are in no file under `docs/`, `scripts/`,
    `src/`, `tests/` or `datasets/hiperparams/`, and in no directory name under `/scratch/diogoneiss`.
  - `expected("BIG", ...)` equals the four E229 `P600_*_20nan` files. SMALL and BIG differ in the three encoder keys
    only.
  - The rule matches tickets 50 and 105 (block B) word for word.
  - The time figures were re-derived from the progress logs, times only: E229's and E218's.
  - E229's four RUNNING parents were confirmed by a status-only query.
  - The draft was corrected for:
    - E228's launch time (00:49, not 01:15);
    - the MLflow route (the leader writes the store directly);
    - ADR 0035's wording;
    - the task line (filed under T86 by the lead at the commit).
  - It also gained:
    - E37's and E59's lines under "already seen";
    - the co-tuning disclosure;
    - E38's rule compared with E121's.
- **2026-12-14 01:25 GMT-3, the drafts' open questions, closed by the lead at the commit** (the user is away until
  about 09:00 GMT-3): E121's two-variant rule as written; two queues on card 1 after block b, as scheduled (no queue
  moves to card 0); the read stays in the runner. The lead does the launch after block b's four `queue complete`
  lines, the first-pair `--checks --partial` and the cost stop.
- **2026-12-14 03:05 GMT-3, launched and first pair checked (no score).** Commit 91ff3ad; block b of E228 wrote its
  four `queue complete` lines by 02:43 GMT-3, and the two queues started on card 1 at 02:43:32 from a shell with
  `MLFLOW_TRACKING_URI` unset. The first SMALL cells took 10.9 min (pendigits) and 15.0 min (letter), under the cost
  stop's 35 and 90 min. After queue 2's first pair (`pendigits_20nan` 2342, 03:04), `--checks --partial` exit 0: "3 of
  12 cells, five folds each, each hyperparameters.json as train resolves it (loss, none, DECODE_PATIENCE 0) … the
  pair's arms apart in the encoder only on 1 of 1 complete pairs, baselines equal within the pair on 1; store: one
  FINISHED parent, host medusa, loss/none/0, none RUNNING, its mirror, for each of the 3".

## Outcome (2026-12-14 04:06 GMT-3, read once on medusa1): holds

12 of 12 cells finished between 02:43 and 04:05 GMT-3 on card 1, none failed; the frozen paths unchanged since
91ff3ad. `encoder_20nan_h_run.py --read`, exit 0; its full checks passed ("12 of 12 cells … the pair's arms apart in
the encoder only on 6 of 6 complete pairs, baselines equal within the pair on 6; store: one FINISHED parent, host
medusa, loss/none/0, none RUNNING, its mirror, for each of the 12"). The unedited printout is
`/scratch/diogoneiss/trident-2026-12-14-encoder-20nan-h/read.txt`.

- **Primary, BIG − SMALL at H, relative:** `pendigits_20nan` −5.14% [−5.96%, −4.32%], seeds −4.93/−5.89/−4.59%,
  better; `letter_20nan` −6.34% [−6.74%, −5.93%], seeds −5.82/−6.82/−6.37%, better. **Better on 2 of 2, worse on
  none → holds.**
- **Secondary, masked cells:** −6.10% and −6.13%.
- **Beside:** at K −5.07% and −6.30%, at KC −7.10% and −7.73%, all better. H − K is equivalent in every arm (+0.0002
  to +0.0006); H − KC is worse in every arm (+0.0023 to +0.0086, larger for BIG). Both arms beat the bar (knn10) at
  H, BIG by −0.050 on both variants. Epochs: loss and induced checkpoints both late (medians 501 to 551 of 600).
  0.10 to 0.20 h a run.

**Reading (the rule's "holds").** ADR 0018's decision 1, the bigger encoder at 20nan under MCAR, is also found at
the deployable readout, on today's promoted configuration (P600), by about the size E38 found at K (−3.8% and
−5.6% there, unpaired). The co-tuning disclosed above stands: P600 was chosen with BIG in place. The user may have
ADR 0018 say which readout each of its numbers is on. No default and no ADR change.

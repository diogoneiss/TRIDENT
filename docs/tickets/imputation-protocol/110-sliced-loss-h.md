# Does E184's sliced Wasserstein loss term lower the output's sliced score at H, the deployable readout? (E223; pre-registered 2026-12-11 15:03 GMT-3)

This ticket was written and committed before the study's first cell. It has no smoke run. Every cell's resolved
configuration was checked against its recorded run on gorgona8's disk before the commit (runner `--selftest`, 78 of 78
units, Notes). medusa1 holds no recorded run, so the chain's own `--selftest` there checks the deal, the refusals and
that LH's configuration equals CTRL's but for the weight. Each unit's two arms train one after the other in one queue on
one card. The chain ends with the report's `--checks --partial` and `--gate` on medusa1's cells. No cell is a second
readout of a recorded run.

- **Why:** E184 ([73](73-sliced-loss-term.md), T61) added a sliced Wasserstein term to the decode loss
  (`--decode_sw_weight 0.8`) and read it on 18 MCAR variants; E185 ([74](74-sliced-loss-larger-tables.md), T62) read it
  on the 8 larger ones. Both were mixed, and the term stayed off (`DECODE_SW_WEIGHT` 0). Both were read on the
  calibrated output of K or S, oracle readouts: K (ADR 0015) keeps the epoch that scores best on the validation rows'
  own gaps, S (E183, ticket 72) the epoch that scores best on their sliced score, and from 40nan both are calibrated on
  those gaps (ADR 0027). H, the loss checkpoint with no calibration (ADR 0024), is the only deployable readout. Step 2
  of the plan [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md) lists "the sliced loss term on H (78
  new cells against E174's H, about 7 h; the result was 'mixed, stays off')". A contrast between two trainings cannot
  be estimated from K (the plan, "What can and cannot be estimated"), so it is measured.
- **The user's go:** "concordo com tudo, va" (2026-12-09 15:24 GMT-3) to the plan, whose decision 5 amended ADR 0024:
  every new imputation study runs H as headline with calibration none, K and KC beside.
- **The user's decision (2026-12-11, about 13:00 GMT-3), label verbatim: "Termo sliced em H (Recomendado)".** The
  option read: "next Step 2 family in the plan's order: 78 new cells against E174's H, about 7 h; before, the result
  was mixed and the term stayed off; at H the question is whether that changes".
- **The user's decision on the machine (2026-12-11, about 14:20 GMT-3), label verbatim: "medusa1 agora, os dois
  braços".** The option read: "Retrain the H control and the sliced arm on medusa1, 156 cells, four per card. Fresh
  measurements, no gate against the recorded runs. Starts now; time similar, maybe less." It replaces the design first
  drafted for this ticket: 78 `LH` cells on gorgona8 after E214's chain, each a second readout of its E184/E185 `L`
  run, against E174's 78 recorded H runs. That draft was never committed and never ran (Departures (a); its checks are
  in the Notes).
- **Task:** T86 (state the imputation results on H, the deployable readout).
- **How this family was chosen (disclosure):** the family and its 78 (variant, seed) units were fixed in the plan on
  2026-12-09 at 13:27 GMT-3 (674bae0), before any H read of the plan. The user picked when it runs, and on which machine,
  after E215 to E222's outcomes. The variants and seeds are E184's and E185's, all of them; none was chosen on a read.
- **Code:** no training code changes, flags only. No file under `src/`, `train.py`, `datasets/`, `pyproject.toml` or
  `uv.lock` changes, and no frozen script of E184, E185, E174, E219 or E214 changes. The new scripts import them.
  - `scripts/experiments/sliced_loss_h_run.py` (new): 78 units, each with two cells. `CTRL` is E219's `RECIPE`
    (imported from `h_sentinel_run.py`: `--decode_checkpoint loss --decode_calibration none
    --score_induced_checkpoint --score_calibrated`) at `--decode_sw_weight 0`, today's default at H. `LH` is the same
    plus `--decode_sw_weight 0.8`. `train` refuses any host but medusa1 (`hostname` `medusa`), any thread count but 2
    and a machine with no CUDA device. `--todo <q> 8` deals the units longest first by their expected medusa1 wall to
    the least-loaded of eight queues, and prints each unit's `CTRL` cell and then its `LH` cell. `--units` lists the
    deal. `arguments` builds the Namespace `train` hands `train.main`, and every configuration check resolves that
    same Namespace (`load_hyperparameters`, as `resolve_training_request` does).
  - `scripts/experiments/sliced_loss_h_report.py` (new): `--checks [--partial]`, `--gate`, `--selftest` and the read.
    The read scores the ledgers by E182's code (`sliced_run.run`, group `reference`), as E184's `--tally` did, and
    restates E184's per-variant lines and E184's and E185's rules.
  - `scripts/experiments/sliced_loss_h_chain.sh` (new): the medusa1 chain, launched by hand after the push and a
    `git pull` on medusa1 (its checkout was at 213da7f on 2026-12-11, about 14:20 GMT-3). It refuses unless the
    leader's server answers `/health` through `MLFLOW_TRACKING_URI`. It does not wait for E214, which holds gorgona8's
    card only.
  - Both Python files pass mypy strict; both `--selftest` pass (Notes).

## What is already seen (no score was read for this ticket)

- **The term at K and S is published, per variant.** E184's Outcome (ticket 73): LS − S on `sw_score` better on 5 of
  18, worse on 2 (`biodeg_20nan`, `credit-g_80nan`), mixed; L − K better on 4 (`vehicle_40nan`, `biodeg_40nan`,
  `credit-g_20nan`, `spambase_20nan`), worse on 2 (`biodeg_20nan`, `kr-vs-kp_80nan`), mixed; the cost on
  `impute_score` worse on 6, better on none; per-variant levels of S, LS, K and L on all three scores and each arm
  against the best strong baseline. E185's Outcome (ticket 74): LS − S better on 4 of 8, worse on 2 (`pendigits_20nan`,
  `letter_20nan`), mixed; L − K better on 3 (`pendigits_40nan`, `pendigits_60nan`, `electricity_20nan`), worse on the
  same 2, mixed; `impute_score` worse on 6. With E184, "the term helps much on two (`spambase_20nan`,
  `electricity_20nan`), hurts much on two (`pendigits_20nan`, `letter_20nan`) and moves the rest by 0.03 or less".
  This study's guess (below) was written knowing all of it.
- **The default's `impute_score` level at H on this grid is published, on gorgona8.** E174's Outcome (ticket 67, read
  2026-11-12 18:05 GMT-3) printed the mean of H over its 15 test folds per variant (`missforest_hybrid.both_sides`:
  the `impute_score` of H's test-fold fills), beside the hybrids'. These are E174's 78 H runs on these variants and
  seeds. `CTRL` is the same configuration on another machine (E86: values differ per fold between gorgona8 and
  medusa1), so its `impute_score` level is expected near E174's but is not known. E174 printed no `sw_score` or
  `dist_score`, and no read has scored E174's ledgers by E182's code.
- **E174's H runs were read again on all 26 variants, on `impute_score` only.** E213 (ticket
  [100](100-hybrid-pick-diagnostic.md), the hybrid-pick diagnostic, read 2026-12-08 18:19 GMT-3) read E174's 78 units'
  offline cells (the hybrid's, built from H's test fills and TabPFN's) and printed per variant, on `impute_score`, the
  hybrids' gaps to TabPFN (a − tabpfn, c −
  tabpfn), the pick and weight counts and "shift model / tabpfn". It printed no `sw_score` or `dist_score` (none in
  tickets 67 and 100). E209 (ticket 96) read E184's K ledgers, not H.
- **E174's H stays beside, published only.** This study computes no difference against E174, and its read neither
  opens nor scores E174's runs. A thesis sentence that sets `CTRL`'s level beside E174's quotes ticket 67's numbers and
  names the machines.
- **Step 0b's sliced draft** (`sliced_h_report.py`, untracked, unregistered) never ran: its state
  `/scratch2/diogoneiss/trident-2026-12-09-sliced-h` does not exist on 2026-12-11. It would have scored E174's ledgers
  (gorgona8). This read prints the default's `sw_score` and `dist_score` levels at H on this grid from `CTRL`
  (medusa1), not from E174, so it does not stand in for the draft's level half on E174's runs. The draft's downstream
  half (the F1 of H's fills against gaps left missing, E186's cell) is untouched and stays unregistered.
- **Downstream use of the fills, E186 and E187** (tickets 75 and 76): S − K on a forest's macro-F1 +0.0035 (E186),
  not replicated on fresh seeds (+0.0018, E187); both on K and S ledgers, never on the term's arms and never at H. Not
  part of this study.
- **Other reads before this ticket's commit, none on these runs:** E215 to E222 (2026-12-10 and 2026-12-11; E222 read
  at 10:43 GMT-3), on other tables or other seeds. E214 (`nomao`) is not yet read. The user's decisions came at about
  13:00 and 14:20, after all of them.
- **Not seen:** `CTRL` and `LH` on any score; the default's `sw_score` or `dist_score` at H on this grid; any
  difference at H with the term.

## What this study is and is not (disclosures)

- **The term at H against the default at H, both trained fresh on medusa1, unit by unit.** A unit is (variant, seed).
  Its `CTRL` and `LH` cells run one after the other in one queue, so on one card (ADR 0035: a pair stays on one
  machine). The two arms differ only in `DECODE_SW_WEIGHT` (0 against 0.8): today's resolved configurations are equal
  on every other key for all 26 variants (runner `--selftest`), and so are the written `hyperparameters.json` of a
  unit's two cells (report `--checks`).
- **Each arm against its recorded configuration, on gorgona8's disk (configuration only).** `CTRL` resolves to the
  configuration of the unit's E184/E185 `K` run (the default trajectory, decode patience 0) and `LH` to its `L` run's,
  each but for `DECODE_CHECKPOINT` and `DECODE_CALIBRATION` (the readout), with `DECODE_HUBER_DELTA` 0.0 the only key
  added since. `CTRL` also equals E174's H run on every key E174 recorded, the readout included, and adds only the
  three keys E174 predates (`DECODE_HUBER_DELTA` 0.0, `DECODE_SW_WEIGHT` 0.0, `TRAIN_ROWS` 0). Checked on all 78 units
  (runner `--selftest` on gorgona8). No trajectory is shared with a recorded run: medusa1 trains them again.
- **No gate against the recorded runs (dropped, not informational).** E219's gate asked whether a cell was a second
  readout of its recorded run. Here none is: every cell trains on another machine, where E86 found per-fold values
  differ, so a count of equal epochs or K values would mean nothing. One line against the recorded runs stays, beside
  and never in a leave-out: hgb's `impute_score` per fold against the L run's (another machine). The same-machine gate
  below replaces E219's gate.
- **Readout:** the induced cells' test-fold ledgers of each run, which hold the headline's fills: H, uncalibrated, at
  every level, in both arms. E184 and E185 read the calibrated output from 40nan; here there is no calibration
  anywhere. K and KC are logged beside in both arms and are not read here; LH − CTRL at K is not E184/E185's published
  L − K (another machine), which the read sets beside each variant by name only, with no rescoring.
- **What H selects on.** The term is added only while the model trains (`self.training` in `src/models.py`), and the
  decode validation loss is computed in eval mode (`src/training/decoding.py`), so `decode/val_loss` is the plain
  reconstruction loss in both arms. LH's H is the epoch of lowest plain validation loss and never sees the term's
  objective. A null result therefore says the term's training does not carry to the deployable checkpoint, not that a
  selector aware of the term would find nothing.
- **Machine: medusa1 only**, by the user's decision (above). gorgona8 trains nothing for this study. It holds the copy
  and the leader's store, and the read runs there.
- **Threads: 2 a cell for the trainer**, eight cells at once: 16 of medusa1's 32 physical cores (Ryzen Threadripper
  7970X). This is the count of E174's, E184's and E185's cells, and of E221's eight medusa1 queues, whose walls the
  schedule rests on (below). At 4 a cell (32 threads) the schedule would rest on no measured wall, and the arms would
  share every core. **The baseline fits are not bounded by it:** lightgbm and missForest fit with `n_jobs=8`
  (`THREADS = 8` in `src/training/lightgbm_baseline.py` and `src/training/missforest.py`), outside `OMP_NUM_THREADS`.
  The baseline cache key holds the hostname (`baseline_cache._environment_digest`), the libraries, the baselines'
  sources and the fold's cells, never the model. So a `CTRL` cell whose folds medusa1 never fitted fits all four
  families (adr0007, lgbm, missforest, linear), and its `LH` cell then reads `CTRL`'s entries. All eight queues start on
  an `electricity` `CTRL` cell, so up to 64 baseline threads can run at once on 64 logical CPUs. The values do not
  depend on it (fixed seeds, lightgbm `deterministic=True`); the wall does (schedule).
- **`biodeg` is a confirmation table (ADR 0026 decision 3, the user, 2026-11-30), and E184's block holds three of its
  variants** (`biodeg_20nan`, `biodeg_40nan`, `biodeg_80nan`, 9 of the 78 units). E184's grid (2026-11-19) predates
  that decision, and the plan's 78 units keep it. E184's call stays on its 18 as registered, word for word. Nothing is
  chosen on `biodeg` (as tickets 93 and 100 said of it): its lines are read as confirmation lines, and any flag
  question to the user carries the E184 block's counts without `biodeg`'s three variants, which the read prints as a
  labelled reprint (below). The other 23 variants are levels of development tables. Among them, `vehicle` and `kc2` at
  40 and 80nan and `pendigits` and `electricity` from 40nan were E44's confirmation variants; ADR 0026 leaves their role
  open ("Not decided": new draws and levels of development tables, read by later decisions), and this study treats
  them so. Nothing here touches `nomao` or the new tables. MCAR only.
- **No default change and no ADR, whatever the result,** as E184 and E185 said. A supported call can only lead to a
  question to the user on the flag (below).

## Hypothesis and expectation (the lead's guess, written before the first cell)

- **Hypothesis:** at H the term lowers the output's `sw_score` (E184's hypothesis, read on the deployable output).
- **Expectation (percent):** on E184's 18, mixed about 70, refuted about 25, supported about 5; on E185's 8, mixed
  about 65, supported about 15, refuted about 20. Written under the first draft (LH against E174's recorded H, gorgona8)
  and left unrevised on the move to medusa1: the guess is about the term, not the machine.
- **Reasons:** at K and S the term moved the same few variants whatever the selector, so the effect looks like the
  training's, not the checkpoint's. `letter_20nan`'s loss was shown to be the term's at K (the kept epoch barely moves
  there), so `pendigits_20nan` and `letter_20nan` are expected worse at H too, which caps E185's block at mixed unless
  one of them turns. At 60 and 80nan K kept early epochs (`credit-g_80nan` 12, `kr-vs-kp_80nan` 21) where the term had
  few epochs to act; H keeps the lowest validation loss, often later, so a gain there is possible, but S kept late
  epochs too and LS − S found none at 60 to 80nan. Without calibration the output's spread differs from E184's read,
  which can move `sw_score` either way.

## Design and rule (fixed before the first cell)

- **Arms:** `CTRL`, the imputation defaults of the checkout with E219's `RECIPE` (`DECODE_SW_WEIGHT` 0, the default);
  `LH`, the same with `--decode_sw_weight 0.8` (E184's weight, fixed by its smoke on 2026-11-19 and kept by E185). MLflow
  tag `experiment = sliced-loss-h-2026-12-11`, `arm = CTRL` or `LH`. State on medusa1
  `/scratch/diogoneiss/trident-2026-12-11-sliced-loss-h`, cells under `results/<variant>_s<seed>_<arm>`; gorgona8's
  copy under `/scratch2/diogoneiss/trident-2026-12-11-sliced-loss-h/medusa1/results`.
- **Units:** E184's 18 variants (`kc2`, `vehicle`, `biodeg` at 20/40/80nan; `credit-g`, `kr-vs-kp` at 20/40/60/80nan;
  `spambase_20nan`) and E185's 8 (`pendigits_20/40/60/80nan`, `electricity_20/40/80nan`, `letter_20nan`), seeds
  101/202/303, five folds: 78 units, 156 cells, the 26 MCAR variants of E174 (asserted by `--selftest` against
  `hybrid_fresh_seeds.MCAR` and `sliced_loss_run.VARIANTS`). `pendigits` and `letter` use their promoted files (ADR
  0018 and 0037's bigger encoder where they apply), as the recorded runs did. The 26 data files are byte-equal on both
  machines (sha256, 2026-12-11, about 14:25 GMT-3).
- **Source freeze:** on a first start HEAD is the launch commit; on a relaunch, to rerun a failed cell, the launch
  commit is in HEAD's history. Always `git diff --quiet <launch> -- src train.py datasets pyproject.toml uv.lock
  scripts/experiments/sliced_loss_h_run.py scripts/experiments/h_sentinel_run.py scripts/experiments/c15_queue.sh`
  holds: the runner and the frozen runner it imports are included. The chain checks it again at its end and logs it.
  The report is not frozen; its `--checks` and `--gate` print no score.
- **Copy:** after the chain ends, on gorgona8: `rsync -a
  medusa1:/scratch/diogoneiss/trident-2026-12-11-sliced-loss-h/results/
  /scratch2/diogoneiss/trident-2026-12-11-sliced-loss-h/medusa1/results/` (plain `-a`, no `--ignore-existing`, so a
  file an earlier copy caught mid-write is refreshed; gorgona8's copy is never edited), then `--checks` and `--gate` on
  gorgona8.

### The read (all 156 cells and the full checks)

- **Measures:** each arm's test-fold ledgers scored by E182's code (`sw_score`, `dist_score`, `impute_score`) on the
  output at H, 15 (seed, fold) values a variant, fold-pair rule with seed agreement (`report_common.verdict`), margin
  0.01 of `CTRL`'s mean. A ledger must reproduce its run's logged headline `impute_score` within 1e-9, or the read
  stops.
- **Primary, two calls, never merged.** E184's rule and E185's, word for word but for the readout:
  - **E184's 18 variants:** LH − CTRL on `sw_score` over the variants whose shuffled control (from `CTRL`'s files)
    reaches 0.10: **supported** if better on half or more and worse on at most 2; **refuted** if better on a sixth or
    fewer; **mixed** otherwise.
  - **E185's 8 variants:** the same, with the worse allowance at most 1 (E184's 2 of 18 scaled to 8); refuted if
    better on a sixth or fewer (at most 1 of 8).
- **Secondary, no rule:** per block, LH − CTRL on `impute_score` (the cost) and `dist_score`; each arm's mean kept
  epoch, from its own `decode/loss_checkpoint_epoch`; each arm against E182's best strong-tier baseline (its refitted
  files, `/scratch/diogoneiss/trident-2026-11-18-sliced`, fitted on gorgona8 on the same folds, which the checks
  assert through the cell counts) on `sw_score` and `impute_score`, as E184 printed them.
- **Beside, no rule:** per variant, E184/E185's published L − K call on `sw_score` at the default output (tickets 73
  and 74, gorgona8), and per block the count of variants whose call at H equals it, with the ones that differ named.
  Then the 26 pooled as a tally, no call.
- **If the same-machine gate differs on any unit** (below), the read prints the two calls a second time without every
  variant holding a differing unit, labelled; the first calls stand. The line beside, against the recorded runs, never
  enters this leave-out.
- **The reprint for a flag question, always printed:** after the first calls (and the gate's reprint, if any), the read
  prints the calls again without `biodeg`'s three variants, labelled. It leaves out nothing else, so the gate never
  decides whether a flag question is asked. E184's block then
  holds 15 variants, under the same rule (worse on at most 2, better on half or more, refuted if better on a sixth or
  fewer); E185's block holds no `biodeg` and comes out as before. This reprint decides nothing on its own: the first
  calls stand, and it only sets which counts a flag question may cite.
- **What each call means, written now:**
  - **supported (a block):** at H, the deployable output, the term lowers the output's sliced score on half or more of
    that block's variants with at most the allowed losses; the line differs from K's "mixed". No default change: it goes
    to the user as a question on the flag, with the cost on `impute_score` beside.
  - **refuted:** at H the term lowers the sliced score on a sixth of the variants or fewer; "stays off" holds at H, more
    firmly than at K.
  - **mixed:** as at K; "mixed, stays off" holds at H. The per-variant calls are reported as they are, with no
    table-level sentence.
  - **no read (a block):** the shuffled control reaches 0.10 on none of that block's variants, so the block has no
    call; nothing is said about the term on it, and it stays off.
  - **The two blocks together.** The user's question is one ("at H, does that change?"), and the answer is stated from
    both calls, each named:
    - a flag question goes to the user only if at least one block is supported **and** that block is still supported
      in the reprint without `biodeg` (for E185's block the two are the same). It cites both blocks' calls, the
      reprint's counts and the cost on `impute_score`;
    - if E184's block is supported on its 18 but not on the 15 without `biodeg`, the result is reported as resting on
      a confirmation table: no flag question from that block;
    - if one block is supported and the other refuted, it is reported as table-specific (by block), with no sentence
      on the term at H overall; a flag question under the first bullet says so;
    - otherwise (both mixed, refuted or no read, in any combination), "stays off" holds at H, with each block's call
      named.
  - Whatever the calls: development tables, MCAR, seeds 101/202/303, one machine (medusa1); no default change and no
    ADR. The thesis sentence is the user's.
- **Read once,** on gorgona8 after the copy: `uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py`
  with no argument. It runs the full checks (refuses a partial set), prints the gate, scores both arms into
  `/scratch2/diogoneiss/trident-2026-12-11-sliced-loss-h/csv/<arm>/csv/` and prints the variants and the calls. No
  order against another read: E214's read prints nothing on these tables.
- **Lost cells.** A cell that fails reruns alone and unchanged until it finishes (the chain relaunched). No cell is
  dropped by choice. If one cannot finish, a dated amendment declares its unit with a line `LOST <variant> seed <seed>`
  at column 0 (both arms drop), and the read refuses the incomplete set; what then is the user's.
- **A killed cell's parent.** A cell killed by a signal (OOM, a killed batch) leaves its MLflow parent `RUNNING` for
  good, and the store is never hand-written. The store checks refuse any `RUNNING` parent of a cell, so the rule is
  fixed now: after the chain has ended and no trainer process holds the run, a dated amendment of this ticket names the
  dead parent with a line `KILLED <run id>` (32 hex characters) at column 0, and only parents so named are ignored. The
  cell still needs exactly one `FINISHED` parent (its rerun's) and one finished run directory. Nothing else changes.

## Gate (no score, never blocks)

`sliced_loss_h_report.py --gate` prints counts of units, never a value. Only units with both cells finished are
counted.

- **Same machine, CTRL against LH** (expected equal; a difference names its variant for the leave-out reprint):
  - every baseline column of the fold table, per fold. The baselines are scored after the decoder trains
    (`src/training/decoding.py`, `BaselineScorer` built after the kept state is loaded) but never depend on the model,
    and `LH` reads the cache entries `CTRL` wrote on the same machine (`results/baseline_cache` under the checkout,
    `DEFAULT_BASELINE_CACHE_DIR`, shared by all eight queues). So this checks that the two cells ran the same folds
    and cells and that the cache answered; it is not an independent refit. The next line is the check with substance;
  - on gorgona8, from the leader's store, the pretraining loss series (`cv/pretrain/<train|val>_loss/<mean|ci95_lower|ci95_upper>`,
    every epoch): the term acts in decoding only, and both cells pretrain on one card.
- **Beside, another machine (E86), never in the leave-out:** hgb's `impute_score` per fold of both arms against the
  unit's recorded L run (gorgona8, where its file is on disk).
- **The gate changes neither the rule nor the first calls.** A differing unit still counts; the read reprints the calls
  without its variant, and the note says what differed.

## Checks (no score)

`sliced_loss_h_report.py --checks` exits 0 only when, for every cell of both arms (`--partial`: every finished one):

- one finished run, five folds, its five fold ledgers (which the read scores), `loss`/`none`, `DECODE_PATIENCE` 0 and its arm's `DECODE_SW_WEIGHT` in
  `hyperparameters.json`, and a unit's two configurations equal but for `DECODE_SW_WEIGHT`;
- every column the read uses with no null (the metrics the cell logs: `kr-vs-kp` has no numerical column), the H, K and
  KC keys as `report_common.readout_key` resolves them with equal cell counts, no `uncalibrated` family, no
  `epochs_trained`; a unit's two arms with the same metrics and equal cell counts per fold;
- where the recorded runs are on the disk (gorgona8): each configuration against its recorded run's
  (`sliced_loss_h_run.check_configuration`: `CTRL` against K and E174's H, `LH` against L), the cell counts per fold
  equal to the L run's (the folds of E182's baseline files), and E182's 312 refitted baseline files (four groups × 78)
  present;
- on gorgona8 while it leads the store (`sync/role.json` says `leader`; ADR 0033): each cell's one `FINISHED` source
  parent under the tag and its arm with host `medusa`, none `RUNNING` but those a `KILLED` line names (Lost cells), tags `loss`, `none` and patience 0, its mirror; and E184's term check, `decode/train_sliced`
  logged above 0 on each of LH's diagnostic children (the best and worst folds) and never logged on CTRL's.

medusa1's chain runs `--checks --partial` and `--gate` on its own cells: no recorded run is on its disk and its store
is a follower's copy, so those parts are left to gorgona8's checks after the copy. If leadership moves to medusa1
before the read, gorgona8 checks no store and the read refuses; a dated amendment then says how the read proceeds. The checks print `finetune_seconds` per
cell, a time, not a score. Run while trainings log, they can catch a cell between its parent and its mirror (ticket
106, 13:32 note); rerun them once the mirror exists.

`--selftest` (no real run, store or file) covers: E184's and E185's rules on their boundary counts; the published calls
at K; on fabricated store rows, a `RUNNING` parent beside the `FINISHED` one refusing unless a `KILLED` line names it,
and a `RUNNING` parent alone refusing; on fabricated runs of all 156 cells, with recorded K and L runs and E174 H configurations:
- the checks pass with every cell checked against its recorded run;
- the same-machine gate passes, then names the one variant whose LH baseline column was moved;
- a moved recorded hgb is counted beside and never named;
- the checks fail on a unit's configurations differing beyond the weight, on cell counts off the L run's and on a
  missing fold ledger;
- with no recorded run on the disk (medusa1's case), the checks pass on a unit's own two arms and fail when their
  configurations or cell counts differ;
- a missing cell passes `--partial` and fails the full checks;
- on fabricated scores, the two calls come out refuted, supported and mixed; the gate's reprint drops its variants;
  the reprint without `biodeg`'s three variants counts E184's block on 15.

It does not cover `read()` itself, the store checks or E182's scorer. The store checks run on gorgona8 after the copy.

## Departures from the plan

- (a) **Both arms trained fresh on medusa1, 156 cells; the plan said 78 new cells against E174's H.** By the user's
  decision of 2026-12-11 about 14:20 GMT-3. No cell is a second readout, so the first draft's gate against the L runs
  is dropped (Gate). The control is a fresh `CTRL` cell on the same card as its `LH` cell, not E174's recorded H. E174's
  H stays beside as published (ticket 67) with no difference computed. The first draft ran nothing; its 13:24 to 13:50
  checks are in the Notes.
- (b) **Cost about 7 to 10 h on medusa1 by the scaled walls, possibly longer, not about 7 h on gorgona8:** the
  schedule below (the `CTRL` cells' baseline fits are not in the walls it rests on). The first draft's estimate for
  gorgona8 was 9.5 to 12 h.
- (c) **Two calls by block, not one over 26:** E184's and E185's rules are each kept word for word on their own
  variants, as E221 kept E197's rule per block. The 26 pooled are printed as a tally with no call.
- (d) **Only the default selector's arms, at H.** E184 and E185 also ran S and LS (the `sw_score` selector); a selector
  has no H analogue (the plan, "A selection-side study has no H analogue"), so the 156 cells are K's and L's
  configurations, read at H.
- (e) **The shuffled control comes from `CTRL`'s files**, since there is no S arm here.
- (f) **A labelled reprint without `biodeg`**, because ADR 0026 made `biodeg` a confirmation table after E184's grid
  and the plan were set; the first calls keep E184's 18.

## Machines, queues and schedule (2026-12-11, GMT-3)

- **medusa1, all 156 cells, eight queues, four a card** (two RTX 5090, 32,607 MiB each; 32 physical cores; 251 GB RAM;
  both cards at 2 MiB and no trainer at about 14:20). Queues 1, 3, 5 and 7 on card 0 and 2, 4, 6 and 8 on card 1, as E221's
  amendment ran. 2 threads a cell. A follower: it logs to the leader's server through `MLFLOW_TRACKING_URI` (login
  shell).
- **Deal:** units, both arms, longest first by expected medusa1 minutes (`sliced_loss_h_run.expected`), each to the
  least-loaded queue. The expected minutes start from the mean recorded L wall of each variant on gorgona8 (E184's and
  E185's `progress.log`, baseline cache hits), times 2 arms. That is scaled by medusa1 over gorgona8 as measured by
  E221's walls against E219's on E197's twelve variants: 0.50 on `wall-robot-navigation` (30 min a cell on gorgona8,
  GPU-bound), 1.72 on the eight smaller ones (6 to 8 min). A variant whose recorded L wall is 30 min or more takes 0.5
  (`pendigits`, `electricity`, `letter`); the rest take 1.72. The resulting loads are 425 to 446 minutes a queue, with
  9 or 10 units each (`--units`).
- **Memory, `electricity`:** its nine units go one to each queue, and the ninth to queue 7, behind the first. So at
  the start each card runs four `electricity` cells at once, and never more. E185 ran four `electricity` cells at once
  on gorgona8's 24 GB card with no failure (its `progress.log`, 2026-11-21 02:17); medusa1's cards hold 32 GB. The chain
  logs both cards' use every 20 s to `<state>/gpu_mem.log` and refuses to start unless both are under 2,000 MiB.
- **Schedule caveat.** The recorded L walls are gorgona8 cache hits, and the 0.5 scale rests on one table,
  `wall-robot-navigation`. The small-table ratio mixes medusa1's baseline cache misses with gorgona8's hits, and ranged
  from 1.24 to 2.45. Here each unit's `CTRL` cell likely misses the cache (it fits all four families, with lightgbm
  and missForest at 8 threads each, Threads) and its `LH` cell hits it. How long a miss takes on medusa1, on
  `electricity` above all, is not measured; E185's gorgona8 `progress.log` shows no clear first-arm penalty there
  (`electricity_20nan` seed 101: S 94 min, the first arm of the unit; LS 117; K 141; L 116). The deal by unit is unaffected, but 10 h is not an upper bound.
- **Launch:** after the push, `git pull` on medusa1, then from a login shell there: `setsid nohup bash -lc 'cd
  /scratch/diogoneiss/TRIDENT && bash scripts/experiments/sliced_loss_h_chain.sh <launch>' > /dev/null 2>&1 < /dev/null &`.
- **Expected end:** about 7 to 10 h after launch by the scaled walls (about 7.4 h by the deal's largest load), later
  if the `CTRL` cells' baseline fits cost more than the walls hold (Schedule caveat); no bound is measured.
- **Early check (optional, the lead's, no score):** on medusa1 itself, while the queues run, `uv run --python 3.11
  python -B scripts/experiments/sliced_loss_h_report.py --checks --partial` reads only finished cells' files: the
  weight, `loss`/`none`, a unit's pair equal but for the weight. All eight queues start on `electricity` (queues 7 and
  8 on `electricity_80nan`, the rest on 20 or 40nan), so by the scaled walls the first `CTRL` cells finish after about
  0.8 to 1.1 h and the first full pairs after about 1.5 to 2.3 h, later if the baseline fits cost more.
- **gorgona8 trains nothing here.** E214's chain keeps its card until about 16:30 to 16:45; the copy, the checks and the
  read run there after medusa1's chain ends.

## Notes

- **The first draft's checks (gorgona8, 78 LH cells against E174's H; superseded at about 14:20 GMT-3 by the user's
  decision on the machine, never committed, nothing launched).** Kept as run, with the file names of then; the
  gorgona8 chain `sliced_loss_h_chain_gorgona8.sh` was deleted (untracked, never launched).

  - **13:24 GMT-3, pre-registration checks (no score; rerun at 13:28 after the runner's store-host check was added).**
    Run on gorgona8 at this commit's parent (2bf9da0), the new files in the working tree; every command exited 0:

    ```
    $ uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_run.py --selftest
    selftest passed: 78 units (E184's 18 variants and E185's 8, the 26 of E174, seeds [101, 202, 303]), weight 0.8 as E184's; 4 queues dealt longest first by the recorded L walls, loads [573, 572, 576, 574] minutes; 78 units with their recorded L, K and E174 H run one finished run each on this disk and today's resolved configuration equal to the L run's but for DECODE_CHECKPOINT, DECODE_CALIBRATION (and DECODE_HUBER_DELTA 0.0, new since), DECODE_SW_WEIGHT 0.8 on both, DECODE_PATIENCE 0 on both; store: 234 finished source parents (E174's H, E184/E185's K and L), all host gorgona8
    $ uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --selftest
    selftest passed: E184's and E185's rules; the published calls at K; on 78 fabricated cells, control and study checks pass, the gate passes and then names the one variant whose hgb column moved, a missing cell passes --partial and fails the full checks; on fabricated scores the two calls come out refuted, supported and mixed, and a leave-out reprint drops the gate's variants from their blocks
    $ uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --checks --partial
    control: E174's 78 H runs, one finished run each, loss checkpoint, no calibration, DECODE_PATIENCE 0, every other hyperparameter the L run's but for ['DECODE_CALIBRATION', 'DECODE_CHECKPOINT', 'DECODE_SW_WEIGHT', 'TRAIN_ROWS']; five folds, H the only readout, five fold ledgers, cell counts the L run's; store: one FINISHED source parent each, host gorgona8, tags loss and none; E182's 312 baseline files present under /scratch/diogoneiss/trident-2026-11-18-sliced
    checks passed: 0 cells ({'gorgona8': 0, 'medusa1': 0}), 0 with numerical metrics; one finished run each, five folds, loss checkpoint and no calibration, every other recorded hyperparameter the recorded run's (DECODE_PATIENCE 0); every column the read and the gate use with no null; H, K and KC keys as report_common resolves them, with equal cell counts; no epochs_trained, no uncalibrated family; store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 0
    this study: 0 of 78 cells found and checked; cell counts the control's per fold; term: decode/train_sliced above 0 on every diagnostic child
    $ uv run --python 3.11 python -m mypy --config-file pyproject.toml scripts/experiments/sliced_loss_h_run.py scripts/experiments/sliced_loss_h_report.py
    Success: no issues found in 2 source files
    $ bash -n scripts/experiments/sliced_loss_h_chain_gorgona8.sh
    (no output, exit 0)
    $ uv run --python 3.11 pytest tests/unit/test_typing_gate.py tests/unit/test_experimentation_log_index.py -q -p no:cacheprovider
    ...                                                                      [100%]
    3 passed in 2.72s
    ```

    The `--checks --partial` run used a scratch `QUEUE_STATE`, so it found no cell (none exists) and checked the control
    and the store. Configuration differences between E174's H runs and E184/E185's runs, from the `hyperparameters.json`
    files (configurations only): E174 H against L `DECODE_CHECKPOINT`, `DECODE_SW_WEIGHT`, `TRAIN_ROWS` at 20nan (27
    cells) and also `DECODE_CALIBRATION` from 40nan (51); K against L `DECODE_SW_WEIGHT` only (78). E174's store holds
    78 `FINISHED` source parents with host gorgona8 and three `FAILED` ones (the outages of ticket 67's amendments), which
    no reader takes.
  - **Store lookups the gate and the read will make, dry-run (tags and counts only).** For all 78 cells the report's
    `parent()` finds one finished source parent each of E184/E185's `K` and `L` (all host gorgona8) and of E174's H; each
    of the twelve `cv/<stage>/<kind>_loss/<stat>` series of E174's and the K run's parents has one point per epoch of
    the budget (`EPOCHS_PRE` or `EPOCHS_DECODE`; 936 of 936 each). `TRAIN_ROWS` and `DECODE_SW_WEIGHT` are absent from
    all 78 of E174's `hyperparameters.json`, not different values. An H-recipe fold table (E222's) has
    `impute/induced/baseline/hgb/impute_score`, which the gate's pairing reads.
  - **13:50 GMT-3, after two reviews (no score; nothing launched).** Changed before the commit:
    - `biodeg` (ADR 0026 decision 3) named as the confirmation table in E184's block, and the other 23 variants' role
      stated as ADR 0026 leaves it; the report's `read()` now always prints a labelled reprint without `biodeg`'s three
      variants (constant `CONFIRMATION`, and nothing else left out), the only counts a flag question may cite; selftest
      extended to it.
    - E213 (ticket 100) disclosed as a read of E174's H runs on `impute_score`; the joint meaning of the two calls and
      the "no read" case written; what H selects on (the plain validation loss, computed in eval mode in
      `src/training/decoding.py`, the term gated on `self.training` in `src/models.py`); the `gate.out` header caveat;
      "the card's use"; two long lines wrapped.
    - Schedule: E214's last gorgona8 cell, `HU_nomao_40nan_s2694`, started 13:36:57; its chain is expected to end at
      about 16:30 to 16:45, and this study at about 02:00 to 05:00 GMT-3 on 2026-12-12.

    Rerun at 13:50 on gorgona8, same parent (2bf9da0), the new files in the working tree; every command exited 0 (the
    `--checks --partial` run with a scratch `QUEUE_STATE` that does not exist, so it found no cell and wrote nothing):

    ```
    $ uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_run.py --selftest
    selftest passed: 78 units (E184's 18 variants and E185's 8, the 26 of E174, seeds [101, 202, 303]), weight 0.8 as E184's; 4 queues dealt longest first by the recorded L walls, loads [573, 572, 576, 574] minutes; 78 units with their recorded L, K and E174 H run one finished run each on this disk and today's resolved configuration equal to the L run's but for DECODE_CHECKPOINT, DECODE_CALIBRATION (and DECODE_HUBER_DELTA 0.0, new since), DECODE_SW_WEIGHT 0.8 on both, DECODE_PATIENCE 0 on both; store: 234 finished source parents (E174's H, E184/E185's K and L), all host gorgona8
    $ uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --selftest
    selftest passed: E184's and E185's rules; the published calls at K; on 78 fabricated cells, control and study checks pass, the gate passes and then names the one variant whose hgb column moved, a missing cell passes --partial and fails the full checks; on fabricated scores the two calls come out refuted, supported and mixed, a leave-out reprint drops the gate's variants from their blocks, and the reprint without biodeg's 3 variants (ADR 0026) counts E184's block on 15
    $ QUEUE_STATE=<scratch, absent> uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --checks --partial
    control: E174's 78 H runs, one finished run each, loss checkpoint, no calibration, DECODE_PATIENCE 0, every other hyperparameter the L run's but for ['DECODE_CALIBRATION', 'DECODE_CHECKPOINT', 'DECODE_SW_WEIGHT', 'TRAIN_ROWS']; five folds, H the only readout, five fold ledgers, cell counts the L run's; store: one FINISHED source parent each, host gorgona8, tags loss and none; E182's 312 baseline files present under /scratch/diogoneiss/trident-2026-11-18-sliced
    checks passed: 0 cells ({'gorgona8': 0, 'medusa1': 0}), 0 with numerical metrics; one finished run each, five folds, loss checkpoint and no calibration, every other recorded hyperparameter the recorded run's (DECODE_PATIENCE 0); every column the read and the gate use with no null; H, K and KC keys as report_common resolves them, with equal cell counts; no epochs_trained, no uncalibrated family; store: one FINISHED parent with its host, none RUNNING, and its mirror, for each of the 0
    this study: 0 of 78 cells found and checked; cell counts the control's per fold; term: decode/train_sliced above 0 on every diagnostic child
    $ uv run --python 3.11 python -m mypy --config-file pyproject.toml scripts/experiments/sliced_loss_h_run.py scripts/experiments/sliced_loss_h_report.py
    Success: no issues found in 2 source files
    $ bash -n scripts/experiments/sliced_loss_h_chain_gorgona8.sh
    (no output, exit 0)
    $ uv run --python 3.11 pytest tests/unit/test_typing_gate.py tests/unit/test_experimentation_log_index.py -q -p no:cacheprovider
    ...                                                                      [100%]
    3 passed in 2.68s
    ```

- **14:41 GMT-3, the medusa1 design's checks (no score; nothing launched; first run 14:34, rerun after the
  fold-ledger check was added).** Run on gorgona8 at this commit's parent
  (2bf9da0), the new files in the working tree; every command exited 0. The stubbed run patches `socket.gethostname`
  before the runner is imported, so its refusals and `--todo` run as on medusa1; its `--selftest` calls only
  `refuse()` and `todo()` (no cell is trained), and on gorgona8's disk it still checks the 78 recorded configurations.
  `--checks --partial` and `--gate` ran with a scratch `QUEUE_STATE` that does not exist, so they found no cell, checked
  E182's 312 files and wrote nothing:

  ```
  $ uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_run.py --selftest
  selftest passed: 78 units (E184's 18 variants and E185's 8, the 26 of E174, seeds [101, 202, 303]), two arms each (CTRL weight 0, LH weight 0.8 as E184's), 156 cells; 8 queues dealt longest first by expected medusa1 minutes, loads [446, 425, 446, 446, 436, 443, 427, 426], electricity units per queue [1, 1, 1, 1, 1, 1, 2, 1]; refusals (host, threads, cell, queue) with the hostname stubbed, --todo CTRL then LH and resuming; today's LH configuration CTRL's but for DECODE_SW_WEIGHT on all 26 variants; 78 units with CTRL's configuration equal to its K run's and LH's to its L run's but for DECODE_CHECKPOINT, DECODE_CALIBRATION (and DECODE_HUBER_DELTA 0.0, new since), DECODE_PATIENCE 0, and CTRL's to E174's H run's on every key it has
  $ uv run --python 3.11 python -B -c "import socket, sys, runpy; socket.gethostname = lambda: 'medusa'; sys.argv = ['sliced_loss_h_run.py', '--selftest']; runpy.run_path('scripts/experiments/sliced_loss_h_run.py', run_name='__main__')"
  selftest passed: (the same line)
  $ uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --selftest
  selftest passed: E184's and E185's rules; the published calls at K; on 156 fabricated cells (both arms of 78 units, with recorded K, L and E174 H configurations), the checks pass with every cell against its recorded run, the same-machine gate passes and then names the one variant whose LH baseline column moved, a moved recorded hgb is counted beside and never named, a unit's configurations differing beyond the weight and cell counts off the L run's fail the checks, and so does a missing fold ledger; with no recorded run on the disk (medusa1) the checks pass on the unit's own two arms and fail on configurations or cell counts differing between them; a missing cell passes --partial and fails the full checks; on fabricated scores the two calls come out refuted, supported and mixed, a leave-out reprint drops the gate's variants from their blocks, and the reprint without biodeg's 3 variants (ADR 0026) counts E184's block on 15
  $ QUEUE_STATE=<scratch, absent> uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --checks --partial
  checks passed: 0 of 156 cells (CTRL 0, LH 0; 0 units with both arms); one finished run each, five folds and five fold ledgers, loss checkpoint, no calibration, DECODE_PATIENCE 0, the arm's DECODE_SW_WEIGHT, a unit's two configurations equal but for it; every column with no null; H, K and KC keys; equal cell counts across a unit's arms; 0 cells against their recorded runs' configuration and cell counts, E182's 312 baseline files present; store: one FINISHED parent per cell and arm with host medusa, none RUNNING, tags loss, none and 0, its mirror; term logged on LH, never on CTRL
  $ QUEUE_STATE=<scratch, absent> uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --gate
  gate, one machine (medusa1), 0 units with both arms of 78:
  gate: variants with a unit that differs on a same-machine check: none
  $ uv run --python 3.11 python -m mypy --config-file pyproject.toml scripts/experiments/sliced_loss_h_run.py scripts/experiments/sliced_loss_h_report.py
  Success: no issues found in 2 source files
  $ bash -n scripts/experiments/sliced_loss_h_chain.sh
  (no output, exit 0)
  $ uv run --python 3.11 pytest tests/unit/test_typing_gate.py tests/unit/test_experimentation_log_index.py -q -p no:cacheprovider
  ...                                                                      [100%]
  3 passed in 2.65s
  ```

  Also checked, read-only, no score: medusa1 (`ssh`, about 14:20) has two RTX 5090 at 2 MiB used, a Threadripper 7970X (32
  physical cores), 251 GB RAM, its checkout at 213da7f, and no frozen path changed between 213da7f and 2bf9da0
  (`git log 213da7f..HEAD -- <FROZEN>` empty); the 26 variants' data files have equal sha256 on both machines. E184's
  and E185's states are not on medusa1's disk, and its copy of E174's state holds no `results`, so medusa1's
  `--selftest` checks no recorded configuration (gorgona8's does, all 78). The wall ratios come from E219's gorgona8
  `progress.log` and E221's medusa1 `progress.log` (walls only): per variant 0.46 to 0.55 on `wall-robot-navigation`,
  1.24 to 2.45 on the eight smaller ones.
- **About 14:38 GMT-3, the store path dry-run on the recorded analogue (counts only, no value printed).** E184/E185's K and
  L parents are the same pair as CTRL and LH (one machine, gorgona8; one seed; only the weight differs). The report's
  `parents()`, `series()` and `term_logged()` were run with the tag set to E184's and E185's on the 78 units:
  `{'pre': 78, 'termL': 78, 'noK': 78, 'mirror': 156, 'base': 78, 'n': 78, 'hostg': 156}`. The pretraining loss
  series of K equal L's on 78 of 78; `decode/train_sliced` is above 0 on every L child and never logged on a K child
  (78 of 78 each); one mirror each (156); every baseline column per fold equal between K and L (78 of 78); host
  gorgona8 on all 156. So the same-machine gate's "expected equal" held on the recorded pair.
- **15:02 GMT-3, after the review of the medusa1 design (no score; nothing launched; nothing committed).** Changed:
  - **Threads, schedule:** the "2 threads a cell" line now says it bounds the trainer only. lightgbm and missForest
    fit at `n_jobs=8`, and the baseline cache key holds the hostname, so each `CTRL` cell likely fits all four families
    on medusa1 (up to 64 baseline threads at the start) and its `LH` cell reads `CTRL`'s entries. The end time is "about
    7 to 10 h, possibly longer", with no measured bound (Threads, Departure (b), Schedule caveat, Expected end, the log
    entry, the TASKS line, the plan section, the runner's docstring).
  - **Gate text:** the baselines are scored after the decoder trains, not before. The baseline-column line checks the
    same folds and a cache hit, not a refit; the pretraining loss series line is the check with substance.
  - **A killed cell's parent:** a rule fixed before the first cell (Lost cells). A `RUNNING` parent is ignored only
    when a dated amendment names it, `KILLED <run id>` at column 0; one `FINISHED` parent is still required. The
    report's `finished_parent` takes the named ids (`killed`, read from the committed ticket); its selftest covers it.
  - **One Namespace:** the runner's `arguments` builds what `train` hands `train.main`, and `resolved` and every
    configuration check resolve that same Namespace. No cell is trained by any selftest (no mock of `train.main`).
  - **Copy:** plain `rsync -a`, so an early copy's half-written file is refreshed. An optional early check on medusa1
    itself (`--checks --partial`, from about 0.8 to 2.3 h after launch) is written down for the lead.
  - **Cache directory:** `results/baseline_cache` under the checkout (`DEFAULT_BASELINE_CACHE_DIR`), one per machine,
    so the Gate bullet says "the same machine", not "the same card". E185's walls in the Schedule caveat were read from
    its `progress.log` (walls only).
  - **Leader:** the report's store checks and the read need gorgona8 with `"role": "leader"` in `sync/role.json`, not
    the hostname alone. If gorgona8 follows, no store is checked and the read refuses.
  - **Chain:** it refuses unless `curl -fsS -m 10 "$MLFLOW_TRACKING_URI/health"` answers (it did from medusa1's login
    shell at 14:59).

  Rerun at 15:02 on gorgona8 at 2bf9da0, on the final files in the working tree. Every command exited 0. The `--checks --partial`
  and `--gate` runs used a scratch `QUEUE_STATE` that does not exist, so they found no cell and wrote nothing:

  ```
  $ uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_run.py --selftest
  selftest passed: 78 units (E184's 18 variants and E185's 8, the 26 of E174, seeds [101, 202, 303]), two arms each (CTRL weight 0, LH weight 0.8 as E184's), 156 cells; 8 queues dealt longest first by expected medusa1 minutes, loads [446, 425, 446, 446, 436, 443, 427, 426], electricity units per queue [1, 1, 1, 1, 1, 1, 2, 1]; refusals (host, threads, cell, queue) with the hostname stubbed, --todo CTRL then LH and resuming; today's LH configuration CTRL's but for DECODE_SW_WEIGHT on all 26 variants, resolved from train's own Namespace; 78 units with CTRL's configuration equal to its K run's and LH's to its L run's but for DECODE_CHECKPOINT, DECODE_CALIBRATION (and DECODE_HUBER_DELTA 0.0, new since), DECODE_PATIENCE 0, and CTRL's to E174's H run's on every key it has
  $ uv run --python 3.11 python -B -c "import socket, sys, runpy; socket.gethostname = lambda: 'medusa'; sys.argv = ['sliced_loss_h_run.py', '--selftest']; runpy.run_path('scripts/experiments/sliced_loss_h_run.py', run_name='__main__')"
  selftest passed: (the same line)
  $ uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --selftest
  selftest passed: E184's and E185's rules; the published calls at K; a killed cell's RUNNING parent refuses unless a KILLED line names it, and one FINISHED parent is required; on 156 fabricated cells (both arms of 78 units, with recorded K, L and E174 H configurations), the checks pass with every cell against its recorded run, the same-machine gate passes and then names the one variant whose LH baseline column moved, a moved recorded hgb is counted beside and never named, a unit's configurations differing beyond the weight and cell counts off the L run's fail the checks, and so does a missing fold ledger; with no recorded run on the disk (medusa1) the checks pass on the unit's own two arms and fail on configurations or cell counts differing between them; a missing cell passes --partial and fails the full checks; on fabricated scores the two calls come out refuted, supported and mixed, a leave-out reprint drops the gate's variants from their blocks, and the reprint without biodeg's 3 variants (ADR 0026) counts E184's block on 15
  $ QUEUE_STATE=<scratch, absent> uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --checks --partial
  checks passed: 0 of 156 cells (CTRL 0, LH 0; 0 units with both arms); one finished run each, five folds and five fold ledgers, loss checkpoint, no calibration, DECODE_PATIENCE 0, the arm's DECODE_SW_WEIGHT, a unit's two configurations equal but for it; every column with no null; H, K and KC keys; equal cell counts across a unit's arms; 0 cells against their recorded runs' configuration and cell counts, E182's 312 baseline files present; store: one FINISHED parent per cell and arm with host medusa, none RUNNING but a KILLED line's, tags loss, none and 0, its mirror; term logged on LH, never on CTRL
  $ QUEUE_STATE=<scratch, absent> uv run --python 3.11 python -B scripts/experiments/sliced_loss_h_report.py --gate
  gate, one machine (medusa1), 0 units with both arms of 78:
  gate: variants with a unit that differs on a same-machine check: none
  $ uv run --python 3.11 python -m mypy --config-file pyproject.toml scripts/experiments/sliced_loss_h_run.py scripts/experiments/sliced_loss_h_report.py
  Success: no issues found in 2 source files
  $ bash -n scripts/experiments/sliced_loss_h_chain.sh
  (no output, exit 0)
  $ uv run --python 3.11 pytest tests/unit/test_typing_gate.py tests/unit/test_experimentation_log_index.py -q -p no:cacheprovider
  ...                                                                      [100%]
  3 passed in 2.60s
  ```

  `git diff --quiet HEAD` holds for `src`, `train.py`, `datasets`, `pyproject.toml`, `uv.lock`, `c15_queue.sh`,
  `wide_huber_run.py`, `wide_huber_report.py`, `report_common.py`, `h_sentinel_run.py` and `h_sentinel_report.py`.

- **2026-12-11 15:06 GMT-3, launched (no score).** The user's decision times corrected before the commit: about 13:00
  ("Termo sliced em H") and about 14:20 ("medusa1 agora, os dois braços"), from the build scripts' times (13:01:07 and
  14:20:25). Commit c5680ab pushed; medusa1 pulled to it (cards at 2 MiB); the runner's `--selftest` there by hand
  passed (no recorded run on that disk; gorgona8's checked all 78). Chain started 15:04:16 from a login shell: "source
  freeze at c5680ab … and runner --selftest passed; cards 2 2 MiB", "queues 1 to 8 start, 1, 3, 5 and 7 on card 0,
  2, 4, 6 and 8 on card 1, 2 threads a cell"; the eight first cells are CTRL `electricity` cells. At 15:06, 2,950 MiB
  and 100% on each card.

- **2026-12-11 22:37 GMT-3, the chain ended; copy and full checks on gorgona8 (no score).** medusa1's `progress.log`: 156
  `cell done` lines, the last at 22:26:10, no `FAILED` line; its chain logged `--checks --partial exit 0`, `--gate exit
  0`, "source freeze still holds at the end" and "chain end" at 22:26:12. No cell was rerun, so no `LOST` or `KILLED`
  line. On gorgona8 (`sync/role.json`: `leader`, epoch 5): `rsync -a` of medusa1's `results/` exit 0, 156 cell
  directories; the sorted md5 lists of all files on both sides are byte-equal (2,808 files). Then, with
  `QUEUE_STATE=/scratch2/diogoneiss/trident-2026-12-11-sliced-loss-h`, stdout and stderr apart, both exit 0 with empty
  stderr:

  ```
  $ sliced_loss_h_report.py --checks
  checks passed: 156 of 156 cells (CTRL 78, LH 78; 78 units with both arms); one finished run each, five folds and five fold ledgers, loss checkpoint, no calibration, DECODE_PATIENCE 0, the arm's DECODE_SW_WEIGHT, a unit's two configurations equal but for it; every column with no null; H, K and KC keys; equal cell counts across a unit's arms; 156 cells against their recorded runs' configuration and cell counts, E182's 312 baseline files present; store: one FINISHED parent per cell and arm with host medusa, none RUNNING but a KILLED line's, tags loss, none and 0, its mirror; term logged on LH, never on CTRL
  $ sliced_loss_h_report.py --gate
  gate, one machine (medusa1), 78 units with both arms of 78:
    baselines, CTRL against LH: equal on 78 of 78
    pretraining loss series, CTRL against LH: equal on 78 of 78
    beside, never in the leave-out (another machine, E86): hgb's score per fold equal to the recorded L run's on 78 of 78
  gate: variants with a unit that differs on a same-machine check: none
  ```

  The gate's leave-out reprint therefore drops nothing; the reprint without `biodeg` is printed as fixed. A store
  check by a scratch script (read-only, no score): 156 active non-mirror parents under the tag, all `FINISHED`, host
  `medusa`, `loss`/`none` (78 per arm), each with one mirror; each parent's MLflow artifact `raw_fold_metrics.csv`
  has the same sha256 as the checked copy's, 156 of 156. Next: the read once, with no argument.


## Outcome (read once 2026-12-11 22:38 to 22:58 GMT-3; written 2026-12-11 23:00 GMT-3): E184's block refuted, E185's block mixed; stays off at H

Read once from 22:38:37 GMT-3 at 427b9e2 on gorgona8 (leader, epoch 5), no argument,
`QUEUE_STATE=/scratch2/diogoneiss/trident-2026-12-11-sliced-loss-h`, stdout and stderr apart; `git log c5680ab..HEAD`
empty on `sliced_loss_h_report.py`, `report_common.py` and `sliced_run.py`, working tree clean on them. Before it
(note of 22:37): the chain ended with no failed cell, the copy's md5 lists equal, full `--checks` and the gate exit 0,
the store's 156 parents `FINISHED` with one mirror each, artifacts sha256-equal 156 of 156. Exit 0 by 22:57:54 (`read.exit`'s mtime; the waiter saw it at 22:58:13), stderr
empty, 1,915 lines, 91,484 bytes, sha256 `d069c460cc5fb53e8f8651a3a1720ee0c2fe6443012bbb065268647d4cd488c7`. Lines 1 to 163 are byte-equal to the
checks' and the gate's outputs (`checks_full.out`, a blank line, `gate.out`) and are not repeated here; lines 164 to
1,471 are E182's scorer output, 156 `DONE <variant>_s<seed>__reference.csv` lines (both arms) and the data loader's
messages, no other line. Lines 1,472 to 1,915 are copied unedited below (sha256 of that block
`ce392ac151d5b15fea6bc7b6f6bb769135769981217efa646419e8e018e84a8f`). The ledger check (each ledger reproduces its run's
`impute_score` within 1e-9) is an assert at the top of the read's `study()`; it passed, on both prints.

**Two calls, never merged, and the reprint (rows parsed from the printout by script):**

| Block | Print | Variants the control passes | Better | Worse | Call |
|---|---|---|---|---|---|
| E184's 18 variants | first call | 18 | 1 | 1 ['biodeg_20nan'] | **refuted** |
| E185's 8 variants | first call | 8 | 4 | 3 ['pendigits_20nan', 'pendigits_40nan', 'letter_20nan'] | **mixed** |
| E184's 18 variants less biodeg | reprint without `biodeg` | 15 | 1 | 0  | **refuted** |
| E185's 8 variants | reprint without `biodeg` | 8 | 4 | 3 ['pendigits_20nan', 'pendigits_40nan', 'letter_20nan'] | **mixed** |

- **E184's 18 variants: refuted** (better on 1, `spambase_20nan`; worse on 1, `biodeg_20nan`; better on a sixth or
  fewer). As written before the first cell: at H the term lowers the sliced score on a sixth of the variants or fewer;
  "stays off" holds at H, more firmly than at K. Without `biodeg` the block is refuted as well (better on 1 of 15, worse
  on 0).
- **E185's 8 variants: mixed** (better on 4: `pendigits_80nan`, `electricity_20nan`, `electricity_40nan`,
  `electricity_80nan`; worse on 3: `pendigits_20nan`, `pendigits_40nan`, `letter_20nan`). As written: as at K, "mixed,
  stays off" holds at H; the per-variant calls are reported as they are, with no table-level sentence.
- **The two blocks together:** neither block is supported, so no flag question goes to the user. "Stays off" holds at H,
  E184's block refuted and E185's mixed. The shuffled control passes on all 26 variants (every variant `seen`), so no
  block is a no read. The gate named no variant, so no leave-out reprint was printed.
- **The expectation:** E184's block came out refuted (guessed about 25%), E185's mixed (guessed about 65%).
- **Secondary, no rule (copied):**
  - Secondary, E184's 18 variants, LH − CTRL on dist_score, all variants: better 1 / no difference 16 / worse 1 (fold-pair t, seed agreement)
  - Secondary, E184's 18 variants, LH − CTRL on impute_score, all variants: better 1 / no difference 9 / equivalent 1 / worse 7 (fold-pair t, seed agreement)
  - Beside, E184's 18 variants: the call on sw_score at H is E184/E185's at K on 14 of 18; differs on ['vehicle_40nan (K better, H none)', 'biodeg_40nan (K better, H none)', 'credit-g_20nan (K better, H none)', 'kr-vs-kp_80nan (K worse, H none)']
  - Secondary, E185's 8 variants, LH − CTRL on dist_score, all variants: better 4 / no difference 1 / worse 3 (fold-pair t, seed agreement)
  - Secondary, E185's 8 variants, LH − CTRL on impute_score, all variants: better 0 / no difference 1 / worse 7 (fold-pair t, seed agreement)
  - Beside, E185's 8 variants: the call on sw_score at H is E184/E185's at K on 3 of 8; differs on ['pendigits_40nan (K better, H worse)', 'pendigits_60nan (K better, H none)', 'pendigits_80nan (K none, H better)', 'electricity_40nan (K none, H better)', 'electricity_80nan (K none, H better)']
  - Secondary, against the best strong baseline (E182's, fitted on gorgona8) on sw_score, all 26: CTRL better 11 / no difference 8 / worse 7 (fold-pair t, seed agreement); LH better 13 / no difference 8 / worse 5 (fold-pair t, seed agreement)
  - Secondary, against the best strong baseline (E182's, fitted on gorgona8) on impute_score, all 26: CTRL better 16 / no difference 6 / worse 4 (fold-pair t, seed agreement); LH better 9 / no difference 10 / worse 7 (fold-pair t, seed agreement)

  The cost is on `impute_score`: LH worse than CTRL on 7 of E184's 18 and 7 of E185's 8, better on 1 and 0. The pooled
  26 (better 5, no difference 17, worse 4) is a tally, no call.
- **Beside, the call at K (E184's and E185's published L − K):** equal at H on 14 of 18 and 3 of 8, the ones that
  differ named in the printout. Those K calls come from gorgona8's recorded trainings and these from fresh trainings on
  medusa1, so a difference mixes the readout, the machine and the retraining; nothing here says which, nor why
  `pendigits_40nan` goes from better at K to worse at H.
- **Two printout quirks, left as printed** (the reporter is in E224's frozen list, ticket 111, and is not edited while
  E224 runs): in the reprint without `biodeg`, the per-variant list still shows `biodeg`'s three variants (only the
  calls drop them), and its Secondary and Beside lines still say "E184's 18 variants" while their counts are over 15
  (1 + 14 + 0, 1 + 8 + 1 + 5, 12 of 15).
- **Scope:** development tables, MCAR, seeds 101/202/303, one machine (medusa1), the default against E184's weight 0.8
  at H. No default change and no ADR. The thesis sentence is the user's.

<details><summary>Printout lines 1,472 to 1,915 (unedited)</summary>

```

# E223 read, 2026-12-11 22:57 GMT-3
- `kc2_20nan` (seen): mean kept epoch CTRL 239, LH 221; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score +0.0015 [-0.0231, +0.0261] none (CTRL 0.4193, LH 0.4208)
  - LH − CTRL on dist_score +0.0002 [-0.0198, +0.0201] none (CTRL 0.2782, LH 0.2783)
  - LH − CTRL on impute_score -0.0013 [-0.0394, +0.0368] none (CTRL 0.5484, LH 0.5471)
  - CTRL − strong (missforest) on sw_score +0.0223 [-0.0382, +0.0828] none
  - LH − strong (missforest) on sw_score +0.0238 [-0.0336, +0.0812] none
  - CTRL − strong (softimpute) on impute_score +0.0107 [-0.1129, +0.1343] none
  - LH − strong (softimpute) on impute_score +0.0094 [-0.0885, +0.1072] none
- `kc2_40nan` (seen): mean kept epoch CTRL 201, LH 208; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0022 [-0.0155, +0.0110] none (CTRL 0.3772, LH 0.3750)
  - LH − CTRL on dist_score -0.0040 [-0.0146, +0.0065] none (CTRL 0.2469, LH 0.2429)
  - LH − CTRL on impute_score -0.0030 [-0.0161, +0.0101] none (CTRL 0.4919, LH 0.4889)
  - CTRL − strong (missforest) on sw_score +0.0024 [-0.0252, +0.0300] none
  - LH − strong (missforest) on sw_score +0.0001 [-0.0240, +0.0243] none
  - CTRL − strong (softimpute) on impute_score -0.0577 [-0.0888, -0.0265] better
  - LH − strong (softimpute) on impute_score -0.0607 [-0.0984, -0.0229] better
- `kc2_80nan` (seen): mean kept epoch CTRL 138, LH 148; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0169 [-0.0532, +0.0194] none (CTRL 0.4393, LH 0.4224)
  - LH − CTRL on dist_score -0.0156 [-0.0508, +0.0195] none (CTRL 0.3355, LH 0.3198)
  - LH − CTRL on impute_score -0.0055 [-0.0223, +0.0113] none (CTRL 0.7025, LH 0.6970)
  - CTRL − strong (missforest) on sw_score -0.0304 [-0.0707, +0.0100] none
  - LH − strong (missforest) on sw_score -0.0473 [-0.0794, -0.0152] better
  - CTRL − strong (missforest) on impute_score -0.0347 [-0.0621, -0.0072] better
  - LH − strong (missforest) on impute_score -0.0402 [-0.0662, -0.0141] better
- `vehicle_20nan` (seen): mean kept epoch CTRL 268, LH 272; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0028 [-0.0109, +0.0053] none (CTRL 0.3648, LH 0.3620)
  - LH − CTRL on dist_score -0.0059 [-0.0129, +0.0012] none (CTRL 0.2035, LH 0.1977)
  - LH − CTRL on impute_score +0.0123 [+0.0052, +0.0194] worse (CTRL 0.4158, LH 0.4281)
  - CTRL − strong (ice) on sw_score -0.0068 [-0.0159, +0.0024] none
  - LH − strong (ice) on sw_score -0.0096 [-0.0189, -0.0002] none
  - CTRL − strong (missforest) on impute_score -0.0303 [-0.0582, -0.0024] better
  - LH − strong (missforest) on impute_score -0.0180 [-0.0446, +0.0087] none
- `vehicle_40nan` (seen): mean kept epoch CTRL 206, LH 194; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score -0.0088 [-0.0203, +0.0028] none (CTRL 0.3583, LH 0.3495)
  - LH − CTRL on dist_score -0.0031 [-0.0122, +0.0061] none (CTRL 0.2201, LH 0.2170)
  - LH − CTRL on impute_score +0.0171 [+0.0047, +0.0294] worse (CTRL 0.4965, LH 0.5136)
  - CTRL − strong (softimpute) on sw_score +0.0059 [-0.0085, +0.0203] none
  - LH − strong (softimpute) on sw_score -0.0029 [-0.0178, +0.0119] none
  - CTRL − strong (missforest) on impute_score -0.0226 [-0.0474, +0.0021] none
  - LH − strong (missforest) on impute_score -0.0056 [-0.0280, +0.0169] none
- `vehicle_80nan` (seen): mean kept epoch CTRL 54, LH 51; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0131 [-0.0523, +0.0261] none (CTRL 0.4825, LH 0.4694)
  - LH − CTRL on dist_score -0.0021 [-0.0425, +0.0382] none (CTRL 0.3745, LH 0.3724)
  - LH − CTRL on impute_score +0.0187 [+0.0130, +0.0245] worse (CTRL 0.8109, LH 0.8297)
  - CTRL − strong (missforest) on sw_score +0.0205 [-0.0205, +0.0614] none
  - LH − strong (missforest) on sw_score +0.0074 [-0.0424, +0.0572] none
  - CTRL − strong (missforest) on impute_score +0.0405 [+0.0234, +0.0575] worse
  - LH − strong (missforest) on impute_score +0.0592 [+0.0428, +0.0756] worse
- `biodeg_20nan` (seen): mean kept epoch CTRL 265, LH 287; at K (E184/E185's L − K on sw_score): worse
  - LH − CTRL on sw_score +0.0114 [+0.0007, +0.0220] worse (CTRL 0.4898, LH 0.5011)
  - LH − CTRL on dist_score +0.0316 [+0.0228, +0.0404] worse (CTRL 0.2759, LH 0.3075)
  - LH − CTRL on impute_score +0.0209 [+0.0042, +0.0376] worse (CTRL 0.5928, LH 0.6137)
  - CTRL − strong (missforest) on sw_score -0.0502 [-0.0605, -0.0398] better
  - LH − strong (missforest) on sw_score -0.0388 [-0.0513, -0.0263] better
  - CTRL − strong (missforest) on impute_score -0.0341 [-0.0528, -0.0155] better
  - LH − strong (missforest) on impute_score -0.0132 [-0.0336, +0.0072] none
- `biodeg_40nan` (seen): mean kept epoch CTRL 251, LH 250; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score -0.0070 [-0.0175, +0.0036] none (CTRL 0.4248, LH 0.4178)
  - LH − CTRL on dist_score +0.0096 [-0.0021, +0.0212] none (CTRL 0.2824, LH 0.2920)
  - LH − CTRL on impute_score +0.0153 [+0.0060, +0.0246] worse (CTRL 0.6588, LH 0.6741)
  - CTRL − strong (missforest) on sw_score -0.0843 [-0.0969, -0.0716] better
  - LH − strong (missforest) on sw_score -0.0912 [-0.1034, -0.0791] better
  - CTRL − strong (missforest) on impute_score -0.0360 [-0.0524, -0.0197] better
  - LH − strong (missforest) on impute_score -0.0207 [-0.0355, -0.0060] better
- `biodeg_80nan` (seen): mean kept epoch CTRL 124, LH 133; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0181 [-0.0719, +0.0356] none (CTRL 0.6630, LH 0.6448)
  - LH − CTRL on dist_score -0.0137 [-0.0780, +0.0506] none (CTRL 0.5719, LH 0.5582)
  - LH − CTRL on impute_score +0.0100 [-0.0017, +0.0216] none (CTRL 0.9883, LH 0.9982)
  - CTRL − strong (softimpute) on sw_score +0.0976 [+0.0052, +0.1901] worse
  - LH − strong (softimpute) on sw_score +0.0795 [-0.0266, +0.1856] none
  - CTRL − strong (missforest) on impute_score +0.0628 [+0.0496, +0.0759] worse
  - LH − strong (missforest) on impute_score +0.0727 [+0.0588, +0.0867] worse
- `credit-g_20nan` (seen): mean kept epoch CTRL 101, LH 86; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score -0.0076 [-0.0265, +0.0114] none (CTRL 0.7122, LH 0.7046)
  - LH − CTRL on dist_score -0.0061 [-0.0394, +0.0273] none (CTRL 0.5047, LH 0.4987)
  - LH − CTRL on impute_score +0.0225 [+0.0142, +0.0308] worse (CTRL 0.8839, LH 0.9064)
  - CTRL − strong (ice) on sw_score +0.0524 [+0.0297, +0.0751] worse
  - LH − strong (ice) on sw_score +0.0448 [+0.0219, +0.0677] worse
  - CTRL − strong (missforest) on impute_score -0.0068 [-0.0232, +0.0097] none
  - LH − strong (missforest) on impute_score +0.0157 [-0.0008, +0.0322] none
- `credit-g_40nan` (seen): mean kept epoch CTRL 66, LH 63; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score +0.0051 [-0.0232, +0.0333] none (CTRL 0.6892, LH 0.6943)
  - LH − CTRL on dist_score +0.0100 [-0.0253, +0.0454] none (CTRL 0.5743, LH 0.5843)
  - LH − CTRL on impute_score +0.0063 [-0.0053, +0.0179] none (CTRL 0.9318, LH 0.9380)
  - CTRL − strong (ice) on sw_score +0.2028 [+0.1667, +0.2389] worse
  - LH − strong (ice) on sw_score +0.2079 [+0.1504, +0.2654] worse
  - CTRL − strong (missforest) on impute_score +0.0005 [-0.0130, +0.0140] none
  - LH − strong (missforest) on impute_score +0.0068 [-0.0079, +0.0215] none
- `credit-g_60nan` (seen): mean kept epoch CTRL 39, LH 42; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0006 [-0.0449, +0.0436] none (CTRL 0.7320, LH 0.7314)
  - LH − CTRL on dist_score -0.0001 [-0.0580, +0.0578] none (CTRL 0.6671, LH 0.6670)
  - LH − CTRL on impute_score +0.0045 [-0.0019, +0.0110] none (CTRL 0.9899, LH 0.9944)
  - CTRL − strong (ice) on sw_score +0.2818 [+0.2248, +0.3388] worse
  - LH − strong (ice) on sw_score +0.2812 [+0.2137, +0.3487] worse
  - CTRL − strong (condexp) on impute_score +0.0016 [-0.0094, +0.0125] none
  - LH − strong (condexp) on impute_score +0.0061 [-0.0027, +0.0149] none
- `credit-g_80nan` (seen): mean kept epoch CTRL 22, LH 17; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score +0.0334 [-0.0135, +0.0803] none (CTRL 0.8704, LH 0.9038)
  - LH − CTRL on dist_score +0.0347 [-0.0164, +0.0858] none (CTRL 0.8525, LH 0.8872)
  - LH − CTRL on impute_score -0.0067 [-0.0148, +0.0013] none (CTRL 1.0248, LH 1.0181)
  - CTRL − strong (ice) on sw_score +0.2948 [+0.2282, +0.3613] worse
  - LH − strong (ice) on sw_score +0.3282 [+0.2795, +0.3769] worse
  - CTRL − strong (condexp) on impute_score +0.0267 [+0.0155, +0.0379] worse
  - LH − strong (condexp) on impute_score +0.0200 [+0.0097, +0.0303] worse
- `kr-vs-kp_20nan` (seen): mean kept epoch CTRL 252, LH 238; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score +0.0000 [-0.0131, +0.0132] none (CTRL 0.3149, LH 0.3150)
  - LH − CTRL on dist_score -0.0020 [-0.0204, +0.0163] none (CTRL 0.1980, LH 0.1960)
  - LH − CTRL on impute_score +0.0016 [-0.0105, +0.0137] none (CTRL 0.5930, LH 0.5946)
  - CTRL − strong (missforest) on sw_score -0.0068 [-0.0218, +0.0082] none
  - LH − strong (missforest) on sw_score -0.0068 [-0.0199, +0.0064] none
  - CTRL − strong (missforest) on impute_score -0.0722 [-0.0831, -0.0613] better
  - LH − strong (missforest) on impute_score -0.0706 [-0.0801, -0.0611] better
- `kr-vs-kp_40nan` (seen): mean kept epoch CTRL 221, LH 221; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0114 [-0.0256, +0.0029] none (CTRL 0.3367, LH 0.3254)
  - LH − CTRL on dist_score -0.0090 [-0.0273, +0.0092] none (CTRL 0.2781, LH 0.2690)
  - LH − CTRL on impute_score +0.0038 [-0.0031, +0.0107] none (CTRL 0.7255, LH 0.7293)
  - CTRL − strong (missforest) on sw_score -0.0489 [-0.0632, -0.0345] better
  - LH − strong (missforest) on sw_score -0.0602 [-0.0771, -0.0433] better
  - CTRL − strong (missforest) on impute_score -0.0780 [-0.0882, -0.0677] better
  - LH − strong (missforest) on impute_score -0.0742 [-0.0827, -0.0657] better
- `kr-vs-kp_60nan` (seen): mean kept epoch CTRL 73, LH 72; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score +0.0187 [-0.0033, +0.0408] none (CTRL 0.4455, LH 0.4643)
  - LH − CTRL on dist_score +0.0244 [-0.0042, +0.0529] none (CTRL 0.4228, LH 0.4472)
  - LH − CTRL on impute_score -0.0034 [-0.0074, +0.0007] equivalent (CTRL 0.8732, LH 0.8698)
  - CTRL − strong (missforest) on sw_score -0.1159 [-0.1503, -0.0815] better
  - LH − strong (missforest) on sw_score -0.0971 [-0.1313, -0.0630] better
  - CTRL − strong (missforest) on impute_score -0.0664 [-0.0805, -0.0522] better
  - LH − strong (missforest) on impute_score -0.0697 [-0.0821, -0.0574] better
- `kr-vs-kp_80nan` (seen): mean kept epoch CTRL 26, LH 28; at K (E184/E185's L − K on sw_score): worse
  - LH − CTRL on sw_score +0.0014 [-0.0150, +0.0178] none (CTRL 0.6203, LH 0.6217)
  - LH − CTRL on dist_score +0.0023 [-0.0162, +0.0208] none (CTRL 0.6653, LH 0.6677)
  - LH − CTRL on impute_score -0.0038 [-0.0062, -0.0013] better (CTRL 1.0117, LH 1.0080)
  - CTRL − strong (missforest) on sw_score -0.1522 [-0.2099, -0.0945] better
  - LH − strong (missforest) on sw_score -0.1508 [-0.2147, -0.0868] better
  - CTRL − strong (condexp) on impute_score +0.0117 [+0.0015, +0.0220] worse
  - LH − strong (condexp) on impute_score +0.0080 [-0.0029, +0.0189] none
- `spambase_20nan` (seen): mean kept epoch CTRL 256, LH 204; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score -0.1909 [-0.2087, -0.1732] better (CTRL 0.7441, LH 0.5531)
  - LH − CTRL on dist_score -0.0427 [-0.0629, -0.0226] better (CTRL 0.5119, LH 0.4691)
  - LH − CTRL on impute_score +0.0419 [+0.0315, +0.0524] worse (CTRL 0.8488, LH 0.8907)
  - CTRL − strong (missforest) on sw_score +0.0303 [+0.0115, +0.0491] worse
  - LH − strong (missforest) on sw_score -0.1606 [-0.1799, -0.1413] better
  - CTRL − strong (missforest) on impute_score -0.0094 [-0.0170, -0.0018] better
  - LH − strong (missforest) on impute_score +0.0325 [+0.0211, +0.0439] worse
- `pendigits_20nan` (seen): mean kept epoch CTRL 482, LH 504; at K (E184/E185's L − K on sw_score): worse
  - LH − CTRL on sw_score +0.0884 [+0.0839, +0.0928] worse (CTRL 0.1296, LH 0.2180)
  - LH − CTRL on dist_score +0.0524 [+0.0497, +0.0551] worse (CTRL 0.0769, LH 0.1293)
  - LH − CTRL on impute_score +0.0349 [+0.0328, +0.0369] worse (CTRL 0.3026, LH 0.3375)
  - CTRL − strong (missforest) on sw_score -0.0541 [-0.0580, -0.0501] better
  - LH − strong (missforest) on sw_score +0.0343 [+0.0271, +0.0415] worse
  - CTRL − strong (missforest) on impute_score -0.0315 [-0.0369, -0.0260] better
  - LH − strong (missforest) on impute_score +0.0034 [-0.0024, +0.0092] none
- `pendigits_40nan` (seen): mean kept epoch CTRL 481, LH 478; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score +0.0536 [+0.0496, +0.0577] worse (CTRL 0.1097, LH 0.1633)
  - LH − CTRL on dist_score +0.0284 [+0.0257, +0.0311] worse (CTRL 0.0775, LH 0.1059)
  - LH − CTRL on impute_score +0.0261 [+0.0221, +0.0301] worse (CTRL 0.3912, LH 0.4173)
  - CTRL − strong (missforest) on sw_score -0.1298 [-0.1360, -0.1237] better
  - LH − strong (missforest) on sw_score -0.0762 [-0.0827, -0.0698] better
  - CTRL − strong (missforest) on impute_score -0.1066 [-0.1122, -0.1009] better
  - LH − strong (missforest) on impute_score -0.0805 [-0.0872, -0.0737] better
- `pendigits_60nan` (seen): mean kept epoch CTRL 394, LH 338; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score -0.0085 [-0.0201, +0.0031] none (CTRL 0.1608, LH 0.1524)
  - LH − CTRL on dist_score -0.0041 [-0.0128, +0.0046] none (CTRL 0.1188, LH 0.1147)
  - LH − CTRL on impute_score +0.0282 [+0.0202, +0.0362] worse (CTRL 0.5727, LH 0.6009)
  - CTRL − strong (softimpute) on sw_score -0.1565 [-0.1668, -0.1462] better
  - LH − strong (softimpute) on sw_score -0.1650 [-0.1787, -0.1513] better
  - CTRL − strong (missforest) on impute_score -0.1355 [-0.1448, -0.1262] better
  - LH − strong (missforest) on impute_score -0.1073 [-0.1201, -0.0945] better
- `pendigits_80nan` (seen): mean kept epoch CTRL 52, LH 25; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0641 [-0.0966, -0.0316] better (CTRL 0.5377, LH 0.4736)
  - LH − CTRL on dist_score -0.0544 [-0.0779, -0.0308] better (CTRL 0.4267, LH 0.3723)
  - LH − CTRL on impute_score +0.0184 [+0.0169, +0.0198] worse (CTRL 0.8336, LH 0.8520)
  - CTRL − strong (missforest) on sw_score +0.0287 [+0.0037, +0.0537] none
  - LH − strong (missforest) on sw_score -0.0354 [-0.0610, -0.0099] better
  - CTRL − strong (condexp) on impute_score -0.0142 [-0.0162, -0.0122] better
  - LH − strong (condexp) on impute_score +0.0042 [+0.0018, +0.0065] worse
- `electricity_20nan` (seen): mean kept epoch CTRL 363, LH 367; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score -0.0752 [-0.0807, -0.0697] better (CTRL 0.2750, LH 0.1998)
  - LH − CTRL on dist_score -0.0219 [-0.0273, -0.0166] better (CTRL 0.2492, LH 0.2273)
  - LH − CTRL on impute_score +0.0183 [+0.0144, +0.0223] worse (CTRL 0.6142, LH 0.6326)
  - CTRL − strong (missforest) on sw_score -0.0258 [-0.0315, -0.0200] better
  - LH − strong (missforest) on sw_score -0.1010 [-0.1075, -0.0944] better
  - CTRL − strong (missforest) on impute_score -0.0050 [-0.0135, +0.0034] none
  - LH − strong (missforest) on impute_score +0.0133 [+0.0036, +0.0230] worse
- `electricity_40nan` (seen): mean kept epoch CTRL 317, LH 316; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.1013 [-0.1117, -0.0909] better (CTRL 0.3506, LH 0.2493)
  - LH − CTRL on dist_score -0.0585 [-0.0669, -0.0501] better (CTRL 0.3118, LH 0.2533)
  - LH − CTRL on impute_score +0.0112 [-0.0034, +0.0259] none (CTRL 0.7537, LH 0.7650)
  - CTRL − strong (missforest) on sw_score -0.0267 [-0.0351, -0.0182] better
  - LH − strong (missforest) on sw_score -0.1280 [-0.1386, -0.1173] better
  - CTRL − strong (missforest) on impute_score -0.0345 [-0.0684, -0.0007] better
  - LH − strong (missforest) on impute_score -0.0233 [-0.0559, +0.0093] none
- `electricity_80nan` (seen): mean kept epoch CTRL 60, LH 49; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0844 [-0.1017, -0.0672] better (CTRL 0.6361, LH 0.5517)
  - LH − CTRL on dist_score -0.0838 [-0.1023, -0.0653] better (CTRL 0.5764, LH 0.4926)
  - LH − CTRL on impute_score +0.0100 [+0.0076, +0.0124] worse (CTRL 0.8997, LH 0.9097)
  - CTRL − strong (missforest) on sw_score +0.0266 [+0.0009, +0.0524] worse
  - LH − strong (missforest) on sw_score -0.0578 [-0.0862, -0.0294] better
  - CTRL − strong (condexp) on impute_score -0.0578 [-0.0610, -0.0547] better
  - LH − strong (condexp) on impute_score -0.0478 [-0.0506, -0.0451] better
- `letter_20nan` (seen): mean kept epoch CTRL 516, LH 493; at K (E184/E185's L − K on sw_score): worse
  - LH − CTRL on sw_score +0.1536 [+0.1458, +0.1613] worse (CTRL 0.1405, LH 0.2941)
  - LH − CTRL on dist_score +0.0577 [+0.0545, +0.0610] worse (CTRL 0.1646, LH 0.2223)
  - LH − CTRL on impute_score +0.0657 [+0.0635, +0.0679] worse (CTRL 0.4211, LH 0.4868)
  - CTRL − strong (missforest) on sw_score -0.1564 [-0.1602, -0.1526] better
  - LH − strong (missforest) on sw_score -0.0028 [-0.0135, +0.0079] none
  - CTRL − strong (missforest) on impute_score -0.0418 [-0.0456, -0.0380] better
  - LH − strong (missforest) on impute_score +0.0239 [+0.0194, +0.0285] worse

Primary, E184's 18 variants, LH − CTRL on sw_score over the 18 variants the control passes: better on 1, worse on 1 ['biodeg_20nan'] -> refuted
Secondary, E184's 18 variants, LH − CTRL on dist_score, all variants: better 1 / no difference 16 / worse 1 (fold-pair t, seed agreement)
Secondary, E184's 18 variants, LH − CTRL on impute_score, all variants: better 1 / no difference 9 / equivalent 1 / worse 7 (fold-pair t, seed agreement)
Beside, E184's 18 variants: the call on sw_score at H is E184/E185's at K on 14 of 18; differs on ['vehicle_40nan (K better, H none)', 'biodeg_40nan (K better, H none)', 'credit-g_20nan (K better, H none)', 'kr-vs-kp_80nan (K worse, H none)']

Primary, E185's 8 variants, LH − CTRL on sw_score over the 8 variants the control passes: better on 4, worse on 3 ['pendigits_20nan', 'pendigits_40nan', 'letter_20nan'] -> mixed
Secondary, E185's 8 variants, LH − CTRL on dist_score, all variants: better 4 / no difference 1 / worse 3 (fold-pair t, seed agreement)
Secondary, E185's 8 variants, LH − CTRL on impute_score, all variants: better 0 / no difference 1 / worse 7 (fold-pair t, seed agreement)
Beside, E185's 8 variants: the call on sw_score at H is E184/E185's at K on 3 of 8; differs on ['pendigits_40nan (K better, H worse)', 'pendigits_60nan (K better, H none)', 'pendigits_80nan (K none, H better)', 'electricity_40nan (K none, H better)', 'electricity_80nan (K none, H better)']
Secondary, against the best strong baseline (E182's, fitted on gorgona8) on sw_score, all 26: CTRL better 11 / no difference 8 / worse 7 (fold-pair t, seed agreement); LH better 13 / no difference 8 / worse 5 (fold-pair t, seed agreement)
Secondary, against the best strong baseline (E182's, fitted on gorgona8) on impute_score, all 26: CTRL better 16 / no difference 6 / worse 4 (fold-pair t, seed agreement); LH better 9 / no difference 10 / worse 7 (fold-pair t, seed agreement)
Beside, no rule: the 26 variants of both blocks the control passes, LH − CTRL on sw_score: better 5 / no difference 17 / worse 4 (fold-pair t, seed agreement)

For a flag question only (ADR 0026: biodeg is a confirmation table), the calls without biodeg's variants (the first calls above stand):
- `kc2_20nan` (seen): mean kept epoch CTRL 239, LH 221; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score +0.0015 [-0.0231, +0.0261] none (CTRL 0.4193, LH 0.4208)
  - LH − CTRL on dist_score +0.0002 [-0.0198, +0.0201] none (CTRL 0.2782, LH 0.2783)
  - LH − CTRL on impute_score -0.0013 [-0.0394, +0.0368] none (CTRL 0.5484, LH 0.5471)
  - CTRL − strong (missforest) on sw_score +0.0223 [-0.0382, +0.0828] none
  - LH − strong (missforest) on sw_score +0.0238 [-0.0336, +0.0812] none
  - CTRL − strong (softimpute) on impute_score +0.0107 [-0.1129, +0.1343] none
  - LH − strong (softimpute) on impute_score +0.0094 [-0.0885, +0.1072] none
- `kc2_40nan` (seen): mean kept epoch CTRL 201, LH 208; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0022 [-0.0155, +0.0110] none (CTRL 0.3772, LH 0.3750)
  - LH − CTRL on dist_score -0.0040 [-0.0146, +0.0065] none (CTRL 0.2469, LH 0.2429)
  - LH − CTRL on impute_score -0.0030 [-0.0161, +0.0101] none (CTRL 0.4919, LH 0.4889)
  - CTRL − strong (missforest) on sw_score +0.0024 [-0.0252, +0.0300] none
  - LH − strong (missforest) on sw_score +0.0001 [-0.0240, +0.0243] none
  - CTRL − strong (softimpute) on impute_score -0.0577 [-0.0888, -0.0265] better
  - LH − strong (softimpute) on impute_score -0.0607 [-0.0984, -0.0229] better
- `kc2_80nan` (seen): mean kept epoch CTRL 138, LH 148; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0169 [-0.0532, +0.0194] none (CTRL 0.4393, LH 0.4224)
  - LH − CTRL on dist_score -0.0156 [-0.0508, +0.0195] none (CTRL 0.3355, LH 0.3198)
  - LH − CTRL on impute_score -0.0055 [-0.0223, +0.0113] none (CTRL 0.7025, LH 0.6970)
  - CTRL − strong (missforest) on sw_score -0.0304 [-0.0707, +0.0100] none
  - LH − strong (missforest) on sw_score -0.0473 [-0.0794, -0.0152] better
  - CTRL − strong (missforest) on impute_score -0.0347 [-0.0621, -0.0072] better
  - LH − strong (missforest) on impute_score -0.0402 [-0.0662, -0.0141] better
- `vehicle_20nan` (seen): mean kept epoch CTRL 268, LH 272; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0028 [-0.0109, +0.0053] none (CTRL 0.3648, LH 0.3620)
  - LH − CTRL on dist_score -0.0059 [-0.0129, +0.0012] none (CTRL 0.2035, LH 0.1977)
  - LH − CTRL on impute_score +0.0123 [+0.0052, +0.0194] worse (CTRL 0.4158, LH 0.4281)
  - CTRL − strong (ice) on sw_score -0.0068 [-0.0159, +0.0024] none
  - LH − strong (ice) on sw_score -0.0096 [-0.0189, -0.0002] none
  - CTRL − strong (missforest) on impute_score -0.0303 [-0.0582, -0.0024] better
  - LH − strong (missforest) on impute_score -0.0180 [-0.0446, +0.0087] none
- `vehicle_40nan` (seen): mean kept epoch CTRL 206, LH 194; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score -0.0088 [-0.0203, +0.0028] none (CTRL 0.3583, LH 0.3495)
  - LH − CTRL on dist_score -0.0031 [-0.0122, +0.0061] none (CTRL 0.2201, LH 0.2170)
  - LH − CTRL on impute_score +0.0171 [+0.0047, +0.0294] worse (CTRL 0.4965, LH 0.5136)
  - CTRL − strong (softimpute) on sw_score +0.0059 [-0.0085, +0.0203] none
  - LH − strong (softimpute) on sw_score -0.0029 [-0.0178, +0.0119] none
  - CTRL − strong (missforest) on impute_score -0.0226 [-0.0474, +0.0021] none
  - LH − strong (missforest) on impute_score -0.0056 [-0.0280, +0.0169] none
- `vehicle_80nan` (seen): mean kept epoch CTRL 54, LH 51; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0131 [-0.0523, +0.0261] none (CTRL 0.4825, LH 0.4694)
  - LH − CTRL on dist_score -0.0021 [-0.0425, +0.0382] none (CTRL 0.3745, LH 0.3724)
  - LH − CTRL on impute_score +0.0187 [+0.0130, +0.0245] worse (CTRL 0.8109, LH 0.8297)
  - CTRL − strong (missforest) on sw_score +0.0205 [-0.0205, +0.0614] none
  - LH − strong (missforest) on sw_score +0.0074 [-0.0424, +0.0572] none
  - CTRL − strong (missforest) on impute_score +0.0405 [+0.0234, +0.0575] worse
  - LH − strong (missforest) on impute_score +0.0592 [+0.0428, +0.0756] worse
- `biodeg_20nan` (seen): mean kept epoch CTRL 265, LH 287; at K (E184/E185's L − K on sw_score): worse
  - LH − CTRL on sw_score +0.0114 [+0.0007, +0.0220] worse (CTRL 0.4898, LH 0.5011)
  - LH − CTRL on dist_score +0.0316 [+0.0228, +0.0404] worse (CTRL 0.2759, LH 0.3075)
  - LH − CTRL on impute_score +0.0209 [+0.0042, +0.0376] worse (CTRL 0.5928, LH 0.6137)
  - CTRL − strong (missforest) on sw_score -0.0502 [-0.0605, -0.0398] better
  - LH − strong (missforest) on sw_score -0.0388 [-0.0513, -0.0263] better
  - CTRL − strong (missforest) on impute_score -0.0341 [-0.0528, -0.0155] better
  - LH − strong (missforest) on impute_score -0.0132 [-0.0336, +0.0072] none
- `biodeg_40nan` (seen): mean kept epoch CTRL 251, LH 250; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score -0.0070 [-0.0175, +0.0036] none (CTRL 0.4248, LH 0.4178)
  - LH − CTRL on dist_score +0.0096 [-0.0021, +0.0212] none (CTRL 0.2824, LH 0.2920)
  - LH − CTRL on impute_score +0.0153 [+0.0060, +0.0246] worse (CTRL 0.6588, LH 0.6741)
  - CTRL − strong (missforest) on sw_score -0.0843 [-0.0969, -0.0716] better
  - LH − strong (missforest) on sw_score -0.0912 [-0.1034, -0.0791] better
  - CTRL − strong (missforest) on impute_score -0.0360 [-0.0524, -0.0197] better
  - LH − strong (missforest) on impute_score -0.0207 [-0.0355, -0.0060] better
- `biodeg_80nan` (seen): mean kept epoch CTRL 124, LH 133; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0181 [-0.0719, +0.0356] none (CTRL 0.6630, LH 0.6448)
  - LH − CTRL on dist_score -0.0137 [-0.0780, +0.0506] none (CTRL 0.5719, LH 0.5582)
  - LH − CTRL on impute_score +0.0100 [-0.0017, +0.0216] none (CTRL 0.9883, LH 0.9982)
  - CTRL − strong (softimpute) on sw_score +0.0976 [+0.0052, +0.1901] worse
  - LH − strong (softimpute) on sw_score +0.0795 [-0.0266, +0.1856] none
  - CTRL − strong (missforest) on impute_score +0.0628 [+0.0496, +0.0759] worse
  - LH − strong (missforest) on impute_score +0.0727 [+0.0588, +0.0867] worse
- `credit-g_20nan` (seen): mean kept epoch CTRL 101, LH 86; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score -0.0076 [-0.0265, +0.0114] none (CTRL 0.7122, LH 0.7046)
  - LH − CTRL on dist_score -0.0061 [-0.0394, +0.0273] none (CTRL 0.5047, LH 0.4987)
  - LH − CTRL on impute_score +0.0225 [+0.0142, +0.0308] worse (CTRL 0.8839, LH 0.9064)
  - CTRL − strong (ice) on sw_score +0.0524 [+0.0297, +0.0751] worse
  - LH − strong (ice) on sw_score +0.0448 [+0.0219, +0.0677] worse
  - CTRL − strong (missforest) on impute_score -0.0068 [-0.0232, +0.0097] none
  - LH − strong (missforest) on impute_score +0.0157 [-0.0008, +0.0322] none
- `credit-g_40nan` (seen): mean kept epoch CTRL 66, LH 63; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score +0.0051 [-0.0232, +0.0333] none (CTRL 0.6892, LH 0.6943)
  - LH − CTRL on dist_score +0.0100 [-0.0253, +0.0454] none (CTRL 0.5743, LH 0.5843)
  - LH − CTRL on impute_score +0.0063 [-0.0053, +0.0179] none (CTRL 0.9318, LH 0.9380)
  - CTRL − strong (ice) on sw_score +0.2028 [+0.1667, +0.2389] worse
  - LH − strong (ice) on sw_score +0.2079 [+0.1504, +0.2654] worse
  - CTRL − strong (missforest) on impute_score +0.0005 [-0.0130, +0.0140] none
  - LH − strong (missforest) on impute_score +0.0068 [-0.0079, +0.0215] none
- `credit-g_60nan` (seen): mean kept epoch CTRL 39, LH 42; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0006 [-0.0449, +0.0436] none (CTRL 0.7320, LH 0.7314)
  - LH − CTRL on dist_score -0.0001 [-0.0580, +0.0578] none (CTRL 0.6671, LH 0.6670)
  - LH − CTRL on impute_score +0.0045 [-0.0019, +0.0110] none (CTRL 0.9899, LH 0.9944)
  - CTRL − strong (ice) on sw_score +0.2818 [+0.2248, +0.3388] worse
  - LH − strong (ice) on sw_score +0.2812 [+0.2137, +0.3487] worse
  - CTRL − strong (condexp) on impute_score +0.0016 [-0.0094, +0.0125] none
  - LH − strong (condexp) on impute_score +0.0061 [-0.0027, +0.0149] none
- `credit-g_80nan` (seen): mean kept epoch CTRL 22, LH 17; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score +0.0334 [-0.0135, +0.0803] none (CTRL 0.8704, LH 0.9038)
  - LH − CTRL on dist_score +0.0347 [-0.0164, +0.0858] none (CTRL 0.8525, LH 0.8872)
  - LH − CTRL on impute_score -0.0067 [-0.0148, +0.0013] none (CTRL 1.0248, LH 1.0181)
  - CTRL − strong (ice) on sw_score +0.2948 [+0.2282, +0.3613] worse
  - LH − strong (ice) on sw_score +0.3282 [+0.2795, +0.3769] worse
  - CTRL − strong (condexp) on impute_score +0.0267 [+0.0155, +0.0379] worse
  - LH − strong (condexp) on impute_score +0.0200 [+0.0097, +0.0303] worse
- `kr-vs-kp_20nan` (seen): mean kept epoch CTRL 252, LH 238; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score +0.0000 [-0.0131, +0.0132] none (CTRL 0.3149, LH 0.3150)
  - LH − CTRL on dist_score -0.0020 [-0.0204, +0.0163] none (CTRL 0.1980, LH 0.1960)
  - LH − CTRL on impute_score +0.0016 [-0.0105, +0.0137] none (CTRL 0.5930, LH 0.5946)
  - CTRL − strong (missforest) on sw_score -0.0068 [-0.0218, +0.0082] none
  - LH − strong (missforest) on sw_score -0.0068 [-0.0199, +0.0064] none
  - CTRL − strong (missforest) on impute_score -0.0722 [-0.0831, -0.0613] better
  - LH − strong (missforest) on impute_score -0.0706 [-0.0801, -0.0611] better
- `kr-vs-kp_40nan` (seen): mean kept epoch CTRL 221, LH 221; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0114 [-0.0256, +0.0029] none (CTRL 0.3367, LH 0.3254)
  - LH − CTRL on dist_score -0.0090 [-0.0273, +0.0092] none (CTRL 0.2781, LH 0.2690)
  - LH − CTRL on impute_score +0.0038 [-0.0031, +0.0107] none (CTRL 0.7255, LH 0.7293)
  - CTRL − strong (missforest) on sw_score -0.0489 [-0.0632, -0.0345] better
  - LH − strong (missforest) on sw_score -0.0602 [-0.0771, -0.0433] better
  - CTRL − strong (missforest) on impute_score -0.0780 [-0.0882, -0.0677] better
  - LH − strong (missforest) on impute_score -0.0742 [-0.0827, -0.0657] better
- `kr-vs-kp_60nan` (seen): mean kept epoch CTRL 73, LH 72; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score +0.0187 [-0.0033, +0.0408] none (CTRL 0.4455, LH 0.4643)
  - LH − CTRL on dist_score +0.0244 [-0.0042, +0.0529] none (CTRL 0.4228, LH 0.4472)
  - LH − CTRL on impute_score -0.0034 [-0.0074, +0.0007] equivalent (CTRL 0.8732, LH 0.8698)
  - CTRL − strong (missforest) on sw_score -0.1159 [-0.1503, -0.0815] better
  - LH − strong (missforest) on sw_score -0.0971 [-0.1313, -0.0630] better
  - CTRL − strong (missforest) on impute_score -0.0664 [-0.0805, -0.0522] better
  - LH − strong (missforest) on impute_score -0.0697 [-0.0821, -0.0574] better
- `kr-vs-kp_80nan` (seen): mean kept epoch CTRL 26, LH 28; at K (E184/E185's L − K on sw_score): worse
  - LH − CTRL on sw_score +0.0014 [-0.0150, +0.0178] none (CTRL 0.6203, LH 0.6217)
  - LH − CTRL on dist_score +0.0023 [-0.0162, +0.0208] none (CTRL 0.6653, LH 0.6677)
  - LH − CTRL on impute_score -0.0038 [-0.0062, -0.0013] better (CTRL 1.0117, LH 1.0080)
  - CTRL − strong (missforest) on sw_score -0.1522 [-0.2099, -0.0945] better
  - LH − strong (missforest) on sw_score -0.1508 [-0.2147, -0.0868] better
  - CTRL − strong (condexp) on impute_score +0.0117 [+0.0015, +0.0220] worse
  - LH − strong (condexp) on impute_score +0.0080 [-0.0029, +0.0189] none
- `spambase_20nan` (seen): mean kept epoch CTRL 256, LH 204; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score -0.1909 [-0.2087, -0.1732] better (CTRL 0.7441, LH 0.5531)
  - LH − CTRL on dist_score -0.0427 [-0.0629, -0.0226] better (CTRL 0.5119, LH 0.4691)
  - LH − CTRL on impute_score +0.0419 [+0.0315, +0.0524] worse (CTRL 0.8488, LH 0.8907)
  - CTRL − strong (missforest) on sw_score +0.0303 [+0.0115, +0.0491] worse
  - LH − strong (missforest) on sw_score -0.1606 [-0.1799, -0.1413] better
  - CTRL − strong (missforest) on impute_score -0.0094 [-0.0170, -0.0018] better
  - LH − strong (missforest) on impute_score +0.0325 [+0.0211, +0.0439] worse
- `pendigits_20nan` (seen): mean kept epoch CTRL 482, LH 504; at K (E184/E185's L − K on sw_score): worse
  - LH − CTRL on sw_score +0.0884 [+0.0839, +0.0928] worse (CTRL 0.1296, LH 0.2180)
  - LH − CTRL on dist_score +0.0524 [+0.0497, +0.0551] worse (CTRL 0.0769, LH 0.1293)
  - LH − CTRL on impute_score +0.0349 [+0.0328, +0.0369] worse (CTRL 0.3026, LH 0.3375)
  - CTRL − strong (missforest) on sw_score -0.0541 [-0.0580, -0.0501] better
  - LH − strong (missforest) on sw_score +0.0343 [+0.0271, +0.0415] worse
  - CTRL − strong (missforest) on impute_score -0.0315 [-0.0369, -0.0260] better
  - LH − strong (missforest) on impute_score +0.0034 [-0.0024, +0.0092] none
- `pendigits_40nan` (seen): mean kept epoch CTRL 481, LH 478; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score +0.0536 [+0.0496, +0.0577] worse (CTRL 0.1097, LH 0.1633)
  - LH − CTRL on dist_score +0.0284 [+0.0257, +0.0311] worse (CTRL 0.0775, LH 0.1059)
  - LH − CTRL on impute_score +0.0261 [+0.0221, +0.0301] worse (CTRL 0.3912, LH 0.4173)
  - CTRL − strong (missforest) on sw_score -0.1298 [-0.1360, -0.1237] better
  - LH − strong (missforest) on sw_score -0.0762 [-0.0827, -0.0698] better
  - CTRL − strong (missforest) on impute_score -0.1066 [-0.1122, -0.1009] better
  - LH − strong (missforest) on impute_score -0.0805 [-0.0872, -0.0737] better
- `pendigits_60nan` (seen): mean kept epoch CTRL 394, LH 338; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score -0.0085 [-0.0201, +0.0031] none (CTRL 0.1608, LH 0.1524)
  - LH − CTRL on dist_score -0.0041 [-0.0128, +0.0046] none (CTRL 0.1188, LH 0.1147)
  - LH − CTRL on impute_score +0.0282 [+0.0202, +0.0362] worse (CTRL 0.5727, LH 0.6009)
  - CTRL − strong (softimpute) on sw_score -0.1565 [-0.1668, -0.1462] better
  - LH − strong (softimpute) on sw_score -0.1650 [-0.1787, -0.1513] better
  - CTRL − strong (missforest) on impute_score -0.1355 [-0.1448, -0.1262] better
  - LH − strong (missforest) on impute_score -0.1073 [-0.1201, -0.0945] better
- `pendigits_80nan` (seen): mean kept epoch CTRL 52, LH 25; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0641 [-0.0966, -0.0316] better (CTRL 0.5377, LH 0.4736)
  - LH − CTRL on dist_score -0.0544 [-0.0779, -0.0308] better (CTRL 0.4267, LH 0.3723)
  - LH − CTRL on impute_score +0.0184 [+0.0169, +0.0198] worse (CTRL 0.8336, LH 0.8520)
  - CTRL − strong (missforest) on sw_score +0.0287 [+0.0037, +0.0537] none
  - LH − strong (missforest) on sw_score -0.0354 [-0.0610, -0.0099] better
  - CTRL − strong (condexp) on impute_score -0.0142 [-0.0162, -0.0122] better
  - LH − strong (condexp) on impute_score +0.0042 [+0.0018, +0.0065] worse
- `electricity_20nan` (seen): mean kept epoch CTRL 363, LH 367; at K (E184/E185's L − K on sw_score): better
  - LH − CTRL on sw_score -0.0752 [-0.0807, -0.0697] better (CTRL 0.2750, LH 0.1998)
  - LH − CTRL on dist_score -0.0219 [-0.0273, -0.0166] better (CTRL 0.2492, LH 0.2273)
  - LH − CTRL on impute_score +0.0183 [+0.0144, +0.0223] worse (CTRL 0.6142, LH 0.6326)
  - CTRL − strong (missforest) on sw_score -0.0258 [-0.0315, -0.0200] better
  - LH − strong (missforest) on sw_score -0.1010 [-0.1075, -0.0944] better
  - CTRL − strong (missforest) on impute_score -0.0050 [-0.0135, +0.0034] none
  - LH − strong (missforest) on impute_score +0.0133 [+0.0036, +0.0230] worse
- `electricity_40nan` (seen): mean kept epoch CTRL 317, LH 316; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.1013 [-0.1117, -0.0909] better (CTRL 0.3506, LH 0.2493)
  - LH − CTRL on dist_score -0.0585 [-0.0669, -0.0501] better (CTRL 0.3118, LH 0.2533)
  - LH − CTRL on impute_score +0.0112 [-0.0034, +0.0259] none (CTRL 0.7537, LH 0.7650)
  - CTRL − strong (missforest) on sw_score -0.0267 [-0.0351, -0.0182] better
  - LH − strong (missforest) on sw_score -0.1280 [-0.1386, -0.1173] better
  - CTRL − strong (missforest) on impute_score -0.0345 [-0.0684, -0.0007] better
  - LH − strong (missforest) on impute_score -0.0233 [-0.0559, +0.0093] none
- `electricity_80nan` (seen): mean kept epoch CTRL 60, LH 49; at K (E184/E185's L − K on sw_score): none
  - LH − CTRL on sw_score -0.0844 [-0.1017, -0.0672] better (CTRL 0.6361, LH 0.5517)
  - LH − CTRL on dist_score -0.0838 [-0.1023, -0.0653] better (CTRL 0.5764, LH 0.4926)
  - LH − CTRL on impute_score +0.0100 [+0.0076, +0.0124] worse (CTRL 0.8997, LH 0.9097)
  - CTRL − strong (missforest) on sw_score +0.0266 [+0.0009, +0.0524] worse
  - LH − strong (missforest) on sw_score -0.0578 [-0.0862, -0.0294] better
  - CTRL − strong (condexp) on impute_score -0.0578 [-0.0610, -0.0547] better
  - LH − strong (condexp) on impute_score -0.0478 [-0.0506, -0.0451] better
- `letter_20nan` (seen): mean kept epoch CTRL 516, LH 493; at K (E184/E185's L − K on sw_score): worse
  - LH − CTRL on sw_score +0.1536 [+0.1458, +0.1613] worse (CTRL 0.1405, LH 0.2941)
  - LH − CTRL on dist_score +0.0577 [+0.0545, +0.0610] worse (CTRL 0.1646, LH 0.2223)
  - LH − CTRL on impute_score +0.0657 [+0.0635, +0.0679] worse (CTRL 0.4211, LH 0.4868)
  - CTRL − strong (missforest) on sw_score -0.1564 [-0.1602, -0.1526] better
  - LH − strong (missforest) on sw_score -0.0028 [-0.0135, +0.0079] none
  - CTRL − strong (missforest) on impute_score -0.0418 [-0.0456, -0.0380] better
  - LH − strong (missforest) on impute_score +0.0239 [+0.0194, +0.0285] worse

Primary, E184's 18 variants less ['biodeg_20nan', 'biodeg_40nan', 'biodeg_80nan'], LH − CTRL on sw_score over the 15 variants the control passes: better on 1, worse on 0 [] -> refuted
Secondary, E184's 18 variants, LH − CTRL on dist_score, all variants: better 1 / no difference 14 / worse 0 (fold-pair t, seed agreement)
Secondary, E184's 18 variants, LH − CTRL on impute_score, all variants: better 1 / no difference 8 / equivalent 1 / worse 5 (fold-pair t, seed agreement)
Beside, E184's 18 variants: the call on sw_score at H is E184/E185's at K on 12 of 15; differs on ['vehicle_40nan (K better, H none)', 'credit-g_20nan (K better, H none)', 'kr-vs-kp_80nan (K worse, H none)']

Primary, E185's 8 variants, LH − CTRL on sw_score over the 8 variants the control passes: better on 4, worse on 3 ['pendigits_20nan', 'pendigits_40nan', 'letter_20nan'] -> mixed
Secondary, E185's 8 variants, LH − CTRL on dist_score, all variants: better 4 / no difference 1 / worse 3 (fold-pair t, seed agreement)
Secondary, E185's 8 variants, LH − CTRL on impute_score, all variants: better 0 / no difference 1 / worse 7 (fold-pair t, seed agreement)
Beside, E185's 8 variants: the call on sw_score at H is E184/E185's at K on 3 of 8; differs on ['pendigits_40nan (K better, H worse)', 'pendigits_60nan (K better, H none)', 'pendigits_80nan (K none, H better)', 'electricity_40nan (K none, H better)', 'electricity_80nan (K none, H better)']
```

</details>

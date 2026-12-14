# H against missForest on E44's confirmation set, the half of step 0b's confirmation block that is on this disk (E232, T86; pre-registered 2026-12-14 01:23 GMT-3)

This ticket was written and committed before the read. Nothing is trained or fitted: CPU only, on medusa1, from the 45
E44 runs already in the store and under `mlruns/`. The checks below ran before the commit and print no score (Notes).

- **Why:** step 0b of the plan [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md) lists "the
  confirmation set's missing H contrasts (tuned bar, missForest)". E44 ([04](04-confirmation.md)) logged H beside K on
  one trajectory per run; it read H against the bar of 5 (11 better, 2 no difference, 1 equivalent, 1 worse), and E57
  ([12](12-default-output-vs-tabpfn.md)) read H against TabPFN (5/5/5). H against missForest, the strong tier's live
  member (ADR 0021), was never called on these runs. ADR 0024 as amended on 2026-12-09 makes H the headline of every
  claim.
- **Only the missForest half.** The tuned bar on E44's folds is E42's files under
  `/scratch2/diogoneiss/trident-2026-10-17-baseline-budget/csv/` on gorgona8, unreachable since 2026-12-12 about 12:14
  GMT-3, and E41's linear arms (the rest of the strong tier) are under `/scratch2/.../linear-baselines/csv/` there too.
  Neither is on this disk, so this study reads missForest alone; the tuned bar and the whole strong tier at H wait for
  gorgona8 and get their own ticket.
- **The user's go (2026-12-14, about 00:45 GMT-3), verbatim: "ok, faça o 1 a 4. dou o ok para mover o e228 pra ca".**
  Item 4 of the list it answered read: "Passo 0b, conjunto de confirmação: H − missForest, CPU, minutos; a metade da
  barra tunada depende de arquivos da gorgona8". The design below (units, rule, checks, what is beside) is the
  agent's proposal, not the user's.
- **Task:** T86 (the results on H), as tickets 102 to 114.
- **Code (new file only; no existing file changes):** `scripts/experiments/confirmation_h_missforest.py`:
  `--selftest` (synthetic frames only), `--checks` (no score) and `--read` (the read, once). It imports
  `confirmation_report`'s `VARIANTS`, `SEEDS`, `EIGHTY`, `EXPERIMENT` and `SESOI`, and its contrast is
  `confirmation_report.contrast`'s body with H as the readout and `missforest` as the opponent; the selftest asserts
  the two give the same `Verdict` on made-up runs. mypy strict passes on the file. Nothing under `src/`, `train.py`,
  `datasets/`, `report_common.py` or any existing script changes; `graphify update .` was not run (new file only,
  nothing else may change).

## What is already seen (no score of this study was read)

- **Ticket 04's Outcome on these 45 runs, per variant:** K, the bar of 5, the tuned bar, K − bar, K − tuned bar,
  K − the strong tier, H − bar and KC − K; and as tallies: K against missForest 12 / 1 / 2, K − H (K better on 5, worse
  on none), M − H.
- **K − missForest is printed per variant, with interval and call, on seven of the 15:** `electricity` at 40, 60 and
  80nan in the electricity report ([2026-10-20-t29-electricity](../../reports/2026-10-20-t29-electricity.md), with
  missForest's per-column scores); and `vehicle_40nan`, `vehicle_80nan`, `biodeg_40nan` and `biodeg_80nan` in E159's
  12-variant printout (ticket [57](57-remasker-letter.md), headed "Confirmation set (E44), seeds 707/808/909"), as
  K − best_of_all where the best of all is missForest on every seed. Ticket [59](59-missforest-hybrid.md)'s Why
  quotes the two at 80nan from that printout, so they are these runs.
- **A sign of this study's measure is already written for two variants:** ticket 59's Outcome says H trails
  missForest on `vehicle_80nan` and `biodeg_80nan` at E90's seeds "as on the confirmation set". No H − missForest
  printed on these runs backs that sentence (its basis is not stated; the search below found none); it is disclosed as
  prior knowledge of the direction on those two.
- **So H − missForest's mean is derivable by arithmetic:** as (H − bar) − (K − bar) + (K − missForest), from ticket
  04's columns and the prints above; on the others wherever the strong tier's best was missForest, via ticket 04's
  K − strong or the K − strong_live column of the 2026-11-15 meeting extract
  (`docs/reports/2026-11-15-reuniao-pesquisadores/extracts/imputacao-oponentes.json`, E44's table), or via H − TabPFN
  plus TabPFN − strong (E55, E57). Nobody did that sum for this ticket. The intervals, the seed means and the calls of
  H − missForest were never printed on these runs.
- **E55 and E57** (tickets [10](10-tabpfn.md), [12](12-default-output-vs-tabpfn.md)) print K, KC and H − TabPFN and
  TabPFN − the strong tier per variant on these runs.
- **On other seeds:** E162 ([59](59-missforest-hybrid.md)) printed H − missForest on `vehicle_80nan` and `biodeg_80nan`
  at E89's and E90's seeds (H worse); E45 and E46 (tickets 05, 06) printed G/H − missForest on other variants and
  seeds. None of these are E44's runs.
- **E220** ([107](107-h-estimator.md)) lists this tag among its sources for H − K (its pool is filtered; not checked
  whether these runs entered it) and printed only coverage. E75
  ([28](28-remask-ensemble.md)) read H with and without re-masking on them, not against missForest.
- **missForest is not in "the bar"** that ticket 04 read H against: it is in `STRONG_BASELINES`, hence in
  `OUTSIDE_THE_BAR` (`src/training/summary.py`), and `--checks` asserts on every run that the bar's member is never
  missForest.
- Searched for earlier H − missForest prints: `docs/tickets`, `docs/EXPERIMENTATION_LOG.md`, `docs/plans`,
  `docs/adr` and `scripts/`, for "H − missForest", "H - missforest", "H against missForest" and the like, and every
  script that reads the tag `confirmation-2026-10-17` or imports `confirmation_report`; then, on the 88 files naming
  the confirmation set or its seeds, for G/H/loss-checkpoint/deployable readouts against missForest, the strong tier
  or the best of all. No H − missForest, H − strong or H − best-of-all print on these runs. The K-side prints found
  are listed above (ticket 57's printout among them). `docs/reports/` holds H − missForest and H − strong only in the
  MNAR and MAR material (E45/E46/E63/E64, other variants and seeds: the 2026-10-27 and 2026-11-15 meeting files,
  whose tables with H and missForest levels have no row on these runs).

## What this study is and is not (disclosures)

- **A second readout of E44's trainings, not new data.** Same runs, folds and cells; never pooled with E44, E57 or
  E162, and never called a replication.
- **E44's runs, not their reruns.** `confirmation_report.cell` today swaps `pendigits_40nan`, `letter_40nan` and
  `pendigits_60nan` for their ADR 0037 reruns (`adr37-thesis-pre-2026-11-03`, same seeds). This study reads all 15
  variants from E44's own tag: the reruns are a later configuration (ADRs 0036 and 0037, accepted after E44's read),
  not the pre-registered confirmation, and ticket 04's tallies reproduce on the tag's own runs (Checks). The reruns
  carry H and missForest too (checked by column name only: 9 parents, one per (variant, seed), five folds each, on
  ADR 0027's calibrated layout); they are not read here. So on those three variants this study's calls describe
  E44's configuration, not today's default.
- **H is the loss checkpoint of the same trajectory.** With DECODE_PATIENCE 0 every run trains all 450 decode epochs
  and keeps the lowest-validation-loss state beside the induced one (`decoding.py`, `score_checkpoints`); H is that
  state scored on the headline's test cells (checked: its cell counts equal the headline's on every fold), and
  missForest is scored live on the run's induced cells. The fold tables carry no cell count for the baselines, so that
  missForest's cells are H's rests on the pipeline, as in ticket 04. The loss epoch equals the induced epoch on 2 of
  225 folds.
- **KC is not beside.** E44's runs carry KC (`impute/induced/calibrated/*`), an oracle calibration on the gaps' truth;
  only K, the oracle checkpoint, is printed beside, as ticket 04's K − missForest tally is the line H is set against.
- **`biodeg` is a confirmation table (ADR 0026 decision 3).** Its two variants are confirmation variants here as in
  E44; nothing is chosen on them. ADR 0026's limit holds: a result on `biodeg` is a confirmation on a table the
  defaults have seen, and the other 13 variants are new draws and levels of development tables, as ticket 04 called
  them.
- **missForest is untuned (ADR 0016's settings)**; the tuned missForest of E42's second pass is on gorgona8 and not
  read.
- MCAR only; one draw per level; no default and no ADR change whatever the result.

## Hypothesis and expectation (the agent's guess, written before the read)

- **Hypothesis:** H keeps K's standing against missForest on the confirmation set (K: 12 better, 1 no difference,
  2 worse).
- **Expectation,** knowing that K beats H on 5 variants and is worse on none, and that H − bar is 11/2/1/1: H's calls
  equal K's on every variant about 45; one or two variants move from better to no difference about 45; a new "worse"
  about 10.

## Measures and decision rule (fixed before the read)

- **Units:** the 45 finished parents of `experiment = confirmation-2026-10-17` (15 variants × seeds 707/808/909,
  five folds each), one per (variant, seed), from that tag only.
- **Primary, per variant (E44's rule, ticket 04's words with H in K's place):** on the induced `impute_score`, H −
  missForest over 15 fold pairs. "The verdict needs the 95% t-interval to exclude zero and all three seeds to agree. A
  call without a verdict whose interval lies inside ±1% of the opponent's mean is 'equivalent' (D3)." The 1% is of
  missForest's mean over the three seeds' means (`confirmation_report.contrast`), `report_common.verdict`.
- **The statement is the tally,** as printed: better / no difference / equivalent / worse over the 15 variants, with
  the variants named. E44 set no study-level threshold against missForest alone (its D14 counts were for wins against
  both bars), so none is borrowed here.
- **Secondary, E44's own for each opponent:** the tally at 80nan (6 variants); across tables, the mean gap per table
  with a two-sided Wilcoxon over the 6 tables (with 6 tables the smallest p is 0.031).
- **Beside (printed with its per-variant call; no study-level statement is drawn from it):** K − missForest per
  variant (ticket 04's tally, reproduced by `--checks`), and the variants whose call differs between K and H.
- **What the outcomes mean, written now:**
  - **H's calls equal K's on all 15:** the deployable readout keeps K's standing against missForest on E44's
    confirmation runs; the thesis can state that line at H (missForest only, untuned; on `pendigits_40nan`,
    `letter_40nan` and `pendigits_60nan` for E44's configuration, not the ADR 0037 reruns).
  - **Some calls differ:** they are named; the confirmation's missForest line is stated at H with those variants, and
    the K line is kept beside as an oracle readout. Nothing else changes.
- **Read once,** on medusa1: `--read`, which reruns every check and stops on any failure, and refuses anything but one
  run per (variant, seed) for all 45.

## Checks (no score)

`--checks` exits 0 only when:

- **the store** (`mlflow.db?mode=ro`): exactly 90 parents under the tag, 45 sources and 45 mirrors, all FINISHED and
  active; on every source, tags `host` gorgona8, `decode_checkpoint` induced, `decode_calibration` none,
  `decode_patience` 0, `task` imputation, and parameters `DECODE_CHECKPOINT` induced, `DECODE_PATIENCE` 0,
  `EPOCHS_DECODE` 450;
- **the fold tables** on this disk: one per (variant, seed), folds 1 to 5; `report_common.readout_key` resolves H to
  `impute/induced/loss_checkpoint/impute_score` and K to `impute/induced/impute_score`; H's `n_num_cells` and
  `n_cat_cells` equal the headline's on every fold; H, K, missForest and both checkpoint epochs finite; the epochs
  within 0 to 450; missForest in the strong tier and outside the bar, never the bar's member;
- **the recorded reads reproduce** on these runs: ticket 04's H − bar tally (11/2/1/1) and K − missForest tally
  (12/1/2), printed as "reproduced" only.

## Machines and schedule

medusa1 (the leader since 2026-12-13), CPU, one process; `--checks` takes about a second. No GPU, no lane, nothing
written to the store or any state directory. E228 and E229 are untouched.

## Notes

- **2026-12-14 00:58 GMT-3, before the commit (no score).** `--selftest` passed (synthetic: the verdict against a hand
  computation; this contrast equal to `confirmation_report.contrast` on made-up runs; a redirected variant read from
  E44's tag; `check_run` refusing a changed cell count, a missing missForest column and an epoch out of range; a
  made-up full read of 45 runs, output captured, whose primary tally equals a hand count). mypy
  strict clean on the file. `--checks` exit 0: "45 finished source parents under confirmation-2026-10-17 with 45
  mirrors, none other; tags … and parameters … on all 45"; "45 fold tables on this disk, five folds each; H at
  impute/induced/loss_checkpoint/impute_score and K at impute/induced/impute_score …; the loss epoch equals the induced
  epoch on 2 of 225 folds"; "ticket 04's H − bar tally on these runs: reproduced"; "ticket 04's K − missforest tally on
  these runs: reproduced".
- **2026-12-14 01:07 GMT-3, review before the commit (no score).** The store check now also asserts 90 parents in all
  under the tag (no parent without an `is_mirror` tag). `--selftest`, `--checks` (exit 0, same lines) and mypy strict
  on the file rerun clean after that change. What is already seen gained ticket 57's printout and ticket 59's
  sentence; the ADR 0037 reruns checked by column name only.
- **2026-12-14 01:25 GMT-3, the drafts' open questions, closed by the lead at the commit** (the user is away until
  about 09:00 GMT-3): the ADR 0037 reruns are not printed beside; the statement is the tally, with no study-level
  threshold; filed under T86 as ticket 117.

## Outcome (2026-12-14 01:24 GMT-3, read once on medusa1): some calls differ from K's

`confirmation_h_missforest.py --read`, exit 0; the unedited printout is `/scratch/diogoneiss/e232-read.txt`. Every
check passed (45 sources and 45 mirrors, H at the loss checkpoint with the headline's cell counts on every fold,
ticket 04's H − bar and K − missForest tallies reproduced).

- **Primary, H − missForest over the 15 variants: better 10, no difference 3, worse 2** (K, beside: 12 / 1 / 2).
  - Better: `pendigits` 40/60/80nan (−0.0695, −0.1178, −0.1076), `letter` 40/60/80nan (−0.0544, −0.0775, −0.0830),
    `electricity` 60/80nan (−0.0810, −0.1051), `biodeg_40nan` (−0.0244), `kc2_40nan` (−0.0706).
  - No difference: `electricity_40nan` (−0.0183 [−0.0642, +0.0277], as K), `vehicle_40nan` (−0.0166 [−0.0382,
    +0.0051]; K better), `kc2_80nan` (−0.0346 [−0.0788, +0.0097]; K better).
  - Worse: `vehicle_80nan` (+0.0504 [+0.0406, +0.0602]) and `biodeg_80nan` (+0.0602 [+0.0484, +0.0719]), as K
    (+0.0425, +0.0489): wider at H.
- **Secondary:** at 80nan better 3, no difference 1, worse 2; across the six tables the mean gap is below zero on 4,
  two-sided Wilcoxon p = 0.156.
- **Calls that differ from K's:** `vehicle_40nan` and `kc2_80nan`, better → no difference.

**Reading (the rule's "some calls differ").** On E44's confirmation runs the deployable readout keeps most of K's
standing against the untuned missForest: better on 10 of 15, and every difference but the two 80nan losses is
negative. Two wins at K are not shown at H (`vehicle_40nan`, `kc2_80nan`, both intervals now including zero), and
the two losses grow. The thesis's missForest line on the confirmation set is stated at H as 10 / 3 / 2, with K's
12 / 1 / 2 beside as an oracle readout; on `pendigits_40nan`, `letter_40nan` and `pendigits_60nan` it describes E44's
configuration, not the ADR 0037 reruns. The tuned bar's half waits for gorgona8. No default and no ADR change.

# Can the default decoder's H be predicted from the K and KC of the same run, with the table left out? (E220; pre-registered 2026-12-10 14:24 GMT-3)

This ticket was written and committed before the study's read. It trains nothing and writes nothing to the store:
every run it reads finished between 2026-10-03 and 2026-11-03. `--checks`, run before this ticket, prints no score.

- **Why:** K (ADR 0015, the checkpoint picked by the validation gaps) and KC (ADR 0027, K calibrated) are oracle
  readouts. H, the epoch of the lowest validation loss with no calibration (ADR 0024), is the only deployable one, and
  since ADR 0024's amendment of 2026-12-09 it is the headline. Since 2026-11-17 most studies logged K and KC only. The
  plan [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md) measures H where it must and asks, in its
  step 0a, whether the rest can carry an "estimated H" column: H predicted from the K (or KC) of the same run by a
  rule learned on runs that hold both. This study tests that rule on the runs already paid for, each table left out
  in turn.
- **The user's go (2026-12-09):** "quero replicar os experimentos relevantes anteriores em H para ter suas metricas
  comparativas", then "concordo com tudo, va" to the plan, whose decision 4 accepts pooling the paid pairs across
  studies to fit the estimator. The pool is one estimator's training set, not a claim.
- **Task:** T86.
- **Code:** `scripts/experiments/h_estimator_report.py` (new; `--selftest` passes, mypy strict clean). It reuses
  `report_common` (`parents`, `fold_table`, `readout_key`, `table_of`). No training code and no store write. This
  ticket's commit is the one commit that adds the script, as step 1d's freeze requires (below).

## The user's decisions (2026-12-10, about 13:20 GMT-3)

Asked four of the draft's eight open decisions, the user chose the recommended option each time:

1. **"Run (Recomendado)".** The unit is one run (a variant and a seed, five folds). This departs from the plan, whose
   unit is a variant (Departures, a).
2. **"Refutado, 5% no conjunto (Recomendado)".** The outcome words are "refuted" and "not refuted", never "passed". A
   target is refuted when any of its levels has a covered count at or below its binomial threshold: the largest k
   with P(Bin(n, 0.9) ≤ k) ≤ 0.05 / (the number of levels of that target), n being the level's runs. Beside each call
   the read prints the nominal power and, per level, a one-sided 95% Clopper–Pearson lower bound of the coverage.
   This replaces the plan's "at least 85% at every level" (Departures, b).
3. **"Meia-largura <=1% do K (Recomendado)".** A width criterion, required for Step 2's "estimated H" column, defined
   below ("The width criterion"). It is printed per level as met or not met, with its two numbers, at the read only.
4. **"Duas chamadas (Recomendado)".** Two targets, two calls: H from K at 20, 40, 60 and 80nan, and H from KC at 40,
   60 and 80nan. H from KC not refuted on its own frees 40nan and above only (Departures, d).

Binding here from earlier decisions (ticket [106](106-h-sentinels.md), step 1d, E219): Step 2's "estimated H" column
for a target needs E219 not to refute it, this study not to refute it ("0a passing" in ticket 106 means not refuted
here), and this study's width criterion at the level. E219's cells train by default and are measured H for Step 2
whatever the calls of either study.

## The lead's closures of the other open decisions

None of these owes anything to a score; no y, coverage or width of the pool had been computed when they were made.

- **`biodeg` stays `TEST_ONLY`** (the draft's decision 3). It is a confirmation table (ADR 0026, the table roles;
  the user on 2026-11-30: nothing is developed on `biodeg`), so it never trains the estimator. Its runs are held out
  and counted like any table's.
- **The three-seed line beside is deleted** (decision 6): the plan says the read prints nothing else, and one line
  fewer leaves nothing to fork on. `three_seed_means` and its print are gone. The names step 1d imports are intact.
- **Off-MCAR runs stay out** (decision 7): an estimate on the MAR, MNAR or redrawn files would be another study.
- **If both targets are not refuted at 40nan and above, Step 2's column uses H from K** (decision 8): one estimator
  for every level. H from KC serves only where this study refutes H from K and E219 refutes neither target ("Step 2's
  column, per level", below).
- **The width criterion's reference mean leaves `biodeg` out**, like the half-width it is compared with: both rest on
  the training tables' runs (66, 36, 69, 51 for K; 36, 69, 51 for KC). The column is never printed on `biodeg`
  (ADR 0026), and the user's label says only "1% do K"; which runs the mean is over is the lead's closure.

The draft's decisions 1, 2, 4 and 5 are the user's decisions 1, 4, 2 and 3 above.

## Order against the other reads

- **E216** ([103](103-new-tables-h.md)) was read at 11:39 GMT-3 on 2026-12-10, before this ticket: H on E201's seeds
  against the bar and the tuned bar, on the twelve new OpenML tables. E201's runs hold no K, so no y of any pool run
  (or of any run at all) was printed.
- **E215** ([102](102-wide-huber-h.md), Huber on `gas-drift` read at H), **E217** ([104](104-biodeg-h.md), `biodeg`
  on H) and **E218** ([105](105-encoder-off-mcar-h.md), the bigger encoder off MCAR on H) print H − K and H − KC on
  their runs. None of their runs is in this pool (their tags are not in `EXPERIMENTS`, and E218's files are off
  MCAR), but E215's and E217's runs are E219's sentinels. All three reads wait until both pre-registrations, this
  ticket's and ticket 106's, are pushed (the user's decision 3 of step 1d). E215's and E217's also wait until ticket
  106's freeze line is pushed, right after this ticket's commit; E218's does not (ticket 106, "Order against the
  other reads").
- **The freeze.** Ticket 106's read refuses unless a line of 106, committed at HEAD, names this ticket's commit and
  the blob of `scripts/experiments/h_estimator_report.py` in it; that commit must be the one that added the script,
  and `scripts/experiments/report_common.py`, `src/training/config.py` and `src/training/types.py` must equal that
  commit's. So the script is final with this commit: a later fix cannot reach E219's read.
- This study's read may run once the freeze line is pushed. It does not wait for E219 (the lead's ordering: it
  prints only the pool's runs, none of which is a sentinel, and E219's read uses this commit's script whatever runs
  first).

## What this study is and is not (disclosures)

- **It is a test of an estimator, not a result about the model.** It prints how often a 90% band around the
  predicted H holds the measured H, and how wide the band Step 2 would use is. It states nothing about H against any
  baseline. An estimate that later comes out of this estimator is a labelled column with its band, never an input to
  `report_common.verdict`, and no verdict is restated from it (the plan, "An estimate is never a result").
- **The pool.** The store holds 909 finished source parents whose fold table carries both K and H (a survey of
  every finished imputation parent's column names, 2026-12-09). They sit under 22 `experiment` tags: the plan's 19,
  whose headline is K with H beside (`--score_checkpoints`), and three whose headline is H with K beside
  (`selection-2026-10-03`, `selection-replication-2026-10-04`, `deployable-calibration-2026-10-18`). The filters
  below keep 252 of them, all trained on gorgona8.
- **Numbers of this contrast already printed in committed files.** H − K is the negative of the K − H these
  studies read, on runs that are in the pool or equal to a pooled run fold by fold:
  - E34 ([imputation-token-shape/04](../imputation-token-shape/04-checkpoint-and-calibration.md); seeds
    101/202/303): a per-variant table of H, K, KC, K − H and the two epochs for the 21 development variants. K better
    on 3 (`credit-g_80nan` −0.020, `kr-vs-kp_80nan` −0.029, `spambase_80nan` −0.010), H better on none. By level
    K − H −0.003, −0.001, −0.010, −0.020. KC − H: KC better on 9.
  - E35 ([imputation-token-shape/05](../imputation-token-shape/05-checkpoint-replication.md); seeds 42/7/13): the
    same table. K better on 6 (`kr-vs-kp_80nan` −0.034, `spambase_40nan` −0.004, `spambase_60nan` −0.003,
    `spambase_80nan` −0.010, `biodeg_60nan` −0.008, `kc2_60nan` −0.045). By level −0.007, −0.005, −0.012, −0.017.
  - E43 ([03](03-deployable-checkpoint.md); seeds 111/222/333): a table of K, H, M, KC and K − H for 9 variants at
    60 and 80nan; K better on 3 of 9.
  - E44 ([04](04-confirmation.md); seeds 707/808/909): K − H better on 5 of 15, worse on none.
  - E51 ([08](08-default-refresh.md); seeds 1001/2002/3003): K − H better 2, no difference 6, equivalent 1, worse 0.
  - E45 and E46 ([05](05-mnar-smoke.md), [06](06-mnar-family.md)): K − H does not grow under value-dependent
    missingness (ADR 0024's wording); their MCAR controls at 20nan are pooled runs.
  - `docs/EXPERIMENTATION_LOG.md`, entries E34 and E35: the means over the 21 variants (E34: H 0.7519, K 0.7446,
    KC 0.7412; E35: H 0.7542, K 0.7446, KC 0.7422), the 80nan gains (K −0.020, KC −0.026) and "the mean difference
    is negative on 19 variants". Its index rows E34 to E79 and E108 to E121, among them E40 (KC − K by level
    −0.0009, −0.0037, −0.0059), E44 ("H nearly matches K") and E47 (a calibration read with H, "at most 0.4% of
    H").
  - Not audited one by one: the tickets of the other pooled tags (`deployable-calibration`, `large-encoder`,
    `mcar-draws`, `remask-ensemble`, `remask-development`, `adr36-thesis-g8`, `adr37-thesis-pre`), which may print
    H beside K for their variants.
  - So the scale of the width criterion's reference means is partly known from these lines (E34's and E35's means
    of K and KC). No half-width and no reference mean of the pool has been computed.
  - The spread of y is partly known too. The per-variant K − H above is near zero on most variants and reaches
    −0.029 to −0.045 on a few at 60 and 80nan (`kc2_60nan`, `kr-vs-kp_80nan`). Against 1% of a mean K near 0.75
    (about 0.0075), that foreshadows a wider band at 60 and 80nan, and the expectation below says so.
- **What was seen while designing.** The committed lines above, as grep and sed printed them; the tickets'
  per-variant tables were not opened. The by-level means shaped two choices: one intercept per level and one band per
  level. From the store and the fold files: counts, tags, parameters, column names, and equalities computed by script
  and printed as counts (the two epoch columns, and H and K, between runs of one variant and seed). **Not seen:** any
  value of H, K, KC or of a difference between them outside the lines cited; any coefficient, residual, band width,
  reference mean of the pool or coverage. `--checks` runs the read's whole path with every y set to 0 and every
  reference mean to 1 and discards it. The earlier agents' files `hk.pkl`, `pairs.pkl` and `inv.pkl` in the scratch
  directory were not opened. The user's four decisions and the lead's closures were taken on the draft's counts and
  rule probabilities only.
- **Default decoder only, by parameters and not by arm names.** A run is kept when every resolved training
  parameter it logs equals what a plain run of its variant resolves today (`config.load_hyperparameters` on today's
  `datasets/hiperparams`), `DECODE_CHECKPOINT` and `DECODE_CALIBRATION` apart: those two choose what is scored, not
  what is trained. A key a run does not log did not exist when it trained and counts as the code's default of today.
  Of 570 runs on an original MCAR file, 198 are dropped, counted by key in `--checks` (the old batch, epochs and rates
  on `pendigits` and `letter` before ADR 0036, the smaller encoder before ADR 0037, frozen or scaled encoders,
  `[NULL]` gaps, no pre-training, stale promoted files). So `selection-2026-10-03`'s `pendigits_20nan` is out and
  `large-encoder-2026-10-21`'s arm `ALL` is in where it equals today's default.
- **MCAR only, original files** (the lead's closure of decision 7). A variant is kept when its name is
  `<table>_<level>nan`. The MAR and MNAR files and the redrawn MCAR files (339 runs; 189 of them on today's default)
  are out. They would add runs at 20 and 60nan only and none at 40 or 80nan. The estimator says nothing off MCAR.
- **One run per variant and seed.** The 372 default runs fall on 252 variant and seed keys. The kept one is a run
  carrying every target of its level before one that does not, then the latest. On the same machine and torch
  version the duplicates are the same trajectory: of 120 consecutive pairs, 112 are such pairs, and `--checks` finds
  both epochs and both H and K equal on five folds in 112 of 112. The 8 pairs that differ are
  `adr36-thesis-2026-11-01`'s medusa1 runs against their gorgona8 reruns; the gorgona8 ones are kept.
- **The two kinds of pair are the same trajectory here.** Kind (a) is a K-headline run with H logged beside; kind
  (b) is an H-headline run with K logged beside. They can differ only where `DECODE_PATIENCE` is above 0, because
  early stopping counts from the run's own criterion (`src/training/decoding.py`, `kept_epoch`). Every pooled run
  has `DECODE_PATIENCE` 0 (asserted on the parameter, on the tag and on the absence of `decode/epochs_trained`), so
  both kinds train every decode epoch. The store also shows it: 72 pairs of one kind (a) and one kind (b) run of the
  same variant, seed, machine and torch version, with both epoch columns and both H and K equal on five folds in 72
  of 72. The kinds are therefore pooled, with their counts per level printed. **Scope: patience 0.** In the store
  today 3,884 finished imputation parents carry `decode_patience` 0 and 75 carry 50, all from 2026-09-30 and
  2026-10-01 and none in the pool.
- **Where each readout sits, asserted on every run** (372 runs before the one-per-seed step):

  | `decode_checkpoint` | `decode_calibration` | H | K | KC |
  |---|---|---|---|---|
  | `loss` | `none` | headline | `induced_checkpoint/*` | `induced_checkpoint_calibrated/*` |
  | `induced` | `none` | `loss_checkpoint/*` | headline | `calibrated/*` |
  | `induced` | `gaps` | `loss_checkpoint/*` | `uncalibrated/*` | headline |

  The table is written out in the script and each key is checked against `report_common.readout_key`. No `loss` run
  in the pool is calibrated. H, K and KC of a run are scored on the same cells: their `n_num_cells` and `n_cat_cells`
  are equal fold by fold. KC is read from 40nan up only.
- **Table roles (ADR 0026).** Nine tables. Development: `kr-vs-kp`, `spambase`, `credit-g`, `vehicle`, `kc2`,
  `pendigits`, `letter`, `electricity`. Confirmation: `biodeg` (whole, since 2026-11-30; its 20 and 60nan levels
  were development variants before). The pool holds no run of `nomao`, `gas-drift`, the twelve new OpenML tables or
  the MIMIC tables. Of the development tables' variants, 13 are E44's (levels 40 to 80nan of `pendigits`, `letter`,
  `electricity`; 40 and 80nan of `vehicle`, `kc2`), which ADR 0026 leaves as new draws and levels of development
  tables.
- **`biodeg` is counted and never trains** (the lead's closure of decision 3). It is held out and its runs are
  counted like any table's, but no fit and no band uses a `biodeg` run, whichever table is held out (`TEST_ONLY` in
  the script). With it, the training sides would hold up to 75, 39, 81 and 57 runs by level; without it they hold 66,
  36, 69 and 51 (H from K).
- **Every threshold is nominal.** Runs of one table share rows, columns and the mask's law, and every run of a level
  is judged by bands fitted on overlapping training sides. Both make the covered count overdispersed, so the true
  chance of refuting an exact 90% band is above the stated size. **How lenient the rule is with concentrated
  misses** (computed by script from `thresholds` and the by-table counts of `--checks`): a level is refuted from 15,
  10, 16 and 12 misses at 20, 40, 60 and 80nan for H from K, and from 9, 15 and 12 at 40, 60 and 80nan for H from
  KC. The largest table holds 9, 9, 12 and 12 runs at those levels (at 40nan `kr-vs-kp` alone; at 80nan `kr-vs-kp`,
  `spambase` and `credit-g`). So one table missed whole refutes at 80nan (both targets: 57 − 12 = 45, at the threshold) and
  at 40nan for H from KC (39 − 9 = 30), and does not refute at 20 and 60nan, nor at 40nan for H from K. The selftest
  pins the same leniency on synthetic tables: five tables of 9 runs a level, one missed whole, 36 of 45, not refuted
  (threshold 35); two missed whole, refuted.
- **How far above the stated size the true one can be.** An extreme illustration, not an estimate: say each table
  at a level is covered or missed whole, missed with probability 0.10 (a band exact at the table, not the run), and
  the levels are independent. Computed by script from the by-table counts of `--checks` and the thresholds, the chance
  of refuting is, for H from K, 0.22, 0.085, 0.12 and 0.28 at 20, 40, 60 and 80nan, 0.55 at any level; for H from
  KC, 0.20, 0.21 and 0.28 at 40, 60 and 80nan, 0.54 at any level. With a table missed with probability 0.20, any
  level gives 0.91 and 0.88. So the true false-refutation rate of an exact band lies somewhere between the nominal
  0.026 (0.036) and about 0.55, depending on how much runs of one table move together. E219's call is table-aware
  (ticket 106); this one, by the user's decision 1, counts runs. A "refuted" here is to be read with that in mind.
- **What "not refuted" can hide.** A level one above its threshold is not refuted: 61 of 75 (81.3%), 30 of 39
  (76.9%), 66 of 81 (81.5%) and 46 of 57 (80.7%) for H from K, whose one-sided 95% Clopper–Pearson lower bounds are
  0.724, 0.632, 0.729 and 0.701; for H from KC 31 of 39, 67 of 81 and 46 of 57 (0.660, 0.743, 0.701). That is why
  the word is not "passed", and why Step 2 also needs the width criterion. All covered gives bounds of 0.961, 0.926,
  0.964 and 0.949 at 20, 40, 60 and 80nan. The printed power takes every level at the same true coverage. If one
  level alone is at 80% and the others at 90%, the target is refuted with probability 0.555, 0.258, 0.575 and 0.482
  (H from K, that level at 20, 40, 60 or 80nan) and 0.390, 0.681 and 0.488 (H from KC at 40, 60 or 80nan): one weak
  level goes unrefuted 32% to 74% of the time, depending on the level.
- **Not verified:**
  - that a parameter the old runs do not log (`EMBEDDING_LOOKUP`, `MIN_STEPS_PER_EPOCH`, `DECODE_SW_WEIGHT`,
    `DECODE_HUBER_DELTA`, `TRAIN_ROWS`) kept the old behaviour as its default, flag by flag. It is the project's
    rule for new flags;
  - that H − K behaves the same under torch 2.11.0 as under 2.5.1: 231 of the 252 pooled runs trained on 2.5.1,
    and every study the estimate would serve trained on 2.11.0;
  - that the `calibrated/*` family of the October runs is today's ADR 0027 calibration;
  - anything about medusa1: no pooled run trained there;
  - that nine tables, three of them large, stand for the tables the estimate would serve. Step 1d (E219, ticket
    106) tests that with new cells.
- **`report_common.verdict` is not used.** No contrast between two arms or two readouts is read here, so there is
  no fold-pair interval and no seed agreement to state; the outputs are counts of runs inside a band and, per level,
  a half-width against a share of a mean.
- **Never pooled into a claim.** The pool crosses seed sets and studies on the user's decision 4 of the plan, for
  the fit only. The read prints no mean of y, no difference and no tally of K against H. The reference mean it prints
  is the width criterion's scale, not a result.
- **Expectation, the lead's guesses written before the read (percent; restated for this rule from the draft's, which
  was written for the plan's rule: "passes about 35" for each target):** H from K not refuted about 60, H from KC not refuted about
  60, both refuted about 30. The width criterion met at 20 and 40nan about 50, at 60 and 80nan about 25. I expect
  the band to hold on the small tables and to miss on a held-out large table at 60 or 80nan, which this rule
  tolerates (three runs a level), and the band at 60 and 80nan to be wider than 1% of K.

## Design and rule (fixed before the read)

- **Unit: one run** (a variant and a seed, five folds), the user's decision 1. The reasons, all from counts: at the
  three-seed unit 40nan has 13 units, so a band there would rest on 9 to 12 residuals and its rank ceil(0.9 (n + 1))
  is the largest residual on every training side, under this script's floor of 19; and the plan's step 1d tests the
  estimator on single cells, which are runs.
- **Targets** (the user's decision 4). Per run, y = the mean over its five folds of H − K on induced
  `impute_score`, at 20, 40, 60 and 80nan ("H from K"); and the same for H − KC at 40, 60 and 80nan ("H from KC").
  Two estimators, two calls.
- **Covariates.** The missing level, as one intercept per level. x = the mean over the five folds of
  |`decode/loss_checkpoint_epoch` − `decode/induced_checkpoint_epoch`|, divided by the run's `EPOCHS_DECODE` (450,
  or 600 on the ADR 0036 variants).
- **Estimator.** Ordinary least squares of y on the level intercepts and x: five coefficients for H from K, four for
  H from KC. No interaction, no table term, no transformation.
- **Band.** For a set of training tables, each training table is predicted by the fit on the other training tables.
  Per level, the half-width is the ceil(0.9 (n + 1))-th smallest absolute residual of those predictions, n being the
  training runs at that level. The band of a run is its prediction, from the fit on all the training tables, plus and
  minus its level's half-width. This fit and band together are the procedure a later step would deploy
  (`procedure` in the script, which E219's read applies).
- **Test.** Each of the nine tables in turn is held out of the whole procedure: the fit and the band are made from the
  other tables, less `biodeg`, and applied to the held-out table's runs. Nothing of a table reaches its own prediction
  or its own band (the selftest poisons a table and asserts both unchanged). A run is covered when its measured y lies
  inside its band, which is the same as the measured H lying inside K (or KC) plus the band.
- **Counts** (`--checks`): 252 runs. By level, runs / variants / three-seed sets: 20nan 75 / 9 / 25, 40nan
  39 / 9 / 13, 60nan 81 / 9 / 27, 80nan 57 / 9 / 19. Kind (a) and kind (b): 63 and 12, 30 and 9, 48 and 33, 39 and
  18. KC is on all 177 runs from 40nan up. A band rests on 27 to 69 residuals; the script refuses under 19.
- **Rule (the user's decision 2).** For each target and level, the covered count is pooled over the held-out
  tables. With L the target's number of levels and n a level's runs, the level's threshold is the largest k with
  P(Bin(n, 0.9) ≤ k) ≤ 0.05 / L (none when no k qualifies; that level then cannot refute). The script computes them
  from its own counts (`thresholds`), and `--checks` printed:

  | target | level | runs | refuted at ≤ | nominal size at the level |
  |---|---|---|---|---|
  | H from K | 20nan | 75 | 60 | 0.0068 |
  | H from K | 40nan | 39 | 29 | 0.0042 |
  | H from K | 60nan | 81 | 65 | 0.0060 |
  | H from K | 80nan | 57 | 45 | 0.0097 |
  | H from KC | 40nan | 39 | 30 | 0.0131 |
  | H from KC | 60nan | 81 | 66 | 0.0138 |
  | H from KC | 80nan | 57 | 45 | 0.0097 |

  - **H from K is refuted** when any of its four levels is at or below its threshold; otherwise **not refuted**.
    Nominal family-wise size 0.0265; nominal power, P(refuted) at true coverage 80% / 70% / 50%: 0.921 / 1.000 /
    1.000.
  - **H from KC is refuted** likewise over its three levels. Nominal size 0.0362; power 0.893 / 1.000 / 1.000.
  - Nominal means runs taken as independent and every level at the same true coverage.
  - Beside each level the read prints a one-sided 95% Clopper–Pearson lower bound of its coverage (none calls).
- **The width criterion (the user's decision 3).** For target T (K for H from K, KC for H from KC) and level l:
  - w_l is the half-width Step 2 would use: `procedure` fitted on the pool's T runs of every training table (the
    pool less `biodeg`), so the ceil(0.9 (n + 1))-th smallest absolute residual of each training table predicted
    without itself, n being the training runs at l (66, 36, 69, 51 for K; 36, 69, 51 for KC). It is the read's band
    procedure, fitted once on all training tables instead of once per held-out table.
  - r_l is the mean over the pool's T runs of the training tables at l (`biodeg` left out, as for w_l: 66, 36, 69,
    51 for K; 36, 69, 51 for KC) of the run's five-fold mean of T's readout on induced `impute_score`. For H from K that is K, for H from
    KC it is KC.
  - **Met** when w_l ≤ 0.01 · r_l; an unbounded w_l is never met. The 1% is the margin the studies pass to
    `report_common.verdict` as its `sesoi` (`SESOI = 0.01` times the reference arm's mean).
  - Printed at the read only, per level: met or not met, w_l and 0.01 · r_l. It calls nothing about the target; it
    decides which levels a not-refuted target may serve.
- **Step 2's column, per level** (the lead's closure of decision 8, with E219's calls):
  - **If E219 refutes either target**, ticket 106 applies as written: "That target gives no estimated column
    anywhere. Step 2 is planned by priority alone, unless the user decides otherwise." This ticket adds no fallback
    to it; the user decides.
  - Otherwise (E219 refutes neither), **from K** when this study does not refute H from K and H from K's width is met
    at that level;
  - otherwise, at 40nan and above, **from KC** when this study refutes H from K, does not refute H from KC, and H
    from KC's width is met at that level (the user's decision 4, "Duas chamadas");
  - otherwise **none**.
  - So a level where H from K is not refuted but fails its width gets no column: H from KC does not fill it ("KC
    only where K is refuted").
  - This study's read prints its own side last (`column` in the script, from its two calls and width flags only,
    E219's calls taken as not refuting). The rule above combines it with E219's calls; it needs nothing that the
    two reads do not print.
- **The pool is frozen.** The script holds the sha256 of the 252 run ids (`c7fa38a045488bc0`) and refuses any other
  pool, so a change of a promoted file or of a tag between this ticket and the read stops it. The same sha is
  asserted by E219's read. So no promoted file of the nine tables (`datasets/hiperparams`) may change, and no
  pooled tag may be added or moved, until both reads have run.
- **Read once.** `h_estimator_report.py` with no argument: the checks, then all the read's lines, built before the
  first is printed: per target, one line per level (covered of runs, percent, threshold, Clopper–Pearson bound), the
  call with its size and power, the width line; last, Step 2's column per level.

## What each call means, written now

Each case below is the rule "Step 2's column, per level" above, with E219 refuting neither target; if E219 refutes
either, ticket 106's sentence holds and the user decides.

- **H from K not refuted:** on development tables, a K-only level may carry an "estimated H" column (K plus the
  prediction, with its band, labelled as an estimate) at each level where H from K's width criterion is met. From
  40nan up the column is built from K (which a calibrated run logs as `uncalibrated`), not from KC, so one estimator
  serves every level, whatever H from KC's call.
- **H from K refuted and H from KC not refuted:** the column exists from 40nan up only, built from KC, at each level
  where H from KC's width is met. At 20nan there is no estimate.
- **Both refuted:** no estimated column; Step 2 is planned by priority alone (the plan).
- **A target not refuted whose width fails at a level:** no column at that level, and no fallback to the other
  target.
- **Whatever the calls:** E219's 52 cells train by default and are measured H for Step 2 (ticket 106). No estimate is
  made on `nomao`, `biodeg` or the twelve new tables (the plan's decision 3). No measured study of the plan is
  cancelled by "not refuted". "Not refuted" is never "passed": a level covering about 77% to 83% of its runs is not
  refuted (above, "What 'not refuted' can hide").

## Departures from the plan

The plan's step 0a: "per variant … the read prints the coverage of a 90% prediction interval per level, nothing else.
Pass: coverage of at least 85% at every level. Fail: the sentinel idea is dropped".

- (a) **Unit: one run, not a variant** (the user's decision 1). Reasons in "Design and rule".
- (b) **The rule: refuted / not refuted at binomial thresholds** (the user's decision 2), not "at least 85% at every
  level". At these counts the plan's rule fails an exact 90% band on independent runs with probability 0.369 (H from
  K) and 0.323 (H from KC), so its "fail" would say little. The new rule's nominal size is 0.0265 and 0.0362. Both
  figures are nominal: with runs of one table moving together, both rules fail an exact band more often ("How far
  above the stated size the true one can be").
- (c) **The read prints more than coverage** (the user's decisions 2 and 3): the thresholds, size and power,
  Clopper–Pearson bounds, and per level the half-width and 1% of the reference mean. The draft printed no width.
- (d) **Two targets, two calls** (the user's decision 4), where the plan names one test; H from KC not refuted alone
  frees 40nan and above, where the plan drops the sentinel idea on a fail.
- (e) **A width criterion for Step 2's column** (the user's decision 3), which the plan does not have.
- (f) **Restrictions of the pool the plan leaves open:** `biodeg` never trains (closure of decision 3); MCAR only, on
  today's default and patience 0 (closure of decision 7).

## The checks before the read (no score)

`h_estimator_report.py --checks`, run before this ticket, passed; `--runs` lists each of the 252 runs with its id, run
name, tags and the columns of its H, K and KC. It asserts, with run ids only in any failure message:

- every candidate is a `FINISHED`, active, non-mirror parent of the imputation task under one of the 22 tags;
- the pool's sha256;
- on each default run: `decode_checkpoint` and `decode_calibration` tags equal to the parameters where logged,
  `DECODE_PATIENCE` 0, five folds, both epoch columns present, H, K and KC in the columns of the table above and
  equal to `report_common.readout_key`'s, the same cell counts for the three, x between 0 and 1;
- every band of the read resting on at least 19 residuals;
- every pooled run's y and reference mean finite (asserted, never shown);
- the read's whole path on the real runs with every y set to 0 and every reference mean to 1, the lines discarded:
  both targets complete, every half-width finite and every level counted, the width criterion and the column
  computed, so the read cannot stop half printed;
- and it prints the counts above, the duplicates' equalities, each level's threshold and size, each target's size
  and power, and the plan's rule's chance of failing an exact band.

`--selftest`, on synthetic data with a known answer: the band's rank; the thresholds at the draft's counts (H from K
60, 29, 65, 45; H from KC 30, 66, 45), each the largest k under its alpha, a level too small to refute, the sizes
(0.0265, 0.0362), the power (0.921 and 0.893 at 80%) and the plan's rule's 0.37 and 0.32; the calls on fabricated
coverage (all levels one above the threshold, one level at it, all covered, one level at it for H from KC); the
Clopper–Pearson bounds (0.94, 0.92, 0.79 and 0.72 when all of 48, 36, 13 and 9 are covered, as ticket 106 prints
them, and the bound's defining equation); exact recovery of the coefficients; coverage between 87% and 93% at every
level under noise that grows fivefold with the level, not refuted; the width criterion (exact data have no width;
noise of known spread against 1% of a mean readout of 2.0 is met at 20 and 40nan and not at 60 and 80nan; a
half-width at the limit is met, above it or unbounded is not); the column rule in five cases; the read's lines end to
end on synthetic runs; the read's wiring (a `biodeg` table of poisoned y is counted in every level's line but sits
on no training side, neither the held-out bands' nor Step 2's; each target's width line is against its own
readout's mean over every pooled run at the level, `biodeg`'s included); the band's residuals taken with each table
left out, on a known answer (ten one-run tables, y = 0 to 9, half-width 5, not 4.5); no leak from a held-out table; one table of five missed whole not refuted, two refuted; a
test-only table; the three kinds of run with their reference means; and the one-run-per-seed rule.

## Cost

No GPU, no training, no store write. `--checks` took 9 to 34 s of wall time and 10 to 12 s of CPU (it now runs the
read's path once on constants, which E219's read inherits through `pool()`); `--selftest` 7 to 17 s. The read adds the same arithmetic on the real y: under one minute of CPU.

## Notes

- **2026-12-10 13:50 GMT-3, before this ticket's commit (no score).** On gorgona8 at 87c7a73 plus this commit's
  files. `h_estimator_report.py --checks` exited 0, "checks passed", pool sha256 `c7fa38a045488bc0`, and printed,
  among the counts above:
  - "candidates: 909 finished source parents under 22 experiment tags; on an original MCAR file 570; of those on
    today's default for the variant 372; one per variant and seed 252 (pool sha256 c7fa38a045488bc0)";
  - per level of H from K: "refuted at <= 60 of 75 (nominal size at this level 0.0068; all covered gives a
    Clopper-Pearson lower bound 0.961)", "<= 29 of 39 (… 0.0042; … 0.926)", "<= 65 of 81 (… 0.0060; … 0.964)",
    "<= 45 of 57 (… 0.0097; … 0.949)";
  - "the rule, exact 90% band, independent runs (nominal): refuted with probability 0.0265; P(refuted) at true
    coverage 80% / 70% / 50%: 0.921 / 1.000 / 1.000; the plan's rule (at least 85% at every level) would fail it
    with probability 0.369";
  - per level of H from KC: "<= 30 of 39 (… 0.0131; … 0.926)", "<= 66 of 81 (… 0.0138; … 0.964)", "<= 45 of 57
    (… 0.0097; … 0.949)"; "refuted with probability 0.0362; … 0.893 / 1.000 / 1.000; … 0.323";
  - "training sides hold no run of ('biodeg',) (ADR 0026); with it they would hold up to {20: 75, 40: 39, 60: 81,
    80: 57} runs by level, without it {20: 66, 40: 36, 60: 69, 80: 51}";
  - "y and the reference readout's mean finite on every pooled unit, and the read's path run on constants in their
    place: asserted".
- `--runs` exited 0 with 252 lines (run ids, names, tags and column names).
- `--selftest` passed: "selftest passed: the band's rank; the rule's thresholds (K 60/29/65/45 of 75/39/81/57, KC
  30/66/45 of 39/81/57), sizes, power and the plan's rule it replaces; the calls on fabricated coverage;
  Clopper-Pearson bounds; exact recovery; coverage near 90% under level-dependent noise; the width criterion's known
  answers; the column rule; the read's lines end to end; no leak from the held-out table; a test-only table; the
  readouts' columns and reference means; one run per variant and seed".
- Strict mypy on `h_estimator_report.py` and `h_sentinel_report.py`: "Success: no issues found in 2 source files".
  `h_sentinel_report.py --selftest` (E219's, with a scratch empty `QUEUE_STATE`) passed, ending "0a's script never
  imported". Imported by `importlib` as E219's read does, the script holds `pool(show, each=False) -> dict[str,
  list[Unit]]`, `TARGETS` (K 20/40/60/80, KC 40/60/80), `TEST_ONLY` `('biodeg',)`, `procedure(train, levels) ->
  (coefficients, {level: half-width})`, `design`, `measure(source, frame) -> dict[str, Unit]`, `off_default(source)`
  and `Source(run, uuid, start, tags, params)` with their earlier signatures and behaviour; `Unit` gained one last,
  defaulted field, `ref` (the target's readout mean, read by the width criterion only).
  `scripts/experiments/report_common.py`, `src/training/config.py` and `src/training/types.py` do not differ from
  87c7a73. `tests/unit/test_typing_gate.py` and `tests/unit/test_experimentation_log_index.py`: "3 passed". The
  script's blob as checked: `480deddedd3ed99d3e97471c694a5a4299ab78a5` (superseded by the next note).
- **2026-12-10 14:15 GMT-3, after two reviews, before this ticket's commit (no score).** The selftest gained the
  read's wiring and the band's leave-table-out residuals (above, "`--selftest`"); a review's 14 mutants of the
  script (a test-only table on a training side, the width against the wrong readout or the wrong band, residuals in
  sample, a wrong threshold, among others) all fail it now; the review found 7 of them passing the earlier
  selftest. The last line of the read and `column`'s docstring now say they are this study's side only. Nothing else
  in the script changed: the final file with those four edits reverted hashes to the earlier blob. Ticket 106
  was restored in the working tree to b03d99f's text plus its 13:32 note (87c7a73 had cut it to that note alone);
  every run below is on that tree, at 87c7a73 plus this commit's files.
  - `--selftest`: exit 0, "selftest passed: the band's rank; the rule's thresholds (K 60/29/65/45 of 75/39/81/57, KC
    30/66/45 of 39/81/57), sizes, power and the plan's rule it replaces; the calls on fabricated coverage;
    Clopper-Pearson bounds; exact recovery; coverage near 90% under level-dependent noise; the width criterion's
    known answers; the column rule; the read's lines end to end; the read's wiring (biodeg counted, on no training
    side, each target's width against its own readout's mean); the band's leave-table-out residuals; no leak from the
    held-out table; a test-only table; the readouts' columns and reference means; one run per variant and seed".
  - `--checks`: exit 0, stderr empty, 42 lines identical to the earlier run's output, ending "checks passed"; pool
    sha256 `c7fa38a045488bc0`.
  - `--runs`: exit 0, stderr empty, 252 lines identical to the earlier run's output.
  - Strict mypy on `h_estimator_report.py` and `h_sentinel_report.py`: "Success: no issues found in 2 source files".
  - `h_sentinel_report.py --selftest` (scratch empty `QUEUE_STATE`): exit 0, ending "0a's script never imported".
  - `tests/unit/test_typing_gate.py` and `tests/unit/test_experimentation_log_index.py`: "3 passed in 4.47s".
  - `report_common.py`, `config.py` and `types.py` equal HEAD's (`git diff --quiet`); no commit in any ref adds
    `h_estimator_report.py` yet.
  - The script's blob as checked (`git hash-object`): `638be5dba01763ab8402780ae6f0466058f664c0` (superseded by the
    next note). Ticket 106's
    freeze line takes it from `git rev-parse <commit>:scripts/experiments/h_estimator_report.py` after the commit.
- **2026-12-10 14:24 GMT-3, the lead's last edits before this ticket's commit (no score).** Two changes after the
  advisor's review, neither on a score. (1) The width criterion's reference mean r_l now leaves `biodeg` out, like
  the half-width w_l (closures, above): one line of `report_lines` and its selftest assertion. (2) Step 2's column:
  where E219 refutes a target, ticket 106's sentence holds and the user decides; the fallback to KC is kept only for
  this study's own refutation of H from K (text only, this ticket, the log entry and the plan). The expectation is
  marked as the lead's guesses. On the final file:
  - `--selftest` exit 0, stderr empty, the same "selftest passed: …" line as the note above. A mutant that puts
    `biodeg` back into r_l (`width(halves, units[target])`) fails it: "AssertionError: ('K', 20)".
  - `--checks` exit 0, stderr empty, 42 lines byte-identical to the earlier run's; `--runs` exit 0, 252 lines
    byte-identical.
  - Strict mypy on both scripts: "Success: no issues found in 2 source files". `h_sentinel_report.py --selftest`
    (scratch empty `QUEUE_STATE`): exit 0, "… 0a's script never imported". E219's eight names import by `importlib`
    with the signatures 106 uses (`pool(show, each=False)`, `procedure(train, levels)`, `design(units, levels)`,
    `measure(source, frame)`, `off_default(source)`, `TARGETS`, `TEST_ONLY`, `Source`).
  - `tests/unit/test_typing_gate.py` and `tests/unit/test_experimentation_log_index.py`: "3 passed".
  - The disclosure figures not computed by the frozen script (table dependence, single-level power) were rerun by the
    lead from the reviewers' scripts, copied with their outputs to
    `/scratch2/diogoneiss/trident-2026-12-10-h-estimator/disclosure/` (`block.py`, sha256 9a2f03dd991deaa4…;
    `recheck.py`, 1fcafd39506c030d…): equal to the figures above.
  - The script's blob as checked (`git hash-object`): `ba56183c945856b3b51ce7037664ca5446fd8d10`.

## Outcome (read once 2026-12-10 14:26 GMT-3; written 2026-12-10 14:28 GMT-3): both targets not refuted, width not met at any level, no estimated column

Read once at 14:26 GMT-3 at d6b9eaa, `h_estimator_report.py` blob `ba56183c945856b3b51ce7037664ca5446fd8d10` (this
ticket's commit 7870ebc; `git diff --stat 7870ebc d6b9eaa` empty on the script, `report_common.py`,
`src/training/config.py` and `src/training/types.py`), after `--checks` at 14:26 (exit 0, stderr empty, 42 lines
byte-identical to the pre-commit run). Read: exit 0, stderr empty, 60 lines,
`/scratch2/diogoneiss/trident-2026-12-10-h-estimator/read.out`, copied unedited below.

**Calls, by the rule fixed above:**

| Target | Levels | Covered of runs (percent) | Call | Width (half-width against 1% of the mean) |
|---|---|---|---|---|
| H from K | 20 / 40 / 60 / 80nan | 69/75 (92.0), 34/39 (87.2), 76/81 (93.8), 50/57 (87.7) | not refuted | not met at any level |
| H from KC | 40 / 60 / 80nan | 34/39 (87.2), 76/81 (93.8), 51/57 (89.5) | not refuted | not met at any level |

- **Step 2's column: none at every level.** The case was written before the read: "A target not refuted whose width
  fails at a level: no column at that level, and no fallback to the other target." So whatever E219 calls, no
  estimated H column follows from 0a; what Step 2 does without estimates is the user's decision.
- **"Not refuted" is weak here.** Every one-sided 95% Clopper–Pearson lower bound is under 0.90 (0.749 to 0.875),
  and 40nan and 80nan sit below 90% observed. The read does not show 90% coverage; it shows no level at or below
  its threshold.
- **The two calls are not two confirmations.** From 40nan up they rest on the same 177 runs, the same H and the same
  x; only the reference readout differs.
- **Beside, no call (counted by script from the printout):** the half-width over its limit is 2.04, 2.91, 2.50 and
  2.54 (H from K, 20 to 80nan) and 2.78, 2.58 and 2.78 (H from KC, 40 to 80nan). At twice the limit (the 2% option
  the user did not choose) the width would also be not met at every level.
- **The expectation (the lead's guesses):** the calls went as guessed (not refuted about 60 each); the width guess
  failed (met at 20 and 40nan about 50, at 60 and 80nan about 25; not met anywhere). Its per-table part (a miss on a
  held-out large table at 60 or 80nan) cannot be checked from the printout and is not computed: per-table coverage
  would be a second read.
- Nothing further was run on the pool. No ADR or default change. The freeze of ticket 106 stays until E219's read
  (E219's half); this ticket's half is released.

<details><summary>Printout (unedited)</summary>

```
candidates: 909 finished source parents under 22 experiment tags; on an original MCAR file 570; of those on today's default for the variant 372; one per variant and seed 252 (pool sha256 c7fa38a045488bc0)
  off today's default, by key (a run can count under several): {'LR_DECODE': 93, 'BATCH': 75, 'LR_PRE': 75, 'EPOCHS_DECODE': 75, 'LAYERS': 57, 'DIM_FEED': 57, 'ENCODER_FINAL_NORM': 57, 'DECODE_FREEZE_EPOCHS': 42, 'DECODE_GAP_TOKEN': 36, 'EPOCHS_PRE': 24, 'WEIGHT_DECAY_DECODE': 18, 'PROB_MASCARA': 12, 'PRETRAIN_OBJECTIVE': 12, 'DROPOUT': 6, 'LAMBDA_NUM': 6, 'DECODE_ENCODER_LR_SCALE': 6}
  keys a default run does not log (runs), taken as the code default of today: {'DECODE_SW_WEIGHT': 372, 'DECODE_HUBER_DELTA': 372, 'TRAIN_ROWS': 372, 'MIN_STEPS_PER_EPOCH': 339, 'EMBEDDING_LOOKUP': 249}
  DECODE_PATIENCE 0, five folds, both epoch columns, H, K and KC in the expected columns on the same cells: asserted on every one of the 372
  y and the reference readout's mean finite on every pooled unit, and the read's path run on constants in their place: asserted
  runs of one variant and seed, consecutive pairs (equalities only):
    same machine and torch, one H-headline, one K-headline: pairs 72
    same machine and torch, one H-headline, one K-headline: both epochs equal on five folds 72
    same machine and torch, one H-headline, one K-headline: H and K equal on five folds 72
    same machine and torch, same headline: pairs 40
    same machine and torch, same headline: both epochs equal on five folds 40
    same machine and torch, same headline: H and K equal on five folds 40
    other machine or torch, same headline: pairs 8
    other machine or torch, same headline: both epochs equal on five folds 0
    other machine or torch, same headline: H and K equal on five folds 0
  pooled runs by experiment | arm | decode_checkpoint | decode_calibration | H | K | KC (from 40nan) | runs | host | torch
    adr36-thesis-g8-2026-11-01 | - | induced | none | loss_checkpoint/impute_score | impute_score | calibrated/impute_score | 12 | gorgona8 | 2.11.0+cu128
    adr37-thesis-pre-2026-11-03 | - | induced | gaps | loss_checkpoint/impute_score | uncalibrated/impute_score | impute_score | 9 | gorgona8 | 2.11.0+cu128
    default-refresh-2026-10-20 | - | induced | none | loss_checkpoint/impute_score | impute_score | calibrated/impute_score | 21 | gorgona8 | 2.5.1+cu121
    deployable-calibration-2026-10-18 | - | loss | none | impute_score | induced_checkpoint/impute_score | induced_checkpoint_calibrated/impute_score | 36 | gorgona8 | 2.5.1+cu121
    deployable-checkpoint-2026-10-17 | - | induced | none | loss_checkpoint/impute_score | impute_score | calibrated/impute_score | 27 | gorgona8 | 2.5.1+cu121
    large-encoder-2026-10-21 | ALL | induced | gaps | loss_checkpoint/impute_score | uncalibrated/impute_score | impute_score | 3 | gorgona8 | 2.5.1+cu121
    mcar-draws-2026-10-22 | - | induced | gaps | loss_checkpoint/impute_score | uncalibrated/impute_score | impute_score | 9 | gorgona8 | 2.5.1+cu121
    mnar-family-2026-10-17 | G | induced | none | loss_checkpoint/impute_score | impute_score | calibrated/impute_score | 9 | gorgona8 | 2.5.1+cu121
    remask-development-2026-10-25 | - | induced | gaps | loss_checkpoint/impute_score | uncalibrated/impute_score | impute_score | 36 | gorgona8 | 2.5.1+cu121
    remask-development-2026-10-25 | - | induced | none | loss_checkpoint/impute_score | impute_score | calibrated/impute_score | 21 | gorgona8 | 2.5.1+cu121
    remask-ensemble-2026-10-24 | - | induced | gaps | loss_checkpoint/impute_score | uncalibrated/impute_score | impute_score | 33 | gorgona8 | 2.5.1+cu121
    selection-replication-2026-10-04 | - | loss | none | impute_score | induced_checkpoint/impute_score | induced_checkpoint_calibrated/impute_score | 36 | gorgona8 | 2.5.1+cu121
  H from K: 252 runs
    20nan: 75 runs, 9 variants, 9 tables; K-headline with H beside 63, H-headline with K beside 12 (before one per variant and seed: 75 and 42); complete three-seed sets 25; residuals behind a band 57 to 66; by table kr-vs-kp 9, spambase 9, credit-g 9, vehicle 9, kc2 9, pendigits 6, letter 6, electricity 9, biodeg 9; refuted at <= 60 of 75 (nominal size at this level 0.0068; all covered gives a Clopper-Pearson lower bound 0.961)
    40nan: 39 runs, 9 variants, 9 tables; K-headline with H beside 30, H-headline with K beside 9 (before one per variant and seed: 45 and 9); complete three-seed sets 13; residuals behind a band 27 to 36; by table kr-vs-kp 9, spambase 6, credit-g 6, vehicle 3, kc2 3, pendigits 3, letter 3, electricity 3, biodeg 3; refuted at <= 29 of 39 (nominal size at this level 0.0042; all covered gives a Clopper-Pearson lower bound 0.926)
    60nan: 81 runs, 9 variants, 9 tables; K-headline with H beside 48, H-headline with K beside 33 (before one per variant and seed: 63 and 54); complete three-seed sets 27; residuals behind a band 57 to 69; by table kr-vs-kp 12, spambase 12, credit-g 12, vehicle 12, kc2 12, pendigits 3, letter 3, electricity 3, biodeg 12; refuted at <= 65 of 81 (nominal size at this level 0.0060; all covered gives a Clopper-Pearson lower bound 0.964)
    80nan: 57 runs, 9 variants, 9 tables; K-headline with H beside 39, H-headline with K beside 18 (before one per variant and seed: 57 and 27); complete three-seed sets 19; residuals behind a band 39 to 51; by table kr-vs-kp 12, spambase 12, credit-g 12, vehicle 3, kc2 3, pendigits 3, letter 3, electricity 3, biodeg 6; refuted at <= 45 of 57 (nominal size at this level 0.0097; all covered gives a Clopper-Pearson lower bound 0.949)
    the rule, exact 90% band, independent runs (nominal): refuted with probability 0.0265; P(refuted) at true coverage 80% / 70% / 50%: 0.921 / 1.000 / 1.000; the plan's rule (at least 85% at every level) would fail it with probability 0.369
  H from KC: 177 runs
    40nan: 39 runs, 9 variants, 9 tables; K-headline with H beside 30, H-headline with K beside 9 (before one per variant and seed: 45 and 9); complete three-seed sets 13; residuals behind a band 27 to 36; by table kr-vs-kp 9, spambase 6, credit-g 6, vehicle 3, kc2 3, pendigits 3, letter 3, electricity 3, biodeg 3; refuted at <= 30 of 39 (nominal size at this level 0.0131; all covered gives a Clopper-Pearson lower bound 0.926)
    60nan: 81 runs, 9 variants, 9 tables; K-headline with H beside 48, H-headline with K beside 33 (before one per variant and seed: 51 and 54); complete three-seed sets 27; residuals behind a band 57 to 69; by table kr-vs-kp 12, spambase 12, credit-g 12, vehicle 12, kc2 12, pendigits 3, letter 3, electricity 3, biodeg 12; refuted at <= 66 of 81 (nominal size at this level 0.0138; all covered gives a Clopper-Pearson lower bound 0.964)
    80nan: 57 runs, 9 variants, 9 tables; K-headline with H beside 39, H-headline with K beside 18 (before one per variant and seed: 57 and 27); complete three-seed sets 19; residuals behind a band 39 to 51; by table kr-vs-kp 12, spambase 12, credit-g 12, vehicle 3, kc2 3, pendigits 3, letter 3, electricity 3, biodeg 6; refuted at <= 45 of 57 (nominal size at this level 0.0097; all covered gives a Clopper-Pearson lower bound 0.949)
    the rule, exact 90% band, independent runs (nominal): refuted with probability 0.0362; P(refuted) at true coverage 80% / 70% / 50%: 0.893 / 1.000 / 1.000; the plan's rule (at least 85% at every level) would fail it with probability 0.323
  training sides hold no run of ('biodeg',) (ADR 0026); with it they would hold up to {20: 75, 40: 39, 60: 81, 80: 57} runs by level, without it {20: 66, 40: 36, 60: 69, 80: 51}
  tables: kr-vs-kp development, spambase development, credit-g development, vehicle development, kc2 development, pendigits development, letter development, electricity development, biodeg confirmation
checks passed

H from K, 90% band, table left out, unit one run -> not refuted
  20nan: 69 of 75 covered (92.0%); refuted at <= 60; one-sided 95% Clopper-Pearson lower bound 0.848
  40nan: 34 of 39 covered (87.2%); refuted at <= 29; one-sided 95% Clopper-Pearson lower bound 0.749
  60nan: 76 of 81 covered (93.8%); refuted at <= 65; one-sided 95% Clopper-Pearson lower bound 0.875
  80nan: 50 of 57 covered (87.7%); refuted at <= 45; one-sided 95% Clopper-Pearson lower bound 0.782
  rule: refuted when any level is at or below its threshold (alpha 0.05 / 4 levels); nominal size 0.026; nominal power, P(refuted) at true coverage 80% / 70% / 50%: 0.921 / 1.000 / 1.000
  width (Step 2's half-width, fitted on every training table, against 1% of the training tables' mean K): 20nan not met, 0.01210 against 0.00594; 40nan not met, 0.02065 against 0.00710; 60nan not met, 0.01973 against 0.00788; 80nan not met, 0.02395 against 0.00942

H from KC, 90% band, table left out, unit one run -> not refuted
  40nan: 34 of 39 covered (87.2%); refuted at <= 30; one-sided 95% Clopper-Pearson lower bound 0.749
  60nan: 76 of 81 covered (93.8%); refuted at <= 66; one-sided 95% Clopper-Pearson lower bound 0.875
  80nan: 51 of 57 covered (89.5%); refuted at <= 45; one-sided 95% Clopper-Pearson lower bound 0.803
  rule: refuted when any level is at or below its threshold (alpha 0.05 / 3 levels); nominal size 0.036; nominal power, P(refuted) at true coverage 80% / 70% / 50%: 0.893 / 1.000 / 1.000
  width (Step 2's half-width, fitted on every training table, against 1% of the training tables' mean KC): 40nan not met, 0.01964 against 0.00707; 60nan not met, 0.02018 against 0.00783; 80nan not met, 0.02595 against 0.00935

Step 2's estimated H column on 0a's side only (E219's calls also decide: ticket 107, 'Step 2's column'): 20nan none; 40nan none; 60nan none; 80nan none
(refuted or not refuted, never passed; an estimate is a labelled column with its band, never a verdict)
```

</details>

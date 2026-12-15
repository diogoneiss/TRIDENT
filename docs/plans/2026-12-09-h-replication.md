# Stating the imputation results on H, the deployable readout (plan, 2026-12-09 13:27 GMT-3)

Status: **accepted 2026-12-09 15:24 GMT-3** (the user: "concordo com tudo, va. deixamos e214 pra depois, registe como
pendencia"; section "The user's decisions" below). First drafted as a proposal at 13:27 GMT-3. The user asked for it on 2026-12-09 ("quero replicar os experimentos
relevantes anteriores em H ... talvez executar menos celulas e estimar com algumas sentinelas a partir do resultado
de K e KC"). Every study below gets its own ticket, log entry and single read; this file only orders them.

## Why

K (ADR 0015) keeps the epoch that scores best on the validation rows' own gaps against the complete table, and KC
(ADR 0027) calibrates on those gaps: both are oracle readouts. H (ADR 0024: lowest validation loss on the fixed
mask, no calibration) is the only deployable one. Since 2026-11-17 no study outside the hybrid line logged H, as
headline or beside: the sliced-Wasserstein line (E183 to E189), the wide tables (E190, E191, E210, E212), the
off-MCAR utility line (E192 to E196) and the new tables on their K seeds (E195, E197 to E200).

## What the inventory found (store and files, read-only, 2026-12-09)

1. **Much of the thesis already has H, unread or half read.**
   - Development table (21 variants, seeds 101/202/303, 42/7/13, 404/505/606): H is the headline of
     `selection-2026-10-03`, `selection-replication-2026-10-04` and `deployable-calibration-2026-10-18` with K
     beside, and beside on `remask-development-2026-10-25` and the ADR 0036/0037 reruns. `thesis_table.py` is
     hard-wired to K; a tally of H against the bar, the tuned bar, the strong tier and TabPFN was never printed.
   - Confirmation set (E44, 45 runs): H, M and KC beside on the same trajectory. H against the bar is read (11
     better, 2 no difference, 1 equivalent, 1 worse); H against TabPFN is read (5/5/5, E57).
   - MNAR and MAR standing (E45, E46, E64, E65, E58): already read on H.
   - New tables: E201 ran H as headline on all 48 variants, on its own seeds (7311/7969/8039, not E197 to E200's).
     H against the untuned bar is printed in ticket 90, beside and without a call. Missing: the tuned bar on
     those seeds (CPU only).
   - Sliced grid: E174 holds H ledgers for the 26 MCAR variants at seeds 101/202/303, the grid of E183 to E186.
   - mimic-wide: E178 ran H on E176's variants and seeds; "H minus TabPFN" was never printed. MIMIC transplant
     variants: E163 is H on E149's variants and seeds.
2. **About 1,000 finished runs hold K and H (most also M and KC) on one trajectory**: the October studies that used
   `--score_checkpoints` or `--score_induced_checkpoint` (19 experiment tags, 2026-10-03 to 2026-11-03). These are
   sentinels already paid for.
3. **Nothing gives H for free on the others.** The loss epoch equals the induced epoch on about 1% of folds; no
   model was saved; a run's cell ledger holds only its headline's fills.
4. **Mechanics.**
   - The recipe for a deployable cell is `--decode_checkpoint loss --decode_calibration none`. Without the second
     flag `auto` resolves to a calibration on gap truth from 30% missing up, an oracle.
   - Adding `--score_induced_checkpoint --score_calibrated` logs K and KC beside. So one run gives H as headline,
     H's fills in the ledger, H-based gaps to every baseline, and K and KC as metrics.
   - Baselines, the tuned bar and TabPFN's fills do not depend on the checkpoint and are reused as files. The
     baseline cache hits for cells first run from 2026-11-17 on, on the same machine; there a rerun pays for
     training only (43% to 67% of a wide-table cell was baselines in E212).
   - Cells first run from 2026-10-28 on (torch 2.11.0) are expected to reproduce on the same machine. Not shown
     across commit 43c1a31 (the Huber flag): the first rerun is gated on its K beside and its per-fold epochs
     equalling the recorded run's before any score is read.
5. **Not verified:** that E174's H runs and E184/E185's K runs of the same seed are one trajectory on all five
   folds (E174's fold files carry no epoch column; a reader matched the per-epoch loss series on one kept fold for
   74 of 78 pairs). medusa1's state directories and cache were not inspected.

## What can and cannot be estimated

- **The default's H from its K or KC can be estimated**, per variant, as K (or KC) plus a gap learned from the
  paid pairs. At 40nan and above the headline was KC, so the gap there includes the loss of the calibration.
- **A contrast between two trainings cannot.** For HU minus K (E212), the sliced loss term (E184, E185) and the
  bigger encoder off MCAR (E119, E121), the H of each arm is a different epoch of a different trajectory; E65
  recorded signs that differ between H and K. These are measured or left on K with the limit stated.
- **A selection-side study has no H analogue.** S against K (E183, E187) and calibration against none (E188) are
  one model at H. What can be stated on H there is the level: the `sw_score` and the downstream F1 of H's fills.
- **An estimate is never a result.** It gets its own column and label with its interval, never enters
  `report_common.verdict`, and no verdict is restated from it. "Loses on K, so loses on H" is an inference from
  E43 and E44 (K never worse than H there), not a bound.

## Steps

### Step 0 (CPU only, no GPU; each a pre-registered single read)

- **0a. The estimator, tested on what is already paid.** Rule fixed before any number: per variant, predicted
  `H − K` (and `H − KC` from 40nan) on induced `impute_score` from the pool, with the table left out; covariates
  the missing level and the per-fold distance between the loss and induced epochs, which every K run already
  stores. The read prints the coverage of a 90% prediction interval per level, nothing else. Pass: coverage of at
  least 85% at every level. Fail: the sentinel idea is dropped and Step 2 is planned by priority alone. Pooling
  pairs across studies is new here and needs the user's go (the pool is one estimator's training set, not a
  claim).
- **0b. The free reads.** One ticket per block, never pooled:
  the development table on H (bar, tuned bar, strong tier, TabPFN; three seed sets separately);
  the confirmation set's missing H contrasts (tuned bar, missForest);
  mimic-wide H minus TabPFN and minus the bar (E178's runs); E149's variants on H (E163's runs);
  `sw_score` at H and F1 of H's fills against gaps left missing on the sliced grid (E174's ledgers).
- **0c. The tuned bar on E201's seeds** (144 files, about 8 to 10 h on six CPU lanes), then E197 to E200's win
  and loss rule applied to E201's H, as its own statement on its own seeds. The tuned bar is itself oracle-tuned
  (ADR 0022); the read says so.

### Step 1 (GPU; what cannot be estimated, plus the sentinels)

| Study | Cells | Where | Wall time | Why it is measured |
|---|---|---|---|---|
| 1a. E212 on H: K and HU, `gas-drift` 20/40/60nan, E212's seeds and machines | 18 | both | about 6 h | a training contrast; gates E214 |
| 1b. E119 and E121 on H: bigger encoder under MAR and MNAR (E218: 72 cells in all, no baseline cache hit) | 48 + E121's | gorgona8 or medusa1 | about 5 h | ADR 0037 decision 3 and ADR 0018 decision 4 rest on K/KC off MCAR, which ADR 0024 decision 2 rules out |
| 1c. `biodeg` confirmation on H (E195's seeds; E199's tuned-bar files reused) | 12 | gorgona8 | about 2 h | cheap, complete, no estimate needed |
| 1d. Sentinels for 0a on tables the pool never saw: `gas-drift` seed 42 at four levels; one cell per new table at a level fixed by a written rule | 4 + 12 | gorgona8, medusa1 | about 6 h + 1 h | tests the estimator out of sample; the read prints coverage only |

- 1a's default arm is also the default on `gas-drift` read on H against the bar and missForest at 20 to 60nan, on
  E212's seeds: a second readout of E212's trainings (same seeds and machines, decode patience 0), not a fresh
  sample; never differenced against E190.
- All cells use the recipe of finding 4, so K and KC come beside in every run.

### Step 2 (GPU; decided after Steps 0 and 1, by a rule written before them)

- **Where the estimator passed** (0a and 1d): the remaining K/KC-only levels get an "estimated H" column, labelled.
  No further cells, except where the user wants a measured number.
- **Where it failed, or where a measured H is wanted for the thesis:** full replication, in this order of reliance:
  `gas-drift` standing and against TabPFN on E190's seeds (12 cells, 9 to 17 h; TabPFN's files reused);
  the new tables on their K seeds (144 cells, about 6 h on both machines, tuned-bar files reused);
  the sliced loss term on H (78 new cells against E174's H, about 7 h; the result was "mixed, stays off");
  the off-MCAR utility superset E196 (72 cells, about 8 h; every recorded effect is thin, no sentence rests on it);
  mimic-wide's capped arms (27 cells).
- **`nomao`:** no sentinel and no triage there, because choosing cells from a read of a confirmation table is
  ruled out by ADR 0026. The H statement on `nomao` comes from E214 (below), whose K arm is the default on H on
  fresh seeds.

### E214 decided (2026-12-10)

Held until then: "Runs after 1a, with H as the headline and primary, K and KC beside, delta 0.036. Open with the user:
20 and 40nan only (about 14 h) or with 60nan (about 21 h; degenerate there, E191)." The user answered at about 21:35
GMT-3 on 2026-12-10: **"E214 Huber no nomao (Recomendado)"**: the default arm (`SQ`) at H and the Huber arm (`HU`),
delta 0.036, 20 and 40nan, fresh seeds 2694 (gorgona8, once E222 ends there), 4817 and 9236 (medusa1), one cell a
card. Ticket [imputation-protocol/101](../tickets/imputation-protocol/101-wide-huber-nomao.md) holds E215's rule
adapted to two variants, a second call for the H statement on `nomao` (the default at H against the bar, ticket
80's rule, pre-registered as a call as ticket 109 does on `gas-drift`), no smoke and no gate, and a cost of about 10 to 18 h a machine, expected to end on 2026-12-11.

## Decisions asked of the user

1. The scope and order above; which of Step 2's optional families are wanted at all.
2. Estimates as a labelled column and as triage on development tables only (never on `nomao` or the new tables).
3. Pooling the paid pairs across studies to fit the estimator (0a).
4. From now on, every imputation study runs H as headline with calibration none and K and KC beside. This is an
   amendment to ADR 0024, whose decision 1 keeps K as the benchmark headline.
5. E214's levels.

## The user's decisions (2026-12-09 15:24 GMT-3)

Asked as five numbered questions plus E214's levels; answered "concordo com tudo, va. deixamos e214 pra depois,
registe como pendencia".

1. **Scope and order: accepted as proposed.** CPU: 0a and 0b. GPU: 1a first, then 1b, 1c, 1d.
2. **Step 2's optional families** (sliced loss term, E196, mimic-wide's capped arms): as my question stated for a
   bare go, they are decided after the estimator's test (0a, 1d). None is scheduled.
3. **Estimates: accepted** as a labelled column, never a verdict, and as triage on development tables only.
4. **Pooling the paid pairs to fit the estimator: accepted.**
5. **ADR 0024 amended**: H headline with calibration none, K and KC beside, for every new imputation study.
6. **E214 (Huber on `nomao`): deferred by the user, a pending item** (TASKS T86). Its levels were not chosen. The
   runner's `nomao` mode is committed dormant (`train` refuses). (Decided 2026-12-10, section "E214 decided".)

Numbering: 1a is **E215** (ticket imputation-protocol/102); E214 and ticket 101 stay reserved for `nomao`.

Found while preparing 1a, for 0a: early stopping counts from the epoch of the run's own criterion
(`decoding.py`, `kept_epoch`). Where `DECODE_PATIENCE` is above 0, the H logged beside a K run is the loss
checkpoint of the K run's trajectory, which can be longer than the one an H run would train. The pool therefore
mixes two kinds of pair; 0a's ticket separates them.

Still open with the user, untouched: the thesis sentences (T47, T48, T51, T57, T75), the smoke runs (E211 seed
999; E212 seeds 9901/9902, which E215's smoke and gate reuse), the `decode_huber_delta` backfill.

## Step 1d decided (2026-12-10)

Asked three questions on the step-1d draft, the user answered at about 10:40 GMT-3 on 2026-12-10:

1. **"48 células".** Every new OpenML table runs at all four levels (20, 40, 60 and 80nan) on one seed per table,
   which replaces "one cell per new table at a level fixed by a written rule". The seed is the one all of whose cells
   in its K study carry host `medusa` (E198's 8126 and E200's 7025, on medusa1); E197's tables never ran on medusa1,
   so ticket 86's first seed, 6237, on gorgona8. `gas-drift` seed 42 at the four levels stays; seed 13 is not added.
   52 new cells: gorgona8 16, medusa1 36.
2. **"Não refutado + largura".** The outcome words are "refuted" and "not refuted", never "passed"; each call prints
   its nominal power and a one-sided 95% lower bound of the coverage. Step 2's "estimated H" column (above, "Where the
   estimator passed") needs 1d not refuted, 0a passing, and 0a's band-width criterion, which 0a's ticket defines.
3. **"Incluir; leituras esperam".** E215's nine `SQ` runs enter 1d's `gas-drift` line. The reads of E215, E217 and
   E218 wait until both 0a's and 1d's pre-registration commits are pushed; E216 may be read before.

Order that follows from decision 3 (not the user's words): 1d's freeze amendment, naming 0a's pre-registration commit
and the blob of `h_estimator_report.py`, is committed and pushed right after 0a's pre-registration push and before
E215's and E217's reads, because those reads print the `SQ` and `biodeg` sentinels' y.

1d is **E219**, ticket [imputation-protocol/106](../tickets/imputation-protocol/106-h-sentinels.md), which states
its rule, its departures from row 1d above, and the cost (about 7 to 12.5 h on gorgona8, 1.5 to 3 h on medusa1).

## Step 0a decided (2026-12-10)

Asked four questions on the step-0a draft, the user answered at about 13:20 GMT-3 on 2026-12-10:

1. **"Run (Recomendado)".** The unit is one run, not a variant as in step 0a above.
2. **"Refutado, 5% no conjunto (Recomendado)".** "Refuted" or "not refuted", never "passed": a target is refuted when
   any of its levels has a covered count at or below the largest k with P(Bin(n, 0.9) ≤ k) ≤ 0.05 / its number of
   levels. This replaces "at least 85% at every level", which at these counts fails an exact 90% band about one time
   in three. Beside each call, its nominal power and a one-sided 95% Clopper–Pearson lower bound per level.
3. **"Meia-largura <=1% do K (Recomendado)".** Step 2's column also needs, per target and level, the half-width
   Step 2 would use to be at most 1% of the training tables' mean K (or KC) at that level (`biodeg` left out of
   both), printed at the read only.
4. **"Duas chamadas (Recomendado)".** Two targets, two calls: H from K at 20 to 80nan, H from KC at 40 to 80nan; H
   from KC not refuted alone frees 40nan and above only.

The other four open decisions were closed without the user, none on a score: `biodeg` never trains the estimator (a
confirmation table, ADR 0026); the three-seed line is deleted (the read prints nothing else); off-MCAR runs stay out;
if both targets are not refuted from 40nan, Step 2 uses H from K everywhere, H from KC only where 0a refutes H from K.
So "Where the estimator passed" in Step 2 reads, per level: if 1d refutes a target, ticket 106 holds (priority alone,
unless the user decides otherwise). Otherwise from K when 0a does not refute H from K and H from K's width is met at
the level; otherwise, at 40nan and above, from KC when 0a refutes H from K, does not refute H from KC, and H from
KC's width is met at the level; otherwise no estimate. A level where H from K is not refuted but fails its width gets
none: H from KC does not fill it.

0a is **E220**, ticket [imputation-protocol/107](../tickets/imputation-protocol/107-h-estimator.md), which states the
rule's numbers, its departures from step 0a above, and the order against E215's, E217's and E218's reads.

## Step 2, item 2 decided (2026-12-10)

E220 gave no estimated column (width not met at any level), so Step 2 needs measured H. Asked which family to measure
first, the user answered at about 16:40 GMT-3 on 2026-12-10: **"Tabelas novas, sementes restantes (Recomendado)".**
The twelve new tables run at all four levels on the two K seeds per table that E219 did not run, on medusa1: 96 new
cells at H, which with E219's 48 (one K seed per table, ticket 106) complete the 144 of "the new tables on their K
seeds" above. 63 of the 96 were recorded on gorgona8, so on medusa1 they are fresh measurements, not second readouts.

This is **E221**, ticket [imputation-protocol/108](../tickets/imputation-protocol/108-new-tables-k-seeds-h.md): E197's
rule per block against the bar and the K studies' tuned-bar files, read after E219's read and reported beside E216's
calls; about 4.5 to 8 h on medusa1 instead of about 6 h on both machines. It runs Step 2's second family before the
first (`gas-drift`), on the user's choice.

## Step 2, item 1 decided (2026-12-10)

Told that medusa1 ran E221's small cells two a card with most of its GPU memory and cores idle, the user answered at
about 18:10 GMT-3 on 2026-12-10: **"Os dois (Recomendado)".** E221 runs four cells a card (ticket 108's amendment),
and `gas-drift` on E190's seeds runs beside it on medusa1, one cell a card: seeds 7 and 13 at the four levels, 8 new
cells at H, which with E219's four seed-42 cells (ticket 106) make the 12 of "`gas-drift` standing and against TabPFN
on E190's seeds" above. Before the commit the lead placed the seeds under ADR 0035 (split by seed, a pair on one
machine): seed 13 on medusa1, whose recorded run is E210's medusa1 run, and seed 7 on gorgona8, where E190 recorded it
and E210 fitted its TabPFN, once E219's chain ends. So all 8 are second readouts and every TabPFN pair sits on one
machine.

This is **E222**, ticket [imputation-protocol/109](../tickets/imputation-protocol/109-gas-drift-standing-h.md): E190's
rule against the bar and E210's against TabPFN v2 (E210's files reused), two calls, read after E219's read; about 3 to
6 h on medusa1 and 5.5 to 8.6 h on gorgona8, at or under the 9 to 17 h above.

## Costs in one place

- CPU only (Step 0): about two days of reads and the 8 to 10 h tuned bar.
- GPU, Step 1: about 20 h of wall time spread over both machines (1a and 1b first).
- GPU, Step 2 if everything were measured: about 45 to 55 h more; with the estimator, the user picks.

## Status (2026-12-11 10:44 GMT-3)

Step 0a done (E220: no estimated column). Step 1 done: 1a E215 supported, 1b E218 holds (four calls), 1c E217 (E195's rule
supported, E199's mixed), 1d E219 not refuted (for the record). Step 0c E216 done. Step 2: item 1 done (E222: against the
bar supported, against TabPFN decoder ahead), item 2 done (E221: E197's tables refuted, E198's supported, E200's mixed).
E214 (Huber on `nomao`) running. The optional families (sliced loss term, E196, mimic-wide) and the thesis sentences
are the user's.

## Step 2, sliced loss term decided (2026-12-11)

Asked which optional family runs next, the user answered at about 13:00 GMT-3 on 2026-12-11: **"Termo sliced em H
(Recomendado)".** The units are E184's 18 and E185's 8 MCAR variants, seeds 101/202/303 (78). The first draft trained
78 `LH` cells on gorgona8 after E214's chain, each a second readout of its E184/E185 `L` run, against E174's recorded
H, in about 9.5 to 12 h. Asked about the machine, the user answered at about 14:20 GMT-3: **"medusa1 agora, os dois
braços"** ("Retrain the H control and the sliced arm on medusa1, 156 cells, four per card. Fresh measurements, no gate
against the recorded runs. Starts now; time similar, maybe less."). So both arms train fresh on medusa1:

- `CTRL`, the default at H;
- `LH`, E184's term (weight 0.8) at H, with K and KC beside in both.

That makes 156 cells, a unit's two cells in one queue, eight queues, four a card, in about 7 to 10 h, possibly longer
(the `CTRL` cells' baseline fits on medusa1 are not in the walls the schedule rests on). That departs from
the "78 new cells against E174's H" above. E174's H stays beside as published, and the gate against the recorded runs
is dropped. The calls are E184's rule on its 18 and E185's on its 8, on LH − CTRL `sw_score`, two calls never merged.
The read prints the default's `sw_score` level at H on this grid from `CTRL` (medusa1). That is not E174's, so step
0b's sliced draft (on E174's ledgers) stays unregistered whole. Three of E184's 18 variants are `biodeg`'s, a
confirmation table since ADR 0026 decision 3 (2026-11-30, after this grid was set). The first call keeps all 18, and a
flag question may cite only a labelled reprint without them.

This is **E223**, ticket [imputation-protocol/110](../tickets/imputation-protocol/110-sliced-loss-h.md).

## E214 read; E196 at H decided (2026-12-11)

E214 (ticket 101, the Huber loss on `nomao` at H) was read once at 16:38 GMT-3: primary refuted (HU worse than SQ by
`mae_num_z` and `impute_score` at 20 and 40nan), second call supported (the default at H better than the bar on 2 of
2). Asked, before the read, what gorgona8's idle card should run next, the user answered at about 16:38 GMT-3: **"E196
em H"** (E196, ticket 74's `kr-vs-kp` MAR draw contrast, not settled on one seed, redone at H). Its design and
pre-registration come before any cell.

Correction (2026-12-11 16:42 GMT-3): "ticket 74's" above should read "T74's (ticket
[imputation-protocol/85](../tickets/imputation-protocol/85-off-mcar-contrast.md))"; E196 was not settled because one
of its three seeds disagreed in sign and the interval was not within ±0.01, not because it ran one seed.

E196 at H is **E224**, ticket [imputation-protocol/111](../tickets/imputation-protocol/111-off-mcar-contrast-h.md): a
second readout of E196's 72 cells at H on gorgona8 (`kr-vs-kp`'s four MAR gap draws and controls at 20 to 60nan, seeds
4409/8243/4673, four cells at a time on card 0), read by E196's rule word for word: about 5.5 to 9 h of GPU and 1 h of
CPU.

## E223 read (2026-12-11)

E223 (ticket [imputation-protocol/110](../tickets/imputation-protocol/110-sliced-loss-h.md), E184's sliced loss term
at H, medusa1) was read once on gorgona8 from 22:38 GMT-3: E184's 18 variants refuted (LH − CTRL `sw_score` better on
1, worse on 1), E185's 8 mixed (better on 4, worse on 3), and without `biodeg` refuted on 15. No block is supported,
so no flag question: the term stays off at H. Written 23:00 GMT-3.

## mimic-wide's capped arms decided (2026-12-11)

Asked what runs overnight, the user answered at about 23:04 GMT-3: **"mimic-wide em H"**: E180's three arms (ticket
[mimic/17](../tickets/mimic/17-wide-table-matched-steps.md)) at H, all 27 cells trained fresh on medusa1. This is
**E225**, ticket [mimic/18](../tickets/mimic/18-wide-table-matched-steps-h.md).

## Step 0b's sliced level and TabPFN on `sw_score` decided (2026-12-12)

Asked how to score TabPFN on the other metrics (the user's request of 2026-12-11 about 23:04 GMT-3), the user answered
at about 00:20 GMT-3: **"E174 com H e 0b (Recomendado)"**. This is **E226**, ticket
[imputation-protocol/112](../tickets/imputation-protocol/112-tabpfn-sliced-h.md): H's and TabPFN v2's `sw_score` on
E174's files against E182's strong tier. It reads step 0b's sliced level only; the downstream part of 0b's sliced
draft (E186's cell at H) is not in it and stays the user's.

## E226 read (2026-12-12)

E226 (ticket 112) was read once from 00:38 GMT-3: step 0b's sliced level, H against E182's strong tier on `sw_score`,
mixed (worse on 9 of 26); H against TabPFN v2 on `sw_score` supported (worse on 5 of 26). Step 0b's sliced level is
read; its downstream part (E186's cell at H) is still pending with the user. Written 00:58 GMT-3.

## E224 read (2026-12-12)

E224 (ticket 111, E196's MAR draw contrast as a second readout at H) was read once at 01:32 GMT-3: confirmed (fragile),
C = −0.0133 with every seed negative and the corrected interval including 0; E196's K/KC read ("not settled") stands
beside. Step 2's off-MCAR family is read. Written 01:34 GMT-3.

## E225 read (2026-12-12)

E225 (ticket [mimic/18](../tickets/mimic/18-wide-table-matched-steps-h.md), E180's three arms on `mimic-wide` at H,
27 cells on medusa1) was read once on gorgona8 at 05:04 GMT-3: **refuted**, both primaries read "rows". The capped
arm is worse than the full one at H (+0.0164 natural, +0.0108 `tmatch`), and the full table's steps make it slightly
worse still (S − C +0.0036, +0.0019), so E180's sentence (the 10,000-row loss is the rows) holds at the deployable
readout. `mcar` reads "rows" too. Step 2's third optional family (mimic-wide's capped arms, 27 cells) is read; step 0b's mimic-wide read on E178's runs
(H minus TabPFN and the bar) is not part of it. No default change.

## Step 0b's downstream part decided (2026-12-12)

Offered "a parte downstream do sliced do passo 0b, que é a célula do E186 em H" (listed by mistake among GPU
options; it is CPU only), the user answered at about 08:44 GMT-3: **"quero fazer isso"**. This is **E227**, ticket
[imputation-protocol/113](../tickets/imputation-protocol/113-sliced-utility-h.md): E186's forest and logistic cell on
E174's H ledgers, call 1 pooled F1(H) − F1(missing), call 2 E186's split by table.

## E227 read (2026-12-12)

E227 (ticket 113) was read once at 10:00 GMT-3: at H the pooled gain of filling for a forest is not shown (−0.0016
[−0.0063, +0.0031], no difference), and E186's split by table holds (12 of 14 repeat, none opposite). Step 0b's
sliced grid is read (E226 and E227); the other 0b blocks stay open.

## GPU work after the plan (2026-12-12)

Asked what the cards run next, the user answered at about 09:59 GMT-3: **"1 na gorgona8, 2 na medusa1
(Recomendado)"**: the occlusion map on H (**E228**, ticket
[imputation-interpretability/07](../tickets/imputation-interpretability/07-occlusion-map-h.md)) on gorgona8, and the
large-table configuration (ADR 0036's P600, ADR 0037's and ADR 0018's bigger encoder) read at H under MCAR on
medusa1 (**E229**, its own ticket).

## The night of 2026-12-14, gorgona8 lost (2026-12-14 04:10 GMT-3)

gorgona8 stopped answering on 2026-12-12 about 12:14 GMT-3 and medusa1 took the lead on 2026-12-13 11:58 (epoch 6).
Asked what to run next, the user answered at about 00:45 GMT-3: **"ok, faça o 1 a 4. dou o ok para mover o e228 pra
ca"**. E228 was retrained whole on medusa1 (supported on both blocks); E230 (E203 at H: leads in all three
mechanisms), E231 (ADR 0018 at 20nan MCAR at H: holds) and E232 (step 0b's confirmation block, missForest half: 10 /
3 / 2) were pre-registered and read. Still open: step 0b's development table (needs E41's, E42's and E55's files on
gorgona8 and T72's `biodeg` decision), the confirmation block's tuned-bar half (E42's files), the MIMIC 0b blocks,
E229's gorgona8 half and its read.


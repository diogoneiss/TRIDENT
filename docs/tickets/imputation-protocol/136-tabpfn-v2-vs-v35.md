# 136: TabPFN v2 against v3.5 as an imputer, and B2 against v3.5

- **Status:** done on 2026-12-24 GMT-3: **v3.5 ahead of v2, and B2 behind v3.5, on both sets of tables.** Registered as E270 the same day, stages 1 to 3, with the user's go ("concordo!"), before any item on seeds 7001 to 7003 ran. Stage 4 was registered on 2026-12-25 and read the same day (last section): the same two orderings on the four large OpenML tables, and B2 closer on MIMIC.
- **Why:** the article compares B2 with TabPFN v2 only, and v3.5 is the version the package now installs. A reviewer will ask. The user asked for the comparison on 2026-12-24.

## What is known, exploration only

Seed 11, 60nan, five folds, `impute_score` on the variant's gaps, lower is better. No confirmation table.

| table | v3.5 | v2 | B2 |
|---|---|---|---|
| `kc2` | 0.463 | 0.576 | 0.583 |
| `credit-g` | 0.933 | 0.950 | 0.997 |
| `kr-vs-kp` | 0.814 | 0.833 | 0.857 |

## Design

- **What changes between the arms:** the checkpoint and the preprocessing its version brings. The column-wise wrapper, folds, gaps, seeds and scoring are the same, and both run 8 estimators. Each version runs at its own inference settings: preprocessing, softmax temperature (0.9 for v2, 1.0 for v3.5), and v3.5 drops numerical targets beyond 12 standard deviations.
- **v2's caps:** 10,000 context rows and 10 classes a column; v3.5 runs without them. No training fold of the tables below reaches 10,000 rows. The class cap binds on two of them, `good-customer` and `online-shoppers`, which are read apart too.
- **v2 is not rerun:** its CSVs and fills exist on every variant. An item counts only if its mean/mode scores equal v2's (rel 1e-6).

| stage | variants | items | what it answers |
|---|---|---|---|
| 0. Pilot, seed 11, on medusa1 | `splice`, `taiwan-bankruptcy`, `gesture-phase` at 60nan; `wall-robot-navigation`, `churn`, `mfeat-zernike`, `texture`, `splice` at 20nan, stage 1's heaviest (a column's context is its observed rows); then `letter_60nan` and `mimic-wide_natural`, which only stage 4 needs | 10 | does it run, and in how much memory; no score is read |
| 1. Block 1, MCAR 20 to 80nan | 12 tables | 144 | the primary |
| 2. X37's tables | 8 tables, 44 variants | 132 | does it hold on tables B2 was not chosen on |
| 3. MAR 20 and 60nan, self-masking and censoring 60nan | 12 and 8 tables | 120 | the mechanisms |
| 4. Optional: `letter`, `pendigits`, `mimic-wide` | with and without the 10,000-row cap | to size after the pilot | what the longer context adds |

Seeds 7001 to 7003 from stage 1 on.

**Time:** on the same busy card v3.5 took 32 to 118 s a table and v2 about the same. v2's own lots took ~17 GPU-hours for stages 1 to 3, so ~4h30 on four cards if v3.5 keeps v2's pace on the wide tables. The pilot runs beside another user's jobs, so it certifies memory, not time.

**Code:** `feat/tabpfn-v35` at `ce40408`. Every column shares one loaded model (a copy each filled a 32 GB card at 21 columns), with predictions identical to separate copies. The forward pass is split at 98,304 cells, not the package's 1,572,864, so an item takes 2 to 4 GB and not 10. Split against unsplit, seed 11: no difference in 69,048 categorical predictions (`kr-vs-kp`); 28 of 6,573 numerical ones differ, by at most 2e-4 of the column's standard deviation, with a split eight times finer still (`kc2`), and the scores agree to six decimals.

## Rules, fixed at registration

- **Primary, stage 1, `impute_score`:** P1, v3.5 against v2; P2, B2 against v3.5. Two-sided Wilcoxon over the 12 tables, each the mean gap over its 4 rates, Holm over the two, p < 0.05. No call unless all 12 tables and at least 44 of the 48 variants are read.
- **Stage 2:** the same two on the 32 MCAR variants, Holm over the two, all 8 tables and at least 30 variants. The article states an ordering as general only when both stages call it the same way. X37's scores of B2 and v2 were read on 2026-12-24 (E262); v3.5's are new.
- **Stages 2 and 3, by mechanism:** Nadeau–Bengio tallies at 1/4 and E236's tally rule per level; no general claim.
- **Beside, no call:** MAE, macro-F1, `dist_score`, and `sw_score` with E269's shuffled control; stage 2 with and without the two tables over v2's ten classes.
- **One read a stage,** when each of its items is whole or FAILED: `scripts/explore/e270_read.py read <stage>`, which prints no score before that. It refuses while an item is FAILED unless the command names it, which says the failure was explained here. A variant with a mean/mode mismatch (rel 1e-6), a fill of either version that does not align, scores equal to v2's (the version was not set) or a missing seed leaves the read and is listed.
- **Where:** stage 1 on medusa1 after E266's ReMasker, beside other users' jobs, each item under a memory cap of 8 GB; stages 2 and 3 on the cluster. An item found on both machines counts from medusa1. An item that ran out of memory under a cap says nothing of v3.5 and runs again with more; any other FAILED is explained before it is repeated.
- **Not here:** E268's classifiers, and seconds (the machines are shared). The extended timing gained v3.5 on 2026-12-25 GMT-3 (`tabpfn35` in `scripts/explore/timing_extended.py`). It restarts whole on one cluster node held alone, output `timing-extended-slurm/`: medusa1 lost a card after 59 of its items, and these are not mixed in, because one machine must time every method.

## What each outcome changes in the article

- **v3.5 ahead of v2 and of B2:** v3.5 becomes the upper reference, and B2's claim rests on what the data still show: no pretrained weights, no licence limit, its cost, and the lead over the classics.
- **v3.5 level with v2:** v2 stays in the tables and v3.5 is one line.
- Either way v2 stays, since every mechanism study has it.

## Expected

v3.5 ahead of v2 on most tables, by a few percent, and B2 behind v3.5 under MCAR.

## Amendment, 2026-12-24 20:50 GMT-3, before any item on seeds 7001 to 7003 ran

An independent review of the reader and the queue changed the following: the reader aligns v3.5's fills too, a variant missing a seed no longer counts, FAILED items must be named to read past them, the inference settings that come with each version are listed, and the heaviest stage 1 variants joined the pilot. The first pilot items also showed that v3.5 needs over 6 GB on tables of 3,000 rows unless its forward pass is split sooner, so the code moved from `c9a66c9` to `ce40408` for every item, on both machines.

## Outcome, 2026-12-24 GMT-3 (stages 2 and 3 read at 23:22, stage 1 at 23:39)

396 of 396 items, none FAILED, no variant left out. The cluster's reference item equals medusa1's in all 69,048 predictions. Reports: `docs/reports/e270-tabpfn-v35-stage1-block1.md`, `-stage2-new-tables.md`, `-stage3-mechanisms.md`.

`impute_score`, MCAR; better / none / worse is for the first arm, per variant.

| | tables | median gap | variants | Holm p |
|---|---|---|---|---|
| P1, v3.5 against v2, Block 1 | 12 | -6.6% | 35 / 13 / 0 | 0.00098 |
| P1, v3.5 against v2, new tables | 8 | -3.3% | 26 / 6 / 0 | 0.016 |
| P2, B2 against v3.5, Block 1 | 12 | +8.4% | 0 / 4 / 44 | 0.00098 |
| P2, B2 against v3.5, new tables | 8 | +4.6% | 0 / 8 / 24 | 0.016 |

- **Both orderings are general by the rule fixed here:** the two stages call them the same way.
- **Mechanisms, Block 1's tables, B2 against v3.5:** behind under MAR 20nan (0 / 3 / 9, +16.2%), MAR 60nan (0 / 3 / 9, +9.7%) and self-masking (0 / 1 / 7); mixed under censoring (2 / 5 / 1), where all three stay near mean/mode on most tables. v3.5 is ahead of v2 on the first three and behind it under censoring (0 / 6 / 2), by at most 4.2% (`texture`).
- **Distribution scores, no call:** under MCAR no difference is detected between B2 and v3.5 on `sw_score` (Block 1 +1.5%, p 0.38; new tables +2.8%, p 0.38) or `dist_score` (p 0.27 and 0.46). At 80nan on Block 1 B2 is ahead on `sw_score` (6 / 5 / 1, p 0.021 uncorrected). Under MAR 20nan B2 is behind on both.
- **B2 against v2, no call:** on Block 1 B2 is 2.5% behind (3 / 20 / 25); on the new tables level (6 / 22 / 4).
- **Expected and seen:** the direction, yes. The size on Block 1 is larger than "a few percent": over 20% on `texture` at every rate, on `mfeat-zernike` up to 60nan and on `steel-plates-fault` up to 40nan.
- **For the article:** v3.5 becomes the upper reference and v2 stays, since every mechanism study has it. B2's claim rests on no pretrained weights, no licence limit, the lead over the classics, and level distribution scores under MCAR.

## Stage 4, registered 2026-12-25 GMT-3 before any of its items ran on seeds 7001 to 7003

The user's go: "pode! estou buscando trabalho pra toda a madrugada". The pilot ran `letter_60nan` and `mimic-wide_natural` on seed 11; no score of them was read.

- **Question:** do the two orderings hold on the large and the clinical tables? It is the rest of E236's grid, so v3.5 gets a value in every cell of the article's panel where v2 has one.
- **Items (90):** Block 2, `pendigits`, `letter`, `vehicle`, `biodeg` at MCAR 20 to 80nan (48); Block 3, the same four at `marf` and `probit` 60nan (24); Block 4, the three MIMIC cohorts, natural gaps and their donors at `tmatch_20nan` (18). Seeds 7001 to 7003. The settings are stages 1 to 3's (`ce40408`, 8 GB cap), on medusa1's cards beside other users' jobs.
  Wider than the plan's three tables: the same rule costs little more on the rest of the grid.
- **Disclosure:** B2's and v2's scores on this grid were read in E236 to E238. Only v3.5's are new. These tables were met by earlier decisions about B2.
- **Rule:** four tables or fewer cannot carry a Wilcoxon call. `impute_score`, Nadeau–Bengio at 1/4 per variant and E236's tally rule per level group (MCAR 16 variants, MAR 4, self-masking 4, natural 3, `tmatch` 3), for v3.5 against v2 and B2 against v3.5. No general claim; the ones of stages 1 and 2 stand whatever comes out here.
  Beside, no call: MAE, macro-F1, `dist_score`, `sw_score`. `*_natural` is read on the masked population, as in E236. v2 is its plain arm, not PM.
- **Context length:** v2's cap of 10,000 rows binds on `letter_20nan`, some columns of `letter_marf_60nan`, `mimic-wide_natural` and `mimic-wide-donor_tmatch_20nan`, so there v3.5 against v2 mixes the version with the context.
  A second arm runs v3.5 with v2's cap on those four variants (12 items), descriptive: uncapped against capped v3.5 is what the longer context adds, capped v3.5 against v2 is the version alone.
- **Read once** with `e270_read.py read 4`, when the 90 and the 12 are whole or FAILED. The reader gains the stage while the items run, before any score is read. An early check compares only the mean/mode columns with B2's run.
- **Expected:** v3.5 ahead of v2 and of B2 on the four OpenML tables; on MIMIC smaller gaps, and little from the longer context.

### Amendment, 2026-12-25 01:10 GMT-3, before any score of stage 4 was read

- **medusa1 lost card 0 at 00:57** ("Unable to determine the device handle for GPU0"), and CUDA no longer opens on card 1 either. Four items had ended (`letter_60nan`, `pendigits_60nan`, `vehicle_60nan`, `biodeg_60nan`, seed 7001) and count.
  The four then running (`mimic-wide_natural`, `mimic-sofa_natural`, `mimic-cardio_natural`, `mimic-sofa-donor_tmatch_20nan`, seed 7001) died in CUDA within 11 seconds of each other: the machine's failure, not the items'. They run again.
- **The other 86 items and the 12 capped ones go to the cluster,** at the same settings. The capped arm's code (`TABPFN_CONTEXT_ROWS=10000`) keeps v2's context row for row and leaves the uncapped path as it was. Outputs: `e270-tabpfn35-slurm/` and `e270-tabpfn35-cap10k/`.
- **Disclosure:** while finding the failure's cause, the agent printed the pilot's CSV for `mimic-wide_natural`, seed 11 (five rows without their header). No other version's score was beside it, and the rules above were already committed (`6a3f9bc`).

### Outcome of stage 4, read once on 2026-12-25 02:32 GMT-3

90 of 90 items and 12 of 12 capped ones, none FAILED, no variant left out. Report: `docs/reports/e270-tabpfn-v35-stage4-large-and-clinical.md`, reader at `6fd3ccd`.

`impute_score`, better / none / worse for the first arm, E236's tally rule:

| group | v3.5 against v2 | B2 against v3.5 | median gap, B2 |
|---|---|---|---|
| MCAR, 4 tables | 16 / 0 / 0, supported | 0 / 0 / 16, refuted | +20.7% |
| MAR 60nan | 4 / 0 / 0, supported | 0 / 0 / 4, refuted | +22.9% |
| self-masking 60nan | 4 / 0 / 0, supported | 0 / 0 / 4, refuted | +8.3% |
| MIMIC, natural gaps | 3 / 0 / 0, supported | 1 / 1 / 1, mixed | +1.4% |
| MIMIC, `tmatch` 20nan | 2 / 1 / 0, supported | 0 / 1 / 2, refuted | +3.1% |

- **The gap to B2 is widest here:** +48.9% on `pendigits_20nan` and +47.9% on `letter_20nan`, shrinking to +6.1% and +3.0% at 80nan.
- **`sw_score`, no call:** on these four tables B2 is behind v3.5 under MCAR too (2 / 4 / 10, +13.4%), unlike Block 1 and the new tables. So "level with v3.5 on distribution under MCAR" holds for those two sets, not for every table.
- **MIMIC, no call:** on natural gaps B2 leads v3.5 on `sw_score` (3 / 0 / 0, -3.4%), and on `mimic-wide_natural` on `impute_score` as well (-1.2%). The shuffled truth is ahead of all three imputers on `sw_score` there (0.399 against 0.58 to 0.60), so that lead says little about the rows.
- **Context length:** the longer context gives v3.5 at most 1.4% of `impute_score` (`letter_20nan`); with v2's cap it still leads v2 by 5.4 to 32.1%. The gain is the version's. On `letter_marf_60nan` the cap changes no scored cell (all predictions equal), so that variant measures nothing.
- **Expected and seen:** the orderings on the OpenML tables, the smaller gaps on MIMIC, and little from the context. Not expected: `mimic-wide_natural`.

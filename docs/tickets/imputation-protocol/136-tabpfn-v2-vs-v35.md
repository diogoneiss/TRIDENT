# 136: TabPFN v2 against v3.5 as an imputer, and B2 against v3.5

- **Status:** registered as E270 on 2026-12-24 GMT-3, stages 1 to 3, with the user's go ("concordo!"), before any item on seeds 7001 to 7003 ran. Stage 4 is not registered.
- **Why:** the article compares B2 with TabPFN v2 only, and v3.5 is the version the package now installs. A reviewer will ask. The user asked for the comparison on 2026-12-24.

## What is known, exploration only

Seed 11, 60nan, five folds, `impute_score` on the variant's gaps, lower is better. No confirmation table.

| table | v3.5 | v2 | B2 |
|---|---|---|---|
| `kc2` | 0.463 | 0.576 | 0.583 |
| `credit-g` | 0.933 | 0.950 | 0.997 |
| `kr-vs-kp` | 0.814 | 0.833 | 0.857 |

## Design

- **What changes between the arms:** the checkpoint and the preprocessing its version brings. The column-wise wrapper, folds, gaps, seeds and scoring are the same, and both run 8 estimators by default (v3.5 may raise it on wide tables).
- **v2's caps:** 10,000 context rows and 10 classes a column; v3.5 runs without them. No training fold of the tables below reaches 10,000 rows. The class cap binds on two of them, `good-customer` and `online-shoppers`, which are read apart too.
- **v2 is not rerun:** its CSVs and fills exist on every variant. An item counts only if its mean/mode scores equal v2's (rel 1e-6).

| stage | variants | items | what it answers |
|---|---|---|---|
| 0. Pilot, seed 11, on medusa1 | `splice`, `taiwan-bankruptcy`, `gesture-phase` at 60nan; then `letter_60nan` and `mimic-wide_natural`, which only stage 4 needs | 5 | does it run, and in how much memory; no score is read |
| 1. Block 1, MCAR 20 to 80nan | 12 tables | 144 | the primary |
| 2. X37's tables | 8 tables, 44 variants | 132 | does it hold on tables B2 was not chosen on |
| 3. MAR 20 and 60nan, self-masking and censoring 60nan | 12 and 8 tables | 120 | the mechanisms |
| 4. Optional: `letter`, `pendigits`, `mimic-wide` | with and without the 10,000-row cap | to size after the pilot | what the longer context adds |

Seeds 7001 to 7003 from stage 1 on.

**Time:** on the same busy card v3.5 took 32 to 118 s a table and v2 about the same. v2's own lots took ~17 GPU-hours for stages 1 to 3, so ~4h30 on four cards if v3.5 keeps v2's pace on the wide tables. The pilot runs beside another user's jobs, so it certifies memory, not time.

**Code:** `feat/tabpfn-v35` at `c9a66c9`: every column shares one loaded model (a copy each filled a 32 GB card at 21 columns), with predictions identical to separate copies.

## Rules, fixed at registration

- **Primary, stage 1, `impute_score`:** P1, v3.5 against v2; P2, B2 against v3.5. Two-sided Wilcoxon over the 12 tables, each the mean gap over its 4 rates, Holm over the two, p < 0.05. No call unless all 12 tables and at least 44 of the 48 variants are read.
- **Stage 2:** the same two on the 32 MCAR variants, Holm over the two, all 8 tables and at least 30 variants. The article states an ordering as general only when both stages call it the same way. X37's scores of B2 and v2 were read on 2026-12-24 (E262); v3.5's are new.
- **Stages 2 and 3, by mechanism:** Nadeau–Bengio tallies at 1/4 and E236's tally rule per level; no general claim.
- **Beside, no call:** MAE, macro-F1, `dist_score`, and `sw_score` with E269's shuffled control; stage 2 with and without the two tables over v2's ten classes.
- **One read a stage,** when each of its items is whole or FAILED: `scripts/explore/e270_read.py read <stage>`, which prints no score before that. A variant with a mean/mode mismatch (rel 1e-6) or a fill that does not align leaves the read and is listed.
- **Where:** stage 1 on medusa1 after E266's ReMasker, beside other users' jobs, each item under a memory cap; stages 2 and 3 on the cluster. An item found on both machines counts from medusa1. An item that ran out of memory under a cap says nothing of v3.5 and runs again with more; any other FAILED is explained before it is repeated.
- **Not here:** E268's classifiers, and seconds (the machines are shared). The extended timing may gain v3.5 later.

## What each outcome changes in the article

- **v3.5 ahead of v2 and of B2:** v3.5 becomes the upper reference, and B2's claim rests on what the data still show: no pretrained weights, no licence limit, its cost, and the lead over the classics.
- **v3.5 level with v2:** v2 stays in the tables and v3.5 is one line.
- Either way v2 stays, since every mechanism study has it.

## Expected

v3.5 ahead of v2 on most tables, by a few percent, and B2 behind v3.5 under MCAR.

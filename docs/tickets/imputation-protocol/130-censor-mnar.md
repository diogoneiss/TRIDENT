# 130: Censor-MNAR on the large tables (E261, `t100`): a second self-censoring family for H1d

- **Status:** pre-registered, not read; amended before any cell ran (`gas-drift` left out, below). **Opened:** 2026-12-23. The design is the user's message of that morning; a line marked
  *pinned* fills something the message left open and was the agent's choice, made before any cell ran.
- **Question:** when the lowest or highest values of a column go missing with certainty, does B2 still beat the classics and TabPFN v2,
  and does it pull its fills toward the observed side less than they do?
- **Model:** `configs/b2.json`, readout H, `FOLD_PREPROCESSING fold`, the same configuration on every table.

## Mechanism (`datasets/generate_censor.py`, data seed 8060)

- **Source:** the text of "Censoring-MNAR" in the MissBench paper (arXiv 2510.02625, read in v3 and v4), appendix **A.2.4** there, not
  A.3.3. A column loses the values strictly below Q(q) or strictly above Q(1 − q), q = 0.25. Its code was not read.
- **Seed:** 8060 is new among the data seeds (checked by grep against 42 + level, 1060, 2060, 3070, 4060 to 4063, 4848 and 5858).
- **Sides:** half of a table's columns left, half right (floor(d/2) left), from a draw keyed only by (seed, table, column). The paper
  flips a coin per column.
- **Variants,** 23 files; counts, sides, ties, shifts, excluded columns and hashes in `datasets/censor_manifest.json`, which holds no
  cell value:

| set | variants | MCAR partner |
|---|---|---|
| primary, 10 | `{letter, pendigits, gas-drift, texture, wall-robot-navigation}_censor_{40,60}nan`: the partner's count in every column | the existing `_{40,60}nan` |
| MIMIC, 1 | `mimic-wide-donor_censor_20nan`: the partner's count in each of the 23 measured columns | `_mcar_20nan` (E247) |
| paper's rule, 6 | `<table>_censorq25_25nan`, the six tables | new `_censorq25ctl_25nan`: uniform gaps at the realised counts |

- **Left complete:** in MIMIC, `age`, `gender` and `admission_type`; under the paper's rule, `input15` and `input16` of `pendigits`
  and `V9` of `wall-robot-navigation`, whose strict cut hides no cell. `mimic-wide-donor` has no vasopressor column. No column's
  observed part became constant.
- **Realised rates:** ties make the paper's rule hide 19.5% of `letter`, 21.4% of `pendigits` and 23.9% of `wall-robot-navigation`
  instead of 25%.
- **Rows without any observed feature:** 3 in `letter_censor_60nan`, none elsewhere. They are scored like every other row, in every arm.
- **Ties,** *pinned:* a column's tie share is the share of its hidden cells equal to the most extreme observed value, where a draw and
  not the mechanism chose which cell to hide. Over 0.5: `xegvy` and `yegvx` in `letter_censor_60nan`, `spo2` in
  `mimic-wide-donor_censor_20nan`.

## Arms (model seeds 7001, 7002, 7003; five folds)

- **Declared deviation from [ADR 0026](../../adr/0026-the-confirmation-protocol-and-its-splits.md):** these seeds and tables were read
  before (E236, E237, E240, E247). They are kept so that every Censor cell pairs with its MCAR partner's; the gaps are new. `gas-drift`
  is a development table there.

| arm | runs | items |
|---|---|---|
| B2, `config=b2 stage=confirm` | 23 new variants | 69 |
| TabPFN v2, fills exported | 23 new variants | 69 |
| nine classics, fills exported (`classics_run.py`) | 23 new, and `gas-drift_{40,60}nan` and `mimic-wide-donor_mcar_20nan`, which had no fills | 78 |
| MIWAE and not-MIWAE, CPU (`notmiwae_run.py`, `NOTMIWAE_MIWAE=1`) | 23 new and the 11 MCAR partners | 102 |

- **MIWAE pair,** *pinned:* ticket 25's settings; both are read as the decoder's means under their own weights with 10,000 draws
  (`miwae`, `notmiwae_mean`). not-MIWAE's `w_j` is recorded per column: positive says large values go missing.
- **LOD reference, never an opponent:** each gap gets the column's lowest (left) or highest (right) observed value in the training fold.
  It is told the side, which no method is.
- **ReMasker is out:** its fills cannot leave the training range.

## Measures

- **Aligned bias:** per fold, fill − truth, averaged within a column, divided by the column's standard deviation in the complete
  table over the fold's training rows (E244's unit), times +1 (left) or −1 (right), averaged over the censored columns. Positive: the
  fills were pulled toward the observed side. The variant's own scaler unit stands beside.
- **Beyond the cut,** *pinned:* the share of fills past the column's most extreme observed value in the whole variant, on the cut side.
- **Intervals:** Nadeau–Bengio 95% at 1/4 carries every call; 2/7 and the older t rule stand beside.

## Rules, fixed before the first cell

- **P1, sign (low severity), B2 over the 17 Censor variants.** Supported if the mean aligned bias is above 0 in all; refuted if in any
  its interval at 1 − 0.05/17 lies below 0; mixed otherwise. Printed with and without the columns of tie share over 0.5, and for every
  other method without a call.
- **P2, `impute_score` over the 10 primary variants, one call against `bar` and one against TabPFN v2.** *Pinned:* Holm runs within a
  variant over the two opponents, on the two-sided p-values of the Nadeau–Bengio statistic at 1/4 (14 degrees of freedom); better or
  worse is an adjusted p under 0.05. With five tables a Wilcoxon test over tables cannot reach 0.05. Supported if better on at least 5
  and worse on at most 1; refuted if worse on more than it is better; mixed otherwise.
  - Co-primary, beside: the same table for `sw_score` and `dist_score`. *Pinned:* `bar` is chosen per run on the score being read.
  - The mechanism's effect, (B2 − rival) on Censor minus the same on MCAR, paired by fold.
  - The six `q = 0.25` variants and the MIMIC variant are tabulated apart, outside the call.
- **P3, does modelling the mechanism shrink the bias it adds?** (not-MIWAE − MIWAE) on the mean over columns of |bias|, Censor minus
  MCAR, below 0 is better. Only variants where both methods score under 1.0 on both sides. *Pinned:* the call is P2's tally over the
  primary variants that pass, and there is none if fewer than 4 do. Beside: the share of censored columns whose `w_j` has the right sign.
- **P4, descriptive:** B2, the nine classics, TabPFN v2, MIWAE and not-MIWAE ranked by the size of the aligned bias's shift, Censor
  minus MCAR.
- **P5, descriptive:** on `letter` and `pendigits` at 60nan, the shift on the right-censored columns against the same columns' shift
  under `probit_60nan`.
- **P6, descriptive:** B2 against the LOD reference.

## Gates before the read

- Every item done, none failed; five finite folds each.
- Mean/mode of every offline file equal to the B2 run's (rel 1e-6), and each exported fill rescoring to its record (E238's gate).
- The two sides of a pair have the same training and test rows and the same divisor.
- The reader is committed with its selftest, and is run once.

## Amendment 2026-12-23, before any cell ran: `gas-drift` is left out, and the GPU runs go to the cluster

- **`gas-drift` waits,** by the user's word ("ignore a gas drift por enquanto"). Its six variants stay generated and are not run. The
  study reads five tables: 19 new variants, 14 of them Censor (8 primary, 1 MIMIC count-matched, 5 by the paper's rule) and 5
  uniform controls, with 9 MCAR partners. If `gas-drift` runs later it is read apart and changes no call made here.
- **Rules, same form over fewer variants:** P1 over 14 Censor variants, Bonferroni at 1 − 0.05/14. P2 over 8 primary variants:
  supported if better on at least 4 and worse on at most 1; refuted if worse on more than it is better; mixed otherwise. P3's tally over
  the primary variants that pass, none if fewer than 4 do.
- **Items:** B2 57, TabPFN v2 57, classics 60 (the 19 new variants and `mimic-wide-donor_mcar_20nan`), MIWAE pair 84 (19 new and 9
  partners).
- **Where:** B2 and TabPFN v2 on the cluster (`e261-b2`, `e261-tabpfn`), at the commit it already holds (`8641f77`: the code these runs use is
  unchanged since), because both cards of medusa1 are taken; its gate passed in E247. Classics and the MIWAE pair on medusa1's CPU.

- **Added 2026-12-23, 10:25 GMT-3, before any cell ran:** if a card of medusa1 frees up first, B2 cells from the tail of the cluster's
  lists (the 24 `q = 0.25` cells of the four OpenML tables, then six of MIMIC's) run there too, into `e261-b2-medusa1`, unless the
  cluster has already started them. The read takes a cell from `e261-b2` and uses `e261-b2-medusa1` only for those absent there, so a cell
  run twice is chosen without looking at its score.
- **Pinned 2026-12-23, 11:50 GMT-3, before any score was opened** (the first TabPFN v2 items had finished on the cluster). *P3's call* uses at least
  half of the primary variants that pass (P2's rule, as 5 of 10 became 4 of 8), at most 1 worse; the reading with a fixed 4 is printed
  beside. *Absent* above means never finished on the cluster: not started, or started and cancelled; a cell that FAILED there is not
  replaced. *Manifest note:* `magnesium`, `rbc` and `ptt` of `mimic-wide-donor_censorq25_25nan` hold averages that differ in the last digit, so a few
  hidden cells (55, 17 and 7) equal the cut up to rounding while `boundary_ties` says 0; no rule depends on it.

## Outcome

Open.

# ADR 0039: The imputation protocol, and B2 as its reference configuration

## Status

Accepted (2026-12-19 GMT-3), at the user's request of 2026-12-19 ("rascunhe/commite uma única ADR consolidando o
protocolo de imputação v2 ... e registrando o `B2` ... como a configuração de referência de imputação ... sem alterar
os padrões de código da classificação nem quebrar os fixtures"), after E236 (Blocks 1–4 and its timing pass) and E237
were read. One ADR for the bundle.

**Amended 2026-12-22 (GMT-3): B2 under the protocol is now the code's imputation default, and the 20 promoted files
are removed** (the user: "nossa premissa é uma config unica", "não precisa nem do estudo", "primeiro b2 como padrão da
imputação"). See [Amendment](#amendment-2026-12-22-b2-is-the-imputation-default). The paragraph below describes the
ADR as accepted on 2026-12-19.

**What it changes in code: nothing but a named configuration.** It adds `configs/b2.json` and a test that it resolves
to the configuration E237 ran. No code default moves, for either task: the imputation task defaults
(`src/training/types.py`, `_TASK_DEFAULTS["imputation"]`), the 20 promoted files under `datasets/hiperparams/`, and
every classification default stay as they are, and both regression fixtures are untouched. Making the protocol and B2
the code's imputation defaults is listed under "Not decided" with what it would move; it needs the user's go. Until
then the ADRs listed there (0004, 0005, 0013, 0015, 0018, 0019, 0024, 0027, 0036, 0037) stand unamended as
code defaults. For studies and reported results, decision 1 does override two things: the per-variant configurations
of ADRs 0018, 0036 and 0037 (a study under the protocol reads no promoted file), and ADR 0024's K readout of the
thesis tooling (`scripts/experiments/thesis_table.py` still prints a K table until a ticket changes it).

## Context

Until December 2026 an imputation run's configuration came from three layers: the task defaults of ADR 0013 (K
readout, ADR 0015; calibration `auto`, ADR 0027), the promoted per-variant files of ADRs 0005, 0018, 0019, 0036 and
0037, and a per-run choice of readout (ADR 0024: H for claims that must transfer, and since its amendment of
2026-12-09 H as the headline of every new study, passed by each study as flags). The audit of 2026-12-15
(`docs/reviews/2026-12-15-imputation-audit/`) asked to stop studying the old architecture with the C1 leak (the scaler
and the category vocabulary fitted on the whole table) and to fix the protocol instead.

The user then opened two lines (CLAUDE.md, "Two modes"): an exploration of a TRIDENT v2 under one configuration for
every table, on exploration tables and seeds 11–14 ([2026-12-15-v2](../exploration/2026-12-15-v2.md), protocol in
[README](../exploration/README.md), approved 2026-12-15), and its confirmation on held-out tables and seeds 7001–7003.
Exploration found B2 (v1 + row masking + PLE(16) + GELU, no pre-training, 750 decode epochs) and B2 with pre-training
(300 + 450); the user froze the second as TRIDENT v2 on 2026-12-17. E236 (ticket
[imputation-protocol/118](../tickets/imputation-protocol/118-trident-v2-confirmation.md)) tested v2 against v1 on four
blocks; its Block 2 ablation pointed at B2, which E237 (ticket
[imputation-protocol/119](../tickets/imputation-protocol/119-b2-follow-up.md)) ran on Blocks 1 and 3.

## Decision

1. **The imputation protocol.** Every imputation study and every reported TRIDENT imputation result from now on uses:
   - **`DECODE_CHECKPOINT loss`, `DECODE_CALIBRATION none`** (the H readout): the checkpoint and the output never
     see the validation gaps' truth, so the run is deployable. This is ADR 0024's amendment of 2026-12-09, restated as
     protocol; K and KC stay available as logged oracle bounds (`--score_induced_checkpoint --score_calibrated`).
   - **`FOLD_PREPROCESSING fold`:** the scaler, PLE bins and category vocabulary are fitted on each fold's training
     rows (scaler and vocabulary from commit `937c069`, PLE edges from `c73f21c` on the same rows), closing the C1 leak. It changes the split-and-scaling order that AGENTS.md protects, and
     no earlier ADR covers it: this ADR is its authorisation, for the imputation task only (classification refuses it,
     `runner.py`).
   - **One configuration for every table:** a named file in `configs/`, passed whole as the override mapping
     (`scripts/explore/cell.py config=<name>`, or `hyperparams_override`), so no file under `datasets/hiperparams/` is
     read; no per-table or per-rate value. E236 and E237 ran this way.

   These three are shared by every arm of E236 and E237, so those studies do not test them; they rest on ADR 0024
   (H against K, E43 onwards) and on the leak itself.
2. **B2 is the reference configuration for imputation:** [`configs/b2.json`](../../configs/b2.json), equal to
   `configs/v2.json` with `EPOCHS_PRE 0` and `EPOCHS_DECODE 750`, i.e. E237's command `config=v2 EPOCHS_PRE=0
   EPOCHS_DECODE=750` (`tests/unit/test_named_configs.py` asserts both resolve to the same hyperparameters). Over the
   imputation task defaults it reads:

   | key | value | key | value |
   |---|---|---|---|
   | `DECODE_CHECKPOINT` | loss | `ACTIVATION` | gelu |
   | `DECODE_CALIBRATION` | none | `EPOCHS_PRE` | 0 |
   | `FOLD_PREPROCESSING` | fold | `EPOCHS_DECODE` | 750 |
   | `MASK_RULE` | row, rates U(0.15, 0.75) | `NUMERICAL_HEAD` | mse |
   | `NUMERICAL_EMBEDDING` | ple, `PLE_BINS` 16 | `ENCODER_MODE` | full |

   Inherited, and named here because they are part of B2 as run: `DECODE_GAP_TOKEN mask` (ADR 0014) and
   `LR_SCHEDULER cosine` (ADR 0013) from the imputation task defaults, batched decoder heads from the dataclass
   default (ADR 0012); the task default `PRETRAIN_OBJECTIVE embedding_normalized` is moot at `EPOCHS_PRE 0`. Decoding is the standard one: the
   `DECODER_MODE` key exists only on the unmerged branch `feat/decoder-null-query`, whose `null_query` mode was
   discarded on 2026-12-19 ([note](../exploration/2026-12-18-null-query.md)). `EPOCHS_PRE 0` still enters the
   pre-training stage for zero epochs (0.01–0.05 s a fold).
3. **What the reference means:** new imputation studies, comparisons with other imputers and the thesis's TRIDENT
   imputation numbers use B2 under the protocol, named as `config=b2`. v1 (`configs/v1.json`) and v2
   (`configs/v2.json`) stay as named configurations for the record of E236 and E237.

## Why B2, on the evidence

All from the committed reports; Blocks 1–3 are OpenML tables, Block 4 MIMIC-IV, seeds 7001–7003, 15 fold pairs per
variant.

- **Accuracy: no difference detected against v1 or v2.** E237 Block 1 (12 tables, 48 variants): B2 against v1
  mixed, median gap −0.1%, Wilcoxon p 0.85, Holm p 0.939, 6 better / 37 none / 5 worse; against v2 mixed, +0.3%,
  p 0.47, Holm p 0.939, 1 / 46 / 1. Block 3 (MAR and MNAR, 8 variants): against v1 1 / 7 / 0, against v2 3 / 5 / 0,
  both mixed. Block 4 (descriptive): against v1 +0.4%, 0 / 5 / 1; against v2 +0.2%, 0 / 6 / 0. No equivalence margin
  was pre-registered, so this is "no difference detected", not "equivalent".
- **No sign of a loss against v2 outside the block B2 was picked on:** Block 3 3 / 5 / 0 (`impute_score`; MAE
  2 / 5 / 1), Block 1 1 / 46 / 1, Block 4 0 / 6 / 0; in Blocks 1 and 4 B2 sits nominally behind v2 (+0.3%, +0.2%).
  Block 2's descriptive ablation (B2 better on 5 of 16, all on `pendigits` and `letter` at 20–60nan, worse on none)
  is where B2 was picked, so it is selection data, not evidence.
- **Distribution: better on Block 1.** `dist_score` against v1 −3.8% (gate p 0.034, 5 / 41 / 2), against v2 −2.4%
  (p 0.0005, 1 / 47 / 0); these are the primary rule's gate tests, each on its own unadjusted p (Holm over the two
  would leave both below 0.05), on tables not held out for B2. Block 3: −0.1% and −3.3% (p 1 and 0.125); Block 4:
  0 / 6 / 0 against both. MAE: Block 1's gates pass (p 0.922 and 0.322); per variant B2 is 7 / 27 / 6 against v1 and
  1 / 38 / 1 against v2, never better at table level.
- **Simpler: one training stage.** B2 drops pre-training. Against v2 this is confounded with 750 against 450 decode
  epochs, so the effect of pre-training alone is not measured; exploration had leaned slightly towards keeping it
  (B2 + pre-training against B2: MAE p 0.004, `impute_score` −0.56%, below the 1% bar).
- **Cost: the same as v1 to train and 3–17% more than v2, not less.** The timing pass
  ([report](../reports/e236-timing.md); Block 2's four tables at 60nan, one process on a card) gives training ratios
  B2 / v1 0.93–1.01× and B2 / v2 1.03–1.17×, above 1 on all four tables: B2's 750 decode epochs cost more than v2's
  300 + 450. The 2× summed fold hours of v2 against v1 in Block 1
  (28.9 h against 14.3 h) were not reproduced on a dedicated card; shared cards are the likely cause. Against the
  other imputers: ReMasker trains 4.0–7.0× longer than B2; TabPFN v2's predict takes 419–1,532× B2's forward passes,
  while TabPFN v2 imputes a table from scratch in 0.08–0.59× B2's training-plus-imputing time.
- **Against the opponents, as v1 and v2 do.** Block 1: B2 ahead of the bar (−5.2%, Holm p 0.024), missForest (−7.0%,
  0.048) and ReMasker (−12.0%, 0.031); no call against `strong_live` (−0.7%, 0.266) and TabPFN v2 (+2.5% for B2, 0.054,
  3 / 20 / 25). Against each classical baseline alone, from −4.0% (ICE) to −21.1% (mean/mode), worse on at most 7 of
  48 ([addendum](../reports/e237-block1-baselines.md)).

## Limits

- **Not held out for B2.** Blocks 1 and 3 had been read for every other arm before B2 was chosen from Block 2;
  E237 is a replication on seen tables (ticket 119, Disclosures).
- **TabPFN v2 is ahead on Block 1 and on MAE.** Block 1 `impute_score`: +2.5% for B2, 3 / 20 / 25 (no call, Holm
  p 0.054), widening with the rate (+4.3%, 1 / 1 / 10 at 80nan); MAE +7.0% (2 / 8 / 30). Block 3: 2 / 4 / 2 pooled
  (MAR 0 / 2 / 2, MNAR 2 / 2 / 0), MAE 2 / 0 / 6. Elsewhere B2 is ahead on `impute_score`: Block 2 −0.6% (4 / 10 / 2),
  Block 4 −4.9% (4 / 2 / 0). On MIMIC-IV's natural variants TabPFN v2 with 20% NaN in its context trails B2 on
  `impute_score` (median −0.7% for B2, 1 / 2 / 0) but has the lower MAE on 2 of 3.
- **Tables where B2 trails v1** on `impute_score`, MAE and `dist_score` alike: `mfeat-zernike` (+2.8%), `texture`
  (+2.1%) and `wdbc` (+1.6%) in Block 1, `vehicle` (+3.5%) in Block 3; `diabetes` trails on `impute_score` (+1.0%)
  and MAE but not `dist_score`. In Block 3, B2 is mixed against missForest and `strong_live` (two losses each, under MNAR) where
  v2 was supported.
- **Block 4's tables** clip each variable to its 0.5th and 99.5th percentiles over the whole cohort before any fold
  exists; TabPFN's 10,000-row context cap binds on `mimic-wide`.
- **One GPU model** (RTX 5090), one timing seed and rate.

## Amendment, 2026-12-22: B2 is the imputation default

The user decided both of the first two items under "Not decided" together, and waived the study ADR 0024 asks for
before a default change toward H. The reason is the premise, one configuration for every table, not a new result: no
run compares B2 with the promoted files, whose bigger encoder had gained 5–6% on `pendigits_20nan` and `letter_20nan`
in the old decoder (E231), so B2 may be worse than they were on those variants.

1. **`_TASK_DEFAULTS["imputation"]` holds B2's keys** over ADR 0014's gap token and ADR 0013's schedule, so
   `main.py --task imputation` trains what `config=b2` trains, on every table
   (`tests/unit/test_named_configs.py`). What moved:

   | key | before | now |
   |---|---|---|
   | `DECODE_CHECKPOINT` | induced (K) | loss (H) |
   | `DECODE_CALIBRATION` | auto | none |
   | `FOLD_PREPROCESSING` | table | fold |
   | `MASK_RULE` | dynamic | row, rates U(0.15, 0.75) |
   | `NUMERICAL_EMBEDDING` | linear | ple, `PLE_BINS` 16 |
   | `ACTIVATION` | relu | gelu |
   | `EPOCHS_PRE` | 300 | 0 |
   | `EPOCHS_DECODE` | 450 | 750 |

2. **The 20 `*.imputation.json` files are deleted** (last present in commit `81d9fee`). The lookup stays, so
   two files would still override B2 on their variant: one written by a search with `--promote_best`, and a shared
   `<variant>.json` written for classification, which imputation reads when it has none of its own. Neither exists
   today.
3. **`configs/v1.json` now names every key it used to inherit**, so v1 still resolves to what E236 ran; the same test
   pins v1 and v2.
4. **Superseded as imputation defaults:** ADR 0013's pre-training and decode length, 0015 decision 2, 0027 decision 2,
   the promoted files of 0005, 0018, 0019, 0036 and 0037, and 0024's "K stays the default". ADR 0004's pre-training
   stage and per-epoch mask rule stay available, no longer by default; `EPOCHS_PRE`, `ACTIVATION` and
   `NUMERICAL_EMBEDDING` have no flag, so the old defaults are reached through an override mapping
   (`scripts/explore/cell.py config=v1`, plus `DECODE_CHECKPOINT=induced DECODE_CALIBRATION=auto
   FOLD_PREPROCESSING=table`), not through `main.py`. Classification and both regression fixtures do
   not move.

What to watch:
- **Old study scripts** (`scripts/experiments/`) that take the task defaults or a promoted file now resolve to B2.
  Rerun or resume one from the commit its ticket names; E229 is still marked in progress.
- **Runs in MLflow** before and after this date differ under the same plain command. Compare on the logged parameters
  (`MASK_RULE`, `EPOCHS_PRE`), not on "default".
- **The Optuna search** still samples `PROB_MASCARA`, which row masking ignores, and `--search_space full` samples
  `EPOCHS_PRE` from 20 to 60. Not changed here.
- `--decode_mask_weighting propensity` now needs `--mask_rule dynamic` beside it.

## Not decided

The first two items were decided on 2026-12-22 (above) and are kept as written on 2026-12-19.

- **B2 and the protocol as the code's imputation defaults.** It would set `_TASK_DEFAULTS["imputation"]` to B2's keys
  plus the protocol. ADR 0024 says a default change toward H "would need its own study, an ADR and the usual gate",
  and E236/E237 do not test the protocol's parts (decision 1), so this ADR alone is not that gate. It cannot be done
  without the next item: a promoted file is layered over the task defaults, names `DECODE_CHECKPOINT induced` and
  `EPOCHS_PRE 300` but none of the v2 keys, so on those 20 variants a plain run would get a never-run hybrid (K
  readout and pre-training from the file, fold preprocessing, row masking, PLE and GELU from the new defaults), the
  silent move ADR 0005 decision 5 exists to prevent. Neither regression fixture moves: both build their configuration with `Hyperparameters.from_mapping`
  and no task (`tests/integration/test_credit_g_imputation_regression.py:49-57`, `test_vehicle_regression.py`), and
  classification's task defaults are `{}`. The unit tests that pin today's imputation defaults (450 decode epochs,
  `induced`, `auto`; `tests/unit/test_training_config.py`, `test_opt_tracking.py`, and the tests that spread
  `task_defaults("imputation")`) would change, and it would supersede ADR 0013's table, 0015 decision 2, 0027 decision 2
  and amend 0004 (decisions 2, 4 and 9: pre-training, the per-epoch mask rule, the decode epochs) and 0024 (its open "option C").
- **Removing the 20 promoted `*.imputation.json` files and their lookup** (ADR 0005 decision 5). All 20 name the K
  readout; the 12 at 40–60nan also name `auto` calibration; the 18 on `pendigits` and `letter` (20–60nan, MCAR, marf,
  probit) carry the bigger encoder (ADRs 0018, 0037), and those at 20–40nan plus `pendigits_60nan` the P600 batch
  (ADR 0036); the other two are the files ADR 0019 kept (`spambase_20nan`, `kr-vs-kp_20nan`). No run compares B2 with
  those promoted configurations; a plain `main.py --task imputation` on those variants still reads them.
- **A `--config` flag for `main.py`.** B2's `EPOCHS_PRE`, `ACTIVATION`, `NUMERICAL_EMBEDDING`, `PLE_BINS`,
  `NUMERICAL_HEAD` and `ENCODER_MODE` have no CLI flag, so B2 runs today through the override mapping only
  (`scripts/explore/cell.py`, Optuna, `timing_cell.py`).

## Consequences

- New imputation work names `config=b2`; E236's and E237's reports stay as read, and their arms keep their own names.
- Earlier results on K, KC or the promoted files keep their meaning; nothing is backfilled.
- Classification is untouched.

## Sources

E236: ticket 118, reports [Block 1](../reports/e236-block1.md), [Block 2](../reports/e236-block2.md),
[ablation by rate](../reports/e236-block2-ablation-by-rate.md), [Block 3](../reports/e236-block3.md),
[Block 4](../reports/e236-block4.md), [timing](../reports/e236-timing.md). E237: ticket 119, reports
[Block 1](../reports/e237-block1.md), [Block 3](../reports/e237-block3.md),
[baselines](../reports/e237-block1-baselines.md). Exploration: [2026-12-15-v2](../exploration/2026-12-15-v2.md).

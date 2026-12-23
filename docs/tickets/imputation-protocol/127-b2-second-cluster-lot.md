# B2's sensitivity, the 10,000-row control, not-MIWAE on more MNAR and X35 on Block 3 (E254–E257; pre-registered 2026-12-23 GMT-3)

Written and committed before any of these runs. Everything uses `configs/b2.json` (one global configuration), seeds 7001–7003, five folds,
`FOLD_PREPROCESSING=fold`, readout H unless stated, Nadeau–Bengio 95% at 1/4 with 2/7 and the older t rule beside. **All four are descriptive: no call, and
B2's configuration does not change on them.** The user's go of 2026-12-23: "adicione estes extras nas duas frentes" (2nd SLURM request).

## E254 · Sensitivity of B2 to its hyperparameters

- **Runs (cluster, 96):** `vehicle`, `biodeg`, `pendigits`, `letter` at 60nan × 3 seeds × 8 arms, each changing only what is named:
  `LAYERS` 1 and 4 (B2: 2); `DIM` 64 and 256 (128; `HEADS` stays 16); `MASK_RATE_MIN/MAX` 0.10/0.50 and 0.30/0.85 (0.15/0.75); `EPOCHS_DECODE` 300 and 1200 (750).
- **Time reference (agent's addition, 4 runs):** B2 itself on the four tables, seed 7001 (`e254-ref`). `e236-b2-b2` ran on medusa1, so its seconds do not
  compare with the cluster's. Jobs share a GPU, so times stay indicative.
- **Read:** each arm against `e236-b2-b2`: `impute_score`, `dist_score`, `sw_score`, per table and as medians, with better / none / worse; seconds against `e254-ref`.
- **Disclosure:** these tables and seeds were read for B2 in E236. An arm that wins here was picked on read data and would need its own confirmation.

## E255 · B2 trained on 10,000 rows of `mimic-wide` (B-22)

- **Runs (cluster, 6):** `TRAIN_ROWS=10000` on `mimic-wide_natural` and `mimic-wide-donor_tmatch_20nan`.
- **Read, paired by fold:** against B2 without the cap (`e236-b4-b2`) and TabPFN v2, plain and with 20% of its context hidden (E236 for `natural` and plain `tmatch`,
  E247 for `tmatch` PM). `impute_score`, MAE and `dist_score`.
- **Limits:** the epochs stay at 750, so the capped run also takes about a fifth of the optimiser steps: rows and steps change together. The sample is the
  repository's fixed one (`training_rows`), not the rows TabPFN draws. The fold's scaler still sees every training row.

## E256 · not-MIWAE on seven more MNAR variants

- **Items (21):** `{vehicle,biodeg,pendigits,letter}_probit_80nan` and `biodeg_probit{0p25,1p0,2p0}_60nan`, `scripts/experiments/notmiwae_run.py` with
  `NOTMIWAE_FOLD_PREPROCESSING=fold`, fills exported.
- **Where (agent's change):** medusa1's CPU, not the cluster. The code runs only on the CPU, a cluster job would hold a GPU idle for about two hours, and E238's
  not-MIWAE ran on medusa1 too.
- **Read:** B2 (E250, E251) against `notmiwae_mean`, as in E238: `impute_score`, MAE, `dist_score`, and the signed bias of E244 beside on `biodeg`'s slope.

## E257 · X35's selector on Block 3

- **Runs (cluster, 24):** `DECODE_CHECKPOINT=masked DECODE_METRIC=sw_score` on `{vehicle,biodeg,pendigits,letter}_{marf,probit}_60nan`.
- **Read:** against `e237-b3-b2` in `sw_score`, `dist_score` and `impute_score`; better / none / worse over 8, MAR and MNAR apart. E248 carries the call, on Block 1.
- **Gate:** X35's smoke (`diabetes_60nan`, seed 7001) passed on 2026-12-23 before this ticket, together with the two cross-machine references of
  [125](125-b2-cluster-lots.md), so nothing here waits on hold.

## Reads

Each is read once, when all its runs have ended, by a reader committed with its selftest before. Lists and SHA-256 manifests: `/scratch/diogoneiss/explore/e254-lists/`.

## Amendment 2026-12-23 15:23 GMT-3 (before any score of E254, E255 or E257 was opened)

- **`e255-b2-10k` `mimic-wide_natural` seed 7001 counts although its last status is FAILED** (the user's go, "pode fazer isso"). All five folds, their ledgers and the
  run's metrics were on disk at 14:38; at 14:39 the cell failed creating a diagnostic child run in MLflow, after the scores were written. Any other FAILED cell still keeps
  its study unread.
- **Cause:** every finished run scans the whole mirror experiment (21,564 runs), which kept a worker of medusa1's MLflow server silent for longer than uvicorn's 5 s health
  check, so it was killed together with the other trainings' requests. The server was restarted at 15:21 with 120 s (`start_mlflow.sh`).

## Choices of the committed reader (agent's, written 2026-12-23 03:03 GMT-3, before any read)

- A run counts only if its recorded configuration is B2's plus exactly its arm's change. A failed check or a missing or FAILED run keeps that study unread.
- **E254:** seconds compare seed 7001 only, the one `e254-ref` has: the median fold's decoder loop, read from the run's log. `total_seconds` also times the live baselines, which only the
  first run on a host pays for.
- **E256:** `biodeg_60nan` has no not-MIWAE run, so the page shows E244's signed bias on each MNAR variant, not its shift; slope 0.5 comes from E237 and E238.

## Outcome

**E256, read once 2026-12-23 08:22 GMT-3 at `e5485ea`** ([report](../../reports/e256-not-miwae-mnar.md)), descriptive. B2 against not-MIWAE's mean fill, better / none / worse over the 7 variants (NB 1/4) and median gap:

| measure | all 7 | 80nan (4) | `biodeg`'s slopes (3) | median gap |
|---|---|---|---|---|
| `impute_score` | 7 / 0 / 0 | 4 / 0 / 0 | 3 / 0 / 0 | −7.6% |
| MAE (z) | 5 / 2 / 0 | 2 / 2 / 0 | 3 / 0 / 0 | −11.1% |
| `dist_score` | 6 / 1 / 0 | 3 / 1 / 0 | 3 / 0 / 0 | −16.6% |

- not-MIWAE scores above the mean/mode fill (1.0) on `biodeg` at 80nan and at slopes 1 and 2.
- Signed bias on `biodeg_60nan`, slopes 0.25, 0.5, 1, 2: B2 −0.18, −0.25, −0.37, −0.56; not-MIWAE −0.29, −0.37, −0.50, −0.66. Both read below the truth, more so as the slope grows.

**E254, read once 2026-12-23 15:52 GMT-3 at `f3b4305`** ([report](../../reports/e254-b2-hyperparameters.md)), descriptive. Each arm against B2 on 4 tables at 60nan, median gap and better / none / worse (NB 1/4); lower is better:

| arm (B2's value) | `impute_score` | `dist_score` | `sw_score` | training time |
|---|---|---|---|---|
| `LAYERS=1` (2) | +0.9%, 0/2/2 | +12.1%, 0/2/2 | +15.0%, 0/2/2 | ×0.87 |
| `LAYERS=4` (2) | −0.7%, 1/3/0 | −7.7%, 2/2/0 | −10.2%, 2/2/0 | ×1.24 |
| `DIM=64` (128) | +0.2%, 0/2/2 | +5.0%, 0/2/2 | +4.6%, 0/2/2 | ×1.02 |
| `DIM=256` (128) | +0.1%, 0/4/0 | −1.7%, 0/4/0 | −2.6%, 1/3/0 | ×1.07 |
| mask 0.10–0.50 (0.15–0.75) | +0.8%, 0/3/1 | −2.2%, 0/4/0 | −2.0%, 0/4/0 | ×0.82 |
| mask 0.30–0.85 (0.15–0.75) | −0.4%, 0/4/0 | +0.7%, 0/4/0 | +0.5%, 0/4/0 | ×0.93 |
| 300 epochs (750) | +1.1%, 0/2/2 | +4.1%, 0/3/1 | +2.3%, 0/3/1 | ×0.39 |
| 1200 epochs (750) | −0.6%, 0/4/0 | −1.0%, 0/4/0 | −0.6%, 0/4/0 | ×1.44 |

- On `impute_score`, 1 of the 32 comparisons favours a change (`LAYERS=4` on `pendigits`, −1.0%), 7 go against it and 24 show no difference.
- Every separation sits on `pendigits` or `letter`; `vehicle` and `biodeg` separate nothing in any measure.
- `LAYERS=4` is ahead on both distributional scores on `pendigits` and `letter`. It was picked on tables and seeds already read, so it is a lead, not a result.
- Seconds are one seed on shared GPUs: indicative.

**E257, read once 2026-12-23 16:07 GMT-3 at `6a8f7f9`** ([report](../../reports/e257-sw-selector-block3.md)), descriptive. B2 with the epoch kept by `sw_score` against B2 (`e237-b3-b2`), median gap and better / none / worse (NB 1/4; 2/7 gives the same counts):

| measure | all 8 | MAR (4) | MNAR (4) |
|---|---|---|---|
| `sw_score` | −1.6%, 1/7/0 | −1.6%, 0/4/0 | −2.6%, 1/3/0 |
| `dist_score` | −2.3%, 1/7/0 | −2.6%, 0/4/0 | −2.3%, 1/3/0 |
| `impute_score` | +0.1%, 0/7/1 | +0.2%, 0/3/1 | +0.1%, 0/4/0 |

- The one variant ahead is `letter_probit_60nan` (`sw_score` −4.5%, `dist_score` −3.6%); the one behind is `letter_marf_60nan` in `impute_score` (+2.0%).

**E255, read once 2026-12-23 17:50 GMT-3 at `8c9fa5c`** ([report](../../reports/e255-b2-10k-rows.md)), descriptive. B2 trained on 10,000 rows, gap per variant (NB 1/4; 2/7 gives the same readings); negative means the capped B2 is ahead:

| against | measure | `mimic-wide_natural` | `mimic-wide-donor_tmatch_20nan` |
|---|---|---|---|
| B2 on all rows | `impute_score` | +3.9%, worse | +1.5%, worse |
| | MAE (z) | +7.1%, worse | +2.0%, worse |
| | `dist_score` | +10.0%, worse | +3.0%, worse |
| TabPFN v2 | `impute_score` | −9.3%, better | −4.2%, better |
| | MAE (z) | −8.0%, better | −2.5%, better |
| | `dist_score` | −1.9%, none | −18.5%, better |
| TabPFN v2 PM | `impute_score` | +0.5%, worse | −1.3%, better |
| | MAE (z) | +5.0%, worse | +0.9%, worse |
| | `dist_score` | −3.2%, none | −10.8%, better |

- With TabPFN v2's row budget, B2 stays ahead of plain TabPFN v2 on `impute_score` and MAE on both variants. Against PM the lead on `impute_score` holds only on `tmatch`, and MAE goes to PM on both.
- The cap costs B2 on every measure. Rows and optimiser steps change together, so the cost is not of rows alone.
- `natural` seed 7001 is the cell accepted from disk by the amendment of 15:23.

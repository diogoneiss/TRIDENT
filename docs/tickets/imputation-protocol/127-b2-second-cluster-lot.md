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

## Choices of the committed reader (agent's, written 2026-12-23 03:03 GMT-3, before any read)

- A run counts only if its recorded configuration is B2's plus exactly its arm's change. A failed check or a missing or FAILED run keeps that study unread.
- **E254:** seconds compare seed 7001 only, the one `e254-ref` has: the median fold's decoder loop, read from the run's log. `total_seconds` also times the live baselines, which only the
  first run on a host pays for.
- **E256:** `biodeg_60nan` has no not-MIWAE run, so the page shows E244's signed bias on each MNAR variant, not its shift; slope 0.5 comes from E237 and E238.

## Outcome

(open)

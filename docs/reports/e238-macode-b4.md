<!-- Single read of E238 Front 1, MaCoDE Block 4 (ticket imputation-protocol/120), run 2026-12-20 01:50 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e238_read.py macode 4` on the reader as committed in 5ef8ed3 (snapshot at 69c435b); copied verbatim. -->

# E238 · B2 against MaCoDE, Block 4 (ticket 120; B2 not retrained; a replication on folds already read, not a held-out test)

Gap = (B2 − rival) / rival of paired fold means (negative: B2 ahead); better / none / worse = variants whose Nadeau–Bengio 95% interval (15 fold pairs, test/train 1/4) says better / none / worse for B2.

## 1. Coverage (stage: MaCoDE Block 4)

- **Block 4:** B2 runs (`e236-b4-b2`) 18 / 18, missing: none. MaCoDE items 18 / 18, not finished: none.
  - mean/mode check (CSV against the B2 run's own, every mean/mode metric, rel tol 1e-6), protocol flags (`fold_preprocessing_fold` = 1) and a finite MaCoDE impute_score on every fold: every item not excluded passes.
- Populations read (B2's, the rival on the same cells): induced, masked.
- MaCoDE: fewer than 15 fold pairs on impute_score: none.
- MaCoDE dist_score (from its fills; B2's from its ledgers): **missing** on mimic-sofa_natural, mimic-cardio_natural, mimic-wide_natural; on fewer fold pairs: none. The natural variants are scored on `masked` and export no fills, so the rival's dist_score there is missing by construction.

## 2. Descriptive, no call (ticket 120, as E236's Block 4): median gap · better / none / worse

| B2 against | measure | variants | all | natural | tmatch_20nan |
|---|---|---|---|---|---|
| MaCoDE | impute_score | 6 | -10.7% · 6 / 0 / 0 | -10.4% · 3 / 0 / 0 | -12.8% · 3 / 0 / 0 |
| MaCoDE | MAE (z) | 6 | -10.4% · 6 / 0 / 0 | -8.0% · 3 / 0 / 0 | -13.8% · 3 / 0 / 0 |
| MaCoDE | dist_score | 3 | +3.1% · 0 / 2 / 1 | — | +3.1% · 0 / 2 / 1 |

- **Caveat:** these tables clip each variable to its 0.5th and 99.5th percentiles over the whole cohort (`datasets/build_mimic.py`), before any fold exists.
- **Caveat:** `gender` and `admission_type` have no real gaps; they are scored only where the evaluation mask hides them.
- Natural variants are read on `masked` (no `induced` cells), tmatch variants on `induced`.

## 4. Per table: mean relative gap over its variants

MaCoDE:

| table | impute_score | MAE (z) | dist_score |
|---|---|---|---|
| mimic-sofa | -10.4% | -8.0% | — |
| mimic-cardio | -11.0% | -12.9% | — |
| mimic-wide | -4.9% | -3.5% | — |
| mimic-sofa-donor | -12.8% | -13.8% | +16.3% |
| mimic-cardio-donor | -12.8% | -14.4% | -10.3% |
| mimic-wide-donor | -5.3% | -4.9% | +3.1% |

## 5. Per variant: paired means on impute_score, gap (Nadeau–Bengio call)

MaCoDE:

| variant | B2 | MaCoDE | impute_score | MAE (z) | dist_score |
|---|---|---|---|---|---|
| mimic-sofa_natural | 0.8854 | 0.9881 | -10.4% (better) | -8.0% (better) | — |
| mimic-cardio_natural | 0.8125 | 0.9129 | -11.0% (better) | -12.9% (better) | — |
| mimic-wide_natural | 0.6671 | 0.7015 | -4.9% (better) | -3.5% (better) | — |
| mimic-sofa-donor_tmatch_20nan | 0.9236 | 1.0595 | -12.8% (better) | -13.8% (better) | +16.3% (none) |
| mimic-cardio-donor_tmatch_20nan | 0.8736 | 1.0020 | -12.8% (better) | -14.4% (better) | -10.3% (none) |
| mimic-wide-donor_tmatch_20nan | 0.9112 | 0.9621 | -5.3% (better) | -4.9% (better) | +3.1% (worse) |

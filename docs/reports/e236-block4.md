<!-- Single read of E236 Block 4 (ticket imputation-protocol/118), run 2026-12-18 21:19 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e236_read.py 4` on the reader as committed in eca4973 (checkout at 6e29047); copied verbatim. -->

# E236 block 4 (MIMIC-IV, descriptive, no call): e236-b4-v2, e236-b4-v1, e236-b4-b2

Gap = (A − B) / B of paired fold means (negative is A ahead, but positive for macro-F1); tally = variants whose Nadeau–Bengio 95% interval says better / none / worse for A. TabPFN v2 PM = TabPFN v2 with 20% of its context's cells hidden at random (natural variants only).

## 1. Coverage

- **v2** (`e236-b4-v2`): 18 / 18 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 32.1 h (indicative, shared cards).
- **v1** (`e236-b4-v1`): 18 / 18 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 18.6 h (indicative, shared cards).
- **B2** (`e236-b4-b2`): 18 / 18 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 12.2 h (indicative, shared cards).
- **TabPFN v2** offline CSVs: 18 / 18. Missing: none.
- **TabPFN v2 PM** offline CSVs: 9 / 9. Missing: none.
- **TabPFN mean/mode check** (CSV against each run's own, every mean/mode metric, rel tol 1e-6): every shared fold matches.
- **TabPFN PM mean/mode check** (CSV against each run's own, every mean/mode metric, rel tol 1e-6): every shared fold matches.
  - The PM CSV's mean/mode is fitted on the whole training fold before its context is masked (`tabpfn_cell.py`), so it must equal the run's own as the plain CSV's does; checked the same way.
- Read on fewer than 15 fold pairs (v2 against v1, impute_score, NaN folds dropped): none.
- **Limitation, declared before the run (ticket 118, 2026-12-18):** these tables clip each variable to its 0.5th and 99.5th percentiles over the whole cohort (`datasets/build_mimic.py`, `CLIP_PERCENTILES`), before any fold exists; scaling, PLE bins and category vocabularies are fitted per training fold.
- Natural variants are scored on the cells each run masked itself (population `masked`, where the run logged no `induced` one); every source is read on the run's own population.
- TabPFN's context is capped at 10,000 observed rows per column (`CONTEXT_ROWS`). It binds on `mimic-wide_natural` (65,366 rows, about 52,300 per training fold) and `mimic-wide-donor_tmatch_20nan` (46,501, about 37,200) wherever a column has more observed rows than the cap; `mimic-sofa` and `mimic-cardio` (11,082 rows, about 8,900 per fold) and their donor tables (2,143 and 1,292) stay under it.

## 2. Against each source: median gap · better / none / worse over the variants (descriptive)

|  | impute_score | RMSE (z) | MAE (z) | macro-F1 | dist_score |
|---|---|---|---|---|---|
| v2 vs v1 | +0.1% · 0 / 6 / 0 | +0.1% · 0 / 6 / 0 | +0.1% · 0 / 6 / 0 | +1.7% · 0 / 4 / 0 | -1.1% · 0 / 6 / 0 |
| v2 vs B2 | -0.2% · 0 / 6 / 0 | -0.2% · 0 / 6 / 0 | -0.2% · 0 / 6 / 0 | -0.8% · 0 / 4 / 0 | +0.9% · 0 / 6 / 0 |
| v2 vs bar | -3.0% · 3 / 3 / 0 | -3.0% · 4 / 2 / 0 | -3.8% · 4 / 2 / 0 | +4.8% · 3 / 1 / 0 | — |
| v2 vs missForest | -5.1% · 6 / 0 / 0 | -5.4% · 6 / 0 / 0 | -7.4% · 6 / 0 / 0 | +8.3% · 2 / 2 / 0 | — |
| v2 vs strong_live | -2.3% · 3 / 3 / 0 | -2.7% · 3 / 3 / 0 | -4.5% · 5 / 1 / 0 | +13.2% · 4 / 0 / 0 | — |
| v2 vs TabPFN v2 | -5.2% · 4 / 1 / 1 | -5.3% · 4 / 1 / 1 | -1.5% · 2 / 2 / 2 | +7.4% · 2 / 2 / 0 | — |
| v2 vs TabPFN v2 PM | -1.0% · 1 / 2 / 0 | -1.0% · 1 / 2 / 0 | +5.3% · 1 / 0 / 2 | +6.9% · 1 / 2 / 0 | — |
| B2 vs v2 | +0.2% · 0 / 6 / 0 | +0.2% · 0 / 6 / 0 | +0.2% · 0 / 6 / 0 | +0.8% · 0 / 4 / 0 | -0.9% · 0 / 6 / 0 |
| B2 vs v1 | +0.4% · 0 / 5 / 1 | +0.6% · 0 / 5 / 1 | +0.7% · 0 / 6 / 0 | +2.4% · 0 / 4 / 0 | -1.0% · 0 / 6 / 0 |
| B2 vs bar | -2.6% · 3 / 3 / 0 | -2.8% · 3 / 3 / 0 | -3.6% · 4 / 2 / 0 | +5.6% · 3 / 1 / 0 | — |
| B2 vs missForest | -4.9% · 6 / 0 / 0 | -4.8% · 6 / 0 / 0 | -7.8% · 6 / 0 / 0 | +9.2% · 3 / 1 / 0 | — |
| B2 vs strong_live | -1.9% · 3 / 3 / 0 | -1.9% · 3 / 3 / 0 | -3.8% · 4 / 2 / 0 | +13.7% · 4 / 0 / 0 | — |
| B2 vs TabPFN v2 | -4.9% · 4 / 2 / 0 | -5.1% · 4 / 2 / 0 | -1.5% · 2 / 2 / 2 | +7.6% · 3 / 1 / 0 | — |
| B2 vs TabPFN v2 PM | -0.7% · 1 / 2 / 0 | -0.8% · 1 / 2 / 0 | +6.1% · 1 / 0 / 2 | +7.0% · 2 / 1 / 0 | — |

No test across tables: the six variants are three cohorts twice (natural and tmatch). The TabPFN v2 PM rows cover the 3 natural variants only, the other rows all 6; plain against PM like for like is section 3's natural column. macro-F1 is higher-is-better; an em dash means no source logs the metric.

## 3. Natural and tmatch: impute_score median gap · better / none / worse (descriptive)

|  | natural | tmatch_20nan |
|---|---|---|
| v2 vs v1 | +0.0% · 0 / 3 / 0 | +0.2% · 0 / 3 / 0 |
| v2 vs B2 | -0.2% · 0 / 3 / 0 | -0.2% · 0 / 3 / 0 |
| v2 vs bar | -1.6% · 1 / 2 / 0 | -3.2% · 2 / 1 / 0 |
| v2 vs missForest | -4.5% · 3 / 0 / 0 | -6.1% · 3 / 0 / 0 |
| v2 vs strong_live | -4.4% · 2 / 1 / 0 | -1.5% · 1 / 2 / 0 |
| v2 vs TabPFN v2 | -4.6% · 2 / 1 / 0 | -5.7% · 2 / 0 / 1 |
| v2 vs TabPFN v2 PM | -1.0% · 1 / 2 / 0 | — |
| B2 vs v2 | +0.2% · 0 / 3 / 0 | +0.2% · 0 / 3 / 0 |
| B2 vs v1 | +0.1% · 0 / 3 / 0 | +0.4% · 0 / 2 / 1 |
| B2 vs bar | -1.4% · 1 / 2 / 0 | -2.6% · 2 / 1 / 0 |
| B2 vs missForest | -4.4% · 3 / 0 / 0 | -5.4% · 3 / 0 / 0 |
| B2 vs strong_live | -4.2% · 2 / 1 / 0 | -0.8% · 1 / 2 / 0 |
| B2 vs TabPFN v2 | -4.3% · 2 / 1 / 0 | -5.6% · 2 / 1 / 0 |
| B2 vs TabPFN v2 PM | -0.7% · 1 / 2 / 0 | — |

## 4. Per variant, side by side (descriptive)

Mean over folds: v2 on its own folds, each other source on the folds it shares with v2. `*` = fewer than 15 folds or fold pairs. TabPFN v2 PM ran on the natural variants only (em dash on tmatch).

impute_score:

| variant | v2 | v1 | B2 | bar | missForest | strong_live | TabPFN v2 | TabPFN v2 PM |
|---|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | 0.8833 | 0.8842 | 0.8854 | 0.8976 | 0.9376 | 0.9241 | 0.8960 | 0.8919 |
| mimic-cardio_natural | 0.8101 | 0.8040 | 0.8125 | 0.8170 | 0.8295 | 0.8203 | 0.8488 | 0.8157 |
| mimic-wide_natural | 0.6664 | 0.6663 | 0.6671 | 0.6882 | 0.6976 | 0.6976 | 0.7639 | 0.6896 |
| mimic-sofa-donor_tmatch_20nan | 0.9171 | 0.9196 | 0.9236 | 0.9479 | 0.9764 | 0.9306 | 0.8914 | — |
| mimic-cardio-donor_tmatch_20nan | 0.8729 | 0.8665 | 0.8736 | 0.9055 | 0.9080 | 0.8666 | 0.9265 | — |
| mimic-wide-donor_tmatch_20nan | 0.9098 | 0.9084 | 0.9112 | 0.9359 | 1.0229 | 0.9386 | 0.9652 | — |

RMSE (z):

| variant | v2 | v1 | B2 | bar | missForest | strong_live | TabPFN v2 | TabPFN v2 PM |
|---|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | 0.8980 | 0.8971 | 0.9000 | 0.9102 | 0.9577 | 0.9330 | 0.9120 | 0.9069 |
| mimic-cardio_natural | 0.8190 | 0.8143 | 0.8214 | 0.8245 | 0.8383 | 0.8289 | 0.8608 | 0.8262 |
| mimic-wide_natural | 0.6550 | 0.6551 | 0.6559 | 0.6761 | 0.6859 | 0.6859 | 0.7574 | 0.6776 |
| mimic-sofa-donor_tmatch_20nan | 0.8125 | 0.8157 | 0.8250 | 0.8571 | 0.8713 | 0.8311 | 0.7933 | — |
| mimic-cardio-donor_tmatch_20nan | 0.8967 | 0.8906 | 0.8977 | 0.9299 | 0.9322 | 0.8906 | 0.9523 | — |
| mimic-wide-donor_tmatch_20nan | 0.9283 | 0.9269 | 0.9297 | 0.9549 | 1.0437 | 0.9577 | 0.9848 | — |

MAE (z):

| variant | v2 | v1 | B2 | bar | missForest | strong_live | TabPFN v2 | TabPFN v2 PM |
|---|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | 0.4920 | 0.4929 | 0.4910 | 0.4996 | 0.5366 | 0.5389 | 0.4650 | 0.4622 |
| mimic-cardio_natural | 0.4503 | 0.4496 | 0.4538 | 0.4558 | 0.4675 | 0.4653 | 0.4505 | 0.4276 |
| mimic-wide_natural | 0.4085 | 0.4087 | 0.4098 | 0.4272 | 0.4343 | 0.4343 | 0.4770 | 0.4179 |
| mimic-sofa-donor_tmatch_20nan | 0.5437 | 0.5461 | 0.5519 | 0.5826 | 0.6151 | 0.5769 | 0.5157 | — |
| mimic-cardio-donor_tmatch_20nan | 0.5686 | 0.5567 | 0.5649 | 0.6062 | 0.6082 | 0.5639 | 0.5864 | — |
| mimic-wide-donor_tmatch_20nan | 0.6382 | 0.6352 | 0.6386 | 0.6594 | 0.7560 | 0.6602 | 0.6676 | — |

macro-F1:

| variant | v2 | v1 | B2 | bar | missForest | strong_live | TabPFN v2 | TabPFN v2 PM |
|---|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | 0.4785 | 0.4660 | 0.4831 | 0.4509 | 0.4455 | 0.4134 | 0.4585 | 0.4514 |
| mimic-cardio_natural | 0.4060 | 0.4029 | 0.4053 | 0.3655 | 0.3653 | 0.3666 | 0.3804 | 0.3796 |
| mimic-wide_natural | 0.4467 | 0.4450 | 0.4498 | 0.4319 | 0.4091 | 0.4091 | 0.4136 | 0.4106 |
| mimic-sofa-donor_tmatch_20nan | 0.5269 | 0.4752 | 0.5452 | 0.5587 | 0.5033 | 0.4267 | 0.4631 | — |
| mimic-cardio-donor_tmatch_20nan | — | — | — | — | — | — | — | — |
| mimic-wide-donor_tmatch_20nan | — | — | — | — | — | — | — | — |

dist_score:

| variant | v2 | v1 | B2 | bar | missForest | strong_live | TabPFN v2 | TabPFN v2 PM |
|---|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | 0.5017 | 0.5129 | 0.4930 | — | — | — | — | — |
| mimic-cardio_natural | 0.3937 | 0.3973 | 0.3948 | — | — | — | — | — |
| mimic-wide_natural | 0.2777 | 0.2813 | 0.2775 | — | — | — | — | — |
| mimic-sofa-donor_tmatch_20nan | 0.6629 | 0.6815 | 0.6413 | — | — | — | — | — |
| mimic-cardio-donor_tmatch_20nan | 0.5770 | 0.5575 | 0.5635 | — | — | — | — | — |
| mimic-wide-donor_tmatch_20nan | 0.6344 | 0.6317 | 0.6414 | — | — | — | — | — |

## 5. Per variant, impute_score gap (Nadeau–Bengio call per variant, descriptive)

| variant | v2 vs v1 | v2 vs B2 | v2 vs bar | v2 vs missForest | v2 vs strong_live | v2 vs TabPFN v2 | v2 vs TabPFN v2 PM |
|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | -0.1% (none) | -0.2% (none) | -1.6% (none) | -5.8% (better) | -4.4% (better) | -1.4% (none) | -1.0% (none) |
| mimic-cardio_natural | +0.8% (none) | -0.3% (none) | -0.8% (none) | -2.3% (better) | -1.2% (none) | -4.6% (better) | -0.7% (none) |
| mimic-wide_natural | +0.0% (none) | -0.1% (none) | -3.2% (better) | -4.5% (better) | -4.5% (better) | -12.8% (better) | -3.4% (better) |
| mimic-sofa-donor_tmatch_20nan | -0.3% (none) | -0.7% (none) | -3.2% (none) | -6.1% (better) | -1.5% (none) | +2.9% (worse) | — |
| mimic-cardio-donor_tmatch_20nan | +0.7% (none) | -0.1% (none) | -3.6% (better) | -3.9% (better) | +0.7% (none) | -5.8% (better) | — |
| mimic-wide-donor_tmatch_20nan | +0.2% (none) | -0.2% (none) | -2.8% (better) | -11.1% (better) | -3.1% (better) | -5.7% (better) | — |

| variant | B2 vs v2 | B2 vs v1 | B2 vs bar | B2 vs missForest | B2 vs strong_live | B2 vs TabPFN v2 | B2 vs TabPFN v2 PM |
|---|---|---|---|---|---|---|---|
| mimic-sofa_natural | +0.2% (none) | +0.1% (none) | -1.4% (none) | -5.6% (better) | -4.2% (better) | -1.2% (none) | -0.7% (none) |
| mimic-cardio_natural | +0.3% (none) | +1.1% (none) | -0.6% (none) | -2.1% (better) | -0.9% (none) | -4.3% (better) | -0.4% (none) |
| mimic-wide_natural | +0.1% (none) | +0.1% (none) | -3.1% (better) | -4.4% (better) | -4.4% (better) | -12.7% (better) | -3.3% (better) |
| mimic-sofa-donor_tmatch_20nan | +0.7% (none) | +0.4% (none) | -2.6% (none) | -5.4% (better) | -0.8% (none) | +3.6% (none) | — |
| mimic-cardio-donor_tmatch_20nan | +0.1% (none) | +0.8% (none) | -3.5% (better) | -3.8% (better) | +0.8% (none) | -5.7% (better) | — |
| mimic-wide-donor_tmatch_20nan | +0.2% (none) | +0.3% (worse) | -2.6% (better) | -10.9% (better) | -2.9% (better) | -5.6% (better) | — |

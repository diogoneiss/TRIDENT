Post-hoc, descriptive addendum to E236 Block 2, computed 2026-12-18 after Block 2's single read (docs/reports/e236-block2.md), requested by the user; not part of the pre-registered read, no call (`scripts/explore/e236_read.py 2 --ablation-by-rate`).

# E236 block 2: the ablation by missingness rate, and B2 against TabPFN v2

Gap = (A − B) / B of paired fold means (negative is A ahead, but positive for macro-F1); tally = variants whose Nadeau–Bengio 95% interval says better / none / worse for A.

## Coverage

- **v2** (`e236-b2-v2`): 48 / 48 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 11.9 h (indicative, shared cards).
- **v1** (`e236-b2-v1`): 48 / 48 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 10.3 h (indicative, shared cards).
- **v1+row** (`e236-b2-v1row`): 48 / 48 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 11.2 h (indicative, shared cards).
- **B2** (`e236-b2-b2`): 48 / 48 runs. FAILED: none. Missing, not finished: none. Read on fewer seeds: none. Runs outside the grid, not read: 0. Summed fold total_seconds 9.4 h (indicative, shared cards).
- **TabPFN v2** offline CSVs: 48 / 48. Missing: none.
- **TabPFN mean/mode check** (CSV against each run's own, every mean/mode metric, rel tol 1e-6): every shared fold matches.

## Ablation by rate: impute_score median gap · better / none / worse

|  | 20nan | 40nan | 60nan | 80nan | all |
|---|---|---|---|---|---|
| v1+row vs v1 | +1.0% · 0 / 2 / 2 | +1.4% · 0 / 2 / 2 | -1.6% · 1 / 3 / 0 | -2.8% · 4 / 0 / 0 | -0.7% · 5 / 7 / 4 |
| B2 vs v1+row | -3.2% · 2 / 2 / 0 | -1.9% · 2 / 2 / 0 | +1.0% · 1 / 3 / 0 | +0.3% · 0 / 4 / 0 | -0.2% · 5 / 11 / 0 |
| v2 vs B2 | +1.8% · 0 / 2 / 2 | +1.4% · 0 / 2 / 2 | -0.5% · 0 / 3 / 1 | -0.1% · 0 / 4 / 0 | +0.4% · 0 / 11 / 5 |
| B2 vs TabPFN v2 | +1.5% · 0 / 3 / 1 | -5.1% · 2 / 2 / 0 | -2.9% · 2 / 2 / 0 | +1.5% · 0 / 3 / 1 | -0.6% · 4 / 10 / 2 |

Each ablation row against the one before, on the same folds; the last row is B2 against TabPFN v2 (not a step).

## B2 against TabPFN v2 on pendigits and letter (impute_score, means over the paired folds)

| variant | B2 | TabPFN v2 | B2 vs TabPFN v2 |
|---|---|---|---|
| pendigits_20nan | 0.3207 | 0.3074 | +4.3% (worse) |
| pendigits_40nan | 0.4138 | 0.4364 | -5.2% (better) |
| pendigits_60nan | 0.5703 | 0.6041 | -5.6% (better) |
| pendigits_80nan | 0.8164 | 0.8145 | +0.2% (none) |
| letter_20nan | 0.4495 | 0.4537 | -0.9% (none) |
| letter_40nan | 0.5530 | 0.5944 | -7.0% (better) |
| letter_60nan | 0.7107 | 0.7475 | -4.9% (better) |
| letter_80nan | 0.8849 | 0.8883 | -0.4% (none) |

- pendigits and letter: median gap -2.9%, better / none / worse 4 / 3 / 1 of 8.
- All 16 Block 2 variants paired: median gap -0.6%, better / none / worse 4 / 10 / 2.

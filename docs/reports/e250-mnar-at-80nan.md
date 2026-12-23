# E250 · X32: B2 under MNAR at 80nan (ticket 125)

Read 2026-12-23 08:19 GMT-3 from commit `578d5a0707b0cba66357c199479f46b6b4b1e2ff`, command `scripts/explore/e249_read.py e250 read`, 7 processes.

## Coverage and checks

| level | source | directory | items with five folds (found / expected) |
|---|---|---|---|
| probit_80nan | B2 and the nine live baselines | `e250-b2` | 12 / 12 |
| probit_80nan | TabPFN v2 | `e250-tabpfn/tabpfn` | 12 / 12 |

Every check passed: finite scores on 3 seeds by 5 folds; mean/mode equal to the B2 runs' (rel 1e-6).

## 1. Calls

- **B2 against `bar`: MIXED, tables better / none / worse 1 / 2 / 1**
- **B2 against `strong_live`: SUPPORTED, tables better / none / worse 2 / 2 / 0**
- **B2 against TabPFN v2: SUPPORTED, tables better / none / worse 2 / 2 / 0**
- Rule: supported if better on at least half the variants and worse on at most 1; refuted if worse on more than it is better on; mixed otherwise.

## 2. `impute_score`

B2 − opponent per table (mean, Nadeau–Bengio 95% interval, NB 1/4); median over the tables of (B2 − opponent) / opponent; tables better / none / worse by interval rule.

| opponent | pendigits | letter | vehicle | biodeg | median gap | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| `bar` | -0.0219 [-0.0312, -0.0125] better | +0.0102 [+0.0020, +0.0183] worse | -0.0149 [-0.0390, +0.0093] none | +0.0007 [-0.0115, +0.0129] none | -0.9% | 1 / 2 / 1 | 1 / 2 / 1 | 2 / 1 / 1 |
| `strong_live` | -0.1131 [-0.1413, -0.0849] better | -0.0968 [-0.1182, -0.0755] better | +0.0138 [-0.0276, +0.0552] none | +0.0057 [-0.0074, +0.0189] none | -4.8% | 2 / 2 / 0 | 2 / 2 / 0 | 2 / 2 / 0 |
| TabPFN v2 | -0.0350 [-0.0464, -0.0235] better | -0.0118 [-0.0205, -0.0031] better | -0.0088 [-0.0371, +0.0194] none | -0.0012 [-0.0147, +0.0122] none | -1.2% | 2 / 2 / 0 | 2 / 2 / 0 | 2 / 2 / 0 |

| variant | B2 | `bar` | `strong_live` | TabPFN v2 |
|---|---|---|---|---|
| pendigits_probit_80nan | 0.7448 | 0.7667 (lgbm, hgb, lgbm) | 0.8579 (missforest, missforest, missforest) | 0.7798 |
| letter_probit_80nan | 0.8538 | 0.8437 (lgbm, lgbm, hgb) | 0.9507 (missforest, missforest, missforest) | 0.8656 |
| vehicle_probit_80nan | 0.7942 | 0.8091 (hgb, hgb, hgb) | 0.7804 (missforest, missforest, missforest) | 0.8031 |
| biodeg_probit_80nan | 0.9749 | 0.9742 (hgb, hgb, hgb) | 0.9691 (missforest, condexp, condexp) | 0.9761 |

## 3. MAE (z), beside, no call

B2 − opponent per table (mean, Nadeau–Bengio 95% interval, NB 1/4); median over the tables of (B2 − opponent) / opponent; tables better / none / worse by interval rule.

| opponent | pendigits | letter | vehicle | biodeg | median gap | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| `bar` | -0.0260 [-0.0425, -0.0095] better | +0.0072 [-0.0008, +0.0152] none | -0.0529 [-0.0833, -0.0225] better | -0.0334 [-0.0863, +0.0196] none | -3.5% | 2 / 2 / 0 | 2 / 2 / 0 | 3 / 0 / 1 |
| `strong_live` | -0.1185 [-0.1577, -0.0793] better | -0.1076 [-0.1336, -0.0815] better | +0.0293 [-0.0194, +0.0780] none | -0.0007 [-0.0655, +0.0641] none | -5.7% | 2 / 2 / 0 | 2 / 2 / 0 | 2 / 1 / 1 |
| TabPFN v2 | -0.0190 [-0.0372, -0.0007] better | -0.0063 [-0.0160, +0.0034] none | -0.0001 [-0.0345, +0.0343] none | +0.0520 [+0.0012, +0.1029] worse | -0.4% | 1 / 2 / 1 | 0 / 4 / 0 | 2 / 1 / 1 |

| variant | B2 | `bar` | `strong_live` | TabPFN v2 |
|---|---|---|---|---|
| pendigits_probit_80nan | 0.7874 | 0.8134 | 0.9060 | 0.8064 |
| letter_probit_80nan | 0.8425 | 0.8353 | 0.9501 | 0.8488 |
| vehicle_probit_80nan | 0.8206 | 0.8735 | 0.7913 | 0.8207 |
| biodeg_probit_80nan | 0.8287 | 0.8621 | 0.8294 | 0.7766 |

# E272, E250 with TabPFN v3.5 in v2's place (ticket 138)

Reader at `4c91cac`, seeds 7001 to 7003.

Each study's own measure, comparison and rule. Both versions are read on the same variants; v3.5 has no cap on rows or classes, so a difference mixes the model and the caps where v2's 10,000 rows bind (`letter`, `gas-drift`, `mimic-wide`). A robustness check of the study's conclusion, not new evidence for it.

- v3.5 items: 12 of 12 whole. FAILED: none.
- Left out of both versions: none.

## Stands or changes

**CHANGES**: 0 of 1 lines keep their call (or their Nadeau-Bengio 1/4 word, where the study makes no call). Lines TabPFN does not enter are not listed, except E261's P1 and P3, which cannot move.

| study | line | TabPFN v2 | TabPFN v3.5 | result |
|---|---|---|---|---|
| E250 | B2 against TabPFN | SUPPORTED; tables better / none / worse 2 / 2 / 0 | REFUTED; tables better / none / worse 0 / 0 / 4 | **changes** |

## E250, self-masking at 80nan: v3.5's tables, by the study's own reader (v2's: `docs/reports/e250-mnar-at-80nan.md`)

### 2. `impute_score`

B2 − opponent per table (mean, Nadeau–Bengio 95% interval, NB 1/4); median over the tables of (B2 − opponent) / opponent; tables better / none / worse by interval rule.

| opponent | pendigits | letter | vehicle | biodeg | median gap | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| `bar` | -0.0219 [-0.0312, -0.0125] better | +0.0102 [+0.0020, +0.0183] worse | -0.0149 [-0.0390, +0.0093] none | +0.0007 [-0.0115, +0.0129] none | -0.9% | 1 / 2 / 1 | 1 / 2 / 1 | 2 / 1 / 1 |
| `strong_live` | -0.1131 [-0.1413, -0.0849] better | -0.0968 [-0.1182, -0.0755] better | +0.0138 [-0.0276, +0.0552] none | +0.0057 [-0.0074, +0.0189] none | -4.8% | 2 / 2 / 0 | 2 / 2 / 0 | 2 / 2 / 0 |
| TabPFN v3.5 | +0.0256 [+0.0145, +0.0368] worse | +0.0167 [+0.0085, +0.0250] worse | +0.0380 [+0.0096, +0.0664] worse | +0.0180 [+0.0048, +0.0312] worse | +2.8% | 0 / 0 / 4 | 0 / 0 / 4 | 0 / 0 / 4 |

| variant | B2 | `bar` | `strong_live` | TabPFN v3.5 |
|---|---|---|---|---|
| pendigits_probit_80nan | 0.7448 | 0.7667 (lgbm, hgb, lgbm) | 0.8579 (missforest, missforest, missforest) | 0.7192 |
| letter_probit_80nan | 0.8538 | 0.8437 (lgbm, lgbm, hgb) | 0.9507 (missforest, missforest, missforest) | 0.8371 |
| vehicle_probit_80nan | 0.7942 | 0.8091 (hgb, hgb, hgb) | 0.7804 (missforest, missforest, missforest) | 0.7562 |
| biodeg_probit_80nan | 0.9749 | 0.9742 (hgb, hgb, hgb) | 0.9691 (missforest, condexp, condexp) | 0.9569 |

### 3. MAE (z), beside, no call

B2 − opponent per table (mean, Nadeau–Bengio 95% interval, NB 1/4); median over the tables of (B2 − opponent) / opponent; tables better / none / worse by interval rule.

| opponent | pendigits | letter | vehicle | biodeg | median gap | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|---|---|---|---|
| `bar` | -0.0260 [-0.0425, -0.0095] better | +0.0072 [-0.0008, +0.0152] none | -0.0529 [-0.0833, -0.0225] better | -0.0334 [-0.0863, +0.0196] none | -3.5% | 2 / 2 / 0 | 2 / 2 / 0 | 3 / 0 / 1 |
| `strong_live` | -0.1185 [-0.1577, -0.0793] better | -0.1076 [-0.1336, -0.0815] better | +0.0293 [-0.0194, +0.0780] none | -0.0007 [-0.0655, +0.0641] none | -5.7% | 2 / 2 / 0 | 2 / 2 / 0 | 2 / 1 / 1 |
| TabPFN v3.5 | +0.0412 [+0.0242, +0.0583] worse | +0.0262 [+0.0183, +0.0342] worse | +0.0679 [+0.0407, +0.0950] worse | +0.0715 [+0.0209, +0.1221] worse | +7.3% | 0 / 0 / 4 | 0 / 0 / 4 | 0 / 0 / 4 |

| variant | B2 | `bar` | `strong_live` | TabPFN v3.5 |
|---|---|---|---|---|
| pendigits_probit_80nan | 0.7874 | 0.8134 | 0.9060 | 0.7462 |
| letter_probit_80nan | 0.8425 | 0.8353 | 0.9501 | 0.8163 |
| vehicle_probit_80nan | 0.8206 | 0.8735 | 0.7913 | 0.7527 |
| biodeg_probit_80nan | 0.8287 | 0.8621 | 0.8294 | 0.7572 |

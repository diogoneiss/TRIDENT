# E249 · X30 (S5): is the MAR result the mechanism or the columns? (ticket 125)

Read 2026-12-23 08:06 GMT-3 from commit `64bf246bfcd993ec3de5600329239b5e568caccd`, command `scripts/explore/e249_read.py e249 read`, 7 processes.

## Coverage and checks

| level | source | directory | items with five folds (found / expected) |
|---|---|---|---|
| marf_60nan | B2 and the nine live baselines | `e237-b3-b2` | 12 / 12 |
| marf_60nan | TabPFN v2 | `e236-offline/tabpfn` | 12 / 12 |
| marf_60nan | tuned bars | `e241-tuned/csv` | 12 / 12 |
| marfctl_60nan | B2 and the nine live baselines | `e249-b2` | 12 / 12 |
| marfctl_60nan | TabPFN v2 | `e249-tabpfn/tabpfn` | 12 / 12 |
| marfctl_60nan | tuned bars | `e249-tuned/csv` | 12 / 12 |

Every check passed: finite scores on 3 seeds by 5 folds; mean/mode equal to the B2 runs' (rel 1e-6); both variants of a table have the same test rows in every fold.

## 1. Calls

- **Primary, B2 − `strong`: NO COST DETECTED (LOW POWER), tables worse / none / better 0 / 3 / 1**
- **Secondary, B2 − `bar`: MIXED, tables worse / none / better 1 / 3 / 0**
- Quantity: (B2 − opponent) on `marf_60nan` minus the same on `marfctl_60nan`, `impute_score`, paired on (seed, fold); above 0 (worse), MAR costs B2 ground.
- Rule (amendment of 2026-12-23 02:07 GMT-3): supported, MAR costs ground, if worse on at least 2 tables and better on none; no cost detected (low power) if worse on none; mixed otherwise; there is no refuted.

## 2. The difference of differences per table (mean, Nadeau–Bengio 95% interval, NB 1/4)

| opponent | pendigits | letter | vehicle | biodeg |
|---|---|---|---|---|
| `strong` | -0.0093 [-0.0181, -0.0006] better | +0.0033 [-0.0030, +0.0095] none | -0.0384 [-0.1468, +0.0701] none | +0.0047 [-0.0506, +0.0600] none |
| `bar` | -0.0020 [-0.0126, +0.0085] none | +0.0082 [+0.0029, +0.0135] worse | +0.0201 [-0.0205, +0.0606] none | +0.0105 [-0.0451, +0.0660] none |
| `strong_live` | -0.0050 [-0.0217, +0.0117] none | -0.0281 [-0.0402, -0.0161] better | +0.0163 [-0.0456, +0.0783] none | -0.0025 [-0.0554, +0.0504] none |
| TabPFN v2 | -0.0093 [-0.0181, -0.0006] better | +0.0033 [-0.0030, +0.0095] none | -0.0384 [-0.1468, +0.0701] none | +0.0047 [-0.0506, +0.0600] none |
| tuned bar (oracle) | -0.0060 [-0.0162, +0.0042] none | +0.0078 [+0.0034, +0.0123] worse | +0.0200 [-0.0209, +0.0609] none | +0.0161 [-0.0379, +0.0700] none |
| tuned bar (masked) | -0.0051 [-0.0149, +0.0048] none | +0.0078 [+0.0025, +0.0131] worse | +0.0183 [-0.0184, +0.0549] none | +0.0133 [-0.0499, +0.0765] none |

## 3. Tables better / none / worse for B2 under MAR, by interval rule

Only NB 1/4 on `strong` and `bar` carries a call.

| opponent | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|
| `strong` | 1 / 3 / 0 | 1 / 3 / 0 | 1 / 2 / 1 |
| `bar` | 0 / 3 / 1 | 0 / 3 / 1 | 0 / 2 / 2 |
| `strong_live` | 1 / 3 / 0 | 1 / 3 / 0 | 1 / 3 / 0 |
| TabPFN v2 | 1 / 3 / 0 | 1 / 3 / 0 | 1 / 2 / 1 |
| tuned bar (oracle) | 0 / 3 / 1 | 0 / 3 / 1 | 1 / 1 / 2 |
| tuned bar (masked) | 0 / 3 / 1 | 0 / 3 / 1 | 1 / 1 / 2 |

## 4. `impute_score` on each side, with the member chosen per seed

| variant | B2 | `strong` | `bar` | `strong_live` | TabPFN v2 | tuned bar (oracle) | tuned bar (masked) |
|---|---|---|---|---|---|---|---|
| pendigits_marf_60nan | 0.3851 | 0.3550 (tabpfn, tabpfn, tabpfn) | 0.4120 (knn5, knn5, knn5) | 0.4800 (missforest, missforest, missforest) | 0.3550 | 0.4084 (hgb_tuned, lgbm_tuned, hgb_tuned) | 0.4093 (hgb_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked) |
| letter_marf_60nan | 0.5157 | 0.4884 (tabpfn, tabpfn, tabpfn) | 0.5386 (lgbm, lgbm, lgbm) | 0.6611 (missforest, missforest, missforest) | 0.4884 | 0.5255 (lgbm_tuned, lgbm_tuned, lgbm_tuned) | 0.5253 (lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked) |
| vehicle_marf_60nan | 0.4966 | 0.4547 (tabpfn, tabpfn, tabpfn) | 0.4967 (hgb, lgbm, lgbm) | 0.4772 (ice, ice, ice) | 0.4547 | 0.4956 (hgb_tuned, hgb_tuned, lgbm_tuned) | 0.4946 (hgb_tuned_masked, lgbm_tuned_masked, hgb_tuned_masked) |
| biodeg_marf_60nan | 0.6861 | 0.7087 (tabpfn, tabpfn, tabpfn) | 0.7116 (lgbm, lgbm, lgbm) | 0.7245 (missforest, missforest, missforest) | 0.7087 | 0.7085 (hgb_tuned, hgb_tuned, lgbm_tuned) | 0.7093 (hgb_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked) |
| pendigits_marfctl_60nan | 0.4055 | 0.3660 (tabpfn, tabpfn, tabpfn) | 0.4304 (hgb, lgbm, lgbm) | 0.4954 (missforest, missforest, missforest) | 0.3660 | 0.4228 (hgb_tuned, lgbm_tuned, hgb_tuned) | 0.4246 (hgb_tuned_masked, hgb_tuned_masked, hgb_tuned_masked) |
| letter_marfctl_60nan | 0.5234 | 0.4993 (tabpfn, tabpfn, tabpfn) | 0.5544 (lgbm, lgbm, lgbm) | 0.6407 (missforest, missforest, missforest) | 0.4993 | 0.5410 (lgbm_tuned, lgbm_tuned, lgbm_tuned) | 0.5408 (lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked) |
| vehicle_marfctl_60nan | 0.5479 | 0.4676 (tabpfn, tabpfn, tabpfn) | 0.5680 (hgb, hgb, lgbm) | 0.5448 (ice, missforest, ice) | 0.4676 | 0.5669 (hgb_tuned, lgbm_tuned, lgbm_tuned) | 0.5642 (hgb_tuned_masked, hgb_tuned_masked, hgb_tuned_masked) |
| biodeg_marfctl_60nan | 0.6787 | 0.7060 (tabpfn, tabpfn, tabpfn) | 0.7147 (lgbm, lgbm, hgb) | 0.7146 (missforest, missforest, missforest) | 0.7060 | 0.7172 (hgb_tuned, lgbm_tuned, hgb_tuned) | 0.7152 (lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked) |

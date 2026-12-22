# E240 · B2 on gas-drift, second read: MaCoDE, ReMasker (ticket 121)

Not a fresh table: the older decoder had already beaten TabPFN v2 (E210, E222) and the bar (E222) on it, and it was used for development, so a win was expected when it was chosen. Four variants of one table say nothing about other wide tables.

Gap = (A − B) / B of paired fold means (negative: A ahead); better / none / worse = variants whose Nadeau–Bengio 95% interval (15 fold pairs, test/train 1/4) says better / none / worse for A.

## 1. Coverage

- B2 (`e240-b2`): 12 / 12 cells ready, configuration as `configs/b2.json`. Not ready: none.
- MaCoDE: 12 / 12 items in. Mean/mode against B2's own, protocol flags and finite scores: every item passes.
- ReMasker: 12 / 12 items in. Mean/mode against B2's own, protocol flags and finite scores: every item passes.
- Every call has its 15 fold pairs on every variant.

## 2. Calls (impute_score, A = B2)

- **B2 against MaCoDE: SUPPORTED (B2 ahead)**, better / none / worse 4 / 0 / 0 of 4
- **B2 against ReMasker: SUPPORTED (B2 ahead)**, better / none / worse 3 / 1 / 0 of 4
- Rule (E236's tally, over 4 variants): supported if A is better on at least half and worse on at most one; refuted if worse on more than better; mixed otherwise. The first read's calls are not repeated here.

## 3. Beside, descriptive (no gate): median gap · better / none / worse

| B2 against | impute_score | MAE (z) | RMSE (z) | dist_score |
|---|---|---|---|---|
| MaCoDE | -32.0% · 4 / 0 / 0 | -4.2% · 2 / 2 / 0 | -32.1% · 4 / 0 / 0 | -26.3% · 3 / 1 / 0 |
| ReMasker | -20.3% · 3 / 1 / 0 | -22.8% · 2 / 1 / 1 | -20.3% · 3 / 1 / 0 | -42.5% · 3 / 1 / 0 |

## Per variant, impute_score: fold means (B2's gap to it, its Nadeau–Bengio call)

| variant | B2 | MaCoDE | ReMasker |
|---|---|---|---|
| gas-drift_20nan | 0.1526 | 0.2367 (-35.6%, better) | 0.3456 (-55.9%, better) |
| gas-drift_40nan | 0.1618 | 0.2445 (-33.8%, better) | 0.2315 (-30.1%, better) |
| gas-drift_60nan | 0.1726 | 0.2473 (-30.2%, better) | 0.1927 (-10.4%, better) |
| gas-drift_80nan | 0.2459 | 0.3292 (-25.3%, better) | 0.2359 (+4.2%, none) |

## Per variant, MAE (z): fold means (B2's gap to it, its Nadeau–Bengio call)

| variant | B2 | MaCoDE | ReMasker |
|---|---|---|---|
| gas-drift_20nan | 0.0520 | 0.0548 (-5.1%, better) | 0.1437 (-63.8%, better) |
| gas-drift_40nan | 0.0586 | 0.0606 (-3.3%, none) | 0.0952 (-38.4%, better) |
| gas-drift_60nan | 0.0740 | 0.0732 (+1.1%, none) | 0.0797 (-7.2%, none) |
| gas-drift_80nan | 0.1097 | 0.1243 (-11.8%, better) | 0.0962 (+14.1%, worse) |

## Per variant, RMSE (z): fold means (B2's gap to it, its Nadeau–Bengio call)

| variant | B2 | MaCoDE | ReMasker |
|---|---|---|---|
| gas-drift_20nan | 0.1532 | 0.2378 (-35.6%, better) | 0.3468 (-55.8%, better) |
| gas-drift_40nan | 0.1624 | 0.2457 (-33.9%, better) | 0.2325 (-30.1%, better) |
| gas-drift_60nan | 0.1731 | 0.2481 (-30.2%, better) | 0.1932 (-10.4%, better) |
| gas-drift_80nan | 0.2463 | 0.3298 (-25.3%, better) | 0.2363 (+4.3%, none) |

## Per variant, dist_score: fold means (B2's gap to it, its Nadeau–Bengio call)

| variant | B2 | MaCoDE | ReMasker |
|---|---|---|---|
| gas-drift_20nan | 0.0307 | 0.0443 (-30.7%, better) | 0.1463 (-79.0%, better) |
| gas-drift_40nan | 0.0282 | 0.0418 (-32.5%, better) | 0.0719 (-60.7%, better) |
| gas-drift_60nan | 0.0333 | 0.0426 (-21.8%, better) | 0.0440 (-24.2%, better) |
| gas-drift_80nan | 0.0472 | 0.0535 (-11.7%, none) | 0.0410 (+15.3%, none) |

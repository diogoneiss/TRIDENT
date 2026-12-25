# E272, E240 with TabPFN v3.5 in v2's place (ticket 138)

Reader at `4c91cac`, seeds 7001 to 7003.

Each study's own measure, comparison and rule. Both versions are read on the same variants; v3.5 has no cap on rows or classes, so a difference mixes the model and the caps where v2's 10,000 rows bind (`letter`, `gas-drift`, `mimic-wide`). A robustness check of the study's conclusion, not new evidence for it.

- v3.5 items: 12 of 12 whole. FAILED: none.
- Left out of both versions: none.

## Stands or changes

**CHANGES**: 0 of 1 lines keep their call (or their Nadeau-Bengio 1/4 word, where the study makes no call). Lines TabPFN does not enter are not listed, except E261's P1 and P3, which cannot move.

| study | line | TabPFN v2 | TabPFN v3.5 | result |
|---|---|---|---|---|
| E240 | B2 against TabPFN | SUPPORTED (B2 ahead); better / none / worse 4 / 0 / 0 of 4 | REFUTED (B2 behind); better / none / worse 0 / 2 / 2 of 4 | **changes** |

## E240, `gas-drift` under MCAR: v3.5's tables, by the study's own reader (v2's: `docs/reports/e240-gas-drift-tabpfn-classics.md`)

### 3. Beside, descriptive (no gate): median gap · better / none / worse

| B2 against | impute_score | MAE (z) | RMSE (z) | dist_score |
|---|---|---|---|---|
| the bar | -26.3% · 4 / 0 / 0 | -7.7% · 2 / 2 / 0 | -26.3% · 4 / 0 / 0 | - |
| missForest | -9.8% · 2 / 2 / 0 | +27.1% · 1 / 1 / 2 | -9.9% · 2 / 2 / 0 | - |
| strong_live | -9.8% · 2 / 2 / 0 | +27.1% · 1 / 1 / 2 | -9.9% · 2 / 2 / 0 | - |
| TabPFN v3.5 | +9.4% · 0 / 2 / 2 | +92.2% · 0 / 0 / 4 | +9.4% · 0 / 2 / 2 | +93.2% · 0 / 0 / 4 |
| mean_mode | -83.3% · 4 / 0 / 0 | -90.7% · 4 / 0 / 0 | -83.3% · 4 / 0 / 0 | - |
| kNN5 | -26.4% · 4 / 0 / 0 | -0.5% · 1 / 3 / 0 | -26.4% · 4 / 0 / 0 | - |
| kNN10 | -34.3% · 4 / 0 / 0 | -15.0% · 4 / 0 / 0 | -34.3% · 4 / 0 / 0 | - |
| HGB | -30.4% · 4 / 0 / 0 | -32.8% · 4 / 0 / 0 | -30.4% · 4 / 0 / 0 | - |
| LightGBM (`lgbm`) | -30.2% · 4 / 0 / 0 | -32.4% · 4 / 0 / 0 | -30.3% · 4 / 0 / 0 | - |
| ICE | -24.8% · 3 / 1 / 0 | -30.1% · 3 / 0 / 1 | -24.8% · 3 / 1 / 0 | - |
| softImpute | -45.4% · 4 / 0 / 0 | -60.1% · 4 / 0 / 0 | -45.4% · 4 / 0 / 0 | - |
| condexp | -42.7% · 4 / 0 / 0 | -56.0% · 4 / 0 / 0 | -42.7% · 4 / 0 / 0 | - |

The live baselines export no fills in these runs, so only TabPFN v3.5 has a dist_score to compare. The bar and strong_live are chosen per run on its impute_score; their MAE and RMSE come from that same baseline.

### Per variant, impute_score: fold means (B2's gap to it, its Nadeau–Bengio call)

| variant | B2 | the bar | missForest | strong_live | TabPFN v3.5 | mean_mode | kNN5 | kNN10 | HGB | LightGBM (`lgbm`) | ICE | softImpute | condexp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gas-drift_20nan | 0.1526 | 0.1692 (-9.8%, better) | 0.1517 (+0.6%, none) | 0.1517 (+0.6%, none) | 0.1247 (+22.4%, worse) | 1.0000 (-84.7%, better) | 0.1895 (-19.5%, better) | 0.2084 (-26.8%, better) | 0.1711 (-10.8%, better) | 0.1692 (-9.8%, better) | 0.1551 (-1.6%, none) | 0.3115 (-51.0%, better) | 0.1930 (-20.9%, better) |
| gas-drift_40nan | 0.1618 | 0.2102 (-23.0%, better) | 0.1714 (-5.6%, none) | 0.1714 (-5.6%, none) | 0.1531 (+5.7%, none) | 1.0000 (-83.8%, better) | 0.2109 (-23.3%, better) | 0.2384 (-32.1%, better) | 0.2140 (-24.4%, better) | 0.2126 (-23.9%, better) | 0.1898 (-14.7%, better) | 0.2707 (-40.2%, better) | 0.3051 (-46.9%, better) |
| gas-drift_60nan | 0.1726 | 0.2449 (-29.5%, better) | 0.2010 (-14.1%, better) | 0.2010 (-14.1%, better) | 0.1526 (+13.1%, worse) | 1.0000 (-82.7%, better) | 0.2449 (-29.5%, better) | 0.2715 (-36.4%, better) | 0.2717 (-36.5%, better) | 0.2722 (-36.6%, better) | 0.2651 (-34.9%, better) | 0.2393 (-27.9%, better) | 0.3367 (-48.7%, better) |
| gas-drift_80nan | 0.2459 | 0.4357 (-43.6%, better) | 0.4068 (-39.6%, better) | 0.3995 (-38.5%, better) | 0.2479 (-0.8%, none) | 1.0000 (-75.4%, better) | 0.6303 (-61.0%, better) | 0.5882 (-58.2%, better) | 0.4357 (-43.6%, better) | 0.4359 (-43.6%, better) | 0.7749 (-68.3%, better) | 0.4985 (-50.7%, better) | 0.3995 (-38.5%, better) |

### Per variant, MAE (z): fold means (B2's gap to it, its Nadeau–Bengio call)

| variant | B2 | the bar | missForest | strong_live | TabPFN v3.5 | mean_mode | kNN5 | kNN10 | HGB | LightGBM (`lgbm`) | ICE | softImpute | condexp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gas-drift_20nan | 0.0520 | 0.0545 (-4.6%, better) | 0.0337 (+54.2%, worse) | 0.0337 (+54.2%, worse) | 0.0247 (+110.7%, worse) | 0.7102 (-92.7%, better) | 0.0521 (-0.2%, none) | 0.0601 (-13.5%, better) | 0.0549 (-5.3%, better) | 0.0545 (-4.6%, better) | 0.0492 (+5.6%, worse) | 0.1681 (-69.1%, better) | 0.0851 (-38.9%, better) |
| gas-drift_40nan | 0.0586 | 0.0657 (-10.8%, none) | 0.0410 (+42.9%, worse) | 0.0410 (+42.9%, worse) | 0.0294 (+99.3%, worse) | 0.7119 (-91.8%, better) | 0.0591 (-0.9%, none) | 0.0689 (-15.0%, better) | 0.0797 (-26.5%, better) | 0.0789 (-25.7%, better) | 0.0715 (-18.1%, better) | 0.1421 (-58.8%, better) | 0.1614 (-63.7%, better) |
| gas-drift_60nan | 0.0740 | 0.0741 (-0.1%, none) | 0.0665 (+11.3%, none) | 0.0665 (+11.3%, none) | 0.0400 (+85.0%, worse) | 0.7116 (-89.6%, better) | 0.0741 (-0.1%, none) | 0.0870 (-15.0%, better) | 0.1214 (-39.1%, better) | 0.1215 (-39.1%, better) | 0.1279 (-42.2%, better) | 0.1181 (-37.3%, better) | 0.1880 (-60.6%, better) |
| gas-drift_80nan | 0.1097 | 0.2230 (-50.8%, better) | 0.2009 (-45.4%, better) | 0.2259 (-51.4%, better) | 0.0862 (+27.3%, worse) | 0.7115 (-84.6%, better) | 0.3379 (-67.5%, better) | 0.3071 (-64.3%, better) | 0.2231 (-50.8%, better) | 0.2228 (-50.8%, better) | 0.4860 (-77.4%, better) | 0.2845 (-61.4%, better) | 0.2259 (-51.4%, better) |

### Per variant, RMSE (z): fold means (B2's gap to it, its Nadeau–Bengio call)

| variant | B2 | the bar | missForest | strong_live | TabPFN v3.5 | mean_mode | kNN5 | kNN10 | HGB | LightGBM (`lgbm`) | ICE | softImpute | condexp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gas-drift_20nan | 0.1532 | 0.1700 (-9.8%, better) | 0.1524 (+0.6%, none) | 0.1524 (+0.6%, none) | 0.1252 (+22.4%, worse) | 1.0030 (-84.7%, better) | 0.1903 (-19.5%, better) | 0.2092 (-26.7%, better) | 0.1719 (-10.8%, better) | 0.1700 (-9.8%, better) | 0.1556 (-1.5%, none) | 0.3125 (-51.0%, better) | 0.1937 (-20.9%, better) |
| gas-drift_40nan | 0.1624 | 0.2112 (-23.1%, better) | 0.1721 (-5.6%, none) | 0.1721 (-5.6%, none) | 0.1536 (+5.8%, none) | 1.0046 (-83.8%, better) | 0.2119 (-23.3%, better) | 0.2395 (-32.2%, better) | 0.2149 (-24.4%, better) | 0.2136 (-23.9%, better) | 0.1905 (-14.7%, better) | 0.2718 (-40.2%, better) | 0.3063 (-47.0%, better) |
| gas-drift_60nan | 0.1731 | 0.2456 (-29.5%, better) | 0.2015 (-14.1%, better) | 0.2015 (-14.1%, better) | 0.1530 (+13.1%, worse) | 1.0024 (-82.7%, better) | 0.2456 (-29.5%, better) | 0.2723 (-36.4%, better) | 0.2724 (-36.5%, better) | 0.2730 (-36.6%, better) | 0.2658 (-34.9%, better) | 0.2399 (-27.9%, better) | 0.3374 (-48.7%, better) |
| gas-drift_80nan | 0.2463 | 0.4364 (-43.6%, better) | 0.4075 (-39.6%, better) | 0.4000 (-38.4%, better) | 0.2483 (-0.8%, none) | 1.0014 (-75.4%, better) | 0.6312 (-61.0%, better) | 0.5890 (-58.2%, better) | 0.4364 (-43.6%, better) | 0.4366 (-43.6%, better) | 0.7761 (-68.3%, better) | 0.4991 (-50.7%, better) | 0.4000 (-38.4%, better) |

### Per variant, dist_score: fold means (B2's gap to it, its Nadeau–Bengio call)

| variant | B2 | TabPFN v3.5 |
|---|---|---|
| gas-drift_20nan | 0.0307 | 0.0157 (+94.9%, worse) |
| gas-drift_40nan | 0.0282 | 0.0147 (+91.5%, worse) |
| gas-drift_60nan | 0.0333 | 0.0165 (+101.7%, worse) |
| gas-drift_80nan | 0.0472 | 0.0301 (+57.1%, worse) |

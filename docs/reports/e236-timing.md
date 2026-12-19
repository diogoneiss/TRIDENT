# E236 timing pass (descriptive, no call)

Computed with `uv run --python 3.11 python -B scripts/explore/e236_timing.py > docs/reports/e236-timing.md` from `/scratch/diogoneiss/explore/e236-timing/` (`scripts/explore/timing_cell.py`). Block 2's four tables at 60nan, seed 7001, five folds each, one process at a time on card 0 of medusa1 (RTX 5090), 2026-12-19 00:34–05:07 GMT-3. `exclusive` = no other process on card 0 at any poll of the item (start, every 30 s, end). Host condition (ticket 118, amendment of 2026-12-19 00:57 GMT-3): from 00:57 GMT-3, E237's cells ran on card 1 beside the pass; the first item (B2, `pendigits_60nan`) and most of the second ran with the host otherwise idle.

Each value is the arm's median fold in seconds. `fit_seconds`: TRIDENT's pre-training plus decoder training to the kept checkpoint (`pretrain_seconds` + `decode_train_seconds`, each its own median), TabPFN v2's fit (storing its context), ReMasker's training. `impute_seconds`: producing the fills for the scored test cells alone (TRIDENT: the forward passes with the kept model loaded; TabPFN v2 and ReMasker: their predict step). `impute_window_seconds`: TRIDENT's wider window, the upper end of its inference bracket. Every clock read is synchronised (`torch.cuda.synchronize()`).

## Per item

| arm | table | fit_seconds | pretrain_seconds | decode_train_seconds | impute_seconds | impute_window_seconds | total_seconds | exclusive |
|---|---|---|---|---|---|---|---|---|
| v1 | vehicle_60nan | 12.0 | 4.4 | 7.7 | 0.0035 | 0.0249 | 12.0 | true |
| B2 | vehicle_60nan | 12.2 | 0.0129 | 12.1 | 0.0036 | 0.0248 | 12.2 | true |
| v2 | vehicle_60nan | 11.1 | 4.1 | 7.1 | 0.0034 | 0.0240 | 11.1 | true |
| TabPFN v2 | vehicle_60nan | 1.8 | — | — | 1.5 | — | 3.3 | true |
| ReMasker | vehicle_60nan | 61.6 | — | — | 0.0062 | — | 61.6 | true |
| v1 | biodeg_60nan | 18.6 | 5.8 | 11.4 | 0.0066 | 0.0525 | 18.6 | true |
| B2 | biodeg_60nan | 18.8 | 0.0257 | 18.2 | 0.0062 | 0.0515 | 18.8 | true |
| v2 | biodeg_60nan | 16.1 | 5.2 | 10.4 | 0.0059 | 0.0499 | 16.1 | true |
| TabPFN v2 | biodeg_60nan | 7.1 | — | — | 4.0 | — | 11.0 | true |
| ReMasker | biodeg_60nan | 75.0 | — | — | 0.0074 | — | 75.0 | true |
| v1 | pendigits_60nan | 115.7 | 43.1 | 72.9 | 0.0044 | 0.0987 | 115.8 | true |
| B2 | pendigits_60nan | 107.9 | 0.0298 | 107.8 | 0.0039 | 0.0886 | 107.9 | true |
| v2 | pendigits_60nan | 105.2 | 40.1 | 65.7 | 0.0045 | 0.0980 | 105.2 | true |
| TabPFN v2 | pendigits_60nan | 3.6 | — | — | 4.8 | — | 8.5 | true |
| ReMasker | pendigits_60nan | 740.8 | — | — | 0.0122 | — | 740.9 | true |
| v1 | letter_60nan | 195.2 | 73.3 | 121.7 | 0.0072 | 0.1588 | 195.2 | true |
| B2 | letter_60nan | 193.8 | 0.0451 | 193.2 | 0.0071 | 0.1519 | 193.8 | true |
| v2 | letter_60nan | 175.6 | 64.6 | 111.0 | 0.0073 | 0.1594 | 175.6 | true |
| TabPFN v2 | letter_60nan | 5.9 | — | — | 10.9 | — | 16.7 | true |
| ReMasker | letter_60nan | 1347.3 | — | — | 0.0171 | — | 1347.3 | true |

## Training cost (ratio of median `fit_seconds`)

| table | B2 / v1 | v2 / v1 | B2 / v2 | ReMasker / B2 |
|---|---|---|---|---|
| vehicle_60nan | 1.01× | 0.92× | 1.09× | 5.07× |
| biodeg_60nan | 1.01× | 0.87× | 1.17× | 3.99× |
| pendigits_60nan | 0.93× | 0.91× | 1.03× | 6.87× |
| letter_60nan | 0.99× | 0.90× | 1.10× | 6.95× |

## Inference cost (ratio of median `impute_seconds` to B2's)

| table | TabPFN v2 / B2 forward | TabPFN v2 / B2 window | ReMasker / B2 forward | ReMasker / B2 window | TabPFN v2 total / B2 total |
|---|---|---|---|---|---|
| vehicle_60nan | 418.73× | 60.13× | 1.74× | 0.25× | 0.27× |
| biodeg_60nan | 642.07× | 77.37× | 1.19× | 0.14× | 0.59× |
| pendigits_60nan | 1231.64× | 54.71× | 3.09× | 0.14× | 0.08× |
| letter_60nan | 1531.94× | 71.50× | 2.41× | 0.11× | 0.09× |

TabPFN v2 has no training: its `total_seconds` (fit + predict) against B2's (training + imputing) is the cost of imputing one table from scratch.

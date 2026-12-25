# 138: the studies against TabPFN v2, repeated with v3.5 (E272)

- **Status:** registered 2026-12-25 GMT-3, before any item ran. The user asked for v2's experiments to be repeated with v3.5.
- **Why:** E270 made v3.5 the article's upper reference, and several mechanism studies still rest on v2 alone.
- **Disclosed:** B2's and v2's scores in all of these were read before. E270 read v3.5 on MCAR, MAR, self-masking and censoring at 60nan, so the direction here is half known.

## Items: 210, seeds 7001 to 7003

| Study | Items | What | Its own rule |
|---|---|---|---|
| E240 | 12 | `gas-drift`, MCAR 20 to 80nan | E236's tally rule |
| E236 block 4, E247 | 36 | MIMIC: `trand` and `mcar` patterns; `natural` and `tmatch` with 20% extra context gaps | descriptive, `tmatch − trand` and `trand − mcar` |
| E249, E263 | 84 | `marfctl` at 20 and 60nan, MAR's rate-matched control | cost of MAR, MAR minus control |
| E250 | 12 | `probit_80nan`, four tables | tally rule |
| E251 | 15 | `biodeg` slopes, `probit_20nan` | rank of the signed bias |
| E261 | 51 | `censor` 20 and 40nan, `letter` and `pendigits` at 60nan, `censorq25` and its control, five tables | P1 to P3 |
| E263, E264 | 0 beyond the above | `marf`, `probit` and `censor` at 60nan are E270's | |

`kc2` and `spambase` are left out: exploration tables.

## Rule

- Each study is read with its own reader's measure, comparison and rule, v3.5's columns in v2's place, once, when its items are whole. The result is *stands* or *changes*, beside the original.
- Nothing pools the studies, and no Holm family is added to theirs. The article cites them as robustness of a conclusion, not as new evidence for it.
- v3.5 runs as in E270: this repository's column-wise wrapper, 8 estimators, no row or class cap. A difference from v2 mixes the model and the caps wherever v2's 10,000 rows bind (`letter`, `gas-drift`, `mimic-wide`).
- An item left out or FAILED is named, and its study is read without that variant.

## Expected

*Stands* for every conclusion on a mechanism's cost. B2's calls against TabPFN: worse under MAR's control and `gas-drift`, open under `probit_80nan` and censoring, where v3.5 was behind v2 at 60nan.

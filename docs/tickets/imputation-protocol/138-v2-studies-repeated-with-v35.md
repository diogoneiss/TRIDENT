# 138: the studies against TabPFN v2, repeated with v3.5 (E272)

- **Status:** done, each study read once on 2026-12-25 between 09:27 and 09:42 GMT-3: **E249/E263 and E261 stand; E240, E236 block 4 with E247, E250 and E251 change.** Registered 2026-12-25 GMT-3, before any item ran. The user asked for v2's experiments to be repeated with v3.5.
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

## Amendment, 2026-12-25 09:27 GMT-3, before any score was read

An independent review ran the reader on the real files without showing any v3.5 score, and found cases this ticket left open:

- **Stands or changes, line by line.** A line *stands* when its call is the same word with v3.5 as with v2; where the study makes no call, its Nadeau-Bengio 1/4 word is compared. A study *stands* only when every line does. A gap whose sign turns while the word stays "none" stands, with both numbers shown.
- **v2 is read again beside v3.5,** by the same code and on the same variants. The published result is quoted where it differs.
- **E251:** the slopes are read with `kc2` and `spambase` left out, for v2 too. Its rule ranks the size of the bias, so a bias that only turns sign stands. Four of its lines (`biodeg` at each slope) are not in the published ranking and say so.
- **E263:** only its cost of MAR is read here, with E249. **E264 has no read of its own:** its `marf`, `probit` and `censor` items at 60nan were read in E270.
- **MAR's control** (`marfctl`) enters only as the cost of MAR. The expected "B2 worse under MAR's control" gets no call.
- **E261's P1 and P3** do not involve TabPFN and cannot move; the page says so.
- **State of the data:** 210 of 210 items whole, none FAILED. No score opened.
- **Reader:** `scripts/explore/e272_read.py`, committed with this amendment. One page per study, each read once.

## Outcome, 2026-12-25 09:42 GMT-3

210 of 210 items, none left out. Reports: `docs/reports/e272-*-v35.md`, reader at `4c91cac`.

| Study | Result | Lines that keep their call | B2 against TabPFN on `impute_score`, v2 to v3.5 |
|---|---|---|---|
| E240, `gas-drift` | **changes** | 0 of 1 | 4 / 0 / 0 to 0 / 2 / 2; +9.4% with v3.5 |
| E236 block 4 and E247, MIMIC | **changes** | 14 of 27 | plain context, 6 variants: 4 / 2 / 0 to 1 / 2 / 3 |
| E249 and E263, cost of MAR | **stands** | 3 of 3 | not compared; no cost detected with either |
| E250, self-masking at 80nan | **changes** | 0 of 1 | 2 / 2 / 0 to 0 / 0 / 4; +2.8% |
| E251, bias | **changes** | 1 of 8 | `probit_20nan`: none on both to worse on both, +17.7% and +44.0% |
| E261, censoring | **stands** | 4 of 4 | 0 / 1 / 7 to 1 / 3 / 4 |

- **Every variant where B2 led v2 in these studies is lost with v3.5, but one:** `mimic-wide_natural` with a plain context, -1.2%, and there v3.5 with 20% extra context gaps is ahead of B2 by 3.2%. One new lead appears, in E261: B2 is ahead on `wall-robot-navigation_censor_60nan` by 0.3%.
- **`gas-drift`:** B2 stays ahead of the classical bar at the four rates, and v3.5 is ahead of B2 at 20 and 60nan. At 80nan they are level (-0.8%).
- **What stands on MIMIC is the pattern's effect:** from uniform to real gap patterns, B2 loses less than TabPFN on `cardio` and `wide`, with v3.5 as with v2 (-0.0385 and -0.0239, from -0.0768 and -0.0512). It narrows the gap and does not turn the order.
- **Extra gaps in the context** still help v3.5 on `mimic-wide` (-0.0090) and no longer on `cardio` (+0.0006).
- **Bias under self-masking:** B2's shift was level with v2's and is larger than v3.5's on `biodeg` at 60nan for three of four slopes.
- **Expected and seen:** the cost of MAR stands, B2 is worse on `gas-drift`. Expected and not seen: "stands for every conclusion on a mechanism's cost", since E251's ranks change.
- **Limits:** where v2's caps bind (`letter`, `gas-drift`, `mimic-wide`), the change mixes the model and the caps. The three MIMIC tables are one hospital, and two share patients.
- **For the article:** "on clinical gaps the order inverts" and "B2 leads at 80nan under self-masking" hold against v2 only.

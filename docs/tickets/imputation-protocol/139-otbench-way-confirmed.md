# 139: OTBench's way to impute with TabPFN v3.5, on the confirmation tables (E273)

- **Status:** done, read once on 2026-12-25 08:31 GMT-3: **OTBench's way is behind ours on `impute_score`, general; no call on `sw_score`, nor for B2 against it.** Registered 2026-12-25 GMT-3, before any arm of E271 or of this was scored against another. The user asked for a large line of work on v3.5 that also compares ways to use it.
- **Why:** E271 looks on exploration tables with one seed. The article needs to know whether its calls involving TabPFN depend on this repository's wrapper.
- **Disclosed:** `e8_alone_mean` is E270's arm: its scores on these variants, and B2's, were read there.

## Design

- **Arms (ticket 137's names):** `e8_alone_mean`, `e8_alone_median`, `e1_alone_mean`, `e1_alone_near_1` to `_3`, `e1_fed_mean`, `e1_fed_near_1` to `_3`. The three draws' scores are averaged, never their fills.
- **Variants:** E270's stages 1 to 3: 48 of Block 1 and 32 of X37 at MCAR 20 to 80nan, and 52 under MAR, self-masking and censoring. Seeds 7001 to 7003, 396 items.
- **P1:** `e1_fed_near` (OTBench's way) against `e8_alone_mean` (ours), `impute_score`. **P2:** the same, `sw_score`. **P3:** B2 against `e1_fed_near`, `impute_score`.
- **Test:** on Block 1's MCAR variants, and again on X37's: each table's mean relative gap over its rates (`e236_read.across`; written "median" until 2026-12-25 02:07 GMT-3, corrected before any item ran), two-sided Wilcoxon over tables, Holm over the three. A direction is general only when both sets call it, the same way.
- **Descriptive:** the steps of ticket 137, MAE, macro-F1, `dist_score`, and the 52 mechanism variants by E236's tally rule.
- **Checks:** `e8_alone_mean` gives E270's fills (numbers' p99 gap at most 0.05, classes at least 99.5% equal), or the item is named and left out.
- **Read once,** when every item is whole or FAILED.

A sampled fill loses to the mean on `impute_score` by construction, so P1 alone says little of the sampler's quality; P2 is there for that.

## Amendment, 2026-12-25 08:25 GMT-3, before any score was read

An independent review of the reader found cases this ticket left open. They are settled as E270 settled them:

- **An item left out takes its variant with it.** A variant counts only with its three seeds.
- **A call needs every table of its set and most of its variants:** 12 tables and 44 of 48 variants on Block 1, 8 and 30 of 32 on X37. Otherwise it is *not evaluable*.
- **The 52 variants under a mechanism** get E236's tally per mechanism and over all of them. Neither is a general claim.
- **State of the data:** 396 of 396 items whole, none FAILED (03:40 to 06:00). No score opened.
- **Reader:** `scripts/explore/e273_read.py`, committed with this amendment.
- **Beside P2, no call:** `sw_score` against the shuffled truth, since a lead on it can be had without knowing the row (E269).

## Outcome, 2026-12-25 08:31 GMT-3

396 of 396 items, 132 of 132 variants, none left out. Report: `docs/reports/e273-otbench-way-confirmed.md`, reader at `e85c039`. A first launch stopped on a missing table file in the reading worktree, before printing anything.

| | Block 1 (12 tables) | X37 (8 tables) | general |
|---|---|---|---|
| P1, OTBench's way against ours, `impute_score` | +22.2%, 0 / 11 / 37, Holm p 0.0015 | +21.8%, 0 / 5 / 27, 0.023 | yes, behind |
| P2, the same, `sw_score` | +7.0%, 18 / 10 / 20, 0.85 | +0.7%, 12 / 9 / 11, 0.84 | no call |
| P3, B2 against OTBench's way, `impute_score` | -11.4%, 31 / 12 / 5, 0.22 | -17.0%, 23 / 6 / 3, 0.16 | no call |

- **The wrapper does matter to B2's call.** B2 is behind v3.5 used our way (0 / 4 / 44 on Block 1) and is not separated from v3.5 used OTBench's way. Our wrapper is the one that favours TabPFN on cell error, so the article's comparison does not hold it back.
- **The step that costs is the near-zero temperature sample:** +22.0% on Block 1 and +22.2% on X37 against the mean from the same single estimator. One estimator against eight is +0.1% and +0.4%; feeding earlier fills +0.6% and +0.9%.
- **That sample is near the mode, and buys no distribution:** no call on `sw_score`.
- **Censoring is the exception:** on 8 variants at 60nan OTBench's way is ahead on both scores (4 / 4 / 0 and 8 / 0 / 0). Under MAR and self-masking it is behind on `impute_score`.
- **Beside, no call:** the median beats the mean on MAE by 1.6 and 3.2% and costs 0.3 and 1.3% of `impute_score`.
- **Expected and seen:** P1. The hypothesis left `sw_score` open; it stays open.

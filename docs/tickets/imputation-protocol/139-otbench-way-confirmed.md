# 139: OTBench's way to impute with TabPFN v3.5, on the confirmation tables (E273)

- **Status:** registered 2026-12-25 GMT-3, before any arm of E271 or of this was scored against another. The user asked for a large line of work on v3.5 that also compares ways to use it.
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

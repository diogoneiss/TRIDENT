# 145: the signed bias of TabPFN v3.5 under MNAR, on the article's eight tables (E279)

- **Status:** registered 2026-12-25 GMT-3, before any bias below was computed. The user asked for it.
- **Why:** the article reads the signed bias of 16 imputers under self-masking and censoring (E264), with TabPFN v2 only. For v3.5 there are six pairs of `biodeg` and `vehicle` (E272's E251).
- **Disclosed:** v3.5's `impute_score`, MAE, `dist_score` and `sw_score` on these fills were read (E270, stage 3), and the bias of every other method was read (E264). v3.5 is ahead of B2 on cells under self-masking (7 / 1 / 0), so a smaller bias there is likely.

## Design

- **Fills:** stored, no model runs. Block 1's 8 numerical tables, `probit_60nan` and `censor_60nan`, seeds 7001 to 7003: 48 items of v3.5.
- **Measure:** E264's own code and unit. Fill minus truth on the hidden cells, averaged within a column, over the column's standard deviation in the complete training rows, positive toward the observed side, averaged over the columns the mechanism touches.
- **Tables:** every method's mean per table, ranked by the size of the mean over tables. Then the absolute bias of v3.5 minus that of v2, B2, HGB, HyperImpute and not-MIWAE, paired by fold, with the Nadeau-Bengio 95% interval at 1/4 and the count smaller / none / larger.
- **Descriptive, no call.** Everything is reported.
- **Checks:** E264's on every fill. The other methods' bias equal with v2's and with v3.5's files in place, and equal to E264's published means.
- **Read once,** with `scripts/explore/e279_bias.py`, committed with this ticket.

## Expected

Under self-masking v3.5 has the smallest bias, or is level with HyperImpute, and still fills below the truth on all eight tables. Under censoring it is level with v2, far behind not-MIWAE.

## Amendment 2026-12-25 12:06 GMT-3

The first read stopped at the coverage check and printed no bias: the linked copy of the data left out v2's MCAR records, which E264's coverage asks for and the bias does not use. They are linked now; nothing else changed.

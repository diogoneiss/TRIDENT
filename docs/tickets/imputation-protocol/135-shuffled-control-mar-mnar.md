# 135: the shuffled-truth control under MAR and MNAR (E269)

- **Status:** registered 2026-12-24 GMT-3, before any of the control's scores on these variants was opened. Read the same day at 20:07 GMT-3.
- **Why:** the article draft's reviewer asked for it (X42), and the user approved it on 2026-12-24. E243 has the control on Blocks 1 to 3: MCAR, and MAR and MNAR on Block 3's four tables only. The Wiki's own text for X42 is not on medusa1, so the rules below are the agent's.
- **Descriptive, no call.** B2's, TabPFN v2's and missForest's `sw_score` on these variants were read in E263 and E264. No default changes on its account. Nothing is trained: CPU only.

## Design

- **Control (E182):** each column's truths permuted among its own scored cells of the fold, `rng [seed, fold, 1]`. Every column's distribution is right and every row is wrong.
- **Variants:** E263's MAR and its rate-matched MCAR control (`marf`, `marfctl`, 20 and 60nan, 12 tables), E264's self-masking and censoring at 60nan (8 numerical tables), and those eight at MCAR 60nan beside. Seeds 7001 to 7003, 216 runs, the ones E263 and E264 read.
- **Scores:** the control's `dist_score`, `impute_score` and `sw_score`; `sw_score` of B2, TabPFN v2 and missForest beside.
- **Floor:** `sw_score` sees the rows on a variant when the control's mean reaches 0.10 (E182). Below it the score is blind to rows there: a low `sw_score` on that variant then speaks of the marginals only. It is no finding against any imputer.
- **Reported per level:** medians over variants; variants at or above the floor; each imputer against the control (relative gap, Nadeau–Bengio tally at 1/4); the control on each mechanism against MCAR on the same tables (median gap, Wilcoxon, uncorrected).
- **An imputer behind the control** on `sw_score` means the marginals weigh more there than the rows' structure, not that its fills are worse than a shuffle: `impute_score` says that.
- **No ratio:** a fold whose mean/mode distance is 0 is left out and counted. *Moved*, the share of scored cells whose value the permutation changed, shows where ties make the control the truth itself.

## Expected

- `dist_score` near 0 at every level. `impute_score` above 1 under MCAR and MAR; under MNAR it can fall below 1, since a shuffled value stays in the hidden tail and the mean/mode fill sits outside it.
- MAR like its matched MCAR.
- Censoring hides one tail of each column, far from the mean the mean/mode fill uses. The shuffled values stay in that tail, so the control should fall well below its MCAR level there, and under the floor on some tables. Self-masking the same, less so.

## Outcome (2026-12-24 20:07 GMT-3, [report](../../reports/e269-shuffled-control.md))

216 of 216 runs, no fold left out.

- **`dist_score` cannot see the rows:** the control scores 0.000 at every level, while its `impute_score` is 1.28 to 1.41 (0.77 under censoring), worse than mean/mode. It must never be reported alone as fidelity.
- **`sw_score` sees the rows, less as the mechanism hides a tail.** The control's median is 0.77 and 0.49 under MAR at 20 and 60nan (matched MCAR 0.83 and 0.49), 0.39 under self-masking and 0.13 under censoring; MCAR on the MNAR tables, 0.53.
  All variants reach the floor but `climate-model-simulation-crashes_censor_60nan`.
- **`sw_score` still ranks the shuffle ahead of real imputers on half the tables.** At every MAR and matched MCAR level the control beats B2 on the same six: `splice`, `churn`, `climate-model-simulation-crashes`, `cmc`, `diabetes`, `tic-tac-toe`. TabPFN v2 is behind it on 6 tables at each of those levels and missForest on 5 to 7.
  On all of them B2's `impute_score` is better than the control's. The table decides this, not MAR.
- **Under censoring it beats all three on 8 of 8** (`sw_score` 0.13 against 0.96 to 0.97), and beats B2's `impute_score` on 5 of 8: the imputers stay in the observed range and miss the hidden tail. That is their failure, not only the score's: any fill that knew the tail would do better.
- **Expected and seen:** all but one point. MAR is not quite its matched MCAR: the control is 5 and 7% lower (p 0.043 and 0.0005, uncorrected).
- **For the article:** report `sw_score` and `dist_score` beside `impute_score`, never in its place, and print the control's line.

## To run

`TRIDENT_DATASETS_ROOT=/scratch/diogoneiss/trident-data python -B scripts/explore/e269_read.py coverage | read | selftest`

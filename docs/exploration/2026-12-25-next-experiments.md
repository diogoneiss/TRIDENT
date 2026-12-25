# What to run next (proposals of 2026-12-25, none registered)

Ordered by value to the article, then novelty. Written after E270 stage 4, E273 and E275 were read, and checked again after E272 (09:42 GMT-3), which did not change the order. E274 is not read. GPU-hours are estimates from past logs.

| # | question | what runs | GPU-h | novelty |
|---|---|---|---|---|
| 1 | Does the order by `sw_score` belong to the method, or to filling with a mean? | A draw beside the mean for B2, MaCoDE, HGB and missForest (v3.5 has both, E275), Block 1, MCAR 20 and 60nan, 3 seeds, shuffled truth beside, E268's classifiers | ~2 (72 MaCoDE refits), rest CPU | high |
| 2 | Is there a fill between mean and draw that keeps most of both? | Mixes of v3.5's stored mean and draws, and the mean mapped to the training quantiles; exploration tables first | 0 to 1 | high |
| 3 | Do the downstream conclusions hold at 40 and 80nan and on MIMIC? | E268's procedure on stored fills, 81 units, with v3.5's mean | 0 | low |
| 4 | Would another draw of the gaps change the order? | Two new draws of Block 1's gaps at MCAR and MAR 60nan, one seed: B2, v3.5, HGB, missForest | ~8 | low |
| 5 | Does the clinical result hold in a second source? | One eICU cohort: natural, transplanted and uniform gaps, 3 seeds | ~5, plus building the cohort | medium |
| 6 | Can B2 learn a distribution? | B2 with an energy-score head, exploration tables, seed 11 | ~20, new code | high |
| 7 | Is the table-size effect real? | Training rows capped at 500, 2,000 and 8,000 on 4 large tables, B2 against v3.5 | ~8 | low |

- **1 comes first because of E275:** B2 loses to v3.5's draw on `sw_score`, but it fills with a mean, so that comparison does not say which model is better.
- **Limit of 1:** B2's draws would add residuals of its hidden observed cells. In fold 1, seed 7001, the median column has 5 of them on `wdbc_60nan` and 6 on `climate-model-simulation-crashes_60nan`, against 60 on `churn_60nan`. The ticket must fix how small pools are handled before any score.
- **2 on the exploration tables, one seed, 13 of 18 variants (probe, not a result):** half-way between mean and draw cost 2.6% of `impute_score` and gained 25% of `sw_score`; the quantile map cost 12% and gained 43%.
- **Ready for the cluster without new model code:** 4. 1 needs the MaCoDE sampling option; 6 needs a new head.
- **Not proposed:** training B2 on TabPFN v3.5's fills. Its licence forbids using outputs to train or distil a competing model (section on Outputs).
- **Dropped after E272:** real gap patterns copied into v3.5's context. Random extra gaps no longer help it on `cardio` and help little on `mimic-wide` (-0.0090).

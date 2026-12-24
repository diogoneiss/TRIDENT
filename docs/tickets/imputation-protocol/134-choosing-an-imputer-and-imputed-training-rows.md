# 134: choosing an imputer from observed cells, and classifiers trained on imputed rows (E267, E268)

- **Status:** registered 2026-12-24 GMT-3, before either analysis was read. E267 read the same day at 18:45 GMT-3; E268 ran from `5121476` with the user's go (192 units, 0 failed) and was read at 19:52 GMT-3.
- **Why:** two suggestions of the article draft's reviewer, relayed by the user on 2026-12-24 as X44 and X45, who then approved registering both. The Wiki's own text for them is not on medusa1, so the rules below are the agent's.
- **Both are descriptive.** Every `impute_score` used here on the hidden cells had been read before (E237, E238, E262 to E264), and so had the fills' readings by classifiers trained on complete rows (E238, E252, E258, E265). No default changes on their account.
- The reviewer's X43 is [133](133-learned-imputers-on-new-tables.md) (E266). X42, the shuffled control under MAR and MNAR, is not registered: Block 3 already has it on four tables.

## E267 (X44): can an imputer be chosen by hiding observed cells?

A user never sees the hidden values. They can hide some observed ones, score every candidate there and keep the best.

- **Cells:** each run scored two sets on every test fold. *Induced*: the cells the variant hides, by its own mechanism. *Masked*: observed cells of the test rows, each hidden with probability 0.2 times its row's observed share and at least one a row, whatever the mechanism, on top of the variant's gaps. The choice sees only the second.
  Per run that hides 7 to 54% of the observed cells, by rate and width, so the masked task is not equally hard across levels. The masked scores had not been read.
  In 396 runs both exist for every candidate, and the offline CSVs' mean/mode matches the B2 run's on both sets (checked before registering, counts only).
- **Candidates, fixed:** B2, TabPFN v2, MaCoDE, mean/mode, kNN-5, kNN-10, HGB, LightGBM, missForest, ICE, SoftImpute, condexp. ReMasker (numerical tables only), HyperImpute and GAIN (no masked scores) and not-MIWAE (MNAR only) are left out.
- **Levels:** Block 1's 12 tables under MCAR 20 to 80nan and MAR 20 and 60nan; its 8 numerical ones under self-masking and censoring at 60nan. Seeds 7001 to 7003. Beside: X37's eight tables, without MaCoDE, whose scores there belong to E266 and are unread.
- **The pick:** per fold, the lowest masked `impute_score`, read on the induced cells. Beside: one pick per seed, on the five folds' mean.
- **Measures:** regret, the pick's induced score above the best candidate's in hindsight, median over variants; the same for always using B2, TabPFN v2 or any other; the pick against always-B2 (the comparison that matters) and always-TabPFN v2 by gap, Nadeau–Bengio tally at 1/4 and an uncorrected Wilcoxon p over tables; rank agreement.
- **Words:** the choice *holds* at a level when its median regret is at most 2% and it is not worse than always-B2 on more variants than it is better.
- **The mechanism's effect:** the pick's regret on the same 8 numerical tables at 60nan, MAR, self-masking and censoring minus MCAR.
- **Expected:** it holds under MCAR and weakens under MNAR, where the observed cells are unlike the hidden ones.

### Outcome of E267 (2026-12-24 18:45 GMT-3, [report](../../reports/e267-choosing-an-imputer.md))

- **The choice holds at 5 of Block 1's 8 levels:** MCAR 40, 60 and 80nan (regret 1.3, 1.1 and 0.7%), self-masking (1.0%) and censoring (0.4%). It misses the 2% bar at MCAR 20nan (3.2%) and under MAR (3.9 and 3.7%). On X37's tables it holds at all three.
- **The expectation was wrong: MAR breaks it, MNAR does not.** On the same 8 tables at 60nan the pick's regret is 4.3 points above MCAR's under MAR (8 of 8 tables, p 0.0078, uncorrected), and level under self-masking and censoring.
  A likely reason, not tested: MAR's driver columns stay complete, so many masked cells fall in columns that never lose a value.
- **Against always-B2** the pick is never worse on any variant, and better on 2 to 3 of 12 under MCAR (−0.6 to −2.8%).
- **Against always-TabPFN v2** it gains nothing at the median on Block 1's MCAR and loses under MAR (+1.7 and +1.8%, 0/9/3 and 1/8/3). Always using TabPFN v2 has the lowest regret of any single method at every MCAR and MAR level (0.2 to 0.9%, B2 2.9 to 4.7%); under self-masking B2 has it (1.0 against 1.4%).

## E268 (X45): classifiers trained on imputed rows

Until now the classifiers trained on complete rows and only the test fold was imputed. A user has no complete rows.

- **Units:** Block 1 under MCAR 20 and 60nan, MAR 20 and 60nan (12 tables), self-masking and censoring at 60nan (8), three seeds: 192.
- **Fills:** the stored ones, so nothing is trained but classifiers. They cover each fold's test rows only, so a training row takes the fill of the fold in which it was a test row, brought back to raw units with that fold's scaler; every known value must meet the truth there, or the unit stops.
- **Limit, to be stated in the article:** those other folds' imputers saw the test rows' observed cells (never a label or a hidden value). It is the same for every method. A user would impute the training rows with the imputer fitted on them.
  *Check:* on seed 7001, kNN-10 and HGB, fitted on the fold's training rows, also fill its training and validation rows, all of which the classifier trains on, and the two readings are compared.
- **Methods:** mean/mode, kNN-10, HGB, missForest, ICE, B2, TabPFN v2, MaCoDE, ReMasker (numerical), HyperImpute (transductive), GAIN, not-MIWAE (MNAR), and the complete table.
- **Readers:** E238's logistic regression, MLP and forest, plus gradient-boosted trees (`hgbc`), which can read the gaps themselves: *no imputation* is an arm there. Numbers are standardised on the classifier's training rows, so no value compares with E238's or E265's; training on complete rows is refitted beside.
- **Measures:** macro-F1 and PR-AUC. B2 minus each method with both sides imputed; each method's loss from training on its fills instead of complete rows; medians and Nadeau–Bengio tallies at 1/4. No call.
- **Before registering**, units were run to time the script. They printed seconds only, and their CSVs are deleted unread and rerun.
- **Runs** on medusa1's CPU, after the user sees the time estimate.

### Outcome of E268 (2026-12-24 19:52 GMT-3, [report](../../reports/e268-imputed-training-rows.md))

- **The standing holds when the training rows are imputed too.** Under MCAR, MAR and self-masking B2 is level with or ahead of every imputer but TabPFN v2, which is slightly ahead (macro-F1 −0.000 to −0.017 in 19 of 20 medians, +0.004 in the other; most variants without a difference).
- **For gradient-boosted trees, B2's fills bring no clear gain over no imputation:** macro-F1 +0.005 (2/10/0), −0.003 (2/8/2), +0.005 (2/10/0), +0.000 (1/11/0) and −0.002 (1/6/1) at MCAR 20/60, MAR 20/60 and self-masking. Under censoring imputing costs 0.069 (0/1/7): the gap itself is informative there.
- **Training on complete rows overstated the loss under MNAR.** With imputed training rows B2 gains 0.38 to 0.48 of macro-F1 under censoring, and its distance from the complete table there is 0.10 to 0.14, not the 0.52 E265 printed for the forest.
  not-MIWAE's lead over B2 under censoring, 0.104 in E265 (1/2/5), is 0.013 here (0/6/2). E265 describes a classifier trained on complete data only.
- **Under censoring** TabPFN v2 is ahead of B2 (−0.021 to −0.034 of macro-F1), and for the forest so is the mean/mode fill (−0.043, 0/4/4).
- **The join's check:** kNN-10 and HGB read alike whether the training fills are joined over folds or made by the fold's own imputer, except under censoring, where HGB's joined fills read 0.011 to 0.023 lower. Differences of that size there are not evidence.

## To run

`scripts/explore/e267_read.py read`; `scripts/explore/e268_downstream.py run <variant> <seed>`, then `tally`, which refuses while a unit is missing.

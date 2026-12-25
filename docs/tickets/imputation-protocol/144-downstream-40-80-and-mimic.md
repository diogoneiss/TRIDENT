# 144: what the gaps cost against the choice of imputer, with imputed training rows, at 40 and 80nan and on MIMIC (E278)

- **Status:** registered 2026-12-25 GMT-3 by the commit that adds its code, before any unit ran. The user approved proposal 3 of `docs/exploration/2026-12-25-next-experiments.md`.
- **Why:** the article says that under MCAR above 40% missing the gaps cost two to five times more PR-AUC than the choice of imputer. Its classifiers train on complete rows, which no user has. E268 ([134](134-choosing-an-imputer-and-imputed-training-rows.md)) trains them on imputed rows, but only at MCAR 20 and 60nan, MAR and MNAR. So half of the sentence, 80nan, has no such reading.
- **Descriptive, no call.** No imputer is trained and no default changes.

## What was read before

- **Every fill here was scored** by cell and by distribution (E236 to E242, E252, E253, E258, E260, E270, E275).
- **Classifiers trained on complete rows** read all of them but TabPFN v3.5's, at these levels too (E238, E252, E258). From those the article has, for logistic PR-AUC, gaps against choice: 0.009 / 0.011 at 20nan, 0.031 / 0.021 at 40, 0.082 / 0.035 at 60, 0.238 / 0.050 at 80 and 0.006 / 0.009 on MIMIC (its table `tab:gap-cost`). Its "two to five" is 2.3 at 60nan and 4.7 at 80nan.
- **E268's levels were read** as B2 against each method. At 60nan B2 is 0.091 of logistic PR-AUC below the complete table, so the gaps cost about that or less there. The two costs below were never printed from E268's files; the code was tried on them with only shapes and exit codes shown.
- **v3.5's downstream readings** on E268's levels were read only against its own draws (E275).
- **New:** every reading at 40nan, 80nan and MIMIC with imputed training rows, and v3.5's place in the costs at every level.

## Design

- **Units, 81:** Block 1's 12 tables at MCAR 40 and 80nan, and `mimic-sofa-donor`, `mimic-cardio-donor` and `mimic-wide-donor` at `tmatch_20nan` (real gap patterns moved onto complete stays, 10 to 13% missing). Seeds 7001 to 7003.
- **Procedure:** E268's `run_unit`, unchanged. A training row takes the fill of the fold in which it was a test row, in raw units; every known value must meet the truth, every fill must give its recorded `impute_score`, and the five folds must fill every gap once, or the unit stops. Classifiers: logistic regression, MLP, forest and boosted trees (`hgbc`); macro-F1 and PR-AUC.
- **Methods:** mean/mode, kNN-10, HGB, missForest, ICE, B2, TabPFN v2, MaCoDE, HyperImpute (transductive), GAIN, ReMasker (the 8 numerical tables), TabPFN v3.5's mean, the complete table, and no imputation (`hgbc` only). v3.5's fills are E275's `e8_alone_mean` on Block 1 and E270's on MIMIC, both without a row cap.
- **Coverage, counted before registering, no score opened:** all five folds are there for every method and unit, 0 missing. GAIN and ReMasker never ran on MIMIC and are absent there, not refitted. not-MIWAE ran under MNAR only.
- **All 81 units pass the join and every check** when run without a classifier.
- **The code gives E268's readings:** on `diabetes_60nan` seed 7002 and `cmc_20nan` seed 7003 every row equals E268's and E275's CSVs within 1e-9.
- **Left out:** E268's check of the join on seed 7001, because it fits kNN-10 and HGB.

## The two costs, fixed before any number is seen

The article's own rule (`scripts/rankings.py` in its repository). Only the classifier's training rows change.

- **A table's score** for a method is the mean over its 15 (seed, fold) readings. The *field* is every imputer present on all the tables of the level, so ReMasker enters only where all tables are numerical. "No imputation" is not an imputer and stays out.
- **Cost of the gaps:** the classifier trained and tested on the complete table, minus the best imputer of the field, trained and tested on its own fills.
- **Cost of the choice:** the best minus the worst of the article's strong five, B2, TabPFN v2, missForest, HyperImpute and HGB, each trained and tested on its own fills.
- **Per level:** the median of each cost over tables. *The ratio* is the median cost of the gaps over the median cost of the choice, as the article divides them, not the median of the tables' ratios.
- **Beside each, as the article prints or its reviewers asked:** best minus mean/mode; best minus worst of the whole field; the number of tables where the gaps cost more than the choice; and the ratio's 95% interval over 10,000 resamples of the tables (not on MIMIC, 3 tables).
- **Primary table:** logistic regression, PR-AUC, the article's reader. Levels: MCAR 20, 40, 60 and 80nan, MAR 20 and 60nan, self-masking and censoring at 60nan, MIMIC; and MCAR again on the 8 numerical tables, the only ones to compare with MNAR. E268's levels come from its stored CSVs.
- **Twice more, same table:** with v3.5 in the field and among the strong (six), its readings at E268's levels taken from E275's CSVs; and with every classifier trained on the complete table and tested on the fills, which is the article's reading in E268's scale. The second separates the change of training rows from the change of scale.
- **The other classifiers and macro-F1:** the two costs and their ratio.
- **E268's own tables** at the new levels: B2 against each method, and each method trained on its fills against trained on complete rows, with Nadeau–Bengio tallies at 1/4.

**How the sentence is kept or changed.** This is wording, not a test. "Two to five times" stays, for five strong imputers, if the primary ratio at both 60 and 80nan lies between 2 and 5 after rounding to a whole number. Otherwise the article prints the ratios found. Either way it says which training rows were used, and gives the intervals and the cost of a mean fill beside.

## Expected

At 80nan the gaps cost less than the article's 0.238, because a classifier trained on fills has seen what it is tested on; the ratio stays above 2 at 60 and 80nan. At 20 and 40nan and on MIMIC the two costs are of the same size.

## Limits, to be stated with the result

- **The other folds' imputers saw the test rows' observed cells,** never a label or a hidden value, as in E268. E268 checked at its own levels that this changes little, except under censoring. It is not checked at 80nan or on MIMIC.
- **The best imputer is picked on the folds that score it,** as in the article, and so are the best and the worst of the strong. Noise makes the gaps look slightly cheaper and the choice slightly dearer, so the ratio reads slightly low.
- **The strong five were chosen by the article after reading scores.** The whole-field column is there for that reason.
- **No k-means,** so the article's ARI column has no counterpart.
- **MIMIC is three tables of one source,** at 10 to 13% missing, with a smaller field than Block 1's. TabPFN v2 uses at most 10,000 context rows, which binds on `mimic-wide-donor` (46,501 rows).

## To run

CPU on medusa1, 14 processes of one thread. Timed on 2026-12-25 with other work on the machine (load 42 of 64 cores), printing seconds only, readings discarded unread:

| Unit, seed 7002 | join and checks | logistic | MLP | `hgbc` | forest | whole unit |
|---|---|---|---|---|---|---|
| `mimic-wide-donor_tmatch_20nan` | 24 s | 8 s | 82 s | 46 s | about 2,650 s | about 47 min |
| `splice_80nan` | about 20 s | 7 s | 12 s | 51 s | 355 s | about 7.5 min |
| `mimic-sofa-donor`, `mimic-cardio-donor` | | | | | | 78 s and 75 s |

The forest on `mimic-wide-donor` was timed on its first fold (530 s) and multiplied by five. Block 1's 72 units take about 4.5 core-hours, from E268's logged seconds and the `splice` unit. The whole is about 7 core-hours, but the three `mimic-wide-donor` units go first and set the end: **about 50 minutes at 14 processes.** With `DOWNSTREAM_THREADS=4` for those three units only, about 35 (estimated, not timed).

`scripts/explore/e278_downstream.py units`, `run <variant> <seed>`, `coverage`, then `tally [<FAILED unit>...]`. The tally refuses while a unit is open or an unexplained one FAILED (it reads `e278-downstream/progress.log`), and while scripts, src or the tickets hold uncommitted changes. A FAILED unit that is named takes its variant out. Read once.

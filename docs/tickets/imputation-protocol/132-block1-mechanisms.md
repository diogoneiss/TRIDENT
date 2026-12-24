# 132: MAR and MNAR on Block 1's tables, and downstream there (E263, E264, E265)

- **Status:** in progress, pre-registered 2026-12-24 GMT-3, before any run on the new variants. The user launches the cluster runs by pasting the request.
- **Why:** points 1 and 2 of the user's advisor: give the mechanism axis and the downstream check outside MCAR the density of Block 1's 12 tables.
- **Model:** `configs/b2.json` (ADR 0039), readout H, one configuration for every table. Seeds 7001–7003, five folds, `FOLD_PREPROCESSING fold`.
- *Pinned* marks a choice the user's message left open and the agent made before any run.

## Variants: 62 new, 2 reused (SHA-256 of all in `datasets/e263_tables.sha256`)

| set | tables | variants |
|---|---|---|
| MAR and its uniform control (`generate_mar_family.py`, seed 4060, slope 1.5) | all 12 | `marf_{20,60}nan`, `marfctl_{20,60}nan`: 48 |
| MNAR 1, self-masking (`generate_mnar.py`, seed 1060) | the 8 numerical | `probit_60nan`: 8 |
| MNAR 2, censoring at matched counts (`generate_censor.py`, seed 8060) | the 8 numerical | `censor_60nan`: 6 new; `texture` and `wall-robot-navigation` from E261 |

- **Out of MNAR by design:** `tic-tac-toe`, `cmc`, `churn` and `splice` hold categorical columns, which have no order to tilt or cut by.
- **MAR's rate:** the driver columns (about 30%) stay complete, so "20nan" and "60nan" hide 13–15% and 40–45% of the cells.
- **Censor leaves columns complete** where the cut would make the observed part constant: 3 in `segment`, 4 in `steel-plates-fault` (hidden share 0.51 there, not 0.60).
  `diabetes_censor_60nan` has 40 rows of 768 with no observed feature; they are scored in every arm.

## Arms

| arm | items | where |
|---|---|---|
| B2 (nine classics scored inside) | 186 | cluster |
| TabPFN v2, fills | 186 | cluster |
| MaCoDE, fills | 114 (no control) + 6 | cluster |
| ReMasker, `remask=paper`, fills, numerical tables | 72: `marf_20`, `marf_60`, `probit_60` | cluster |
| nine classics refitted for their fills (`classics_run.py`) | 186 | medusa1, CPU |
| HyperImpute (E242's worker, transductive) and GAIN (E253's) | 114 + 6 each | medusa1, CPU |
| not-MIWAE | 24 `probit_60` + 18 `censor_60` | medusa1, CPU |

- **The + 6,** *pinned:* `texture` and `wall-robot-navigation` at `censor_60nan` were read in E261 without MaCoDE, HyperImpute or GAIN. Without them those three would have
  6 tables, not 8, under censoring.
- **ReMasker is out of `censor_60nan`:** its fills cannot leave the training range.
- B2 and TabPFN v2 on `marfctl` exist for the mechanism's cost only. `disable_mlflow=true` on every B2 run: the readers use the files on disk.

## E263: MAR on 12 tables

- **Level, at 20nan and at 60nan separately.** `impute_score`, B2 against `bar`, missForest, `strong_live`, TabPFN v2, MaCoDE, ReMasker (8 tables), HyperImpute and GAIN:
  Wilcoxon over the tables' relative gaps, Holm over the eight within a rate. Ahead or behind at adjusted p < 0.05, else no call. Nadeau–Bengio tallies at 1/4 beside.
- **Cost of the mechanism, at each rate:** per table, (B2 − rival) on `marf` minus the same on `marfctl`, paired by seed and fold, in `impute_score` points (E249's unit).
  Rival `strong` (best of missForest, condexp, SoftImpute, ICE and TabPFN v2 in each run) is primary, `bar` secondary. *Pinned:* Wilcoxon over the 12 tables, Holm over the two
  rates within a rival. "MAR costs ground" at adjusted p < 0.05 with B2 losing, "MAR gains ground" the other way, else "no cost detected".

## E264: MNAR on 8 numerical tables, `probit_60nan` and `censor_60nan` separately

- **Opponents:** E263's, plus not-MIWAE; no ReMasker under censoring.
- **A limit of eight tables,** *pinned:* the smallest two-sided Wilcoxon p is 2/256 = 0.0078. Holm over nine opponents starts at 0.070, so no opponent could ever get a
  call. The calls therefore run in two families per mechanism: **primary, `bar` and TabPFN v2** (E261's pair), Holm over two; **secondary, the others,** Holm over them,
  printed with raw p and with the tally, and read as descriptive.
- **Signed bias, no call:** fill − truth on the hidden cells, averaged within a column, over the column's standard deviation in the complete table on the fold's training rows
  (E244's unit), signed so that positive is a pull toward the observed side (probit hides high values, censoring by the column's side), averaged over the columns
  the mechanism touches.

## Both

- **Beside, no call:** `dist_score`, `sw_score` and MAE on the exported fills; every interval also at 2/7.
- **Checks before a score is shown:** mean/mode of every offline CSV equal to the B2 run's at 1e-6; the refitted classics equal to the ones scored inside B2; all items present
  or FAILED. A FAILED item is reported and not rerun without the user's word.
- **Read once each,** by readers committed with their selftest before the read. *They are not in this commit:* the user asked for the cluster request first. No score of
  these runs is opened before they are.

## E265: downstream on the same variants (descriptive, no call)

`e238_downstream.py`'s protocol (LR, MLP, RF; KMeans ARI; fitted on the clean training fold, scored on the imputed test fold) on `marf_{20,60}nan` (12 tables),
`probit_60nan` (8) and `censor_60nan` (8), seeds 7001–7003: 120 units. Methods: truth, the five classics of E238, B2, TabPFN v2, MaCoDE, ReMasker where it ran,
HyperImpute, GAIN, and not-MIWAE under MNAR.

## Disclosures

- **Not held-out tables.** These tables and seeds were read under MCAR (E236 to E242, E253), and B2 was chosen knowing part of that. What is new is the gaps.
- `texture_censor_60nan` and `wall-robot-navigation_censor_60nan` were read in E261, where B2 fell behind `bar` and TabPFN v2: two of E264's eight censoring tables are known.

## Amendment 2026-12-24, 02:25 GMT-3: how the reader applies the rules (*pinned*, before any score was opened)

The rules above stand. `scripts/explore/e263_read.py` needed these choices, which the ticket left open:

- **Tiers:** `bar`, `strong_live` and `strong` take their best member per run on the score being read, as E243 and E261 did; `strong` includes TabPFN v2 on every score.
- **Gap:** the ratio of paired fold means, as E236, E242, E253 and E261. **FAILED:** the item leaves both sides of its pair and the pair is listed.
- **Classics' refit against the B2 run:** equal to a relative 1e-6 is ok; up to 0.005 absolute is read and listed; beyond that the read stops (E261's rule).
- **Constant column:** `region.pixel.count` of `segment` is constant, so its complete-table SD, the unit of the bias, is zero. It leaves the bias at `probit_60nan` and is listed; it stays in the scores.
- **ReMasker in Holm over eight:** with 8 tables its smallest p is 0.0078, so it can get a call only if at least two other opponents have a smaller p. The report says so.
- **Cost of MAR on `dist_score`, `sw_score` and MAE** is printed beside, with no call.
- **E265 under Censor:** the scaler learns from censored training cells, so some restored values are thousands of SDs out (`segment`, `steel-plates-fault`) and logistic regression
  does not converge there. The report says so.

## Amendment 2026-12-24, 10:00 GMT-3: B2 on two machines, and ICE on `splice` (before any score was opened)

- **Where B2 runs.** The cluster's B2 lots are slow (11 of 186 cells by 09:43), so medusa1 also runs them, to `e263-b2-medusa1`, from the ends of the same lists, once its cards
  are free (the user's word, 24/12: move the work here or run it on both). The settings are the lists' own.
- **Which copy counts:** the cluster's whenever its last word on the cell is `done`, else medusa1's. No score takes part in the choice.
- **When:** the reads and E265 start only once no B2 job of these lists is alive on either machine, so the choice of copy cannot change between them.
- **BLAS threads:** medusa1's cells use `OPENBLAS_NUM_THREADS=2`, as E263's classics did; the cluster's use 4, or 2 for a job sent with that change.
- **ICE on `splice` is unstable.** Refits of `splice_marf_60nan` (s7003, fold 1, 600 rows) at 2 and 4 threads agree in every cell; at 1 thread 7,113 of 36,000 differ. Another CPU may do
  the same, which was not measured. The rule stands: a refitted classic more than 0.005 from the B2 run's record stops the read before any score is shown. `texture`'s linear fills agree at 1 and 4 threads (to 1e-14).

## Outcome

Pending.

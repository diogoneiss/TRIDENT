# 132: MAR and MNAR on Block 1's tables, and downstream there (E263, E264, E265)

- **Status:** E263 and E264 read 2026-12-24, E265 read the same day; pre-registered 2026-12-24 GMT-3, before any run on the new variants. The user launches the cluster runs by pasting the request.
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

## Amendment 2026-12-24, 10:27 GMT-3: two descriptive readings added to E264 (the user's word, before any score was opened)

Neither carries a call or enters a Holm family; the rules above are unchanged.

- **LOD, on `censor_60nan` only.** E261's reference: each gap gets the column's lowest (left) or highest (right) observed value of the training fold. It is told the side of the cut, so it is
  never in `bar`. B2 − LOD per table on `impute_score`, `dist_score`, `sw_score` and MAE, with the tallies at 1/4 and 2/7, and LOD's signed bias. `probit` has no cut, so no LOD there.
- **Cost against MCAR, per mechanism.** For each table, (B2 − rival) on `probit_60nan` or `censor_60nan` minus the same on the table's `60nan` (MCAR), paired by seed and fold, in `impute_score`
  points; above 0, the mechanism costs B2 ground. Rivals: `bar`, chosen in each variant apart, and TabPFN v2. Sources of the MCAR side: `e237-b1-b2` and E236's TabPFN v2.
- **What limits it:** the MCAR side was read in E236 and E237, and `texture` and `wall-robot-navigation` under censoring, LOD included, in E261. `impute_score` divides by the mean/mode fill's error, which the
  mechanism moves too, so levels are not compared between mechanisms, only the gap to a rival. Censoring hides 0.51 of the cells of `steel-plates-fault`, and leaves columns of
  `segment` complete, against 0.60 under MCAR.

## Why B2 finished 9 of 186 cells in 7h50 on the cluster (2026-12-24)

- **CPU contention inside the cell, not the GPU.** Each list began with its four `splice` cells, so each job ran four at once on 8 CPUs with 4 BLAS threads each. ICE, one of the nine classics `cell.py` refits,
  fits a one-hot logistic regression per column there and spent hours; `splice` cells took 368 to 447 minutes. Training one fold takes about 90 seconds.
- **Measured on medusa1** (four `splice` cells on 8 CPUs, ICE of fold 1): over 480 s at 4 BLAS threads, 84 to 112 s at 2, 39 to 84 s at 1. `OMP_WAIT_POLICY=PASSIVE` was set and does not help.
- **For the next lots:** `OPENBLAS_NUM_THREADS` × cells at once ≤ CPUs (2 with P=4 and 8 CPUs), set after the environment script; heavy tables spread over the list, not at its head; and one cell of the
  heaviest table timed at the job's own P and CPUs before the lot is sent.

## Outcome

Read once, 2026-12-24 13:29 GMT-3, from commit `c929d99`, after the cluster's last B2 job had ended (13:08). Every item was present, none FAILED, every check passed. Reports:
[E263](../../reports/e263-mar.md), [E264](../../reports/e264-mnar.md). Percentages are the median over the tables of B2's gap in `impute_score`, negative when B2 is ahead.

### E263, MAR on 12 tables

| B2 against | 20nan | Holm p | 60nan | Holm p |
|---|---|---|---|---|
| `bar` | −2.2%, no call | 0.209 | −3.5%, **ahead** | 0.0488 |
| missForest | −4.1%, no call | 0.231 | −7.0%, **ahead** | 0.0039 |
| `strong_live` | +1.0%, no call | 1 | −4.7%, no call | 0.128 |
| TabPFN v2 | +3.3%, **behind** | 0.0293 | +3.3%, no call (0 / 6 / 6) | 0.127 |
| MaCoDE | −12.2%, **ahead** | 0.0068 | −11.2%, **ahead** | 0.0039 |
| ReMasker (8 tables) | −27.3%, **ahead** | 0.0391 | −16.5%, **ahead** | 0.0391 |
| HyperImpute (transductive) | −0.3%, no call | 1 | −6.2%, no call | 0.128 |
| GAIN | −27.5%, **ahead** | 0.0039 | −21.0%, **ahead** | 0.0039 |

- **Cost of MAR: none detected,** at either rate, against `strong` (Holm p 0.60 and 0.62) or `bar` (0.52 and 0.22). That is not a proof of no cost: single tables' intervals are wide.
- **Beside, unfavourable:** MAE is worse than TabPFN v2's by +31.1% (0 / 2 / 8 of 10 tables) at 20nan and +25.3% (0 / 0 / 10) at 60nan, raw p 0.002 both; `dist_score` is worse than `bar`'s at the
  median (+20% and +24%; 1 / 6 / 5 and 2 / 4 / 6).
- **Beside, favourable:** MAR's cost against `strong` leans B2's way at 60nan on `dist_score` and `sw_score` (1 of 12 tables above 0 on each, raw p 0.016 and 0.0015).

### E264, MNAR on 8 numerical tables

- **Self-masking (`probit`):** **ahead of `bar`** (−5.9%, Holm p 0.0469, 6 / 2 / 0); no call against TabPFN v2 (−0.2%, p 0.74, 2 / 4 / 2). Descriptively, no secondary opponent has more than one table ahead; MAE is
  +4.6% against TabPFN v2 (1 / 2 / 5).
- **Censoring:** **no call** against `bar` (+0.2%, Holm p 0.219, 0 / 6 / 2) or TabPFN v2 (+0.2%, 0.219, 1 / 4 / 3). B2 scores 0.99 or more on five of the eight tables, about a mean fill's error, and both opponents 0.985 or more on the same five.
  **No call is not parity:** on `texture` B2 is 21.8% behind `bar` and 17.8% behind TabPFN v2. On the six tables E261 had not read: 0 / 5 / 1 and 1 / 4 / 1.
  The hypothesis that B2 is behind `bar` under censoring was not confirmed. not-MIWAE, which models the mechanism, is ahead at the median (+4.7%, 1 / 3 / 4), descriptively.
- **LOD, told the side:** ahead of B2 on 7 of 8 tables in `impute_score` (the other none), and on all 8 in `dist_score`, `sw_score` and MAE.
- **Bias:** toward the observed side in every method on average: B2 +0.27 SD under `probit` (mean/mode +0.50) and +1.28 under censoring (mean/mode +1.49, LOD +0.83, not-MIWAE +0.66).
- **Cost against MCAR, descriptive:** `probit` costs B2 nothing against TabPFN v2 (it gains on 4 tables, loses on 0) and is mixed against `bar` (1 / 6 / 1). Censoring costs it ground against `bar` on 6 of 8 tables.

### Disclosures

- **Where B2's 186 cells came from:** 37 from the cluster, 149 from medusa1; 14 ran on both, and the cluster's copy counted. The cluster's files had the same hashes after the read as at its last copy.
- The two calls against `bar` are close to the limit (Holm p 0.0488 and 0.0469).
- HyperImpute: its XGBoost repair acted in 20 of the 600 folds, and 18 of 61,708 learner evaluations failed.
- ICE's dependence on BLAS threads on `splice` did not show: no classic's refit was beyond a relative 1e-6 in E263. In E264 seven kNN fills drifted, by at most 1e-4.

### E265, downstream (descriptive, no call)

120 of 120 units, 0 failed. [Report](../../reports/e265-downstream-mechanisms.md). Medians over the variants of B2 minus the method in the forest's macro-F1; tallies are B2 better / none / worse at 1/4.

| against | MAR 20nan (12) | MAR 60nan (12) | self-masking (8) | censoring (8) |
|---|---|---|---|---|
| truth | −0.019 (0/5/7) | −0.068 (0/3/9) | −0.182 (0/1/7) | −0.523 (0/1/7) |
| mean/mode | +0.015 (7/4/1) | +0.066 (8/4/0) | +0.297 (7/1/0) | +0.004 (3/4/1) |
| HGB | +0.000 (2/10/0) | −0.001 (0/11/1) | +0.030 (3/5/0) | −0.007 (1/7/0) |
| TabPFN v2 | −0.004 (0/10/2) | −0.006 (1/7/4) | +0.001 (1/6/1) | +0.002 (1/6/1) |
| MaCoDE | +0.001 (1/10/1) | +0.009 (2/9/1) | +0.036 (4/3/1) | +0.022 (4/4/0) |
| HyperImpute | −0.000 (0/11/1) | +0.003 (0/12/0) | +0.001 (1/7/0) | −0.008 (2/5/1) |
| GAIN | +0.013 (6/6/0) | +0.045 (7/5/0) | +0.248 (6/2/0) | +0.047 (4/4/0) |
| not-MIWAE | - | - | +0.006 (0/8/0) | −0.104 (1/2/5) |

- **Under MAR and self-masking** B2's fills read level with or better than HGB's and HyperImpute's on almost every table, and mostly level with TabPFN v2's, which reads slightly better at MAR 60nan.
- **Under censoring** B2's fills cost the forest 0.52 of macro-F1 against the truth on the median table; the other methods read close to B2, except not-MIWAE, whose fills serve better.
- **Limit the report does not print:** under censoring the scaler learns from censored cells, so some restored values are thousands of SDs out (`segment`, `steel-plates-fault`) and logistic
  regression does not converge there; its columns are the least reliable.

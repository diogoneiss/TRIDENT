# HyperImpute 0.1.17 as a black box: sanity check S0 (2026-12-23, 00:03–00:12 GMT-3)

Asked for by the user on 2026-12-22, before any grid. **No score of HyperImpute's fills was computed on any table.** The package's own search scores (R² or AUC on observed cells) were recorded in each `result.json`. Defaults of the package, no tuning,
`[X_train; X_test]` stacked without the label (transductive), `CUDA_VISIBLE_DEVICES=""`, one thread per process, fold preprocessing `fold`.

- **Project:** `/scratch/diogoneiss/trident-external-imputers/hyperimpute/` (own `.venv`; `worker.py` sha256 `aba11a1fcc510cce…`, `uv.lock` `686e2eb8f7c76d46…`;
  not under version control). File contract in `../CONTRACT.md`. TRIDENT side: `scripts/experiments/external_imputer_run.py`.
- **Versions:** scikit-learn 1.7.2, pandas 2.3.3, numpy 2.4.6, `xgboost-cpu` 3.2.0 (instead of `xgboost`), catboost 1.2.10, torch 2.16.0 (CPU).
- `protocol-four-baselines.md` is not on medusa1; the rules are those in the user's message.

## Checks

| check | result |
|---|---|
| Every learner runs and is scored | yes: 4,152 evaluations over 27 folds, 0 failed; the package's swallowed exceptions are recorded, checked with planted errors |
| Worker against the stock plugin, `spambase_20nan`, fold 1, seeds 11–15 | fills identical in every cell, so the difference in any score is 0% (limit 5%) |
| Categorical path, `cmc_60nan`, fold 1, seed 7001 | completes only with the xgboost repair below (used 6 times) |
| Mean/mode against B2's runs, the six timing variants, 5 folds | 0 mismatched at 1e-6; the exported fold 1 is byte-identical to the rebuilt one |
| Answers | 27 of 27 folds: every missing test cell once, finite or a training category |

Evaluations and times chosen, all folds: xgboost 1,000 / 489, linear or logistic 1,076 / 299, random forest 1,076 / 232, CatBoost 1,000 / 56.

## Findings about the package

1. **It crashes on tables that mix 2-class columns with columns of 3 or more.** It refits a copy of an xgboost classifier fitted on 3+ classes
   on a 2-class column and xgboost raises (`value 0 for Parameter num_class`). In Blocks 1–3 that exposes `cmc` and `churn`, 24 of the 216
   items; it ended a `credit-g_20nan` fold too.
   - `churn` has a 3-class column, so the stock package is exposed there. On `cmc` (2 and 4 classes) the crash is reachable only through the
     declared-types patch the user asked for: the stock rule regresses on 4-class columns.
   - Unrepaired, one crashed fold leaves its whole item without a score.
   - The worker resets that classifier's objective to its default in this case only, which equals fitting a new model, and counts it in
     `xgboost_objective_resets`. **It is a second departure from the package, and the user has not yet decided on it.**
2. **The full pool does not compete everywhere.** With fewer than 500 observed rows in a column, the package tries only the forest and the
   linear model. By count of observed rows, that is every column in 17 of Block 1's 48 variants (`climate` and `wdbc` at all rates,
   `diabetes` from 40nan, `tic-tac-toe` from 60nan, and `mfeat-zernike`, `segment`, `cmc`, `steel-plates-fault` at 80nan) and in 7 of the 24
   of Blocks 2–3 (`vehicle` 40/60/80nan, `biodeg` 60/80nan, both at `probit_60nan`), and some columns in 2 more (`marf_60nan` of both).
3. **CatBoost's defaults are 10 trees at learning rate 0.001.** Its regressor is almost the mean and was chosen 8 times in 735.
4. **Most columns are never searched:** once two columns of a type choose the same learner in an iteration, the others reuse it.
5. **The seed reaches the learners only.** On numeric tables the column order and row sampling are the same for every seed.

## Time, fold 1, seed 7001, one thread

The six variants asked for, 11 processes at a time:

| variant | imputer seconds | peak MB | iterations |
|---|---|---|---|
| climate-model-simulation-crashes_20nan | 13.8 | 398 | 11 |
| cmc_60nan | 5.9 | 427 | 7 |
| texture_60nan | 16.4 | 472 | 14 |
| splice_80nan | 90.1 | 492 | 23 |
| letter_40nan | 24.5 | 471 | 16 |
| letter_80nan | 34.7 | 477 | 25 |

None failed or met the time limit; every one stopped early, below the package's 40 iterations. Added by the agent for the projection: all 16 tables at 20nan, 16 at a time, seconds:
`splice` 133.5, `churn` 66.4, `biodeg` 25.6, `letter` 24.0, `texture` 23.9, `steel-plates-fault` 23.9, `cmc` 22.7, `wall-robot-navigation` 21.0,
`pendigits` 20.7, `climate` 13.9, `mfeat-zernike` 12.8, `segment` 10.6, `tic-tac-toe` 10.1, `vehicle` 6.0, `diabetes` 5.9, `wdbc` 4.2.

## Projection

Every rate is charged its table's 20nan time (`letter` its 80nan time), 5 folds an item, plus 2 s a fold to start.

| grid | items | CPU hours | wall time, 28 processes on medusa1 |
|---|---|---|---|
| Block 1 | 144 | ~6.2 | ~15–25 min |
| Blocks 2–3 | 72 | ~2.4 | ~5–10 min |

One fold per table was timed, and the other rates were not, so a table can be off by a factor of 2. The wall times allow for 28 processes
slowing each other, which was not measured. SLURM is not needed.

Before a grid: a fresh work directory (`work/` and `work-20nan/` hold S0's folds, which `run` would skip as done), and, being confirmation
work, its ticket, log row and committed reader.

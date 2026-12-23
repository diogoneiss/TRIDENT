# B2 against HyperImpute, Blocks 1–3 (E242; X34; pre-registered 2026-12-23 GMT-3)

Written and committed before any item of the grid ran and before any HyperImpute fill was scored. S0's report
([docs/reports/hyperimpute-s0.md](../../reports/hyperimpute-s0.md)) computed no score.

- **The user's go (2026-12-23), verbatim excerpt:** "Aprovado! Pode manter o reparo do XGBoost no HyperImpute (divulgado e contando cada
  acionamento), registrar a grade e disparar já os 216 itens nos Blocos 1–3 na CPU da medusa1."
- **Source of the rules:** the user's message, which cites `projects/trident/protocol-four-baselines.md`. That file is not on medusa1 and was not
  consulted. What the message leaves open is marked "agent's choice"; the user can amend it before the read.

## Items

- **Grid:** Block 1, E236's 12 tables × MCAR 20/40/60/80nan (B2: `e237-b1-b2`); Block 2, `pendigits`, `letter`, `vehicle`, `biodeg` × MCAR
  20/40/60/80nan (`e236-b2-b2`); Block 3, the same four × `marf_60nan`, `probit_60nan` (`e237-b3-b2`); seeds 7001–7003, five folds,
  `fold_preprocessing=fold`. 144 + 48 + 24 = 216 items, 1,080 folds. B2 is `configs/b2.json`, read at H; it is not retrained.
- **HyperImpute 0.1.17, package defaults, transductive:** it is fitted on the training rows stacked on the test rows, without the label, so
  it sees the test rows' observed cells. **Every table that shows it says "transductive".** `CUDA_VISIBLE_DEVICES=""`, so the pool is the CPU one.
- **Two departures from the package, both disclosed:** the column types come from TRIDENT's lists (the user's S0 design), and an xgboost
  classifier reused from a column of 3+ classes on a column of 2 has its objective reset to the default (the user's go above); each use is
  counted per fold (`xgboost_objective_resets`) and the counts are reported. `xgboost-cpu` 3.2.0 stands for `xgboost`.
- **Where:** medusa1 alone, CPU, 28 processes of one thread, `OMP_WAIT_POLICY=PASSIVE`, 60 minutes a fold; a fold over it is stopped and failed.
- **Runner:** `scripts/experiments/external_imputer_run.py` from a snapshot of this commit; a fresh work directory,
  `/scratch/diogoneiss/explore/e242-hyperimpute`. The external project is not under version control; its files, by SHA-256: `worker.py`
  `aba11a1fcc510cce1da5047e8566134822c9687e2e5b5540e5b1398a4f3f224b`, `pyproject.toml`
  `c0ebdb093fe62f6e4ed82c2277d764cd49acc8499186b0de5c9a071ed339eb06`, `uv.lock`
  `686e2eb8f7c76d46ae35d0bf69a8a0abd14d291a514a0afb4303270d12ef3a6e`.

## Measures and rules (fixed before the read)

- **Primary readout:** induced cells, `impute_score`, lower is better, 15 fold pairs a variant. Interval per variant: Nadeau–Bengio 95% at
  test/train 1/4; the older t rule and 2/7 beside.
- **Block 1, the call:** two-sided Wilcoxon signed-rank over the 12 tables, each table the mean over its 4 variants of B2's relative gap, as
  E236 does. **Holm over the protocol's family of 5 opponents.** The message does not name the five; HyperImpute and GAIN are two. Until all
  five are read the adjusted p cannot be computed, so the read prints the unadjusted p and **5p, an upper bound of Holm's adjusted p
  whatever the other four give (agent's choice)**: "B2 ahead" or "behind" when 5p < 0.05; "open until the family is read" when
  p < 0.05 ≤ 5p; "no call" when p ≥ 0.05. The better / none / worse tally of the 48 variants is beside, with no call.
- **Blocks 2 and 3, each on its own:** supported with better on at least half the variants and worse on at most 1; refuted with worse on
  more than better; mixed otherwise (E236's `tally_call`). MAR and MNAR counts beside.
- **Beside, no call:** `dist_score`, `sw_score`, RMSE, MAE and macro-F1; seconds a fold; the learners chosen; the resets; results by rate and
  table; the variants where fewer than 500 observed rows reduce the pool to the forest and the linear model (S0's finding 2).
- **Failed folds:** the first read drops them from both sides; if there is any, a second read gives each failed fold the score 1.0 (the mean/mode
  fill's), and both are printed. The scorer refuses an item with a failed fold today; that path is written, tested and committed before
  the read, only if a fold fails. A failed fold is not rerun without the user's go.

### Amendment 2026-12-23 02:07 GMT-3, before the read, no score seen (216 items scored into files, none opened)

The user's correction of the family: "NÃO use família de 5 como primária para este lote, porque `mice` e `DiffPuter` não estão neste pacote." It **replaces**
the Holm rule above:

- **Family:** the opponents this batch actually runs, HyperImpute and GAIN: the smaller p times 2, the larger times 1 (and never below the smaller's). If GAIN
  stops at its S0 and its grid does not run, the family is HyperImpute alone.
- **If HyperImpute is read before GAIN's fate is known (agent's choice):** p ≥ 0.05 is "no call" and 2p < 0.05 is "B2 ahead" or "behind" whatever GAIN gives;
  in between, the call waits for GAIN and is written then, by the rule above.
- **Beside:** the raw p, and 5p as a descriptive reference only, without a call.

## Checks before the read (no score printed)

- 216 items ended; every ok fold's `fills.csv` holds each missing test cell once, finite or a training category.
- `external_imputer_run.py naive` over the grid, then `offline_mean_mode_check.py` against the three B2 experiments: 0 mismatched at 1e-6.
- The reader is committed with its selftest before the read. Read once.

## Disclosures

- B2 was chosen after E236's Block 2 ablation, with Blocks 1–3 read; no table or seed here is fresh for it ([119](119-b2-follow-up.md)).
- B2 is inductive: it never sees the test rows while training. The comparison favours HyperImpute on that count.
- S0 timed these tables and saw which learners ran; it computed no score of any fill.

## Outcome

Read once, 2026-12-23 02:52 GMT-3, at `e76d6b8`: [report](../../reports/e242-hyperimpute.md). 216 items, 1,080 folds, 0 failed, one read only.

| block | better / none / worse | call |
|---|---|---|
| 1 | 21 / 20 / 7 of 48 | **no call**: p 0.0522 over 12 tables, median gap −5.7%; 2p 0.104, 5p 0.261 |
| 2 | 8 / 8 / 0 of 16 | **supported** |
| 3 | 5 / 2 / 1 of 8 | **supported** (MAR 3 / 1 / 0, MNAR 2 / 1 / 1; 5 / 3 / 0 at 2/7) |

- p ≥ 0.05, so Holm with GAIN cannot turn Block 1 into a call.
- **Beside, against B2:** `dist_score` 10 / 16 / 22, 2 / 6 / 8 and 1 / 1 / 6; `sw_score` 11 / 17 / 20, 3 / 6 / 7 and 1 / 1 / 6 (Blocks 1, 2, 3).
- B2 is worse on every rate of `wdbc`, on `splice` 20 and 40nan and on `texture_20nan`. The xgboost repair acted 629 times, on `cmc` and `churn` only.

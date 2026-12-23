# B2 against the simple baselines tuned on validation, Blocks 1 and 3 (E241; S3 / X29; pre-registered 2026-12-22 GMT-3)

Written and committed before any item of the study ran. It trains nothing: the runs are E237's
([119](119-b2-follow-up.md)); the only new computation is the tuned simple baselines on their folds, on the CPU.

- **The user's go (2026-12-22), verbatim excerpt:** "Quero rodar o X29 / S3 (referência simples ajustada:
  `scripts/experiments/baseline_budget_run.py` nas dobras do B2, Blocos 1 e 3 = 56 variantes × 3 seeds 7001–7003 = 168 itens, sem
  Bloco 2) separado e primeiro".
- **Source of the rules:** the user's message, which cites `projects/trident/protocol-b2-reads.md`, section S3. That file is not on
  medusa1 and was not consulted. What the message does not fix is marked "agent's choice" below; the user can amend it before the read.

## Items

- **Runner:** `baseline_budget_run.py`, default families (kNN 4 settings, HGB 12, LightGBM 12; ADR 0022), shrinkage at 60% and above as
  in E42. New option `BUDGET_FOLD_PREPROCESSING=fold`: each fold's numbers are scaled on its training rows, as B2's runs were
  (`FOLD_PREPROCESSING fold`). Default `table`, unchanged; any other value stops the runner. Each file records the flag.
- **Grid:** Block 1, the 12 tables of E236 × MCAR 20/40/60/80nan (runs `e237-b1-b2`); Block 3, `pendigits`, `letter`, `vehicle`, `biodeg` ×
  `marf_60nan`, `probit_60nan` (runs `e237-b3-b2`); seeds 7001–7003. 144 + 24 = 168 files, in `/scratch/diogoneiss/explore/e241-tuned/csv`.
- **Where:** medusa1, CPU only, one item per process, `OMP_WAIT_POLICY=PASSIVE`, one thread per process (`BUDGET_THREADS` and
  `OMP_NUM_THREADS` 1).

## Two tuned bars

| name | each family's setting is chosen on | role |
|---|---|---|
| **`tuned bar (masked)`**, from `<family>_tuned_masked` | the validation rows' observed cells, hidden by the fixed validation mask | **the fair comparison with B2 (H):** a deployed model could tune this way, as H uses no hidden truth |
| `tuned bar (oracle)`, from `<family>_tuned` | the validation rows' own gaps, against the complete table | the harder opponent, on the signal of the thesis's oracle K; beside |

- Each bar is the best of mean/mode and its three tuned families on the run's CV mean of induced `impute_score`, as ADR 0007 decision 8
  and ADR 0022 decision 3 choose it. That last pick uses the test folds, for both bars and for the untuned bar, and favours the bars. The
  oracle bar is the runner's `tuned_bar`; the masked one is computed by the reader from the same files.

## Measures and rules (fixed before the read)

- **Readout:** induced cells, `impute_score`, B2's headline, which is H. Lower is better. 15 fold pairs per variant.
- **Per variant and tuned bar, three intervals on B2 minus the opponent:** Nadeau–Bengio at test/train **1/4** (primary, the ratio of every
  E236–E240 read), Nadeau–Bengio at **2/7** (sensitivity D17: the folds train on 70% and test on 20%), and the older t rule beside
  (`report_common.verdict`: plain t interval and every seed agreeing).
- **Double requirement:** a **win** is better than both the untuned bar and the tuned bar; a **loss** is worse than either; otherwise
  **neither** (E44's rule, `new_tables_report.outcome`). Printed for Block 1 (48 variants) and Block 3 (8), for each tuned bar and interval.
- **Block calls on wins and losses (agent's choice, E237's thresholds):** supported if wins ≥ half the variants and losses ≤ 3 of 48
  (Block 1) or ≤ 1 of 8 (Block 3); refuted if losses > 12 of 48 or losses > wins (Block 1), losses > wins (Block 3); mixed otherwise. The
  call is the masked bar's at 1/4; every other combination is printed beside, with no call.
- **Wilcoxon, Block 1, the tuned bar alone:** two-sided signed-rank over the 12 tables, each table the mean over its 4 variants of
  B2's relative gap, as E236 does. The masked bar's p is the primary one; the oracle bar's is beside. Significant at p < 0.05.
- **Beside, no call:** the same tallies by rate, by table and by family of missingness (MAR, MNAR); which family wins each bar.

### Amendment 2026-12-22 21:55 GMT-3, before the read, no score of E241 seen (3 of 168 items done)

The user gave section S3's own thresholds ("a seção S3 de `projects/trident/protocol-b2-reads.md` usa os limiares abaixo (não os 3 de derrota do
E237)"). They **replace** the block calls marked "agent's choice", the masked bar as the bar of the call, and the 168-of-168 condition:

- **Which bar carries the call:** the **oracle** tuned bar (`_tuned`), as in the thesis. The masked bar (`_tuned_masked`), the fair comparison
  with H, is printed beside every call with the same thresholds and no call of its own.
- **Primary, Block 1 (48 variants, double requirement, Nadeau–Bengio 1/4):** supported with ≥ 26 wins and ≤ 6 losses (twice E200's 13 and 3);
  refuted with ≥ 16 losses or ≤ 12 wins; mixed otherwise.
- **Secondary, Block 1:** two-sided Wilcoxon over the 12 tables against the oracle tuned bar alone, called at p < 0.05.
- **Secondary, Block 3 (8 variants, double requirement):** the tally rule, supported with ≥ 4 wins and ≤ 1 loss, refuted with more losses than
  wins, mixed otherwise; MAR and MNAR counts beside.
- **No call:** Nadeau–Bengio at 2/7 (D17) and the older t rule, as before.
- **Coverage:** Block 1 is read with at least 44 of its 48 variants; an absent variant is neither a win nor a loss, and the thresholds do not
  scale. The reader reads only once every item has ended, and names each absent variant and why. For Block 3 the message gives no
  minimum: all 8 are required (agent's choice).
- **Disclosure:** the thresholds were given after this ticket had stated that Block 1 could not be "supported" under E237's, and with E237's
  29 / 13 / 6 against the untuned bar known. With them it still can: at most 29 wins (≥ 26 needed) and at least 6 losses (≤ 6 allowed),
  so only if tuning adds no loss and removes at most 3 wins. This supersedes the "cannot be supported" sentence below.
- **Where the thresholds come from (note of 2026-12-22 23:15 GMT-3, before the read):** the user states that ≥ 26 / ≤ 6 were already frozen in
  the wiki's commit `eac6645` (`projects/trident/protocol-b2-reads.md`) before E241 started, and were missing from this ticket's first
  version only because that file is not on medusa1. The wiki is not on this machine, so the agent has not checked the commit or its date.

## Checks before the read (no score printed)

- 168 of 168 files, no FAILED item, every file with 5 folds, finite scores and the fold-preprocessing flag at 1; the reader refuses a
  file without it.
- `scripts/explore/offline_mean_mode_check.py /scratch/diogoneiss/explore/e241-tuned/csv <e237-b1-b2> <e237-b3-b2>` exits 0: mean/mode equal to
  B2's runs on every fold, rtol 1e-6.
- The reader is committed with its selftest before the read. Read once. A FAILED item is reported and not rerun without the user's go.

## Disclosures

- **Half of the double requirement is already known.** E237 read B2 against the untuned bar on these cells: better / none / worse
  29 / 13 / 6 on Block 1 and 6 / 2 / 0 on Block 3. So at 1/4 there are at most 29 and 6 wins and at least 6 losses on Block 1 before any item
  runs: **Block 1 cannot be "supported" under the thresholds above** (losses ≤ 3); it can only be mixed or refuted. Block 3 is open, and so is
  the Wilcoxon against the tuned bar.
- **Not held out for B2:** it was chosen after Block 2's ablation, with E236's Blocks 1 and 3 already read ([119](119-b2-follow-up.md)).
- **Seen while preparing:** items of `diabetes`, `cmc` and `vehicle` (seed 7001) and single folds on seed 11 were run to a scratch directory for
  the mean/mode check and for timing; only seconds, file equality and the checker's output were looked at, no score. They are not used.
- Simple baselines only: missForest's tuning grid is not run, and nothing here speaks for it.

## Notes

- **2026-12-22 21:14 GMT-3, launched (no score read):** 28 workers of one thread each on medusa1's CPU, longest tables first, from the pinned
  snapshot `/scratch/diogoneiss/e241-code` (commit `29bcd64`). One thread was the fastest per item of 1, 2 and 4 on `cmc`, `letter`,
  `mfeat-zernike` and `splice`, and level on `texture`. The gate before the launch: `diabetes_20nan`, `diabetes_80nan` and
  `vehicle_marf_60nan`, seed 7001, mean/mode equal to B2's runs; `diabetes_80nan` byte-identical at 2 and 4 threads.
- **Reader, committed with its selftest before any file was finished:** `scripts/explore/e241_read.py`. Until every check above passes it
  prints the coverage only. It also refuses a file whose own `tuned_bar` is not the best member the reader finds.

## Outcome

**Read once on 2026-12-22 23:43 GMT-3** with the reader at `d8f988c`: 168 of 168 items done, none failed; mean/mode equal to B2's runs on all 56
variants (`offline_mean_mode_check.py`, exit 0). About 54 worker-hours, 2h28 of wall time. Report: `docs/reports/e241-tuned-bar.md`.

- **Primary, Block 1, double requirement against the oracle tuned bar, NB 1/4: MIXED**, win / neither / loss **21 / 18 / 9** of 48. Beside it,
  the fair comparison with H (masked bar): 21 / 20 / 7, which the same thresholds would also call mixed. At 2/7: 21 / 21 / 6 and 20 / 23 / 5.
- **Secondary, Block 1, Wilcoxon over the 12 tables against the oracle tuned bar alone: no call** (median table gap −3.0%, p = 0.077).
  Against the masked bar, beside: −3.2%, p = 0.042, B2 ahead.
- **Secondary, Block 3, double requirement: SUPPORTED**, 6 / 2 / 0 of 8 with either bar; MNAR 4 / 0 / 0, MAR 2 / 2 / 0.
- **What tuning changed against E237's 29 / 13 / 6:** 8 wins lost (`churn` at every rate, `cmc` 20 and 40nan, `diabetes_40nan`,
  `tic-tac-toe_40nan`) and 3 losses added with the oracle bar (`churn_80nan`, `diabetes_60nan`, `diabetes_80nan`), 1 with the masked bar
  (`diabetes_60nan`).
- **Where the 9 losses are:** `splice` at every rate, `diabetes` 60 and 80nan, `climate-model-simulation-crashes_20nan`, `tic-tac-toe_80nan`,
  `churn_80nan`. B2 wins every rate of `texture`, `mfeat-zernike` and `wall-robot-navigation`.
- In three of the losses (`climate` 20nan, `tic-tac-toe` 80nan and, with the masked bar, `splice` 80nan) the bar is mean/mode itself:
  there B2 is worse than imputing the mean or mode.

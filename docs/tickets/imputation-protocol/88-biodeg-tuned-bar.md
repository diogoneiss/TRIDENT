# Does the default's standing on `biodeg` hold against the tuned bar? (E199, T77; pre-registered 2026-12-01 13:00 GMT-3)

## Why

E195 ([ticket 84](84-biodeg-confirmation.md)) read the default on `biodeg` on fresh seeds as supported, better
than the bar's best baseline on 4 of 4 levels. Its stated limit: the untuned bar. In E197
([ticket 86](86-new-tables-confirmation.md)) the tuned bar moved three calls of twelve. This study computes the
tuned bar for E195's twelve runs and reads them against it. It trains nothing and uses no GPU.

The user's go: 2026-12-01, "ok, rode!", to my proposal of the same day (the tuned bar on `biodeg`, CPU only,
about 1 h).

- **Hypothesis:** the default decoder's fills on `biodeg` are better than the tuned bar's at every level.
- **Expectation, written before the tuned bar is computed:** wins at 20, 40 and 60nan and "neither" at 80nan, so
  "mixed". From the prior looks below: the untuned margins are 5% to 12% of the bar, E197's largest swing from
  tuning was about 3%, and E44 read `biodeg_80nan` as "neither" against the tuned bar on other seeds.

## Prior looks (what is already seen)

- **E195 read these twelve runs:** the decoder against the untuned bar (−0.0480, −0.0771, −0.1025 and −0.0506 at
  20 to 80nan, "better" on all four; the bar's best at 80nan is the mean fill) and against missForest (better at
  20 and 40nan, no difference at 60nan, worse at 80nan). Every scored imputer's means were printed.
- **E44 read `biodeg_80nan` against the tuned bar on other seeds:** "neither" (+0.0025), per ticket 84.
- **Not seen:** the tuned bar's scores on these seeds' folds. They do not exist yet.

## Design and rule (fixed before the tuned bar is computed)

- **Runs:** E195's, unchanged: `biodeg_20nan`, `_40nan`, `_60nan`, `_80nan` × seeds 1123/5813/2917, in
  `/scratch2/diogoneiss/trident-2026-11-30-biodeg-confirmation`.
- **The tuned bar:** E42's validation-only tuning of kNN, HGB and LightGBM on each run's folds, by
  `baseline_budget_run.py`, unchanged, on gorgona8's CPU with `OMP_NUM_THREADS=4`, written to
  `<state>/tuned_bar`. Its `impute/induced/baseline/tuned_bar/impute_score`. The reader asserts that its mean fill
  scores equal the run's within 1e-6: the same folds and mask.
- **ADR 0026:** `biodeg` is a confirmation table. Tuning the baselines on each fold's validation rows is the
  opponent's procedure, as in E197; nothing of TRIDENT's is tuned or chosen.
- **Per variant** (E44's, as in E197): each difference (decoder minus opponent, 15 fold pairs) by
  `report_common.verdict` with a margin of 1% of the opponent's mean. **Win:** "better" against both the bar and
  the tuned bar. **Loss:** "worse" against either. **Neither** otherwise. The calls against the untuned bar are
  E195's, already "better" on all four, so a variant's outcome here turns on the tuned bar alone.
- **Study-level call, ticket 84's counts over the four levels:** **supported** with a win on all four,
  **refuted** with a win on none, **mixed** otherwise.
- **Beside, no call:** the block reprints what E195 read (the untuned bar, the strong tier, the means).
- **What it cannot say:** `biodeg` is a table the defaults have seen (ADR 0026), so this is a confirmation on fresh
  seeds, not on a new table; MCAR only; one seed set; the decoder's scores were seen before this rule was written.
- **What follows:** no default change and no ADR. E195's Outcome is untouched; a dated pointer is added to it.
- **Read once,** with the twelve tuned-bar files done, by
  `uv run --python 3.11 python -B scripts/experiments/biodeg_tuned_report.py`, which refuses a missing file.

## Before the tuned bar (by script)

- `biodeg_tuned_report.py --selftest`: passed (the study call on five fabricated counts and the summary line).

## Outcome

Not read yet.

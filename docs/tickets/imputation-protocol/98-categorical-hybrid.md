# Do E201's losses of the deployable hybrid to TabPFN on categorical tables repeat on fresh seeds? (E211; pre-registered 2026-12-07 21:56 GMT-3)

This ticket was written and committed before the study's first cell. The smoke units run on seed 999 under their own
tag and directory, and print no score.

- **Why:** E201 ([90](90-new-tables-hybrid.md)) read ADR 0031 decision 6's deployable hybrid (`table_tabpfn`: H and
  TabPFN v2 blended by E89's `table` rule, chosen on hidden observed validation cells) on twelve tables nothing was
  developed on. It was worse than H on none of 48 variants and worse than TabPFN on 3 (`tic-tac-toe_20nan`,
  `cmc_80nan`, `splice_20nan`), one more than its rule allowed: mixed, no call. All three losses sit on mostly
  categorical tables. This study asks whether that repeats on fresh seeds, which is what a narrower decision 6 would
  need.
- **The user's go (2026-12-07):** the answer "Híbrido nas categóricas (Recomendado)" to my question of about 21:20
  GMT-3 (asked twice; the same answer both times), after the user classed E206 to E210 complete and chose to leave
  decision 6 untouched ("Manter sem tocar na ADR").
- **Task:** T83 (new).
- **Code:** `scripts/experiments/categorical_hybrid.py`, new: E201's runner (`new_tables_hybrid.py`) unchanged, with its
  study globals replaced (experiment tag, state directory, seeds, variants, table costs) and its own rule, summary,
  check and self-test. `E211_SMOKE=1` switches to seed 999, the tag `categorical-hybrid-smoke-2026-12-07` and
  `/scratch/diogoneiss/e211-smoke`. `--selftest` passes. Two annotations widened to `tuple[int, ...]` (`SEEDS` in `new_tables_hybrid.py` and
  `deployable_hybrid.py`), no behaviour change, so the replaced seeds type-check. The unit suite passes (547, with the
  mypy strict gate).

## What this study is and is not (disclosures)

- **The tables were chosen after seeing E201:** they are the tables where it lost. Regression to the mean favours
  "does not repeat" or "not settled"; a "repeats" here is the stronger reading.
- **Confirmation tables (ADR 0026):** `tic-tac-toe`, `splice` and `cmc` are confirmation tables, never tuned on. Using
  them to decide an exclusion from decision 6 spends that role for this rule; the user accepted it with the go.
- **`kr-vs-kp`** is a development table, already read under decision 6 in E174 on three seed sets. It is beside, no
  call. `kr-vs-kp_20nan` resolves to its promoted file (`datasets/hiperparams/kr-vs-kp/kr-vs-kp_20nan.imputation.json`,
  unchanged since 2026-10-03, so E174 ran it the same way); the other 15 variants resolve to the defaults (hash
  `960d39b627d0`, E201's).
- **Never pooled with E201**, which stands as read. **No change to decision 6 follows** from this study by itself; that
  is the user's decision.
- **The rule is mine**, written here before the first cell; it is not a scaling of E174's limits (scaled to 12
  variants they round to "any loss refutes").
- **Seen before this ticket:** E201's whole outcome on these twelve variants (seeds 7311/8039/7969), and E174's on
  `kr-vs-kp`. Nothing on the new seeds.
- **Expectation, written before the first cell:** "not settled" about 45, "does not repeat" about 30, "repeats" about
  25. I expect `splice_20nan` worse again more than the other two.

## Design and rule (fixed before the first cell)

- **Variants:** `tic-tac-toe`, `splice`, `cmc` (primary, 12) and `kr-vs-kp` (beside, 4) at 20, 40, 60 and 80nan, the
  variants already in `datasets/` (MCAR): 16 variants.
- **Seeds:** 5741, 3325, 4470: the first three of `numpy.random.default_rng(202612072140).integers(1000, 10000, 12)`
  found by `git grep -w` in no tracked file outside `datasets/datasets_raw/`, in no parameter or tag with "seed" in its
  key in the live store, and in no state directory name (6225, 6503, 8438, 5834, 2656, 6887, 5521, 7836 and 4092 were
  passed over for repository hits; by script on this date). Five folds.
- **Runs:** E201's unit unchanged: `deployable_hybrid.train` (arm H, `--decode_checkpoint loss --decode_calibration
  none`, MLflow tag `experiment = categorical-hybrid-2026-12-07`), then offline `hybrid_selection_rules.cells` (TabPFN v2
  refit per training fold) and `missforest_hybrid.add_missforest`: 48 units.
- **Readout and verdicts:** E201's: induced `impute_score`, lower better; each pair over 15 fold pairs by
  `report_common.verdict`, margin 1% of the opponent's mean.
- **Primary, on the 12 confirmation variants:** count the variants where `table_tabpfn` is worse than TabPFN and where
  it is worse than H.
  - **repeats:** worse than TabPFN on 2 or more of 12;
  - **does not repeat:** worse than TabPFN on none and worse than H on none;
  - **not settled:** otherwise.
- **What each call would mean, written now:**
  - **repeats:** the hybrid's losses to TabPFN on these mostly categorical tables are not one seed set's accident;
    narrowing decision 6 away from such tables has a basis. Any 2 of 12 count, not E201's same three.
  - **does not repeat:** E201's losses are not confirmed on fresh seeds. This reads "not confirmed", not "the hybrid
    is safe on categorical tables": a per-variant "no verdict" counts toward it, and no margin is claimed.
  - **not settled:** no call; the per-table counts are the result.
- **Beside, no call:** E201's three variants, each with its verdict against TabPFN on the new seeds; `kr-vs-kp`'s four
  with both primary pairs; E201's secondary pairs (`table_missforest − H`, `crossfit − table_tabpfn`, `H − tabpfn`);
  H, TabPFN and `table_tabpfn` each against the untuned bar as the runs score it; counts per table and at 80nan.
- **What it cannot say:** four tables, MCAR only, one seed set, the untuned bar only; TabPFN v2 as pinned.
- **Read once,** with 48 units done, by `uv run --python 3.11 python -B scripts/experiments/categorical_hybrid.py
  --tally` on medusa1, which refuses a partial set. Before it, no score printed: the shape of every unit's files and
  `grep -c` on the logs (an H log has its score on the `CELL_DONE` line; a failed offline assert prints one).
- **A crashed unit** is fixed and rerun from the start, with a dated note. A table the offline step cannot run is
  dropped with a dated note; the rule's counts stay as written on the variants left.

## Machine and cost (fixed before the first cell)

- **medusa1 only** (ADR 0035 by construction), state `/scratch/diogoneiss/trident-2026-12-07-categorical-hybrid`. All
  three seeds over both cards: 5 training queues a card (10 trainings logging at once, below the pool exhaustion E201
  hit at about forty), 2 offline lanes a card, 4 BLAS/OpenMP threads per offline lane and 2 per queue, as E201. Runs log
  through the leader (`MLFLOW_TRACKING_URI`, a login shell); an offline unit starts 15 minutes after its run is logged
  done, as E201's lane script does.
- **Before the first cell:** medusa1's checkout pulled to this commit; the 16 variant files compared by sha256 with
  gorgona8; `--check` and `--selftest` there.
- **Smoke first:** `splice_20nan` and `kr-vs-kp_20nan` at seed 999, one per card, then their offline cells. It checks
  that the replaced globals reach every step: the run carries the smoke tag, and nothing new appears in E201's state
  directory. Clocks only.
- **Cost:** the user approved "about 3 h" from E208's pace, a different pipeline. Re-based on E201's medusa1 lines
  (`splice` H cells about 35 min and refits 20 to 27 min with six queues a card; `cmc` and `tic-tac-toe` H cells 20 to
  45 min), 48 units on 10 queues come to about 3 to 4.5 h; `kr-vs-kp` is unmeasured. The smoke settles it; if it
  projects above 5 h, I go back to the user before the full launch.
- **Fallback, on scheduling grounds only, with a dated note:** a unit not started may move between cards; if a card
  drops, its unfinished units rerun from the start on the other. No score is read to decide any of this.


## Note (2026-12-07 22:53 GMT-3): smoke passed, full study launched

- **Before the first cell:** medusa1's checkout pulled to 0f1e46e; the 16 variants' files, column-type files and the
  three tables' split files compared by sha256 with gorgona8, identical (`tic-tac-toe_split.json` is absent on medusa1
  and unused: with `cv_folds=5` the folds are built, not read, as in E201); `--selftest` passed there and `--check`
  printed `960d39b627d0` for the 12 confirmation variants.
- **Smoke (seed 999, clocks only, no score printed):** H cells alone on a card: `kr-vs-kp_20nan` 11 min, `splice_20nan`
  21 min; offline cells 5.5 and 13 min (missForest equal to the run's on 5 folds); no traceback; `CELL_DONE` once in
  each H log. The leader's store holds 4 FINISHED runs under the smoke tag (two runs and their mirrors); E201's state
  directory holds 8105 files before and after. Projection: 48 H cells on 10 queues, about 3 h with the offline tail,
  under the 5 h that would have sent it back to the user.
- **Launched 22:53 GMT-3** by `launch.sh` in the state directory: 10 training queues (odd on GPU 0, even on GPU 1),
  2 threads each, and 4 offline lanes (2 a card), 4 threads each; the lane script is E201's with the state directory
  and runner changed. Card memory 8.7 and 8.3 GB with ten cells; load 19.


## Note (2026-12-08 01:04 GMT-3): all 48 units done; checks before the read (no score)

- Training 22:48:59 to the last offline unit at 01:00:55 GMT-3 (2 h 12 min); 10/10 queues and 4/4 lanes complete,
  no `FAILED` line, nothing set aside, no traceback in any log.
- 48 H logs, each with `CELL_DONE` exactly once (counted, not printed); 48 offline logs ending `DONE` (missForest equal
  to the run's); every unit has exactly one finished run and `cells-mf/.../selection_fold_5.csv`.
- The leader's store: 48 parent runs (`is_mirror = false`) under `categorical-hybrid-2026-12-07`, 96 with mirrors, all
  FINISHED. E201's state directory still 8105 files. medusa1's checkout at 0f1e46e; no code change since.

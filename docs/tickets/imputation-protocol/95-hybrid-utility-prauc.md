# By downstream PR AUC, does the deployable hybrid close the gap to TabPFN's fill that E205 found? (E208; pre-registered 2026-12-06 12:46 GMT-3)

This ticket was written and committed before the study's first cell. The smoke units below run on seed 999, write to a
scratch directory, and print no PR AUC.

- **Why:** E205 ([92](92-imputer-prauc-tabpfn.md)) found TRIDENT's fill (arm A, the checkpoint K) **lower than
  TabPFN's** by downstream PR AUC under MCAR (−0.0078 [−0.0110, −0.0045], 180 pairs) and MAR (−0.0070 [−0.0102,
  −0.0038], 90 pairs), with no verdict under MNAR (+0.0044 [−0.0016, +0.0104]); E207 ([94](94-imputer-prauc-mnar-fresh.md))
  had no verdict under MNAR on fresh seeds (−0.0027 [−0.0079, +0.0024]). ADR 0031 decision 6 offers a deployable output
  that hedges between H and TabPFN (`table_tabpfn`). Its `impute_score` was read on many variants; its downstream use
  never was. This study asks whether it closes E205's gap.
- **The user's go (2026-12-06):** "vamos fazer 1, 3 e 4 nas duas maquinas" (this is proposal 1); then, asked for
  the scope, "Uma decisão por mecanismo", and for the margin, "0,005". It runs whole on medusa1.
- **Task:** T81 (part B: does the downstream reading of TRIDENT's fill against the strong imputers change under PR AUC?).
- **Code (new, no existing file changed):**
  - `scripts/experiments/hybrid_utility_cells.py`: `train` is `deployable_hybrid.train` (H with the hidden observed
    validation cells) with MLflow off; `cells` is `hybrid_selection_rules.cells` (TabPFN v2 refit per training fold),
    with H's run found from its one finished results directory instead of the store; `--units`, `--todo`, `--selftest`.
  - `scripts/experiments/hybrid_utility.py run`: the downstream units, `--selftest`.
  - `scripts/experiments/hybrid_utility_prauc.py`: `--units`, `--check`, `--repro`, `--tally`, `--selftest`.
  - All three self-tests pass on fabricated data and mypy (strict) passes on the three files.

## Design (fixed before the first cell)

- **Variants:** E147's 22, by mechanism:
  - **MCAR (12):** `kr-vs-kp`, `spambase`, `credit-g` at 40, 60 and 80nan; `vehicle_60nan`, `biodeg_60nan`, `kc2_60nan`
    (`decode_metric_run.VARIANTS` as written, before `imputer_utility_cells` rebinds it).
  - **MAR (6):** `kr-vs-kp`, `spambase`, `credit-g`, `vehicle`, `biodeg`, `kc2` at `marf_60nan`.
  - **MNAR (4):** `spambase`, `vehicle`, `biodeg`, `kc2` at `probit_60nan`.
- **Table roles (ADR 0026):** `kr-vs-kp`, `spambase`, `credit-g`, `vehicle` and `kc2` are development tables. `biodeg`
  is a confirmation table: nothing here is tuned or diagnosed on it. It is not clean for this question either:
  `biodeg_80nan` was in E82's `HARD` set, on which E89 chose the `table` rule, before ADR 0026 made `biodeg` a
  confirmation table.
- **Seeds:** 5311, 6823, 7457, in no store parameter or tag, script, state directory or ticket as a seed (checked on
  both servers). Five folds.
- **H cells (GPU):** `deployable_hybrid.train` per (variant, seed): `--decode_checkpoint loss --decode_calibration
  none`, the checkout's imputation defaults otherwise, five fold ledgers, and E82's read of the validation split's
  observed cells, hidden in 5 groups and filled by the fold's H (`selection/`). **MLflow off**: E201 lost time to the
  follower store's lag and the leader's connection pool; nothing here reads the store. H's run is found on disk (one
  `metrics/cv_summary.json` under the unit's results directory) and read through `report_common.fold_table` as a
  `file://` run with checkpoint `loss`. 66 cells.
- **TabPFN refits (GPU):** `hybrid_selection_rules.cells` per (variant, seed), unchanged: TabPFN v2 refit on each fold's
  training rows fills the test split's induced cells and, group by group, the selection cells; it asserts, fold by
  fold, that H's ledger scores what the run logged. 66 units.
- **Downstream units (CPU):** `hybrid_utility.py run` per (variant, seed), 66 units. The fills of a fold's test gaps:
  - `naive` (training rows' mean/mode);
  - `H` (the cells file's `model` column, asserted equal to H's own fold ledger cell by cell);
  - `tabpfn` (the cells file's `tabpfn` column);
  - `table_tabpfn`, ADR 0031 decision 6's blend: `rules.table_rule` on the fold's selection cells (one numerical weight
    `w` from (0, 0.25, 0.5, 0.75, 1), `w·H + (1 − w)·TabPFN` on numerical cells, residuals scaled by each column's
    training sd; one categorical pick, TabPFN only if strictly more selection cells right), applied with
    `weights.apply` as `rules.scores` does;
  - `truth` (the ledger's `actual`).

  Learners and protocols are E147's, imported: logistic regression and E146's MLP; `complete` (fitted on truth-filled
  rows outside the test fold, scored on the test fold as each method filled it) and `own` (fitted on the method's own
  filled rows). PR AUC is E203's `_pr_auc` (macro one-vs-rest average precision over the test fold's classes).
  Each row also records the fold's numerical weight and categorical pick (empty where the table has no cell of that
  kind: `spambase`, `vehicle`, `biodeg` and `kc2` have only numerical columns, `kr-vs-kp` only categorical ones,
  `credit-g` both, 7 and 13; checked with `prepare_dataset` on 2026-12-06), whether the blend's fill equals TabPFN's
  or H's exactly, the host and the thread settings. So a
  categorical pick exists only on `credit-g` and `kr-vs-kp`, a numerical weight on every table but `kr-vs-kp`. 100 rows per unit.
- **Machine and lanes:** everything on **medusa1** (gorgona8's GPU is down), so every (variant, seed) pair is whole on
  one machine (ADR 0035). State `/scratch/diogoneiss/trident-2026-12-06-hybrid-utility`; the CSVs are copied back to
  `/scratch2/diogoneiss/trident-2026-12-06-hybrid-utility` for the read. One chain (`chain.sh`, copied into the state
  directory, never edited while it runs, a `STOP` file stops it between items, `progress.log` in GMT-3):
  - H cells: 4 lanes, 2 per card, `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=8` each (32 of medusa1's 64
    cores; another study uses 16). E207's four lanes at the default 64 threads each stalled for 7 h.
  - TabPFN refits: 2 lanes, one per card, threads 4.
  - Downstream units: 4 lanes on the CPU, no GPU, threads 4 (E206: the BLAS thread count changes logistic fits, so
    the setting is fixed for every unit). Beside them, `--repro` on card 0, threads 4 (below).
  - Where it is written: each downstream row records its host and its thread setting, and `--check` fails unless the
    66 units show one host and one set setting. The H cells' and the refits' settings are only in `progress.log`'s
    start line; their host is held by the chain, which refuses to start on any host but medusa1 (hostname `medusa`).
  - Units are dealt by E82/E44's minutes a cell (`hybrid_confirmation.MINUTES`), `spambase` first. Each stage halts
    the chain unless all 66 units pass its marker (H: one finished run and `selection_fold_5.csv`; refit:
    `scale_fold_5.json`, the last file `cells` writes; downstream: one CSV each). A listing that fails halts the chain
    rather than reading as nothing left (tested with a failing interpreter).

## Measures and rule, fixed now (`hybrid_utility_prauc.py --tally`)

- **Primary, three calls, one per mechanism (MCAR 180 pairs, MAR 90, MNAR 60), never pooled with E205 or E207 and
  never with each other:** `table_tabpfn − tabpfn` by PR AUC, `complete` protocol, mean of the two learners, paired by
  (variant, seed, fold), `report_common.verdict` over the per-seed arrays as in `imputer_prauc_mnar.py` (95% t interval
  of the pooled pairs, every seed's mean on the same side): **hybrid higher, lower, or no verdict.**
- **Non-inferiority, margin 0.005, fixed now:** the hybrid *does not lose* when the interval's lower end is above
  −0.005. **The margin was chosen after E205's −0.0078 had been read**, as a gap smaller than the one E205 found; it is
  not derived from a downstream need.
- **Meaning, fixed now (per mechanism):**
  - *higher:* the hybrid's fill is ahead of TabPFN's by downstream PR AUC; E205's gap is closed and reversed for this
    output. A sentence names both studies: E205's gap was TRIDENT's K, this is the hybrid built on H.
  - *no verdict and does not lose:* closed within the margin: the hybrid is not worse than TabPFN's fill by 0.005 or
    more. Not "equal".
  - *lower and does not lose:* narrowed, not closed: lower than TabPFN's fill, by less than the margin.
  - *lower and a loss of the margin not ruled out:* the gap stays for the hybrid too.
  - *no verdict and a loss of the margin not ruled out:* unsettled; nothing is claimed.
  - **MAR and MNAR are outside ADR 0031 decision 6's scope**: synthetic MAR and MNAR stay outside (E93, E167; E93
    found the hybrid worse than H on `spambase_probit_60nan`, again in E167). The decision's scope is MCAR plus, since
    November, the MIMIC-IV transplant variants and the two MIMIC-IV tables with natural gaps; none is in this study. Their calls describe the blend's downstream use
    there; they do not extend the decision, which would be the user's call and an ADR amendment. The printout says so
    on those lines.
  - Of the 12 MCAR variants, six (`kr-vs-kp` and `credit-g` at 40 to 80nan) are among decision 6's 17 named variants
    and E174's 26 MCAR variants (`hybrid_fresh_seeds.MCAR`; by `impute_score` at 101/202/303, worse than H on none,
    worse than TabPFN on `credit-g_80nan` only). The other six (`spambase` at 40 to 80nan, `vehicle_60nan`,
    `biodeg_60nan`, `kc2_60nan`) are in neither list: decision 6 makes no claim on them.
  - No default and no ADR changes in any case.
- **Beside, no call:** `H − tabpfn` (E205's comparison with H in place of K), `table_tabpfn − H`, macro-F1 for the
  primary pair, own-rows PR AUC for the primary pair, per-variant means (no interval), mean PR AUC by method and
  mechanism, the distribution of the chosen weights and picks by mechanism, and, per mechanism, the number of pairs
  where the rule took TabPFN whole (the blend's fill equals TabPFN's, so the pair's difference is 0 by construction)
  with the primary on the other pairs.

## What it cannot say

- **Seen scores:** E205's and E207's PR AUC and macro-F1 for TRIDENT A and TabPFN; E147's levels; the hybrid's
  `impute_score` on E89 to E95, E163/E166, E165, E167 to E172 (the cross-fit side-pick studies; E169's list holds
  `spambase`, `credit-g`, `vehicle` and `biodeg` at `marf_60nan`, `kr-vs-kp` at 40 to 80nan and `credit-g` at 60
  and 80nan; E172's holds all four `probit_60nan` and five of the six `marf_60nan` variants), E174 (on six of the 12
  MCAR variants here) and E201, all at other seeds (never worse than H on decision 6's MCAR variants; mixed under
  synthetic MAR and MNAR, worse than H on `spambase_probit_60nan` in E93 and E167). No downstream score of H or of the hybrid has been computed on any seed. The
  margin was fixed after E205 (above).
- **H, not K:** E205's gap is K's; the hybrid is built on H (ADR 0024's deployable readout). `H − tabpfn` beside shows
  how much of any change comes from H itself; it carries no call.
- **TabPFN's fill is medusa1's.** E205 found TabPFN's refit differs between gorgona8 and medusa1 fold by fold (28 of
  330 rows equal), with no shift. Both sides of the primary share one `tabpfn` column per fold, refit once on medusa1.
- **Folds where the rule takes TabPFN whole add exact zeros.** With weight 0 (or no numerical cell) and pick 0 (or no
  categorical cell), the blend's fill is TabPFN's, and under `complete` the same fitted learner scores the same
  table, so the pair's difference is 0.000. On `kr-vs-kp` (all categorical) every fold is H's fill or TabPFN's whole.
  Such zeros pull the mean toward 0 and narrow the interval, favouring "closed within the margin": part of a no-loss
  reading may come from the rule picking TabPFN, not from a better blend. The count and the primary on the other
  pairs are printed beside, no call; the registered rule is unchanged.
- **TabPFN's categorical path is reproduced on one fold only** (`credit-g_marf_60nan`); `kr-vs-kp`'s refit is
  reproduced only in the smoke.
- Nothing was tuned for PR AUC. The `table` rule was chosen in E89 on E82's seeds by `impute_score` (with
  `biodeg_80nan` among its variants, above). One MAR family (`marf`) and one MNAR family (`probit`), both at 60nan.

## Checks before the read (no score)

- **`--check`:** 66 of 66 units; 100 rows per (variant, seed); the five methods, two learners, two protocols; PR AUC
  and macro-F1 finite on every row; on every fold a numerical weight on the grid or a pick in {0, 1} (empty only where
  the table lacks that kind), the same on all of the fold's rows; pairs per mechanism 180, 90, 60; one host and one
  thread setting, none unset. Any miss fails the check; a missing, short or duplicated unit stops the read.
- **`--repro`, before the read, one fold per mechanism** (`spambase_40nan`, `credit-g_marf_60nan` (7 numerical and 13
  categorical columns, so TabPFN's categorical fill is compared too), `spambase_probit_60nan`, seed 5311, fold 1), run
  by the chain on medusa1 beside the downstream units with the refit lane's settings (threads 4, card 0), into
  `repro.txt`; `progress.log` gets the counts only:
  TabPFN v2 is refit on that fold's training rows and its fill of the test cells compared with the cells file's
  `tabpfn` column. *Reproduces* means every cell equal (numerical difference exactly 0). **A miss is recorded as a
  deviation and does not stop the read**: both sides of the primary use the one stored column, so a non-deterministic
  refit limits only what may be said of TabPFN's fill outside this study.
- Every H cell's log has `CELL_DONE` and no traceback (lines counted, never printed); every refit logs `DONE`.

## Cost and its basis (an estimate, to be replaced by the smoke)

- **H cells:** E207's smoke cells alone on a card: `spambase_probit_60nan` 12.9 min, `kc2_probit_60nan` 2.5 min (no
  selection read); E207's rerun took 20 cells in 29 min at 4 lanes with 12 threads each; E201's H cells with the selection read took 27 to
  44 min a cell on medusa1 with MLflow on (larger tables; the figure from this study's planning pass, not re-derived
  here). Per seed, 5 `spambase` cells at 13 to 25 min, 4 `kr-vs-kp`
  at 5 to 12 and 13 small ones at 2.5 to 6: about **1.5 to 3 h** on four lanes for the 66.
- **TabPFN refits** (the `DONE ... ledger equals the run's H on 5 folds, N s` lines, durations only):
  - medusa1, E95 (`trident-2026-10-29-hybrid-20nan`): `spambase_20nan` 24 to 46 min a unit, `kr-vs-kp_20nan` 6 to 8,
    `biodeg_20nan` 6 to 7, the others under 3.
  - medusa1, E169 (`trident-2026-11-09-hybrid-crossfit-generality`, the same step as here, `rules.cells` through
    `hybrid_fresh_seeds.cells`; its `gpu1` lanes, two units started together at 22:42 GMT-3 on 2026-11-09 per its
    `progress.log`; threads 4 and card 0 having fallen off the bus just before are from this ticket's review, not
    re-derived): `kr-vs-kp_60nan` 213 and 215 min (seeds 7 and 42).
    Whether that is that night's outlier or medusa1's pace at 60nan is not established; medusa1 has no other
    `kr-vs-kp` figure above 20nan.
  - gorgona8 (E89 to E95): `spambase` 39 to 80 min, `kr-vs-kp` 1 to 20 (`kr-vs-kp_60nan` 8 to 15), `biodeg` 1 to 9,
    the others under 6.
  - At 25 to 80 min a `spambase` unit and 6 to 20 a `kr-vs-kp` unit, the 66 refits take **about 4 to 14 h** on two
    lanes, 15 `spambase` units being most of it. If the 12 `kr-vs-kp` units ran at E169's pace they would add about
    20 h on two lanes. The smoke times `kr-vs-kp_60nan` on medusa1 to settle which.
- **Downstream units:** E205 ran 132 units in about 40 min; these 66 on four CPU lanes, **about 15 to 40 min**. The
  three `--repro` folds run beside them (about a fifth of a unit's refit each).
- **In all about 6 to 18 h**, mostly the refits; **up to about 38 h** if `kr-vs-kp` refits run at E169's pace. An
  estimate; the smoke's measured times replace it before launch.

## Smoke (scratch directory `/scratch/diogoneiss/e208-smoke`, seed 999, no PR AUC)

- To run before launch, recorded here with times: four units, `spambase_40nan`, `kr-vs-kp_60nan`, `credit-g_60nan`
  and `vehicle_60nan`, through `HYBRID_UTILITY_SMOKE=/scratch/diogoneiss/e208-smoke chain.sh` on medusa1. The brief
  named the first and last; the other two were added so that each of the four H lanes gets one unit (two per card,
  the study's concurrency, the load at which E207 stalled) and so that the downstream step meets a real
  all-categorical and a real mixed table. Then the refits (two lanes), the downstream units, and `--repro` on
  `spambase_40nan`, `credit-g_60nan` and `kr-vs-kp_60nan` (seed 999, fold 1; counts only, no score), at the study's
  lanes and threads; then `--check` on the smoke directory. Its `--tally` refuses the smoke.
- The smoke's refit lanes carry unequal loads (one `spambase`, three small units), so its refit times are per unit,
  not a lane's total.
- Already done on gorgona8, read-only, no score printed: the files-only run lookup and `fold_table`/H readout, and the
  downstream loader (cells files against H's own ledgers, the blend's weights), on E201's `churn_20nan` seed 7311
  directory.

## Fallback

- A cell or unit that fails is rerun from the start with a dated note (what it left is moved aside, never deleted).
  If medusa1 stops, nothing moves to gorgona8 while its GPU is down; the study waits with a dated note. A cost far
  above the smoke-based figure is reported to the user before the read, without a score.

## Read once

- `hybrid_utility_prauc.py --tally`, once, after `--check` passes and the three `--repro` lines (`repro.txt`) are
  recorded. The
  printout goes into the Outcome unedited.

## Note (2026-12-06 13:34 GMT-3): smoke

- Smoke on seed 999, `/scratch/diogoneiss/e208-smoke`, 12:47 to 13:22 GMT-3, beside E210's two `gas-drift` cells on
  both cards (cost only). H cells at four lanes: `vehicle_60nan` 4.7 min, `credit-g_60nan` 5.5, `kr-vs-kp_60nan` 11.6,
  `spambase_40nan` 19.0. TabPFN refits: `vehicle` and `credit-g` about 1 min, `kr-vs-kp_60nan` 2.4 min (E169's
  213 minutes did not recur), `spambase_40nan` 14.5 min. Downstream units 5 to 10 s. `--repro`: 3 of 3 folds reproduce.
  `--check` (no score): 4/4 units, 100 rows each, finite scores, weights and picks on the grid, one host and one
  thread setting; exit 0, stderr empty.
- Projection from these times: about 2.5 h of H cells and 2.5 h of refits for the 66 units, so **about 5 to 7 h**, not
  the 6 to 38 h above. The full chain waits for the user's go, since the cost first proposed was 3 to 4 h.

## Note (2026-12-06 18:05 GMT-3): launch

- The user's go, 2026-12-06 (answer to the cost question): "Lançar agora". The full chain was copied to
  `/scratch/diogoneiss/trident-2026-12-06-hybrid-utility/chain.sh` and started at 17:55:19 GMT-3 (66 units, code
  861a2d6). Before launch: card 0 11.4 GB at 0% (E210's last seed-13 cell, done 17:55:44), card 1 2 MiB, load 0.24.

## Note (2026-12-06 21:55 GMT-3): checks before the read (no score)

- The chain ended at 21:47:27 GMT-3 (3 h 52 min, under the smoke's 5 to 7 h): `CHAIN DONE: 66/66 CSVs, failed items
  0`. The CSVs were copied to gorgona8 (`/scratch2/diogoneiss/trident-2026-12-06-hybrid-utility/csv/`, 66 files).
  `git diff --stat 861a2d6 HEAD -- scripts/ src/` is empty: the read runs the registered code.
- Logs on medusa1: 66 of 66 H-cell logs with `CELL_DONE`, 66 of 66 refit logs with `DONE`, no traceback in any of the
  331 log files.
- `--check`, exit 0, stderr empty, printout unedited:

  ```
  units 66/66
  rows per (variant, seed): min 100, max 100 over 66 units; methods ['H', 'naive', 'table_tabpfn', 'tabpfn', 'truth']
  PR AUC and macro-F1 finite on all 6600 rows: True
  folds 330: a numerical weight on 270, a categorical pick on 120, all on the grid
  pairs per mechanism: MCAR 180 (registered 180), MAR 90 (registered 90), MNAR 60 (registered 60)
  downstream hosts ['medusa']; thread settings [{'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4'}]: one host, one setting
  check passed
  ```

- `--repro` (`repro.txt`, the three result lines):

  ```
  REPRO spambase_40nan s5311 fold 1 on medusa (OMP_NUM_THREADS=4, MKL_NUM_THREADS=4, OPENBLAS_NUM_THREADS=4): 20903/20903 cells equal, largest numerical |difference| 0.00e+00 -> reproduces
  REPRO credit-g_marf_60nan s5311 fold 1 on medusa (OMP_NUM_THREADS=4, MKL_NUM_THREADS=4, OPENBLAS_NUM_THREADS=4): 1676/1676 cells equal, largest numerical |difference| 0.00e+00 -> reproduces
  REPRO spambase_probit_60nan s5311 fold 1 on medusa (OMP_NUM_THREADS=4, MKL_NUM_THREADS=4, OPENBLAS_NUM_THREADS=4): 31541/31541 cells equal, largest numerical |difference| 0.00e+00 -> reproduces
  ```

## Outcome (2026-12-06 21:56 GMT-3): three calls, one per mechanism

- Read once, 2026-12-06 21:56 GMT-3, on gorgona8 from medusa1's 66 CSVs, after the checks above (`--tally`, exit 0,
  stderr empty, into `/scratch2/diogoneiss/trident-2026-12-06-hybrid-utility/e208_read.txt`).
- **MCAR (180 pairs): lower and does not lose: narrowed, not closed.** `table_tabpfn − tabpfn` −0.0027 [−0.0046,
  −0.0009], every seed negative; the lower end is above −0.005. The rule took TabPFN whole on 48 of the 180 pairs
  (difference 0 by construction); on the other 132 pairs, beside and no call, −0.0037 [−0.0062, −0.0012], whose lower
  end is below −0.005. So the no-loss reading rests in part on the folds where the rule picked TabPFN, as the ticket
  warned; the registered call is unchanged.
- **MAR (90 pairs): lower, a loss of the margin not ruled out: the gap stays for the hybrid too.** −0.0032 [−0.0055,
  −0.0009]. Outside ADR 0031 decision 6's scope (synthetic MAR); this describes the blend's downstream use, it extends
  nothing.
- **MNAR (60 pairs): no verdict and does not lose: closed within the margin, not "equal".** +0.0018 [−0.0017, +0.0052],
  seeds +0.0026, +0.0027, +0.0000; the rule took TabPFN whole on 2 of 60 pairs only. Outside decision 6's scope
  (synthetic MNAR).
- **MCAR and MAR differ by a hair, not by mechanism.** Their intervals are nearly the same (−0.0027 [−0.0046, −0.0009]
  and −0.0032 [−0.0055, −0.0009]); the lower ends sit 0.0004 inside and 0.0005 outside a margin fixed after E205. The
  two labels, "narrowed" and "the gap stays", should not be read as a difference between the mechanisms.
- Beside, no call: H alone is lower than TabPFN under all three mechanisms (−0.0110, −0.0064, −0.0067), and the blend is
  higher than H under all three (+0.0082, +0.0032, +0.0085). Macro-F1 does not repeat the primary everywhere (MCAR
  lower, MAR no verdict, MNAR higher). Own-rows PR AUC, as printed: MCAR −0.0029 [−0.0054, −0.0003] lower, MAR −0.0033
  [−0.0071, +0.0005] no verdict, MNAR −0.0032 [−0.0083, +0.0019] no verdict; all three lower ends are below −0.005.
  Per variant, descriptive: the largest negative MCAR means are `spambase_80nan` −0.0214 and `spambase_60nan` −0.0069,
  both among the six MCAR variants outside decision 6's named list.
- **What it cannot say** (restated): the margin 0.005 was fixed after E205's −0.0078 had been read; E205's gap was
  TRIDENT's K, this hybrid is built on H; TabPFN's fill is medusa1's; nothing is pooled with E205 or E207, and no
  number here is subtracted from theirs. Six of the 12 MCAR variants are outside decision 6's named list.
- **Conclusion:** by downstream PR AUC, ADR 0031 decision 6's hybrid is lower than TabPFN's fill under MCAR by less
  than the margin (part of that rests on folds where it is TabPFN), lower under synthetic MAR with a loss of the margin
  not ruled out, and within the margin under synthetic MNAR; the MCAR and MAR labels differ by a hair. No default and no ADR change. Whether the study counts as complete is the
  user's call.

Printout, unedited:

```
## Primary: table_tabpfn − tabpfn by PR AUC, complete protocol, mean of logistic regression and the MLP, paired by (variant, seed, fold); non-inferiority margin 0.005
- MCAR: -0.0027 [-0.0046, -0.0009] seeds -0.0006, -0.0020, -0.0055 (180 pairs) -> lower; lower end above −0.005 -> lower, by less than the margin: narrowed, not closed
- MAR: -0.0032 [-0.0055, -0.0009] seeds -0.0058, -0.0013, -0.0025 (90 pairs) -> lower; lower end not above −0.005 -> lower: the gap stays [outside ADR 0031 decision 6's scope: synthetic MAR and MNAR stay outside (E93, E167)]
- MNAR: +0.0018 [-0.0017, +0.0052] seeds +0.0026, +0.0027, +0.0000 (60 pairs) -> no verdict; lower end above −0.005 -> no difference shown, and no loss of the margin: closed within the margin [outside ADR 0031 decision 6's scope: synthetic MAR and MNAR stay outside (E93, E167)]

## Beside, no call
### H − tabpfn, PR AUC
- MCAR: -0.0110 [-0.0147, -0.0072] seeds -0.0078, -0.0105, -0.0146 (180 pairs) -> lower
- MAR: -0.0064 [-0.0095, -0.0033] seeds -0.0098, -0.0041, -0.0054 (90 pairs) -> lower
- MNAR: -0.0067 [-0.0116, -0.0018] seeds -0.0047, -0.0067, -0.0085 (60 pairs) -> lower
### table_tabpfn − H, PR AUC
- MCAR: +0.0082 [+0.0053, +0.0112] seeds +0.0071, +0.0085, +0.0091 (180 pairs) -> higher
- MAR: +0.0032 [+0.0018, +0.0046] seeds +0.0040, +0.0028, +0.0029 (90 pairs) -> higher
- MNAR: +0.0085 [+0.0057, +0.0112] seeds +0.0074, +0.0094, +0.0086 (60 pairs) -> higher
### table_tabpfn − tabpfn, macro-F1
- MCAR: -0.0029 [-0.0056, -0.0003] seeds -0.0028, -0.0031, -0.0030 (180 pairs) -> lower
- MAR: +0.0009 [-0.0030, +0.0049] seeds +0.0000, +0.0029, -0.0000 (90 pairs) -> no verdict
- MNAR: +0.0065 [+0.0005, +0.0124] seeds +0.0125, +0.0022, +0.0046 (60 pairs) -> higher
### table_tabpfn − tabpfn, PR AUC, own rows
- MCAR: -0.0029 [-0.0054, -0.0003] seeds -0.0021, -0.0023, -0.0043 (180 pairs) -> lower
- MAR: -0.0033 [-0.0071, +0.0005] seeds -0.0034, -0.0004, -0.0061 (90 pairs) -> no verdict
- MNAR: -0.0032 [-0.0083, +0.0019] seeds -0.0002, -0.0045, -0.0049 (60 pairs) -> no verdict
### Pairs where the rule took TabPFN whole (the blend's fill is TabPFN's, the difference 0 by construction); the primary on the other pairs
- MCAR, TabPFN whole on 48 of 180; the other: -0.0037 [-0.0062, -0.0012] seeds -0.0008, -0.0028, -0.0079 (132 pairs) -> lower
- MAR, TabPFN whole on 3 of 90; the other: -0.0033 [-0.0057, -0.0009] seeds -0.0060, -0.0013, -0.0026 (87 pairs) -> lower
- MNAR, TabPFN whole on 2 of 60; the other: +0.0018 [-0.0017, +0.0054] seeds +0.0026, +0.0027, +0.0000 (58 pairs) -> no verdict

### Per variant, table_tabpfn − tabpfn by PR AUC (descriptive, no interval)
- MCAR: biodeg_60nan -0.0010, credit-g_40nan -0.0044, credit-g_60nan +0.0006, credit-g_80nan +0.0021, kc2_60nan -0.0012, kr-vs-kp_40nan -0.0007, kr-vs-kp_60nan +0.0000, kr-vs-kp_80nan -0.0013, spambase_40nan +0.0003, spambase_60nan -0.0069, spambase_80nan -0.0214, vehicle_60nan +0.0012
- MAR: biodeg_marf_60nan -0.0004, credit-g_marf_60nan +0.0000, kc2_marf_60nan +0.0057, kr-vs-kp_marf_60nan -0.0075, spambase_marf_60nan -0.0020, vehicle_marf_60nan -0.0149
- MNAR: biodeg_probit_60nan +0.0023, kc2_probit_60nan +0.0082, spambase_probit_60nan -0.0030, vehicle_probit_60nan -0.0003

### Levels, mean PR AUC (complete) by method and mechanism (descriptive)
mechanism       MCAR     MAR    MNAR
method                              
H             0.7589  0.8134  0.7798
naive         0.7331  0.7539  0.6755
table_tabpfn  0.7671  0.8166  0.7882
tabpfn        0.7699  0.8198  0.7864
truth         0.8834  0.8677  0.8657

### The table rule's choices, folds per value (H's numerical weight; categorical pick 1 = H, 0 = TabPFN)
- MCAR: weight 0: 7, 0.25: 24, 0.5: 49, 0.75: 43, 1: 12; pick TabPFN: 73, H: 17
- MAR: weight 0.25: 4, 0.5: 13, 0.75: 37, 1: 21; pick TabPFN: 10, H: 20
- MNAR: weight 0: 2, 0.25: 5, 0.5: 22, 0.75: 19, 1: 12; pick none
```

## Decision (2026-12-07 21:24 GMT-3)

The user classes E208 complete ("Completo"): run as registered; the margin's timing (fixed after E205, before E208) stays as written. ADR 0031 decision 6 left untouched, no note added (the user: "Manter sem tocar na ADR").

# Where on categorical columns does the default decoder lose, on kr-vs-kp and credit-g? A descriptive read by class, cardinality and determinedness (E209; pre-registered 2026-12-06 12:46 GMT-3)

This ticket was written and committed before the study's first unit. **It makes no call**: it registers which tables
are printed, and which deviations stop the read. Nothing in it changes a default or an ADR.

- **Why:** E61 ([16](16-categorical-deficit.md)) found that K's deficit to TabPFN on `kr-vs-kp` and `credit-g` (40–80nan)
  is spread over columns K already learns. No column was "stuck at the marginal", so T10's column weighting closed with
  no target. E61 split the deficit **by column**. It did not split it **by class within a column**, by a column's
  cardinality, or by how far the other features determine a column. Since then, the downstream studies E186–E189 found
  that the decoder's fill serves a forest worse than the gaps left missing on exactly these two tables
  (`kr-vs-kp` 40–80nan, `credit-g` 60–80nan). E188 ruled out calibration as the main cause of that loss on the two
  tables pooled and on `kr-vs-kp`; `credit-g` alone gave no robust read ([77](77-uncalibrated-utility.md)).
  This read describes where on the categorical cells the decoder errs more than each other imputer. It is the input
  to any later proposal, and is not one.
- **The user's go:** 2026-12-06, "vamos fazer 1, 3 e 4 nas duas maquinas" (this is proposal 3), then, asked whether to run it narrowed as an extension of E61 or drop it, "Rodar como extensão do E61". It runs on gorgona8, where its ledgers and E174's fills are.
- **Code:** `scripts/experiments/categorical_strata.py` (new: `run`, `determined`, `calibration`, `--units`, `--lanes`,
  `--check`, `--tally`, `--selftest`). Two environment variables: `STRATA_OUT` redirects the output (the smoke),
  `STRATA_POOL_THREADS` sets lightgbm's threads and is recorded in each gate file with the BLAS setting. It imports
  the baseline fitters from `src/training/` unchanged. It writes nothing to the store or to `src/`, and trains
  nothing.
- **Table roles (ADR 0026):** `kr-vs-kp` and `credit-g` are development tables. No confirmation table (`biodeg`,
  `nomao`, the twelve of `datasets/new_tables.json`) is read or diagnosed here, `splice` included, although E200 found
  the default losing there on all four levels.

## Design (fixed before the first unit)

- **Variants and seeds:** `kr-vs-kp` (36 categorical columns: 35 binary, 1 ternary, `katri`) and `credit-g`
  (13 categorical: 2 binary, 3 ternary, 4 with four classes, 3 with five, `purpose` with ten; plus 7 numerical) at
  20/40/60/80nan. Seeds 101/202/303, five folds: 24 (variant, seed) units, 120 folds.
- **The decoder's fills:** E184's K-arm ledgers, `/scratch/diogoneiss/trident-2026-11-19-sliced-loss/results/
  <variant>_s<seed>_K/<variant>/<timestamp>/imputation/imputation_fold_<k>_cells.csv`, induced population. These are
  the run's **headline** fills: K uncalibrated at 20nan, KC (ADR 0027's calibration) at 40–80nan. They are runs of the
  default at commit 40a90d8 (2026-11-19). Since then no commit has touched `src/` except classification-only changes.
- **TabPFN's and missForest's fills:** E174's per-cell files, `/scratch/diogoneiss/trident-2026-11-10-hybrid-thesis-seeds/
  cells/<variant>_s<seed>/test_fold_<k>.csv` (column `tabpfn`) and `cells-mf/…` (column `missforest`), joined by
  (row, column). E174's `model` column is H, not the decoder, and **is not read**.
- **The other eight baselines:** `mean_mode`, `knn5`, `knn10`, `hgb` (ADR 0007), `lgbm` (ADR 0017), `condexp`,
  `softimpute`, `ice` (ADR 0021). Each is refitted on the fold's training rows and asked for exactly the ledger's
  cells, as `metric_panel.main` refits them. lightgbm uses 4 threads, `STRATA_POOL_THREADS`, metric_panel's setting.
  missForest is not refitted; E174's fills are used instead.
- **Per fold, per categorical column and class** (the classes present in the fold's induced cells, plus the
  training-fold mode): cells, and for each of the 11 methods the correct and predicted counts. Each row also carries
  the training fold's class share, the column's cardinality, mode share and entropy. A column's per-column numbers
  (cells, wrong counts, per-class recall) are sums of its rows. The **majority class** of a column in a fold is its
  training-fold mode (`mean_mode_baselines`), the class `impute_score`'s naive fill uses and ADR 0027's calibration
  falls back to. Every other class is **rare**.
- **Determinedness (`determined`, once per table):** computed on the complete sibling table (`load_complete_sibling`),
  with the label dropped because the imputers never see it. For each categorical column: the 5-fold cross-validated
  accuracy (`KFold`, shuffled, `random_state` 0) of a fixed `HistGradientBoostingClassifier` (`max_iter` 200,
  `learning_rate` 0.1, `random_state` 0, the other categorical columns declared categorical) predicting the column
  from all other features, **minus the column's mode share**. If a split's training rows hold a single class, it
  predicts that class. This is a declared **oracle property of the table**: it uses rows that are test rows in some
  imputation fold, and makes no claim to be free of fold leakage. Columns are split into tertiles of it within each
  table.
- **Beside: calibration (`calibration`).** E188's KR runs (`/scratch/diogoneiss/trident-2026-11-23-uncalibrated-utility/
  results/<variant>_s<seed>_KR/`, both tables at 40/60/80nan, seeds 2718/6464/7272, 18 units) hold, in one ledger, the
  same model's calibrated (`induced`) and uncalibrated (`induced_uncalibrated`) fills of the same cells. The same
  per-class rows are written for those two fills. No TabPFN and no refits are involved. These seeds are never pooled
  with 101/202/303.
- **Twins:** metric_panel's twin stratum (test rows whose complete feature vector appears in the training fold) is
  **empty** on both tables: 0 duplicated complete feature vectors (probe of 2026-12-06, a count only). It is not
  printed.

## Integrity (each unit records it; `--check` reads it, no score)

- **Joins:** E174's (row, column) set must equal the ledger's induced cells on every fold, with no duplicate, and
  their categorical `actual` values must be equal. Otherwise `run` stops with an error. A count probe on 2026-12-06
  found the sets equal on 120 of 120 folds.
- **Gate tolerance: 1e-5** on a fold's `impute_score`, for every gate below. E182 found refits on gorgona8
  reproducing E181's logged scores to 3e-6. A drift that is not a number (no score on either side) is a miss.
- **Decoder gate:** the ledger's fold `impute_score` (every induced cell, numerical included) must equal the run's
  `impute/induced/impute_score`. A boolean probe through the script's own readers on 2026-12-06 found it equal within
  1e-9 on all five folds of `kr-vs-kp_20nan` s101 (uncalibrated headline), `credit-g_40nan` s101, `credit-g_80nan`
  s101 and `kr-vs-kp_80nan` s303 (calibrated headline); E174's files joined on all of those folds, and E174 holds no
  empty `tabpfn` or `missforest` fill on the two tables. If the gate fails anywhere, the read is refused.
- **Baseline gate:** each refit's fold `impute_score` must equal the run's logged
  `impute/induced/baseline/<name>/impute_score`. The gate files hold the drift and the thread setting only, never the
  score. **A method that misses the gate on any fold of a table, under the chosen setting, is dropped from every line
  of that table**, and `--tally` prints the drop. It stays on the other table if it passes there.
  - Possible, from E182 (seen): knn5, knn10 and ice refitted on gorgona8 missed E181's logged `kr-vs-kp` scores by up
    to 0.039. That was against E181's runs, not E184's, so whether these three are dropped on `kr-vs-kp` here is left
    to the gate.
- **missForest:** its drift from the run's logged missforest score is recorded but not gated, since E174's fill comes
  from a different refit.
- **E188 gate:** the calibrated and uncalibrated fold scores must equal the KR run's `impute/induced/impute_score` and
  `impute/induced/uncalibrated/impute_score`. A miss of either drops that table's lines from the beside read; it
  does not stop `--check` or the primary read. The beside units refit nothing, so their thread setting is not checked.
- **Whole units:** each unit writes its rows file, then its gate file, each to a temporary name renamed into place,
  so a gate file marks a complete unit and a killed lane leaves none. `--check` and `--tally` also refuse a rows file
  that lacks a fold, has different columns on different folds, or whose class rows do not sum to a column's cells.
- **Inputs:** `run` and `calibration` refuse a missing or duplicated run directory, ledger or E174 file, a fold
  count other than five, and an empty categorical fill. Every CSV is read with `keep_default_na=False`, so that
  `credit-g`'s category `none` (in `other_parties`, `other_payment_plans` and `own_telephone`) and any literal `nan`
  stay categories. The selftest checks both.

## The read, fixed now (`categorical_strata.py --tally`): descriptive, no verdict

- **Error rate** of a method in a stratum: 1 − correct / cells over the induced categorical cells, pooled over the
  three seeds and five folds. Printed as the decoder's error rate and, for each method, **the decoder's minus the
  method's** (negative means the decoder errs less). A last column gives decoder − TabPFN per seed.
- **Per variant (8):**
  1. the share of cells each method fills with the training mode, beside the truth's share;
  2. by class: majority against rare;
  3. on `credit-g` only, by cardinality in the complete table (not the training fold, which can miss a class at
     80nan): 2, 3–4, 5 or more classes (2, 7 and 4 columns);
  4. by determinedness tertile (12 columns each on `kr-vs-kp`; 4, 4 and 5, low to high, on `credit-g`).
- **Per table:** the determinedness of every column.
- **Beside, E188 (6 variants):** the share filled with the mode, and majority against rare, calibrated − uncalibrated.
- **No verdict, no interval, no threshold.** No reading here can open or close a study by itself. A later proposal
  that cites these tables (a class-balanced loss term, a change to the calibration, a per-class threshold) needs its
  own pre-registration: a flag defaulting to the old behaviour, an MLflow tag, and the project's rule on fresh seeds.

## What it cannot say

- **Seen before this ticket:**
  - per-variant aggregates on seeds 101/202/303 were printed: H, TabPFN, missForest and the hybrids in ticket 67
    (E174, line 128 for `credit-g_40nan`); E184's per-variant `sw_score` and `impute_score` reads; E182's refits of the
    baselines against E181's runs (seen: their gate drifts, knn5/knn10/ice off on `kr-vs-kp`);
  - E61 printed per-column K, TabPFN and mode errors at 40–80nan, at seeds 404/505/606 (other runs, same tables);
  - E186–E189 printed downstream reads on these tables, and E188 printed that the calibration changes 1.4–4.8% of
    categorical gap cells;
  - E200 found the default losing on `splice` (all categorical, a confirmation table, not read here).

  For this ticket, the integrity probes printed booleans and counts only: ledger equals headline, joins 120/120,
  0 duplicate feature vectors, cardinalities, and the 15-fold induced categorical cell counts (`kr-vs-kp` 69,012 /
  138,024 / 207,144 / 276,156; `credit-g` 7,800 / 15,600 / 23,400 / 31,200 at 20/40/60/80nan). No per-class or
  per-stratum error rate has been seen.
- **The calibration confound:** at 40–80nan the decoder's headline is KC. ADR 0027 answers a low-confidence
  categorical guess with the training mode. So, by construction, KC's majority-class errors fall and its rare-class
  errors rise against K's. The by-class split at 40–80nan therefore describes the calibrated output, not the model's
  ranking of classes. The mode-fill shares (1) and the E188 beside read show the size of this effect, on other seeds
  and without TabPFN. At 20nan the headline is uncalibrated.
- **No inference:** strata are pooled over seeds and folds, without intervals. The per-seed column shows only whether
  the sign repeats. Strata of columns (cardinality, tertile) hold few columns on `credit-g`.
- **Determinedness is an oracle of one fixed model on the complete table.** It ranks columns. It is not what an imputer
  can reach on a fold with gaps, and another model would rank them differently.
- **Two development tables only.** Nothing here generalises to the confirmation tables, which are not diagnosed.
- **The fills come from different runs.** The decoder's come from E184 (2026-11-19), TabPFN's and missForest's from
  E174 (2026-11-10), and the refits from this study. All are on the same folds and cells. Each (variant, seed) unit runs
  whole on gorgona8 (ADR 0035).

## Machines, lanes and threads

- **gorgona8 only, CPU, offline.** E210's TabPFN lane (one GPU process, 4 threads) shares the machine. Every input is on gorgona8's disks. Output goes to
  `/scratch2/diogoneiss/trident-2026-12-06-categorical-strata/{run,determined,calibration}/` (`STRATA_OUT` overrides
  it for the smoke).
- **The BLAS thread setting is chosen by the gate, never by results.** E206 found that the BLAS thread count changes
  logistic fits (ICE uses them). E184's own setting is unknown: its queue runner `c15_queue.sh` defaults to 2 threads,
  and the baseline cache's key does not include the thread count. The smoke (below) runs both smoke units under
  `OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=T` for T = 1, then 2, then 32 (the machine's count, as if
  unset). T is the setting under which the decoder passes on both units and the most (table, method) gates pass;
  ties go to the earlier T. The methods that fail under it are dropped on that table, as registered above.
  - If lgbm fails under every T, one more smoke runs at the chosen T with `STRATA_POOL_THREADS=8`, lightgbm's module
    default during training. 8 is kept if lgbm then passes.
  - The choice of T and of the pool P (4 or 8), and the DONE lines, go in a dated note before the launch.
- **Lanes:** four lanes, each with explicit threads (`--lanes 4` deals the units round robin, `kr-vs-kp` 80nan
  first). If the chosen T is 32, a single lane runs instead: four lanes of 32 threads would oversubscribe the 32 cores,
  as E207's four uncapped lanes did on medusa1.
  - Before launching, check `uptime` and `nvidia-smi`/`ps` for other CPU work, and note it.
  - From the checkout root, with `T`, `P` and `S` set:

```bash
T=<chosen>; P=<chosen pool, 4 unless the smoke kept 8>; S=/scratch2/diogoneiss/trident-2026-12-06-categorical-strata
mkdir -p $S/logs
for q in 1 2 3 4; do
  setsid nohup bash -c '
    export TZ=America/Sao_Paulo OMP_NUM_THREADS=$1 MKL_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 STRATA_POOL_THREADS=$4
    PY="uv run --python 3.11 python -B scripts/experiments/categorical_strata.py"
    $PY --lanes 4 | awk -v q=$2 "\$1==q {print \$2, \$3, \$4}" | while read -r c a s; do
      if [ -e "$3/STOP" ]; then echo "$(date "+%F %T %z") lane $2 stopped" >> "$3/progress.log"; break; fi
      log="$3/logs/${c}_${a}${s:+_s$s}.log"
      if $PY $c $a $s < /dev/null > "$log" 2>&1; then r=done; else r=FAILED; fi
      echo "$(date "+%F %T %z") lane $2 $r $c $a $s" >> "$3/progress.log"
    done' lane "$T" "$q" "$S" "$P" > /dev/null 2>&1 &
done
```

  - `run` skips a unit whose two files exist, so relaunching resumes; a unit killed mid-write left no gate file and
    reruns. With one lane, use `--lanes 1` and `q` = 1. `touch $S/STOP` stops every lane before its next unit.
    The plumbing was dry-run with `echo` in place of the script on 2026-12-06; nothing ran.

## Cost and its basis

- **Basis:** `metric_panel.py --baselines` took 158–362 s per (variant, seed) on gorgona8 at 40–80nan, missForest
  included (BLAS setting unknown). Here missForest is not refitted, and one BLAS thread may slow ICE, so the same range
  is assumed: 24 units take about 1.6 h serially, **about 30 minutes on four lanes**.
  - `determined`: 49 columns × 5 fits of a small tree model, a few minutes.
  - `calibration`: 18 ledger reads, seconds each.
- The smoke's DONE lines give the measured pace. If the projection exceeds 2 h on the chosen lanes, a dated note says
  so before the launch.

## Smoke (scratch output, no row read, no score printed)

- Units `credit-g_40nan` s101 (both column kinds) and `kr-vs-kp_80nan` s101 (the dearest), each under each T as
  above. Each writes to `STRATA_OUT=/scratch2/diogoneiss/e209-smoke/T<T>`, one process at a time. Only the DONE lines
  are read (they print the methods that missed the gate, the thread setting and the seconds), with `--selftest` before
  them. Six runs, one at a time: about 30 minutes at most, on the basis below. The smoke's files are not used by the read: the study reruns both units from the start into the output
  directory.

## Checks before the read (`--check`, no score)

- 24 run units and 18 calibration units, each with its gate file and five folds; both `determined` tables, with
  unique columns (36 and 13).
- The thread settings the units ran under: one setting for all run units, or the read is refused.
- Per gated method, the largest drift and the number of folds above 1e-5.
- A missing, short or cut unit (gate or rows file, primary or beside), a decoder miss on the primary units, or mixed
  thread settings on the run units make `--check` exit non-zero and stop the read. A baseline miss is printed as a
  drop from its table, and a beside miss as a drop of that table's beside lines; neither stops it, as registered.
- `--tally` loads and refuses everything before it prints its first line, so a refused read prints nothing.

## Fallback

- A unit that fails is rerun from the start, with a dated note.
- If gorgona8's CPU is needed elsewhere, `touch $S/STOP` stops the lanes between units (each unit is
  whole), and removing it and relaunching resumes them. Nothing moves to medusa1: E174's and E184's files, and the gate's machine-specific hgb digits,
  are gorgona8's.

## Read once

- `--tally` runs once after `--check` passes. Its printout goes unedited in the Outcome, with the run record. The
  Outcome describes; it does not decide.

## Note (2026-12-06 13:34 GMT-3): smoke, thread choice and launch

- Smoke, DONE lines only (no row read, no score): under T = 1 and T = 2 both units passed every gate ("gate misses
  none", decoder included) in 50 to 53 s each. By the registered rule (most gates passed, ties to the earlier T),
  **T = 1, pool P = 4**. Under T = 32 the `credit-g_40nan` unit stalled: 41 minutes at about 2,700% CPU, load 35, beside
  E210's TabPFN lane, against 52 s at T = 1. It was stopped by PID at 13:33 GMT-3 and `kr-vs-kp_80nan` was not run at
  T = 32. This cannot change the choice: T = 1 already passes every gate, so T = 32 could at most tie, and ties go to
  the earlier T. lightgbm passed at P = 4, so no P = 8 smoke.
- Pace: about 52 s a unit, so the 24 run units take minutes on four lanes; the four lanes launch now with T = 1, P = 4.

## Outcome (2026-12-06 18:05 GMT-3): done, descriptive, no call

Checks before the read (`--check`, no score; exit 0, stderr empty), unedited:

```
run: 24 units, five folds each, rows whole; threads ['OMP=1,MKL=1,OPENBLAS=1,pool=4']
  decoder: gated, max drift 2.2e-16, folds over 1e-05 or NaN: 0
  missforest: recorded, max drift 2.2e-16, folds over 1e-05 or NaN: 0
  mean_mode: gated, max drift 1.1e-16, folds over 1e-05 or NaN: 0
  knn5: gated, max drift 2.2e-16, folds over 1e-05 or NaN: 0
  knn10: gated, max drift 2.2e-16, folds over 1e-05 or NaN: 0
  hgb: gated, max drift 2.2e-16, folds over 1e-05 or NaN: 0
  lgbm: gated, max drift 2.2e-16, folds over 1e-05 or NaN: 0
  condexp: gated, max drift 1.1e-16, folds over 1e-05 or NaN: 0
  softimpute: gated, max drift 2.2e-16, folds over 1e-05 or NaN: 0
  ice: gated, max drift 5.4e-03, folds over 1e-05 or NaN: 2
  dropped from their table by the gate (as registered): ['credit-g:ice']
calibration: 18 units, five folds each, rows whole; threads ['OMP=1,MKL=1,OPENBLAS=1,pool=4']
  decoder: gated, max drift 2.2e-16, folds over 1e-05 or NaN: 0
  uncalibrated: gated, max drift 2.2e-16, folds over 1e-05 or NaN: 0
determined kr-vs-kp: 36 columns, unique True, threads ['OMP=1,MKL=1,OPENBLAS=1,pool=4']
determined credit-g: 13 columns, unique True, threads ['OMP=1,MKL=1,OPENBLAS=1,pool=4']
```

Read once at 2026-12-06 18:02:17 GMT-3 (`--tally`, exit 0, stderr empty, 178 lines), unedited:

```
Dropped by the gate (excluded from that table's every line): ['credit-g:ice']
Descriptive only, no verdict. Error rate = 1 − correct / cells on induced categorical cells, pooled over seeds and folds; '− m' is the decoder's error rate minus method m's (negative: the decoder errs less).

## `kr-vs-kp_20nan`: 69012 cells; share filled with the training mode: decoder 0.83, tabpfn 0.85, missforest 0.84, mean_mode 1.00, knn5 0.85, knn10 0.88, hgb 0.84, lgbm 0.84, condexp 1.00, softimpute 1.00, ice 0.85; truth 0.81

  | class_stratum | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − ice | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | majority (training mode) | 55989 | 0.058 | +0.015 | +0.002 | +0.058 | -0.001 | +0.019 | +0.007 | +0.006 | +0.058 | +0.058 | +0.003 | +0.015, +0.017, +0.013 |
  | rare (other classes) | 13023 | 0.337 | -0.058 | -0.085 | -0.663 | -0.121 | -0.179 | -0.053 | -0.044 | -0.663 | -0.663 | -0.093 | -0.054, -0.065, -0.056 |

  | tertile | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − ice | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 1 low | 23004 | 0.070 | +0.002 | -0.005 | -0.007 | -0.008 | -0.003 | -0.001 | -0.002 | -0.007 | -0.007 | -0.002 | +0.003, +0.002, +0.001 |
  | 2 mid | 23004 | 0.111 | +0.001 | -0.016 | -0.043 | -0.019 | -0.017 | -0.005 | -0.003 | -0.043 | -0.043 | -0.009 | +0.004, -0.001, +0.000 |
  | 3 high | 23004 | 0.151 | +0.000 | -0.024 | -0.185 | -0.043 | -0.036 | -0.008 | -0.007 | -0.185 | -0.185 | -0.033 | -0.002, +0.003, -0.001 |

## `kr-vs-kp_40nan`: 138024 cells; share filled with the training mode: decoder 0.88, tabpfn 0.88, missforest 0.88, mean_mode 1.00, knn5 0.88, knn10 0.91, hgb 0.86, lgbm 0.86, condexp 1.00, softimpute 1.00, ice 0.86; truth 0.81

  | class_stratum | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − ice | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | majority (training mode) | 112227 | 0.043 | -0.000 | -0.010 | +0.043 | -0.022 | +0.002 | -0.015 | -0.017 | +0.043 | +0.043 | -0.020 | +0.001, -0.000, -0.001 |
  | rare (other classes) | 25797 | 0.538 | +0.011 | -0.034 | -0.462 | -0.111 | -0.165 | +0.017 | +0.029 | -0.462 | -0.462 | +0.022 | +0.009, +0.015, +0.008 |

  | tertile | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − ice | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 1 low | 46008 | 0.075 | +0.002 | -0.007 | -0.003 | -0.008 | -0.003 | -0.003 | -0.003 | -0.003 | -0.003 | -0.006 | +0.002, +0.003, +0.001 |
  | 2 mid | 46008 | 0.131 | +0.002 | -0.012 | -0.024 | -0.025 | -0.019 | -0.007 | -0.007 | -0.024 | -0.024 | -0.008 | +0.001, +0.003, -0.000 |
  | 3 high | 46008 | 0.201 | +0.002 | -0.025 | -0.127 | -0.084 | -0.066 | -0.016 | -0.015 | -0.127 | -0.127 | -0.022 | +0.003, +0.001, +0.001 |

## `kr-vs-kp_60nan`: 207144 cells; share filled with the training mode: decoder 0.91, tabpfn 0.91, missforest 0.92, mean_mode 1.00, knn5 0.90, knn10 0.94, hgb 0.88, lgbm 0.88, condexp 1.00, softimpute 1.00, ice 0.88; truth 0.81

  | class_stratum | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − ice | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | majority (training mode) | 168159 | 0.040 | +0.006 | -0.005 | +0.040 | -0.032 | +0.000 | -0.025 | -0.027 | +0.040 | +0.040 | -0.020 | +0.003, +0.009, +0.007 |
  | rare (other classes) | 38985 | 0.689 | +0.005 | -0.056 | -0.311 | -0.073 | -0.147 | +0.058 | +0.065 | -0.311 | -0.311 | +0.041 | +0.018, -0.010, +0.008 |

  | tertile | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − ice | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 1 low | 69048 | 0.077 | +0.002 | -0.008 | -0.001 | -0.010 | -0.004 | -0.005 | -0.006 | -0.001 | -0.001 | -0.006 | +0.001, +0.001, +0.003 |
  | 2 mid | 69048 | 0.147 | +0.004 | -0.016 | -0.010 | -0.024 | -0.017 | -0.008 | -0.008 | -0.010 | -0.010 | -0.010 | +0.004, +0.004, +0.005 |
  | 3 high | 69048 | 0.261 | +0.013 | -0.021 | -0.068 | -0.086 | -0.061 | -0.014 | -0.015 | -0.068 | -0.068 | -0.009 | +0.012, +0.011, +0.015 |

## `kr-vs-kp_80nan`: 276156 cells; share filled with the training mode: decoder 0.97, tabpfn 0.96, missforest 0.96, mean_mode 1.00, knn5 0.90, knn10 0.94, hgb 0.88, lgbm 0.88, condexp 1.00, softimpute 1.00, ice 0.93; truth 0.81

  | class_stratum | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − ice | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | majority (training mode) | 224475 | 0.017 | -0.002 | -0.010 | +0.017 | -0.061 | -0.027 | -0.064 | -0.062 | +0.017 | +0.017 | -0.030 | +0.002, -0.001, -0.007 |
  | rare (other classes) | 51681 | 0.898 | +0.040 | +0.006 | -0.102 | +0.106 | +0.029 | +0.180 | +0.174 | -0.102 | -0.102 | +0.092 | +0.019, +0.040, +0.062 |

  | tertile | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − ice | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 1 low | 92052 | 0.079 | -0.000 | -0.005 | +0.000 | -0.011 | -0.004 | -0.010 | -0.011 | +0.000 | +0.000 | -0.005 | +0.000, -0.001, -0.000 |
  | 2 mid | 92052 | 0.155 | +0.003 | -0.009 | +0.000 | -0.021 | -0.014 | -0.021 | -0.019 | +0.000 | +0.000 | -0.014 | +0.003, +0.004, +0.001 |
  | 3 high | 92052 | 0.313 | +0.016 | -0.008 | -0.015 | -0.058 | -0.032 | -0.024 | -0.025 | -0.015 | -0.015 | -0.002 | +0.012, +0.017, +0.017 |

## `credit-g_20nan`: 7800 cells; share filled with the training mode: decoder 0.75, tabpfn 0.79, missforest 0.74, mean_mode 1.00, knn5 0.69, knn10 0.76, hgb 0.70, lgbm 0.70, condexp 1.00, softimpute 1.00; truth 0.59

  | class_stratum | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | majority (training mode) | 4602 | 0.107 | +0.029 | -0.008 | +0.107 | -0.083 | -0.021 | -0.041 | -0.057 | +0.107 | +0.107 | +0.031, +0.028, +0.029 |
  | rare (other classes) | 3198 | 0.703 | -0.050 | -0.014 | -0.297 | -0.044 | -0.074 | +0.016 | +0.013 | -0.297 | -0.297 | -0.052, -0.050, -0.050 |

  | cardinality_bin | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 2 | 1200 | 0.184 | +0.010 | +0.006 | -0.051 | -0.029 | -0.019 | -0.019 | -0.026 | -0.051 | -0.051 | +0.025, +0.000, +0.005 |
  | 3–4 | 4200 | 0.318 | -0.002 | -0.012 | -0.050 | -0.078 | -0.051 | -0.009 | -0.029 | -0.050 | -0.050 | -0.006, -0.008, +0.008 |
  | 5+ | 2400 | 0.493 | -0.012 | -0.017 | -0.078 | -0.066 | -0.039 | -0.032 | -0.029 | -0.078 | -0.078 | -0.011, +0.001, -0.027 |

  | tertile | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 1 low | 2400 | 0.177 | +0.001 | +0.001 | +0.002 | -0.025 | -0.001 | -0.013 | -0.015 | +0.002 | +0.002 | +0.004, +0.004, -0.004 |
  | 2 mid | 2400 | 0.395 | -0.009 | -0.011 | -0.056 | -0.082 | -0.055 | -0.013 | -0.033 | -0.056 | -0.056 | -0.011, -0.010, -0.005 |
  | 3 high | 3000 | 0.456 | -0.003 | -0.020 | -0.109 | -0.088 | -0.065 | -0.024 | -0.036 | -0.109 | -0.109 | -0.002, -0.005, -0.002 |

## `credit-g_40nan`: 15600 cells; share filled with the training mode: decoder 0.80, tabpfn 0.86, missforest 0.78, mean_mode 1.00, knn5 0.72, knn10 0.79, hgb 0.72, lgbm 0.72, condexp 1.00, softimpute 1.00; truth 0.58

  | class_stratum | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | majority (training mode) | 9048 | 0.093 | +0.040 | -0.014 | +0.093 | -0.087 | -0.025 | -0.066 | -0.070 | +0.093 | +0.093 | +0.047, +0.032, +0.041 |
  | rare (other classes) | 6552 | 0.789 | -0.037 | +0.012 | -0.211 | -0.011 | -0.050 | +0.043 | +0.036 | -0.211 | -0.211 | -0.058, -0.027, -0.025 |

  | cardinality_bin | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 2 | 2400 | 0.197 | +0.008 | +0.008 | -0.032 | -0.033 | -0.028 | -0.018 | -0.017 | -0.032 | -0.032 | +0.000, +0.009, +0.014 |
  | 3–4 | 8400 | 0.357 | +0.010 | -0.007 | -0.033 | -0.052 | -0.035 | -0.016 | -0.024 | -0.033 | -0.033 | +0.007, +0.006, +0.017 |
  | 5+ | 4800 | 0.530 | +0.004 | -0.002 | -0.039 | -0.071 | -0.040 | -0.027 | -0.033 | -0.039 | -0.039 | -0.002, +0.008, +0.006 |

  | tertile | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 1 low | 4800 | 0.184 | +0.001 | -0.001 | +0.002 | -0.016 | -0.005 | -0.015 | -0.019 | +0.002 | +0.002 | +0.000, +0.003, +0.002 |
  | 2 mid | 4800 | 0.427 | +0.010 | -0.009 | -0.028 | -0.063 | -0.033 | -0.031 | -0.039 | -0.028 | -0.028 | +0.006, +0.010, +0.013 |
  | 3 high | 6000 | 0.513 | +0.011 | +0.000 | -0.069 | -0.079 | -0.062 | -0.015 | -0.020 | -0.069 | -0.069 | +0.003, +0.008, +0.023 |

## `credit-g_60nan`: 23400 cells; share filled with the training mode: decoder 0.86, tabpfn 0.89, missforest 0.78, mean_mode 1.00, knn5 0.70, knn10 0.77, hgb 0.69, lgbm 0.69, condexp 1.00, softimpute 1.00; truth 0.59

  | class_stratum | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | majority (training mode) | 13836 | 0.080 | +0.036 | -0.046 | +0.080 | -0.141 | -0.063 | -0.124 | -0.132 | +0.080 | +0.080 | +0.002, +0.052, +0.054 |
  | rare (other classes) | 9564 | 0.877 | -0.003 | +0.065 | -0.123 | +0.066 | +0.033 | +0.116 | +0.104 | -0.123 | -0.123 | +0.034, -0.013, -0.029 |

  | cardinality_bin | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 2 | 3600 | 0.202 | +0.012 | -0.009 | -0.011 | -0.028 | -0.015 | -0.013 | -0.019 | -0.011 | -0.011 | +0.011, +0.013, +0.012 |
  | 3–4 | 12600 | 0.379 | +0.021 | +0.007 | +0.004 | -0.055 | -0.018 | -0.026 | -0.035 | +0.004 | +0.004 | +0.019, +0.022, +0.021 |
  | 5+ | 7200 | 0.556 | +0.024 | -0.010 | -0.010 | -0.074 | -0.040 | -0.033 | -0.044 | -0.010 | -0.010 | +0.012, +0.037, +0.022 |

  | tertile | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 1 low | 7200 | 0.183 | +0.004 | -0.008 | +0.004 | -0.017 | -0.000 | -0.032 | -0.036 | +0.004 | +0.004 | +0.000, +0.003, +0.009 |
  | 2 mid | 7200 | 0.455 | +0.022 | +0.003 | +0.005 | -0.082 | -0.032 | -0.038 | -0.053 | +0.005 | +0.005 | +0.018, +0.025, +0.022 |
  | 3 high | 9000 | 0.545 | +0.032 | +0.002 | -0.014 | -0.068 | -0.037 | -0.012 | -0.021 | -0.014 | -0.014 | +0.025, +0.043, +0.027 |

## `credit-g_80nan`: 31200 cells; share filled with the training mode: decoder 0.95, tabpfn 0.95, missforest 0.80, mean_mode 1.00, knn5 0.71, knn10 0.79, hgb 0.69, lgbm 0.70, condexp 1.00, softimpute 1.00; truth 0.59

  | class_stratum | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | majority (training mode) | 18300 | 0.029 | +0.002 | -0.111 | +0.029 | -0.180 | -0.110 | -0.199 | -0.192 | +0.029 | +0.029 | -0.006, +0.016, -0.004 |
  | rare (other classes) | 12900 | 0.966 | +0.011 | +0.088 | -0.034 | +0.146 | +0.107 | +0.142 | +0.140 | -0.034 | -0.034 | +0.021, +0.003, +0.007 |

  | cardinality_bin | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 2 | 4800 | 0.225 | +0.010 | -0.005 | +0.001 | -0.014 | +0.000 | -0.031 | -0.022 | +0.001 | +0.001 | +0.011, +0.012, +0.007 |
  | 3–4 | 16800 | 0.387 | +0.006 | -0.027 | +0.005 | -0.041 | -0.014 | -0.053 | -0.053 | +0.005 | +0.005 | +0.004, +0.012, +0.002 |
  | 5+ | 9600 | 0.564 | +0.003 | -0.044 | +0.001 | -0.067 | -0.041 | -0.080 | -0.073 | +0.001 | +0.001 | +0.006, +0.008, -0.005 |

  | tertile | cells | decoder error | − tabpfn | − missforest | − mean_mode | − knn5 | − knn10 | − hgb | − lgbm | − condexp | − softimpute | − tabpfn by seed |
  |---|---|---|---|---|---|---|---|---|---|---|---|---|
  | 1 low | 9600 | 0.177 | +0.000 | -0.019 | +0.000 | -0.022 | -0.004 | -0.056 | -0.049 | +0.000 | +0.000 | +0.001, +0.000, +0.000 |
  | 2 mid | 9600 | 0.461 | +0.000 | -0.044 | +0.001 | -0.068 | -0.034 | -0.069 | -0.074 | +0.001 | +0.001 | +0.002, +0.006, -0.007 |
  | 3 high | 12000 | 0.573 | +0.014 | -0.024 | +0.007 | -0.045 | -0.022 | -0.050 | -0.043 | +0.007 | +0.007 | +0.012, +0.023, +0.007 |

## Determinedness (oracle, complete table): accuracy − mode share, per column
- `credit-g`: savings_status -0.06, other_payment_plans -0.02, foreign_worker -0.00, other_parties +0.00, job +0.02, personal_status +0.05, purpose +0.06, housing +0.07, checking_status +0.08, own_telephone +0.11, employment +0.11, credit_history +0.12, property_magnitude +0.16
- `kr-vs-kp`: dsopp -0.04, thrsk -0.01, skach -0.00, spcop -0.00, qxmsq +0.00, reskd +0.00, hdchk +0.00, mulch +0.01, simpl +0.01, wtoeg +0.01, stlmt +0.01, skrxp +0.02, katri +0.02, bkona +0.02, rxmsq +0.02, bkon8 +0.02, dwipd +0.03, skewr +0.03, reskr +0.03, rimmx +0.04, bknwy +0.05, wkna8 +0.05, bkblk +0.07, wkpos +0.11, wkcti +0.12, bkspr +0.12, wknck +0.13, bkxbq +0.14, rkxwp +0.15, bxqsq +0.18, r2ar8 +0.19, bkxwp +0.20, bkxcr +0.24, wkovl +0.26, cntxt +0.36, blxwp +0.38

## Beside, no call: E188's KR runs (seeds 2718/6464/7272, no TabPFN), calibrated (decoder) − uncalibrated

### `kr-vs-kp_40nan`: share filled with the training mode: decoder 0.88, uncalibrated 0.86; truth 0.81

  | class_stratum | cells | decoder error | − uncalibrated | − uncalibrated by seed |
  |---|---|---|---|---|
  | majority (training mode) | 112227 | 0.043 | -0.014 | -0.014, -0.013, -0.014 |
  | rare (other classes) | 25797 | 0.531 | +0.055 | +0.062, +0.051, +0.052 |

### `kr-vs-kp_60nan`: share filled with the training mode: decoder 0.91, uncalibrated 0.88; truth 0.81

  | class_stratum | cells | decoder error | − uncalibrated | − uncalibrated by seed |
  |---|---|---|---|---|
  | majority (training mode) | 168159 | 0.040 | -0.015 | -0.015, -0.016, -0.015 |
  | rare (other classes) | 38985 | 0.686 | +0.060 | +0.061, +0.064, +0.054 |

### `kr-vs-kp_80nan`: share filled with the training mode: decoder 0.97, uncalibrated 0.96; truth 0.81

  | class_stratum | cells | decoder error | − uncalibrated | − uncalibrated by seed |
  |---|---|---|---|---|
  | majority (training mode) | 224475 | 0.016 | -0.009 | -0.008, -0.008, -0.013 |
  | rare (other classes) | 51681 | 0.905 | +0.034 | +0.029, +0.029, +0.044 |

### `credit-g_40nan`: share filled with the training mode: decoder 0.80, uncalibrated 0.77; truth 0.58

  | class_stratum | cells | decoder error | − uncalibrated | − uncalibrated by seed |
  |---|---|---|---|---|
  | majority (training mode) | 9048 | 0.094 | -0.018 | -0.015, -0.021, -0.020 |
  | rare (other classes) | 6552 | 0.787 | +0.025 | +0.020, +0.025, +0.031 |

### `credit-g_60nan`: share filled with the training mode: decoder 0.83, uncalibrated 0.79; truth 0.59

  | class_stratum | cells | decoder error | − uncalibrated | − uncalibrated by seed |
  |---|---|---|---|---|
  | majority (training mode) | 13842 | 0.089 | -0.031 | -0.033, -0.030, -0.032 |
  | rare (other classes) | 9558 | 0.850 | +0.036 | +0.040, +0.034, +0.035 |

### `credit-g_80nan`: share filled with the training mode: decoder 0.92, uncalibrated 0.91; truth 0.58

  | class_stratum | cells | decoder error | − uncalibrated | − uncalibrated by seed |
  |---|---|---|---|---|
  | majority (training mode) | 18232 | 0.043 | -0.010 | -0.005, -0.015, -0.009 |
  | rare (other classes) | 12968 | 0.949 | +0.011 | +0.005, +0.016, +0.011 |
```

- **What the printout shows (descriptive, no call):**
  - **Every method that fills the training mode often errs less on majority cells and more on rare ones, by
    construction**, so each stratum row is read beside the variant's "share filled with the training mode" line.
  - The decoder fills the training mode more often than the truth holds it: on `kr-vs-kp` 0.83, 0.88, 0.91, 0.97 at 20
    to 80nan against a truth of 0.81; on `credit-g` 0.75, 0.80, 0.86, 0.95 against 0.58 to 0.59. Its rare-class error
    rises with the level (0.337 to 0.898 on `kr-vs-kp`, 0.703 to 0.966 on `credit-g`).
  - **That lean does not separate the decoder from TabPFN**: TabPFN's mode share equals the decoder's on `kr-vs-kp`
    at 40 to 80nan (0.88, 0.91, 0.96 against 0.88, 0.91, 0.97) and is higher on `credit-g` at 20 to 60nan (0.79,
    0.86, 0.89 against 0.75, 0.80, 0.86). It does separate both from hgb, lgbm and knn5, which fill the mode less
    (0.69 to 0.90) and, at 40 to 80nan, err more on majority cells and less on rare ones than the decoder.
  - Against TabPFN, by stratum, as printed: the signs differ by table and level. On `kr-vs-kp` the decoder is behind
    on rare cells at 40, 60 and 80nan (+0.011, +0.005, +0.040; by seed +0.009/+0.015/+0.008, +0.018/−0.010/+0.008,
    +0.019/+0.040/+0.062) and ahead at 20nan (−0.058). On `credit-g` it is behind on majority cells at 20, 40 and
    60nan (+0.029, +0.040, +0.036; at 60nan by seed +0.002/+0.052/+0.054) and ahead on rare cells at 20 and 40nan
    (−0.050, −0.037). `credit-g_60nan` rare (−0.003) changes sign across seeds and is not a direction. No overall
    decoder − TabPFN per variant is printed, and none is computed here.
  - By determinedness tertile, the decoder's deficit to TabPFN is largest in the top tertile at 60 and 80nan
    (`kr-vs-kp` +0.013 and +0.016; `credit-g` +0.032 and +0.014). **This axis is confounded**: accuracy minus mode share
    is capped by one minus the mode share, and the decoder's own error rises across tertiles at every level, so the
    tertiles also sort columns by how balanced they are.
  - By cardinality on `credit-g` (2, 3–4, 5+ classes), the deficit to TabPFN is not concentrated in any bin.
  - **Beside (E188's runs, other seeds, no TabPFN):** ADR 0027's calibration moves errors from majority to rare
    cells on every variant and every seed: rare-class error up by +0.034 to +0.060 on `kr-vs-kp` and +0.011 to +0.036
    on `credit-g`, majority error down by 0.009 to 0.031. It is not subtracted from any gap to TabPFN.
- **Frame:** E61's "no target" stands. This read gives where the errors sit, not why; it proposes no lever.
- **Limits:** ICE was dropped from `credit-g` by the gate (2 folds over 1e-5, largest drift 5.4e-03) under T = 1; T = 1 won
  only as the tie-break with T = 2, E184's runner defaults to 2 threads, and T = 2 was not tested on those folds (not
  rerun). Determinedness is computed on the complete table, an oracle property. The decoder side is KC at 40 to
  80nan, so the calibration's mode fallback is in its rows.
- **Execution incidents (no score seen in any):** the T = 32 smoke unit was stopped (note of 13:34). Stopping the smoke
  loop by a `pgrep -f` pattern also matched and ended my own shell, not a study process. While debugging the lane
  launch I started a second copy of lane 1 at 13:37:19 GMT-3; it ran 21 s on `kr-vs-kp_80nan` s101 and was stopped
  by PID before writing (units write through a temporary name only at the end). The study's rows and gate files for
  the two smoke units equal the smoke's T = 1 files byte for byte (`cmp`, 4 files), and no `.tmp` file is left. A
  stray `lane1.debug` (empty) sits in the state directory. 44 of 44 units done, none failed, launched about 13:35, first unit done 13:38:02, last 13:44 GMT-3.
- No default or ADR change. Complete or partial is the user's call (the smoke's T = 32 arm was cut short).

## Correction (2026-12-06 18:09 GMT-3)

- **Correction 2026-12-06 18:09 GMT-3** (to the Outcome of 18:05 and its log, Index and TASKS lines; the commit message of cb0b44e is
  left as pushed):
  1. On `kr-vs-kp` the decoder is behind TabPFN on rare cells at **40 and 80nan** (+0.011, seeds +0.009/+0.015/+0.008;
     +0.040, seeds +0.019/+0.040/+0.062). At 60nan the row reads +0.005 with seeds +0.018/−0.010/+0.008, which changes
     sign across seeds and is not a direction, as `credit-g_60nan` rare was treated. "40 to 80nan" was wrong.
  2. The sentence on hgb, lgbm and knn5 was too broad. As printed: on `kr-vs-kp` at 20nan all three fill the training
     mode more often than the decoder (0.84, 0.84, 0.85 against 0.83), and knn5 equals it at 40nan (0.88). "More error
     on majority cells and less on rare ones than the decoder" holds for hgb and lgbm on `kr-vs-kp` at 40 to 80nan and on
     `credit-g` at every level; for knn5 only on `kr-vs-kp_80nan` and `credit-g` at 60 and 80nan; elsewhere knn5 errs
     more than the decoder on both strata.

## Decision (2026-12-07 21:24 GMT-3)

The user classes E209 complete ("Completo"): as a descriptive study; the incidents saw no score.

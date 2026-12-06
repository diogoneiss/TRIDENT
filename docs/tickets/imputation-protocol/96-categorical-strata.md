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

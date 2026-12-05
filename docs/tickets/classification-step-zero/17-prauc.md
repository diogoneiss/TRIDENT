# Does TRIDENT still lead MLP and SAINT at 40–80nan when classification is scored by PR AUC? (E202; pre-registered 2026-12-04 19:49 GMT-3)

This ticket was written and committed before the study's first cell. No cell has run; the two smoke runs
below wrote to a scratch directory and printed no score.

- **Why:** every classification comparison so far (E98, E99, E111, E115, E120) is read by macro-F1, a
  thresholded metric. PR AUC reads how the rows are ranked and ignores the threshold. The question is whether
  E99's and E111's reading, TRIDENT ahead of MLP and SAINT at 40–80nan, survives it. All three models train on
  the same balanced class weights (E99's recipe), so class weighting is not what this study tests. E83's
  finding, that TRIDENT's leads over an unweighted TabPFN came from its class weighting, is not at stake here.
- **The user's go:** "Queria estudar colocar pr auc além de f1 pros testes de classificação com imputação,
  comparando com os baselines com ela invés de macro f1" (2026-12-02), then "continue! a maquina caiu tem
  alguns dias" (2026-12-04) to my proposal (A: the classification comparison against the deep
  baselines, on the GPU; B: the downstream-utility studies, on the CPU, as a separate ticket). The medusa1
  question was not answered, so the base ban stands: **gorgona8 only.**
- **Code:** `--export_test_probabilities` (new, off by default; each classification fold writes its kept
  model's test rows, labels and class probabilities to `test_probabilities_fold_<k>.npz`; trains nothing
  differently; unit test `test_exported_test_probabilities_reproduce_the_folds_macro_f1`);
  `deep_baselines._fit(..., probabilities=True)` (new, off by default); `scripts/experiments/prauc_classification.py`.

## Design (fixed before the first cell)

- **Variants:** the 27 at 40, 60 and 80nan of E99 (9 tables). **Seeds:** 6047, 9461, 2738, never used in
  the project; ten folds each (`build_folds(frame, 'class', 10, seed)`).
- **TRIDENT:** each variant's E98 configuration, copied unread from both machines into
  `<state>/e98` (26 from medusa1, `electricity_40nan` from gorgona8; the latest study's
  `best_hyperparameters.json`, as `stage4_trident.best_config` picks), with `--export_test_probabilities`,
  `lr_scheduler=cosine_legacy`, MLflow tag `experiment=step-zero-prauc-2026-12-04`. 81 runs.
- **MLP and SAINT:** E99's configurations (E111's `e99_json`), E99's recipe, on the same folds, saving the same
  arrays. 54 units (model × variant, three seeds each). TabNet is left out as in E111.
- **A change from the proposal the user answered:** the proposal put TabPFN v2's classifier beside, on the same
  folds. It is left out to keep the study to the comparison asked for (TabPFN is a separate tier, ADR 0032). It
  can run later as its own ticket on these folds and seeds, reading the same arrays.
- **Nothing is tuned or selected on PR AUC.** Every model keeps the configuration and the epoch its own
  recipe picked (TRIDENT and the baselines by validation loss, configurations by validation macro-F1).
- **State:** `/scratch2/diogoneiss/trident-2026-12-04-prauc` on gorgona8.
- **Machine and lanes:** gorgona8 only. Two baseline lanes, which touch no store, start first, on disjoint
  unit lists. The TRIDENT lanes start once gorgona8 can log to the leader. Since the outage of 2026-12-02
  medusa1 leads, and gorgona8 is a deposed, read-only leader awaiting the reconcile that the user runs. The
  first TRIDENT cell then runs alone and its files are checked without a score before two more lanes open. At most five lanes, so the
  store's server sees at most three trainings, far from E201's forty.
- **Cost (estimate):** E111's TRIDENT runs took 923 run-minutes on medusa1 (78 runs). gorgona8 runs at about
  half that pace. With the baselines on top, about 12 to 16 h on gorgona8 alone, from the start of the
  TRIDENT lanes.

## Measures and rule, fixed now (`prauc_classification.py --tally`)

- **PR AUC** of a fold: the one-vs-rest average precision (`sklearn.metrics.average_precision_score`) of
  each class present in the test fold, averaged over those classes. A class absent from a test fold has no
  precision-recall curve and is left out of that fold's mean, not counted as zero.
- **Primary, E99's rule on PR AUC:** per level and baseline, TRIDENT − baseline over 270 fold pairs (9 tables
  × 3 seeds × 10 folds), paired by seed and fold, with the project's rule (`report_common.verdict`, 95%
  interval and every seed's mean on the same side; no margin). TRIDENT **leads** a baseline if higher at 2
  or more of the 3 levels and lower at none, and **trails** it if lower at 2 or more.
- **Call:** **holds** if TRIDENT leads both MLP and SAINT; **refuted** if it trails either; **mixed** otherwise.
- **Beside, no call:** macro-F1 recomputed from the same probabilities (E99's measure on fresh seeds); the
  average precision of the class rarer in the test fold on the binary tables; TRIDENT − baseline PR AUC
  per table, descriptive.
- **Checks before the read, no score (`--check`):** every unit present (81 TRIDENT runs of 10 files, 54
  baseline units of 30); on every fold, TRIDENT's and each baseline's test rows are the same rows; on every
  fold and arm, the argmax of the saved probabilities gives exactly the macro-F1 the run logged. A failed
  check stops the read.
- **Meaning, fixed now:** "holds" means E99's and E111's lead is not an artefact of where the threshold
  falls. "Refuted" means the lead does not survive a threshold-free metric, and a thesis sentence on it must
  say macro-F1. "Mixed" is no call: the macro-F1 reading is neither confirmed nor withdrawn. No default and no
  ADR changes either way.

## What it cannot say

- Neither side was tuned or early-stopped for PR AUC. A model tuned for it might rank differently.
- `biodeg` is a confirmation table for imputation (ADR 0026, the user 2026-11-30). Its classification
  configurations (E98, E99) predate that role. Nothing is tuned here, so this study spends nothing of it.
- gorgona8's folds differ from medusa1's (E86). The macro-F1 beside is a new reading on new seeds, not a
  reproduction of E111.

## Fallback

- A unit that fails is rerun from the start, with a dated note. If the user allows medusa1 for this study,
  unstarted units may move there whole, with a dated note. Nothing else changes after the first cell.

## Smoke runs (2026-12-04 19:25 GMT-3, scratch directory, no score printed)

- MLP on `kc2_40nan`, seed 6047, ten folds: ten files written; the argmax reproduces each fold's F1.
- TRIDENT on `kc2_40nan`, seed 6047, ten folds, MLflow off: ten files written; each fold's test rows are
  identical to the baseline's; the argmax reproduces the logged F1.

## Notes

- **2026-12-04 19:51 GMT-3, launch.** The two baseline lanes started on gorgona8 at 19:49 GMT-3 (`lane.sh`, disjoint lists
  `list_b1.txt` and `list_b2.txt`, 27 units each, SAINT and MLP mixed). The TRIDENT lanes wait for gorgona8 to log
  to the leader: the reconcile's dry run on medusa1 (2026-12-04 19:14 GMT-3) found 0 new and 0 missing runs, and its
  89 "changed" runs are stale `RUNNING` rows identical on both sides; applying it is the user's.
- **2026-12-04 20:35 GMT-3, configuration check before the first TRIDENT cell (no score).** For `letter_40nan`,
  `pendigits_60nan`, `electricity_40nan` and `kc2_80nan`, the 16 hyperparameters an E202 run resolves and logs
  equal those logged by E111's run of the same variant in the read-only store. The only differences are run-level
  params (seed, dataset name, folds, task, config source). So the copied E98 configurations resolve as they did
  in E111, and no default moved under them. Leadership is unchanged: medusa1 leads at epoch 4 and gorgona8 is deposed.
- **2026-12-05 01:38 GMT-3, the TRIDENT lanes started.**
  - **Leadership:** restored at 2026-12-05 00:44 GMT-3, with gorgona8 the leader at epoch 5. On the user's word ("rode os comandos você!"), the reconcile ran on medusa1: 0 new and 0 missing runs, and the 89 stale `RUNNING` rows were identical on both sides. The switchover then ran on gorgona8. The MLflow server answers.
  - **Baselines:** all 54 baseline units ended at 22:17 GMT-3 on 2026-12-04, none failed (1,620 files).
  - **The first cell ran alone,** `kc2_40nan` seed 6047, from 01:32 to 01:38 GMT-3. It wrote ten probability files, and its MLflow run is `FINISHED` with the study's tag and a mirror. Its argmax reproduces the logged F1, and its test rows equal the baselines' folds. No score was read.
  - **The other 80 cells** started at 01:38 on three lanes (`lane2.sh`, which closes stdin; lists `list_t1..3.txt`), on the user's go for the night's GPU work.

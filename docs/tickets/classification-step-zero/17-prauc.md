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

## Outcome (written 2026-12-05 09:31 GMT-3)

**Holds.** By PR AUC, TRIDENT is higher than MLP at 40, 60 and 80nan and higher than SAINT at 40, 60 and 80nan
(6 of 6 calls, every seed's mean on the same side). By the registered rule TRIDENT leads both baselines, so E99's
and E111's lead at 40–80nan is not an artefact of where the threshold falls, for MLP and SAINT, on gorgona8 and these
three seeds, with no model tuned or early-stopped for PR AUC. TabNet and TabPFN are not in this comparison, and the
study is not a reproduction of E111 (other machine, other seeds). No default and no ADR changes.

Beside, no call:
- Macro-F1 from the same probabilities reads as E99 did: TRIDENT higher than SAINT at all three levels and than MLP
  at 40 and 60nan, no verdict against MLP at 80nan.
- Per table, TRIDENT's PR AUC is below both baselines on `kc2` at every level and on `biodeg_80nan` and
  `credit-g_80nan`; descriptive only.

Run record: no unit failed and none was rerun. Baselines 2026-12-04 19:49–22:17 GMT-3; the first TRIDENT cell ran
alone 01:32–01:38 GMT-3 on 2026-12-05, the other 80 on three lanes until 09:28 GMT-3, about 8 h against the 12–16 h
estimate. Checks before the read (between 09:28 and 09:31 GMT-3, no score): 81/81 cells, 54/54 baseline units; test rows paired and
argmax F1 reproduced on 2,430 (fold, arm) rows; all 2,430 probability files finite with rows summing to one; the 81
source runs and 81 mirrors `FINISHED`, all `cosine_legacy` on host gorgona8. The read ran once at 09:31 GMT-3
(exit 0, stderr empty); the printout below is unedited (`/scratch2/diogoneiss/trident-2026-12-04-prauc/e202_read.txt`).

```text

## PR AUC (primary)
- 40nan TRIDENT − mlp: +0.0162 [+0.0122, +0.0202] seeds +0.0163, +0.0176, +0.0148 (270 pairs) -> TRIDENT higher
- 60nan TRIDENT − mlp: +0.0206 [+0.0161, +0.0251] seeds +0.0196, +0.0197, +0.0224 (270 pairs) -> TRIDENT higher
- 80nan TRIDENT − mlp: +0.0116 [+0.0068, +0.0165] seeds +0.0141, +0.0135, +0.0073 (270 pairs) -> TRIDENT higher
- 40nan TRIDENT − saint: +0.0308 [+0.0253, +0.0364] seeds +0.0311, +0.0320, +0.0294 (270 pairs) -> TRIDENT higher
- 60nan TRIDENT − saint: +0.0393 [+0.0330, +0.0456] seeds +0.0391, +0.0362, +0.0425 (270 pairs) -> TRIDENT higher
- 80nan TRIDENT − saint: +0.0333 [+0.0264, +0.0402] seeds +0.0311, +0.0358, +0.0329 (270 pairs) -> TRIDENT higher

## macro-F1 (beside, no call)
- 40nan TRIDENT − mlp: +0.0100 [+0.0055, +0.0145] seeds +0.0136, +0.0069, +0.0094 (270 pairs) -> TRIDENT higher
- 60nan TRIDENT − mlp: +0.0079 [+0.0022, +0.0135] seeds +0.0064, +0.0112, +0.0059 (270 pairs) -> TRIDENT higher
- 80nan TRIDENT − mlp: +0.0003 [-0.0057, +0.0064] seeds +0.0037, -0.0007, -0.0019 (270 pairs) -> no verdict
- 40nan TRIDENT − saint: +0.0354 [+0.0287, +0.0421] seeds +0.0382, +0.0314, +0.0365 (270 pairs) -> TRIDENT higher
- 60nan TRIDENT − saint: +0.0365 [+0.0286, +0.0444] seeds +0.0353, +0.0369, +0.0374 (270 pairs) -> TRIDENT higher
- 80nan TRIDENT − saint: +0.0281 [+0.0200, +0.0363] seeds +0.0237, +0.0338, +0.0269 (270 pairs) -> TRIDENT higher

## minority-class average precision, binary tables only (beside, no call)
- 40nan TRIDENT − mlp: +0.0133 [+0.0064, +0.0201] seeds +0.0191, +0.0129, +0.0078 (180 pairs) -> TRIDENT higher
- 60nan TRIDENT − mlp: +0.0208 [+0.0125, +0.0291] seeds +0.0230, +0.0160, +0.0234 (180 pairs) -> TRIDENT higher
- 80nan TRIDENT − mlp: +0.0057 [-0.0034, +0.0147] seeds +0.0082, +0.0132, -0.0044 (180 pairs) -> no verdict
- 40nan TRIDENT − saint: +0.0257 [+0.0163, +0.0350] seeds +0.0306, +0.0279, +0.0185 (180 pairs) -> TRIDENT higher
- 60nan TRIDENT − saint: +0.0381 [+0.0278, +0.0485] seeds +0.0387, +0.0327, +0.0430 (180 pairs) -> TRIDENT higher
- 80nan TRIDENT − saint: +0.0266 [+0.0143, +0.0389] seeds +0.0217, +0.0347, +0.0234 (180 pairs) -> TRIDENT higher

## Call (PR AUC, E99's rule)
- TRIDENT leads mlp
- TRIDENT leads saint
- E202: holds

## Per table, PR AUC, TRIDENT − baseline, mean over seeds and folds (descriptive)
- biodeg_40nan: − mlp +0.0183, − saint +0.0108
- biodeg_60nan: − mlp -0.0033, − saint +0.0033
- biodeg_80nan: − mlp -0.0074, − saint -0.0116
- credit-g_40nan: − mlp +0.0164, − saint -0.0119
- credit-g_60nan: − mlp +0.0484, − saint +0.0283
- credit-g_80nan: − mlp -0.0069, − saint -0.0014
- electricity_40nan: − mlp +0.0108, − saint +0.0104
- electricity_60nan: − mlp +0.0206, − saint +0.0185
- electricity_80nan: − mlp +0.0056, − saint +0.0048
- kc2_40nan: − mlp -0.0198, − saint -0.0129
- kc2_60nan: − mlp -0.0238, − saint -0.0207
- kc2_80nan: − mlp -0.0280, − saint -0.0148
- kr-vs-kp_40nan: − mlp +0.0345, − saint +0.0449
- kr-vs-kp_60nan: − mlp +0.0484, − saint +0.0434
- kr-vs-kp_80nan: − mlp +0.0566, − saint +0.0298
- letter_40nan: − mlp +0.0125, − saint +0.0815
- letter_60nan: − mlp +0.0306, − saint +0.1010
- letter_80nan: − mlp +0.0164, − saint +0.0634
- pendigits_40nan: − mlp +0.0001, − saint +0.0107
- pendigits_60nan: − mlp +0.0034, − saint +0.0314
- pendigits_80nan: − mlp +0.0110, − saint +0.0554
- spambase_40nan: − mlp +0.0142, − saint +0.1041
- spambase_60nan: − mlp +0.0243, − saint +0.1251
- spambase_80nan: − mlp +0.0295, − saint +0.1477
- vehicle_40nan: − mlp +0.0590, − saint +0.0400
- vehicle_60nan: − mlp +0.0368, − saint +0.0232
- vehicle_80nan: − mlp +0.0278, − saint +0.0262
```

## Corrections

- **2026-12-05 09:33 GMT-3, after the Outcome.** The words "reads as E99 did" in the macro-F1 bullet are withdrawn: E99's per-level
  calls were not reopened for this comparison, and this ticket's "What it cannot say" already says the macro-F1 beside
  is a new reading on new seeds. The bullet stands as this study's own calls only: by macro-F1, TRIDENT higher than
  SAINT at all three levels and than MLP at 40 and 60nan, no verdict against MLP at 80nan. The call and every number
  of the read stand.

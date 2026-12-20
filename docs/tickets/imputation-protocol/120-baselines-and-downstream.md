# Stronger baselines on the E236 folds, and a short downstream reading (E238; pre-registered 2026-12-19 GMT-3)

Written and committed before any cell of this study ran. It follows [118](118-trident-v2-confirmation.md) (E236) and
[119](119-b2-follow-up.md) (E237), and changes nothing in their rules or their recorded Outcomes.
[ADR 0039](../../adr/0039-the-imputation-protocol-and-b2-as-its-reference-configuration.md) stands. B2 is
[`configs/b2.json`](../../../configs/b2.json), frozen, and is **not retrained**: its fills and scores are read from the
E236/E237 runs under `/scratch/diogoneiss/explore` (`e237-b1-b2`, `e236-b2-b2`, `e237-b3-b2`, `e236-b4-b2`). No
configuration or default is chosen from E238.

- **The user's go (2026-12-19), verbatim excerpts:** "Ainda não vamos para o manuscrito — quero fortalecer o artigo com
  duas frentes completas agora"; "Frente 1 · Mais baselines fortes nas mesmas dobras (fold_preprocessing=fold, seeds
  7001–7003)"; "Frente 2 · Avaliação downstream curta (classificação + clustering)". The fronts, folds and seeds are
  the user's words above; the rivals and scenarios below are as briefed on 2026-12-19; the decision rules are the
  agent's choice, built on E236's machinery.
- **Folds and preprocessing:** every rival is refit on each training fold under `FOLD_PREPROCESSING fold`, on E236's
  folds through `recompute_folds` (`scripts/backfill_baseline_imputers.py`), seeds 7001–7003, 5 folds,
  `EVAL_MASK_RATE` 0.2. Offline CSV lanes: no MLflow run is written. State goes to
  `/scratch/diogoneiss/explore/e238-offline/<method>/` (per-fold CSVs) and `<method>/fills/` (per-cell fills).
- **Code:** lanes run from a pinned snapshot of the pushed commit; commit `<to be filled at launch>` (amendment).
  Not in the committed tree when this ticket was written; added in the launch commit, before any cell runs:
  `MACODE_FOLD_PREPROCESSING` in `scripts/experiments/macode_run.py` (it scores under `table` at this ticket's commit),
  the runner `scripts/experiments/notmiwae_run.py`, the fill export in the MaCoDE, ReMasker, not-MIWAE and TabPFN
  runners (every item writes its induced-cell fills; the mimic-*_natural variants, scored on `masked`, write none),
  the check `scripts/explore/offline_mean_mode_check.py`, the downstream script and the reader.

## Front 1 · Stronger baselines on the same folds

Each CSV also logs mean/mode (`MeanModeImputer` on the training fold, as `scripts/explore/tabpfn_cell.py` does). Before
any read, `scripts/explore/offline_mean_mode_check.py` compares those keys per (seed, fold) with the B2 runs'
`raw_fold_metrics.csv` at rtol 1e-6 (the pattern of `e236_read.tabpfn_mismatches`). A mismatching CSV is excluded and
reported, never silently used.

- **MaCoDE** (`src/training/macode.py`, `scripts/experiments/macode_run.py`, `MACODE_FOLD_PREPROCESSING=fold`):
  Blocks 1, 2, 3 and 4, every variant: 144 + 48 + 24 + 18 = **234 items**. Settings as implemented in
  [07](07-macode.md): 50 bins, width 128, 4 heads, 2 layers, 500 epochs, batch 1,024, AdamW lr 1e-3 wd 1e-3, seed 0.
  Declared departures: inductive fit on the training fold; the fill is the posterior mean over bins, not a sample;
  PyTorch's default `dim_feedforward` 2048 (whether it matches the paper is unverified).
- **ReMasker** (`src/training/remasker.py`, `scripts/experiments/remasker_run.py`, `REMASKER_REMASK=paper`,
  `REMASKER_FOLD_PREPROCESSING=fold`): Blocks 2 and 3, `pendigits`, `letter`, `vehicle`, `biodeg` × MCAR 20/40/60/80nan
  and `marf_60nan`, `probit_60nan`: 48 + 24 = **72 items**. Settings: the reference code's (tydusky/remasker@69b4108)
  with the paper's §4.4 re-mask rule, as in E158/E236: width 32, depth 6/4, 4 heads, mask ratio 0.5, 600 epochs, batch
  64, AdamW lr 1e-3, weight decay 0.01 effective.
- **ReMasker, Block 4: not run (the user's decision, 2026-12-19, before any cell):** "ReMasker no Bloco 4 (MIMIC-IV):
  deixe de fora. Mantemos a mesma regra do Bloco 1: ReMasker roda apenas nas tabelas puramente numéricas (Blocos 1, 2 e
  3), sem gambiarras de preencher categóricas com a moda". Every MIMIC table has categorical columns (`gender`,
  `admission_type`; `pf_on_vent` on sofa). Block 4's neural and foundation rivals are MaCoDE and TabPFN v2 (plain and
  PM, already read in E236).
- **not-MIWAE** (`scripts/experiments/not_miwae.py` through the new `scripts/experiments/notmiwae_run.py`,
  `NOTMIWAE_FOLD_PREPROCESSING=fold`, CPU): Block 3 `probit_60nan` only, 4 tables × 3 seeds = **12 items**. One fit
  per fold, scored with both fills: `notmiwae_mean` (E73) is the primary, the draws fill is reported beside. Settings as
  [25](25-not-miwae.md): hidden 128, K 20, batch 16, 100,000 steps, Adam 1e-3.
- **Extra fills, for Front 2 only:**
  - ReMasker refit on Block 1's 8 numerical tables (all but `tic-tac-toe`, `cmc`, `churn`, `splice`) at 60nan and
    80nan: 8 × 2 × 3 = **48 items**.
  - TabPFN v2 refit on the downstream scenarios: Block 1 60/80nan (72 items), Block 2 60/80nan (24), Block 3
    `probit_60nan` (12): **108 items**.
  - E236's recorded ReMasker and TabPFN scores stand; these refits feed only the downstream, and their drift from E236's
    recorded scores (GPU nondeterminism) is reported.

### Measures and decision rule (fixed before the read; the agent's choice)

- **Unit, as E236:** a variant (table × level) over 15 fold pairs (3 seeds × 5 folds), population as E236 reads it.
  Per variant the Nadeau–Bengio corrected 95% interval (test/train 1/4) on the fold differences of `impute_score`,
  B2 − rival (lower is better): "better", "worse" or "none". The relative gap of paired means, (B2 − rival) / rival,
  is reported per variant and averaged per table (`scripts/explore/e236_read.py`'s `compare`, `across`, `tally_call`).
- **MaCoDE, Block 1:** a two-sided Wilcoxon signed-rank test over the 12 tables' mean relative gaps, alpha 0.05, a
  family of one (E237's five-opponent Holm family is untouched): **B2 ahead** if p < 0.05 with B2 ahead, **behind** if
  p < 0.05 the other way, **no call** otherwise; the tally out of 48 beside.
- **Blocks 2 and 3 (MaCoDE, ReMasker) and not-MIWAE:** E236's tally rule. **B2 ahead** if better on at least half the
  variants and worse on at most one; **behind** if worse on more variants than better; **no call** otherwise. Block 2
  has 16 variants (ahead needs ≥ 8 better), Block 3 8 pooled, MAR and MNAR beside (≥ 4), not-MIWAE the 4 `probit_60nan`
  variants (≥ 2); each for `notmiwae_mean`, the draws fill descriptive.
- **MaCoDE, Block 4:** per-variant tallies and medians, descriptive, no call (as E236's Block 4). Caveats stated beside:
  the cohort-level 0.5/99.5 percentile clip of `build_mimic.py`; `gender` and `admission_type` have no real gaps and are
  scored only where the evaluation mask hides them.
- **Beside, descriptive:** MAE (z) and `dist_score` with the same per-variant intervals and tallies, no gate. The
  offline CSVs log no `dist_score`; a rival's is computed from its exported fills as `fold_dist_scores` computes B2's
  from the ledgers, and a method for which that fails is reported as missing. MaCoDE's `dist_score` on the three
  Block 4 natural variants is therefore missing and reported so.
- **Read once per stage,** after every item of that stage has finished. Front 1's stages: MaCoDE Block 1; MaCoDE
  Blocks 2–3; MaCoDE Block 4; ReMasker Blocks 2–3; not-MIWAE. The reader and its selftest are committed before the
  first read. A FAILED item is reported and not rerun without the user's go.
- **Amendment 2026-12-19 13:37 GMT-3 (before any read; no E238 score seen), how the reader
  (`scripts/explore/e238_read.py`) applies the two rules above:** a stage is read only when no item is open, missing
  its B2 run, failing the mean/mode check or the protocol flags, or carrying a call-bearing `impute_score` that is not
  finite on some fold (a diverged fit still exports, since `check_fills` compares with `equal_nan`; the check prints
  fold numbers, never a value). An item with such a problem (a mismatch, a FAILED item) is excluded and reported once
  the user names its variant (`--exclude`): the whole variant leaves the read, so every variant read keeps its 15 fold
  pairs, and it is listed under Excluded with the reason found; a name with nothing found against it is refused. Until
  every problem is named the reader prints coverage only (exit 3). Read with exclusions, the tally keeps the block's
  full variant count as n (16, 8, 4) and the Block 1 Wilcoxon runs over the tables left; both are printed. After the
  join, a call-bearing variant without 15 finite fold pairs also stops the read.

## Front 2 · A short downstream reading (descriptive, no call)

- **Scenarios:** Block 1, the 12 tables at 60nan and 80nan; Block 2, `pendigits`, `letter`, `vehicle`, `biodeg` at 60nan
  and 80nan; Block 3, `probit_60nan` on the same 4 tables; seeds 7001–7003: 108 (variant, seed) units × 5 folds.
- **Per fold:** `fold_scaled` (scaler fitted on the fold's training rows). Imputers are fitted on the fold's training
  rows and asked for exactly the test fold's real gaps, the ledger's `induced` cells, asserted equal to the test fold's
  NaNs. Readers are fitted on the truth-filled non-test rows (train + validation, as E147); features are one-hot
  categoricals plus fold-scaled numericals. They are scored on the test fold filled by each method.
- **Methods and where their fills come from:** truth (the ceiling); `mean_mode`, `knn10`, `hgb`, `missforest`, `ice`
  (refit per fold on the CPU by the downstream script); B2 (the E236/E237 ledgers, read only); TabPFN v2 (the refits
  above); ReMasker (Block 1: the refits above; Blocks 2–3: Front 1's items; numerical tables only, so no rows on
  `tic-tac-toe`, `cmc`, `churn`, `splice`); MaCoDE (Front 1's items).
- **Learners:** `LogisticRegression(max_iter=5000)`, `MLPClassifier((64, 32), early_stopping=True, max_iter=500,
  random_state=seed)`, `RandomForestClassifier(500 trees, random_state=seed)`. Measures: macro-F1 and PR-AUC (E202's
  definition: macro one-vs-rest average precision over the classes present in the test fold). Higher is better.
- **Clustering:** `KMeans` with K = the number of classes, `n_init` 10, `random_state` seed, fitted once on the
  truth-filled non-test rows (the same centroids for truth and every imputer), then used to partition the truth test fold and each imputed test
  fold; ARI between the two partitions (higher is better; 1 for truth by construction). The one-hot encoder of the
  mixed and categorical tables is fitted on those training rows only. The user's approval (2026-12-19): "aprovo as duas
  escolhas — KMeans ajustado no treino limpo (mesmos centróides para truth e todos os imputadores no teste, com
  one-hot ajustado só no treino nas tabelas mistas/categóricas) e Frente 2 registrada como descritiva (sem chamada
  confirmatória, com medianas e contagens Nadeau–Bengio por leitor: LR, MLP, RF e KMeans ARI)".
- **Built-in checks:** each fill reproduces the `impute_score` logged by its run or offline CSV: B2 and the CPU imputers
  at rtol 1e-6 (`mean_mode`, whose `impute_score` is 1 by definition, on `mae_num_z` / `acc_cat`), except `hgb` at
  rtol 1e-4, fixed now: its last digits differ between machines (`src/training/baseline_cache.py`), although the B2
  runs and this script both run on medusa1. The GPU methods within a tolerance fixed by amendment before the first
  read. A failing check stops the unit and is reported.
- **Report (descriptive, no call):** per scenario (block × level) and method, per learner and measure, the median
  over the scenario's variants of the mean difference B2 − method (positive: B2's fill reads better), and the
  per-variant better / worse / none counts from B2's side, each variant's Nadeau–Bengio 95% interval on its 15 (seed,
  fold) pairs as in Front 1. For ReMasker on Block 1 the median runs over its 8 numerical tables, so it is not
  comparable with the 12-table medians of the other methods.
- **Staged read, fixed now:** a **preview** with truth, the classics, B2 and TabPFN v2 as soon as all their units
  exist; then the **full read** adding MaCoDE and ReMasker. The preview's numbers are not revised by the full read.
- **Amendment 2026-12-19 13:37 GMT-3 (before any read; no E238 score seen):**
  - **GPU methods' check, fixed:** each GPU fill (TabPFN v2, ReMasker, MaCoDE) rescored must give the offline CSV
    of the same fit, `impute/induced/baseline/<m>/impute_score`, at rtol 1e-6, atol 0. The fills and the CSV come
    from one fit, and the runner wrote only fills that reproduced that score at 1e-6
    (`fold_fills_export.check_fills`), so GPU nondeterminism cannot enter this check.
  - **The full stage is a separate CSV set** of truth, B2, ReMasker and MaCoDE per unit (the readers' fits are
    deterministic and refit there), so no preview row is recomputed and the full tally prints only the two added
    methods.
  - **Two further stops per fold**, beyond the ticket's: every observed test cell equals the complete sibling's in
    the fold's scale, and every categorical fill is spelt as some truth value of its column.
  - **Drift, as Disclosures promise:** the preview's tally also prints TabPFN v2's drift from E236's recorded
    `impute_score` (`/scratch/diogoneiss/explore/e236-offline/tabpfn`), the full read's prints the ReMasker Block 1
    refits' (`e236-offline/remasker`): |E238 − E236| / E236 per (variant, seed, fold), median and max per block, items
    without five finite pairs named. Computed only at those reads.

## Disclosures

- **Nothing here is held out.** Every table and seed was read on 2026-12-18/19 (E236, E237), and B2 was chosen after
  Block 2 (ticket 119). A result is a replication on seen folds.
- **The rivals' settings were seen on Block 2–3 tables under other seeds and table-level preprocessing,** none tuned on
  7001–7003: MaCoDE in E48 on `pendigits`, `letter`, `vehicle`, `biodeg`; ReMasker in E157–E160; not-MIWAE's fill
  chosen in E73 on `biodeg` and `spambase`.
- **Using seeds 7001–7003 again** leaves no untouched confirmation seed set for a future model change.
- **The downstream slice** (60/80nan and `probit_60nan`) was chosen after `impute_score` had been read on these folds.
- **GPU refits** (ReMasker, TabPFN v2) do not reproduce E236's recorded scores bit for bit; the drift is reported.

## Prior studies

- **E48** ([07](07-macode.md)): MaCoDE as an external deep baseline; K beat it on 20/21 development and 14/15
  confirmation variants, never worse; above the strong tier on 4 of 15.
- **E157–E160** ([55](55-remasker.md)–[58](58-remasker-off-mcar.md)): ReMasker; K better on 9/9 (E157, E158) and
  on `letter` 3/3 (E159); the paper's re-mask rule fixed E157's 80nan collapse (E158); no ground gained off MCAR
  (E160, refuted).
- **E236/E237** ([118](118-trident-v2-confirmation.md), [119](119-b2-follow-up.md)): ReMasker (paper rule, `fold`) on
  Block 1's 8 numerical tables at 7001–7003; B2 ahead (−12.0%, Holm p 0.031, 27/4/1). Its Block 1 refits here only
  re-export fills.
- **E161** ([mimic/09](../mimic/09-remasker-natural-gaps.md)): ReMasker worse than the mean fill on MIMIC natural gaps
  (edge-piled columns); no sentence drawn.
- **E72–E73** ([25](25-not-miwae.md), [26](26-notmiwae-fill.md)): not-MIWAE mixed; the draws fill failed on `biodeg`
  and `spambase`, the mean-based fill removed the failure.
- **E146** ([52](52-downstream-utility.md)): pilot; a classifier fitted on complete rows reads the `dist_score`
  checkpoint's fills better.
- **E147** ([53](53-imputer-utility.md)): pilot; `dist_score` orders imputers like the classifier only at MCAR 80nan.
- **E203** ([91](91-imputer-utility-prauc.md)): by PR AUC, TRIDENT's fill leads the four strong imputers in all three
  mechanisms (MCAR 4/4, MAR 4/4, MNAR 3/4: no verdict against missForest).
- **E205** ([92](92-imputer-prauc-tabpfn.md)): TabPFN's fill ahead of TRIDENT's by downstream PR AUC under MCAR and MAR.
- **E208** ([95](95-hybrid-utility-prauc.md)): the deployable hybrid narrows but does not close that gap under MCAR.
- All five downstream studies built their frames at table level, on other seeds; none clustered.

## Machines and schedule

medusa1, two RTX 5090; not-MIWAE and the classics on its CPUs. The 18 `letter` ReMasker items of Blocks 2–3
(`letter` × 20/40/60/80nan, `marf_60nan`, `probit_60nan` × 3 seeds) run on the SONIC SLURM cluster (medusa3–6, the
same RTX 5090), on the user's word of 2026-12-19 ("pode gerar o PEDIDO SLURM para o ReMasker em letter"), with the same
command and commit, outputs under `/scratch/diogoneiss/explore/e238-slurm-letter/` (rsynced here), and one reference
item (`vehicle_60nan` s7001) run on both machines. The mean/mode check covers them like every other CSV.
- **Launched 2026-12-19 13:05 GMT-3** from a pinned snapshot of commit `5b6207d` (`/scratch/diogoneiss/e238-code`,
  `git archive`, the main checkout's venv and data linked): one shared GPU queue
  (`/scratch/diogoneiss/explore/e238-offline/gpu.txt`, 4 workers a card, TabPFN fills first, then the rest dearest
  first) and 6 CPU workers for not-MIWAE (`cpu_notmiwae.txt`, 2 threads each). Three first items ran alone at 12:59 to
  time the methods and check the export on a GPU (MaCoDE `letter_60nan` s7001 about 7 min; ReMasker `vehicle_60nan`
  s7001 311 s, fills exported and self-checked, its mean/mode equal to `e236-b2-b2`'s; not-MIWAE
  `vehicle_probit_60nan` s7001 about 2.7 min a fold); they are items of the study, not extra runs, and were taken off
  the queues. No score was read.
- **Amendment 2026-12-20 01:50 GMT-3 (the user's go: "aplique a correção"), before any MaCoDE read:** 4 MaCoDE items
  FAILED on 2026-12-19 23:23–23:24 (`cmc_60nan` s7003, `cmc_80nan` s7001–s7003) with `RuntimeError: element 0 of
  tensors does not require grad` in `loss.backward()`: a training batch with no cell to predict (a small last batch
  whose observed cells the sampler left visible) gave a constant zero loss. `src/training/macode.py` now skips such a
  batch before the step (test `test_a_batch_with_no_cell_to_predict_is_skipped`). It changes no finished item: the skip
  only happens where the old code crashed, and the random streams are drawn in the same order. The 4 items are rerun
  from a snapshot of the fix's commit; the other 230 MaCoDE items stand.
- **Estimate at launch:** about 50 GPU-h single-process (ReMasker about 36, MaCoDE about 12, TabPFN about 2), so about
  10–13 h on the two cards; not-MIWAE about 40 min; the downstream preview after TabPFN's fills, a few hours of CPU.

## Outcome

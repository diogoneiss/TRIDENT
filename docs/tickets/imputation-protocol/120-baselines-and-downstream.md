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
  FAILED on 2026-12-19 23:23–23:24 (`cmc_60nan` s7001, `cmc_80nan` s7001–s7003) with `RuntimeError: element 0 of
  tensors does not require grad` in `loss.backward()`: a training batch with no cell to predict (a small last batch
  whose observed cells the sampler left visible) gave a constant zero loss. `src/training/macode.py` now skips such a
  batch before the step (test `test_a_batch_with_no_cell_to_predict_is_skipped`). It changes no finished item: the skip
  only happens where the old code crashed, and the random streams are drawn in the same order. The 4 items are rerun
  from a snapshot of the fix's commit; the other 230 MaCoDE items stand. Stamp corrected 2026-12-20: this amendment
  was committed at 01:47:52 GMT-3 in `69c435b`, not 01:50, before the reruns at 01:48 and the first MaCoDE read at
  01:49:55 GMT-3.
- **Estimate at launch:** about 50 GPU-h single-process (ReMasker about 36, MaCoDE about 12, TabPFN about 2), so about
  10–13 h on the two cards; not-MIWAE about 40 min; the downstream preview after TabPFN's fills, a few hours of CPU.

## Outcome

- **Read once per stage**, each after every item of its stage had finished, from pinned snapshots (`git archive`):
  not-MIWAE 2026-12-19 13:59 GMT-3 and the Front 2 preview 14:27 GMT-3 from `/scratch/diogoneiss/e238-code-b`
  (`5ef8ed3`); MaCoDE Blocks 1–4 2026-12-20 01:50, ReMasker Blocks 2 and 3 01:51–01:52 and the Front 2 full read
  01:55 GMT-3 from `/scratch/diogoneiss/e238-code-c` (`69c435b`, the reader code as in `5ef8ed3`). Commands
  `uv run --python 3.11 python -B scripts/explore/e238_read.py <macode 1|2|3|4 | remasker 2|3 | notmiwae>` and
  `scripts/explore/e238_downstream.py tally <preview|full>`. Reports, each copied verbatim below one provenance line:
  [not-MIWAE](../../reports/e238-notmiwae.md), MaCoDE [Block 1](../../reports/e238-macode-b1.md),
  [Block 2](../../reports/e238-macode-b2.md), [Block 3](../../reports/e238-macode-b3.md),
  [Block 4](../../reports/e238-macode-b4.md), ReMasker [Block 2](../../reports/e238-remasker-b2.md),
  [Block 3](../../reports/e238-remasker-b3.md), downstream [preview](../../reports/e238-downstream-preview.md) and
  [full](../../reports/e238-downstream-full.md).
- **Coverage complete, nothing excluded** (`--exclude` never used): MaCoDE 144 / 144, 48 / 48, 24 / 24 and 18 / 18
  items; ReMasker 48 / 48 and 24 / 24; not-MIWAE 12 / 12; every B2 run present. Every item passes the mean/mode check
  against its B2 run (rtol 1e-6), the protocol flags and a finite `impute_score` on every fold; every variant has its 15
  fold pairs. `dist_score` is missing only on MaCoDE's three Block 4 natural variants, by construction. Front 2: 108
  units in each of the preview and full CSV sets, no FAILED.
- **Front 1 sign convention:** gap = (B2 − rival) / rival of paired fold means, **negative: B2 ahead**; tallies are
  better / none / worse for B2 by each variant's Nadeau–Bengio 95% interval.

### Front 1

- **MaCoDE, Block 1: B2 ahead of MaCoDE.** Median of the 12 per-table mean gaps −12.1%, two-sided Wilcoxon p =
  0.000977 (a family of one); variants better 39 / none 9 / worse 0 of 48 (median over variants −12.8%; −13.9%,
  −12.8%, −12.1%, −10.8% at 20/40/60/80nan). B2 is never worse; "none" on all four `tic-tac-toe` variants, on
  `splice` at 20/40/60nan (`splice_80nan` better, −1.4%) and on `cmc_40nan` and `cmc_80nan`. MAE (z), beside: −14.0%,
  34 / 3 / 3 of 40, the worse ones `wall-robot-navigation` at 20/40/60nan (+22.4%, +20.7%, +10.3%; per table +12.1%).
  - **Where B2 does not lead: MaCoDE's `dist_score` is better than B2's on 21 of 48 variants** (18 / 9 / 21, median
    **+8.9%**; +7.2%, +19.4%, +13.2%, +15.0% at 20/40/60/80nan). Per table MaCoDE is ahead on `splice` (+178.4%),
    `churn` (+85.1%), `climate-model-simulation-crashes` (+68.9%), `tic-tac-toe` (+48.3%), `diabetes` (+35.4%),
    `wall-robot-navigation` (+31.1%) and `segment` (+7.1%); B2 on `mfeat-zernike` (−44.1%), `cmc` (−36.2%), `texture`
    (−33.2%), `wdbc` (−31.8%) and `steel-plates-fault` (−13.2%).
- **MaCoDE, Block 2: B2 ahead,** 15 / 0 / 1 of 16 (median −14.6%); the worse variant is `letter_20nan` (+3.0%). MAE
  −12.0%, 11 / 3 / 2 (worse on `letter_20nan` +19.5% and `letter_40nan` +5.0%). **`dist_score` does not favour B2:**
  −0.8%, 3 / 8 / 5, and +19.5% at 80nan (1 / 1 / 2); per table MaCoDE ahead on `letter` (+20.3%), `pendigits` (+7.4%)
  and `biodeg` (+2.3%), B2 on `vehicle` (−14.9%).
- **MaCoDE, Block 3: B2 ahead,** 8 / 0 / 0 pooled (`marf_60nan` 4 / 0 / 0, `probit_60nan` 4 / 0 / 0), median −16.5%.
  MAE −14.3%, 7 / 0 / 1; `dist_score` −9.9%, 5 / 2 / 1; both worse ones on `letter_marf_60nan` (MAE +1.4%,
  `dist_score` +5.5%).
- **MaCoDE, Block 4 (MIMIC-IV, descriptive, no call):** `impute_score` −10.7%, 6 / 0 / 0 (natural −10.4%, `tmatch_20nan`
  −12.8%); MAE −10.4%, 6 / 0 / 0; `dist_score` on the three `tmatch_20nan` variants +3.1%, 0 / 2 / 1 (worse on
  `mimic-wide-donor_tmatch_20nan`), missing on the natural ones. Caveats as declared: the cohort-level 0.5/99.5
  percentile clip of `build_mimic.py`; `gender` and `admission_type` are scored only where the evaluation mask hides
  them.
- **ReMasker, Block 2: B2 ahead,** 16 / 0 / 0 (median −7.0%; −10.7%, −5.9%, −4.1%, −8.4% at 20/40/60/80nan); MAE
  −7.5%, 15 / 1 / 0. **`dist_score` at 80nan favours ReMasker: +25.1%, 0 / 2 / 2** (worse on `pendigits_80nan` +56.5%
  and `letter_80nan` +26.6%; `vehicle_80nan` +23.6% none); over all 16 −5.1%, 7 / 7 / 2.
- **ReMasker, Block 3: B2 ahead,** 8 / 0 / 0 pooled (`marf_60nan` and `probit_60nan` 4 / 0 / 0 each), median −9.3%
  (−26.7% MAR, −7.3% MNAR); MAE −15.8%, 8 / 0 / 0; `dist_score` −27.8%, 8 / 0 / 0.
- **not-MIWAE (mean fill), Block 3 `probit_60nan`: B2 ahead, at the rule's minimum:** 2 / 1 / 1 of 4, median −3.6%.
  **B2 is worse on `vehicle_probit_60nan`** (0.6364 against 0.6038, +5.4%; MAE +11.3% and `dist_score` +12.3%, both
  worse) and level on `pendigits_probit_60nan` (+0.5%, none); better on `letter` (−7.8%) and `biodeg` (−8.2%). MAE −4.1%,
  1 / 2 / 1; `dist_score` −13.4%, 3 / 0 / 1. The draws fill (descriptive): 1 / 2 / 1, median −3.0%, `vehicle` worse
  again (+4.8%); on `biodeg` it scores 3.6652 against B2's 0.9113 (−75.1%, none), the draws fill's `biodeg` failure
  of E72–E73.

### Front 2 (descriptive, no call)

- **Sign convention:** per scenario the median over variants of the mean B2 − method, **positive: B2's fill reads
  better** (macro-F1, PR-AUC, ARI: higher is better), then better / none / worse for B2 by each variant's
  Nadeau–Bengio interval on 15 (seed, fold) pairs. A median's sign is not the tally; both are quoted.
- **Preview (truth, the classics, TabPFN v2), logistic PR-AUC and KMeans ARI per scenario** (every learner in the
  report):
  - **truth (the ceiling):** B2 is behind truth everywhere and better than it on no variant of any learner. Logistic
    PR-AUC −0.0997 (0 / 0 / 12) at Block 1 60nan, −0.2438 (0 / 0 / 12) at 80nan, −0.1857 (0 / 0 / 4) at Block 2 60nan,
    −0.4689 (0 / 0 / 4) at 80nan, −0.1965 (0 / 0 / 4) at Block 3 `probit_60nan`; KMeans ARI −0.4507, −0.7378,
    −0.2975, −0.6194, −0.4801 (worse on every variant). On both measures the gap widens from 60nan to 80nan in Blocks
    1 and 2.
  - **`mean_mode`:** B2 ahead in every cell, worse on no variant; logistic PR-AUC +0.0314 (8 / 4 / 0), +0.0189
    (5 / 7 / 0), +0.2246 (4 / 0 / 0), +0.0949 (4 / 0 / 0), +0.2222 (4 / 0 / 0).
  - **`knn10`:** +0.0206 (6 / 5 / 1), +0.0138 (5 / 7 / 0), +0.1610 (4 / 0 / 0), +0.0897 (3 / 1 / 0), +0.1639
    (4 / 0 / 0); worse on at most 1 variant in any cell.
  - **`hgb`:** +0.0154 (5 / 6 / 1), +0.0102 (5 / 6 / 1), +0.0518 (2 / 2 / 0), +0.0251 (2 / 2 / 0), +0.0516
    (3 / 1 / 0); every median positive.
  - **`missforest`:** +0.0096 (3 / 9 / 0), +0.0036 (2 / 10 / 0), +0.0289 (2 / 2 / 0), +0.0028 (2 / 1 / 1), +0.0285
    (2 / 2 / 0). Block 2 80nan is its closest scenario: logistic F1 −0.0029 (1 / 3 / 0), worse on one variant for
    logistic and MLP PR-AUC (2 / 1 / 1); Block 1 80nan logistic F1 3 / 7 / 2.
  - **`ice`:** +0.0058 (5 / 7 / 0), +0.0154 (5 / 7 / 0), +0.1212 (2 / 2 / 0), +0.0620 (3 / 1 / 0), +0.1256
    (3 / 1 / 0).
  - **TabPFN v2: ahead of B2 on PR-AUC in Block 1 and in Block 2 at 80nan.** Block 1 60nan: PR-AUC −0.0048 (1 / 8 / 3)
    logistic, −0.0037 (0 / 10 / 2) MLP, −0.0052 (0 / 10 / 2) forest; also MLP F1 −0.0030 (0 / 12 / 0) and forest F1
    −0.0052 (0 / 10 / 2); positive on logistic F1 (+0.0044, 1 / 10 / 1) and KMeans ARI (+0.0104, 0 / 12 / 0). Block 1
    80nan: PR-AUC −0.0094, −0.0081, −0.0093 (1 / 8 / 3 each), MLP F1 −0.0022 (1 / 9 / 2); positive on logistic F1
    +0.0022 (4 / 8 / 0), forest F1 +0.0050 (2 / 9 / 1) and ARI +0.0031 (1 / 11 / 0). Block 2 80nan: negative on all six
    classifier cells (logistic PR-AUC −0.0205, 0 / 3 / 1; MLP and forest PR-AUC −0.0087 and −0.0164, 0 / 3 / 1; F1
    1 / 3 / 0 each), ARI +0.0099 (1 / 3 / 0). B2 leads TabPFN v2 at Block 2 60nan (logistic PR-AUC +0.0106, 2 / 2 / 0,
    every cell 2 / 2 / 0) and at Block 3 (+0.0152, 2 / 2 / 0; forest PR-AUC 2 / 1 / 1).
- **Full read (MaCoDE and ReMasker only, a separate CSV set; no preview row recomputed):**
  - **MaCoDE:** every median positive. Logistic PR-AUC +0.0325 (7 / 4 / 1), +0.0355 (7 / 4 / 1), +0.0782
    (4 / 0 / 0), +0.0590 (3 / 1 / 0), +0.0908 (4 / 0 / 0); KMeans ARI +0.0766 (8 / 3 / 1), +0.0473 (7 / 4 / 1),
    +0.0570 (3 / 1 / 0), +0.0682 (3 / 1 / 0), +0.0655 (3 / 1 / 0). Worse on at most 2 of 12 in Block 1 (forest F1
    5 / 5 / 2 and forest PR-AUC 4 / 6 / 2 at 60nan, forest F1 4 / 6 / 2 at 80nan; 1 elsewhere) and on 1 of 4 for
    forest PR-AUC at Block 2 60nan (1 / 2 / 1).
  - **ReMasker** (Block 1 over its 8 numerical tables, not comparable with the 12-table medians): every median
    positive. Logistic PR-AUC +0.0160 (1 / 6 / 1) and +0.0328 (3 / 4 / 1) in Block 1, +0.0285 (2 / 2 / 0) and
    +0.0423 (2 / 2 / 0) in Block 2, +0.0428 (3 / 1 / 0) in Block 3; KMeans ARI +0.0137 (0 / 8 / 0), +0.0262
    (1 / 7 / 0), +0.0173 (0 / 4 / 0), +0.0281 (1 / 3 / 0), +0.0227 (1 / 3 / 0). Worse on 1 of 8 in most Block 1 cells
    (2 for forest PR-AUC at 80nan, 1 / 5 / 2); worse on no variant in Blocks 2 and 3.
- **Drift of the GPU refits from E236's recorded `impute_score`:** zero. TabPFN v2 (preview) median and max 0.00e+00
  on 360, 120 and 60 fold pairs (Blocks 1, 2, 3); ReMasker Block 1 (full) 0.00e+00 on 240; no item without five finite
  fold pairs. The drift that Disclosures expected did not occur.

### Disclosures, as they stand after the reads

- **Nothing here is held out** (see Disclosures above): every table and seed was read in E236/E237 and B2 was chosen
  after Block 2; every result is a replication on seen folds.
- **4 MaCoDE items FAILED** (`cmc_60nan` s7001, `cmc_80nan` s7001–s7003) on the empty-batch bug; fixed in `69c435b`
  on the user's go and rerun 2026-12-20 01:48–01:49 GMT-3 from that snapshot, before any MaCoDE read (amendment in
  Machines and schedule). The first rerun queue also named `cmc_60nan` s7003, which the runner skipped as already done;
  s7001 went in a second queue.
- **The 18 `letter` ReMasker items ran on the SONIC SLURM cluster** (`/scratch/diogoneiss/explore/e238-slurm-letter`).
  Its reference item `vehicle_60nan` s7001 was identical to medusa1's except `fit_seconds`: the CSV and the 5 fills
  files byte-identical.
- **The MaCoDE and ReMasker "Blocks 2 and 3" stages were printed twice by the reader**, once per block mode
  (`macode 2`, `macode 3`, `remasker 2`, `remasker 3`), from the same data; no call was redone.
- **The TabPFN v2 and ReMasker Block 1 refits for Front 2 reproduced E236's recorded `impute_score` exactly** (drift 0
  on 540 and 240 fold pairs).

### Reading

- On `impute_score` B2 is ahead of MaCoDE (Blocks 1–3, and on all 6 MIMIC-IV variants descriptively), ReMasker
  (Blocks 2–3, worse on no variant) and not-MIWAE (`probit_60nan`, at the rule's minimum, worse on `vehicle`). It does
  not lead everywhere beside: MaCoDE's `dist_score` is better on 21 of 48 Block 1 variants (+8.9%) and on more Block 2
  variants than B2's (3 / 8 / 5), and ReMasker's at Block 2 80nan (+25.1%).
- Downstream, B2's fill reads better than the five classics, MaCoDE and ReMasker in every scenario's medians but one
  (missForest's logistic F1 at Block 2 80nan, −0.0029, 1 / 3 / 0), but not better than TabPFN v2's on PR-AUC in Block 1 (worse on 2–3 of 12 per learner) and at Block 2 80nan; and every
  imputer, B2 included, stays far from truth's ceiling. Descriptive, no call.
- **Closed 2026-12-20.** No default or configuration is chosen from E238;
  [ADR 0039](../../adr/0039-the-imputation-protocol-and-b2-as-its-reference-configuration.md) stands and B2 stays the
  imputation reference configuration.

## Addendum 2026-12-20 GMT-3: the metrics panel (descriptive complement, pre-registered before any export)

Written 2026-12-20 12:10 GMT-3, after E238 closed (`e6800ab`) and before any fill of the panel was exported or any of
its measures computed. It adds a descriptive read beside E238; it changes no recorded number, no line above, and
neither E236's, E237's nor E238's Outcome, nor
[ADR 0039](../../adr/0039-the-imputation-protocol-and-b2-as-its-reference-configuration.md). No call is made, no Holm
correction, and no default or configuration is chosen from it.

- **The user's request (2026-12-20), verbatim excerpts:** "quero o painel 100% completo nos 4 blocos para todos os 13
  baselines"; "não deixe as MIMIC `natural` de fora"; and, for the sliced Wasserstein's categorical columns, "construa
  as categorias a partir do **vocabulário do fold de treino** (não da tabela inteira), para ficar 100% consistente com
  `fold_preprocessing=fold`". The brief this answers asked to "fechar o painel completo de métricas de fidelidade ...
  para todos os 13 baselines lado a lado com o B2" (the brief's wording). "Complete" means every (method, variant,
  seed, fold) inside each method's designed coverage below; the absences listed there are by design, not gaps.
- **What it is:** B2 against 13 baselines on six fidelity measures, on E236's folds, seeds 7001–7003, 5 folds,
  `FOLD_PREPROCESSING fold`, every table and variant of Blocks 1–4 as E236/E237 ran them.
- **Nothing here is held out:** every table and seed was read in E236, E237 and E238, and B2 was chosen after Block 2;
  the panel is a description of seen folds and supports no held-out claim.

### B2's cells

B2 is not retrained. Its fills are the fold ledgers `imputation_fold_<k>_cells.csv` of the B2 runs under
`/scratch/diogoneiss/explore`: Block 1 `e237-b1-b2` (144 runs), Block 2 `e236-b2-b2` (48), Block 3 `e237-b3-b2` (24),
Block 4 `e236-b4-b2` (18). The population read is `induced`; on the three MIMIC `*_natural` variants, which have no
complete sibling, it is `masked`.

### The 13 baselines, and where each is absent by design

TabPFN v2 counts as one baseline with two modes (pure everywhere; PM on the MIMIC natural variants), so the 14 columns
below are 13 baselines.

- **The 9 classics**, all blocks: `mean_mode`, `knn5`, `knn10`, `hgb`, `lgbm`, `missforest`, `ice`, `softimpute`,
  `condexp`.
- **ReMasker**, Blocks 1–3 on purely numerical tables only (Block 1's 8 numerical tables). Absent from categorical and
  mixed tables and from Block 4, by the user's decision (as in E238's Front 1).
- **MaCoDE**, all blocks.
- **not-MIWAE**, Block 3 `probit_60nan` only: `notmiwae_mean` is the column; `notmiwae_draws` is printed beside it.
- **TabPFN v2 pure**, all blocks.
- **TabPFN v2 PM** (20% NaN in its context, `_ctx20`), the three MIMIC natural variants only.

### Measures and their sources

Six measures: `impute_score`, `rmse_num_z`, `mae_num_z`, `macro_f1_cat`, `dist_score` and `sw_score`; raw SW printed
beside `sw_score`.

- **`impute_score`, RMSE, MAE, macro-F1 come only from the frozen records.** B2 and the classics: the B2 run's
  `raw_fold_metrics.csv`, keys `impute/<population>/impute_score` (and `rmse_num_z`, `mae_num_z`, `macro_f1_cat`) for
  B2 and `impute/<population>/baseline/<name>/<metric>` for each classic. The rivals' records, keys
  `impute/<population>/baseline/<name>/<metric>`: TabPFN v2 (pure and `_ctx20`)
  `/scratch/diogoneiss/explore/e236-offline/tabpfn`; ReMasker Block 1 `e236-offline/remasker`, Blocks 2–3
  `e238-offline/remasker` and `e238-slurm-letter/remasker`; MaCoDE `e238-offline/macode`; not-MIWAE
  `e238-offline/notmiwae`. The refit CSVs `e238-offline/tabpfn` and `e238-offline/remasker-b1`, like the new exports
  under `e238-panel/`, supply fills only, gated against these records. No refit supplies any of these four numbers.
- **`dist_score`** is E236's: marginal W1 on numerical columns and TV on categorical columns, as
  `scripts/explore/report.py` `cells_dist_score` and `e238_read.rival_dist` compute it.
- **`dist_score` and SW come from fills.** B2's from its ledger; each method's from a per-cell fills file: the E238
  fills where they exist (`/scratch/diogoneiss/explore/e238-offline/{macode,remasker,remasker-b1,notmiwae,tabpfn}/fills`,
  `/scratch/diogoneiss/explore/e238-slurm-letter/remasker/fills`), otherwise a new export below.

### Fills to export (fresh directories)

Each new export goes to its own fresh directory, `/scratch/diogoneiss/explore/e238-panel/<method>/` (the per-fold CSV)
and `/scratch/diogoneiss/explore/e238-panel/<method>/fills` (the per-cell fills); nothing under `e236-*`, `e237-*`,
`e238-offline` or `e238-slurm-letter` is written. The refits supply fills only: their score is a gate, never a
replacement for the recorded one.

- **The classics:** 234 items (every variant and seed of Blocks 1–4), on CPU.
- **TabPFN v2 pure:** Blocks 1–2 at 20/40nan, Block 3 `marf_60nan`, Block 4 all 6 variants; **TabPFN v2 PM** on the 3
  MIMIC natural variants.
- **ReMasker:** Block 1 at 20/40nan (the 8 numerical tables).
- **MaCoDE:** the 3 MIMIC natural variants (masked cells).

This supersedes, for the panel only, the earlier statement that the `mimic-*_natural` variants write no fills (top of
this ticket) and E238's note that MaCoDE's `dist_score` is missing there: those lines stand as the record of E238.

### Gate and failure policy

Per (method, variant, seed, fold), before the fills are read:

1. The fills file's cells (row, column) are exactly the B2 ledger's cells of that population and fold, with equal
   `actual` (numbers at rel tol 1e-9; categories equal as strings).
2. Rescoring the fills gives the method's recorded `impute_score` for that fold within rel tol 1e-6.

A refit outside 1e-6 but within 0.005 absolute (E182's gate) is read and flagged with its drift. Beyond 0.005, that
(method, variant, seed) is excluded from `dist_score` and SW and reported; its recorded `impute_score`, RMSE, MAE and
macro-F1 stay in the panel. Every drift is reported: median and max per method and block.
A fills file failing check 1 excludes that (method, variant, seed) from `dist_score` and SW and is reported; its
recorded `impute_score`, RMSE, MAE and macro-F1 stay in the panel.

### SW (sliced 1-Wasserstein), exactly

Adapted to the fold from E182's `scripts/experiments/sliced_run.py` (`directions`, `sliced`):

- **Rows:** the test-fold rows holding at least one scored cell. Each row is built twice: once with the method's fills
  in its scored cells, once with the truth; its other cells as observed.
- **Numbers** are in the fold's standardized space (StandardScaler fit on the fold's training rows,
  `src/training/data.py` `fold_scaled`); the ledgers and fills are already in it.
- **Categorical columns:** each is one-hot over the **training fold's** observed categories of that column (sorted),
  plus one `unseen` slot that takes any value not among them (a truth, an observed test value or a fill); the block is
  divided by √2, so a wrong category is one standardized unit away. The vocabulary is the training fold's, not the
  whole table's (the user's decision above), so the encoding is consistent with `fold_preprocessing=fold`.
- **Real gaps** left in those rows (MIMIC natural only: test NaNs that are not scored cells) are set identically in
  both versions: numbers to 0 (the training mean), categoricals to the all-zero block.
- **Directions:** 2048 unit vectors drawn from `numpy.random.default_rng([seed, fold]).normal`, each normalised, of
  width = the numerical column count + Σ over categorical columns of (training categories + 1); the same directions for
  every method of the fold.
- **SW** = the mean over directions of the mean |sorted projection of the filled rows − sorted projection of the true
  rows|. **`sw_score`** = SW(method) / SW(`mean_mode`) on the same fold.
- **Control:** E182's shuffled-truth control (each column's truths permuted among its scored cells, rng
  `[seed, fold, 1]`) is printed beside as a sanity row; no gate.

### Summary (descriptive, no call, no Holm)

- Per block and per group (Blocks 1–2: 20/40/60/80nan; Block 3: `marf_60nan`, `probit_60nan`; Block 4: `natural`,
  `tmatch_20nan`), per method and measure: the median over variants of the per-variant mean relative gap
  (B2 − method) / method over its 15 fold pairs, and the tally better / none / worse of the per-variant Nadeau–Bengio
  95% interval (`scripts/explore/report.py` `nadeau_bengio_interval`). "Better" means lower for `impute_score`, RMSE,
  MAE, `dist_score` and `sw_score`, and higher for macro-F1.
- Block 1 also: a two-sided Wilcoxon over the tables of the per-table mean relative gap, unadjusted and descriptive,
  with n printed beside every p (ReMasker has 8 tables; macro-F1 uses only the tables with a categorical column).
- Output: `docs/reports/e238-metrics-panel.md`, read once, after every item exists, by a reader committed before its
  first real read.

### Machines

medusa1's two GPUs (8 workers) for the TabPFN, ReMasker and MaCoDE exports, and its CPUs for the classics, all from a
pinned snapshot (`git archive`) of the one commit holding this addendum, the log amendment,
`scripts/experiments/classics_run.py` and the fill-export edits (`fold_fills_export.py`, `macode_run.py`,
`remasker_run.py`, `tabpfn_cell.py` and their test). The queue files in `e238-panel/` (`cpu_classics.txt`, 234 items;
`gpu.txt`, 192 = 9 MaCoDE + 48 ReMasker + 135 TabPFN; `make_queues.py`; 12:07 GMT-3) came before this addendum and
are not exports. The reader is committed later, before its first real read.

### Amendment 2026-12-20 13:54 GMT-3: the reader's rules, fixed before its first read

The reader (`scripts/explore/e238_panel.py`) is committed with this amendment; no real score has been read. It adds
these rules, none of which changes a recorded number:

- **Gap:** as written above, the mean over the paired folds of (B2 − method) / method. This is not the ratio of the
  paired fold means that E236–E238's reports print, so a panel `impute_score` gap can differ slightly from the one
  in `docs/reports/e236-*`/`e238-*` for the same pair. A variant whose method has a fold at 0 gets a non-finite
  gap: it is left out of the median and the Wilcoxon, kept in the better / none / worse tally, and listed under
  "Gap not finite". A variant with no fold pair left (e.g. excluded on all 3 seeds) is listed as "(0)".
- **Gate granularity:** a check-1 failure, a drift above 0.005 or a non-finite score (recorded or rescored) on any
  fold excludes the whole (method, variant, seed) from `dist_score` and SW. Drift is absolute,
  |rescored − recorded|. B2 has no gate (its fills are its own record).
- **The read stops, printing no score (exit 1),** if a fold rebuild does not reproduce its run (an induced cell
  observed in the rebuilt test fold, a masked cell's value differing from the ledger's, or mean/mode's RMSE or
  accuracy differing from the B2 run's, rel 1e-6), or if a fold's column has no mean/mode per-column row for
  `dist_score`. It refuses (exit 3) while any item is missing, and refuses when the reader or any tracked file
  under `scripts/` or `src/` differs from the commit.
- **Vocabulary:** the training fold's rows only (`fold.train_indices`), as the scaler and mean/mode are fit.
  The real-gap placeholder applies wherever a real gap is left in a scored row (only MIMIC natural has any), and
  the count is printed.
- **Fills directory:** the first candidate holding all five folds of an item (E238's before `e238-panel/`), never
  folds from two directories.

### Amendment 2026-12-20 18:45 GMT-3: how the exports ran

- **medusa1's card 0 fell off the bus at 15:43 GMT-3** ("Unable to determine the device handle for GPU0: Unknown
  Error"); from then on no new process on medusa1 could use CUDA. 8 items failed or were stopped at the crash, and
  17 items that started after it ran silently on the CPU (12 ReMasker, wdbc and climate at 20/40nan; 5 TabPFN,
  vehicle 20/40nan). Their files were moved unread to `e238-panel/quarantine-cpu-2026-12-20/`; 12 TabPFN items
  (pendigits, letter) refused the CPU and failed. The queue was stopped at 16:35.
- On the user's go ("o que caiu pode ser relançado sim", then "pedido slurm!"), the 147 missing GPU items ran on the
  SONIC SLURM cluster (experiment `e238-panel-slurm`, commit `577fda4`) with two reference items, ReMasker
  `mfeat-zernike_20nan` 7001 and TabPFN `vehicle_60nan` 7001: both CSVs equal medusa1's except `fit_seconds`, and
  their 10 fills files are byte-identical. The cluster's 8 OOM failures were resubmitted there and finished. The 147
  items were copied into `e238-panel/{remasker-b1,tabpfn}/`, where the reader looks.
- The 9 classics' 234 items ran on medusa1's CPU with no failure.

### Outcome of the metrics panel (2026-12-20, descriptive, no call)

Read once at 18:34 GMT-3 ([report](../../reports/e238-metrics-panel.md)); coverage complete, no item excluded, two
flagged (TabPFN v2 `letter_20nan` s7002 and `pendigits_40nan` s7002, max drift 3.5e-06 and 7.2e-07); every other
refit reproduces its record within 4.4e-16 (TabPFN v2 PM 2.2e-08). Gap = mean over paired folds of
(B2 − method) / method, negative: B2 lower; tallies better / none / worse.

- **RMSE (z):** on the median gap B2 is lower than every classic, ReMasker and MaCoDE in every block. TabPFN v2 is the exception in
  Block 1 (+2.7%, 3 / 18 / 19; Wilcoxon over tables +2.2%, p 0.0645, n 10) and ties it in Blocks 2–3 (−0.6%,
  4 / 10 / 2; +0.2%, 3 / 3 / 2); B2 is lower in Block 4 (−5.1%, 4 / 2 / 0; PM −0.8%, 1 / 2 / 0).
- **`dist_score`:** B2 is not uniformly ahead. In Block 1, HGB (+10.8%, 17 / 8 / 23), LightGBM (+4.1%,
  16 / 11 / 21) and MaCoDE (+9.4%, 18 / 9 / 21) are ahead of B2 on more variants than behind, and ReMasker is ahead
  at 80nan (+18.6%); missForest ties (−2.0%, 18 / 15 / 15); TabPFN v2 is behind B2 (−8.1%, 20 / 19 / 9). In Blocks 2–3
  B2 leads every method on the overall median; within groups the method is ahead of B2 for ReMasker, MaCoDE and
  missForest at Block 2 80nan (+25.0%, +19.6%, +7.7%) and TabPFN v2 at Block 2 20nan (+13.1%) and Block 3 MAR
  (+16.9%, 1 / 0 / 3). In Block 4 MaCoDE is ahead of B2 (+17.2%, 0 / 2 / 4; natural +36.0%).
- **`sw_score`:** same picture. Block 1: B2 ahead of TabPFN v2 (−6.5%, 18 / 23 / 7; Wilcoxon −6.0%, p 0.00684, n 12),
  missForest (−4.0%, 18 / 18 / 12) and ReMasker (−11.0%); level with MaCoDE (+0.3%, 20 / 8 / 20); behind HGB
  (+5.3%, 14 / 11 / 23) and LightGBM (+3.2%). Blocks 2–3: B2 ahead of every method on the median (TabPFN v2 −13.7%,
  11 / 5 / 0 and −8.2%, 4 / 4 / 0; MaCoDE −14.3% and −17.5%; not-MIWAE −17.5%, 3 / 0 / 1); within groups ReMasker,
  MaCoDE, HGB and LightGBM are ahead of B2 at Block 2 80nan (+18.7%, +10.1%, +2.4%, +2.2%). Block 4: behind MaCoDE (+7.9%, 0 / 2 / 4), level with kNN-5 and LightGBM, ahead of
  TabPFN v2 (−3.3%) and PM (−5.0%, 3 / 0 / 0).
- **Reading:** on point accuracy (RMSE) B2 leads every baseline but TabPFN v2 in Block 1; on the two distributional
  scores its lead is smaller and not uniform: tree imputers (HGB, LightGBM) and MaCoDE keep the marginal and joint
  distributions as well as or better than B2 on Block 1's tables and MaCoDE on MIMIC. No recorded number, call,
  Outcome or ADR 0039 changes.

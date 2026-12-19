# TRIDENT v2 against v1, the baselines and TabPFN v2 on held-out tables and seeds (E236; pre-registered 2026-12-17 GMT-3)

Written and committed before any cell of this study ran. The confirmation of the v2 bundle found in exploration
([2026-12-15-v2](../../exploration/2026-12-15-v2.md); protocol in [README](../../exploration/README.md)); one ticket for
all four blocks, one ADR for the bundle after the read.

- **The user's go (2026-12-17), verbatim excerpt:** "congelar o TRIDENT v2 = `b2-pretrain` ... partir agora para a
  bateria confirmatória limpa ... faça o pré-registro conciso da confirmação (1 ticket enxuto cobrindo os 4 blocos ...)
  e já dispare o Bloco 1 na fila hoje mesmo". The blocks, arms, tables and seeds are the user's; the decision rules
  below are the agent's proposal.
- **Arms (one configuration for every table, no file under `datasets/hiperparams/` read):**
  - **v2** = [`configs/v2.json`](../../../configs/v2.json): H readout (`DECODE_CHECKPOINT loss`,
    `DECODE_CALIBRATION none`), `FOLD_PREPROCESSING fold`, `MASK_RULE row` (rates U(0.15, 0.75)),
    `NUMERICAL_EMBEDDING ple` (`PLE_BINS` 16), `ACTIVATION gelu`, `EPOCHS_PRE` 300, `EPOCHS_DECODE` 450,
    `NUMERICAL_HEAD mse`, `ENCODER_MODE full`, over the imputation task defaults.
  - **v1** = [`configs/v1.json`](../../../configs/v1.json): the H readout and fold preprocessing alone (exploration's
    `v2-ref`).
  - **Live baselines** (logged by every run, through the per-fold baseline cache): the bar (best of mean/mode, kNN5,
    kNN10, HGB, LightGBM), missForest, `strong_live` (best of missForest, condexp, softImpute, ICE).
  - **Offline:** TabPFN v2 (`scripts/explore/tabpfn_cell.py`, the runs' folds and cells under fold preprocessing; its
    recomputed mean/mode equals each run's own) and, on the numerical-only primary tables, ReMasker under the paper's
    re-masking rule (E158's), on the same folds.
- **Runner:** `scripts/explore/cell.py <experiment> <variant> <seed> config=<v1|v2> stage=confirm`, run by
  `scripts/explore/card_daemon.sh` (two RTX 5090 on medusa1, 4 workers each), MLflow tags `stage=confirm`,
  `experiment=e236-<block>-<arm>`, `base_config`. Code at the commit of this ticket; nothing under `src/` changes
  while a block runs.
- **Seeds:** 7001, 7002, 7003 (never run before). 5-fold CV, evaluation mask rate 0.2.

## Blocks

1. **Primary holdout:** the 12 OpenML tables of E197/E198/E200 (`climate-model-simulation-crashes`,
   `wall-robot-navigation`, `tic-tac-toe`, `mfeat-zernike`, `segment`, `cmc`, `steel-plates-fault`, `wdbc`, `texture`,
   `churn`, `diabetes`, `splice`) × MCAR 20/40/60/80nan × 3 seeds = 144 runs per arm (v2, v1). TabPFN v2 on all 48
   variants; ReMasker (paper rule) on the 8 numerical-only tables (all but `tic-tac-toe`, `cmc`, `churn`, `splice`).
2. **Secondary tables and ablation:** `pendigits`, `letter`, `vehicle`, `biodeg` × MCAR 20/40/60/80nan × 3 seeds, v2 and
   v1 and TabPFN v2. Ablation on the same 48 runs per row, same folds: (1) v1; (2) v1 + `MASK_RULE row`; (3) B2 =
   v2 with `EPOCHS_PRE` 0, `EPOCHS_DECODE` 750; (4) v2. Training time of B2 against v2 on a dedicated card: one
   process at a time, the four tables at 60nan, seed 7001.
3. **Off MCAR:** the same four tables at `marf_60nan` (MAR) and `probit_60nan` (MNAR) × 3 seeds: v2, v1, TabPFN v2.
4. **MIMIC-IV:** `mimic-sofa_natural`, `mimic-cardio_natural`, `mimic-wide_natural` and their `tmatch` variants: v2, v1,
   TabPFN v2 plain and with 20% NaN in its context on the natural variants. Held until the tables are rebuilt with
   fixed physiological bounds on gorgona8 (offline since 2026-12-12); if it is still offline when Block 3 ends, the
   user is asked before Block 4 runs.

## Disclosures

- The 12 primary tables' earlier runs (E197–E201, E211, E216, E221) were read; no v2 choice was made on them, and no
  exploration cell ran them or seeds 7001–7003.
- The secondary tables and `mimic-cardio` were seen by earlier default decisions; `mimic-sofa` is one of the six
  exploration tables. Their blocks are stated as secondary.
- v2 was chosen on the exploration set with the exploration's own baselines and TabPFN read (2026-12-17), so the
  confirmation tests a fixed bundle, not a search.

## Measures and decision rule (fixed before the read)

- **Unit:** a variant (table × level), 15 fold pairs (3 seeds × 5 folds), population as `scripts/explore/report.py`
  reads it (induced where the run scored it). Lower `impute_score` is better.
- **Per variant:** the Nadeau–Bengio corrected 95% interval (test/train 1/4) on the fold differences of
  `impute_score`; "better" or "worse" when it excludes 0, else "none". Tallied per opponent.
- **Across tables:** per table, the mean over its levels of the relative gap of paired means, (A − B) / B; a
  two-sided Wilcoxon signed-rank test over tables; Holm across the opponents of one block.
- **Panel:** RMSE (z), MAE (z), macro-F1 on categorical cells, `dist_score`, each with the same across-tables test;
  training time as summed fold `total_seconds` per arm, read as indicative (shared cards) except the dedicated pass.
- **Primary call (Block 1, v2 against v1):**
  - **supported** if the Wilcoxon over the 12 tables has p < 0.05 with v2 ahead, MAE and `dist_score` are not
    significantly worse (p ≥ 0.05 or v2 ahead), and v2 is "worse" on at most 3 of the 48 variants;
  - **refuted** if p < 0.05 with v1 ahead, or v2 is "worse" on more than 12 of 48;
  - **mixed** otherwise.
- **Against the opponents (Block 1):** v2 against the bar, missForest, `strong_live` and TabPFN v2 (12 tables), and
  ReMasker (8 tables): "v2 ahead of X" when the Holm-adjusted p < 0.05 with v2 ahead, "behind" the other way, "no
  call" otherwise; per-variant tallies beside. v1 against the same opponents is reported beside, without a call.
- **Blocks 2 and 3 (4 tables, where a Wilcoxon cannot reach 0.05):** called on the per-variant tallies: v2 against v1
  **supported** if "better" on at least half the variants and "worse" on at most one; **refuted** if "worse" on more
  variants than "better"; **mixed** otherwise. Opponents the same way. The ablation is descriptive: each row against
  the one before, tallies and medians, with the dedicated timing.
- **Block 4:** per variant tallies and medians, descriptive, no call.
- **Read once per block,** after every cell of the block has finished; no score of a block is read before. The
  reading script (an extension of `scripts/explore/scoreboard.py` to several seeds and per-table tests, with a
  selftest on synthetic frames) is committed before the first read.
- **A FAILED cell** is reported to the user and not rerun without their go; a variant missing a seed is read on the
  seeds it has and named.

- **Clarified 2026-12-17, before any cell finished and before any score was read** (from a review of the launch):
  - The primary call's p (v2 against v1) is unadjusted; Holm runs over the opponents only (Block 1: the bar,
    missForest, `strong_live`, TabPFN v2, ReMasker; five).
  - The primary call's gate is MAE and `dist_score` alone, as the rule above states; MAE's test (and RMSE's, reported in
    the panel without gating) runs over the tables with numerical cells (10 in Block 1: `tic-tac-toe` and `splice` are
    all categorical). Worded so on the user's word of 2026-12-17, before any read; macro-F1 has categorical cells on 4 Block 1 tables, where a Wilcoxon cannot reach 0.05, so it is
    reported with its tally, without a test call. `dist_score` is lower-is-better like `impute_score`.
  - ReMasker runs on 8 tables: with Holm over five, a call needs all 8 tables one way (exact p 2/256 × 5 = 0.039).
  - Block 3 is called on its 8 variants pooled (MAR and MNAR), each family's tally reported beside.
  - Offline `fit_seconds` (TabPFN, ReMasker) are measured on cards shared with the queue and are not compared.
- **Widened 2026-12-17 17:44 GMT-3, on the user's word, before any score was read** ("Enfileirar o TabPFN v2 dos Blocos
  2 e 3 já ... Ampliar o passe de tempo em placa dedicada ... Preparar o script de leitura do E236 agora"):
  - TabPFN v2 runs offline on Blocks 2 and 3 (24 variants × 3 seeds, the runs' folds, fold preprocessing), after
    Block 1's offline passes; v2 against TabPFN v2 there is called on tallies like the other opponents.
  - The timing pass (Block 2's four tables at 60nan, seed 7001, one process at a time on one card, after the queue
    empties) measures B2, v2, v1, TabPFN v2 and ReMasker (all four tables are numerical), each fold's `fit_seconds`
    (TRIDENT: pre-training plus decoder training to the kept checkpoint) apart from `impute_seconds` (producing the fills
    for the scored test cells, scoring and the baselines excluded), with `scripts/explore/timing_cell.py`, a new file;
    a card that held any other process during a pass is named, not called dedicated. Descriptive, no call.
    Fixed 18:31 GMT-3, before the pass ran: each arm is read as its median fold (fold 1 carries one-off start-up
    costs), TRIDENT's inference as the bracket [forward passes, impute window]; the card is polled every 30 s; the
    pass keeps no score (none in its CSVs or logs; the runs' own files are deleted).
    Fixed again on the user's word, before the pass ran ("use `torch.cuda.synchronize()` antes e depois ... meça
    `impute_seconds` apenas no forward de inferência ... registre `fit_seconds`, `predict_seconds` e `total_seconds`
    ... registrar `exclusive=true/false`"): every clock read is synchronised; TRIDENT's `impute_seconds` is the forward
    passes on the test fold alone, with the kept model loaded (the wider window kept beside as
    `impute_window_seconds`); every arm logs `fit_seconds`, `predict_seconds`, `total_seconds`; each item polls
    `nvidia-smi` at start, every 30 s and at its end and logs `exclusive`. The pass starts only on a card with no other
    user's process; if both are busy when the queue empties, the user is asked instead.
  - The read (`scripts/explore/e236_read.py`, committed with its selftest before the first read) adds, all descriptive
    and without calls: per-table rows (v2, v1, the bar, missForest, `strong_live`, TabPFN v2, ReMasker; and the panel),
    per missingness level, numerical-only against mixed or categorical tables (Block 1), and in Block 2 `pendigits` and
    `letter` apart (v2, v1, TabPFN v2, B2) beside the ablation. TabPFN's context is capped at 10,000 rows, which binds
    on `letter`.
  - Block 4, when it is read, shows TabPFN v2 plain and with 20% NaN in its context side by side.

- **Block 4 amended 2026-12-18 10:16 GMT-3, on the user's word, before any Block 4 cell ran** ("o `gorgona8` já está
  sem rota há 6 dias — não vamos esperar. Dispare o Bloco 4 agora usando os CSVs já presentes no `medusa1` ... Rode
  no Bloco 4: `v2`, `v1`, **`B2`** ... além de `TabPFN v2` puro e `TabPFN v2` com 20% NaN no contexto (`PM`) nas
  variantes `natural`"):
  - **Tables:** medusa1's copies, every file matching `datasets/external_tables.sha256` (checked 2026-12-18):
    `mimic-sofa_natural`, `mimic-cardio_natural`, `mimic-wide_natural` and the tmatch variants
    `mimic-sofa-donor_tmatch_20nan`, `mimic-cardio-donor_tmatch_20nan`, `mimic-wide-donor_tmatch_20nan`; seeds
    7001–7003.
  - **Limitation, declared before the run:** these tables were built by `datasets/build_mimic.py`, which clips each
    variable's observed values to its 0.5th and 99.5th percentiles (`CLIP_PERCENTILES`) over the whole cohort, before
    any fold exists; the rebuild with fixed physiological bounds planned above did not happen (gorgona8 unreachable).
    Scaling, PLE bins and category vocabularies are still fitted per training fold (`FOLD_PREPROCESSING fold`).
  - **Arms:** v2, v1 and B2 (`configs/v2.json` with `EPOCHS_PRE` 0, `EPOCHS_DECODE` 750, as in Block 2's ablation;
    experiment `e236-b4-b2`), 18 runs each; TabPFN v2 plain on the six variants and with 20% NaN in its context
    (`tabpfn_cell.py <variant> <seed> 0.2`) on the three natural ones, side by side in the read. Descriptive, as
    before: per-variant tallies and medians, no call.
  - Cells wait in the queue behind other users' jobs under the daemon's 8 GB rule; the offline TabPFN lane waits the
    same way.

- **Timing pass amended 2026-12-19 00:57 GMT-3, on the user's go, before any timing number was read:** the pass started
  at 00:34 GMT-3 on card 0 with both cards free, one process at a time as fixed. From 00:57, E237's 168 cells
  (ticket 119) run beside it on card 1 only: card 0's queue daemon was stopped, so no queue cell enters card 0, which
  stays exclusive to the timing pass (`exclusive=true` per item still means no other process on card 0); the daemon
  comes back when the timing lane ends (`/scratch/diogoneiss/explore/e236-offline/card0_after_timing.sh`). The timing
  items from the second one on therefore share the host (CPU, memory, PCIe) with up to four E237 cells on the other
  card; the first item (B2, `pendigits_60nan`) ran with the host otherwise idle. Read as before; this condition is
  stated beside the numbers.

## Checks (no score)

- `configs/v2.json` parses to the `b2-pretrain` configuration of exploration (row mask 0.15–0.75, PLE 16 bins, GELU,
  300/450); `configs/v1.json` to `v2-ref`'s.
- TabPFN's fold reconstruction under fold preprocessing reproduced a run's mean/mode RMSE on five of five folds
  (kc2_20nan seed 11, exploration).

## Machines and schedule

medusa1 (leader; MLflow store written here), both cards, other users' jobs shared under the daemon's 8 GB rule.
Block 1 queued 2026-12-17, v2 cells first then v1 (so v1 hits the baseline cache), largest tables first. Rough
estimate: 288 runs ≈ 12–16 h. Blocks 2–3 follow in the same queue; Block 4 waits as above.

## Outcome

- **Block 1, read once 2026-12-18 07:25 GMT-3** (`scripts/explore/e236_read.py 1` at `139f604`; full report
  [e236-block1.md](../../reports/e236-block1.md)). Coverage complete: 144 / 144 runs per arm, no FAILED, TabPFN v2
  144 / 144 and ReMasker 96 / 96 CSVs, TabPFN's mean/mode equal to every run's own.
  - **Primary call, v2 against v1: mixed.** `impute_score` median per-table gap −0.3%, Wilcoxon p = 0.569 over the 12
    tables (v2 ahead on 8, behind on `texture` +3.1%, `mfeat-zernike` +2.2%, `wdbc` +1.3%, `climate` +0.6%); gates
    pass (MAE p = 0.77, `dist_score` p = 0.622, v2 ahead on both); variants better 9 / none 34 / worse 5 of 48 (over
    the ≤ 3 that "supported" allows). Summed fold `total_seconds` 28.9 h for v2 against 14.3 h for v1 (shared cards,
    indicative).
  - **Opponents (Holm over five):** v2 ahead of the bar (−5.3%, Holm p = 0.012; 30 / 13 / 5), missForest (−6.8%,
    0.031; 28 / 16 / 4) and ReMasker (8 tables, −12.0%, 0.031; 28 / 3 / 1); no call against `strong_live` (−0.8%,
    0.233; 15 / 22 / 11) and TabPFN v2 (+2.1%, 0.054; 3 / 22 / 23). v1, without calls: −3.7% / −4.9% / −0.8% /
    +3.4% / −11.4% against the same five, 3 / 16 / 29 against TabPFN v2. TabPFN v2's MAE is lower than v2's (+6.7% for
    v2, unadjusted p = 0.002, panel only).
  - **Descriptive:** at 80nan v2 against v1 is better 6 / none 6 / worse 0 (median −1.7%); at 20–60nan 1 better and
    1–2 worse per rate.
  - **The user's word (2026-12-18, before Blocks 2–3 were read):** with Block 1 mixed, the full v2 bundle (PLE + row
    masking) is not promoted as the default; no ADR until Blocks 2–4 are read. The questions put to Block 2's ablation
    (v1, v1 + row, B2, v2), its large tables (`pendigits`, `letter`) and Block 3: whether the 80nan gain comes from
    `MASK_RULE row` alone, and whether PLE accounts for the 2× cost and the losses on `texture` and `mfeat-zernike`.
- **Blocks 2 and 3, read once 2026-12-18 09:20 GMT-3** (`e236_read.py 2` and `3` at `436b7b4`; reports
  [e236-block2.md](../../reports/e236-block2.md), [e236-block3.md](../../reports/e236-block3.md)). Coverage complete
  (v2, v1, v1 + row, B2 48 / 48 each in Block 2; v2, v1 24 / 24 in Block 3; TabPFN v2 72 / 72), no FAILED, TabPFN's
  mean/mode equal to every run's own.
  - **Block 2, on tallies over 16 variants:** v2 against v1 **mixed** (5 / 10 / 1; at 80nan 3 / 1 / 0); against the
    bar **supported** (15 / 1 / 0); against missForest and `strong_live` **mixed** (6 / 9 / 1 each); against TabPFN v2
    **mixed** (5 / 6 / 5, median −0.3%). Ablation, each row against the one before: v1 + row against v1 −0.7%,
    5 / 7 / 4; B2 against v1 + row −0.2%, 5 / 11 / 0; v2 against B2 +0.4%, 0 / 11 / 5. Summed hours (shared cards):
    v1 10.3, v1 + row 11.2, B2 9.4, v2 11.9.
  - **Block 3, on tallies over 8 variants pooled:** v2 against v1 **refuted** (1 / 5 / 2; MAR 0 / 2 / 2, MNAR
    1 / 3 / 0); against the bar, missForest and `strong_live` **supported** (6 / 2 / 0, 4 / 4 / 0, 4 / 4 / 0);
    against TabPFN v2 **mixed** (2 / 4 / 2; MAR 0 / 2 / 2, MNAR 2 / 2 / 0).
- **Block 4 (MIMIC-IV, descriptive), read once 2026-12-18 21:19 GMT-3** (`e236_read.py 4`, reader as committed in
  `eca4973`; report [e236-block4.md](../../reports/e236-block4.md)). Coverage complete: v2, v1 and B2 18 / 18 runs
  each, no FAILED; TabPFN v2 18 / 18 and TabPFN v2 PM 9 / 9 CSVs, mean/mode equal to every run's own. Limitations as
  declared: the cohort-level 0.5/99.5 percentile clip, and TabPFN's 10,000-row context cap binding on `mimic-wide`.
  - **Arms among themselves:** v2 against v1 +0.1% (0 / 6 / 0), B2 against v2 +0.2% (0 / 6 / 0), B2 against v1 +0.4%
    (0 / 5 / 1, worse on `mimic-wide-donor_tmatch_20nan` by 0.3%). Summed fold hours (shared cards): v2 32.1, v1
    18.6, B2 12.2.
  - **v2 against the opponents** (`impute_score` median gap, better / none / worse of 6): bar −3.0% (3 / 3 / 0),
    missForest −5.1% (6 / 0 / 0), `strong_live` −2.3% (3 / 3 / 0), TabPFN v2 plain −5.2% (4 / 1 / 1, worse on
    `mimic-sofa-donor_tmatch_20nan` +2.9%), TabPFN v2 PM, natural only, −1.0% (1 / 2 / 0; MAE +5.3%, worse on 2 of 3).
    B2 alike: −2.6%, −4.9%, −1.9%, −4.9% (4 / 2 / 0), PM −0.7% (1 / 2 / 0). Side by side on the natural variants,
    PM is ahead of plain TabPFN on all three (`impute_score` 0.892 / 0.816 / 0.690 against 0.896 / 0.849 / 0.764 on
    sofa / cardio / wide); v2's −12.8% against plain TabPFN on `mimic-wide_natural` comes with the context cap.
- **Timing pass, read 2026-12-19** (`scripts/explore/e236_timing.py`; report [e236-timing.md](../../reports/e236-timing.md)):
  20 / 20 items, 5 folds each, `exclusive=true` on every item (card 0 alone; E237 on card 1 from 00:57 GMT-3, per the
  amendment). Median fold, descriptive:
  - **Training:** the three TRIDENT arms cost the same within 17%: B2 / v1 0.93–1.01×, v2 / v1 0.87–0.92×, B2 / v2
    1.03–1.17× (v2's 300 pre-training plus 450 decode epochs run slightly faster than B2's 750 decode epochs). The 2×
    summed fold hours of v2 against v1 in Block 1 came from shared cards, not from the arm. ReMasker trains 4.0–7.0×
    longer than B2 (61.6 s to 1,347 s per fold).
  - **Inference:** B2's forward passes take 3.6–7.1 ms per test fold, 25–152 ms for the wider window; TabPFN v2's
    predict 1.5–10.9 s, 419–1,532× B2's forward passes (55–77× its window); ReMasker's 1.2–3.1× B2's forward passes
    (0.11–0.25× its window). Imputing one table from scratch (training plus imputing), TabPFN v2 takes 0.08–0.59× B2's
    time.

- **Closed 2026-12-19.** v2 is not promoted. On the user's decision of 2026-12-19, B2 under the protocol is the
  imputation reference configuration, as a named configuration
  ([ADR 0039](../../adr/0039-the-imputation-protocol-and-b2-as-its-reference-configuration.md)); no code default moves.

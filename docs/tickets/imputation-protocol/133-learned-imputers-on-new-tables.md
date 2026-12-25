# 133: B2 against four learned imputers on X37's eight tables (E266)

- **Status:** done on 2026-12-25 GMT-3: **B2 ahead of MaCoDE, HyperImpute and GAIN on the new tables; ReMasker mixed under MCAR.** Pre-registered 2026-12-24 GMT-3, before any item ran.
- **Question:** does B2's standing against MaCoDE, HyperImpute, GAIN and ReMasker, measured on tables B2 had already met, hold on the eight that no run had read ([131](131-x37-new-tables.md))?
- **Asked for by** the user on 2026-12-24 ("repetir a execução dos baselines nas tabelas ineditas?", then the go). It opens a second family of comparisons and changes no verdict of E262.
- *Pinned* marks the agent's choices.

## What is already known (disclosure)

- **B2's scores on these tables were read before this registration** (E262, 14:12 GMT-3 of the same day), and so were `bar`'s, missForest's, `strong_live`'s and TabPFN v2's. No score of the four methods here exists.
  B2 is not rerun, and nothing about it can change.
- **Expected from the earlier tables:** ahead of MaCoDE (E238: 39/9/0 on Block 1), of GAIN (E253: 44/4/0) and of ReMasker (E238: 16/0/0 on Block 2); no call on HyperImpute (E242: p 0.052, 21/20/7), which was ahead on
  `dist_score` and `sw_score` by count.
- **A timing test ran first:** MaCoDE for at most 25 epochs a fit on six of the tables and ReMasker for at most 6 on the four numerical ones, fold 1 of `40nan`, seed 1. It printed seconds, memory and whether the fills were finite; no score was computed.
- **HyperImpute and GAIN were tried too** (17:12 GMT-3), fold 1 of `taiwan-bankruptcy_60nan` and `online-shoppers_60nan`, seed 1, in a directory apart: all four ended ok, in 23 to 227 s. No score was computed.

## Arms

| method | items | where | settings |
|---|---|---|---|
| MaCoDE | 44 variants × 3 = 132 | cluster | E238's and E263's: the paper's, `MACODE_FOLD_PREPROCESSING=fold` |
| ReMasker | 24 × 3 = 72, the four numerical tables | cluster | E263's: `REMASKER_REMASK=paper`, fold preprocessing; it has no categorical path |
| HyperImpute | 132 | medusa1, CPU | E242's worker: 0.1.17 at its defaults, **transductive** (sees the test rows), with the disclosed XGBoost repair, counted per fold; 3,600 s a fold |
| GAIN | 132 | medusa1, CPU | E253's worker, inductive |

- Variants, seeds (7001 to 7003), folds and data files are E262's. Every method's fills are exported, and the CSVs carry `dist_score` and `sw_score` per fold.
- **Code:** `34ecef3` (`feat/tabpfn-v35`: `92410cc` plus the per-fold distributional scores and an unused TabPFN version switch), the same on both machines. MLflow is not used.

## Rules (*pinned*)

Unit, intervals and tests are E262's: Nadeau–Bengio 95% at 1/4 per variant, a table's variants averaged, two-sided Wilcoxon over tables. `impute_score` carries the calls.

- **MCAR (32 variants, 8 tables): MaCoDE, HyperImpute and GAIN, Holm over the three.** Ahead, behind or no call at 0.05. With eight tables the smallest p is 0.0078.
- **ReMasker, MCAR (16 variants, 4 tables): E236's tally rule,** since four tables cannot reach p < 0.05. Supported: better on at least half and worse on at most one; refuted: worse on more than better; mixed otherwise.
- **MAR (8 variants) and `probit` (4): the tally rule,** per method. ReMasker has 4 and 4. With four variants a call is weak.
- **Beside, no call:** RMSE, MAE, macro-F1, `dist_score` and `sw_score`; by table type and by rate. The last two come from the exported fills and B2's ledgers through `e238_panel.item_unit`.
- **Read once** with `scripts/explore/e266_read.py read`, after every item is done or FAILED; it refuses earlier, and when a mean/mode, a setting or a fold differs from the B2 run's. Its `coverage` reads no score.
- A FAILED item is reported and not rerun without the user's word. HyperImpute and GAIN keep the good folds of a FAILED item.
- **If the user drops an arm before the read,** a dated amendment says so and the family shrinks only if no score of it was opened.

## To run

Lists in `/scratch/diogoneiss/explore/e266-lists/` (`make.py` rewrites them); data manifest `x37-all.sha256` there. CPU queue in `/scratch/diogoneiss/explore/e266-cpu/`.

## Amendment 2026-12-24 17:30 GMT-3, before any score was opened

- **ReMasker is split over two machines.** Lists 5 and 6 (23 items) run on medusa1's cards, two items a card, beside another user's jobs; the cluster keeps the reference item and lists 1 to 4 (49 items). Same code, settings, data and seeds.
- medusa1 writes to `e266-remasker-medusa1/`. Its CSVs and fills are copied into `e266-remasker/remasker/` before the read, only where the cluster has no finished item: the cluster's copy counts whenever both exist.
- Seconds measured on the shared cards are not used as timings.

## Amendment 2026-12-24 20:05 GMT-3, before any score was opened

The merge `9b581c8` moved the panel's Sliced Wasserstein code from `scripts/explore/e238_panel.py`, which this read imports, to `src/training/distribution_metrics.py`.
The two gave equal values (rel 1e-6) on a numerical, a mixed and a MIMIC table before the merge, and `e266_read.py selftest` passes on the merged code. No rule changes.

## Outcome, read once on 2026-12-25 at 00:15 GMT-3

468 of 468 items, none FAILED. Report: `docs/reports/e266-learned-imputers-new-tables.md`. medusa1's 23 ReMasker items were copied beside the cluster's 49 as amended; no item existed on both. One of the 23 lacks its "done" line in `progress.log` (the worker was replaced as it ended); its five folds, five fills and the log's `DONE` are there.

`impute_score`, better / none / worse for B2:

| rival | MCAR, median gap | MCAR | call | MAR 60nan | `probit` 60nan |
|---|---|---|---|---|---|
| MaCoDE | -10.9% | 28 / 4 / 0 | **ahead** (Holm p 0.023) | 7 / 1 / 0, supported | 3 / 1 / 0, supported |
| HyperImpute, transductive | -10.5% | 24 / 8 / 0 | **ahead** (Holm p 0.023) | 5 / 3 / 0, supported | 2 / 2 / 0, supported |
| GAIN | -31.9% | 26 / 6 / 0 | **ahead** (Holm p 0.023) | 7 / 1 / 0, supported | 3 / 1 / 0, supported |
| ReMasker, 4 numerical tables | -9.0% | 9 / 5 / 2 | **mixed** (tally rule) | 3 / 1 / 0, supported | 3 / 1 / 0, supported |

- **ReMasker** is ahead only on `satimage` at 60 and 80nan, by 2 to 4%. One loss more than the rule allows, so no "ahead" is claimed.
- **Not everything favours B2** (no call): under MCAR MaCoDE is ahead by count on `dist_score` (8 / 4 / 20) and `sw_score` (8 / 5 / 19) and on macro-F1 (0 / 6 / 10); HyperImpute likewise (5 / 11 / 16, 6 / 10 / 16, 1 / 7 / 8). `dist_score` and `sw_score` are read with E269's caution.
- **HyperImpute explodes on `taiwan-bankruptcy`** (`impute_score` of 3e6 to 7e7 at 20, 40 and 80nan and under MAR): 33 of its 90 folds there hold fills above 1e4 in absolute value, in columns such as `Current_Ratio` and `Net_Value_Growth_Rate`. The cause was not traced; the likely one is those columns' rare raw values near 1e9.
  The call does not rest on it: B2's mean gap is negative on all eight tables, so without this table seven of seven agree (p 0.0156, and 0.047 after Holm over three).
- **Expected and seen:** ahead of MaCoDE and GAIN, yes. HyperImpute, which had no call on Block 1 (E242), is behind here. ReMasker was expected behind B2 and is mixed.

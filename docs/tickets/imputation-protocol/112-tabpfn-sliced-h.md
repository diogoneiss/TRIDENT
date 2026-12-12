# Do H's and TabPFN v2's fills hold on a distributional score that sees the rows (E182's sliced Wasserstein)? (E226; pre-registered 2026-12-12 00:38 GMT-3)

This ticket was written and committed before the read. Nothing is trained or refitted: CPU only, on gorgona8, from
files already on its disk. The checks below ran before the commit and print no score (Notes).

- **Why:** E182 ([71](71-sliced-wasserstein.md)) scored TRIDENT's fill and its baselines on `sw_score`, the sliced
  Wasserstein distance between the filled rows and the true rows relative to the mean/mode fill's, on the 26 MCAR
  variants at seeds 101/202/303. It read K calibrated (Kc), an oracle readout, and came out mixed. H, the loss
  checkpoint with no calibration (ADR 0024 as amended on 2026-12-09), is the deployable readout; step 0b of the plan
  [2026-12-09-h-replication](../../plans/2026-12-09-h-replication.md) left H's level on this score unread (its draft,
  `sliced_h_report.py`, untracked). No study has scored TabPFN v2 on `sw_score` or `dist_score` (ticket 71:
  "TabPFN is not in the study"; ticket 72 did not run it; ticket 110: E213 printed neither).
- **The user's request (2026-12-11, about 23:04 GMT-3, sent while E225 was being designed), verbatim: "seria legal tambem ter algo prs rodar as outras
  metricas como sliced wasserstein no tab pfn".** **The user's decision (2026-12-12, about 00:20 GMT-3), label
  verbatim: "E174 com H e 0b (Recomendado)".** The option read: "Um estudo: TabPFN − H e H − melhor baseline forte do
  E182 em sw_score, nas 26 variantes do E174. Absorve a leitura sliced do 0b (o rascunho sliced_h_report.py deixa de
  existir à parte). Só CPU, gorgona8, umas 1 a 2 h." The question said E174 kept TabPFN's filled cells paired cell by
  cell with E174's H and with E182's strong baselines on the same folds.
- **What of step 0b's sliced draft this covers, and what it does not (disclosure):** the option overstated it. The
  draft has two parts: E186's downstream cell (a forest and logistic regression on H's fill) and H's `sw_score`
  level. This study reads only the second, H against E182's strong tier on `sw_score`. The downstream part is not read
  here and stays the user's, with the draft left untracked and unchanged.
- **Task:** T86 (state the imputation results on H), and the user's request above.
- **Code:** `scripts/experiments/tabpfn_sliced_report.py` (new): `--checks`, `--selftest` and the read. It scores by
  E182's `sliced_run.run` unchanged (group `reference`), with `_run_dir` pointed at E174's H run and, for TabPFN,
  `_ledger` returning that run's ledger with `imputed` replaced by TabPFN's fill from E174's cell file, matched by
  (row, column). No file under `src/`, `train.py`, `datasets/`, `pyproject.toml` or `uv.lock` changes, and no
  existing script changes: `sliced_run.py`, `report_common.py` and `decode_metric_report.py` are in E224's frozen list
  (ticket 111) and are imported only. mypy strict passes; `--selftest` passes (Notes).

## What is already seen (no score was read for this ticket)

- E182's read at Kc (ticket 71): TRIDENT − the best strong baseline on `sw_score`, better 9, no difference 6, worse 11
  of 26 (mixed); its baselines' files are the ones read here.
- **E223's read (ticket 110, 2026-12-11 22:38 to 22:58 GMT-3)** printed, as a secondary line, its `CTRL` arm (the
  default at H, retrained fresh on medusa1 on these 26 variants and seeds) against E182's best strong baseline on
  `sw_score`: better 11, no difference 8, worse 7 of 26, and on `impute_score` 16/6/4. Those are other trainings of
  the same configuration on another machine, not E174's runs, but they are the closest thing to Primary 1 already
  seen, and the expectation below was written knowing them.
- E174's read (ticket 67) and E213's (ticket 100): TabPFN against H on `impute_score` at these seeds (E174's hybrid
  rule; TabPFN ahead of H on many variants). TabPFN's `impute_score` is printed again here as a secondary line.
- **E209 (ticket 96)** read TabPFN's categorical fills from these same cell files on `kr-vs-kp` and `credit-g` at 20 to
  80nan (8 of the 26 variants, these seeds): TabPFN's share of cells filled with the training mode beside the truth's
  (on `kr-vs-kp_80nan` 0.96 against 0.81) and the decoder's error minus TabPFN's by class stratum. That bears on
  TabPFN's categorical marginal, which `dist_score` and `sw_score` see.
- **The shuffled control** does not depend on the fill, so its level on these cells is E182's (ticket 71: the score
  sees the rows on every variant). The "inconclusive" branch of both primaries is therefore all but ruled out in
  advance.
- Nothing of TabPFN's or H's `sw_score` or `dist_score` on these runs has been read.

## What this study is and is not (disclosures)

- **Machines.** E174's H runs and its TabPFN fits are gorgona8's (2026-11-10 to 12). E182's refits are split by table
  (their `machine` column, read by `--checks`): `vehicle`, `kr-vs-kp` and `pendigits` on gorgona8; `kc2`, `biodeg`,
  `credit-g`, `spambase`, `letter` and `electricity` on medusa1. So on six of the nine tables Primary 1 sets
  gorgona8's H against medusa1's CPU refits. ADR 0035 keeps a pair of trainings on one machine; these refits are
  deterministic CPU fits of the strong tier (missForest, condexp, softimpute, ice), and E182's only recorded machine
  difference is hgb's last digits (`sliced_run.py`), which is in the bar, not the strong tier. E182's own primary and
  E223's secondary line paired across machines the same way. Primary 2 (H against TabPFN) is gorgona8's on both sides.
- **TabPFN's context.** E174's TabPFN v2 fits use at most 10,000 training rows (`tabpfn_baseline.CONTEXT_ROWS`), so on
  the tables whose training fold is larger it is fitted on a subset; H trains on the whole fold. That is TabPFN as
  this project deploys it (E174, E82), not a matched-rows contrast.
- **Same cells, same rows.** Both fills cover exactly the test fold's gaps (the ledger's induced cells; asserted), and
  E182's code rebuilds the same rows and directions for both (asserted through the methods that do not depend on the
  fill). Neither TabPFN nor H was refitted for this study.
- **Threads.** The script sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to 4 before numpy loads
  (unless already set) and the read refuses any other value, while E224 trains on gorgona8. E182's fitter threads
  (`IMPUTER_THREADS`) do not apply: no imputer is fitted.

## Hypothesis and expectation (the lead's guess, written before the read)

- **Primary 1 (step 0b's sliced level):** at H, TRIDENT is not worse than the best strong baseline on `sw_score`
  (E182's hypothesis at the deployable readout). Expectation (percent): mixed about 60, supported about 30, refuted
  about 10 (E223's fresh H was worse on 7 of 26, just over a quarter).
- **Primary 2:** H is not worse than TabPFN v2 on `sw_score`. Expectation: refuted about 50, mixed about 35, supported
  about 15 (TabPFN leads H on `impute_score` on most of these variants; `sw_score` sees the rows, where a
  conditional model can lead or trail).

## Design and rule (fixed before the read)

- **Units:** E174's 26 MCAR variants (`hybrid_fresh_seeds.MCAR`, `sliced_run.VARIANTS`) × seeds 101/202/303: 78
  units, five test folds each, the induced cells (the test fold's gaps).
- **Fills:** H, E174's fold ledgers (`/scratch/diogoneiss/trident-2026-11-10-hybrid-thesis-seeds/results`, loss
  checkpoint, no calibration). TabPFN v2, E174's cell files (`cells/<variant>_s<seed>/test_fold_<k>.csv`, column
  `tabpfn`), fitted on each fold's training rows on gorgona8 on 2026-11-10 to 12 for E174, the ledger asserted to be H
  then. E182's refitted baselines (`/scratch/diogoneiss/trident-2026-11-18-sliced/csv`, groups `linear`, `adr0007`,
  `lgbm`, `missforest`), as they are.
- **Scores:** E182's: `sw_score` (2,048 directions seeded by seed and fold, rows with a scored cell, numbers in the
  scaled space, categories one-hot over √2, relative to the mean/mode fill), `dist_score` and `impute_score`. The
  shuffled control from H's scoring; a variant is read only where it reaches 0.10 (E182's `CONTROL`). A strong refit
  outside E182's gate is not read on that variant, as E182 did.
- **Gates of the read (it stops if one fails):** H's scored `impute_score` reproduces its run's logged headline within
  1e-9 per fold; the methods that do not depend on the fill (mean/mode, class fill, shuffled, truth) come out
  identical in H's and TabPFN's scorings (same cells, rows and directions); every E182 refit holds the same number of rows
  per fold as H's scoring (the cells are the same by construction: each ledger covers the fold's gaps, asserted by
  E182's code, and the folds are fixed by the seed).
- **Rule (E182's, ticket 71, unchanged):** per variant, fold-pair rule with seed agreement
  (`report_common.verdict`), margin 0.01 of the opponent's mean. Over the variants the control passes: **supported**
  if H is worse on a quarter or fewer, **refuted** if worse on half or more, **mixed** otherwise; **inconclusive** if
  the control passes on fewer than 13.
  - **Primary 1:** H − the best strong baseline (missForest, condexp, softimpute, ice; the best by mean on that score)
    on `sw_score`.
  - **Primary 2:** H − TabPFN v2 on `sw_score`.
  - Two calls, never merged.
- **Secondary, no rule:** each contrast on `dist_score` and `impute_score`; TabPFN − the best strong baseline on all
  three scores; per-variant levels.
- **Beside, no test:** E182's published call at Kc.
- **The reprint without `biodeg`** (ADR 0026: a confirmation table), always printed after the first calls, labelled;
  the first calls stand.
- **What each call means, written now:**
  - Primary 1 **supported:** at H, TRIDENT's fill is not behind the strong tier on the rows' joint distribution on
    three quarters or more of the variants; **mixed:** as E182 at Kc; **refuted:** behind on half or more.
  - Primary 2 the same against TabPFN. A refuted call says TabPFN's fill is closer to the true rows' distribution
    than H's on half or more of the variants; it says nothing on the hybrid (ADR 0031), which is not scored here.
  - Whatever the calls: MCAR, development tables plus `biodeg`, seeds 101/202/303, gorgona8's files; no default
    change, no ADR. The thesis sentences are the user's.
- **Read once,** on gorgona8: `uv run --python 3.11 python -B scripts/experiments/tabpfn_sliced_report.py` with no
  argument (the script sets the three BLAS thread counts to 4 before numpy loads, and the read asserts them), stdout and stderr apart. It runs the checks, scores each unit's two fills (156 files under
  `/scratch2/diogoneiss/trident-2026-12-12-tabpfn-sliced-h/csv/`) and prints the read. A run that fails before the
  read's header prints no score and may be rerun after a dated note; the scoring files it wrote are kept (they are
  deterministic and cached).

## Checks (no score)

`tabpfn_sliced_report.py --checks` exits 0 only when, for every unit: one finished H run in E174's state with `loss`
and `none` in `hyperparameters.json`; one source parent in the store under E174's tag with the loss checkpoint, its
fold table's artifact byte-equal to the disk's; in every fold, TabPFN's cell file holds exactly the ledger's induced
cells, the truths equal, its `model` column equal to the ledger's fill (H) and no TabPFN null; every TabPFN categorical
fill a category the table shows or a hidden cell holds (E182's encoder refuses any other); E182's four refitted groups
present with five folds, their `machine` column listed by table. `--selftest` covers E182's rule at its boundaries (and E182's own counts giving
mixed), the two calls on fabricated variants, the reprint's count, and the TabPFN ledger swap (matched by row and
column, refusing a missing cell). It does not cover E182's scorer, which is E182's code unchanged.

## Machines and schedule

gorgona8 only, CPU, one process. E224 holds gorgona8's card until about 01:20 GMT-3 and runs its CPU cells until
about 02:30; this read overlaps its GPU part and possibly its CPU part, which slows either but changes no number (E182's
scorer is deterministic). About 20 to 40 min (E223's read scored 156 ledgers of these variants in 20 min).

## Notes

- **2026-12-12 00:38 GMT-3, before the commit (no score; nothing read).**
  - **Scoring smoke, off-record:** one unit (`kr-vs-kp_20nan`, seed 101) scored through `score()` for both fills into
    a scratch directory, at 4 threads. Exit 0; read only the files' row count (25 each), method names and column names.
    The two files were deleted unread. It exposed nothing; an earlier draft would have recursed in `score("TabPFN")`
    (the patched `_ledger` calling itself), fixed by binding E182's `_ledger` once, and the selftest now runs the patch.
  - **Review:** a workflow of two reviewers (the read path; the ticket against the code) and one verifier a finding:
    8 findings, 7 confirmed and fixed (the threads now set by the script and asserted by the read; TabPFN's fit dates
    11-10 to 12; the refit gate stated as a row count; the Checks paragraph completed; the quotation credited to ticket
    71 only; E209 and E182's control added to what is seen), 1 refuted (no TabPFN reproduction gate: E174 logged no
    per-fold TabPFN score to reproduce against; the free-method equality ties TabPFN's scoring to H's).
  - Every command below exit 0, on the final file:

  ```
  $ uv run --python 3.11 python -B scripts/experiments/tabpfn_sliced_report.py --checks
  checks passed: 78 units (E174's 26 MCAR variants, seeds [101, 202, 303]); each one H run on disk and in the store (loss, none), its fold table's artifact byte-equal to the disk's; in every fold TabPFN's cell file on the ledger's induced cells, the truths equal, its `model` column H's fill, no TabPFN null; E182's 4 refitted groups present with five folds (312 files); TabPFN's categorical fills among the table's categories; E182's refits by table and machine: biodeg ['medusa']; vehicle ['gorgona8']; credit-g ['medusa']; electricity ['medusa']; letter ['medusa']; spambase ['medusa']; kr-vs-kp ['gorgona8']; kc2 ['medusa']; pendigits ['gorgona8']
  $ uv run --python 3.11 python -B scripts/experiments/tabpfn_sliced_report.py --selftest
  selftest passed: E182's rule (inconclusive, supported, mixed, refuted; E182's own 11 of 26 gives mixed); on fabricated variants the two calls come out supported (H against the strong tier) and refuted (H against TabPFN), the reprint without biodeg counts 23 variants; TabPFN's ledger takes the cell file's fill by (row, column), keeps the truths and kinds, works under score()'s patch of E182's _ledger, and refuses a cell file that misses a ledger cell
  $ uv run --python 3.11 python -m mypy --config-file pyproject.toml scripts/experiments/tabpfn_sliced_report.py
  Success: no issues found in 1 source file
  $ uv run --python 3.11 pytest tests/unit/test_typing_gate.py tests/unit/test_experimentation_log_index.py -q -p no:cacheprovider
  3 passed
  ```


## Outcome (read once 2026-12-12 00:38 to 00:55 GMT-3; written 2026-12-12 00:58 GMT-3): Primary 1 mixed, Primary 2 supported

Read once from 00:38:22 GMT-3 at 8c59257 on gorgona8, no argument, the three BLAS thread counts at 4 (set by the script,
asserted by the read), stdout and stderr apart. Exit 0 by 00:55:09 (`read.exit`'s mtime), stderr empty, 2,403 lines,
sha256 `00916062d225a85ffa08a58dfbc78d2d94d5f11b2ab457f5eb48524d56175677`. Lines 1 to 576 are the data loader's messages (from the checks' category check), line 577 is the
checks' line, byte-equal to the pre-commit run's (Notes); lines 578 to 1,885 are E182's scorer output, 156 `DONE`
lines (both fills of 78 units, none cached: no `SKIP`) and loader messages, no other line. Lines 1,886 to 2,403 are
copied unedited below (sha256 of that block `2804561e19844a47f0649e0b818c5ce9474551dcfd11647772f3f0e3cfb90459`). The read's gates held: H's scored `impute_score` reproduced
every fold's logged headline within 1e-9, the fill-independent methods came out identical in both scorings, and every
refit held H's row counts.

**Two calls, never merged (rows parsed from the printout by script):**

| Contrast | Set | Variants the control passes | Tally | Worse on | Call |
|---|---|---|---|---|---|
| Primary 1: H − best strong | all 26 | 26 | better 12 / no difference 5 / worse 9 | ['biodeg_80nan', 'vehicle_80nan', 'credit-g_40nan', 'spambase_20nan', 'electricity_80nan', 'credit-g_60nan', 'credit-g_80nan', 'pendigits_80nan', 'credit-g_20nan'] | **mixed** |
| Primary 2: H − TabPFN v2 | all 26 | 26 | better 14 / no difference 7 / worse 5 | ['electricity_80nan', 'kc2_40nan', 'vehicle_40nan', 'vehicle_20nan', 'kc2_20nan'] | **supported** |
| Primary 1: H − best strong | without biodeg | 23 | better 10 / no difference 5 / worse 8 | ['vehicle_80nan', 'credit-g_40nan', 'spambase_20nan', 'electricity_80nan', 'credit-g_60nan', 'credit-g_80nan', 'pendigits_80nan', 'credit-g_20nan'] | **mixed** |
| Primary 2: H − TabPFN v2 | without biodeg | 23 | better 13 / no difference 5 / worse 5 | ['electricity_80nan', 'kc2_40nan', 'vehicle_40nan', 'vehicle_20nan', 'kc2_20nan'] | **supported** |

E182's rule (ticket 71): supported if H is worse on a quarter or fewer of the variants the control passes (on 26: 6 or
fewer), refuted if on half or more (13 or more), mixed otherwise. The control passes on all 26.

- **Primary 1, step 0b's sliced level: mixed.** At H, TRIDENT is worse than the best strong baseline on `sw_score` on 9
  of 26 (`biodeg_80nan`, `vehicle_80nan`, `credit-g_20nan`, `credit-g_40nan`, `credit-g_60nan`, `credit-g_80nan`,
  `spambase_20nan`, `electricity_80nan`, `pendigits_80nan`), better on 12. Without `biodeg` mixed too (8 of 23). As
  written: "as E182 at Kc". Beside, from three different sets of trainings and never compared: E182 at Kc 9 / 6 / 11
  (better / no difference / worse); E223's fresh `CTRL` at H on medusa1 11 / 8 / 7; here 12 / 5 / 9.
- **Primary 2: supported.** H is not worse than TabPFN v2 on `sw_score` on three quarters or more of the 26: worse on
  5 (`kc2_20nan`, `kc2_40nan`, `vehicle_20nan`, `vehicle_40nan`, `electricity_80nan`), with better on 14 and no
  difference on 7 beside it; two more worse would have made it mixed. Without `biodeg` supported too (5 of 23). As
  written, the call says nothing on the hybrid (ADR 0031), which is not scored here. Beside, as printed: H − TabPFN is
  12 / 8 / 6 on `dist_score` and 8 / 7 / 11 on `impute_score`, where TabPFN is ahead.
- **TabPFN v2 against the strong tier, secondary, no rule (as printed, all 26):** on `sw_score` better 10 / no
  difference 6 / worse 10; on `dist_score` 10 / 2 / 14; on `impute_score` better 16 / no difference 7 / equivalent 1 /
  worse 2. (Correction, 00:59 GMT-3: added; the Outcome first left these lines to the printout.)
- **The expectation:** Primary 1 came out as guessed (mixed, about 60%; written after seeing E223's line); Primary 2 at
  the outcome guessed least likely (supported, about 15%).
- **A check after the read, on printed numbers only:** E174's printout (ticket 67) gives per variant H's and TabPFN's
  mean `impute_score` on these runs. Their difference equals this read's "H − TabPFN on `impute_score`" on all 26
  variants to the fourth decimal (largest gap 0.0001, the rounding of four-decimal prints), so TabPFN's fill was read
  from the right cells.
- **Disclosures carried:**
  - TabPFN's context is at most 10,000 training rows; the training folds are larger on `letter_20nan` (14,000) and the
    three `electricity` variants (about 31,700). Of Primary 2's 14 "better" calls, 3 fall on those variants
    (`letter_20nan`, `electricity_20nan`, `electricity_40nan`), and 1 of the 5 "worse" (`electricity_80nan`). No cause is
    read here.
  - E182's strong refits of `kc2`, `biodeg`, `credit-g`, `spambase`, `letter` and `electricity` are medusa1's, against
    gorgona8's H (Primary 1) and gorgona8's TabPFN (the secondary TabPFN − strong lines) on those six tables. Primary 2
    is gorgona8's on both sides.
  - `ice` is outside E182's gate on the four `kr-vs-kp` variants (as printed), so the best strong baseline there is read
    among the other three.
- **Scope:** MCAR, E174's 26 variants, seeds 101/202/303, gorgona8's files; no default change, no ADR. The thesis
  sentences are the user's. Step 0b's downstream part (E186's cell at H) is not read here and stays the user's.

<details><summary>Printout lines 1,886 to 2,403 (unedited)</summary>

```

# E226 read: sw_score of H (E174's ledgers) and of TabPFN v2 (E174's cell files), E182's code, 26 MCAR variants, seeds 101/202/303
- `biodeg_80nan` (seen): H sw_score 0.7295, TabPFN 0.7615, control 0.4181
  - H − strong (softimpute) on sw_score +0.1642 [+0.0536, +0.2748] worse
  - H − TabPFN on sw_score -0.0320 [-0.1406, +0.0766] none
  - TabPFN − strong (softimpute) on sw_score +0.1962 [+0.1828, +0.2096] worse
  - H − strong (missforest) on dist_score +0.1955 [+0.0717, +0.3193] worse
  - H − TabPFN on dist_score +0.0891 [-0.0373, +0.2155] none
  - TabPFN − strong (missforest) on dist_score +0.1064 [+0.0911, +0.1217] worse
  - H − strong (missforest) on impute_score +0.0631 [+0.0494, +0.0769] worse
  - H − TabPFN on impute_score +0.0698 [+0.0543, +0.0853] worse
  - TabPFN − strong (missforest) on impute_score -0.0066 [-0.0139, +0.0006] none
- `vehicle_80nan` (seen): H sw_score 0.5180, TabPFN 0.5162, control 0.5651
  - H − strong (missforest) on sw_score +0.0559 [+0.0221, +0.0898] worse
  - H − TabPFN on sw_score +0.0018 [-0.0275, +0.0310] none
  - TabPFN − strong (missforest) on sw_score +0.0542 [+0.0391, +0.0693] worse
  - H − strong (missforest) on dist_score +0.0680 [+0.0331, +0.1028] worse
  - H − TabPFN on dist_score +0.0003 [-0.0271, +0.0277] none
  - TabPFN − strong (missforest) on dist_score +0.0677 [+0.0538, +0.0816] worse
  - H − strong (missforest) on impute_score +0.0449 [+0.0295, +0.0603] worse
  - H − TabPFN on impute_score +0.0607 [+0.0514, +0.0700] worse
  - TabPFN − strong (missforest) on impute_score -0.0157 [-0.0273, -0.0042] better
- `credit-g_40nan` (seen): H sw_score 0.6711, TabPFN 0.7787, control 0.3916
  - H − strong (ice) on sw_score +0.1847 [+0.1408, +0.2285] worse
  - H − TabPFN on sw_score -0.1076 [-0.1526, -0.0626] better
  - TabPFN − strong (ice) on sw_score +0.2923 [+0.2773, +0.3073] worse
  - H − strong (ice) on dist_score +0.2137 [+0.1562, +0.2712] worse
  - H − TabPFN on dist_score -0.1286 [-0.1818, -0.0754] better
  - TabPFN − strong (ice) on dist_score +0.3423 [+0.3270, +0.3577] worse
  - H − strong (missforest) on impute_score -0.0046 [-0.0175, +0.0083] none
  - H − TabPFN on impute_score +0.0227 [+0.0134, +0.0321] worse
  - TabPFN − strong (missforest) on impute_score -0.0274 [-0.0377, -0.0170] better
- `electricity_20nan` (seen): H sw_score 0.2766, TabPFN 0.2983, control 0.5034
  - H − strong (missforest) on sw_score -0.0242 [-0.0338, -0.0147] better
  - H − TabPFN on sw_score -0.0217 [-0.0311, -0.0123] better
  - TabPFN − strong (missforest) on sw_score -0.0025 [-0.0067, +0.0017] none
  - H − strong (missforest) on dist_score +0.0104 [+0.0043, +0.0166] worse
  - H − TabPFN on dist_score -0.0082 [-0.0149, -0.0016] better
  - TabPFN − strong (missforest) on dist_score +0.0187 [+0.0152, +0.0221] worse
  - H − strong (missforest) on impute_score -0.0038 [-0.0131, +0.0055] none
  - H − TabPFN on impute_score -0.0145 [-0.0257, -0.0033] better
  - TabPFN − strong (missforest) on impute_score +0.0107 [-0.0022, +0.0236] none
- `letter_20nan` (seen): H sw_score 0.1394, TabPFN 0.2527, control 0.5932
  - H − strong (missforest) on sw_score -0.1575 [-0.1618, -0.1531] better
  - H − TabPFN on sw_score -0.1133 [-0.1176, -0.1089] better
  - TabPFN − strong (missforest) on sw_score -0.0442 [-0.0464, -0.0419] better
  - H − strong (softimpute) on dist_score -0.0453 [-0.0472, -0.0434] better
  - H − TabPFN on dist_score -0.0367 [-0.0387, -0.0346] better
  - TabPFN − strong (softimpute) on dist_score -0.0087 [-0.0116, -0.0057] better
  - H − strong (missforest) on impute_score -0.0416 [-0.0451, -0.0382] better
  - H − TabPFN on impute_score -0.0328 [-0.0362, -0.0294] better
  - TabPFN − strong (missforest) on impute_score -0.0089 [-0.0129, -0.0049] better
- `spambase_20nan` (seen): H sw_score 0.7301, TabPFN 0.9078, control 0.4871
  - H − strong (missforest) on sw_score +0.0163 [+0.0033, +0.0293] worse
  - H − TabPFN on sw_score -0.1777 [-0.1932, -0.1622] better
  - TabPFN − strong (missforest) on sw_score +0.1941 [+0.1848, +0.2033] worse
  - H − strong (missforest) on dist_score +0.0028 [-0.0085, +0.0141] none
  - H − TabPFN on dist_score +0.0724 [+0.0617, +0.0830] worse
  - TabPFN − strong (missforest) on dist_score -0.0695 [-0.0780, -0.0611] better
  - H − strong (missforest) on impute_score -0.0071 [-0.0128, -0.0014] better
  - H − TabPFN on impute_score -0.0861 [-0.1000, -0.0723] better
  - TabPFN − strong (missforest) on impute_score +0.0790 [+0.0662, +0.0918] worse
- `electricity_40nan` (seen): H sw_score 0.3509, TabPFN 0.3760, control 0.4143
  - H − strong (missforest) on sw_score -0.0263 [-0.0374, -0.0153] better
  - H − TabPFN on sw_score -0.0251 [-0.0350, -0.0152] better
  - TabPFN − strong (missforest) on sw_score -0.0012 [-0.0053, +0.0028] none
  - H − strong (missforest) on dist_score +0.0149 [+0.0059, +0.0239] worse
  - H − TabPFN on dist_score -0.0235 [-0.0332, -0.0138] better
  - TabPFN − strong (missforest) on dist_score +0.0384 [+0.0339, +0.0429] worse
  - H − strong (missforest) on impute_score -0.0448 [-0.0645, -0.0250] better
  - H − TabPFN on impute_score -0.0012 [-0.0191, +0.0167] none
  - TabPFN − strong (missforest) on impute_score -0.0436 [-0.0576, -0.0295] better
- `electricity_80nan` (seen): H sw_score 0.6381, TabPFN 0.6236, control 0.2464
  - H − strong (missforest) on sw_score +0.0286 [+0.0034, +0.0538] worse
  - H − TabPFN on sw_score +0.0145 [+0.0030, +0.0260] worse
  - TabPFN − strong (missforest) on sw_score +0.0141 [-0.0121, +0.0404] none
  - H − strong (missforest) on dist_score +0.0575 [+0.0330, +0.0819] worse
  - H − TabPFN on dist_score +0.0064 [-0.0058, +0.0187] none
  - TabPFN − strong (missforest) on dist_score +0.0510 [+0.0287, +0.0733] worse
  - H − strong (condexp) on impute_score -0.0539 [-0.0660, -0.0419] better
  - H − TabPFN on impute_score +0.0144 [+0.0020, +0.0269] worse
  - TabPFN − strong (condexp) on impute_score -0.0684 [-0.0717, -0.0650] better
- `kr-vs-kp_40nan` (seen): H sw_score 0.3390, TabPFN 0.4238, control 0.2786; refits outside E182's gate, not read: ['ice']
  - H − strong (missforest) on sw_score -0.0465 [-0.0659, -0.0272] better
  - H − TabPFN on sw_score -0.0848 [-0.1050, -0.0645] better
  - TabPFN − strong (missforest) on sw_score +0.0382 [+0.0307, +0.0457] worse
  - H − strong (missforest) on dist_score -0.0718 [-0.0912, -0.0524] better
  - H − TabPFN on dist_score -0.0939 [-0.1147, -0.0732] better
  - TabPFN − strong (missforest) on dist_score +0.0221 [+0.0114, +0.0329] worse
  - H − strong (missforest) on impute_score -0.0773 [-0.0864, -0.0681] better
  - H − TabPFN on impute_score +0.0106 [+0.0031, +0.0180] worse
  - TabPFN − strong (missforest) on impute_score -0.0878 [-0.0958, -0.0799] better
- `kr-vs-kp_60nan` (seen): H sw_score 0.4627, TabPFN 0.5497, control 0.2092; refits outside E182's gate, not read: ['ice']
  - H − strong (missforest) on sw_score -0.0987 [-0.1410, -0.0565] better
  - H − TabPFN on sw_score -0.0870 [-0.1265, -0.0475] better
  - TabPFN − strong (missforest) on sw_score -0.0117 [-0.0224, -0.0010] better
  - H − strong (missforest) on dist_score -0.1095 [-0.1499, -0.0691] better
  - H − TabPFN on dist_score -0.0925 [-0.1292, -0.0558] better
  - TabPFN − strong (missforest) on dist_score -0.0171 [-0.0262, -0.0079] better
  - H − strong (missforest) on impute_score -0.0680 [-0.0819, -0.0541] better
  - H − TabPFN on impute_score +0.0437 [+0.0362, +0.0513] worse
  - TabPFN − strong (missforest) on impute_score -0.1117 [-0.1229, -0.1005] better
- `kr-vs-kp_80nan` (seen): H sw_score 0.6144, TabPFN 0.7474, control 0.1559; refits outside E182's gate, not read: ['ice']
  - H − strong (missforest) on sw_score -0.1581 [-0.2451, -0.0711] better
  - H − TabPFN on sw_score -0.1331 [-0.2211, -0.0450] better
  - TabPFN − strong (missforest) on sw_score -0.0250 [-0.0411, -0.0090] better
  - H − strong (missforest) on dist_score -0.1121 [-0.2004, -0.0237] better
  - H − TabPFN on dist_score -0.1168 [-0.2046, -0.0290] better
  - TabPFN − strong (missforest) on dist_score +0.0048 [-0.0104, +0.0200] none
  - H − strong (condexp) on impute_score +0.0104 [-0.0076, +0.0285] none
  - H − TabPFN on impute_score +0.0692 [+0.0520, +0.0865] worse
  - TabPFN − strong (condexp) on impute_score -0.0588 [-0.0629, -0.0547] better
- `credit-g_60nan` (seen): H sw_score 0.6736, TabPFN 0.8279, control 0.2889
  - H − strong (ice) on sw_score +0.2234 [+0.1415, +0.3052] worse
  - H − TabPFN on sw_score -0.1543 [-0.2370, -0.0716] better
  - TabPFN − strong (ice) on sw_score +0.3777 [+0.3629, +0.3925] worse
  - H − strong (ice) on dist_score +0.2497 [+0.1486, +0.3507] worse
  - H − TabPFN on dist_score -0.1650 [-0.2626, -0.0674] better
  - TabPFN − strong (ice) on dist_score +0.4147 [+0.4010, +0.4283] worse
  - H − strong (condexp) on impute_score +0.0121 [-0.0017, +0.0259] none
  - H − TabPFN on impute_score +0.0494 [+0.0370, +0.0618] worse
  - TabPFN − strong (condexp) on impute_score -0.0373 [-0.0441, -0.0305] better
- `credit-g_80nan` (seen): H sw_score 0.8244, TabPFN 0.9065, control 0.2029
  - H − strong (ice) on sw_score +0.2488 [+0.1614, +0.3361] worse
  - H − TabPFN on sw_score -0.0821 [-0.1690, +0.0049] none
  - TabPFN − strong (ice) on sw_score +0.3308 [+0.3165, +0.3452] worse
  - H − strong (ice) on dist_score +0.3046 [+0.2151, +0.3942] worse
  - H − TabPFN on dist_score -0.0732 [-0.1586, +0.0122] none
  - TabPFN − strong (ice) on dist_score +0.3778 [+0.3641, +0.3916] worse
  - H − strong (condexp) on impute_score +0.0348 [+0.0179, +0.0517] worse
  - H − TabPFN on impute_score +0.0365 [+0.0205, +0.0525] worse
  - TabPFN − strong (condexp) on impute_score -0.0017 [-0.0067, +0.0034] equivalent
- `biodeg_40nan` (seen): H sw_score 0.4317, TabPFN 0.5184, control 0.7014
  - H − strong (missforest) on sw_score -0.0774 [-0.0886, -0.0661] better
  - H − TabPFN on sw_score -0.0867 [-0.1040, -0.0695] better
  - TabPFN − strong (missforest) on sw_score +0.0094 [-0.0030, +0.0218] none
  - H − strong (missforest) on dist_score -0.0235 [-0.0355, -0.0115] better
  - H − TabPFN on dist_score +0.0278 [+0.0139, +0.0417] worse
  - TabPFN − strong (missforest) on dist_score -0.0513 [-0.0595, -0.0431] better
  - H − strong (missforest) on impute_score -0.0279 [-0.0480, -0.0077] better
  - H − TabPFN on impute_score -0.0472 [-0.0713, -0.0230] better
  - TabPFN − strong (missforest) on impute_score +0.0193 [+0.0001, +0.0386] worse
- `kc2_40nan` (seen): H sw_score 0.3739, TabPFN 0.3078, control 1.2521
  - H − strong (missforest) on sw_score -0.0009 [-0.0353, +0.0335] none
  - H − TabPFN on sw_score +0.0661 [+0.0331, +0.0992] worse
  - TabPFN − strong (missforest) on sw_score -0.0670 [-0.0823, -0.0517] better
  - H − strong (missforest) on dist_score -0.0195 [-0.0445, +0.0055] none
  - H − TabPFN on dist_score +0.0533 [+0.0295, +0.0770] worse
  - TabPFN − strong (missforest) on dist_score -0.0728 [-0.0854, -0.0601] better
  - H − strong (softimpute) on impute_score -0.0516 [-0.1039, +0.0006] none
  - H − TabPFN on impute_score +0.0100 [-0.0586, +0.0786] none
  - TabPFN − strong (softimpute) on impute_score -0.0616 [-0.1280, +0.0048] none
- `kc2_80nan` (seen): H sw_score 0.4293, TabPFN 0.4323, control 1.0432
  - H − strong (missforest) on sw_score -0.0403 [-0.0746, -0.0060] none
  - H − TabPFN on sw_score -0.0029 [-0.0315, +0.0256] none
  - TabPFN − strong (missforest) on sw_score -0.0374 [-0.0613, -0.0134] better
  - H − strong (missforest) on dist_score -0.0295 [-0.0619, +0.0029] none
  - H − TabPFN on dist_score +0.0154 [-0.0178, +0.0487] none
  - TabPFN − strong (missforest) on dist_score -0.0449 [-0.0647, -0.0252] better
  - H − strong (missforest) on impute_score -0.0505 [-0.0848, -0.0162] better
  - H − TabPFN on impute_score -0.0340 [-0.0716, +0.0035] none
  - TabPFN − strong (missforest) on impute_score -0.0165 [-0.0395, +0.0066] none
- `pendigits_40nan` (seen): H sw_score 0.1071, TabPFN 0.1952, control 0.6430
  - H − strong (missforest) on sw_score -0.1324 [-0.1380, -0.1268] better
  - H − TabPFN on sw_score -0.0881 [-0.0910, -0.0852] better
  - TabPFN − strong (missforest) on sw_score -0.0443 [-0.0504, -0.0382] better
  - H − strong (missforest) on dist_score -0.0765 [-0.0803, -0.0728] better
  - H − TabPFN on dist_score -0.0460 [-0.0486, -0.0434] better
  - TabPFN − strong (missforest) on dist_score -0.0305 [-0.0346, -0.0264] better
  - H − strong (missforest) on impute_score -0.1064 [-0.1126, -0.1003] better
  - H − TabPFN on impute_score -0.0458 [-0.0493, -0.0422] better
  - TabPFN − strong (missforest) on impute_score -0.0607 [-0.0658, -0.0555] better
- `pendigits_60nan` (seen): H sw_score 0.1611, TabPFN 0.3174, control 0.5038
  - H − strong (softimpute) on sw_score -0.1563 [-0.1626, -0.1499] better
  - H − TabPFN on sw_score -0.1563 [-0.1630, -0.1496] better
  - TabPFN − strong (softimpute) on sw_score +0.0000 [-0.0046, +0.0046] none
  - H − strong (softimpute) on dist_score -0.0895 [-0.0939, -0.0851] better
  - H − TabPFN on dist_score -0.1025 [-0.1073, -0.0976] better
  - TabPFN − strong (softimpute) on dist_score +0.0129 [+0.0093, +0.0166] worse
  - H − strong (missforest) on impute_score -0.1331 [-0.1410, -0.1252] better
  - H − TabPFN on impute_score -0.0293 [-0.0329, -0.0257] better
  - TabPFN − strong (missforest) on impute_score -0.1038 [-0.1117, -0.0960] better
- `pendigits_80nan` (seen): H sw_score 0.5477, TabPFN 0.5679, control 0.3671
  - H − strong (missforest) on sw_score +0.0387 [+0.0105, +0.0669] worse
  - H − TabPFN on sw_score -0.0202 [-0.0459, +0.0054] none
  - TabPFN − strong (missforest) on sw_score +0.0589 [+0.0432, +0.0746] worse
  - H − strong (missforest) on dist_score +0.0652 [+0.0432, +0.0872] worse
  - H − TabPFN on dist_score -0.0095 [-0.0282, +0.0092] none
  - TabPFN − strong (missforest) on dist_score +0.0747 [+0.0618, +0.0877] worse
  - H − strong (condexp) on impute_score -0.0138 [-0.0162, -0.0115] better
  - H − TabPFN on impute_score +0.0195 [+0.0172, +0.0219] worse
  - TabPFN − strong (condexp) on impute_score -0.0333 [-0.0342, -0.0324] better
- `vehicle_40nan` (seen): H sw_score 0.3553, TabPFN 0.3436, control 0.8686
  - H − strong (softimpute) on sw_score +0.0029 [-0.0099, +0.0157] none
  - H − TabPFN on sw_score +0.0117 [+0.0031, +0.0202] worse
  - TabPFN − strong (softimpute) on sw_score -0.0088 [-0.0199, +0.0023] none
  - H − strong (softimpute) on dist_score +0.0236 [+0.0133, +0.0339] worse
  - H − TabPFN on dist_score -0.0020 [-0.0108, +0.0067] none
  - TabPFN − strong (softimpute) on dist_score +0.0256 [+0.0193, +0.0320] worse
  - H − strong (missforest) on impute_score -0.0233 [-0.0487, +0.0021] none
  - H − TabPFN on impute_score -0.0029 [-0.0162, +0.0104] none
  - TabPFN − strong (missforest) on impute_score -0.0204 [-0.0347, -0.0061] better
- `pendigits_20nan` (seen): H sw_score 0.1300, TabPFN 0.1324, control 0.8074
  - H − strong (missforest) on sw_score -0.0538 [-0.0580, -0.0495] better
  - H − TabPFN on sw_score -0.0025 [-0.0058, +0.0009] none
  - TabPFN − strong (missforest) on sw_score -0.0513 [-0.0533, -0.0493] better
  - H − strong (missforest) on dist_score -0.0336 [-0.0370, -0.0302] better
  - H − TabPFN on dist_score +0.0075 [+0.0049, +0.0102] worse
  - TabPFN − strong (missforest) on dist_score -0.0411 [-0.0426, -0.0397] better
  - H − strong (missforest) on impute_score -0.0317 [-0.0380, -0.0254] better
  - H − TabPFN on impute_score -0.0057 [-0.0111, -0.0002] better
  - TabPFN − strong (missforest) on impute_score -0.0260 [-0.0303, -0.0218] better
- `kr-vs-kp_20nan` (seen): H sw_score 0.3187, TabPFN 0.3585, control 0.3904; refits outside E182's gate, not read: ['ice']
  - H − strong (missforest) on sw_score -0.0030 [-0.0148, +0.0087] none
  - H − TabPFN on sw_score -0.0398 [-0.0525, -0.0272] better
  - TabPFN − strong (missforest) on sw_score +0.0368 [+0.0254, +0.0483] worse
  - H − strong (missforest) on dist_score -0.0090 [-0.0260, +0.0081] none
  - H − TabPFN on dist_score -0.0498 [-0.0628, -0.0369] better
  - TabPFN − strong (missforest) on dist_score +0.0409 [+0.0300, +0.0517] worse
  - H − strong (missforest) on impute_score -0.0705 [-0.0778, -0.0632] better
  - H − TabPFN on impute_score +0.0141 [+0.0022, +0.0260] worse
  - TabPFN − strong (missforest) on impute_score -0.0846 [-0.0952, -0.0739] better
- `biodeg_20nan` (seen): H sw_score 0.4846, TabPFN 0.4998, control 0.8676
  - H − strong (missforest) on sw_score -0.0553 [-0.0641, -0.0465] better
  - H − TabPFN on sw_score -0.0151 [-0.0313, +0.0010] none
  - TabPFN − strong (missforest) on sw_score -0.0402 [-0.0578, -0.0225] better
  - H − strong (missforest) on dist_score -0.0309 [-0.0406, -0.0213] better
  - H − TabPFN on dist_score +0.0429 [+0.0355, +0.0503] worse
  - TabPFN − strong (missforest) on dist_score -0.0738 [-0.0860, -0.0617] better
  - H − strong (missforest) on impute_score -0.0363 [-0.0565, -0.0161] better
  - H − TabPFN on impute_score -0.0313 [-0.0626, -0.0001] better
  - TabPFN − strong (missforest) on impute_score -0.0049 [-0.0320, +0.0221] none
- `credit-g_20nan` (seen): H sw_score 0.7113, TabPFN 0.7406, control 0.5889
  - H − strong (ice) on sw_score +0.0515 [+0.0343, +0.0688] worse
  - H − TabPFN on sw_score -0.0293 [-0.0460, -0.0125] better
  - TabPFN − strong (ice) on sw_score +0.0808 [+0.0688, +0.0928] worse
  - H − strong (ice) on dist_score +0.1011 [+0.0735, +0.1287] worse
  - H − TabPFN on dist_score -0.0560 [-0.0809, -0.0311] better
  - TabPFN − strong (ice) on dist_score +0.1571 [+0.1389, +0.1752] worse
  - H − strong (missforest) on impute_score -0.0052 [-0.0256, +0.0152] none
  - H − TabPFN on impute_score +0.0092 [-0.0037, +0.0221] none
  - TabPFN − strong (missforest) on impute_score -0.0145 [-0.0365, +0.0076] none
- `vehicle_20nan` (seen): H sw_score 0.3619, TabPFN 0.3518, control 0.9870
  - H − strong (ice) on sw_score -0.0096 [-0.0189, -0.0003] better
  - H − TabPFN on sw_score +0.0101 [+0.0009, +0.0193] worse
  - TabPFN − strong (ice) on sw_score -0.0197 [-0.0314, -0.0080] better
  - H − strong (ice) on dist_score +0.0009 [-0.0072, +0.0089] none
  - H − TabPFN on dist_score +0.0008 [-0.0064, +0.0080] none
  - TabPFN − strong (ice) on dist_score +0.0000 [-0.0083, +0.0083] none
  - H − strong (missforest) on impute_score -0.0328 [-0.0589, -0.0066] better
  - H − TabPFN on impute_score -0.0057 [-0.0185, +0.0070] none
  - TabPFN − strong (missforest) on impute_score -0.0271 [-0.0449, -0.0092] better
- `kc2_20nan` (seen): H sw_score 0.4085, TabPFN 0.3146, control 1.1700
  - H − strong (missforest) on sw_score +0.0115 [-0.0451, +0.0680] none
  - H − TabPFN on sw_score +0.0939 [+0.0472, +0.1406] worse
  - TabPFN − strong (missforest) on sw_score -0.0824 [-0.1078, -0.0570] better
  - H − strong (ice) on dist_score +0.0210 [-0.0223, +0.0643] none
  - H − TabPFN on dist_score +0.0996 [+0.0688, +0.1303] worse
  - TabPFN − strong (ice) on dist_score -0.0785 [-0.0972, -0.0599] better
  - H − strong (softimpute) on impute_score +0.0053 [-0.0923, +0.1028] none
  - H − TabPFN on impute_score +0.0500 [-0.0497, +0.1497] none
  - TabPFN − strong (softimpute) on impute_score -0.0447 [-0.1231, +0.0337] none

Primary 1 (step 0b's sliced level), H − the best strong baseline on sw_score, the 26 variants the control passes: better 12 / no difference 5 / worse 9 (fold-pair t, seed agreement); worse on ['biodeg_80nan', 'vehicle_80nan', 'credit-g_40nan', 'spambase_20nan', 'electricity_80nan', 'credit-g_60nan', 'credit-g_80nan', 'pendigits_80nan', 'credit-g_20nan'] -> mixed
Primary 2, H − TabPFN v2 on sw_score, the 26 variants the control passes: better 14 / no difference 7 / worse 5 (fold-pair t, seed agreement); worse on ['electricity_80nan', 'kc2_40nan', 'vehicle_40nan', 'vehicle_20nan', 'kc2_20nan'] -> supported
Secondary, H − strong on sw_score, all variants: better 12 / no difference 5 / worse 9 (fold-pair t, seed agreement)
Secondary, H − strong on dist_score, all variants: better 9 / no difference 6 / worse 11 (fold-pair t, seed agreement)
Secondary, H − strong on impute_score, all variants: better 15 / no difference 8 / worse 3 (fold-pair t, seed agreement)
Secondary, H − TabPFN on sw_score, all variants: better 14 / no difference 7 / worse 5 (fold-pair t, seed agreement)
Secondary, H − TabPFN on dist_score, all variants: better 12 / no difference 8 / worse 6 (fold-pair t, seed agreement)
Secondary, H − TabPFN on impute_score, all variants: better 8 / no difference 7 / worse 11 (fold-pair t, seed agreement)
Secondary, TabPFN − strong on sw_score, all variants: better 10 / no difference 6 / worse 10 (fold-pair t, seed agreement)
Secondary, TabPFN − strong on dist_score, all variants: better 10 / no difference 2 / worse 14 (fold-pair t, seed agreement)
Secondary, TabPFN − strong on impute_score, all variants: better 16 / no difference 7 / equivalent 1 / worse 2 (fold-pair t, seed agreement)
Beside, no test: E182's published call at Kc (TRIDENT − the best strong baseline on sw_score): better 9, no difference 6, worse 11 of 26 -> mixed

Reprint without biodeg's variants (ADR 0026: a confirmation table; the first calls stand):
- `vehicle_80nan` (seen): H sw_score 0.5180, TabPFN 0.5162, control 0.5651
  - H − strong (missforest) on sw_score +0.0559 [+0.0221, +0.0898] worse
  - H − TabPFN on sw_score +0.0018 [-0.0275, +0.0310] none
  - TabPFN − strong (missforest) on sw_score +0.0542 [+0.0391, +0.0693] worse
  - H − strong (missforest) on dist_score +0.0680 [+0.0331, +0.1028] worse
  - H − TabPFN on dist_score +0.0003 [-0.0271, +0.0277] none
  - TabPFN − strong (missforest) on dist_score +0.0677 [+0.0538, +0.0816] worse
  - H − strong (missforest) on impute_score +0.0449 [+0.0295, +0.0603] worse
  - H − TabPFN on impute_score +0.0607 [+0.0514, +0.0700] worse
  - TabPFN − strong (missforest) on impute_score -0.0157 [-0.0273, -0.0042] better
- `credit-g_40nan` (seen): H sw_score 0.6711, TabPFN 0.7787, control 0.3916
  - H − strong (ice) on sw_score +0.1847 [+0.1408, +0.2285] worse
  - H − TabPFN on sw_score -0.1076 [-0.1526, -0.0626] better
  - TabPFN − strong (ice) on sw_score +0.2923 [+0.2773, +0.3073] worse
  - H − strong (ice) on dist_score +0.2137 [+0.1562, +0.2712] worse
  - H − TabPFN on dist_score -0.1286 [-0.1818, -0.0754] better
  - TabPFN − strong (ice) on dist_score +0.3423 [+0.3270, +0.3577] worse
  - H − strong (missforest) on impute_score -0.0046 [-0.0175, +0.0083] none
  - H − TabPFN on impute_score +0.0227 [+0.0134, +0.0321] worse
  - TabPFN − strong (missforest) on impute_score -0.0274 [-0.0377, -0.0170] better
- `electricity_20nan` (seen): H sw_score 0.2766, TabPFN 0.2983, control 0.5034
  - H − strong (missforest) on sw_score -0.0242 [-0.0338, -0.0147] better
  - H − TabPFN on sw_score -0.0217 [-0.0311, -0.0123] better
  - TabPFN − strong (missforest) on sw_score -0.0025 [-0.0067, +0.0017] none
  - H − strong (missforest) on dist_score +0.0104 [+0.0043, +0.0166] worse
  - H − TabPFN on dist_score -0.0082 [-0.0149, -0.0016] better
  - TabPFN − strong (missforest) on dist_score +0.0187 [+0.0152, +0.0221] worse
  - H − strong (missforest) on impute_score -0.0038 [-0.0131, +0.0055] none
  - H − TabPFN on impute_score -0.0145 [-0.0257, -0.0033] better
  - TabPFN − strong (missforest) on impute_score +0.0107 [-0.0022, +0.0236] none
- `letter_20nan` (seen): H sw_score 0.1394, TabPFN 0.2527, control 0.5932
  - H − strong (missforest) on sw_score -0.1575 [-0.1618, -0.1531] better
  - H − TabPFN on sw_score -0.1133 [-0.1176, -0.1089] better
  - TabPFN − strong (missforest) on sw_score -0.0442 [-0.0464, -0.0419] better
  - H − strong (softimpute) on dist_score -0.0453 [-0.0472, -0.0434] better
  - H − TabPFN on dist_score -0.0367 [-0.0387, -0.0346] better
  - TabPFN − strong (softimpute) on dist_score -0.0087 [-0.0116, -0.0057] better
  - H − strong (missforest) on impute_score -0.0416 [-0.0451, -0.0382] better
  - H − TabPFN on impute_score -0.0328 [-0.0362, -0.0294] better
  - TabPFN − strong (missforest) on impute_score -0.0089 [-0.0129, -0.0049] better
- `spambase_20nan` (seen): H sw_score 0.7301, TabPFN 0.9078, control 0.4871
  - H − strong (missforest) on sw_score +0.0163 [+0.0033, +0.0293] worse
  - H − TabPFN on sw_score -0.1777 [-0.1932, -0.1622] better
  - TabPFN − strong (missforest) on sw_score +0.1941 [+0.1848, +0.2033] worse
  - H − strong (missforest) on dist_score +0.0028 [-0.0085, +0.0141] none
  - H − TabPFN on dist_score +0.0724 [+0.0617, +0.0830] worse
  - TabPFN − strong (missforest) on dist_score -0.0695 [-0.0780, -0.0611] better
  - H − strong (missforest) on impute_score -0.0071 [-0.0128, -0.0014] better
  - H − TabPFN on impute_score -0.0861 [-0.1000, -0.0723] better
  - TabPFN − strong (missforest) on impute_score +0.0790 [+0.0662, +0.0918] worse
- `electricity_40nan` (seen): H sw_score 0.3509, TabPFN 0.3760, control 0.4143
  - H − strong (missforest) on sw_score -0.0263 [-0.0374, -0.0153] better
  - H − TabPFN on sw_score -0.0251 [-0.0350, -0.0152] better
  - TabPFN − strong (missforest) on sw_score -0.0012 [-0.0053, +0.0028] none
  - H − strong (missforest) on dist_score +0.0149 [+0.0059, +0.0239] worse
  - H − TabPFN on dist_score -0.0235 [-0.0332, -0.0138] better
  - TabPFN − strong (missforest) on dist_score +0.0384 [+0.0339, +0.0429] worse
  - H − strong (missforest) on impute_score -0.0448 [-0.0645, -0.0250] better
  - H − TabPFN on impute_score -0.0012 [-0.0191, +0.0167] none
  - TabPFN − strong (missforest) on impute_score -0.0436 [-0.0576, -0.0295] better
- `electricity_80nan` (seen): H sw_score 0.6381, TabPFN 0.6236, control 0.2464
  - H − strong (missforest) on sw_score +0.0286 [+0.0034, +0.0538] worse
  - H − TabPFN on sw_score +0.0145 [+0.0030, +0.0260] worse
  - TabPFN − strong (missforest) on sw_score +0.0141 [-0.0121, +0.0404] none
  - H − strong (missforest) on dist_score +0.0575 [+0.0330, +0.0819] worse
  - H − TabPFN on dist_score +0.0064 [-0.0058, +0.0187] none
  - TabPFN − strong (missforest) on dist_score +0.0510 [+0.0287, +0.0733] worse
  - H − strong (condexp) on impute_score -0.0539 [-0.0660, -0.0419] better
  - H − TabPFN on impute_score +0.0144 [+0.0020, +0.0269] worse
  - TabPFN − strong (condexp) on impute_score -0.0684 [-0.0717, -0.0650] better
- `kr-vs-kp_40nan` (seen): H sw_score 0.3390, TabPFN 0.4238, control 0.2786; refits outside E182's gate, not read: ['ice']
  - H − strong (missforest) on sw_score -0.0465 [-0.0659, -0.0272] better
  - H − TabPFN on sw_score -0.0848 [-0.1050, -0.0645] better
  - TabPFN − strong (missforest) on sw_score +0.0382 [+0.0307, +0.0457] worse
  - H − strong (missforest) on dist_score -0.0718 [-0.0912, -0.0524] better
  - H − TabPFN on dist_score -0.0939 [-0.1147, -0.0732] better
  - TabPFN − strong (missforest) on dist_score +0.0221 [+0.0114, +0.0329] worse
  - H − strong (missforest) on impute_score -0.0773 [-0.0864, -0.0681] better
  - H − TabPFN on impute_score +0.0106 [+0.0031, +0.0180] worse
  - TabPFN − strong (missforest) on impute_score -0.0878 [-0.0958, -0.0799] better
- `kr-vs-kp_60nan` (seen): H sw_score 0.4627, TabPFN 0.5497, control 0.2092; refits outside E182's gate, not read: ['ice']
  - H − strong (missforest) on sw_score -0.0987 [-0.1410, -0.0565] better
  - H − TabPFN on sw_score -0.0870 [-0.1265, -0.0475] better
  - TabPFN − strong (missforest) on sw_score -0.0117 [-0.0224, -0.0010] better
  - H − strong (missforest) on dist_score -0.1095 [-0.1499, -0.0691] better
  - H − TabPFN on dist_score -0.0925 [-0.1292, -0.0558] better
  - TabPFN − strong (missforest) on dist_score -0.0171 [-0.0262, -0.0079] better
  - H − strong (missforest) on impute_score -0.0680 [-0.0819, -0.0541] better
  - H − TabPFN on impute_score +0.0437 [+0.0362, +0.0513] worse
  - TabPFN − strong (missforest) on impute_score -0.1117 [-0.1229, -0.1005] better
- `kr-vs-kp_80nan` (seen): H sw_score 0.6144, TabPFN 0.7474, control 0.1559; refits outside E182's gate, not read: ['ice']
  - H − strong (missforest) on sw_score -0.1581 [-0.2451, -0.0711] better
  - H − TabPFN on sw_score -0.1331 [-0.2211, -0.0450] better
  - TabPFN − strong (missforest) on sw_score -0.0250 [-0.0411, -0.0090] better
  - H − strong (missforest) on dist_score -0.1121 [-0.2004, -0.0237] better
  - H − TabPFN on dist_score -0.1168 [-0.2046, -0.0290] better
  - TabPFN − strong (missforest) on dist_score +0.0048 [-0.0104, +0.0200] none
  - H − strong (condexp) on impute_score +0.0104 [-0.0076, +0.0285] none
  - H − TabPFN on impute_score +0.0692 [+0.0520, +0.0865] worse
  - TabPFN − strong (condexp) on impute_score -0.0588 [-0.0629, -0.0547] better
- `credit-g_60nan` (seen): H sw_score 0.6736, TabPFN 0.8279, control 0.2889
  - H − strong (ice) on sw_score +0.2234 [+0.1415, +0.3052] worse
  - H − TabPFN on sw_score -0.1543 [-0.2370, -0.0716] better
  - TabPFN − strong (ice) on sw_score +0.3777 [+0.3629, +0.3925] worse
  - H − strong (ice) on dist_score +0.2497 [+0.1486, +0.3507] worse
  - H − TabPFN on dist_score -0.1650 [-0.2626, -0.0674] better
  - TabPFN − strong (ice) on dist_score +0.4147 [+0.4010, +0.4283] worse
  - H − strong (condexp) on impute_score +0.0121 [-0.0017, +0.0259] none
  - H − TabPFN on impute_score +0.0494 [+0.0370, +0.0618] worse
  - TabPFN − strong (condexp) on impute_score -0.0373 [-0.0441, -0.0305] better
- `credit-g_80nan` (seen): H sw_score 0.8244, TabPFN 0.9065, control 0.2029
  - H − strong (ice) on sw_score +0.2488 [+0.1614, +0.3361] worse
  - H − TabPFN on sw_score -0.0821 [-0.1690, +0.0049] none
  - TabPFN − strong (ice) on sw_score +0.3308 [+0.3165, +0.3452] worse
  - H − strong (ice) on dist_score +0.3046 [+0.2151, +0.3942] worse
  - H − TabPFN on dist_score -0.0732 [-0.1586, +0.0122] none
  - TabPFN − strong (ice) on dist_score +0.3778 [+0.3641, +0.3916] worse
  - H − strong (condexp) on impute_score +0.0348 [+0.0179, +0.0517] worse
  - H − TabPFN on impute_score +0.0365 [+0.0205, +0.0525] worse
  - TabPFN − strong (condexp) on impute_score -0.0017 [-0.0067, +0.0034] equivalent
- `kc2_40nan` (seen): H sw_score 0.3739, TabPFN 0.3078, control 1.2521
  - H − strong (missforest) on sw_score -0.0009 [-0.0353, +0.0335] none
  - H − TabPFN on sw_score +0.0661 [+0.0331, +0.0992] worse
  - TabPFN − strong (missforest) on sw_score -0.0670 [-0.0823, -0.0517] better
  - H − strong (missforest) on dist_score -0.0195 [-0.0445, +0.0055] none
  - H − TabPFN on dist_score +0.0533 [+0.0295, +0.0770] worse
  - TabPFN − strong (missforest) on dist_score -0.0728 [-0.0854, -0.0601] better
  - H − strong (softimpute) on impute_score -0.0516 [-0.1039, +0.0006] none
  - H − TabPFN on impute_score +0.0100 [-0.0586, +0.0786] none
  - TabPFN − strong (softimpute) on impute_score -0.0616 [-0.1280, +0.0048] none
- `kc2_80nan` (seen): H sw_score 0.4293, TabPFN 0.4323, control 1.0432
  - H − strong (missforest) on sw_score -0.0403 [-0.0746, -0.0060] none
  - H − TabPFN on sw_score -0.0029 [-0.0315, +0.0256] none
  - TabPFN − strong (missforest) on sw_score -0.0374 [-0.0613, -0.0134] better
  - H − strong (missforest) on dist_score -0.0295 [-0.0619, +0.0029] none
  - H − TabPFN on dist_score +0.0154 [-0.0178, +0.0487] none
  - TabPFN − strong (missforest) on dist_score -0.0449 [-0.0647, -0.0252] better
  - H − strong (missforest) on impute_score -0.0505 [-0.0848, -0.0162] better
  - H − TabPFN on impute_score -0.0340 [-0.0716, +0.0035] none
  - TabPFN − strong (missforest) on impute_score -0.0165 [-0.0395, +0.0066] none
- `pendigits_40nan` (seen): H sw_score 0.1071, TabPFN 0.1952, control 0.6430
  - H − strong (missforest) on sw_score -0.1324 [-0.1380, -0.1268] better
  - H − TabPFN on sw_score -0.0881 [-0.0910, -0.0852] better
  - TabPFN − strong (missforest) on sw_score -0.0443 [-0.0504, -0.0382] better
  - H − strong (missforest) on dist_score -0.0765 [-0.0803, -0.0728] better
  - H − TabPFN on dist_score -0.0460 [-0.0486, -0.0434] better
  - TabPFN − strong (missforest) on dist_score -0.0305 [-0.0346, -0.0264] better
  - H − strong (missforest) on impute_score -0.1064 [-0.1126, -0.1003] better
  - H − TabPFN on impute_score -0.0458 [-0.0493, -0.0422] better
  - TabPFN − strong (missforest) on impute_score -0.0607 [-0.0658, -0.0555] better
- `pendigits_60nan` (seen): H sw_score 0.1611, TabPFN 0.3174, control 0.5038
  - H − strong (softimpute) on sw_score -0.1563 [-0.1626, -0.1499] better
  - H − TabPFN on sw_score -0.1563 [-0.1630, -0.1496] better
  - TabPFN − strong (softimpute) on sw_score +0.0000 [-0.0046, +0.0046] none
  - H − strong (softimpute) on dist_score -0.0895 [-0.0939, -0.0851] better
  - H − TabPFN on dist_score -0.1025 [-0.1073, -0.0976] better
  - TabPFN − strong (softimpute) on dist_score +0.0129 [+0.0093, +0.0166] worse
  - H − strong (missforest) on impute_score -0.1331 [-0.1410, -0.1252] better
  - H − TabPFN on impute_score -0.0293 [-0.0329, -0.0257] better
  - TabPFN − strong (missforest) on impute_score -0.1038 [-0.1117, -0.0960] better
- `pendigits_80nan` (seen): H sw_score 0.5477, TabPFN 0.5679, control 0.3671
  - H − strong (missforest) on sw_score +0.0387 [+0.0105, +0.0669] worse
  - H − TabPFN on sw_score -0.0202 [-0.0459, +0.0054] none
  - TabPFN − strong (missforest) on sw_score +0.0589 [+0.0432, +0.0746] worse
  - H − strong (missforest) on dist_score +0.0652 [+0.0432, +0.0872] worse
  - H − TabPFN on dist_score -0.0095 [-0.0282, +0.0092] none
  - TabPFN − strong (missforest) on dist_score +0.0747 [+0.0618, +0.0877] worse
  - H − strong (condexp) on impute_score -0.0138 [-0.0162, -0.0115] better
  - H − TabPFN on impute_score +0.0195 [+0.0172, +0.0219] worse
  - TabPFN − strong (condexp) on impute_score -0.0333 [-0.0342, -0.0324] better
- `vehicle_40nan` (seen): H sw_score 0.3553, TabPFN 0.3436, control 0.8686
  - H − strong (softimpute) on sw_score +0.0029 [-0.0099, +0.0157] none
  - H − TabPFN on sw_score +0.0117 [+0.0031, +0.0202] worse
  - TabPFN − strong (softimpute) on sw_score -0.0088 [-0.0199, +0.0023] none
  - H − strong (softimpute) on dist_score +0.0236 [+0.0133, +0.0339] worse
  - H − TabPFN on dist_score -0.0020 [-0.0108, +0.0067] none
  - TabPFN − strong (softimpute) on dist_score +0.0256 [+0.0193, +0.0320] worse
  - H − strong (missforest) on impute_score -0.0233 [-0.0487, +0.0021] none
  - H − TabPFN on impute_score -0.0029 [-0.0162, +0.0104] none
  - TabPFN − strong (missforest) on impute_score -0.0204 [-0.0347, -0.0061] better
- `pendigits_20nan` (seen): H sw_score 0.1300, TabPFN 0.1324, control 0.8074
  - H − strong (missforest) on sw_score -0.0538 [-0.0580, -0.0495] better
  - H − TabPFN on sw_score -0.0025 [-0.0058, +0.0009] none
  - TabPFN − strong (missforest) on sw_score -0.0513 [-0.0533, -0.0493] better
  - H − strong (missforest) on dist_score -0.0336 [-0.0370, -0.0302] better
  - H − TabPFN on dist_score +0.0075 [+0.0049, +0.0102] worse
  - TabPFN − strong (missforest) on dist_score -0.0411 [-0.0426, -0.0397] better
  - H − strong (missforest) on impute_score -0.0317 [-0.0380, -0.0254] better
  - H − TabPFN on impute_score -0.0057 [-0.0111, -0.0002] better
  - TabPFN − strong (missforest) on impute_score -0.0260 [-0.0303, -0.0218] better
- `kr-vs-kp_20nan` (seen): H sw_score 0.3187, TabPFN 0.3585, control 0.3904; refits outside E182's gate, not read: ['ice']
  - H − strong (missforest) on sw_score -0.0030 [-0.0148, +0.0087] none
  - H − TabPFN on sw_score -0.0398 [-0.0525, -0.0272] better
  - TabPFN − strong (missforest) on sw_score +0.0368 [+0.0254, +0.0483] worse
  - H − strong (missforest) on dist_score -0.0090 [-0.0260, +0.0081] none
  - H − TabPFN on dist_score -0.0498 [-0.0628, -0.0369] better
  - TabPFN − strong (missforest) on dist_score +0.0409 [+0.0300, +0.0517] worse
  - H − strong (missforest) on impute_score -0.0705 [-0.0778, -0.0632] better
  - H − TabPFN on impute_score +0.0141 [+0.0022, +0.0260] worse
  - TabPFN − strong (missforest) on impute_score -0.0846 [-0.0952, -0.0739] better
- `credit-g_20nan` (seen): H sw_score 0.7113, TabPFN 0.7406, control 0.5889
  - H − strong (ice) on sw_score +0.0515 [+0.0343, +0.0688] worse
  - H − TabPFN on sw_score -0.0293 [-0.0460, -0.0125] better
  - TabPFN − strong (ice) on sw_score +0.0808 [+0.0688, +0.0928] worse
  - H − strong (ice) on dist_score +0.1011 [+0.0735, +0.1287] worse
  - H − TabPFN on dist_score -0.0560 [-0.0809, -0.0311] better
  - TabPFN − strong (ice) on dist_score +0.1571 [+0.1389, +0.1752] worse
  - H − strong (missforest) on impute_score -0.0052 [-0.0256, +0.0152] none
  - H − TabPFN on impute_score +0.0092 [-0.0037, +0.0221] none
  - TabPFN − strong (missforest) on impute_score -0.0145 [-0.0365, +0.0076] none
- `vehicle_20nan` (seen): H sw_score 0.3619, TabPFN 0.3518, control 0.9870
  - H − strong (ice) on sw_score -0.0096 [-0.0189, -0.0003] better
  - H − TabPFN on sw_score +0.0101 [+0.0009, +0.0193] worse
  - TabPFN − strong (ice) on sw_score -0.0197 [-0.0314, -0.0080] better
  - H − strong (ice) on dist_score +0.0009 [-0.0072, +0.0089] none
  - H − TabPFN on dist_score +0.0008 [-0.0064, +0.0080] none
  - TabPFN − strong (ice) on dist_score +0.0000 [-0.0083, +0.0083] none
  - H − strong (missforest) on impute_score -0.0328 [-0.0589, -0.0066] better
  - H − TabPFN on impute_score -0.0057 [-0.0185, +0.0070] none
  - TabPFN − strong (missforest) on impute_score -0.0271 [-0.0449, -0.0092] better
- `kc2_20nan` (seen): H sw_score 0.4085, TabPFN 0.3146, control 1.1700
  - H − strong (missforest) on sw_score +0.0115 [-0.0451, +0.0680] none
  - H − TabPFN on sw_score +0.0939 [+0.0472, +0.1406] worse
  - TabPFN − strong (missforest) on sw_score -0.0824 [-0.1078, -0.0570] better
  - H − strong (ice) on dist_score +0.0210 [-0.0223, +0.0643] none
  - H − TabPFN on dist_score +0.0996 [+0.0688, +0.1303] worse
  - TabPFN − strong (ice) on dist_score -0.0785 [-0.0972, -0.0599] better
  - H − strong (softimpute) on impute_score +0.0053 [-0.0923, +0.1028] none
  - H − TabPFN on impute_score +0.0500 [-0.0497, +0.1497] none
  - TabPFN − strong (softimpute) on impute_score -0.0447 [-0.1231, +0.0337] none
Primary 1 (step 0b's sliced level), H − the best strong baseline on sw_score without biodeg, the 23 variants the control passes: better 10 / no difference 5 / worse 8 (fold-pair t, seed agreement); worse on ['vehicle_80nan', 'credit-g_40nan', 'spambase_20nan', 'electricity_80nan', 'credit-g_60nan', 'credit-g_80nan', 'pendigits_80nan', 'credit-g_20nan'] -> mixed
Primary 2, H − TabPFN v2 on sw_score without biodeg, the 23 variants the control passes: better 13 / no difference 5 / worse 5 (fold-pair t, seed agreement); worse on ['electricity_80nan', 'kc2_40nan', 'vehicle_40nan', 'vehicle_20nan', 'kc2_20nan'] -> supported
Secondary, H − strong on sw_score without biodeg, all variants: better 10 / no difference 5 / worse 8 (fold-pair t, seed agreement)
Secondary, H − strong on dist_score without biodeg, all variants: better 7 / no difference 6 / worse 10 (fold-pair t, seed agreement)
Secondary, H − strong on impute_score without biodeg, all variants: better 13 / no difference 8 / worse 2 (fold-pair t, seed agreement)
Secondary, H − TabPFN on sw_score without biodeg, all variants: better 13 / no difference 5 / worse 5 (fold-pair t, seed agreement)
Secondary, H − TabPFN on dist_score without biodeg, all variants: better 12 / no difference 7 / worse 4 (fold-pair t, seed agreement)
Secondary, H − TabPFN on impute_score without biodeg, all variants: better 6 / no difference 7 / worse 10 (fold-pair t, seed agreement)
Secondary, TabPFN − strong on sw_score without biodeg, all variants: better 9 / no difference 5 / worse 9 (fold-pair t, seed agreement)
Secondary, TabPFN − strong on dist_score without biodeg, all variants: better 8 / no difference 2 / worse 13 (fold-pair t, seed agreement)
Secondary, TabPFN − strong on impute_score without biodeg, all variants: better 16 / no difference 5 / equivalent 1 / worse 1 (fold-pair t, seed agreement)
```

</details>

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

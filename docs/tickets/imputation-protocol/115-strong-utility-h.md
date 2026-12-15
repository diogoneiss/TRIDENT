# Is H's fill ahead of the four strong imputers by downstream PR AUC, as E203 found for K? E203's comparison on E208's H fills (E230; pre-registered 2026-12-14 01:23 GMT-3)

This ticket was written before the study's first fit in its own directory and is committed before it. Nothing is trained: CPU only, on
medusa1, from E208's files already on its disk. The input check below ran before the commit and prints no score.
Three units also ran once end to end into a scratch directory before the commit; only their counts were printed,
and their files were deleted unread (Notes), as E203's smoke units were.

- **Why:** E203 ([91](91-imputer-utility-prauc.md)) read TRIDENT's fill against the four strong imputers
  (missForest, condexp, SoftImpute, ICE), each separately, by downstream PR AUC on E147's design
  ([53](53-imputer-utility.md)). Its TRIDENT fill was arm A, the checkpoint chosen by `impute_score` with
  `--decode_calibration none` (K). It found that TRIDENT leads the strong tier under all three mechanisms (MCAR 4 of
  4, MAR 4 of 4, MNAR 3 of 4, with no verdict against missForest). ADR 0024 as amended on 2026-12-09 makes H (the
  loss checkpoint, no calibration) the headline of every claim. E208 ([95](95-hybrid-utility-prauc.md)) produced H
  fills on 66 units (E147's 22 variants, fresh seeds 5311/6823/7457) and printed H − TabPFN beside. It never refitted
  the four strong imputers. So E203's lead has no H counterpart.
- **The user's go (2026-12-14, about 00:45 GMT-3), verbatim:** "ok, faça o 1 a 4. dou o ok para mover o e228 pra
  ca". Item 2 of the list it answers read: "E203 em H: missForest, condexp, SoftImpute e ICE reajustados sobre os
  preenchimentos H do E208 (66 unidades), CPU ~1-2 h". **The design below is the lead's proposal**, built by a
  subagent from that line. The user chose the study, not these details.
- **Task:** T86 (the results on H), as tickets 102 to 114.
- **Code (one new file; no existing file changes):** `scripts/experiments/strong_utility_h_run.py`, with the commands
  `--units`, `--inputs`, `run <variant> <seed>`, `--check`, `--tally` and `--selftest`. It reuses the following by
  import and changes none of them:
  - **E208's loader**, `hybrid_utility.unit_cells`: it reads the fold's test cells and asserts that they, their truth
    and H's fill equal H's own fold ledger.
  - **E203's refits**, `imputer_utility._fitter("missforest")` and `_fitter("linear")`: fitted on the fold's
    training rows, asked for exactly the ledger's cells, and cast as `imputer_utility.run` does.
  - **The learners**, `downstream_utility._learner`, with `imputer_utility._pr_auc` (E202's definition).
  - **The read's lines**, `hybrid_utility_prauc._differences`, `_call` and `_line`, and `report_common.verdict`
    through them.
  - The scoring loop is `hybrid_utility.score`'s, with seven methods in place of five.
  mypy strict is clean. `--selftest` passes (Notes).

## What is already seen (no score of this study was read)

- **H's side of every pair is already printed.** E208's read printed H's mean PR AUC (`complete`) on these very
  units: MCAR 0.7589, MAR 0.8134, MNAR 0.7798, with naive and truth beside. It also printed H − TabPFN: lower under
  all three mechanisms (−0.0110, −0.0064, −0.0067). Only the four refits are new.
- **The four imputers' levels on other seeds.** E203 printed them on seeds 42/7/13: missForest 0.7517 / 0.8041 /
  0.7895, condexp 0.7501 / 0.7686 / 0.7481, SoftImpute 0.7408 / 0.7780 / 0.7274, ICE 0.7382 / 0.7973 / 0.7543
  (MCAR / MAR / MNAR). It also printed K's twelve differences.
- **K against TabPFN.** E205 ([92](92-imputer-prauc-tabpfn.md)) printed K − TabPFN: lower under MCAR and MAR, no
  verdict under MNAR.
- The expectation below was written knowing all of this.

## What this study is and is not (disclosures)

- **E203's comparison at H on E208's trainings, not a replication of E203.** The trainings, seeds and readout all
  differ. It is never pooled with E203 and never differenced against it. No sentence says "E203 replicated".
- **All refits run on medusa1, while E203's ran on gorgona8.** E203 found ICE's fit differing between the two
  machines (ticket 91, Notes). Both sides of each pair here are computed on medusa1, in the same process, at threads
  4: H's rows are scored again beside the refits, with the same fitted `complete` learner. They are not taken from
  E208's CSVs. E208's naive, H and truth rows are only compared with them, as a count (Checks).
- **No K or KC beside.** E208 trained with `--decode_checkpoint loss --decode_calibration none` only, on 2026-12-06,
  before the amendment's `--score_induced_checkpoint --score_calibrated` recipe. Nothing is trained here, so K and KC
  of these trainings do not exist. Getting them would need GPU retraining.
- **TabPFN is not in this study.** H − TabPFN on these units was read in E208. It is neither recomputed nor called
  here.
- **`biodeg` is a confirmation table (ADR 0026).** Three of the 22 variants are `biodeg`'s (`60nan`, `marf_60nan`,
  `probit_60nan`). The calls keep E203's 22 variants so they stay comparable. The twelve primary lines without
  `biodeg` are printed beside, with no call. Nothing is tuned or chosen here, so this read spends nothing of that
  role, as ticket 91 said of E147. `nomao` is not among the variants.
- **Scope:** one seed set; MAR and MNAR at 60nan only (one family each, `marf` and `probit`); two small learners
  fitted on complete rows, neither tuned for PR AUC; the fills are transductive on the features, and no imputer saw a
  label. No default and no ADR change, whatever the result.

## Hypothesis and expectation (the lead's guess, written before any fit)

- **A question:** does E203's lead of TRIDENT's fill over the four strong imputers hold at H?
- **The lead's guess, per mechanism.** E205 against E208 suggests H is a little behind K downstream: against TabPFN,
  K had −0.0078 under MCAR and H −0.0110. That comparison runs across seeds and machines, so it is only a guess.
  - **MCAR:** leads about 65, neither about 30, trails about 5.
  - **MAR:** leads about 60, neither about 35, trails about 5.
  - **MNAR:** leads about 50, neither about 45, trails about 5. At K, missForest already had no verdict, and H stands
    further below TabPFN than K did.

## Design (fixed before the first fit)

- **Units:** E208's 66, one per (variant, seed), on E147's 22 variants: 12 MCAR, 6 MAR (`marf_60nan`), 4 MNAR
  (`probit_60nan`). Seeds 5311/6823/7457, five folds: E208's `build_folds`, rebuilt from the same seed.
- **Cells:** each fold's test cells are E208's cells files, `hybrid_utility.unit_cells`, asserted equal to H's own
  fold ledger cell by cell: row, column, kind, truth, H's fill. They must cover exactly the fold's gaps in the table
  (asserted). The refits fill exactly these cells.
- **The seven fills of a fold's test cells:**
  - `naive`, the training rows' mean/mode;
  - `H`, the ledger's fill;
  - `missforest`, `condexp`, `softimpute` and `ice`, refitted on the fold's training rows as E147 and E203 did
    (`imputer_utility._fitter`, `IMPUTER_THREADS` 4, missForest at 4 threads);
  - `truth`, the ledger's `actual`.

  A categorical fill outside the column's categories, as the learner sees them, stops the unit.
- **Learners and protocols, E147's and E203's:** logistic regression and E146's MLP. Under `complete` they are
  fitted on the truth-filled rows outside the test fold; under `own`, on each fill's own rows. They are scored on the
  test fold as each method filled it, by PR AUC and macro-F1. 140 rows a unit, in `OUT/csv/<variant>_s<seed>.csv`,
  `OUT = /scratch/diogoneiss/trident-2026-12-14-strong-utility-h`. Each row records its host and BLAS thread setting.
- **Refusals:** `run` refuses any host but medusa1 (`medusa`), BLAS threads other than 4, `IMPUTER_THREADS` other
  than 4, and `HYBRID_UTILITY_SMOKE`. It writes nothing under E208's state.

## Measures and rule, fixed now (`strong_utility_h_run.py --tally`), E203's with H in TRIDENT A's place

- **PR AUC** of a fold: E202's definition, the macro one-vs-rest average precision over the classes present in the
  test fold. A class the learner never saw in training scores zero on every row. Each fold's value is the mean of
  the two learners, as E147 averaged their F1.
- **Primary, the twelve PR AUC calls:** per mechanism and strong imputer (3 × 4 = 12 pairs), H − imputer, PR AUC
  (`complete`), paired by (variant, seed, fold): MCAR 180 pairs, MAR 90, MNAR 60. The project's rule
  (`report_common.verdict`, 95% interval with every seed's mean on the same side, no margin) gives each pair H
  higher, lower or no verdict.
  - **No SESOI, as in E203.** The brief's default 1% equivalence margin is not added, because E203's rule says "no
    margin" and the source study's rule wins. So no pair is called equivalent.
- **Call, per mechanism:** H **leads** the strong tier if higher than 2 or more of the 4 imputers and lower than
  none; **trails** it if lower than 2 or more and higher than none; **neither** otherwise. No pooled call over the
  mechanisms.
- **Macro-F1 beside:** the same twelve pairs on macro-F1 from the same fits. Pairs whose calls differ between the
  two measures are listed as description.
- **Meaning, fixed now:**
  - A **reversal**, H higher than an imputer on one measure and lower on the other, means a sentence on downstream
    use against that imputer must name its measure.
  - A call with no verdict on the other measure is not a disagreement, since the two measures have different
    variance.
  - **Leads:** E203's lead over these four imputers, each separately and without TabPFN, is also found at H, the
    deployable readout, on E208's trainings and seeds. A sentence on H's downstream use against them may be stated at
    H, naming this study, not E203.
  - **Neither or trails:** E203's lead was K's. At H, a sentence on downstream use against the strong tier is
    limited to the pairs where H is higher, and the per-pair lines say which. How the thesis restates E203 is the
    user's call.
  - The calls speak about these twelve pairs, each imputer separately and without TabPFN. No default and no ADR
    changes.
- **Sanity anchor (E203's, fixed before its read):** in the Levels table the truth should be highest and the
  mean/mode fill (`naive`) lowest in each mechanism. If not, the read is not trusted. The tally prints whether it
  holds.
- **Beside, no call:**
  - PR AUC with the `own` learners;
  - the twelve primary lines without `biodeg` (MCAR 165 pairs, MAR 75, MNAR 45);
  - mean PR AUC by mechanism and method (Levels), naive, H and truth included.
- **Read once,** on medusa1, after `--check` passes: `--tally`, which runs the check again and refuses unless it
  passes. Its printout goes into the Outcome unedited.

## Checks (no score)

- **`--inputs`** (ran before the commit, Notes). For each of the 66 units it checks:
  - one finished E208 run directory, with `DECODE_CHECKPOINT` `loss` and `DECODE_CALIBRATION` `none` in its
    `hyperparameters.json`;
  - the selection and cells files present;
  - on every fold, the test cells, truth and H's fill equal to H's own ledger, and the cells covering exactly the
    fold's gaps.
- **`--check`** (after the fits). It checks:
  - 66 of 66 units, 140 rows each, no duplicate; a missing, short or duplicated unit stops the read;
  - the seven methods, two learners and two protocols;
  - PR AUC and macro-F1 finite on every row;
  - pairs per mechanism 180, 90 and 60;
  - one host, `medusa`, and one thread setting, 4/4/4.
  It fails on any miss. It also prints how many of the naive, H and truth rows equal E208's on PR AUC and macro-F1,
  and the largest difference. **A miss there is reported with a dated note before the read and does not stop it**,
  as in E203: each pair's two sides come from this study's one process.
- Every unit's log ends in `DONE` with no traceback. Lines are counted, never printed beyond the `DONE` line, which
  carries seconds only.

## Frozen until the read

- `src/`, `datasets/`, `pyproject.toml`, `uv.lock`;
- in `scripts/experiments/`, every module the runner imports (listed from `sys.modules` on 2026-12-14): `strong_utility_h_run.py`,
  `blend_weights.py`, `c15_report.py`, `c15_run.py`, `confirmation_report.py`, `decode_metric_report.py`,
  `decode_metric_run.py`, `deployable_hybrid.py`, `downstream_utility.py`, `hybrid_confirmation.py`,
  `hybrid_selection_rules.py`, `hybrid_utility.py`, `hybrid_utility_cells.py`, `hybrid_utility_prauc.py`,
  `imputer_prauc.py`, `imputer_utility.py`, `report_common.py`, `spread_mechanisms.py`, `tabpfn_blend.py`, and the
  `scripts` packages' `__init__.py`.

At the read, `git diff --stat <commit> HEAD` on these paths must be empty. E208's state directory is only read.

## Machines and schedule

- **medusa1 only, CPU, no GPU.** BLAS at 4 threads and `IMPUTER_THREADS` 4, which are E208's downstream setting and
  E203's. Eight lanes, so 32 of the 64 cores, leaving room for E228's cells moved here and the other new studies.
- **First three units alone:** one per table shape. They ran once in the review's scratch run (Notes); they run
  alone again here so that a failure in the study's own directory shows before the lanes start. They are the cheapest unit (the
  last line of `--units`), `credit-g_60nan` 5311 (mixed) and `kr-vs-kp_60nan` 5311 (all categorical), run
  together. Each log must end in `DONE`. Then the other 63 run on 8 lanes, dearest first (a finished unit prints
  `SKIP`):

  ```bash
  cd /scratch/diogoneiss/TRIDENT && export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 IMPUTER_THREADS=4
  OUT=/scratch/diogoneiss/trident-2026-12-14-strong-utility-h; mkdir -p $OUT/logs
  uv run --python 3.11 python -B scripts/experiments/strong_utility_h_run.py --units | xargs -P 8 -L 1 sh -c \
    'uv run --python 3.11 python -B scripts/experiments/strong_utility_h_run.py run "$0" "$1" > '"$OUT"'/logs/"$0"_s"$1".log 2>&1'
  ```

- **Cost: about 20 to 40 min**, under the 1 to 2 h in the user's list. It is mostly the 15 `spambase` units'
  missForest fits.
  - **Timed fills (Notes; fill step only, no learner and no score):** missForest on the five folds of
    `spambase_80nan` took 217 s, `kr-vs-kp_80nan` 117 s and `credit-g_60nan` 78 s. The three linear imputers took 6
    to 9 s.
  - **Whole units (the review's scratch run, Notes):** `kc2_probit_60nan` 66 s, `credit-g_60nan` 85 s and
    `kr-vs-kp_60nan` 167 s, three in parallel. No whole `spambase` unit was timed.
  - **The sum:** about 140 to 170 lane-minutes for the 66 units, spread over 8 lanes. The dearest unit
    (`spambase`) is about 4 to 7 min.
- **Cost stop:** if the fits run past twice the upper estimate, the lanes stop between units and the user is asked,
  with no score.

## Fallback

A unit that fails is rerun from the start, with a dated note. It leaves only a `.part` file, which is moved aside.
A unit stopped by the category check stops the same way on a rerun, since the fits are deterministic: it goes to the
user with no score, and nothing is changed without their word.
Nothing else changes after the first fit. If medusa1 stops, the study waits with a dated note.

## Notes

- **2026-12-14 01:10 GMT-3, before the commit (no score).**
  - mypy strict is clean on the runner.
  - `--selftest` passes. It covers the tier rule as a truth table; the real missForest and linear fits on fabricated
    all-numerical, mixed and all-categorical tables, which fill every cell and score 140 rows; a fake imputer
    returning the truth, or H's fill, through the fill path, which scores the truth's or H's rows exactly; and a fill
    off the column's categories, refused. On fabricated rows for the 66 units it checks the check, the reproduction
    count, the calls leads/trails/neither and one reversal where built, the anchor, the lines without `biodeg` (165,
    75 and 45 pairs), and the refusal of a second host, unset threads, a short unit and a duplicated one.
  - `--inputs` on E208's state: exit 0, "E208 inputs: 66 of 66 units, each one finished H run (loss/none in
    hyperparameters.json) with its selection and cells files; on every fold the test cells, truth and H's fill equal
    H's own ledger and cover exactly the fold's gaps, and H's categorical fills are categories of their column;
    3457035 test cells in all".
  - **Fill step timed, seed 5311, no learner and no score.** A scratch script called `unit` and the two fitters
    exactly as `fills` does, with threads 4. Three units ran in parallel beside other work:
    missForest `spambase_80nan` 217 s, `kr-vs-kp_80nan` 117 s, `credit-g_60nan` 78 s; linear 8, 9 and 6 s. The
    imputer names were `missforest`, `condexp`, `ice` and `softimpute`. Every categorical fill was a category of
    its column. Nothing was written under E208's state (`find -newermt '2026-12-14 00:40'` on it is empty)
    or under the study's.
- **2026-12-14 01:22 GMT-3, review before the commit (no score).** mypy strict clean, `--selftest` passed again,
  `--inputs` gave the same line as above, and the frozen list equals the runner's `scripts.experiments` imports.
  `run` refused unset BLAS threads, `IMPUTER_THREADS=8` and `HYBRID_UTILITY_SMOKE`, each before any fit. Then the
  three first units (`kc2_probit_60nan` 7457, `credit-g_60nan` 5311, `kr-vs-kp_60nan` 5311) ran end to end at
  threads 4 into a scratch directory (`STRONG_UTILITY_H_OUT`), between 01:15 and 01:20 GMT-3. Each log ended in `DONE`
  with no traceback, and a second `run` printed `SKIP`. Each file had 140 rows with the seven methods, finite values,
  host `medusa` and threads 4/4/4. Its naive, H and truth rows equalled E208's exactly on both measures: 60 of 60 per
  unit. Only these counts were printed. The three files were deleted unread, and nothing under E208's state changed.
  The in-study first step below repeats them.
- **2026-12-14 01:25 GMT-3, the drafts' open questions, closed by the lead at the commit** (the user is away until
  about 09:00 GMT-3, "ok, rode as coisas ao longo da madrugada"): the study runs without K or KC (they do not exist
  for E208's trainings); `biodeg` stays in the calls with the lines without it beside; a miss in the reproduction of
  E208's naive, H and truth rows is noted and does not stop the read; the expectation is the lead's as written. All
  four are listed for the user's review in the morning report.

## Outcome (2026-12-14 01:52 GMT-3, read once on medusa1): H leads the strong tier under all three mechanisms

66 of 66 units fitted between 01:24 and 01:52 GMT-3 (the first three alone, then eight lanes), every log `DONE`, no
traceback. `--check` passed (9,240 rows, pairs 180/90/60, host `medusa`, threads 4/4/4; E208's naive, H and truth
rows reproduced 3,960 of 3,960, largest difference 0.0). `git diff --stat 91ff3ad HEAD` on the frozen paths empty.
`--tally`, exit 0; the unedited printout is `/scratch/diogoneiss/trident-2026-12-14-strong-utility-h/tally.txt`.

- **Primary, H − imputer by PR AUC (`complete`):**

  | mechanism | missForest | condexp | SoftImpute | ICE | call |
  |---|---|---|---|---|---|
  | MCAR (180 pairs) | +0.0043 higher | +0.0048 higher | +0.0171 higher | +0.0166 higher | **leads** (4 of 4) |
  | MAR (90) | +0.0061 higher | +0.0408 higher | +0.0316 higher | +0.0143 higher | **leads** (4 of 4) |
  | MNAR (60) | −0.0049 [−0.0107, +0.0008] no verdict | +0.0388 higher | +0.0521 higher | +0.0367 higher | **leads** (3 of 4) |

- **Macro-F1 beside:** no reversal. Two pairs carry a call on one measure only: MCAR missForest (PR AUC higher,
  macro-F1 no verdict) and MNAR missForest (PR AUC no verdict, macro-F1 lower, −0.0097 [−0.0180, −0.0015]).
- **`own` learners beside:** MCAR and MAR missForest and MCAR condexp lose their verdict; the rest stay higher.
- **Without `biodeg` beside:** the same twelve calls.
- **Levels (PR AUC):** H 0.7589 / 0.8134 / 0.7798, missForest 0.7546 / 0.8073 / 0.7847 (MCAR / MAR / MNAR). E203's
  anchor holds (truth highest, naive lowest).

**Reading (the rule's "leads").** E203's lead of TRIDENT's fill over the four strong imputers, each separately and
without TabPFN, is also found at H on E208's trainings and seeds, with the same pattern: 4 of 4 under MCAR and MAR,
3 of 4 under MNAR with no verdict against missForest. A sentence on H's downstream use against them may be stated
at H, naming this study. Under MNAR against missForest it stays without a verdict on PR AUC, and macro-F1 there puts
H lower: a sentence there names its measure. No default and no ADR change.

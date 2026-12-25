# 140: B2 with 4 encoder layers, on tables it was not picked on (E274)

- **Status:** registered 2026-12-25 GMT-3, before any run. The user asked for work to keep the cluster busy until 13:00; this is E254's open point.
- **Why:** in E254 `LAYERS=4` led B2 on `dist_score` and `sw_score` on `pendigits` and `letter`, a lead picked on scores already read, "needing its own confirmation".
- **Disclosed:** B2's scores on all of these variants were read (E237, E262). `LAYERS=4` ran on none of them with B2's configuration; the per-table searches of v1 did vary `LAYERS` on Block 1's tables.

## Design

- **Arms:** `configs/b2.json` with `LAYERS=4`, against B2's own runs (`e262-b2`, `e237-b1-b2`). Nothing else changes.
- **Variants:** X37's eight tables at MCAR 20 to 80nan (32 variants, 96 runs) and Block 1's twelve at MCAR 60 and 80nan (24, 72 runs). Seeds 7001 to 7003.
- **Reference:** B2 itself again on `diabetes_60nan`, seed 7001, on the cluster; its five folds must give the recorded scores.
- **Test, each set apart:** each table's mean relative gap over its rates (`e236_read.across`; written "median" until 2026-12-25 02:07 GMT-3, corrected before any run), two-sided Wilcoxon over tables, for `sw_score` and `dist_score`, Holm over the two.
- **Confirmed:** `sw_score` favours 4 layers on both sets, and `impute_score` is worse on at most 3 of the 56 variants (Nadeau–Bengio at 1/4). **Refuted:** `sw_score` favours B2 on either set. Otherwise **open**.
- **Beside:** MAE, macro-F1, training time.
- **Read once,** when every run is whole or FAILED. A change of B2's configuration would still need its own decision and an ADR.

## Amendment, 2026-12-25 08:25 GMT-3, before any score was read

An independent review of the reader (`scripts/explore/e274_read.py`) found cases this ticket left open:

- **"Favours"** is Holm p < 0.05 over `sw_score` and `dist_score` within a set. Only `sw_score` enters the verdict.
- **A variant left out** may be a worse one, so it counts against the "at most 3 of the 56".
- **A missing table** leaves the verdict open, but does not hide a refutation from the other set.
- **The reference** must give B2's recorded `impute/*` scores at rel 1e-6, or nothing is read.
- **State of the data:** the runs are under way. No score opened.

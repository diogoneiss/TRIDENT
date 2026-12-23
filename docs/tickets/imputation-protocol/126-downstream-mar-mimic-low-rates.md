# The short downstream reading on MAR, MIMIC transplants and MCAR 20/40nan (E252; X36; pre-registered 2026-12-23 GMT-3)

Written and committed before any unit ran. It extends E238's Front 2 ([120](120-baselines-and-downstream.md)), which read 60 and 80nan and `probit_60nan`.
**Descriptive, no call.** No training of B2; CPU on medusa1.

- **The user's go (2026-12-23), verbatim excerpt:** "`X36` completo (sem treino): estender `scripts/explore/e238_downstream.py` (LR, MLP, RF + KMeans
  ARI) e rodar nesta ordem de prioridade".
- **Units (variant × seed 7001–7003, five folds), in this order:**
  1. MAR: `marf_60nan` on `pendigits`, `letter`, `vehicle`, `biodeg`, 12 units;
  2. MIMIC: `tmatch_20nan` on the three donor tables, 9 units;
  3. MCAR 20 and 40nan on Block 1's 12 tables and Block 2's 4: **96 units**. The message says 192, which is these 96 counted once for each of
     E238's two CSV stages, or all four rates; 60 and 80nan were read in E238 and are not run again. The user can correct this.
- **Protocol, E238's:** readers (logistic regression, MLP, random forest; macro-F1 and PR-AUC) and KMeans (ARI against the partition of the true
  test fold) are fitted on the fold's clean training rows and scored on the test fold as each method filled it. Methods: truth, mean/mode,
  kNN-10, HGB, missForest, ICE, B2, TabPFN v2, MaCoDE, and ReMasker on numerical tables (not on MIMIC, as in E238).
- **Gate:** every fill must reproduce its recorded `impute_score`; a unit that fails stops and is reported.
- **Read once, when all 117 units have ended:** per reader and measure, the median gap between B2 and each method and the better / none / worse
  tally by Nadeau–Bengio at 1/4, 2/7 beside; by group (MAR, MIMIC, 20nan, 40nan).
- **Disclosure:** the fidelity scores of every fill here have been read.

## Amendment 2026-12-23 02:49 GMT-3, before any unit ran

- **Rows:** "clean training rows" above means E238's: the readers and KMeans are fitted on every row outside the test fold, training and validation.
- **Gate:** TabPFN v2, ReMasker and MaCoDE are checked against the CSV written with the same fills, as in E238; the classics against B2's run.
- **If a unit stops at the gate (agent's choice):** it is named and left out, and the other units are read.
- **Order:** within a group the dearest tables go first; the ticket's three groups keep their order.

## Outcome

(open)

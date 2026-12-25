# 142: would another draw of the gaps change the order? (E276)

- **Status:** registered 2026-12-25 GMT-3, before any item ran. The user approved proposal 4 of `docs/exploration/2026-12-25-next-experiments.md`.
- **Why:** every variant of Block 1 is one draw of the gaps. The article's intervals cover folds and seeds, not that draw, and it says so as a limitation.
- **Disclosed:** B2's, v3.5's, HGB's and missForest's scores on draw 1 were read (E237, E238, E263, E270). Nothing was run on draws 2 and 3.
- **Change to the proposal:** three seeds, not one. B2's cells take about 14 minutes here, so each new draw can repeat draw 1's reading in full. About 10 GPU-hours.

## Design

- **Variants:** Block 1's 12 tables at 60nan, under MCAR (`_d2`, `_d3`) and MAR (`_marfd2`, `_marfd3`): 48. Draw 1 is the shipped `_60nan` and `_marf_60nan`.
- **Generators:** `datasets/generate_mcar_draws.py` and `generate_mar_draws.py`. Each first made all of draw 1 again, equal to the shipped files cell for cell, and then changed only the seed. A MAR draw also picks its driver columns again, so it is a new instance of the mechanism, not only of the gaps. Every MAR draw passed the family's manipulation check.
- **Methods:** B2 (`cell.py`, 144 cells), whose runs also fit and score HGB and missForest; TabPFN v3.5 as in E270 (144 items). Seeds 7001 to 7003, the same folds as draw 1.
- **Gate:** v3.5's CSVs must carry the B2 runs' mean/mode scores within 1e-6.

## Rules

- **Lines:** B2 against v3.5, HGB and missForest, under MCAR and MAR. `impute_score` is primary (6 lines), `sw_score` secondary (6 lines).
- **Per line and draw:** the median over the 12 tables of B2's relative gap, the Nadeau-Bengio tally at 1/4 (better / none / worse), E236's tally word, and the two-sided Wilcoxon p over tables, uncorrected.
- **A line is open** when draw 1's Wilcoxon p is 0.05 or more. It is reported and cannot change.
- **A line that is not open *holds*** when draws 2 and 3 both keep the sign of draw 1's median gap, and the tally word never goes from *supported* to *refuted* or back. Otherwise it *changes*.
- **The order does not depend on the draw** when every primary line that is not open holds. If all six are open, there is no answer.
- **Beside, no call:** the tables that go from better to worse between draws; for each line, the spread of a table's gap between the three draws (seeds averaged) against its spread between the three seeds (on draw 1); `dist_score`, MAE and macro-F1.
- **An item FAILED or missing** takes its table out of that mechanism, in all three draws. Fewer than 11 tables: that mechanism's lines are not evaluable.
- **Read once,** when every item is whole or FAILED, with a reader committed before any score is opened.

## Expected

Every primary line that is not open holds. The spread between draws is larger than between seeds.

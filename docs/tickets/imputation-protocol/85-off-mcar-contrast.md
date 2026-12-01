# On fresh seeds, is MAR's effect on the fill's standing lower on `kr-vs-kp`'s first gap draw than on its later draws? (E196, T74; pre-registered 2026-11-30 22:34 GMT-3)

## Why

E192 ([ticket 81](81-off-mcar-utility.md)) read one gap draw of `kr-vs-kp`'s MAR variants and called "MAR lowers
the downstream standing of the default's fill against the gaps left missing" (D = −0.0068, fragile). E193
([ticket 82](82-off-mcar-draws.md)) read three new draws on other seeds and found the opposite sign (+0.0071,
fragile). E194 ([ticket 83](83-off-mcar-reseed.md)) put the first draw on E193's seeds: equivalent within 0.01, the
draw and the seeds unseparated. Beside, without a call, it printed the first draw minus the other three on those
seeds and folds: −0.0114 [−0.0163, −0.0065], the corrected interval ending at zero.

That contrast was not registered as a test, and draw 1 was singled out because E192 happened to read it first.
This study tests it: all four draws on seeds nothing has run.

The user's go: 2026-11-30, "Rode 1 2 e 3", to my proposal of the same day (study 3: the draw contrast, 72 cells,
about 7.5 h). I had recommended closing this thread instead.

- **Hypothesis:** D of draw 1 is lower than D of draws 2 to 4 on the same seeds and test folds.
- **Expectation, written before the first cell:** the contrast keeps its sign and shrinks; I do not expect
  "confirmed" by the rule below.

## Design and rule (fixed before the first cell)

- **Cells:** the default (arm `K`) on the 24 variants (draw 1: `kr-vs-kp_marf_<pp>nan` and
  `kr-vs-kp_marfctl_<pp>nan`, E192's files; draws 2 to 4: `kr-vs-kp_marfd<k>_<pp>nan` and
  `kr-vs-kp_marfctld<k>_<pp>nan`, E193's files; 20, 40 and 60nan) × seeds 4409/8243/4673: 72 runs on gorgona8,
  four at a time, about 7.5 h. The seeds appear in no store parameter, document, script or state directory (checked
  by script on this date).
- **Configuration:** each cell trains with the configuration E192 used at its level; a control is pinned to its MAR
  sibling's. `off_mcar_contrast_run.py --check` passed before this commit; `--gate` checks the same from the
  finished runs and the read refuses a failed gate.
- **Measure:** E192's. Per variant, seed and fold, the macro-F1 of a forest fitted on the table's own rows with the
  default's fill (`K`) and with the gaps left missing; D = [F1(K) − F1(missing)] under MAR minus the same under the
  matched control, each side the mean over its pairs per (seed, fold).
- **Primary:** C = D(draw 1) − D(draws 2 to 4), 15 replicates (seed, fold), all 24 variants on the same test folds
  per seed (asserted). By `report_common.verdict` with a margin of 0.01 macro-F1:
  - **confirmed** when the plain 95% t interval of C lies below zero and every seed's mean is negative;
  - **reversed** when it lies above zero and every seed's mean is positive;
  - **not confirmed, equivalent** when neither holds and the interval lies within ±0.01;
  - **not settled** otherwise.
  - The corrected interval is printed beside and "fragile" is added when it includes zero; "beyond the margin" when
    the plain interval lies wholly outside ±0.01.
- **Secondary, same rule, no study-level call:** each draw's own D, draws 2 to 4 together and all four together.
- **Beside, no role:** draw 1 against each later draw; the forest's means per draw and mechanism; the primary's
  contrast with logistic regression; the imputation side (the decoder against the bar's best per variant).
- **What it can say.** "Confirmed" is about these four fixed draws: the gap draw changes how MAR moves the fill's
  standing on this table, so E192's call belonged to its draw. It is not a claim about MAR. Any other result leaves
  E194's printed contrast as a difference seen once, after the fact.
- **What it cannot say:** one table, one mechanism family, three seeds; nothing about a cause in draw 1.
- **Prior cells are not pooled.** E193's and E194's cells (other seeds) are read by `--prior` only, to check that
  this reader reproduces E194's printed −0.0114 from them; it does (printout below).
- **Scheduling, stated in advance:** the queues may be stopped between cells (the queue's STOP file) to let E197's
  cells through the GPU and relaunched after; a relaunch resumes at the next unfinished cell. No cell's score is
  read before all 72 are done.
- **What follows:** no default change and no ADR either way.
- **Read once, with all 72 runs done:** `off_mcar_contrast.py --jobs` lists the cells to compute (`run <variant>
  <seed>`, CPU), then `--tally`, which refuses a partial set, a failed gate or a stale cell.

## Before the first cell (by script)

- `--selftest`: passed (confirmed, reversed, equivalent on fabricated cells; a variant on other test folds is
  refused).
- `--prior`: `-0.0114 [-0.0163, -0.0065] (NB [-0.0228, -0.0000]), by seed -0.0126, -0.0057, -0.0159`.
- `--check`: all 12 pairs train with one configuration each; every cell resolves to E192's configuration at its
  level.

## Note (2026-12-01 00:41 GMT-3): the queues were stopped and relaunched, as stated in advance

The four queues launched at 22:34 GMT-3 on 2026-11-30 were stopped by the STOP file after their first cells
(the queues exited between 23:29 and 23:37 GMT-3, four cells done) and relaunched at 00:39 GMT-3 on 2026-12-01,
when E195's cells had ended and the load allowed it, without waiting for E197's last cells. They resume at the
unfinished cells. No score of this study has been read.

## Outcome

Not read yet.

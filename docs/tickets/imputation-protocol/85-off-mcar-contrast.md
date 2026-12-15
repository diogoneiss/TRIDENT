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

## Outcome (read once 2026-12-01 08:24 GMT-3; written 2026-12-01 08:26 GMT-3)

**Correction of 2026-12-01 08:29 GMT-3** (wording only; the call and every number of the read stand). As first written at 08:26 GMT-3 this Outcome (a) said draw 4's rows of forest means are "higher throughout": they are higher only in the columns where gaps are present (`missing`, `naive`, `K` and their flagged versions); `truth` is 0.9905 on every draw and draw 4's `truth+ind` under MAR, 0.9692, is the lowest of the four. E193's printout shows the same level for draw 4 on its seeds (missing 0.9107 and 0.8980); still unexamined. (b) said the pre-read checks printed "exit codes only" at 02:34 and "counts and exit codes only" at 08:24 under "every output discarded": at both times the gate's two count lines, a count of variants and the exit codes were seen, and no score was printed. (c) left two lookups out of "after the read": a grep of tickets 81 to 83 for the `nan` lines and `kr-vs-kp`'s column count. (d) said the contrast's size "is smaller" than E194's: smaller by 0.0017, untested.

**Not settled.** C = D(draw 1) − D(draws 2 to 4) = −0.0097 [−0.0183, −0.0011] over the 15 replicates, by seed
−0.0137, +0.0024, −0.0178. The plain interval lies below zero, but one seed of three is positive, so the rule does
not call "confirmed"; the interval is not within ±0.01, so it does not call "equivalent" either. The corrected
interval is [−0.0295, +0.0101] and includes zero.

By this ticket's "what it can say", E194's printed contrast stays a difference seen once, after the fact: this
study neither confirms it by rule nor shows the draws equivalent. Side by side and without a test (other seeds and
folds), the estimate has E194's sign and is slightly smaller in size (−0.0097 here, −0.0114 there).

**The expectation held as written:** the sign held, the size is smaller, and the rule did not call "confirmed".

### Secondary, no study-level call (each line is the rule's own label)

- Draw 1's own D: −0.0051 [−0.0138, +0.0035], by seed −0.0093, +0.0046, −0.0108: not settled. E192's call on this
  draw ("MAR lowers the fill's standing") is not repeated by rule on these seeds.
- Draw 2: +0.0081 [−0.0000, +0.0163], not settled. Draw 3: +0.0000 [−0.0055, +0.0056], equivalent within 0.01.
  Draw 4: +0.0055 [+0.0004, +0.0106], every seed positive: "MAR raises the fill's standing", fragile.
- Draws 2 to 4 together: +0.0045 [+0.0016, +0.0075], every seed positive: "MAR raises the fill's standing",
  fragile (corrected [−0.0023, +0.0114]); the plain interval lies within ±0.01. E193's sign on the same three
  draws (+0.0071 there, other seeds), again fragile.
- All four draws together: +0.0021 [−0.0013, +0.0055], equivalent within 0.01; the corrected interval
  [−0.0057, +0.0099] also lies within ±0.01.

### Beside, no role

- Draw 1 against each later draw: minus draw 2, −0.0133 [−0.0265, −0.0000], not settled; minus draw 3, −0.0052
  [−0.0156, +0.0052], not settled; minus draw 4, −0.0106 [−0.0165, −0.0046], every seed negative, which the rule
  labels "confirmed" (the label's text names draws 2 to 4; this line is draw 4 alone), fragile. Three contrasts,
  unadjusted, no study role.
- The forest's means: in each of the eight draw and mechanism rows the fill (`K`) is below the gaps left missing
  (means, no test). Draw 4's rows are higher throughout (missing 0.9101 and 0.8997, against 0.8259 to 0.8394 on
  the other draws); why was not examined.
- Logistic regression, the primary's contrast: −0.0031 [−0.0126, +0.0065], not settled.
- The imputation side: the decoder is better than the bar's best on 9 of 12 MAR variants and on 9 of 12 controls,
  no difference on 3 and 3, worse on none; the six "none" are all at 20nan.

### What this does not say

- Not "the draws are the same": the primary's plain interval reaches −0.0183, beyond the margin, so no equivalence
  is called.
- Not "draw 1 differs from the later draws": one seed of three has the other sign and the corrected interval
  includes zero.
- Nothing about MAR in general, about a cause in draw 1, or beyond one table, four fixed draws and three seeds.
- No default change and no ADR, as stated before the first cell.

### Run record

- **Runs:** 72 of 72, no failed cell. The queues started at 22:34 GMT-3 on 2026-11-30, were stopped after four
  cells and relaunched at 00:39 GMT-3 on 2026-12-01 (the note above); the last cell ended at 08:24 GMT-3.
- **CPU cells:** computed one at a time by a loop as each run finished (`--jobs`, then `run <variant> <seed>`,
  with `OMP_NUM_THREADS=4`), the first at 00:46 and the last at 08:20 GMT-3, their logs unopened, no failure. The
  read's own check passed: every cell's file is newer than its run's last fold ledger.
- **Checks with every output discarded, before the read:**
  - 02:34 GMT-3, with 16 runs done, after E197's reader had crashed on its summary line: `--gate` and the tally's
    imputation tail and stale check on 5 finished variants; exit codes only.
  - 08:24:29 to 08:24:50 GMT-3, with the 72 runs done: `--jobs` (empty), `--gate` (72 cells, 0 failures), the
    stale check on all 72 (none stale), `report()` on the 72 cells' real keys with fabricated scores, the
    imputation tail on all 24 variants, and `--selftest`. Counts and exit codes only were printed.
  - No score of this study was seen before the read.
- **The read:** 08:24:56 GMT-3, exit 0, nothing on stderr, the output opened once. It is below, whole.
- **After the read:** the times above, from `progress.log` and file listings.
- **Not examined:** the `nan` printed for the mean fill's `rmse_num_z` on every imputation line (E192's to E194's
  printouts show the same for this table).

### The read, unedited

```
gate: 72 finished cells with a finished sibling checked, 0 failures
gate: 72 finished cells checked against E192's hyperparameters
## E196: macro-F1 of a forest fitted on each table's own rows; 24 variants of kr-vs-kp (four gap draws of marf and its control marfctl at 20/40/60nan), seeds 4409/8243/4673; 72 cells, all on the same test folds per seed

### Primary: D of draw 1 minus D of draws 2 to 4, where D = [F1(K) − F1(missing)] under MAR minus the same under the control, each side the mean over its pairs per (seed, fold); 15 replicates; plain 95% t interval with every seed agreeing in sign, margin 0.01 (NB: corrected)
- -0.0097 [-0.0183, -0.0011] (NB [-0.0295, +0.0101]), by seed -0.0137, +0.0024, -0.0178 -> not settled
E196: not settled

### Secondary, no study-level call: each draw's own D by the same rule, and the four draws together (twelve pairs)
- draw 1: -0.0051 [-0.0138, +0.0035] (NB [-0.0250, +0.0148]), by seed -0.0093, +0.0046, -0.0108 -> not settled
- draw 2: +0.0081 [-0.0000, +0.0163] (NB [-0.0106, +0.0268]), by seed +0.0139, -0.0016, +0.0121 -> not settled
- draw 3: +0.0000 [-0.0055, +0.0056] (NB [-0.0126, +0.0127]), by seed -0.0027, +0.0006, +0.0022 -> equivalent within 0.01
- draw 4: +0.0055 [+0.0004, +0.0106] (NB [-0.0063, +0.0172]), by seed +0.0022, +0.0074, +0.0067 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- draws 2 to 4: +0.0045 [+0.0016, +0.0075] (NB [-0.0023, +0.0114]), by seed +0.0045, +0.0022, +0.0070 -> MAR raises the fill's standing (fragile: the corrected interval includes 0)
- all four draws: +0.0021 [-0.0013, +0.0055] (NB [-0.0057, +0.0099]), by seed +0.0010, +0.0028, +0.0026 -> equivalent within 0.01

### Beside: the contrast of draw 1 against each later draw, the same rule, no study role
- draw 1 minus draw 2: -0.0133 [-0.0265, -0.0000] (NB [-0.0437, +0.0171]), by seed -0.0231, +0.0062, -0.0229 -> not settled
- draw 1 minus draw 3: -0.0052 [-0.0156, +0.0052] (NB [-0.0291, +0.0187]), by seed -0.0066, +0.0040, -0.0129 -> not settled
- draw 1 minus draw 4: -0.0106 [-0.0165, -0.0046] (NB [-0.0243, +0.0031]), by seed -0.0114, -0.0028, -0.0175 -> confirmed: MAR's effect on the fill's standing is lower on draw 1 than on draws 2 to 4 (fragile: the corrected interval includes 0)

### Beside: the forest's mean macro-F1 per draw and mechanism (three levels, three seeds, five folds)
- draw 1 marf: missing 0.8394, naive 0.8214, K 0.8155, truth 0.9905, naive+ind 0.8325, K+ind 0.8376, truth+ind 0.9714
- draw 1 marfctl: missing 0.8336, naive 0.8153, K 0.8149, truth 0.9905, naive+ind 0.8264, K+ind 0.8354, truth+ind 0.9722
- draw 2 marf: missing 0.8265, naive 0.8026, K 0.8097, truth 0.9905, naive+ind 0.8212, K+ind 0.8291, truth+ind 0.9713
- draw 2 marfctl: missing 0.8362, naive 0.8025, K 0.8113, truth 0.9905, naive+ind 0.8275, K+ind 0.8358, truth+ind 0.9736
- draw 3 marf: missing 0.8259, naive 0.7960, K 0.8026, truth 0.9905, naive+ind 0.8172, K+ind 0.8269, truth+ind 0.9731
- draw 3 marfctl: missing 0.8336, naive 0.8038, K 0.8103, truth 0.9905, naive+ind 0.8229, K+ind 0.8301, truth+ind 0.9731
- draw 4 marf: missing 0.9101, naive 0.9074, K 0.9031, truth 0.9905, naive+ind 0.9065, K+ind 0.9075, truth+ind 0.9692
- draw 4 marfctl: missing 0.8997, naive 0.8917, K 0.8872, truth 0.9905, naive+ind 0.8954, K+ind 0.8954, truth+ind 0.9728

### Beside: logistic regression fitted on each table's own rows, the primary's contrast, the same rule
- -0.0031 [-0.0126, +0.0065] (NB [-0.0249, +0.0188]), by seed -0.0034, -0.0034, -0.0023 -> not settled

### Beside, the imputation side: K's induced impute_score minus the bar's best baseline, 15 fold pairs, margin 1% of the bar
- kr-vs-kp_marf_20nan: decoder 0.5813, bar's best 0.5918 (['hgb', 'lgbm']): -0.0105 [-0.0312, +0.0102], by seed -0.0141, -0.0091, -0.0083 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctl_20nan: decoder 0.5712, bar's best 0.5828 (['hgb', 'lgbm']): -0.0116 [-0.0226, -0.0006], by seed -0.0179, -0.0036, -0.0134 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marf_40nan: decoder 0.6693, bar's best 0.6919 (['lgbm']): -0.0226 [-0.0351, -0.0101], by seed -0.0346, -0.0138, -0.0193 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctl_40nan: decoder 0.6639, bar's best 0.6895 (['lgbm']): -0.0256 [-0.0379, -0.0134], by seed -0.0103, -0.0369, -0.0297 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marf_60nan: decoder 0.7364, bar's best 0.7864 (['hgb', 'lgbm']): -0.0501 [-0.0561, -0.0440], by seed -0.0472, -0.0520, -0.0511 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctl_60nan: decoder 0.7426, bar's best 0.7960 (['hgb', 'lgbm']): -0.0534 [-0.0585, -0.0483], by seed -0.0535, -0.0539, -0.0527 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd2_20nan: decoder 0.6251, bar's best 0.6236 (['hgb', 'lgbm']): +0.0015 [-0.0133, +0.0163], by seed -0.0004, +0.0032, +0.0017 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld2_20nan: decoder 0.5919, bar's best 0.5984 (['lgbm']): -0.0065 [-0.0173, +0.0043], by seed -0.0204, -0.0020, +0.0029 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd2_40nan: decoder 0.6875, bar's best 0.7024 (['hgb', 'lgbm']): -0.0148 [-0.0223, -0.0074], by seed -0.0261, -0.0092, -0.0092 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld2_40nan: decoder 0.6671, bar's best 0.7109 (['lgbm']): -0.0438 [-0.0551, -0.0324], by seed -0.0375, -0.0495, -0.0443 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd2_60nan: decoder 0.7768, bar's best 0.8177 (['hgb', 'lgbm']): -0.0410 [-0.0499, -0.0320], by seed -0.0499, -0.0343, -0.0387 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld2_60nan: decoder 0.7623, bar's best 0.7992 (['lgbm']): -0.0369 [-0.0446, -0.0291], by seed -0.0437, -0.0322, -0.0347 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd3_20nan: decoder 0.5959, bar's best 0.6005 (['hgb']): -0.0046 [-0.0222, +0.0130], by seed +0.0019, +0.0011, -0.0169 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld3_20nan: decoder 0.6210, bar's best 0.6228 (['hgb', 'lgbm']): -0.0018 [-0.0179, +0.0144], by seed +0.0088, -0.0062, -0.0079 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd3_40nan: decoder 0.6896, bar's best 0.7169 (['lgbm']): -0.0273 [-0.0378, -0.0167], by seed -0.0327, -0.0201, -0.0290 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld3_40nan: decoder 0.6898, bar's best 0.7179 (['lgbm']): -0.0281 [-0.0393, -0.0169], by seed -0.0244, -0.0278, -0.0322 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd3_60nan: decoder 0.7909, bar's best 0.8205 (['hgb', 'lgbm']): -0.0297 [-0.0406, -0.0188], by seed -0.0207, -0.0403, -0.0280 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld3_60nan: decoder 0.7906, bar's best 0.8217 (['hgb', 'lgbm']): -0.0310 [-0.0407, -0.0213], by seed -0.0437, -0.0259, -0.0235 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd4_20nan: decoder 0.5594, bar's best 0.5724 (['hgb']): -0.0130 [-0.0223, -0.0037], by seed -0.0055, -0.0255, -0.0081 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld4_20nan: decoder 0.5906, bar's best 0.6025 (['hgb', 'lgbm']): -0.0119 [-0.0270, +0.0032], by seed -0.0085, -0.0094, -0.0178 -> none; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd4_40nan: decoder 0.6546, bar's best 0.6855 (['hgb', 'lgbm']): -0.0309 [-0.0406, -0.0213], by seed -0.0294, -0.0341, -0.0293 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld4_40nan: decoder 0.6503, bar's best 0.6851 (['lgbm']): -0.0348 [-0.0438, -0.0258], by seed -0.0305, -0.0375, -0.0364 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfd4_60nan: decoder 0.7507, bar's best 0.7828 (['lgbm']): -0.0321 [-0.0434, -0.0207], by seed -0.0402, -0.0142, -0.0417 -> better; mean fill's rmse_num_z at most nan in a fold
- kr-vs-kp_marfctld4_60nan: decoder 0.7582, bar's best 0.8013 (['lgbm']): -0.0431 [-0.0519, -0.0344], by seed -0.0421, -0.0518, -0.0355 -> better; mean fill's rmse_num_z at most nan in a fold
marf: better 9 / no difference 3 / worse 0 (fold-pair t, seed agreement)
marfctl: better 9 / no difference 3 / worse 0 (fold-pair t, seed agreement)
```

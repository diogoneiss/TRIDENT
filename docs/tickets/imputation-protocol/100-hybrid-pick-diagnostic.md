# Where does the deployable hybrid lose to TabPFN: the validation pick, the rule's objective, or neither? (E213; pre-registered 2026-12-08 17:26 GMT-3)

This ticket was written and committed before the read. **Descriptive: every outcome it reads from was already read**
(E174, E201, E211). No call, no rule, no ADR change follows.

- **Why:** ADR 0031 decision 6's hybrid (`table_tabpfn`: H and TabPFN v2 blended per table by E89's `table` rule, one
  numerical weight from the grid 0/0.25/0.5/0.75/1 and one categorical pick, model or TabPFN, chosen on hidden observed
  validation cells) was worse than TabPFN on `credit-g_80nan` in E174 ([67](67-hybrid-thesis-seeds.md)), on
  `tic-tac-toe_20nan`, `cmc_80nan`, `splice_20nan` in E201 ([90](90-new-tables-hybrid.md)), and on `tic-tac-toe_60nan`,
  `tic-tac-toe_80nan`, `splice_20nan`, `cmc_60nan` in E211 ([98](98-categorical-hybrid.md), "repeats"). The rule's
  choices include TabPFN itself (weight 0, pick TabPFN), so a loss to TabPFN is a choice that the test cells would not
  have made. This asks where that choice goes wrong.
- **The user's go (2026-12-08):** "2. Diagnóstico do híbrido" in the answer to my backlog proposals, then "vá" (after
  E212's launch).
- **Task:** T85 (new).
- **Code:** `scripts/experiments/hybrid_pick_diagnostic.py`, new; no existing module edited, no training. It reads the
  offline cells (`cells-mf`) of the three studies on gorgona8's `/scratch/diogoneiss` copies (E174 78 units, E201 144;
  E211's 48 copied by `rsync` from medusa1 on 2026-12-08). CPU, two threads.

## What it measures (fixed before the read)

Per fold, the table's (weight, pick) chosen three ways, each applied to the fold's test induced cells and scored by
`impute_score`:

- **a**, `table_rule` on the validation cells: the hybrid as it ran;
- **b**, the same `table_rule` on the test cells;
- **c**, the best of the 10 combinations (5 weights × 2 picks) by `impute_score` on the test cells (ties to a).

So `a − tabpfn = (a − b) + (b − c) + (c − tabpfn)`. `a − b` is the validation sample's part (the same rule, other
cells); `b − c` is the rule's objective against the score (pooled correct-label count and scaled squared error, not
`impute_score`); `c − tabpfn` is at most 0 by construction. `a − b` is split by kind: `a` with b's categorical pick,
and `a` with b's weight. Beside: the folds where a's and b's categorical picks (and weights) agree, shown "n/a" where
the table has no cells of that kind (`tic-tac-toe` and `splice` have no numerical cells; `pendigits`, `letter`,
`spambase` no categorical ones); ties on validation (a tie goes to the model); the validation margin in cells (TabPFN's
correct labels minus the model's) beside the categorical validation count; each side's label accuracy on the
validation cells minus on the test cells. The validation cells are observed cells hidden on top of the fold's gaps,
one group of five at a time, for H and TabPFN alike (`deployable_hybrid._selection_cells`, `hybrid_selection_rules.cells`),
so the validation set is more missing than the test's; if the two sides' accuracy shifts differ, the pick is biased
rather than noisy.

**Checks (no score), before the read:** every unit has five folds of both files and the counts are 78, 144, 48; on every
fold (1, model) reproduces H's score and (0, TabPFN) TabPFN's exactly; `a` equals `missforest_hybrid.both_sides`'s
`table_tabpfn`, and H and TabPFN its own, to the largest fold difference printed; c is at most a, b, TabPFN and H.

**Report:** per study a block, the loss variants first, then every other variant as the base rate, then the means of
the losses and of the rest. Fold rows to `/scratch2/diogoneiss/trident-2026-12-08-hybrid-pick-diagnostic`. Read once.

## What this is and is not (disclosures)

- **Outcomes seen.** Every study it reads was read, so this explains, it does not test. **Three separate blocks, no
  totals across studies**: E201 and E211 are never pooled, nor either with E174.
- **Confirmation tables.** `tic-tac-toe`, `splice`, `cmc` and E174's `biodeg` are confirmation tables: only the fixed
  counterfactuals above are computed on their cells, no search over other rules, thresholds or tie-breaks. A rule
  suggested by what this shows needs its own pre-registration on other cells, and whether to have one is the user's
  decision.
- **Fold scale.** Every number is a mean of 15 folds per variant, without interval or call.
- **Expectation, written before the read:** on the categorical losses most of `a − tabpfn` sits in `a − b` and in its
  categorical part (the validation pick differs from the test's), with ties or margins of a few cells; `b − c` small;
  on `credit-g_80nan` (mixed table) I do not know which part.

## Notes

- **2026-12-08 17:51 GMT-3, checks (no score).** `--checks` ran from about 17:27 GMT-3, before this ticket's commit
  (142ff3e), and wrote the fold rows to the output directory without printing any score; the rows were not opened.
  It printed: 78, 144 and 48 units with five folds; (1, model) equal to H and (0, TabPFN) equal to TabPFN on every fold;
  largest difference from `both_sides` 0.00e+00 in each study.

## Outcome (2026-12-08 18:21 GMT-3; read once at 18:19 GMT-3, 142ff3e, exit 0, stderr empty)

Descriptive, no call. Every count is per study; `splice_20nan` is a loss in both E201 and E211 and is counted in each.
The loss/rest split is the registered verdict at each study's read, not the mean here (E211's `cmc_80nan`, +0.0167,
sits in the rest).

1. **The rule's objective is not where it goes wrong.** `b − c` is +0.0000 on every loss variant and at most +0.0009
   on any variant of the three studies (E174 `kc2_80nan`): applied to the test cells, the rule's pooled correct count
   and scaled squared error pick what `impute_score` picks.
2. **What marks a loss is the lack of headroom, not a larger selection cost.** `c − tabpfn`, what the best of the 10
   choices gains over TabPFN on test, is −0.0014 on the losses against −0.0288 on the rest (E174), −0.0011 against
   −0.0084 (E201), −0.0002 against −0.0045 (E211): where the hybrid lost, TabPFN was already about the best choice on
   test, so any departure from it cost. `a − b` is positive almost everywhere, the rest included (+0.0064, +0.0049,
   +0.0070), because b is chosen on the cells it is scored on: it bounds the selection cost from above, it does not
   show a defect of the validation sample. On the losses it is larger (+0.0081, +0.0105, +0.0169) and covers the whole
   loss. This contrast is partly built in: the losses were selected as variants where the hybrid trailed TabPFN.
3. **On the categorical tables the cost is the categorical pick.** On `tic-tac-toe` and `splice` (no numerical
   cells) all of `a − b` is the pick; on `cmc` most of it (E201 `cmc_80nan` +0.0083 of +0.0102, E211 `cmc_60nan`
   +0.0112 of +0.0129). `credit-g_80nan` (E174) splits about evenly, +0.0038 pick and +0.0043 weight. On the losses,
   b picked the model on 0 of 15 folds (E174), 6 of 45 (E201), 0 of 60 (E211); a picked it on 5, 18 and 26. Median
   validation margins are a few cells (+0 to +15 over 173 to 15,325 categorical validation cells; −17 on E211
   `splice_20nan`). Ties are 0 to 2 per loss variant, so the tie rule is not the cause.
4. **Noise and bias are not separated by this design.** On every loss variant the model's validation-minus-test label
   accuracy shift is above TabPFN's (1 of 1, 3 of 3, 4 of 4), but that is expected from the selection alone: a variant
   where TabPFN won on test and the pick went to the model must show the model relatively better on validation. In
   the rest, a picked the model a little more often than b (66 against 59 folds, 44 against 29, 39 against 34), and
   the model's shift is above TabPFN's by more than 0.001 on 3 of 10, 7 of 13 and 6 of 12 variants with categorical
   cells, below on 1, 1 and 2, within 0.001 on 6, 5 and 4 (counted by script from the printed three-decimal columns
   after the read). A modest lean toward the model on validation cells. A candidate mechanism, not tested here: H's
   checkpoint (ADR 0015, and its calibration at 40 and 60nan) is chosen on the same validation rows the pick reads,
   while TabPFN is fit on the training split only.
5. **Not claimed:** weight agreement of a and b is low on several numerical tables (0 of 15 on `pendigits_20nan`,
   `mfeat-zernike_20nan`), with no direction in the printout. No replacement rule is proposed; one would need its own
   pre-registration on other cells and the user's go.

Printout (unedited):

```
E174: 78 units, 390 folds; (1, model) = H and (0, TabPFN) = TabPFN on every fold; largest difference from both_sides 0.00e+00
E201: 144 units, 720 folds; (1, model) = H and (0, TabPFN) = TabPFN on every fold; largest difference from both_sides 0.00e+00
E211: 48 units, 240 folds; (1, model) = H and (0, TabPFN) = TabPFN on every fold; largest difference from both_sides 0.00e+00

## E174 (26 variants, 390 folds; worse than TabPFN at its read: credit-g_80nan)
variant | a−tabpfn | a−b (validation) | b−c (rule's objective) | c−tabpfn | a−a[cat b] | a−a[num b] | pick a=b | weight a=b | ties | median margin / cat val | shift model / tabpfn
credit-g_80nan (loss) | +0.0068 | +0.0081 | +0.0000 | -0.0014 | +0.0038 | +0.0043 | 10/15 | 3/15 | 2 | +3 / 258 | -0.003 / -0.006
biodeg_20nan | -0.0438 | +0.0117 | +0.0000 | -0.0556 | +0.0000 | +0.0117 | n/a | 6/15 | 0 | n/a | n/a
biodeg_40nan | -0.0603 | +0.0048 | +0.0000 | -0.0651 | +0.0000 | +0.0048 | n/a | 5/15 | 0 | n/a | n/a
biodeg_80nan | -0.0021 | +0.0027 | +0.0000 | -0.0048 | +0.0000 | +0.0027 | n/a | 11/15 | 0 | n/a | n/a
credit-g_20nan | +0.0007 | +0.0107 | +0.0000 | -0.0100 | +0.0094 | +0.0013 | 8/15 | 3/15 | 0 | +2 / 1047 | -0.008 / -0.009
credit-g_40nan | +0.0006 | +0.0036 | +0.0000 | -0.0030 | +0.0024 | +0.0012 | 12/15 | 5/15 | 0 | +9 / 780 | +0.008 / +0.007
credit-g_60nan | +0.0015 | +0.0047 | +0.0000 | -0.0032 | +0.0038 | +0.0009 | 13/15 | 6/15 | 1 | +12 / 523 | -0.012 / -0.012
electricity_20nan | -0.0197 | +0.0045 | +0.0000 | -0.0243 | +0.0000 | +0.0045 | 14/15 | 7/15 | 0 | -93 / 3625 | -0.024 / -0.032
electricity_40nan | -0.0110 | +0.0040 | +0.0001 | -0.0150 | +0.0000 | +0.0040 | 15/15 | 3/15 | 0 | -49 / 2700 | -0.018 / -0.012
electricity_80nan | -0.0010 | +0.0004 | +0.0000 | -0.0014 | +0.0002 | +0.0002 | 12/15 | 10/15 | 1 | -9 / 904 | -0.006 / -0.013
kc2_20nan | -0.0413 | +0.0287 | +0.0002 | -0.0702 | +0.0000 | +0.0287 | n/a | 6/15 | 0 | n/a | n/a
kc2_40nan | -0.0461 | +0.0284 | +0.0000 | -0.0745 | +0.0000 | +0.0284 | n/a | 6/15 | 0 | n/a | n/a
kc2_80nan | -0.0395 | +0.0295 | +0.0009 | -0.0700 | +0.0000 | +0.0295 | n/a | 4/15 | 0 | n/a | n/a
kr-vs-kp_20nan | +0.0039 | +0.0072 | +0.0000 | -0.0033 | +0.0072 | +0.0000 | 8/15 | n/a | 0 | +17 / 9219 | -0.015 / -0.016
kr-vs-kp_40nan | +0.0026 | +0.0037 | +0.0000 | -0.0012 | +0.0037 | +0.0000 | 9/15 | n/a | 0 | +4 / 6898 | -0.008 / -0.009
kr-vs-kp_60nan | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | 15/15 | n/a | 0 | +37 / 4598 | -0.004 / -0.003
kr-vs-kp_80nan | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | 15/15 | n/a | 0 | +22 / 2304 | +0.004 / +0.002
letter_20nan | -0.0467 | +0.0002 | +0.0000 | -0.0469 | +0.0000 | +0.0002 | n/a | 11/15 | 0 | n/a | n/a
pendigits_20nan | -0.0234 | +0.0051 | +0.0000 | -0.0285 | +0.0000 | +0.0051 | n/a | 0/15 | 0 | n/a | n/a
pendigits_40nan | -0.0590 | +0.0000 | +0.0000 | -0.0590 | +0.0000 | +0.0000 | n/a | 15/15 | 0 | n/a | n/a
pendigits_60nan | -0.0487 | +0.0004 | +0.0000 | -0.0491 | +0.0000 | +0.0004 | n/a | 9/15 | 0 | n/a | n/a
pendigits_80nan | -0.0042 | +0.0003 | +0.0000 | -0.0046 | +0.0000 | +0.0003 | n/a | 12/15 | 0 | n/a | n/a
spambase_20nan | -0.0874 | +0.0009 | +0.0000 | -0.0883 | +0.0000 | +0.0009 | n/a | 9/15 | 0 | n/a | n/a
vehicle_20nan | -0.0166 | +0.0036 | +0.0000 | -0.0203 | +0.0000 | +0.0036 | n/a | 2/15 | 0 | n/a | n/a
vehicle_40nan | -0.0166 | +0.0026 | +0.0000 | -0.0191 | +0.0000 | +0.0026 | n/a | 5/15 | 0 | n/a | n/a
vehicle_80nan | -0.0009 | +0.0013 | +0.0000 | -0.0022 | +0.0000 | +0.0013 | n/a | 9/15 | 0 | n/a | n/a
- losses (1 variants, 15 folds): mean a−tabpfn +0.0068, a−b +0.0081, b−c +0.0000, c−tabpfn -0.0014; categorical pick a=b on 10 of 15 folds with categorical cells, ties 2, a picked the model on 5, b on 0
- the rest (25 variants, 375 folds): mean a−tabpfn -0.0224, a−b +0.0064, b−c +0.0001, c−tabpfn -0.0288; categorical pick a=b on 121 of 150 folds with categorical cells, ties 2, a picked the model on 66, b on 59

## E201 (48 variants, 720 folds; worse than TabPFN at its read: tic-tac-toe_20nan, cmc_80nan, splice_20nan)
variant | a−tabpfn | a−b (validation) | b−c (rule's objective) | c−tabpfn | a−a[cat b] | a−a[num b] | pick a=b | weight a=b | ties | median margin / cat val | shift model / tabpfn
tic-tac-toe_20nan (loss) | +0.0119 | +0.0138 | +0.0000 | -0.0019 | +0.0138 | +0.0000 | 6/15 | n/a | 1 | +2 / 690 | -0.045 / -0.056
cmc_80nan (loss) | +0.0089 | +0.0102 | +0.0000 | -0.0014 | +0.0083 | +0.0020 | 10/15 | 6/15 | 0 | +2 / 207 | +0.021 / +0.010
splice_20nan (loss) | +0.0074 | +0.0074 | +0.0000 | +0.0000 | +0.0074 | +0.0000 | 9/15 | n/a | 0 | +15 / 15325 | -0.004 / -0.017
churn_20nan | +0.0004 | +0.0009 | +0.0000 | -0.0005 | +0.0007 | +0.0002 | 8/15 | 6/15 | 5 | +1 / 1605 | -0.001 / -0.002
churn_40nan | -0.0001 | +0.0002 | +0.0000 | -0.0003 | +0.0001 | +0.0001 | 11/15 | 8/15 | 2 | +5 / 1195 | -0.000 / -0.000
churn_60nan | -0.0006 | +0.0004 | +0.0000 | -0.0010 | +0.0004 | +0.0001 | 13/15 | 11/15 | 1 | +7 / 797 | -0.006 / -0.010
churn_80nan | -0.0002 | +0.0000 | +0.0000 | -0.0002 | +0.0000 | +0.0000 | 15/15 | 12/15 | 0 | +8 / 394 | +0.004 / +0.001
climate-model-simulation-crashes_20nan | -0.0037 | +0.0016 | +0.0000 | -0.0053 | +0.0000 | +0.0016 | n/a | 4/15 | 0 | n/a | n/a
climate-model-simulation-crashes_40nan | -0.0008 | +0.0023 | +0.0000 | -0.0031 | +0.0000 | +0.0023 | n/a | 4/15 | 0 | n/a | n/a
climate-model-simulation-crashes_60nan | -0.0001 | +0.0014 | +0.0000 | -0.0016 | +0.0000 | +0.0014 | n/a | 6/15 | 0 | n/a | n/a
climate-model-simulation-crashes_80nan | +0.0018 | +0.0049 | +0.0000 | -0.0031 | +0.0000 | +0.0049 | n/a | 3/15 | 0 | n/a | n/a
cmc_20nan | -0.0029 | +0.0197 | +0.0000 | -0.0225 | +0.0171 | +0.0025 | 8/15 | 2/15 | 0 | +6 / 826 | +0.005 / +0.019
cmc_40nan | +0.0058 | +0.0128 | +0.0000 | -0.0070 | +0.0120 | +0.0008 | 11/15 | 3/15 | 0 | +5 / 625 | +0.002 / -0.003
cmc_60nan | +0.0043 | +0.0058 | +0.0000 | -0.0015 | +0.0032 | +0.0025 | 12/15 | 3/15 | 0 | +6 / 410 | -0.001 / -0.002
diabetes_20nan | +0.0046 | +0.0100 | +0.0000 | -0.0054 | +0.0000 | +0.0100 | n/a | 2/15 | 0 | n/a | n/a
diabetes_40nan | +0.0003 | +0.0034 | +0.0000 | -0.0032 | +0.0000 | +0.0034 | n/a | 5/15 | 0 | n/a | n/a
diabetes_60nan | +0.0050 | +0.0062 | +0.0000 | -0.0013 | +0.0000 | +0.0062 | n/a | 5/15 | 0 | n/a | n/a
diabetes_80nan | +0.0035 | +0.0054 | +0.0000 | -0.0019 | +0.0000 | +0.0054 | n/a | 2/15 | 0 | n/a | n/a
mfeat-zernike_20nan | +0.0045 | +0.0133 | +0.0000 | -0.0089 | +0.0000 | +0.0133 | n/a | 0/15 | 0 | n/a | n/a
mfeat-zernike_40nan | -0.0145 | +0.0058 | +0.0000 | -0.0203 | +0.0000 | +0.0058 | n/a | 1/15 | 0 | n/a | n/a
mfeat-zernike_60nan | -0.0243 | +0.0006 | +0.0000 | -0.0249 | +0.0000 | +0.0006 | n/a | 13/15 | 0 | n/a | n/a
mfeat-zernike_80nan | -0.0111 | +0.0011 | +0.0000 | -0.0122 | +0.0000 | +0.0011 | n/a | 10/15 | 0 | n/a | n/a
segment_20nan | -0.0161 | +0.0156 | +0.0001 | -0.0318 | +0.0000 | +0.0156 | n/a | 5/15 | 0 | n/a | n/a
segment_40nan | -0.0048 | +0.0089 | +0.0002 | -0.0139 | +0.0000 | +0.0089 | n/a | 5/15 | 0 | n/a | n/a
segment_60nan | +0.0031 | +0.0124 | +0.0002 | -0.0095 | +0.0000 | +0.0124 | n/a | 5/15 | 0 | n/a | n/a
segment_80nan | +0.0004 | +0.0040 | +0.0001 | -0.0037 | +0.0000 | +0.0040 | n/a | 7/15 | 0 | n/a | n/a
splice_40nan | -0.0001 | +0.0007 | +0.0000 | -0.0008 | +0.0007 | +0.0000 | 12/15 | n/a | 0 | +76 / 11502 | -0.004 / -0.007
splice_60nan | +0.0006 | +0.0006 | +0.0000 | +0.0000 | +0.0006 | +0.0000 | 14/15 | n/a | 0 | +98 / 7636 | +0.003 / -0.000
splice_80nan | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | 15/15 | n/a | 0 | +62 / 3839 | +0.004 / +0.003
steel-plates-fault_20nan | +0.0066 | +0.0126 | +0.0000 | -0.0061 | +0.0000 | +0.0126 | n/a | 2/15 | 0 | n/a | n/a
steel-plates-fault_40nan | -0.0058 | +0.0084 | +0.0000 | -0.0142 | +0.0000 | +0.0084 | n/a | 5/15 | 0 | n/a | n/a
steel-plates-fault_60nan | -0.0048 | +0.0014 | +0.0000 | -0.0062 | +0.0000 | +0.0014 | n/a | 7/15 | 0 | n/a | n/a
steel-plates-fault_80nan | -0.0043 | +0.0011 | +0.0000 | -0.0054 | +0.0000 | +0.0011 | n/a | 12/15 | 0 | n/a | n/a
texture_20nan | -0.0088 | +0.0023 | +0.0000 | -0.0110 | +0.0000 | +0.0023 | n/a | 5/15 | 0 | n/a | n/a
texture_40nan | -0.0208 | +0.0007 | +0.0000 | -0.0215 | +0.0000 | +0.0007 | n/a | 11/15 | 0 | n/a | n/a
texture_60nan | -0.0312 | +0.0008 | +0.0000 | -0.0320 | +0.0000 | +0.0008 | n/a | 8/15 | 0 | n/a | n/a
texture_80nan | -0.0421 | +0.0000 | +0.0000 | -0.0421 | +0.0000 | +0.0000 | n/a | 15/15 | 0 | n/a | n/a
tic-tac-toe_40nan | +0.0022 | +0.0079 | +0.0000 | -0.0057 | +0.0079 | +0.0000 | 8/15 | n/a | 1 | +1 / 516 | -0.003 / -0.002
tic-tac-toe_60nan | +0.0074 | +0.0074 | +0.0000 | +0.0000 | +0.0074 | +0.0000 | 10/15 | n/a | 1 | +7 / 349 | +0.006 / -0.002
tic-tac-toe_80nan | +0.0093 | +0.0099 | +0.0000 | -0.0006 | +0.0099 | +0.0000 | 11/15 | n/a | 0 | +2 / 175 | +0.016 / +0.000
wall-robot-navigation_20nan | -0.0000 | +0.0038 | +0.0000 | -0.0039 | +0.0000 | +0.0038 | n/a | 5/15 | 0 | n/a | n/a
wall-robot-navigation_40nan | -0.0024 | +0.0025 | +0.0000 | -0.0048 | +0.0000 | +0.0025 | n/a | 8/15 | 0 | n/a | n/a
wall-robot-navigation_60nan | -0.0027 | +0.0006 | +0.0000 | -0.0033 | +0.0000 | +0.0006 | n/a | 12/15 | 0 | n/a | n/a
wall-robot-navigation_80nan | -0.0014 | +0.0001 | +0.0000 | -0.0015 | +0.0000 | +0.0001 | n/a | 11/15 | 0 | n/a | n/a
wdbc_20nan | -0.0030 | +0.0067 | +0.0000 | -0.0097 | +0.0000 | +0.0067 | n/a | 3/15 | 0 | n/a | n/a
wdbc_40nan | +0.0020 | +0.0081 | +0.0000 | -0.0061 | +0.0000 | +0.0081 | n/a | 2/15 | 0 | n/a | n/a
wdbc_60nan | -0.0001 | +0.0050 | +0.0000 | -0.0051 | +0.0000 | +0.0050 | n/a | 5/15 | 0 | n/a | n/a
wdbc_80nan | -0.0129 | +0.0014 | +0.0001 | -0.0144 | +0.0000 | +0.0014 | n/a | 9/15 | 0 | n/a | n/a
- losses (3 variants, 45 folds): mean a−tabpfn +0.0094, a−b +0.0105, b−c +0.0000, c−tabpfn -0.0011; categorical pick a=b on 25 of 45 folds with categorical cells, ties 1, a picked the model on 18, b on 6
- the rest (45 variants, 675 folds): mean a−tabpfn -0.0035, a−b +0.0049, b−c +0.0000, c−tabpfn -0.0084; categorical pick a=b on 148 of 195 folds with categorical cells, ties 10, a picked the model on 44, b on 29

## E211 (16 variants, 240 folds; worse than TabPFN at its read: tic-tac-toe_60nan, tic-tac-toe_80nan, splice_20nan, cmc_60nan)
variant | a−tabpfn | a−b (validation) | b−c (rule's objective) | c−tabpfn | a−a[cat b] | a−a[num b] | pick a=b | weight a=b | ties | median margin / cat val | shift model / tabpfn
tic-tac-toe_60nan (loss) | +0.0270 | +0.0270 | +0.0000 | +0.0000 | +0.0270 | +0.0000 | 7/15 | n/a | 1 | +0 / 342 | +0.010 / -0.017
tic-tac-toe_80nan (loss) | +0.0180 | +0.0180 | +0.0000 | +0.0000 | +0.0180 | +0.0000 | 9/15 | n/a | 0 | +3 / 173 | +0.020 / +0.000
splice_20nan (loss) | +0.0095 | +0.0095 | +0.0000 | +0.0000 | +0.0095 | +0.0000 | 7/15 | n/a | 0 | -17 / 15286 | -0.005 / -0.019
cmc_60nan (loss) | +0.0120 | +0.0129 | +0.0000 | -0.0009 | +0.0112 | +0.0017 | 11/15 | 4/15 | 0 | +7 / 409 | -0.003 / -0.013
cmc_20nan | -0.0070 | +0.0119 | +0.0000 | -0.0188 | +0.0085 | +0.0033 | 9/15 | 1/15 | 0 | +6 / 831 | +0.013 / +0.018
cmc_40nan | +0.0079 | +0.0105 | +0.0000 | -0.0025 | +0.0085 | +0.0019 | 9/15 | 3/15 | 0 | +3 / 632 | +0.000 / -0.009
cmc_80nan | +0.0167 | +0.0174 | +0.0000 | -0.0007 | +0.0127 | +0.0047 | 13/15 | 1/15 | 0 | +5 / 207 | +0.012 / +0.003
kr-vs-kp_20nan | +0.0003 | +0.0038 | +0.0000 | -0.0034 | +0.0038 | +0.0000 | 10/15 | n/a | 0 | +11 / 9215 | -0.015 / -0.015
kr-vs-kp_40nan | +0.0061 | +0.0093 | +0.0000 | -0.0033 | +0.0093 | +0.0000 | 9/15 | n/a | 0 | +18 / 6932 | -0.007 / -0.008
kr-vs-kp_60nan | +0.0039 | +0.0039 | +0.0000 | +0.0000 | +0.0039 | +0.0000 | 14/15 | n/a | 0 | +42 / 4609 | -0.001 / -0.002
kr-vs-kp_80nan | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | 15/15 | n/a | 0 | +22 / 2315 | +0.002 / -0.000
splice_40nan | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | 15/15 | n/a | 0 | +121 / 11483 | -0.003 / -0.008
splice_60nan | +0.0002 | +0.0004 | +0.0000 | -0.0003 | +0.0004 | +0.0000 | 13/15 | n/a | 0 | +100 / 7649 | +0.001 / -0.001
splice_80nan | +0.0013 | +0.0013 | +0.0000 | +0.0000 | +0.0013 | +0.0000 | 13/15 | n/a | 0 | +33 / 3800 | +0.001 / -0.002
tic-tac-toe_20nan | -0.0061 | +0.0126 | +0.0000 | -0.0188 | +0.0126 | +0.0000 | 6/15 | n/a | 0 | +5 / 689 | -0.055 / -0.046
tic-tac-toe_40nan | +0.0069 | +0.0128 | +0.0000 | -0.0059 | +0.0128 | +0.0000 | 7/15 | n/a | 1 | +5 / 522 | -0.004 / -0.003
- losses (4 variants, 60 folds): mean a−tabpfn +0.0166, a−b +0.0169, b−c +0.0000, c−tabpfn -0.0002; categorical pick a=b on 34 of 60 folds with categorical cells, ties 1, a picked the model on 26, b on 0
- the rest (12 variants, 180 folds): mean a−tabpfn +0.0025, a−b +0.0070, b−c +0.0000, c−tabpfn -0.0045; categorical pick a=b on 133 of 180 folds with categorical cells, ties 1, a picked the model on 39, b on 34
```

## Correction (2026-12-08 18:24 GMT-3)

- **Point 4's candidate mechanism, corrected.** The Outcome says H's checkpoint is ADR 0015's, with calibration at 40
  and 60nan. Wrong for these studies: `deployable_hybrid.train` runs H with `decode_checkpoint="loss"` and
  `decode_calibration="none"`. The candidate, still untested, is the weaker one: H's checkpoint is the epoch of lowest
  decode loss on a fixed validation mask over the same validation rows the pick reads, while TabPFN is fit on the
  training split only.
- **The checks' start time.** "From about 17:27" was not read from a clock: the checks' error file was created at
  17:26:18 GMT-3, before the commit 142ff3e (whose stamp reads 17:26). Nothing else in the Outcome changes.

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

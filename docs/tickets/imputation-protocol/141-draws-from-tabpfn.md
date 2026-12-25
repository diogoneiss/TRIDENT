# 141: a draw instead of the mean as TabPFN v3.5's fill, by distribution and by use (E275)

- **Status:** registered 2026-12-25 GMT-3, before any item ran. The user asked for draws in place of the mean, preferring `sw_score` and downstream utility to cell error.
- **Why:** in E271 (exploration, one seed) one draw at temperature 1 halved `sw_score` against the mean and lost 37% on `impute_score`. Under MCAR, E270 found no difference between B2 and v3.5 on `sw_score`, but there v3.5 filled with its mean. E273 does not carry this arm.
- **The trap:** `sw_score` can be led without knowing the row. E269's shuffled truth is ahead of B2 on 6 of 12 tables. So a lead on it is read beside that control, and use is measured apart.
- **Disclosed:** the arm was picked on E271. The scores of `e8_alone_mean`, B2 and the control on these variants were read in E270, and B2's and TabPFN v2's downstream readings in E268. The draws' scores are new, and so is every downstream reading of v3.5: its mean is refitted beside the draws.

## Design

- **Arms (ticket 137's names):** `e8_alone_draw_1` to `_3`, against `e8_alone_mean`, from the same fitted predictors. Each draw is scored alone and the three scores are averaged, never the fills. The gaps of a row are drawn independently of each other.
- **Variants:** E270's stages 1 to 3 (132), seeds 7001 to 7003, 396 items, GPU, `e271_routes.py run --arms`.
- **Downstream (CPU, medusa1):** E268's procedure, training and test rows filled, logistic, MLP, forest and boosted trees, on its 64 variants of Block 1. The training rows carry the draw of the fold in which they were test rows.

## Rules

- **P1:** the draw against the mean, `sw_score`. **P2:** B2 against the draw, `sw_score`. **P3:** the draw against the mean, downstream PR-AUC averaged over the four classifiers.
- **Test:** P1 and P2 on Block 1's MCAR variants (12 tables, 4 rates); P3 on its MCAR 20 and 60nan (12 tables, 2 rates). Each table's mean relative gap (P3: mean absolute difference) over its rates (`e236_read.across`), two-sided Wilcoxon over tables, Holm over the three, p < 0.05. No call on fewer than 12 tables.
- **P1 and P2 again on X37's MCAR variants** (8 tables), Holm over the two. General only when both sets call it the same way. P3 has no second set.
- **Beside P2, no call:** B2 with its epoch kept by `sw_score` (`e248-sw`, E248) against the draw and against the mean, on the 24 variants of Block 1 at 60 and 80nan where it ran.
- **Beside, no call:** each arm against the shuffled truth on `sw_score`, per variant; `dist_score`, `impute_score`, MAE, macro-F1; macro-F1 downstream and each classifier alone; MAR, self-masking and censoring by E236's tally rule; the classifiers' probabilities averaged over the three draws (multiple imputation).
- **Checks:** `e8_alone_mean` gives E270's fills (numbers' p99 gap at most 0.05, classes at least 99.5% equal), or the item is named and left out. On `kc2_60nan`, seed 11, fold 1, these four arms run alone gave E271's fills.
- **Code still to write:** the downstream runner for these arms and the reader, each with a self-test, committed before any score of the draws on seeds 7001 to 7003 is opened.
- **Read once,** when every item and downstream unit is whole or FAILED.

## What it does not settle

B2 fills with its mean too, and it predicts no distribution for a number, so P2 sets a draw against a mean. If the draw leads both P1 and P3, the fair next step is a draw from B2 as well, around its fill (E175's residual draws), registered apart.

## Expected

P1: the draw ahead. P2: B2 behind. P3: the draw level or behind, since downstream PR-AUC has followed cell error here.

## Amendment, 2026-12-25 08:25 GMT-3, before any score was read

An independent review of the reader found cases this ticket left open. They are settled as E270 settled them:

- **An item left out takes its variant with it.** A variant counts only with its three seeds.
- **A call needs every table of its set and most of its variants:** 12 tables and 44 of 48 variants on Block 1, 8 and 30 of 32 on X37, 12 and 22 of 24 for P3. Otherwise it is *not evaluable*.
- **The 52 variants under a mechanism** get E236's tally per mechanism and over all of them. Neither is a general claim.
- **State of the data:** 396 of 396 items whole, none FAILED (03:41 to 07:17). The downstream units are running on medusa1. No score opened.
- **Reader:** `scripts/explore/e273_read.py`, committed with this amendment.
- **Downstream runner:** `scripts/explore/e275_downstream.py` (`949bc6f`).

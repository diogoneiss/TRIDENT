# 141: a draw instead of the mean as TabPFN v3.5's fill, by distribution and by use (E275)

- **Status:** done, read once on 2026-12-25 08:59 GMT-3: **the draw is ahead of the mean on `sw_score` and B2 is behind the draw, both general; downstream the draw is behind the mean.** Registered 2026-12-25 GMT-3, before any item ran. The user asked for draws in place of the mean, preferring `sw_score` and downstream utility to cell error.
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

## Outcome, 2026-12-25 08:59 GMT-3

396 of 396 items, 192 of 192 downstream units, 132 of 132 variants, none left out. Report: `docs/reports/e275-draw-instead-of-mean.md`, reader at `39bff37`. The first launch of the downstream units failed in seconds, before writing any result: the code snapshot lacked the link to the tables. All 192 were relaunched with the same code.

| | Block 1 (12 tables) | X37 (8 tables) | call |
|---|---|---|---|
| P1, the draw against the mean, `sw_score` | -37.9%, 36 / 4 / 8, Holm p 0.0093 | -49.6%, 25 / 4 / 3, 0.016 | draw ahead, general |
| P2, B2 against the draw, `sw_score` | +72.5%, 0 / 5 / 43, 0.0015 | +130.6%, 1 / 4 / 27, 0.016 | B2 behind, general |
| P3, the draw against the mean, PR-AUC | -0.0247, 0 / 9 / 15 of 24, 0.0015 | no second set | draw behind, Block 1 only |

- **The draw buys distribution and pays in cells and in use.** `impute_score` is 45.1% and 39.9% worse than the mean's. PR-AUC falls by 0.0058 at MCAR 20nan and 0.0451 at 60nan.
- **Averaging the classifiers' probabilities over the three draws recovers most of the loss, no call:** PR-AUC -0.0057 (p 0.20, uncorrected, 2 / 15 / 7), macro-F1 -0.0103 (p 0.001). That is no gain over the mean, at three times the classifiers.
- **"B2 level with v3.5 on `sw_score`" holds only against v3.5's mean.**
- **The mean's `sw_score` is often behind the shuffled truth's:** on MCAR, B2 leads that control on 31 of 80 variants, v3.5's mean on 31, the draw on 47. The draw's lead thins at 80nan (10 / 2 / 8 of 20).
- **Censoring:** B2, the mean and the draw are all behind the control on 8 of 8 variants. Drawing does not bring back values that were cut off.
- **Beside, no call:** B2 with its epoch kept by `sw_score` (E248) is 25.5% ahead of v3.5's mean on it at 60 and 80nan (18 / 1 / 5) and 62.4% behind the draw (0 / 2 / 22).
- **Expected and seen:** all three.
- **Not settled:** whether B2 loses to the draw because of the model or because it fills with a mean. This ticket named a draw from B2 as the next step if the draw led both P1 and P3. It led only P1, so that step is a new decision, not one this ticket takes.

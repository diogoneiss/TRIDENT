# 131: B2 on eight tables no run had read (E262, the user's `X37`)

- **Status:** done, P1 supported. Shelved and reopened by the user on 2026-12-24 GMT-3, with no registered run in between. Two changes, both before the first run and
  with no score read: `theorem-proving` out, and two lots of four tables (see the amendment).
- **Question:** does B2's standing on Block 1 (E237: ahead of `bar` and missForest, no call against `strong_live`, not ahead of TabPFN v2) hold on
  tables that no arm, exploration or earlier version of TRIDENT read?
- **Model:** `configs/b2.json` as frozen by ADR 0039, readout H, one configuration for every table. Nothing is tuned, chosen or rerun on these tables.
- *Pinned* marks a choice the user's messages left open and the agent made before the first scored cell.

## Tables

Rule and draw: `datasets/select_x37_tables.py` and `x37_tables.json` (OpenML-CC18 and TabArena-v0.1, seed 20261224; PhishingWebsites and, later,
first-order-theorem-proving withdrawn by the user; the first reserve of each group took its place). Build: `datasets/build_x37_tables.py`, hashes and shapes in `x37_build.json`.

| base | OpenML | rows | num. / cat. | rows with a twin |
|---|---|---|---|---|
| `satimage` | 182 | 6,430 | 36 / 0 | 0 |
| `hazelnut` | 46930 hazelnut-spread-contaminant-detection | 2,400 | 30 / 0 | 0 |
| `gesture-phase` | 4538 GesturePhaseSegmentationProcessed | 9,873 | 32 / 0 | 0 |
| `taiwan-bankruptcy` | 46962 taiwanese_bankruptcy_prediction | 6,819 | 94 / 0 | 0 |
| `ecommerce-shipping` | 46924 E-CommereShippingData | 10,999 | 6 / 4 | 0 |
| `bank-churn` | 46911 Bank_Customer_Churn | 10,000 | 6 / 4 | 0 |
| `good-customer` | 46938 Is-this-a-good-customer | 1,723 | 5 / 8 | 0 |
| `online-shoppers` | 46947 online_shoppers_intention | 12,330 | 10 / 7 | 1.6% |

- No missing value, no constant column and, by a scan of repeated extreme values, no coded missing value found. The scan is a heuristic.
- `taiwan-bankruptcy`: `Liability_Assets_Flag` is 1 in 8 rows only, and several ratios hold one extreme row (|z| up to 83). `gesture-phase`: rows are video
  frames, neighbours in time are alike, and the folds are random. Kept as drawn.
- Rows with every feature hidden: up to 1,125 of 10,999 at 80nan on the small mixed tables. Scored in every arm.

## Variants (44) and arms

- 32 MCAR (20/40/60/80nan, `generate_splits.py`); 8 `marf_60nan` (seed 4060, slope 1.5); 4 `probit_60nan` (numerical tables only: the generator refuses
  categories). Model seeds 7001 to 7003, *pinned*: used before, never on these tables. Five folds, `FOLD_PREPROCESSING fold`.
- **B2:** 132 runs, `config=b2 stage=confirm disable_mlflow=true`, experiment `e262-b2`. `bar`, missForest and `strong_live` are scored inside them.
- **TabPFN v2:** 132 items with fills, `e262-tabpfn`. *Pinned:* the package refuses a target of more than ten categories, so `product_type` (22 levels),
  `TrafficType` (20) and `Browser` (13) are fitted on the ten commonest of the training fold (93%, 97% and 99.9% of the rows); a rarer category is never
  its fill. Inert elsewhere (`cmc_60nan` seed 7001 reproduced with difference 0).
- No other method: HyperImpute, MaCoDE, ReMasker and the VAEs are not part of this study.

## Rules, fixed before the first scored cell (*pinned*)

Unit, intervals and tests are E236's: Nadeau–Bengio 95% at 1/4 per variant; Wilcoxon over the tables' mean relative gaps. `impute_score` carries the calls.

- **P1, B2 against `bar`, 32 MCAR variants, the one primary call.** Supported: p < 0.05 with B2 ahead and worse on at most 4 of 32 (E237's 6 of 48, scaled).
  Refuted: p < 0.05 with `bar` ahead, or worse on more variants than better. Mixed otherwise. Not evaluable if a table is missing whole.
- **P2, against missForest, `strong_live` and TabPFN v2,** Holm over the three: ahead, behind or no call. Expected from E237: ahead of missForest, no call
  against `strong_live`, not ahead of TabPFN v2. With eight tables the smallest two-sided p is 0.0078, so a call needs a near sweep.
- **P3, MAR (8) and probit MNAR (4), against `bar` and TabPFN v2:** E236's tally rule (supported: better on at least half, worse on at most 1; refuted: worse
  on more than better). With four variants the MNAR call is weak.
- **Beside, no call:** RMSE, MAE, macro-F1 and `dist_score` where logged; the MCAR result without `good-customer` and
  `online-shoppers`; by table type and by rate. `sw_score` is not in this read.
- **Read once** with `scripts/explore/e262_read.py`, after every item is done or FAILED; it refuses earlier. A FAILED item is reported and not
  rerun without the user's word; its variant is read on the seeds left.

## Disclosures

- Before this registration, a smoke test ran on these tables with model seed 1: B2 at 2 decode epochs on nine variants, TabPFN v2 on three. It checked that the code
  runs and how long it takes. No score was printed or read, and its files are deleted.
- "No run had read" holds for TRIDENT. Whether another method's authors used these tables was not checked.

## Amendment 2026-12-24, 02:08 GMT-3, before any registered run

- **`theorem-proving` is out,** by the user, for its 17.3% of repeated rows. The registered rule fills the place: the next of the drawn order, OpenML 46930, here `hazelnut`
  (no repeated row, no constant column, no repeated extreme value). The draw and the other seven tables' files are unchanged. This is the second withdrawal made by hand
  after the draw, so the final eight are not purely the draw's; both were made without a score.
- **Two lots,** by the user, each with two numerical and two mixed tables, the first two of each group's order: lot 1 `satimage`, `gesture-phase`, `ecommerce-shipping`, `bank-churn`;
  lot 2 `taiwan-bankruptcy`, `hazelnut`, `good-customer`, `online-shoppers`. 22 variants and 132 items each.
- **One read, after both lots** (*pinned*). With four tables the smallest two-sided Wilcoxon p is 0.125, so lot 1 alone can give no call, and reading it first would let its
  result decide whether lot 2 runs. If lot 2 is never run, lot 1 is read as descriptive, P1 "not evaluable".

## Outcome

Read 2026-12-24 14:12 GMT-3 from commit `a95db1f`, once both lots were complete: 132 / 132 runs in each arm, 0 FAILED, every mean/mode check passed. [Report](../../reports/e262-new-tables.md).
Medians over the tables of B2's gap in `impute_score`, negative when B2 is ahead; tallies are better / none / worse over the variants.

| rule | against | gap | p | tally | call |
|---|---|---|---|---|---|
| **P1, MCAR** | `bar` | −2.7% | 0.0234 | 19 / 12 / 1 of 32 | **supported** |
| P2, MCAR | missForest | −8.9% | Holm 0.0703 | 24 / 8 / 0 | no call |
| P2, MCAR | `strong_live` | −1.8% | Holm 0.109 | 18 / 13 / 1 | no call |
| P2, MCAR | TabPFN v2 | +0.5% | Holm 0.461 | 6 / 22 / 4 | no call |
| P3, MAR | `bar` | - | - | 3 / 5 / 0 of 8 | mixed |
| P3, MAR | TabPFN v2 | - | - | 1 / 4 / 3 of 8 | **refuted** |
| P3, probit | `bar` | - | - | 2 / 1 / 1 of 4 | supported (weak: four variants) |
| P3, probit | TabPFN v2 | - | - | 1 / 2 / 1 of 4 | mixed |

- **Against the expectation from E237:** ahead of `bar`, no call against `strong_live` and not ahead of TabPFN v2 all held. Ahead of missForest did not reach a call, though B2 is worse on none of 32 variants.
- **Unfavourable:** MAE against TabPFN v2 is 3 / 12 / 17 (+1.6%, p 0.109), and categories against missForest are 3 / 5 / 8 in macro-F1. In several mixed tables at 60 and 80nan every method is near the mean/mode fill.
- **Reading the report:** in the macro-F1 rows a positive gap is B2 ahead; its header's "negative is B2 ahead" holds for the error scores. `dist_score` was not logged by these runs, so it is not there.
- **How it was read:** the first call passed an argument the reader ignores (`coverage`), so it ran the full read with its output cut to the last lines; the same command at the same commit then wrote the report. Nothing changed between the two.

**To run:** lists and one manifest a lot in `/scratch/diogoneiss/explore/e262-lists/` (`make.py` rewrites them). Lot 1 runs at the cluster's `8641f77` with its files copied; lot 2 needs
`6c10fd2` or later, where TabPFN v2's ten-category cap is.

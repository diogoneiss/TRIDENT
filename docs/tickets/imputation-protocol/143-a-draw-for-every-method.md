# 143: does the order by distribution belong to the method, or to filling with a mean? (E277)

- **Status:** registered 2026-12-25 GMT-3, before any item ran. The user approved proposal 1 of `docs/exploration/2026-12-25-next-experiments.md` and set the source of the residuals, the class draws, the primary contrast and MaCoDE downstream.
- **Why:** in E275 a draw from TabPFN v3.5 leaves B2 behind on `sw_score`, but B2 filled with its mean. So that comparison does not say which model is better.
- **Disclosed:** every mean fill's scores on these variants were read (E237, E238, E270, E275), and so were v3.5's own draws. B2 against v3.5 on `sw_score`, both with means, is known: no difference detected (+1.5%, p 0.38, over four rates). No draw of B2, MaCoDE, HGB or missForest was scored here.

## Design

- **Variants:** Block 1's 12 tables, MCAR 20 and 60nan, seeds 7001 to 7003 (72 items a method).
- **Methods:** B2 (`configs/b2.json`, unchanged), TabPFN v3.5, MaCoDE, HGB, missForest.
- **Mean:** each method's usual fill (numbers near the mean, the most probable class).
- **Residual draw,** one recipe for the five methods. Three draws; each is scored alone and the scores are averaged, never the fills.

### Where the residuals come from

- **Fold k's own validation rows, and nothing else.** Every method is fitted on train_k. Its errors are then measured on the *observed* cells of val_k (10% of the rows), which no fit saw: a seeded permutation splits them into five disjoint masks of 20%, and each mask is hidden and filled in turn. Every observed cell of val_k gives one error.
- **Never used:** the gaps that are scored, or the truth of any gap (that would be E175's MI-O); any cell of test_k; any error on a training row; the other four folds.
- **Can be done in one fold alone,** so it could be deployed. Scaler, vocabulary and models are fold k's.
- **One use of val_k before this:** B2 keeps the epoch of its lowest loss on a fixed mask of val_k. Its errors there may be slightly small. The other four methods never use val_k.
- **Size of the pools,** counted on the masks alone: at 60nan the median column has 23 errors on `wdbc`, 22 on `climate-model-simulation-crashes`, 32 on `diabetes` and 61 to 219 elsewhere. The smallest pool of any column, seed and fold has 11.
- **Small pools:** with fewer than 10 errors the fill stays as it is. No pool here is that small; the count is reported.

### How a gap is filled

- **Number:** the method's fill plus one error (truth minus fill, raw units) drawn with replacement from the column's pool, then clipped to the range of the column's observed values in train_k.
- **Class, in the five methods:** a class sampled from the probabilities the method predicts for that cell. B2: softmax of the column's head. v3.5 and HGB: `predict_proba`. MaCoDE: softmax over the column's classes. missForest: the forest's class shares in its last round. No residual enters.
- **The same uniforms** serve all methods, cell by cell, seeded by (seed, fold, draw).
- **What this draw is:** for numbers it is marginal and homoscedastic. Every row of a column gets errors of the same spread, and the gaps of a row are drawn independently of each other. It is one recipe for all models, which is what the primary contrast needs. It does not show what a model knows of its own uncertainty.

### v3.5's own draw, beside

E275's `e8_alone_draw_1` to `_3`: numbers and classes from its own predictive distribution, cell by cell. It is another readout, conditional on the row, so it is descriptive and gives no verdict. MaCoDE's own draw (a bin from its softmax, a uniform quantile inside it, back through the training CDF) is reported the same way.

### What has to run

| Method | Why again | Cost |
|---|---|---|
| B2, 72 cells | E237 saved neither weights nor class probabilities; the same cells with `save_model=true` | 3 to 4 GPU-h |
| TabPFN v3.5, 72 fits | nothing stored covers val_k | about 2.5 GPU-h |
| MaCoDE, 72 fits | the same | about 2 GPU-h |
| HGB and missForest, 72 items | the same | about 10 core-hours, medusa1's CPU |

B2's weights are then read on medusa1's CPU. Downstream needs no new fit of an imputer.

## Rules

- **Primary, one contrast:** B2 against TabPFN v3.5, both with the residual draw, on `sw_score`. Each table's mean relative gap over the two rates (`e236_read.across`), two-sided Wilcoxon over the 12 tables, p < 0.05, no correction. The median gap and the better / none / worse tally (Nadeau-Bengio, 1/4) go beside it.
- **Secondary:** B2 against MaCoDE, HGB and missForest, the same test, Holm over the three.
- **Reading a pair:** the same test is made on the mean fills of the same items (Holm over the three for the secondary ones). *The order belongs to the method:* draws and means give the same call, and it is not "no call". *It changes with the readout:* the two calls differ, "no call" against a call included. *No order:* no call on both.
- **Not evaluable:** fewer than 12 tables or 22 of 24 variants. A variant short of a seed, or with an item that failed or fails a check, is left out for every method and named.
- **Beside, no call:** v3.5's and MaCoDE's own draws against every arm; each method's draw against its own mean on `sw_score`, `dist_score`, `impute_score`, MAE and macro-F1; every arm against the shuffled truth (E269); each table alone; the pools.
- **Downstream, no call:** E268's procedure (training and test rows filled) for the mean and the residual draw of the five methods, MaCoDE included.
- **Checks, per item:** mean/mode equal to E237's within 1e-6. The mean fill's `impute_score` equal to the stored one: within 1e-6 per fold for HGB and missForest; within 1e-3 on the five-fold mean and 1e-2 in any fold for B2, v3.5 and MaCoDE. B2's fills read from its weights equal the run's own ledger within 1e-4 of the column's spread. No row of val_k in train_k or test_k.
- **Read once,** when every item is whole or FAILED, with the code committed and reviewed first. Everything is reported, B2's losses and the cost on cells and downstream included. `configs/b2.json` does not change.

## Limits, to be stated with the result

- The numerical draw ignores the row (above). A method whose errors differ much between rows gains less from it than from its own distribution.
- A val_k cell is hidden on top of its row's gaps, so its error is slightly larger than at a gap, for every method alike.
- One draw of the gaps (E276 covers that) and MCAR only.

## Expected

Every method gains on `sw_score` from its draw. B2 against v3.5 stays without a call or turns against B2; against HGB and missForest the gap narrows.

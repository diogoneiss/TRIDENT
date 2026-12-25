# 137: ways to impute with TabPFN v3.5 (E271)

- **Status:** registered 2026-12-25 GMT-3, before any arm was scored. The user asked for the comparison, and for an experiment number first.
- **Why:** OTBench imputes with TabPFN-3 through the sequential sampler of `tabpfn-extensions`; this repository fits one predictor a column and takes its mean. A reader who knows OTBench will ask whether TabPFN looks better or worse here because of that choice.
- **What it is not:** a reproduction of OTBench. Model (v3.5, not v3), tables, masks and scores are this project's. Only the way a prediction becomes a fill varies.
- **Descriptive, exploration tables only** (`kc2`, `electricity`, `spambase`, `kr-vs-kp`, `credit-g`, `mimic-sofa`: the 18 variants, seed 11). It chooses nothing: a way that looks better here is a candidate, to be registered and run on tables this did not touch.

## The two ways, from the code

| | This repository | OTBench (`methods/tabpfn_unsupervised`, commit `5aa0cc4`) |
|---|---|---|
| Predictors | one a column, on the training rows where it is observed | the same, through `density_` |
| Estimators | 8 | 1 |
| The row's other gaps | left empty | filled by the columns already imputed, one pass in table order |
| Number | predictive mean | sample at temperature 1e-9: inside the most probable bar, near the mode |
| Class | most probable | drawn from the untempered probabilities |
| Draws | 1 | 3 |

Two differences are not covered. OTBench fills the training table's own gaps before fitting, and its target column is among the features. Its tables are nearly complete in training; at this project's 20 to 80% that filling would teach the predictors the fill, so every arm leaves those gaps empty, as `tabpfn-extensions` 0.7.0 does. No arm sees the label.

## Arms

`e<8|1>_<alone|fed>_<readout>`; `alone` with mean, median, near and draw (temperature 1), `fed` with mean and near; near and draw three times, their scores averaged, never their fills. All arms of one size share the fitted predictors and the forward pass.

- **Reference:** `e8_alone_mean`, the way E270 ran.
- **OTBench's way:** `e1_fed_near`.
- **Where a gap comes from, one step at a time:** size, `e1_alone_mean` against `e8_alone_mean`; feeding, `e1_fed_mean` against `e1_alone_mean`; sampling, `e1_alone_near` against `e1_alone_mean`.
- **Other readouts:** median, and a draw.

## Read

- **By construction,** a sampled fill is worse than the mean on squared error and a drawn class worse than the likeliest one, so `impute_score` favours `mean`. The sampled arms are for `sw_score` and `dist_score`.
- Per arm: median relative difference over the variants, and variants better / no difference / worse by Nadeau–Bengio at 1/4 over the five folds. One seed: no Wilcoxon, no Holm, no call.

## Checks before any arm is compared

- `e8_alone_mean` gives back the wrapper's own v3.5 fills on `kc2`, `credit-g` and `kr-vs-kp` at 60nan (seed 11), within a tolerance: rows asked together move a fill slightly, and the CPU differs from the GPU.
- One column's prediction equals `density_`'s, on the same rows.

## Expected

`e1_fed_near` behind on `impute_score` by 10% or more, most of it from sampling; feeding within 2% either way; `median` ahead on MAE and behind on `impute_score`; the draws ahead of the mean on `dist_score` and, less surely, on `sw_score`.

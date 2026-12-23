# GAIN on B2's folds (E253; S2 of the four-baseline protocol; pre-registered 2026-12-23 02:31 GMT-3)

Written and committed before the grid started. No score of GAIN on Blocks 1–3 has been computed.

- **The user's go (2026-12-23), verbatim excerpt:** "Se o S0 do GAIN passar 100% verde e todas as 6 dobras ficarem abaixo de 60 min (e o ambiente de checagem
  oficial rodar limpo), congelar no ticket, commitar e disparar automaticamente os 216 itens do GAIN (Blocos 1–3)".
- **Imputer:** the PyTorch `GainImputation` of `hyperimpute==0.1.17` (not `GainPlugin`) in a subclass that passes `loss_alpha=100` to the model, which the stock
  class drops (it always trains at 10). Batch 128, hint 0.9, 10,000 iterations. **Inductive:** fit and min-max on the fold's training rows only. Categories one-hot
  over the training vocabulary, filled by argmax.
- **Frozen code:** `/scratch/diogoneiss/trident-external-imputers/gain/worker.py`, SHA-256 `ae3edbf2f9774a3a5db3fc998cc0a7b3af34002dbfada2aabb69a2ec762e606b`; not versioned in git.

## S0, 2026-12-23, all green

| check | result |
|---|---|
| `loss_alpha` read back after fit | 100 in all 11 folds; an independent loop with the same random stream ends in the same weights at 100, others at 10 |
| Official `gain.py` (`jsyoon0823/GAIN@ed53e6d`, unmodified) on its `spam`, 20%, seeds 1–5 | mean RMSE 0.05348 against 0.05335 here, −0.24% (limit 5%) |
| `cmc_60nan` fold 1 | 1,634 cells, 1,274 categorical, all filled with training categories |
| Six timings, one thread | 12 to 92 s on the quieter run (127 s on the other), under 0.5 GB |

- **The equivalence cannot show the `loss_alpha` bug:** the stock class at 10 is also within 5% (+1.7%). The first row is the evidence for the correction.
- **Seed 8, tried beside the five specified, ends in NaN in the official code:** TensorFlow's graph optimiser drops a 1e-8 inside a logarithm. With the optimiser off it
  gives 0.05206 against 0.05191 here. The agent counted the official environment as clean, since the five specified seeds ran clean.
- **One defect fixed before the grid:** a numerical column constant in training divided a different test value by 1e-8 and spoiled its row. The network is now
  shown the training constant (11 values in 8 folds, all `biodeg`); each use is counted in `result.json`.
- **Kept as specified, unclipped:** test values outside the training range enter the network as they are (735 of 1,080 folds; 35 with a value beyond three times the range).

## Grid

216 items, E242's: Block 1 (144), Block 2 (48), Block 3 (24), seeds 7001–7003, five folds. medusa1's CPU, one thread per worker, 60 minutes per fold, own work
directory `/scratch/diogoneiss/explore/e253-gain/`, fills exported, mean/mode equal to B2's at 1e-6 before the read.

## Read once

As E242 ([123](123-hyperimpute-on-b2-folds.md), with its amendment): Wilcoxon over Block 1's 12 tables on `impute_score`, Holm over HyperImpute and GAIN, raw p and 5p
beside; the 48-variant tally; Blocks 2 and 3 by the tally rule; `dist_score`, `sw_score` and MAE beside without a call; a second reading with failed folds at 1.0 if any.

## Before the read (03:37 GMT-3; agent's choices)

- Grid: 1,080 of 1,080 folds, 0 failed, at most 189 s per fold; `loss_alpha` 100 in all; mean/mode equal to B2's on the 72 variants.
- HyperImpute's Block 1 p is recomputed and must print as 0.0522, the value of its own read; Holm then runs over the two raw p. No other number of E242 changes.

## Outcome

Read once, 2026-12-23 03:38 GMT-3, at `0f11940`: [report](../../reports/e253-gain.md). 1,080 folds, 0 failed.

| block | better / none / worse | call |
|---|---|---|
| 1 | 44 / 4 / 0 of 48 | **B2 ahead**: raw p 0.000488, Holm p 0.000977, median table gap −24.2% |
| 2 | 16 / 0 / 0 of 16 | **supported** |
| 3 | 8 / 0 / 0 of 8 | **supported** |

- HyperImpute's Block 1 after Holm: p 0.0522, **no call**, as in [123](123-hyperimpute-on-b2-folds.md).
- Beside: `dist_score` 34 / 9 / 5 and `sw_score` 33 / 13 / 2 on Block 1; better on every variant of Blocks 2 and 3.

# DiffPuter as a black box: sanity check S0 (2026-12-24, GMT-3)

Asked for by the user on 2026-12-23. **S0 passes on its formal criterion; the older unpaired comparison fails, on one seed.** No score of DiffPuter's fills was computed on any
benchmark table. No scored grid was started: the GPU-hour ceiling is the user's to set.

- **Project:** `/scratch/diogoneiss/trident-external-imputers/diffputer/` (own `.venv`, not under version control; `worker.py` sha256 `33ee67ce9a746d5d…`, the same in every run
  below). Official code `hengruizhang98/DiffPuter` at `2fa5537` (MIT), never modified. Every departure from it is listed in the project's `README.md`.
- **Settings:** the code's own, no tuning: 10 EM iterations, hidden 1024, 50 diffusion steps, mean of 20 samples (the first is saved apart), up to 10,001 epochs an iteration,
  patience 500 on the training loss, batch 4096, always the last iteration.
- **Inductive:** scaling, categories and network come from the training fold; the test rows are only completed.

## Checks

| check | result |
|---|---|
| **Formal criterion**, fixed by the user before any equivalence result was opened: same seed, split and mask as `main.py`, last out-of-sample RMSE within 1% | **pass**: difference 0.0 in seeds 1, 2 and 3, and in all 10 iterations of each |
| Training loop is `main.py`'s, bit by bit (part of the criterion; small network, CPU) | **pass** (rerun 2026-12-24, 9 of 9 adapter tests) |
| Unpaired comparison, 3 seeds a side, means within 5% (first criterion; published as it came, not repeated, decides nothing) | **fail**: +97.3% |
| Categorical path, `cmc_60nan`, fold 1 | pass: 1,274 categorical and 360 numerical cells, all finite or in the vocabulary, 0 codes outside it |
| Mean/mode against B2's runs, the six timing variants | 0 mismatched at 1e-6 |
| Adversarial review (leakage, scaler and vocabulary per fold, seeds, `induced` population) | no defect that invalidates the timings or the equivalence |

## Equivalence: California, MCAR 30%, split 0, out-of-sample RMSE of the last iteration

| seed | `main.py` | worker, paired | worker, its own random stream | MAE: `main.py` | MAE: worker, own stream |
|---|---|---|---|---|---|
| 1 | 0.5420 | 0.5420 | **2.3169** | 0.3334 | 0.3942 |
| 2 | 0.5463 | 0.5463 | 0.5474 | 0.3362 | 0.3379 |
| 3 | 0.6410 | 0.6410 | 0.5467 | 0.3388 | 0.3369 |
| mean | 0.5764 | 0.5764 | 1.1370 | 0.3361 | 0.3564 |
| median | 0.5463 | 0.5463 | 0.5474 | 0.3362 | 0.3379 |

- **The paired arm covers** the worker's scaling, training loop and EM, and upstream's own `impute_mask`. It replaces three pieces of the shipped path: the seeding, the batch order (`torch.randperm`
  on the GPU) and the wrapper that averages the 20 samples. Read side by side, the two wrappers differ in the order of the sum (about 1e-7) and in a network `main.py` initialises
  for every sample, which only consumes random numbers. The shipped path as a whole ran at full settings in the three unpaired runs alone.
- **The 2.32 is unexplained.** The official code spikes too: 3 of its 30 iteration scores are above 0.9 (1.10, 1.10, 0.99; seed 1 twice, seed 2 once), and it recovers in the next one.
  The worker's is more than twice the largest of those, and its MAE (0.394) is above theirs (0.347 to 0.357). A spike at the last iteration stays in the answer. The run saved only its
  last score, so whether it had spiked before is unknown. One in three runs cannot tell whether the worker's stream spikes more often than `main.py`'s.
- **Low power does not explain it either.** With the measured spread between official seeds (coefficient of variation 9.7%, not the 20% assumed when the criterion was changed), identical
  arms miss the 5% rule about 53% of the time (lognormal simulation; 56% drawing from the official iterations 5 to 10), but by a few percent, not by 97%. **The 76% quoted
  earlier assumed 20% and is not confirmed.** What stands is that three unpaired seeds are a poor test of equality.
- **Limits:** California is not in the official repository; the table is `housing.csv` of `ageron/handson-ml2` (sha256 checked), in the layout of upstream's `Info` file. The equivalence covers numerical columns; a mixed table was held to `main.py` only at small scale on the CPU. The official split puts 207 rows in both training and test, in both arms. The official runs loaded data in one process instead of four, which gave the same scores
  to the last digit in a short trial.

## What the worker changes from `main.py`

- `verbose` is gone from `ReduceLROnPlateau` (PyTorch removed it).
- Every generator is seeded from `(seed, fold)`; `main.py` sets no seed.
- A column constant in training gets sd 1 (`main.py` divides by 0). **A categorical column with no observed training value fails the fold.**
- Categories are coded over the training fold, not the whole table. One unseen in training is a gap; a decoded code outside the vocabulary becomes the training mode.
- The data stay on the GPU and `torch.randperm` replaces the DataLoader's four processes.
- The best epoch's weights are kept in memory, not in `model.pt`.
- The test rows are sampled once, after the last iteration; `main.py` also samples them after every other one, only to print scores.

Minor findings of the review, not fixed: a failing `nvidia-smi` ends the timing queue; the check of the fills tests finite numbers and known categories, not whether a number is plausible.

## Time: fold 1, seed 7001, alone on an RTX 5090

| variant | seconds | training | sampling | epochs, 10 iterations | peak VRAM reserved, MB | outcome |
|---|---|---|---|---|---|---|
| `climate-model-simulation-crashes_20nan` | 316 | 83 | 207 | 32,293 | 378 | pass |
| `cmc_60nan` | 362 | 78 | 258 | 28,571 | 442 | pass |
| `splice_80nan` | 502 | 100 | 370 | 26,127 | 548 | pass |
| `texture_60nan` | 815 | 137 | 646 | 23,276 | 666 | pass |
| `letter_80nan` | 2,578 | 626 | 1,873 | 32,385 | 834 | pass |
| `letter_40nan` | 2,692 | 722 | 1,894 | 37,037 | 866 | pass |

No fold met the 60-minute limit. `letter` uses 75% of it, so on a slower or shared card it could time out, and it is over half of Rung 2. No iteration reached 10,001 epochs (largest 4,627). Sampling, whose cost grows with the rows, takes 65 to 79% of the time. VRAM leaves
out the CUDA context. No other process was on the card.

## Projection

Seconds a fold interpolated on the table's rows from five of the six timings, one fold at a time per card.

| rung | folds | GPU-hours, RTX 5090 | hours on 4 cluster cards |
|---|---|---|---|
| 1: Block 1 at `40nan` | 180 | 24.0 | 6.0 |
| 2: Block 3 (`marf_60nan`, `probit_60nan`) | 120 | 40.8 | 10.2 |
| 3: Block 1 at `60nan` | 180 | 24.0 | 6.0 |
| all | 480 | 88.8 | 22.2 |

- `letter` alone is 22.4 of Rung 2's 40.8 hours.
- One timing a variant, and epochs differ between folds: allow 10 to 25%. The cluster column assumes cards as fast as medusa1's and perfect division.
- Several folds share a card's memory easily (under 1 GB each); the gain in throughput was not measured.

## Decisions left to the user

1. The ceiling in GPU-hours, and with it which rungs run.
2. Whether a grid read by `impute_score` is acceptable. It is built on RMSE, so one spike in one fold can decide a table. MAE and medians would be read beside it, by a rule
   fixed before the first score.
3. Whether to look into the 2.32 first, with more seeds or a record of each iteration's score. Seed 1 was not rerun, as instructed.

S0 stops here.

## Investigation of the 2.32: registered 2026-12-24, 10:27 GMT-3, before any extra run

**Question:** is the 2.32 a defect of our worker or the method's own instability? California, MCAR 30%, split 0, full settings, as above.

- **Runs:** seeds 4 to 9 in both arms (`main.py`; our worker on its own random stream), and our seed 1 again as a diagnosis, which replaces nothing above. Every run keeps the out-of-sample RMSE of
  **each** of the 10 iterations and the final filled values. Scoring an iteration must not change the worker's random stream.
- **Machines (11:16, before any run):** seeds 1, 4 and 5 on medusa1; seeds 6 to 9 may run on the cluster, also on RTX 5090s. Both arms of a seed always run on the same machine.
- **Spike:** an iteration with out-of-sample RMSE above 0.9, the line used above.
- **Instability of the method, no defect of ours, if all three hold:** (1) `main.py` spikes again in the new seeds; (2) our share of spiked iterations is not above `main.py`'s at one-sided p < 0.05,
  with whole runs permuted between the arms (seeds 4 to 9); (3) in our spiked final answers at most 1% of the hidden cells carry at least half of the squared error, as extreme samples would, and not a
  whole column or a scaling slip.
- **Otherwise: not cleared,** and the worker is searched for the cause. If none of our new finals spikes, (3) is read on seed 1's repeat; if that does not spike either, (3) is reported as not testable and the
  verdict is "not cleared", since the rule asks for all three.
- **No verdict at all** if our last watched score is not the score of the worker's own answer: the scoring would have moved its random stream.
- **Reported beside:** the largest spike of each arm. Six seeds a side can only see a large difference in frequency.
- **Ceiling, the user's rule:** if cleared, Rung 1 alone (Block 1 at `40nan`, 180 folds, about 24 GPU-hours), started only on the user's go after this section's result. No Rung 2 or 3 for now.

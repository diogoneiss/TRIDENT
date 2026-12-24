# DiffPuter as a black box: sanity check S0 (2026-12-24, GMT-3)

**Update, 2026-12-24, 16:27 GMT-3: the investigation of the 2.32 ended "not cleared" (last section). Rung 1 was not started.**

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

(Items 1 and 3 were settled later: Rung 1 alone if cleared, and the investigation below, which did not clear it.)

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

## Result of the investigation (2026-12-24, 16:27 GMT-3): not cleared

13 of 13 runs ended without a failure and the report ran once (`spike.py report`). **The verdict is "not cleared": conditions 2 and 3 fail. Rung 1 does not start.** Our worker spiked in 19 of 60
iterations, `main.py` in 4 of 60 (p = 0.012). Of the final answers, 3 of our 6 are above 0.9 (0.93, 3.02, 9.74) and none of `main.py`'s. Seeds 1, 4 and 5 ran on medusa1, 6 to 9 on the cluster, with
the same `worker.py`. The report as printed:

Out-of-sample RMSE by iteration; bold: RMSE above 0.9

| run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| upstream 4 | 0.6701 | 0.5736 | 0.5639 | 0.5504 | 0.5494 | 0.5417 | 0.5437 | 0.5417 | 0.5470 | 0.5456 |
| upstream 5 | 0.6731 | 0.5814 | 0.5590 | **1.8755** | 0.5465 | 0.6008 | **1.7529** | 0.5600 | 0.5451 | 0.5532 |
| upstream 6 | 0.6924 | 0.6880 | 0.6142 | 0.5467 | 0.5480 | 0.5459 | 0.5774 | 0.5708 | 0.7285 | 0.5437 |
| upstream 7 | 0.6765 | 0.5786 | 0.5573 | 0.7177 | **11.7661** | 0.5824 | 0.5499 | 0.5457 | 0.5508 | 0.5442 |
| upstream 8 | 0.6660 | 0.5898 | 0.5634 | **4.1446** | 0.5526 | 0.7849 | 0.5523 | 0.5386 | 0.5391 | 0.5834 |
| upstream 9 | 0.6743 | 0.8455 | 0.5512 | 0.5592 | 0.5471 | 0.5397 | 0.5469 | 0.5480 | 0.5420 | 0.5466 |
| ours 4 | 0.6746 | 0.6221 | **4.7656** | 0.5609 | 0.5932 | **1.0260** | **4.0520** | **4.2288** | 0.5501 | 0.5526 |
| ours 5 | 0.6805 | 0.5812 | 0.6120 | 0.5437 | 0.5570 | **1.2678** | 0.5497 | **1.4313** | **314.9727** | **0.9256** |
| ours 6 | 0.6607 | 0.5793 | 0.5713 | 0.5499 | 0.5436 | **0.9487** | **3.8641** | **2754.0100** | **10.6404** | **3.0230** |
| ours 7 | 0.6658 | 0.5871 | 0.5590 | 0.5481 | 0.5438 | 0.5421 | 0.5616 | 0.5420 | 0.6157 | 0.5689 |
| ours 8 | 0.6876 | **1.4437** | 0.5589 | 0.5493 | 0.5500 | **1.8743** | **31.4883** | 0.5471 | 0.5635 | 0.5688 |
| ours 9 | 0.6662 | 0.5820 | 0.5542 | 0.5562 | **2.1541** | **1.6749** | 0.5470 | 0.5473 | 0.5399 | **9.7437** |
| ours 1 | 0.6769 | 0.5961 | 0.7880 | 0.5565 | 0.6425 | 0.5447 | 0.5453 | 0.5468 | 0.5474 | **2.3169** |

Out-of-sample MAE by iteration; bold: RMSE above 0.9

| run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| upstream 4 | 0.4626 | 0.3642 | 0.3447 | 0.3410 | 0.3402 | 0.3321 | 0.3352 | 0.3324 | 0.3371 | 0.3312 |
| upstream 5 | 0.4630 | 0.3733 | 0.3461 | **0.3762** | 0.3383 | 0.3669 | **0.3602** | 0.3481 | 0.3373 | 0.3352 |
| upstream 6 | 0.4753 | 0.3768 | 0.3478 | 0.3355 | 0.3362 | 0.3357 | 0.3376 | 0.3386 | 0.3432 | 0.3340 |
| upstream 7 | 0.4684 | 0.3686 | 0.3452 | 0.3617 | **0.4426** | 0.3784 | 0.3467 | 0.3378 | 0.3420 | 0.3350 |
| upstream 8 | 0.4606 | 0.3729 | 0.3474 | **0.5219** | 0.3424 | 0.3441 | 0.3328 | 0.3306 | 0.3308 | 0.3355 |
| upstream 9 | 0.4615 | 0.3726 | 0.3407 | 0.3409 | 0.3335 | 0.3303 | 0.3353 | 0.3336 | 0.3309 | 0.3373 |
| ours 4 | 0.4636 | 0.3739 | **0.4102** | 0.3445 | 0.3494 | **0.3433** | **0.3897** | **0.4132** | 0.3388 | 0.3357 |
| ours 5 | 0.4644 | 0.3652 | 0.3489 | 0.3341 | 0.3385 | **0.3514** | 0.3367 | **0.3562** | **18.2988** | **0.7028** |
| ours 6 | 0.4580 | 0.3677 | 0.3469 | 0.3355 | 0.3346 | **0.3459** | **0.4469** | **32.2801** | **6.1027** | **1.7365** |
| ours 7 | 0.4675 | 0.3707 | 0.3435 | 0.3352 | 0.3327 | 0.3332 | 0.3374 | 0.3328 | 0.3406 | 0.3371 |
| ours 8 | 0.4699 | **0.3967** | 0.3456 | 0.3377 | 0.3356 | **0.3726** | **0.6060** | 0.3389 | 0.3353 | 0.3357 |
| ours 9 | 0.4558 | 0.3712 | 0.3411 | 0.3348 | **0.3798** | **0.3718** | 0.3383 | 0.3364 | 0.3314 | **0.5414** |
| ours 1 | 0.4729 | 0.3729 | 0.3522 | 0.3417 | 0.3387 | 0.3332 | 0.3337 | 0.3357 | 0.3354 | **0.3942** |

Epochs (main.py prints none) by iteration

| run | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| ours 4 | 2043 | 1432 | **2415** | 2741 | 1381 | **2272** | **3666** | **2096** | 2888 | 1778 |
| ours 5 | 2097 | 2121 | 1980 | 2429 | 1602 | **2113** | 2024 | **2092** | **2221** | **3196** |
| ours 6 | 2712 | 2834 | 1708 | 2610 | 2519 | **2099** | **1252** | **2957** | **675** | **2707** |
| ours 7 | 3086 | 1493 | 1550 | 2351 | 2957 | 2421 | 2052 | 2631 | 1832 | 2047 |
| ours 8 | 2242 | **1799** | 2087 | 2188 | 1496 | **1956** | **1703** | 2245 | 1727 | 1817 |
| ours 9 | 3022 | 1889 | 2100 | 3243 | **1764** | **3093** | 1911 | 1507 | 1956 | **1515** |
| ours 1 | 1928 | 1581 | 1453 | 1617 | 1948 | 1843 | 2140 | 2334 | 1924 | **1171** |

- upstream, seeds 4 to 9: 4 of 60 iterations spiked, by run [0, 2, 0, 1, 1, 0]; largest score 11.7661 (seed 7, iteration 5)
- ours, seeds 4 to 9: 19 of 60 iterations spiked, by run [4, 4, 5, 0, 3, 3]; largest score 2754.0100 (seed 6, iteration 8)
- ours, the last score against equivalence.ours' own sampling of the same draws: equal in every run
- ours 1 repeated: RMSE 2.3169, was 2.3169; its epochs were [1928, 1581, 1453, 1617, 1948, 1843, 2140, 2334, 1924, 1171]

1. main.py spikes in the new seeds: holds.
2. Our share of spiked iterations is not above main.py's: does NOT hold, p = 0.0119.
3. At most 1% of the hidden cells carry half of the squared error of our spiked answers: does NOT hold.
   - seed 5: 1576 of 17295 hidden cells (9.112%) carry half of the squared error: housing_median_age 350, longitude 250, median_house_value 231, median_income 218, latitude 191, population 135, total_bedrooms 81, households 64, total_rooms 56; largest error 12.8 sd
   - seed 6: 645 of 17295 hidden cells (3.729%) carry half of the squared error: population 645; largest error 20.6 sd
   - seed 9: 3 of 17295 hidden cells (0.017%) carry half of the squared error: population 3; largest error 649.1 sd

**Not cleared**

### Search for the cause, by reading only (after the result, exploratory)

- **No defect found yet.** `paired.py` is `worker.py`'s scaling, training loop, EM and sampler, and equals `main.py` to the last digit in 30 of 30 iterations. What it replaces is therefore all that is left
  to blame: the seeding, the batch order (one `torch.randperm` an epoch, where `main.py` seeds a new generator an epoch) and the random draws `main.py` spends on scores and on networks it
  initialises for every sample. Read line by line, none of them should change how often a spike happens.
- **Training length does not differ between the two random streams:** mean 2,244 epochs an iteration on `main.py`'s stream (30 iterations, `paired.py`) and 2,165 on ours (90), p = 0.52 with whole
  runs permuted. Our spiked iterations did not train for less either (p = 0.45). So the early stopping is not the cause, and what is left is the batch order, the sampling or chance.
- **Whether a bad iteration feeds the next one is untested for our worker:** its fills of the training rows were not scored. `main.py` recovered from in-sample RMSE of 8.7, 9.3 and 12.0.
- **`main.py`'s own fills of the training rows spike too:** in-sample RMSE above 0.9 in 7 of its 60 iterations, up to 12.0 (seed 7, iteration 5). The instability is the method's; what is not explained is our higher frequency.
- **Chance is not excluded.** Six runs a side, and p = 0.012 is not overwhelming. The rule was fixed before the runs and stands.

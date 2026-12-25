# Between TabPFN v3.5's mean and one draw

Exploration (no ticket, ADR or log entry), 2026-12-25 GMT-3. Item 2 of [the proposals](2026-12-25-next-experiments.md): is there a fill that
keeps most of the mean's cell accuracy and most of the draw's distribution, and does the same step help B2, which gives only a point?

**Answer:** for numbers, in part: go half-way from the mean to its quantile map. It costs 2.6% of `impute_score`, takes 18% off `sw_score` and leaves
the classifiers where they were. It fails on `kc2`. For classes nothing here is free. B2 gains about as much as v3.5.

**"Most of both" is not met by the half-map:** where the draw gains (11 variants with numbers, `kc2` not among them), the half-map takes 44% of the draw's `sw_score` gain for 6% of its
`impute_score` cost, the full map 75% for 34%. By the rule fixed before reading (the smaller of gain and cost avoided) the full map is first (63%), then the half-map (44%) and
mix 0.5 (43%). The rule was only set to pick a mix. The half-map is preferred here for its low cost and its PR-AUC, after the scores were seen.

**One seed (11), exploration tables only.** The intervals see the five folds, not another seed.

## What was compared

18 variants, fills made from E271's stored mean and three draws and from B2's stored fills (`f1-b2`). No model was refitted, and no hidden truth enters a fill.

- **Mix, w = 0.25, 0.5, 0.75:** a number is (1 - w) mean + w draw. A class is the drawn one with probability w, else the most probable.
- **Map:** a column's fills in the fold, by rank, become the quantiles of the training rows' observed values. **Half-map:** the average of the fill and its map. Classes stay as they are.
- **Controls:** a random observed value (blind), and the column's truths shuffled.
- **Check:** on all 18 variants the mean and each draw gave back E271's five scores, and B2 its `impute_score` and MAE (relative 1e-6).

## Numbers

Median change over variants, then better / none / worse by the Nadeau-Bengio interval. The maps are read on the 15 variants that have numbers
(`kr-vs-kp` is all classes, so they change nothing there). PR-AUC is the difference averaged over E268's four classifiers, 14 variants (11 for the maps).

| against v3.5's mean | `impute_score` | MAE | `sw_score` | PR-AUC |
|---|---|---|---|---|
| mix 0.25 | +5.5% (0 / 5 / 13) | +2.3% | -7.7% (14 / 4 / 0) | not run |
| mix 0.5 | +14.1% (0 / 4 / 14) | +7.8% | -21.3% (14 / 4 / 0) | -0.0140 (1 / 7 / 6) |
| mix 0.75 | +24.3% (0 / 4 / 14) | +15.9% | -41.0% (14 / 4 / 0) | not run |
| draw | +36.9% (0 / 4 / 14) | +25.9% | -53.9% (14 / 3 / 1) | -0.0248 (0 / 6 / 8) |
| **half-map** | **+2.6% (0 / 8 / 7)** | +0.8% | **-18.4% (11 / 2 / 2)** | **-0.0012 (0 / 10 / 1)** |
| map | +12.3% (0 / 3 / 12) | +9.4% | -36.7% (11 / 1 / 3) | -0.0083 (0 / 10 / 1) |
| blind | +63.7% (0 / 2 / 16) | +69.1% | -29.0% (11 / 1 / 6) | not run |
| *against B2:* half-map | +3.9% (0 / 5 / 10) | +0.5% | -20.6% (11 / 4 / 0) | not run |
| *against B2:* map | +16.2% (0 / 4 / 11) | +8.8% | -36.2% (11 / 3 / 1) | not run |

`impute_score` / `sw_score`, medians over the group's variants, lower is better:

| | `kc2` (4) | the other numerical (7) | `credit-g` (3) | `kr-vs-kp` (3) | `mimic-sofa` (1) |
|---|---|---|---|---|---|
| mean | 0.547 / 0.315 | 0.884 / 0.735 | 0.935 / 0.756 | 0.814 / 0.508 | 0.870 / 0.720 |
| mix 0.5 | 0.685 / 0.335 | 0.985 / 0.641 | 1.075 / 0.503 | 0.962 / 0.283 | 0.993 / 0.534 |
| draw | 0.900 / 0.414 | 1.067 / 0.329 | 1.285 / 0.338 | 1.103 / 0.159 | 1.253 / 0.310 |
| half-map | 0.570 / 0.346 | 0.917 / 0.537 | 0.957 / 0.663 | as above | 0.909 / 0.540 |
| map | 0.705 / 0.472 | 0.983 / 0.372 | 1.021 / 0.577 | as above | 1.026 / 0.411 |
| B2 | 0.637 / 0.427 | 0.903 / 0.685 | 0.997 / 0.744 | 0.857 / 0.418 | 0.885 / 0.690 |
| B2 half-map | 0.660 / 0.404 | 0.945 / 0.542 | 1.026 / 0.633 | as above | 0.933 / 0.514 |
| B2 map | 0.750 / 0.494 | 0.999 / 0.308 | 1.100 / 0.512 | as above | 1.044 / 0.397 |
| blind | 1.466 / 1.176 | 1.343 / 0.346 | 1.332 / 0.354 | 1.410 / 0.233 | 1.374 / 0.411 |
| shuffled truth | 1.397 / 1.169 | 1.394 / 0.250 | 1.312 / 0.295 | 1.403 / 0.207 | 1.387 / 0.392 |

## Reading

- **The half-map gives a better trade than the half mix.** On the 15 variants with numbers it is 8.5% ahead of mix 0.5 on `impute_score` (10 / 5 / 0) and level on `sw_score` (+3.0%, 4 / 5 / 6).
  Part of that lead is the classes, which the mix draws and the half-map leaves alone: on the 8 variants without classes it is 6.9% (3 / 5 / 0). On `credit-g` at 60 and 80nan the mix is far ahead on `sw_score` (the half-map's is 29% and 48% higher).
- **Why a mix pays more:** a number's extra squared error grows with w², so w = 0.5 pays about a third of the draw's cost for half its gain. A class pays in proportion to w: on `kr-vs-kp`, half the cost for two thirds of the gain or a little more.
- **The gain is in distribution only.** No arm beats the mean downstream, and the blind fill also gains `sw_score` (-29.0%). A lower `sw_score` alone does not say that a fill is better. The half-map is still behind the shuffled truth on it on 8 of 15 variants (6 / 1 / 8).
- **`kc2`:** on the five-fold mean, the map worsens `sw_score` on all four variants and the half-map on three; by the interval, on three and two. The draw is worse there too, on all four (by the interval, on one). B2's half-map lowers it on two and raises it on two, none by the interval. Even the shuffled truth scores 1.17 there, worse than mean/mode, so the right spread without the right row does not help on this table. Size alone does not explain it: `credit-g` has 1,000 rows against 522 and gains at all three rates. The cause is open; long tails and strongly related columns are guesses, not tested.
- **By rate** the half-map holds at 20, 60 and 80nan (`sw_score` -17%, -22%, -22%).
- **By mechanism:** the map assumes that hidden values are spread as the observed ones. Under self-masking it still helps `spambase` and hurts `kc2`: two variants say nothing general. MAR and censoring were not tried.
- **Limits of the map:** it needs a batch of rows, since a rank has no meaning for one row alone.
- **Ties follow the row order, which can carry the truth.** `electricity` is sorted by `date`, and at 80nan about 4 in 10 of v3.5's fills are tied. Breaking ties at random there moves the half-map from +3.7% to +4.0% on `impute_score` and from -33.8% to -34.1% on `sw_score`, so nothing here changes. On `spambase` and `kc2` at 80nan it changes nothing visible.
- **The proposals note has a label wrong:** its "half-way between mean and draw cost 2.6% and gained 25%" is the probe's half-**map**. The probe's half mix cost 9.7% and gained 13%, with the classes left at the mean's.
- **Not run downstream:** `mimic-sofa` (no complete table), `electricity` (about 40 minutes of forests a variant), B2's maps, mixes 0.25 and 0.75. The half-map was added after the cell scores were seen, before any PR-AUC.

## What to confirm next

**One arm, weight 0.5: the half-map of v3.5's mean for numbers, the most probable class for classes.** Same step on B2 beside it.

- **Why 0.5:** it is the only weight tried for the half-map, and it cost little. Among the mixes 0.5 also won by the rule fixed before reading: it keeps 47% of both ends, against 18% for 0.25 and 37% for 0.75. A search over weights on the confirmation tables would spend them.
- **Where:** Block 1, seeds 7001 to 7003, on E275's stored fills and B2's. CPU only, no new model run.
- **Claims to test:** `sw_score` ahead of the mean, and PR-AUC not behind it by more than a margin fixed in advance. `impute_score` will be a little worse, so the ticket should say how much is acceptable.
- **Fix before any score:** what to do with tables like `kc2`. Either no exception, or a rule that reads no truth of a hidden cell. I have no such rule to propose yet.
- **Also fix:** break ties by a seeded random order, not by row, since a confirmation table may be sorted too.
- **Beside it:** MAR and censoring, where the map's assumption fails, with the blind fill and the shuffled truth.

Code: `scripts/explore/mean_to_draw.py` (`cells` 2 minutes, `downstream` 12 minutes at 3 to 4 processes, then `read --draft`).

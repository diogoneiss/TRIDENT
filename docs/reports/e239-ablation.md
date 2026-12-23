# E239 · B2 one component at a time on Block 2 (ticket 121)

Not held out: B2 was chosen on Block 2 and every table here has been read. The study explains B2 and chooses nothing; one change at a time does not measure interactions.

Gap = (A − B) / B of paired fold means (negative: A ahead); better / none / worse = variants whose Nadeau–Bengio 95% interval (15 fold pairs, test/train 1/4) says better / none / worse for A.

## 1. Coverage

- `e236-b2-b2`: 48 / 48 cells ready. Not ready: none.
- `e236-b2-v2`: 48 / 48 cells ready. Not ready: none. Recorded configuration against B2's: EPOCHS_DECODE 750 → 450, EPOCHS_PRE 0 → 300.
- `e239-norow`: 48 / 48 cells ready. Not ready: none. Recorded configuration against B2's: MASK_RULE row → dynamic.
- `e239-nople`: 48 / 48 cells ready. Not ready: none. Recorded configuration against B2's: NUMERICAL_EMBEDDING ple → linear.
- `e239-nogelu` (as e239-nogelu-medusa1): 48 / 48 cells ready. Not ready: none. Recorded configuration against B2's: ACTIVATION gelu → relu.
- `e239-pre` (as e239-pre-medusa1, e239-pre-slurm): 48 / 48 cells ready. Not ready: none. Recorded configuration against B2's: EPOCHS_PRE 0 → 300.
- Every comparison has its 15 fold pairs on every variant.

## 2. Calls (impute_score, A = B2, B = the arm)

- **B2 against `e239-norow` (`MASK_RULE=dynamic`): MIXED: no detectable effect of per-row mask rates**, better / none / worse 5 / 7 / 4 of 16
- **B2 against `e239-nople` (`NUMERICAL_EMBEDDING=linear`): MIXED: no detectable effect of the piecewise-linear embedding**, better / none / worse 4 / 12 / 0 of 16
- **B2 against `e239-nogelu` (`ACTIVATION=relu`): MIXED: no detectable effect of GELU**, better / none / worse 0 / 16 / 0 of 16
- **B2 against `e239-pre` (`EPOCHS_PRE=300`): MIXED: no detectable effect of leaving pre-training out**, better / none / worse 1 / 15 / 0 of 16
- Rule (E236's tally, over 16 variants): supported if A is better on at least half and worse on at most one; refuted if worse on more than better; mixed otherwise.

## 3. By rate, descriptive: impute_score median gap · better / none / worse

| A vs B | all | 20nan | 40nan | 60nan | 80nan |
|---|---|---|---|---|---|
| B2 vs `e239-norow` | -1.2% · 5 / 7 / 4 | +1.7% · 0 / 2 / 2 | +0.6% · 0 / 2 / 2 | -1.9% · 1 / 3 / 0 | -2.4% · 4 / 0 / 0 |
| B2 vs `e239-nople` | -0.0% · 4 / 12 / 0 | -0.2% · 2 / 2 / 0 | +0.1% · 2 / 2 / 0 | +1.1% · 0 / 4 / 0 | -0.2% · 0 / 4 / 0 |
| B2 vs `e239-nogelu` | -0.0% · 0 / 16 / 0 | -0.4% · 0 / 4 / 0 | -0.4% · 0 / 4 / 0 | +0.2% · 0 / 4 / 0 | +0.2% · 0 / 4 / 0 |
| B2 vs `e239-pre` | -0.0% · 1 / 15 / 0 | -0.5% · 0 / 4 / 0 | +0.1% · 1 / 3 / 0 | +0.6% · 0 / 4 / 0 | +0.1% · 0 / 4 / 0 |
| `e239-pre` vs v2 (`e236-b2-v2`) | -0.4% · 4 / 12 / 0 | -1.4% · 2 / 2 / 0 | -1.5% · 2 / 2 / 0 | -0.1% · 0 / 4 / 0 | +0.0% · 0 / 4 / 0 |

The last row holds pre-training on and compares decode lengths (section 1 has the recorded difference); no call.

## 4. Beside, descriptive: median gap · better / none / worse

| A vs B | MAE (z) | dist_score | training seconds (median gap) | variants short of 15 pairs |
|---|---|---|---|---|
| B2 vs `e239-norow` | -0.1% · 4 / 8 / 4 | +2.7% · 0 / 12 / 4 | -28.4% | none |
| B2 vs `e239-nople` | -0.3% · 4 / 12 / 0 | -0.8% · 0 / 16 / 0 | +8.3% | none |
| B2 vs `e239-nogelu` | -0.1% · 0 / 16 / 0 | +0.1% · 0 / 16 / 0 | -15.9% | none |
| B2 vs `e239-pre` | +0.1% · 0 / 16 / 0 | +0.3% · 0 / 16 / 0 | -41.4% | none |
| `e239-pre` vs v2 (`e236-b2-v2`) | -2.0% · 4 / 12 / 0 | -2.3% · 4 / 12 / 0 | +9.8% | none |

Training seconds are indicative only, all from shared cards. `e236-b2-b2`, `e236-b2-v2`, `e239-nogelu` and `e239-pre`'s 20nan ran on medusa1, everything else on the SLURM cluster, where a gap also mixes in the machine.

## 5. By table, descriptive: impute_score median gap · better / none / worse

| A vs B | pendigits | letter | vehicle | biodeg |
|---|---|---|---|---|
| B2 vs `e239-norow` | +0.8% · 1 / 1 / 2 | +0.3% · 2 / 0 / 2 | -1.2% · 1 / 3 / 0 | -1.9% · 1 / 3 / 0 |
| B2 vs `e239-nople` | -1.3% · 2 / 2 / 0 | -0.5% · 2 / 2 / 0 | +3.0% · 0 / 4 / 0 | +0.8% · 0 / 4 / 0 |
| B2 vs `e239-nogelu` | -0.4% · 0 / 4 / 0 | -0.1% · 0 / 4 / 0 | +0.7% · 0 / 4 / 0 | -0.2% · 0 / 4 / 0 |
| B2 vs `e239-pre` | -0.8% · 1 / 3 / 0 | -0.1% · 0 / 4 / 0 | +0.9% · 0 / 4 / 0 | +0.2% · 0 / 4 / 0 |

## 6. Per variant: impute_score means; the arm's mean, B2's gap to it and its Nadeau–Bengio call

| variant | B2 | `e239-norow` | `e239-nople` | `e239-nogelu` | `e239-pre` |
|---|---|---|---|---|---|
| pendigits_20nan | 0.3207 | 0.3099, +3.5% (worse) | 0.3281, -2.3% (better) | 0.3226, -0.6% (none) | 0.3234, -0.8% (none) |
| pendigits_40nan | 0.4138 | 0.4025, +2.8% (worse) | 0.4225, -2.1% (better) | 0.4164, -0.6% (none) | 0.4180, -1.0% (better) |
| pendigits_60nan | 0.5703 | 0.5773, -1.2% (none) | 0.5733, -0.5% (none) | 0.5719, -0.3% (none) | 0.5746, -0.7% (none) |
| pendigits_80nan | 0.8164 | 0.8316, -1.8% (better) | 0.8175, -0.1% (none) | 0.8143, +0.3% (none) | 0.8169, -0.1% (none) |
| letter_20nan | 0.4495 | 0.4407, +2.0% (worse) | 0.4540, -1.0% (better) | 0.4505, -0.2% (none) | 0.4504, -0.2% (none) |
| letter_40nan | 0.5530 | 0.5438, +1.7% (worse) | 0.5576, -0.8% (better) | 0.5542, -0.2% (none) | 0.5535, -0.1% (none) |
| letter_60nan | 0.7107 | 0.7242, -1.9% (better) | 0.7105, +0.0% (none) | 0.7114, -0.1% (none) | 0.7108, -0.0% (none) |
| letter_80nan | 0.8849 | 0.8951, -1.1% (better) | 0.8867, -0.2% (none) | 0.8847, +0.0% (none) | 0.8831, +0.2% (none) |
| vehicle_20nan | 0.4353 | 0.4294, +1.4% (none) | 0.4200, +3.6% (none) | 0.4305, +1.1% (none) | 0.4324, +0.7% (none) |
| vehicle_40nan | 0.5473 | 0.5506, -0.6% (none) | 0.5216, +4.9% (none) | 0.5428, +0.8% (none) | 0.5411, +1.1% (none) |
| vehicle_60nan | 0.6867 | 0.6996, -1.9% (none) | 0.6715, +2.3% (none) | 0.6830, +0.5% (none) | 0.6776, +1.3% (none) |
| vehicle_80nan | 0.8038 | 0.8292, -3.1% (better) | 0.7973, +0.8% (none) | 0.8006, +0.4% (none) | 0.8063, -0.3% (none) |
| biodeg_20nan | 0.6019 | 0.5961, +1.0% (none) | 0.5982, +0.6% (none) | 0.6051, -0.5% (none) | 0.6083, -1.1% (none) |
| biodeg_40nan | 0.6824 | 0.6941, -1.7% (none) | 0.6756, +1.0% (none) | 0.6886, -0.9% (none) | 0.6805, +0.3% (none) |
| biodeg_60nan | 0.7832 | 0.7997, -2.1% (none) | 0.7657, +2.3% (none) | 0.7781, +0.6% (none) | 0.7734, +1.3% (none) |
| biodeg_80nan | 0.9454 | 0.9767, -3.2% (better) | 0.9521, -0.7% (none) | 0.9445, +0.1% (none) | 0.9438, +0.2% (none) |

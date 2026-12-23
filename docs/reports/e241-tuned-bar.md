# E241 · B2 against the simple baselines tuned on validation (ticket 122)

Induced `impute_score`, lower is better; gap = (B2 − opponent) / opponent, negative means B2 ahead. NB: Nadeau–Bengio 95% interval at that test/train ratio (1/4 primary, 2/7 the folds' real ratio); old t: plain t interval with every seed agreeing.

**The calls are against the oracle bar**, whose settings are chosen on the gaps' truth, which H never uses. **The fair comparison with B2 (H) is the masked bar**, whose settings are chosen on masked observed cells, as a deployed model could; it stands beside each call. All three bars pick their best member on the test folds' mean, which favours the bars.

E237 had already read B2 against the untuned bar on these cells (29 / 13 / 6 and 6 / 2 / 0), so on Block 1 at most 29 wins and at least 6 losses were known before any item ran; B2 was chosen with these blocks already read.

## Coverage and checks

- Block 1: 144 / 144 items done, 0 failed; 48 of 48 variants pass every check (folds, finite scores, fold-preprocessing flag, mean/mode equal to the runs' at rtol 1e-6); 44 needed.
- Block 3: 24 / 24 items done, 0 failed; 8 of 8 variants pass every check (folds, finite scores, fold-preprocessing flag, mean/mode equal to the runs' at rtol 1e-6); 8 needed.

## Block 1: 48 variants

### 1.1 Double requirement: win / neither / loss

Win: B2 better than the untuned bar and the tuned bar; loss: worse than either.

| tuned bar | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|
| tuned bar (oracle, carries the call) | 21 / 18 / 9 | 21 / 21 / 6 | 26 / 8 / 14 |
| tuned bar (masked, the fair comparison with H) | 21 / 20 / 7 | 20 / 23 / 5 | 26 / 10 / 12 |

- **Block 1 call (oracle bar, NB 1/4): MIXED, win / neither / loss 21 / 18 / 9 of 48**
- **Beside, the fair comparison with H (masked bar, NB 1/4), same thresholds, no call: MIXED, win / neither / loss 21 / 20 / 7 of 48**
- Rule: supported: at least 26 wins and at most 6 losses; refuted: at least 16 losses or at most 12 wins; mixed otherwise. The other intervals carry no call.

### 1.2 Each bar alone: B2 better / none / worse

| B2 against | median gap | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|
| untuned bar (read in E237) | -5.2% | 29 / 13 / 6 | 28 / 15 / 5 | 35 / 2 / 11 |
| tuned bar (oracle, carries the call) | -3.2% | 21 / 18 / 9 | 21 / 21 / 6 | 26 / 8 / 14 |
| tuned bar (masked, the fair comparison with H) | -3.4% | 21 / 20 / 7 | 20 / 23 / 5 | 26 / 10 / 12 |

### 1.3 Wilcoxon over the tables, the tuned bar alone (secondary; two-sided, called at p < 0.05 on the oracle bar)

| B2 against | tables | median table gap | p | reading |
|---|---|---|---|---|
| tuned bar (oracle, carries the call) | 12 | -3.0% | 0.0771 | no call at 0.05 |
| tuned bar (masked, the fair comparison with H) | 12 | -3.2% | 0.0425 | B2 ahead, significant |

### 1.4 By level and by table, descriptive (NB 1/4)

| group | oracle: gap · better / none / worse | oracle: win / neither / loss | masked: gap · better / none / worse | masked: win / neither / loss |
|---|---|---|---|---|
| 20nan | -4.0% · 4 / 6 / 2 | 4 / 6 / 2 | -3.9% · 4 / 6 / 2 | 4 / 6 / 2 |
| 40nan | -3.4% · 5 / 6 / 1 | 5 / 6 / 1 | -3.3% · 5 / 6 / 1 | 5 / 6 / 1 |
| 60nan | -3.2% · 6 / 4 / 2 | 6 / 4 / 2 | -4.0% · 6 / 4 / 2 | 6 / 4 / 2 |
| 80nan | -0.3% · 6 / 2 / 4 | 6 / 2 / 4 | -1.0% · 6 / 4 / 2 | 6 / 4 / 2 |
| climate-model-simulation-crashes | +1.5% · 0 / 3 / 1 | 0 / 3 / 1 | +1.5% · 0 / 3 / 1 | 0 / 3 / 1 |
| wall-robot-navigation | -4.6% · 4 / 0 / 0 | 4 / 0 / 0 | -4.7% · 4 / 0 / 0 | 4 / 0 / 0 |
| tic-tac-toe | +0.2% · 1 / 2 / 1 | 1 / 2 / 1 | -0.7% · 1 / 2 / 1 | 1 / 2 / 1 |
| mfeat-zernike | -9.3% · 4 / 0 / 0 | 4 / 0 / 0 | -9.6% · 4 / 0 / 0 | 4 / 0 / 0 |
| segment | -4.1% · 2 / 2 / 0 | 2 / 2 / 0 | -4.5% · 2 / 2 / 0 | 2 / 2 / 0 |
| cmc | -1.1% · 0 / 4 / 0 | 0 / 4 / 0 | -2.1% · 0 / 4 / 0 | 0 / 4 / 0 |
| steel-plates-fault | -4.8% · 3 / 1 / 0 | 3 / 1 / 0 | -5.5% · 3 / 1 / 0 | 3 / 1 / 0 |
| wdbc | -7.9% · 3 / 1 / 0 | 3 / 1 / 0 | -8.8% · 3 / 1 / 0 | 3 / 1 / 0 |
| texture | -29.8% · 4 / 0 / 0 | 4 / 0 / 0 | -30.0% · 4 / 0 / 0 | 4 / 0 / 0 |
| churn | +0.1% · 0 / 3 / 1 | 0 / 3 / 1 | -0.0% · 0 / 4 / 0 | 0 / 4 / 0 |
| diabetes | +1.5% · 0 / 2 / 2 | 0 / 2 / 2 | +1.4% · 0 / 3 / 1 | 0 / 3 / 1 |
| splice | +2.1% · 0 / 0 / 4 | 0 / 0 / 4 | +2.0% · 0 / 0 / 4 | 0 / 0 / 4 |

### 1.5 Per variant: impute_score means (NB 1/4 call on each)

| variant | B2 | untuned bar | tuned bar (oracle) | tuned bar (masked) | outcome, oracle | outcome, masked | masked bar's member per seed |
|---|---|---|---|---|---|---|---|
| climate-model-simulation-crashes_20nan | 1.0112 | 1.0000 (worse) | 1.0000 (worse) | 1.0000 (worse) | loss | loss | mean_mode, mean_mode, mean_mode |
| climate-model-simulation-crashes_40nan | 1.0160 | 1.0000 (none) | 1.0000 (none) | 1.0000 (none) | neither | neither | mean_mode, mean_mode, mean_mode |
| climate-model-simulation-crashes_60nan | 1.0138 | 1.0000 (none) | 1.0000 (none) | 1.0000 (none) | neither | neither | mean_mode, mean_mode, mean_mode |
| climate-model-simulation-crashes_80nan | 1.0249 | 1.0000 (none) | 1.0000 (none) | 1.0000 (none) | neither | neither | mean_mode, mean_mode, mean_mode |
| wall-robot-navigation_20nan | 0.5763 | 0.6070 (better) | 0.5988 (better) | 0.5993 (better) | win | win | lgbm_tuned_masked, lgbm_tuned_masked, hgb_tuned_masked |
| wall-robot-navigation_40nan | 0.6286 | 0.6637 (better) | 0.6642 (better) | 0.6654 (better) | win | win | knn_tuned_masked, knn_tuned_masked, knn_tuned_masked |
| wall-robot-navigation_60nan | 0.7116 | 0.7798 (better) | 0.7752 (better) | 0.7786 (better) | win | win | lgbm_tuned_masked, lgbm_tuned_masked, hgb_tuned_masked |
| wall-robot-navigation_80nan | 0.8820 | 0.9266 (better) | 0.8974 (better) | 0.9011 (better) | win | win | hgb_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked |
| tic-tac-toe_20nan | 0.7062 | 0.8519 (better) | 0.7996 (better) | 0.7821 (better) | win | win | knn_tuned_masked, knn_tuned_masked, knn_tuned_masked |
| tic-tac-toe_40nan | 0.8795 | 0.9465 (better) | 0.9041 (none) | 0.9028 (none) | neither | neither | knn_tuned_masked, lgbm_tuned_masked, knn_tuned_masked |
| tic-tac-toe_60nan | 0.9891 | 0.9951 (none) | 0.9593 (none) | 0.9784 (none) | neither | neither | knn_tuned_masked, knn_tuned_masked, hgb_tuned_masked |
| tic-tac-toe_80nan | 1.0411 | 1.0000 (worse) | 1.0000 (worse) | 1.0000 (worse) | loss | loss | mean_mode, mean_mode, mean_mode |
| mfeat-zernike_20nan | 0.2988 | 0.3272 (better) | 0.3219 (better) | 0.3234 (better) | win | win | hgb_tuned_masked, lgbm_tuned_masked, hgb_tuned_masked |
| mfeat-zernike_40nan | 0.4040 | 0.4604 (better) | 0.4563 (better) | 0.4568 (better) | win | win | lgbm_tuned_masked, lgbm_tuned_masked, hgb_tuned_masked |
| mfeat-zernike_60nan | 0.5503 | 0.6266 (better) | 0.6219 (better) | 0.6235 (better) | win | win | hgb_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked |
| mfeat-zernike_80nan | 0.7948 | 0.8639 (better) | 0.8382 (better) | 0.8415 (better) | win | win | lgbm_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked |
| segment_20nan | 0.5354 | 0.5649 (none) | 0.5587 (none) | 0.5594 (none) | neither | neither | hgb_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked |
| segment_40nan | 0.5653 | 0.5896 (none) | 0.5888 (none) | 0.5887 (none) | neither | neither | hgb_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked |
| segment_60nan | 0.6824 | 0.7242 (better) | 0.7181 (better) | 0.7195 (better) | win | win | lgbm_tuned_masked, hgb_tuned_masked, hgb_tuned_masked |
| segment_80nan | 0.8303 | 0.8784 (better) | 0.8656 (better) | 0.8716 (better) | win | win | hgb_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked |
| cmc_20nan | 0.8950 | 0.9622 (better) | 0.9103 (none) | 0.9146 (none) | neither | neither | hgb_tuned_masked, lgbm_tuned_masked, knn_tuned_masked |
| cmc_40nan | 0.9280 | 1.0000 (better) | 0.9353 (none) | 0.9478 (none) | neither | neither | lgbm_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked |
| cmc_60nan | 0.9708 | 1.0000 (none) | 0.9846 (none) | 0.9995 (none) | neither | neither | mean_mode, knn_tuned_masked, mean_mode |
| cmc_80nan | 1.0321 | 1.0000 (none) | 1.0000 (none) | 1.0000 (none) | neither | neither | mean_mode, mean_mode, mean_mode |
| steel-plates-fault_20nan | 0.4410 | 0.4600 (none) | 0.4601 (none) | 0.4606 (none) | neither | neither | hgb_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked |
| steel-plates-fault_40nan | 0.5496 | 0.5959 (better) | 0.5946 (better) | 0.5945 (better) | win | win | lgbm_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked |
| steel-plates-fault_60nan | 0.6648 | 0.7090 (better) | 0.7037 (better) | 0.7075 (better) | win | win | hgb_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked |
| steel-plates-fault_80nan | 0.8224 | 0.8865 (better) | 0.8572 (better) | 0.8659 (better) | win | win | lgbm_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked |
| wdbc_20nan | 0.4923 | 0.5179 (none) | 0.5166 (none) | 0.5129 (none) | neither | neither | lgbm_tuned_masked, lgbm_tuned_masked, hgb_tuned_masked |
| wdbc_40nan | 0.5450 | 0.6065 (better) | 0.6000 (better) | 0.6058 (better) | win | win | lgbm_tuned_masked, hgb_tuned_masked, hgb_tuned_masked |
| wdbc_60nan | 0.6600 | 0.7383 (better) | 0.7341 (better) | 0.7414 (better) | win | win | lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked |
| wdbc_80nan | 0.8386 | 0.8963 (better) | 0.8974 (better) | 0.9073 (better) | win | win | knn_tuned_masked, knn_tuned_masked, knn_tuned_masked |
| texture_20nan | 0.1158 | 0.1365 (better) | 0.1312 (better) | 0.1314 (better) | win | win | lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked |
| texture_40nan | 0.1353 | 0.1813 (better) | 0.1813 (better) | 0.1816 (better) | win | win | knn_tuned_masked, knn_tuned_masked, knn_tuned_masked |
| texture_60nan | 0.1742 | 0.2696 (better) | 0.2651 (better) | 0.2659 (better) | win | win | lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked |
| texture_80nan | 0.2885 | 0.4575 (better) | 0.4547 (better) | 0.4561 (better) | win | win | hgb_tuned_masked, hgb_tuned_masked, hgb_tuned_masked |
| churn_20nan | 0.7703 | 0.8109 (better) | 0.7703 (none) | 0.7710 (none) | neither | neither | lgbm_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked |
| churn_40nan | 0.8462 | 0.8890 (better) | 0.8443 (none) | 0.8455 (none) | neither | neither | lgbm_tuned_masked, lgbm_tuned_masked, hgb_tuned_masked |
| churn_60nan | 0.9104 | 0.9709 (better) | 0.9111 (none) | 0.9134 (none) | neither | neither | lgbm_tuned_masked, lgbm_tuned_masked, hgb_tuned_masked |
| churn_80nan | 0.9892 | 1.0000 (better) | 0.9784 (worse) | 0.9872 (none) | loss | neither | hgb_tuned_masked, hgb_tuned_masked, hgb_tuned_masked |
| diabetes_20nan | 0.8925 | 0.9310 (none) | 0.8904 (none) | 0.8887 (none) | neither | neither | hgb_tuned_masked, hgb_tuned_masked, hgb_tuned_masked |
| diabetes_40nan | 0.9443 | 0.9959 (better) | 0.9417 (none) | 0.9472 (none) | neither | neither | hgb_tuned_masked, lgbm_tuned_masked, hgb_tuned_masked |
| diabetes_60nan | 0.9940 | 0.9982 (none) | 0.9673 (worse) | 0.9701 (worse) | loss | loss | knn_tuned_masked, lgbm_tuned_masked, hgb_tuned_masked |
| diabetes_80nan | 1.0410 | 1.0000 (none) | 0.9924 (worse) | 0.9978 (none) | loss | neither | knn_tuned_masked, mean_mode, knn_tuned_masked |
| splice_20nan | 0.8834 | 0.8534 (worse) | 0.8474 (worse) | 0.8488 (worse) | loss | loss | hgb_tuned_masked, hgb_tuned_masked, hgb_tuned_masked |
| splice_40nan | 0.9280 | 0.9179 (worse) | 0.9167 (worse) | 0.9172 (worse) | loss | loss | hgb_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked |
| splice_60nan | 0.9943 | 0.9676 (worse) | 0.9654 (worse) | 0.9667 (worse) | loss | loss | lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked |
| splice_80nan | 1.0099 | 1.0000 (worse) | 0.9983 (worse) | 1.0000 (worse) | loss | loss | mean_mode, mean_mode, mean_mode |

## Block 3: 8 variants

### 3.1 Double requirement: win / neither / loss

Win: B2 better than the untuned bar and the tuned bar; loss: worse than either.

| tuned bar | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|
| tuned bar (oracle, carries the call) | 6 / 2 / 0 | 5 / 3 / 0 | 7 / 1 / 0 |
| tuned bar (masked, the fair comparison with H) | 6 / 2 / 0 | 6 / 2 / 0 | 7 / 1 / 0 |

- **Block 3 call (oracle bar, NB 1/4): SUPPORTED, win / neither / loss 6 / 2 / 0 of 8**
- **Beside, the fair comparison with H (masked bar, NB 1/4), same thresholds, no call: SUPPORTED, win / neither / loss 6 / 2 / 0 of 8**
- Rule: supported: wins on at least half and at most 1 loss; refuted: more losses than wins; mixed otherwise. The other intervals carry no call.
- MAR alone, win / neither / loss: oracle bar 2 / 2 / 0, masked bar 2 / 2 / 0
- MNAR alone, win / neither / loss: oracle bar 4 / 0 / 0, masked bar 4 / 0 / 0

### 3.2 Each bar alone: B2 better / none / worse

| B2 against | median gap | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|---|
| untuned bar (read in E237) | -4.1% | 6 / 2 / 0 | 6 / 2 / 0 | 7 / 1 / 0 |
| tuned bar (oracle, carries the call) | -3.3% | 6 / 2 / 0 | 5 / 3 / 0 | 7 / 1 / 0 |
| tuned bar (masked, the fair comparison with H) | -3.4% | 6 / 2 / 0 | 6 / 2 / 0 | 7 / 1 / 0 |

### 3.4 By level and by table, descriptive (NB 1/4)

| group | oracle: gap · better / none / worse | oracle: win / neither / loss | masked: gap · better / none / worse | masked: win / neither / loss |
|---|---|---|---|---|
| marf_60nan | -2.5% · 2 / 2 / 0 | 2 / 2 / 0 | -2.5% · 2 / 2 / 0 | 2 / 2 / 0 |
| probit_60nan | -4.1% · 4 / 0 / 0 | 4 / 0 / 0 | -5.0% · 4 / 0 / 0 | 4 / 0 / 0 |
| pendigits | -8.0% · 2 / 0 / 0 | 2 / 0 / 0 | -8.2% · 2 / 0 / 0 | 2 / 0 / 0 |
| letter | -2.6% · 2 / 0 / 0 | 2 / 0 / 0 | -2.7% · 2 / 0 / 0 | 2 / 0 / 0 |
| vehicle | -2.3% · 1 / 1 / 0 | 1 / 1 / 0 | -3.0% · 1 / 1 / 0 | 1 / 1 / 0 |
| biodeg | -2.3% · 1 / 1 / 0 | 1 / 1 / 0 | -2.5% · 1 / 1 / 0 | 1 / 1 / 0 |

### 3.5 Per variant: impute_score means (NB 1/4 call on each)

| variant | B2 | untuned bar | tuned bar (oracle) | tuned bar (masked) | outcome, oracle | outcome, masked | masked bar's member per seed |
|---|---|---|---|---|---|---|---|
| pendigits_marf_60nan | 0.3851 | 0.4120 (better) | 0.4084 (better) | 0.4093 (better) | win | win | hgb_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked |
| pendigits_probit_60nan | 0.5228 | 0.5854 (better) | 0.5828 (better) | 0.5838 (better) | win | win | lgbm_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked |
| letter_marf_60nan | 0.5157 | 0.5386 (better) | 0.5255 (better) | 0.5253 (better) | win | win | lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked |
| letter_probit_60nan | 0.6927 | 0.7208 (better) | 0.7168 (better) | 0.7188 (better) | win | win | lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked |
| vehicle_marf_60nan | 0.4966 | 0.4967 (none) | 0.4956 (none) | 0.4946 (none) | neither | neither | hgb_tuned_masked, lgbm_tuned_masked, hgb_tuned_masked |
| vehicle_probit_60nan | 0.6364 | 0.6715 (better) | 0.6688 (better) | 0.6798 (better) | win | win | hgb_tuned_masked, hgb_tuned_masked, lgbm_tuned_masked |
| biodeg_marf_60nan | 0.6861 | 0.7116 (none) | 0.7085 (none) | 0.7093 (none) | neither | neither | hgb_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked |
| biodeg_probit_60nan | 0.9113 | 0.9248 (better) | 0.9252 (better) | 0.9268 (better) | win | win | lgbm_tuned_masked, lgbm_tuned_masked, lgbm_tuned_masked |


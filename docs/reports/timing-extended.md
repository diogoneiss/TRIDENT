# Extended timing (descriptive, no call)

Computed with `.venv/bin/python -B scripts/explore/timing_extended.py render > docs/reports/timing-extended.md` from `/scratch/diogoneiss/explore/timing-extended-slurm`. Block 1's 12 tables and `gas-drift` at 60nan, and `mimic-wide_natural`, fold 1 only, seed 7001, one item at a time, started between 2026-12-25 04:27:42 -0300 and 2026-12-25 08:42:58 -0300. `exclusive` = at every sample of the item, no other compute process on either card and at most 1 core busy outside its own process tree. 0 of 135 items were not exclusive.

The job is the same for every method: learn from the training rows, then fill the test fold's own gaps once. Each value is one measurement, in seconds, with no spread between folds. `fit_seconds`: B2's training to the kept checkpoint; TabPFN v2's fit, which stores its context, or, cached, also runs the pass over it; the other methods' training. `impute_seconds`: filling the gaps with what was fitted. `forward_seconds`: B2's forward pass alone, one pass where E236's `impute_seconds` summed two. `warmup_seconds`: a one-epoch run on a small table in the same process, before the first fold, in no other column. These seconds do not compare with E236's `impute_seconds`, which sums two passes over the test fold and leaves the encoding out for B2.

HyperImpute is transductive: one call on training and test rows together, with no separate imputing step, so only its total is given, and new rows cost that total again. ReMasker takes numerical columns only: the four tables with categorical columns and `mimic-wide_natural` are not run. HyperImpute, GAIN, HGB and missForest run on the CPU. The methods of this project and the two external workers have the CPU threads given under Settings.

## Per item

| method | table | folds | fit_seconds | impute_seconds | total_seconds | forward_seconds | warmup_seconds | peak_vram_gb | exclusive | note |
|---|---|---|---|---|---|---|---|---|---|---|
| B2 | diabetes_60nan | 1 of 1 | 9.8 | 0.0035 | 9.8 | 0.0012 | 9.4 | 0.0546 | true |  |
| TabPFN v2 | diabetes_60nan | 1 of 1 | 1.1 | 0.5698 | 1.7 | n/a | 6.0 | 0.3612 | true |  |
| TabPFN v2, cached | diabetes_60nan | 1 of 1 | 1.5 | 0.4819 | 2.0 | n/a | 6.5 | 0.0900 | true |  |
| TabPFN v3.5 | diabetes_60nan | 1 of 1 | 0.4618 | 0.2976 | 0.7594 | n/a | 7.8 | 0.9819 | true |  |
| MaCoDE | diabetes_60nan | 1 of 1 | 2.5 | 0.0024 | 2.5 | n/a | 8.5 | 0.2410 | true |  |
| ReMasker | diabetes_60nan | 1 of 1 | 49.8 | 0.0029 | 49.8 | n/a | 9.2 | 0.0294 | true |  |
| HyperImpute | diabetes_60nan | 1 of 1 | n/a | n/a | 3.1 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | diabetes_60nan | 1 of 1 | 19.9 | 0.0090 | 19.9 | n/a | n/a | n/a | true |  |
| HGB | diabetes_60nan | 1 of 1 | 1.1 | 0.0110 | 1.1 | n/a | 5.8 | n/a | true |  |
| missForest | diabetes_60nan | 1 of 1 | 4.3 | 0.2525 | 4.6 | n/a | 5.4 | n/a | true |  |
| B2 | climate-model-simulation-crashes_60nan | 1 of 1 | 8.1 | 0.0061 | 8.1 | 0.0017 | 8.7 | 0.1209 | true |  |
| TabPFN v2 | climate-model-simulation-crashes_60nan | 1 of 1 | 2.5 | 1.5 | 4.0 | n/a | 6.1 | 0.8679 | true |  |
| TabPFN v2, cached | climate-model-simulation-crashes_60nan | 1 of 1 | 3.5 | 1.2 | 4.7 | n/a | 6.6 | 0.1052 | true |  |
| TabPFN v3.5 | climate-model-simulation-crashes_60nan | 1 of 1 | 0.5654 | 0.7227 | 1.3 | n/a | 5.3 | 1.0 | true |  |
| MaCoDE | climate-model-simulation-crashes_60nan | 1 of 1 | 4.5 | 0.0041 | 4.5 | n/a | 10.7 | 0.4052 | true |  |
| ReMasker | climate-model-simulation-crashes_60nan | 1 of 1 | 34.0 | 0.0160 | 34.0 | n/a | 9.2 | 0.0381 | true |  |
| HyperImpute | climate-model-simulation-crashes_60nan | 1 of 1 | n/a | n/a | 19.3 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | climate-model-simulation-crashes_60nan | 1 of 1 | 21.4 | 0.0085 | 21.4 | n/a | n/a | n/a | true |  |
| HGB | climate-model-simulation-crashes_60nan | 1 of 1 | 2.3 | 0.0267 | 2.3 | n/a | 5.2 | n/a | true |  |
| missForest | climate-model-simulation-crashes_60nan | 1 of 1 | 12.2 | 0.5949 | 12.8 | n/a | 5.5 | n/a | true |  |
| B2 | wdbc_60nan | 1 of 1 | 10.9 | 0.0084 | 10.9 | 0.0021 | 9.8 | 0.1909 | true |  |
| TabPFN v2 | wdbc_60nan | 1 of 1 | 4.6 | 2.2 | 6.8 | n/a | 6.8 | 1.3 | true |  |
| TabPFN v2, cached | wdbc_60nan | 1 of 1 | 5.9 | 1.8 | 7.7 | n/a | 6.5 | 0.1257 | true |  |
| TabPFN v3.5 | wdbc_60nan | 1 of 1 | 0.6837 | 1.1 | 1.8 | n/a | 5.3 | 1.1 | true |  |
| MaCoDE | wdbc_60nan | 1 of 1 | 6.5 | 0.0057 | 6.5 | n/a | 8.5 | 0.6148 | true |  |
| ReMasker | wdbc_60nan | 1 of 1 | 39.3 | 0.0187 | 39.3 | n/a | 15.1 | 0.0454 | true |  |
| HyperImpute | wdbc_60nan | 1 of 1 | n/a | n/a | 7.1 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | wdbc_60nan | 1 of 1 | 23.6 | 0.0097 | 23.6 | n/a | n/a | n/a | true |  |
| HGB | wdbc_60nan | 1 of 1 | 3.9 | 0.0627 | 3.9 | n/a | 5.6 | n/a | true |  |
| missForest | wdbc_60nan | 1 of 1 | 16.3 | 0.8884 | 17.2 | n/a | 5.4 | n/a | true |  |
| B2 | segment_60nan | 1 of 1 | 24.1 | 0.0086 | 24.1 | 0.0292 | 9.3 | 0.1132 | true |  |
| TabPFN v2 | segment_60nan | 1 of 1 | 2.9 | 1.6 | 4.6 | n/a | 6.6 | 0.8628 | true |  |
| TabPFN v2, cached | segment_60nan | 1 of 1 | 3.8 | 1.2 | 5.0 | n/a | 6.5 | 0.2564 | true |  |
| TabPFN v3.5 | segment_60nan | 1 of 1 | 0.7797 | 1.8 | 2.6 | n/a | 5.2 | 1.4 | true |  |
| MaCoDE | segment_60nan | 1 of 1 | 11.7 | 0.0057 | 11.7 | n/a | 9.9 | 0.9818 | true |  |
| ReMasker | segment_60nan | 1 of 1 | 144.3 | 0.0368 | 144.3 | n/a | 9.2 | 0.0375 | true |  |
| HyperImpute | segment_60nan | 1 of 1 | n/a | n/a | 6.5 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | segment_60nan | 1 of 1 | 21.1 | 0.0087 | 21.1 | n/a | n/a | n/a | true |  |
| HGB | segment_60nan | 1 of 1 | 5.2 | 0.0330 | 5.2 | n/a | 5.5 | n/a | true |  |
| missForest | segment_60nan | 1 of 1 | 11.2 | 0.4815 | 11.7 | n/a | 5.4 | n/a | true |  |
| B2 | steel-plates-fault_60nan | 1 of 1 | 22.5 | 0.0105 | 22.6 | 0.0020 | 9.0 | 0.1654 | true |  |
| TabPFN v2 | steel-plates-fault_60nan | 1 of 1 | 4.9 | 2.6 | 7.5 | n/a | 6.9 | 1.3 | true |  |
| TabPFN v2, cached | steel-plates-fault_60nan | 1 of 1 | 5.9 | 2.0 | 7.9 | n/a | 6.6 | 0.2880 | true |  |
| TabPFN v3.5 | steel-plates-fault_60nan | 1 of 1 | 1.0 | 2.7 | 3.8 | n/a | 5.3 | 1.4 | true |  |
| MaCoDE | steel-plates-fault_60nan | 1 of 1 | 14.5 | 0.0069 | 14.5 | n/a | 14.7 | 1.4 | true |  |
| ReMasker | steel-plates-fault_60nan | 1 of 1 | 121.9 | 0.0212 | 121.9 | n/a | 11.2 | 0.0434 | true |  |
| HyperImpute | steel-plates-fault_60nan | 1 of 1 | n/a | n/a | 13.7 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | steel-plates-fault_60nan | 1 of 1 | 22.7 | 0.0089 | 22.7 | n/a | n/a | n/a | true |  |
| HGB | steel-plates-fault_60nan | 1 of 1 | 8.2 | 0.0488 | 8.3 | n/a | 5.5 | n/a | true |  |
| missForest | steel-plates-fault_60nan | 1 of 1 | 18.2 | 0.9650 | 19.2 | n/a | 5.3 | n/a | true |  |
| B2 | mfeat-zernike_60nan | 1 of 1 | 29.9 | 0.0176 | 29.9 | 0.0031 | 9.6 | 0.3409 | true |  |
| TabPFN v2 | mfeat-zernike_60nan | 1 of 1 | 10.6 | 6.0 | 16.5 | n/a | 8.0 | 2.2 | true |  |
| TabPFN v2, cached | mfeat-zernike_60nan | 1 of 1 | 13.6 | 3.2 | 16.8 | n/a | 9.7 | 0.4633 | true |  |
| TabPFN v3.5 | mfeat-zernike_60nan | 1 of 1 | 1.0 | 5.8 | 6.9 | n/a | 5.2 | 1.4 | true |  |
| MaCoDE | mfeat-zernike_60nan | 1 of 1 | 25.7 | 0.0118 | 25.7 | n/a | 8.3 | 2.4 | true |  |
| ReMasker | mfeat-zernike_60nan | 1 of 1 | 123.0 | 0.0223 | 123.1 | n/a | 9.2 | 0.0592 | true |  |
| HyperImpute | mfeat-zernike_60nan | 1 of 1 | n/a | n/a | 17.8 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | mfeat-zernike_60nan | 1 of 1 | 26.0 | 0.0111 | 26.0 | n/a | n/a | n/a | true |  |
| HGB | mfeat-zernike_60nan | 1 of 1 | 16.1 | 0.0870 | 16.2 | n/a | 5.9 | n/a | true |  |
| missForest | mfeat-zernike_60nan | 1 of 1 | 32.4 | 1.8 | 34.2 | n/a | 5.4 | n/a | true |  |
| B2 | wall-robot-navigation_60nan | 1 of 1 | 54.5 | 0.0162 | 54.6 | 0.0021 | 10.3 | 0.2108 | true |  |
| TabPFN v2 | wall-robot-navigation_60nan | 1 of 1 | 5.3 | 4.7 | 10.0 | n/a | 7.4 | 1.3 | true |  |
| TabPFN v2, cached | wall-robot-navigation_60nan | 1 of 1 | 7.7 | 2.0 | 9.7 | n/a | 6.4 | 0.6350 | true |  |
| TabPFN v3.5 | wall-robot-navigation_60nan | 1 of 1 | 0.6594 | 5.2 | 5.8 | n/a | 7.8 | 1.4 | true |  |
| MaCoDE | wall-robot-navigation_60nan | 1 of 1 | 31.1 | 0.0114 | 31.1 | n/a | 8.8 | 1.2 | true |  |
| ReMasker | wall-robot-navigation_60nan | 1 of 1 | 335.4 | 0.0215 | 335.4 | n/a | 9.2 | 0.0584 | true |  |
| HyperImpute | wall-robot-navigation_60nan | 1 of 1 | n/a | n/a | 39.4 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | wall-robot-navigation_60nan | 1 of 1 | 21.9 | 0.0103 | 21.9 | n/a | n/a | n/a | true |  |
| HGB | wall-robot-navigation_60nan | 1 of 1 | 8.0 | 0.0577 | 8.0 | n/a | 5.9 | n/a | true |  |
| missForest | wall-robot-navigation_60nan | 1 of 1 | 18.7 | 1.4 | 20.0 | n/a | 5.4 | n/a | true |  |
| B2 | texture_60nan | 1 of 1 | 78.1 | 0.0275 | 78.1 | 0.0033 | 8.7 | 0.4204 | true |  |
| TabPFN v2 | texture_60nan | 1 of 1 | 11.0 | 12.1 | 23.1 | n/a | 6.7 | 2.2 | true |  |
| TabPFN v2, cached | texture_60nan | 1 of 1 | 18.3 | 4.3 | 22.6 | n/a | 6.5 | 0.9844 | true |  |
| TabPFN v3.5 | texture_60nan | 1 of 1 | 0.8949 | 10.7 | 11.6 | n/a | 5.6 | 1.4 | true |  |
| MaCoDE | texture_60nan | 1 of 1 | 52.4 | 0.0180 | 52.4 | n/a | 8.4 | 2.0 | true |  |
| ReMasker | texture_60nan | 1 of 1 | 345.8 | 0.0307 | 345.8 | n/a | 10.9 | 0.1056 | true |  |
| HyperImpute | texture_60nan | 1 of 1 | n/a | n/a | 16.1 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | texture_60nan | 1 of 1 | 23.4 | 0.0106 | 23.4 | n/a | n/a | n/a | true |  |
| HGB | texture_60nan | 1 of 1 | 14.8 | 0.1160 | 14.9 | n/a | 6.0 | n/a | true |  |
| missForest | texture_60nan | 1 of 1 | 50.9 | 2.3 | 53.2 | n/a | 5.4 | n/a | true |  |
| B2 | tic-tac-toe_60nan | 1 of 1 | 8.3 | 0.0070 | 8.3 | 0.0011 | 8.9 | 0.0557 | true |  |
| TabPFN v2 | tic-tac-toe_60nan | 1 of 1 | 0.6530 | 0.6691 | 1.3 | n/a | 6.3 | 0.2640 | true |  |
| TabPFN v2, cached | tic-tac-toe_60nan | 1 of 1 | 1.0 | 0.5052 | 1.5 | n/a | 6.5 | 0.0662 | true |  |
| TabPFN v3.5 | tic-tac-toe_60nan | 1 of 1 | 0.6150 | 0.4075 | 1.0 | n/a | 5.2 | 1.0 | true |  |
| MaCoDE | tic-tac-toe_60nan | 1 of 1 | 3.0 | 0.0048 | 3.0 | n/a | 8.4 | 0.3244 | true |  |
| HyperImpute | tic-tac-toe_60nan | 1 of 1 | n/a | n/a | 10.2 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | tic-tac-toe_60nan | 1 of 1 | 22.4 | 0.0089 | 22.4 | n/a | n/a | n/a | true |  |
| HGB | tic-tac-toe_60nan | 1 of 1 | 4.3 | 0.0541 | 4.3 | n/a | 5.6 | n/a | true |  |
| missForest | tic-tac-toe_60nan | 1 of 1 | 7.4 | 0.1530 | 7.6 | n/a | 5.4 | n/a | true |  |
| B2 | cmc_60nan | 1 of 1 | 16.7 | 0.0074 | 16.7 | 0.0012 | 8.7 | 0.0560 | true |  |
| TabPFN v2 | cmc_60nan | 1 of 1 | 1.9 | 0.6797 | 2.6 | n/a | 11.9 | 0.3270 | true |  |
| TabPFN v2, cached | cmc_60nan | 1 of 1 | 2.0 | 0.5211 | 2.6 | n/a | 6.4 | 0.1410 | true |  |
| TabPFN v3.5 | cmc_60nan | 1 of 1 | 0.6265 | 0.5174 | 1.1 | n/a | 5.3 | 1.1 | true |  |
| MaCoDE | cmc_60nan | 1 of 1 | 5.2 | 0.0055 | 5.2 | n/a | 8.7 | 0.4743 | true |  |
| HyperImpute | cmc_60nan | 1 of 1 | n/a | n/a | 8.8 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | cmc_60nan | 1 of 1 | 21.3 | 0.0085 | 21.3 | n/a | n/a | n/a | true |  |
| HGB | cmc_60nan | 1 of 1 | 5.3 | 0.0447 | 5.3 | n/a | 5.7 | n/a | true |  |
| missForest | cmc_60nan | 1 of 1 | 5.0 | 0.3068 | 5.3 | n/a | 5.5 | n/a | true |  |
| B2 | churn_60nan | 1 of 1 | 51.1 | 0.0155 | 51.1 | 0.0021 | 8.7 | 0.1562 | true |  |
| TabPFN v2 | churn_60nan | 1 of 1 | 3.8 | 3.3 | 7.1 | n/a | 6.3 | 1.0 | true |  |
| TabPFN v2, cached | churn_60nan | 1 of 1 | 5.7 | 1.6 | 7.2 | n/a | 6.7 | 0.5416 | true |  |
| TabPFN v3.5 | churn_60nan | 1 of 1 | 0.9890 | 3.8 | 4.8 | n/a | 6.0 | 1.4 | true |  |
| MaCoDE | churn_60nan | 1 of 1 | 25.3 | 0.0119 | 25.3 | n/a | 8.7 | 1.0 | true |  |
| HyperImpute | churn_60nan | 1 of 1 | n/a | n/a | 22.6 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | churn_60nan | 1 of 1 | 23.8 | 0.0095 | 23.9 | n/a | n/a | n/a | true |  |
| HGB | churn_60nan | 1 of 1 | 9.0 | 0.0859 | 9.1 | n/a | 6.1 | n/a | true |  |
| missForest | churn_60nan | 1 of 1 | 17.3 | 1.1 | 18.4 | n/a | 5.4 | n/a | true |  |
| B2 | splice_60nan | 1 of 1 | 44.1 | 0.0531 | 44.2 | 0.0043 | 8.9 | 0.5023 | true |  |
| TabPFN v2 | splice_60nan | 1 of 1 | 10.9 | 10.9 | 21.8 | n/a | 7.6 | 1.8 | true |  |
| TabPFN v2, cached | splice_60nan | 1 of 1 | 16.2 | 5.5 | 21.7 | n/a | 6.4 | 0.5542 | true |  |
| TabPFN v3.5 | splice_60nan | 1 of 1 | 9.9 | 14.5 | 24.4 | n/a | 5.2 | 1.4 | true |  |
| MaCoDE | splice_60nan | 1 of 1 | 49.9 | 0.0341 | 49.9 | n/a | 8.3 | 3.0 | true |  |
| HyperImpute | splice_60nan | 1 of 1 | n/a | n/a | 47.7 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | splice_60nan | 1 of 1 | 84.2 | 0.0192 | 84.3 | n/a | n/a | n/a | true |  |
| HGB | splice_60nan | 1 of 1 | 80.7 | 0.8061 | 81.5 | n/a | 5.9 | n/a | true |  |
| missForest | splice_60nan | 1 of 1 | 59.3 | 3.3 | 62.5 | n/a | 5.4 | n/a | true |  |
| B2 | gas-drift_60nan | 1 of 1 | 625.9 | 0.2262 | 626.1 | 0.0416 | 10.5 | 6.9 | true |  |
| TabPFN v2 | gas-drift_60nan | 1 of 1 | 197.9 | 377.3 | 575.2 | n/a | 6.7 | 9.0 | true |  |
| TabPFN v2, cached | gas-drift_60nan | 1 of 1 | 453.4 | 122.7 | 576.2 | n/a | 9.1 | 7.2 | true |  |
| TabPFN v3.5 | gas-drift_60nan | 1 of 1 | 5.1 | 180.5 | 185.6 | n/a | 5.4 | 1.8 | true |  |
| MaCoDE | gas-drift_60nan | 1 of 1 | 447.9 | 0.1442 | 448.0 | n/a | 8.9 | 6.3 | true |  |
| ReMasker | gas-drift_60nan | 1 of 1 | 861.1 | 0.0738 | 861.1 | n/a | 9.2 | 1.7 | true |  |
| HyperImpute | gas-drift_60nan | 1 of 1 | n/a | n/a | 55.4 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | gas-drift_60nan | 1 of 1 | 43.4 | 0.0535 | 43.4 | n/a | n/a | n/a | true |  |
| HGB | gas-drift_60nan | 1 of 1 | 79.6 | 0.7243 | 80.3 | n/a | 5.5 | n/a | true |  |
| missForest | gas-drift_60nan | 1 of 1 | 1157.4 | 15.7 | 1173.1 | n/a | 5.4 | n/a | true |  |
| B2 | mimic-wide_natural | 1 of 1 | 687.5 | 0.0774 | 687.6 | 0.0458 | 11.8 | 2.5 | true |  |
| TabPFN v2 | mimic-wide_natural | 1 of 1 | 17.9 | 46.2 | 64.1 | n/a | 6.5 | 2.7 | true |  |
| TabPFN v2, cached | mimic-wide_natural | 1 of 1 | 66.0 | 3.6 | 69.6 | n/a | 6.5 | 3.9 | true |  |
| TabPFN v3.5 | mimic-wide_natural | 1 of 1 | 4.5 | 278.0 | 282.5 | n/a | 5.3 | 2.1 | true |  |
| MaCoDE | mimic-wide_natural | 1 of 1 | 374.8 | 0.1334 | 374.9 | n/a | 8.5 | 1.3 | true |  |
| HyperImpute | mimic-wide_natural | 1 of 1 | n/a | n/a | 11.5 | n/a | n/a | n/a | true | transductive, no separate imputing step |
| GAIN | mimic-wide_natural | 1 of 1 | 30.0 | 0.0294 | 30.1 | n/a | n/a | n/a | true |  |
| HGB | mimic-wide_natural | 1 of 1 | 15.6 | 0.0607 | 15.7 | n/a | 5.3 | n/a | true |  |
| missForest | mimic-wide_natural | 1 of 1 | 652.1 | 2.4 | 654.5 | n/a | 5.4 | n/a | true |  |

## Cost of imputing one table from scratch (ratio of `total_seconds` to B2's)

| table | TabPFN v2 | TabPFN v2, cached | TabPFN v3.5 | MaCoDE | ReMasker | HyperImpute | GAIN | HGB | missForest |
|---|---|---|---|---|---|---|---|---|---|
| diabetes_60nan | 0.17× | 0.20× | 0.08× | 0.25× | 5.07× | 0.31× | 2.03× | 0.12× | 0.47× |
| climate-model-simulation-crashes_60nan | 0.50× | 0.58× | 0.16× | 0.56× | 4.21× | 2.38× | 2.65× | 0.29× | 1.59× |
| wdbc_60nan | 0.62× | 0.70× | 0.16× | 0.60× | 3.59× | 0.65× | 2.16× | 0.36× | 1.57× |
| segment_60nan | 0.19× | 0.21× | 0.11× | 0.49× | 5.99× | 0.27× | 0.88× | 0.22× | 0.49× |
| steel-plates-fault_60nan | 0.33× | 0.35× | 0.17× | 0.64× | 5.40× | 0.61× | 1.01× | 0.37× | 0.85× |
| mfeat-zernike_60nan | 0.55× | 0.56× | 0.23× | 0.86× | 4.11× | 0.60× | 0.87× | 0.54× | 1.14× |
| wall-robot-navigation_60nan | 0.18× | 0.18× | 0.11× | 0.57× | 6.15× | 0.72× | 0.40× | 0.15× | 0.37× |
| texture_60nan | 0.30× | 0.29× | 0.15× | 0.67× | 4.43× | 0.21× | 0.30× | 0.19× | 0.68× |
| tic-tac-toe_60nan | 0.16× | 0.18× | 0.12× | 0.36× | n/a | 1.22× | 2.69× | 0.52× | 0.91× |
| cmc_60nan | 0.15× | 0.15× | 0.07× | 0.31× | n/a | 0.53× | 1.28× | 0.32× | 0.32× |
| churn_60nan | 0.14× | 0.14× | 0.09× | 0.49× | n/a | 0.44× | 0.47× | 0.18× | 0.36× |
| splice_60nan | 0.49× | 0.49× | 0.55× | 1.13× | n/a | 1.08× | 1.91× | 1.84× | 1.42× |
| gas-drift_60nan | 0.92× | 0.92× | 0.30× | 0.72× | 1.38× | 0.09× | 0.07× | 0.13× | 1.87× |
| mimic-wide_natural | 0.09× | 0.10× | 0.41× | 0.55× | n/a | 0.02× | 0.04× | 0.02× | 0.95× |

## Cost of filling new rows once fitted (ratio of `impute_seconds` to B2's)

| table | TabPFN v2 | TabPFN v2, cached | TabPFN v3.5 | MaCoDE | ReMasker | GAIN | HGB | missForest |
|---|---|---|---|---|---|---|---|---|
| diabetes_60nan | 163.94× | 138.66× | 85.62× | 0.69× | 0.83× | 2.59× | 3.17× | 72.65× |
| climate-model-simulation-crashes_60nan | 238.53× | 189.94× | 117.78× | 0.66× | 2.61× | 1.39× | 4.35× | 96.95× |
| wdbc_60nan | 262.03× | 210.83× | 132.65× | 0.68× | 2.24× | 1.16× | 7.49× | 106.10× |
| segment_60nan | 191.58× | 144.04× | 211.39× | 0.67× | 4.28× | 1.01× | 3.83× | 56.02× |
| steel-plates-fault_60nan | 248.98× | 188.89× | 259.44× | 0.66× | 2.02× | 0.85× | 4.65× | 91.80× |
| mfeat-zernike_60nan | 338.98× | 183.69× | 332.99× | 0.67× | 1.27× | 0.63× | 4.96× | 101.04× |
| wall-robot-navigation_60nan | 290.23× | 122.04× | 318.25× | 0.70× | 1.32× | 0.64× | 3.56× | 85.61× |
| texture_60nan | 441.98× | 158.28× | 390.03× | 0.66× | 1.12× | 0.39× | 4.23× | 84.13× |
| tic-tac-toe_60nan | 94.94× | 71.69× | 57.82× | 0.69× | n/a | 1.27× | 7.68× | 21.71× |
| cmc_60nan | 92.03× | 70.55× | 70.06× | 0.75× | n/a | 1.15× | 6.05× | 41.54× |
| churn_60nan | 212.84× | 99.91× | 245.95× | 0.77× | n/a | 0.61× | 5.53× | 70.87× |
| splice_60nan | 205.41× | 104.22× | 273.18× | 0.64× | n/a | 0.36× | 15.18× | 61.56× |
| gas-drift_60nan | 1668.12× | 542.68× | 798.19× | 0.64× | 0.33× | 0.24× | 3.20× | 69.39× |
| mimic-wide_natural | 597.51× | 46.41× | 3593.26× | 1.72× | n/a | 0.38× | 0.78× | 31.37× |

## TabPFN v2: default mode against the cached one

| table | fit | fit, cached | impute | impute, cached | total | total, cached | all caches, GB | largest difference of a number | categories that differ |
|---|---|---|---|---|---|---|---|---|---|
| diabetes_60nan | 1.1 | 1.5 | 0.5698 | 0.4819 | 1.7 | 2.0 | 0.1656 | 3.1e-03 | n/a |
| climate-model-simulation-crashes_60nan | 2.5 | 3.5 | 1.5 | 1.2 | 4.0 | 4.7 | 0.6841 | 1.8e-02 | n/a |
| wdbc_60nan | 4.6 | 5.9 | 2.2 | 1.8 | 6.8 | 7.7 | 1.5 | 5.0e-03 | n/a |
| segment_60nan | 2.9 | 3.8 | 1.6 | 1.2 | 4.6 | 5.0 | 2.6 | 2.3e-03 | n/a |
| steel-plates-fault_60nan | 4.9 | 5.9 | 2.6 | 2.0 | 7.5 | 7.9 | 4.7 | 1.8e-02 | n/a |
| mfeat-zernike_60nan | 10.6 | 13.6 | 6.0 | 3.2 | 16.5 | 16.8 | 14.5 | 0.0e+00 | n/a |
| wall-robot-navigation_60nan | 5.3 | 7.7 | 4.7 | 2.0 | 10.0 | 9.7 | 10.2 | 9.1e-03 | n/a |
| texture_60nan | 11.0 | 18.3 | 12.1 | 4.3 | 23.1 | 22.6 | 28.5 | 1.6e-02 | n/a |
| tic-tac-toe_60nan | 0.6530 | 1.0 | 0.6691 | 0.5052 | 1.3 | 1.5 | 0.1966 | 0.0e+00 | 0.00% |
| cmc_60nan | 1.9 | 2.0 | 0.6797 | 0.5211 | 2.6 | 2.6 | 0.3669 | 1.3e-03 | 0.00% |
| churn_60nan | 3.8 | 5.7 | 3.3 | 1.6 | 7.1 | 7.2 | 7.1 | 5.4e-03 | 0.00% |
| splice_60nan | 10.9 | 16.2 | 10.9 | 5.5 | 21.8 | 21.7 | 23.6 | 0.0e+00 | 0.07% |
| gas-drift_60nan | 197.9 | 453.4 | 377.3 | 122.7 | 575.2 | 576.2 | 732.4 | 6.2e-02 | n/a |
| mimic-wide_natural | 17.9 | 66.0 | 46.2 | 3.6 | 64.1 | 69.6 | 82.9 | 3.1e-03 | n/a |

The cached item holds one column's cache on the card at a time; the caches of all the columns together, which imputing again without refitting needs, are in the `all caches` column. The differences compare the two modes' fills of the same cells, numbers in scaled units.

## Folds that did not finish

None.

## Settings

| method | device | CPU threads | versions |
|---|---|---|---|
| B2 | NVIDIA GeForce RTX 5090 | 4 | {"python": "3.11.18", "cuda": "12.8", "torch": "2.11.0+cu128", "numpy": "2.4.6", "scikit-learn": "1.9.0", "commit": "d515454"} |
| GAIN | cpu | 1 | {"python": "3.11.18", "hyperimpute": "0.1.17", "numpy": "2.4.6", "torch": "2.16.0+cpu"} |
| HGB | cpu | 4 | {"python": "3.11.18", "cuda": "12.8", "torch": "2.11.0+cu128", "numpy": "2.4.6", "scikit-learn": "1.9.0", "commit": "d515454"} |
| HyperImpute | cpu | 1 | {"python": "3.11.18", "hyperimpute": "0.1.17", "scikit-learn": "1.7.2", "numpy": "2.4.6", "pandas": "2.3.3", "xgboost-cpu": "3.2.0", "catboost": "1.2.10", "torch": "2.16.0+cpu", "pydantic": "2.14.4"} |
| MaCoDE | NVIDIA GeForce RTX 5090 | 4 | {"python": "3.11.18", "cuda": "12.8", "torch": "2.11.0+cu128", "numpy": "2.4.6", "scikit-learn": "1.9.0", "commit": "d515454"} |
| missForest | cpu | 4 | {"python": "3.11.18", "cuda": "12.8", "torch": "2.11.0+cu128", "numpy": "2.4.6", "scikit-learn": "1.9.0", "commit": "d515454"} |
| ReMasker | NVIDIA GeForce RTX 5090 | 4 | {"python": "3.11.18", "cuda": "12.8", "torch": "2.11.0+cu128", "numpy": "2.4.6", "scikit-learn": "1.9.0", "commit": "d515454"} |
| TabPFN v3.5 | NVIDIA GeForce RTX 5090 | 4 | {"python": "3.11.18", "cuda": "12.8", "torch": "2.11.0+cu128", "numpy": "2.4.6", "scikit-learn": "1.9.0", "tabpfn": "9.2.0", "commit": "d515454"} |
| TabPFN v2, cached | NVIDIA GeForce RTX 5090 | 4 | {"python": "3.11.18", "cuda": "12.8", "torch": "2.11.0+cu128", "numpy": "2.4.6", "scikit-learn": "1.9.0", "tabpfn": "9.2.0", "commit": "d515454"} |
| TabPFN v2 | NVIDIA GeForce RTX 5090 | 4 | {"python": "3.11.18", "cuda": "12.8", "torch": "2.11.0+cu128", "numpy": "2.4.6", "scikit-learn": "1.9.0", "tabpfn": "9.2.0", "commit": "d515454"} |

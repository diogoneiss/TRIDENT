# A. Share of the pooled squared error (all six columns, mechanism variant) by column, and in the largest cells

- b2: date 4%, transfer 14%, nswprice 15%, vicprice 50%, nswdemand 7%, vicdemand 10%; top 36 cells (0.1%) 45%, top 360 (1%) 56%
- null: date 4%, transfer 16%, nswprice 16%, vicprice 52%, nswdemand 6%, vicdemand 7%; top 36 cells (0.1%) 48%, top 360 (1%) 60%
- chain5: date 4%, transfer 14%, nswprice 17%, vicprice 54%, nswdemand 6%, vicdemand 6%; top 36 cells (0.1%) 52%, top 360 (1%) 63%
- b0t: date 4%, transfer 15%, nswprice 17%, vicprice 54%, nswdemand 5%, vicdemand 6%; top 36 cells (0.1%) 50%, top 360 (1%) 61%
- twin null: date 14%, transfer 17%, nswprice 17%, vicprice 24%, nswdemand 14%, vicdemand 14%; top 360 (1%) 35%
- twin chain5: date 15%, transfer 16%, nswprice 17%, vicprice 23%, nswdemand 14%, vicdemand 14%; top 360 (1%) 34%

# B. Column-balanced contrast: per fold, the mean over the six columns of log(RMSE_a / RMSE_b); net of twin

- rmse chain5 vs null, all: mechanism -7.8% [-9.9%, -5.6%], twin -2.3% [-6.8%, +2.4%], net -5.6% [-11.1%, +0.3%], folds net<0 9/10
- rmse chain5 vs null, partner missing: mechanism -8.4% [-10.4%, -6.3%], twin +2.5% [-3.4%, +8.8%], net -10.6% [-16.6%, -4.2%], folds net<0 10/10
- rmse chain5 vs null, partner seen: mechanism -8.3% [-14.5%, -1.7%], twin -11.1% [-14.3%, -7.7%], net +3.1% [-5.5%, +12.5%], folds net<0 4/10
- rmse chain5 vs b0t, all: mechanism -5.2% [-7.4%, -3.0%], twin -3.0% [-5.1%, -0.9%], net -2.2% [-5.6%, +1.3%], folds net<0 8/10
- rmse chain5 vs b0t, partner missing: mechanism -6.3% [-8.2%, -4.4%], twin -0.6% [-4.0%, +2.9%], net -5.8% [-9.8%, -1.5%], folds net<0 10/10
- rmse chain5 vs b0t, partner seen: mechanism -4.4% [-9.4%, +0.9%], twin -9.0% [-14.6%, -3.0%], net +5.1% [-3.8%, +14.9%], folds net<0 3/10
- rmse b0t vs null, all: mechanism -2.7% [-5.4%, +0.1%], twin +0.7% [-4.3%, +6.1%], net -3.4% [-8.7%, +2.1%], folds net<0 9/10
- rmse b0t vs null, partner missing: mechanism -2.2% [-4.9%, +0.7%], twin +3.2% [-1.3%, +7.8%], net -5.2% [-10.1%, -0.0%], folds net<0 10/10
- rmse b0t vs null, partner seen: mechanism -4.2% [-9.1%, +1.0%], twin -2.3% [-8.4%, +4.3%], net -1.9% [-8.2%, +4.7%], folds net<0 9/10
- rmse null vs b2, all: mechanism -8.5% [-10.6%, -6.4%], twin +3.1% [+0.8%, +5.4%], net -11.2% [-13.7%, -8.7%], folds net<0 10/10
- rmse null vs b2, partner missing: mechanism -10.8% [-13.1%, -8.5%], twin +1.3% [-1.0%, +3.8%], net -12.0% [-14.1%, -9.9%], folds net<0 10/10
- rmse null vs b2, partner seen: mechanism +1.8% [-3.1%, +6.9%], twin +6.2% [+3.1%, +9.4%], net -4.2% [-10.6%, +2.7%], folds net<0 8/10
- rmse chain5 vs b2, all: mechanism -15.6% [-18.3%, -12.9%], twin +0.7% [-4.1%, +5.6%], net -16.2% [-21.0%, -11.1%], folds net<0 10/10
- rmse chain5 vs b2, partner missing: mechanism -18.3% [-20.7%, -15.8%], twin +3.9% [-3.0%, +11.3%], net -21.4% [-27.0%, -15.2%], folds net<0 10/10
- rmse chain5 vs b2, partner seen: mechanism -6.7% [-14.2%, +1.4%], twin -5.6% [-10.1%, -0.8%], net -1.2% [-12.0%, +10.9%], folds net<0 5/10
- mae chain5 vs null, all: mechanism -8.5% [-10.9%, -6.1%], twin -5.2% [-9.8%, -0.4%], net -3.5% [-9.2%, +2.5%], folds net<0 8/10
- mae chain5 vs null, partner missing: mechanism -8.7% [-11.0%, -6.4%], twin +0.9% [-3.1%, +5.1%], net -9.6% [-14.4%, -4.5%], folds net<0 10/10
- mae chain5 vs null, partner seen: mechanism -9.7% [-15.5%, -3.5%], twin -17.2% [-23.7%, -10.2%], net +9.1% [-2.5%, +22.0%], folds net<0 2/10
- mae chain5 vs b0t, all: mechanism -4.2% [-6.1%, -2.2%], twin -3.8% [-5.8%, -1.8%], net -0.4% [-3.5%, +2.9%], folds net<0 7/10
- mae chain5 vs b0t, partner missing: mechanism -4.4% [-6.3%, -2.4%], twin +0.6% [-2.4%, +3.6%], net -4.9% [-8.9%, -0.7%], folds net<0 9/10
- mae chain5 vs b0t, partner seen: mechanism -5.5% [-10.8%, +0.2%], twin -13.2% [-17.3%, -8.9%], net +8.9% [+0.9%, +17.5%], folds net<0 0/10
- mae b0t vs null, all: mechanism -4.6% [-7.5%, -1.6%], twin -1.4% [-6.8%, +4.2%], net -3.2% [-9.6%, +3.7%], folds net<0 7/10
- mae b0t vs null, partner missing: mechanism -4.6% [-7.4%, -1.6%], twin +0.4% [-3.7%, +4.6%], net -4.9% [-10.1%, +0.5%], folds net<0 9/10
- mae b0t vs null, partner seen: mechanism -4.5% [-9.2%, +0.4%], twin -4.6% [-12.2%, +3.6%], net +0.1% [-9.4%, +10.7%], folds net<0 5/10
- mae null vs b2, all: mechanism -8.5% [-11.4%, -5.6%], twin +4.2% [+0.2%, +8.4%], net -12.2% [-16.3%, -7.9%], folds net<0 10/10
- mae null vs b2, partner missing: mechanism -10.9% [-13.3%, -8.4%], twin +2.2% [-0.9%, +5.4%], net -12.8% [-15.9%, -9.7%], folds net<0 10/10
- mae null vs b2, partner seen: mechanism +0.4% [-6.3%, +7.6%], twin +8.0% [+1.6%, +14.7%], net -7.0% [-15.3%, +2.0%], folds net<0 8/10
- mae chain5 vs b2, all: mechanism -16.4% [-19.3%, -13.3%], twin -1.2% [-4.9%, +2.5%], net -15.3% [-19.3%, -11.2%], folds net<0 10/10
- mae chain5 vs b2, partner missing: mechanism -18.7% [-21.4%, -15.8%], twin +3.2% [+0.1%, +6.4%], net -21.2% [-24.4%, -17.8%], folds net<0 10/10
- mae chain5 vs b2, partner seen: mechanism -9.3% [-17.4%, -0.4%], twin -10.6% [-17.4%, -3.2%], net +1.4% [-11.2%, +15.8%], folds net<0 3/10

# C. Winsorised RMSE: squared errors capped per (variant, fold, column) at the reference-free 99th percentile of the four arms' pooled |error|

- chain5 vs null, all: mechanism -9.1% [-10.3%, -8.0%], twin -2.2% [-4.8%, +0.4%], net -7.0% [-9.8%, -4.2%], folds net<0 10/10
- chain5 vs null, partner missing: mechanism -9.8% [-11.1%, -8.5%], twin +1.1% [-2.0%, +4.3%], net -10.8% [-14.1%, -7.5%], folds net<0 10/10
- chain5 vs null, partner seen: mechanism -5.7% [-9.5%, -1.8%], twin -9.9% [-13.6%, -6.0%], net +4.6% [-1.6%, +11.3%], folds net<0 1/10
- chain5 vs b0t, all: mechanism -6.6% [-7.9%, -5.4%], twin -2.2% [-4.8%, +0.4%], net -4.5% [-7.4%, -1.5%], folds net<0 10/10
- chain5 vs b0t, partner missing: mechanism -7.5% [-8.9%, -6.1%], twin -0.0% [-3.8%, +3.9%], net -7.5% [-11.5%, -3.4%], folds net<0 10/10
- chain5 vs b0t, partner seen: mechanism -2.4% [-5.5%, +0.7%], twin -7.6% [-10.4%, -4.6%], net +5.5% [+0.3%, +11.0%], folds net<0 0/10
- b0t vs null, all: mechanism -2.6% [-4.8%, -0.5%], twin +0.0% [-2.8%, +2.9%], net -2.7% [-6.0%, +0.8%], folds net<0 9/10
- b0t vs null, partner missing: mechanism -2.5% [-4.7%, -0.3%], twin +1.2% [-1.2%, +3.5%], net -3.6% [-6.8%, -0.3%], folds net<0 10/10
- b0t vs null, partner seen: mechanism -3.4% [-6.7%, +0.1%], twin -2.5% [-6.7%, +1.9%], net -0.9% [-5.8%, +4.3%], folds net<0 5/10
- null vs b2, all: mechanism -6.6% [-9.0%, -4.1%], twin +2.7% [+0.6%, +4.8%], net -9.0% [-12.0%, -6.0%], folds net<0 10/10
- null vs b2, partner missing: mechanism -8.1% [-10.5%, -5.6%], twin +1.6% [+0.2%, +3.1%], net -9.6% [-12.3%, -6.7%], folds net<0 10/10
- null vs b2, partner seen: mechanism +1.9% [-2.4%, +6.5%], twin +5.1% [+0.7%, +9.7%], net -3.0% [-8.9%, +3.3%], folds net<0 8/10
- chain5 vs b2, all: mechanism -15.1% [-17.8%, -12.4%], twin +0.4% [-1.8%, +2.6%], net -15.4% [-18.7%, -12.0%], folds net<0 10/10
- chain5 vs b2, partner missing: mechanism -17.1% [-19.7%, -14.5%], twin +2.8% [-0.3%, +5.9%], net -19.4% [-22.8%, -15.8%], folds net<0 10/10
- chain5 vs b2, partner seen: mechanism -3.9% [-9.1%, +1.6%], twin -5.3% [-9.7%, -0.7%], net +1.5% [-7.0%, +10.7%], folds net<0 3/10

# D. Point masses in the complete table, and the transfer column split by whether the truth is the modal value

- date: modal value 0.880581 holds 0.4% of rows; 929 distinct; skew -0.17; kurtosis -1.3
- transfer: modal value 0.414912 holds 38.9% of rows; 1293 distinct; skew +0.70; kurtosis -0.0
- nswprice: modal value 0.074817 holds 0.9% of rows; 2037 distinct; skew +9.86; kurtosis +174.3
- vicprice: modal value 0.003467 holds 38.7% of rows; 1606 distinct; skew +14.12; kurtosis +317.5
- nswdemand: modal value 0.512348 holds 0.2% of rows; 2904 distinct; skew -0.09; kurtosis -0.4
- vicdemand: modal value 0.422915 holds 38.7% of rows; 1681 distinct; skew +0.23; kurtosis +1.0
  - transfer slope 0p0 partner_missing False truth at mode False: n 1442, truth mean +0.35, RMSE b2 0.965, null 0.991, chain5 0.897, b0t 0.930; bias b2 +0.058, null -0.034, chain5 -0.012, b0t +0.026
  - transfer slope 0p0 partner_missing False truth at mode True: n 931, truth mean -0.55, RMSE b2 0.183, null 0.189, chain5 0.146, b0t 0.202; bias b2 +0.026, null -0.020, chain5 +0.059, b0t +0.018
  - transfer slope 0p0 partner_missing True truth at mode False: n 2225, truth mean +0.35, RMSE b2 1.024, null 1.044, chain5 1.015, b0t 1.048; bias b2 -0.108, null -0.189, chain5 -0.166, b0t -0.123
  - transfer slope 0p0 partner_missing True truth at mode True: n 1402, truth mean -0.55, RMSE b2 0.379, null 0.351, chain5 0.373, b0t 0.382; bias b2 +0.244, null +0.187, chain5 +0.246, b0t +0.175
  - transfer slope 2p0 partner_missing False truth at mode False: n 1426, truth mean -0.88, RMSE b2 1.153, null 1.160, chain5 1.125, b0t 1.169; bias b2 +0.162, null +0.137, chain5 +0.180, b0t +0.068
  - transfer slope 2p0 partner_missing False truth at mode True: n 506, truth mean -0.29, RMSE b2 0.185, null 0.172, chain5 0.123, b0t 0.210; bias b2 -0.102, null -0.089, chain5 +0.034, b0t +0.013
  - transfer slope 2p0 partner_missing True truth at mode False: n 3708, truth mean +1.96, RMSE b2 1.518, null 1.543, chain5 1.290, b0t 1.459; bias b2 -0.730, null -0.730, chain5 -0.470, b0t -0.587
  - transfer slope 2p0 partner_missing True truth at mode True: n 360, truth mean -0.29, RMSE b2 0.271, null 0.299, chain5 0.706, b0t 0.386; bias b2 +0.102, null +0.174, chain5 +0.568, b0t +0.169
  - vicprice slope 0p0 partner_missing False truth at mode False: n 1490, truth mean -0.01, RMSE b2 1.388, null 1.468, chain5 1.270, b0t 1.331; bias b2 -0.146, null -0.128, chain5 -0.110, b0t -0.095
  - vicprice slope 0p0 partner_missing False truth at mode True: n 949, truth mean +0.06, RMSE b2 0.274, null 0.399, chain5 0.350, b0t 0.370; bias b2 +0.075, null +0.141, chain5 +0.102, b0t +0.120
  - vicprice slope 0p0 partner_missing True truth at mode False: n 2185, truth mean -0.05, RMSE b2 1.061, null 1.070, chain5 1.099, b0t 1.092; bias b2 +0.014, null -0.008, chain5 +0.127, b0t +0.022
  - vicprice slope 0p0 partner_missing True truth at mode True: n 1376, truth mean +0.06, RMSE b2 0.169, null 0.166, chain5 0.177, b0t 0.220; bias b2 -0.034, null -0.048, chain5 -0.004, b0t -0.011
  - vicprice slope 2p0 partner_missing False truth at mode False: n 1000, truth mean +0.31, RMSE b2 2.143, null 2.150, chain5 1.934, b0t 2.088; bias b2 -0.375, null -0.390, chain5 -0.232, b0t -0.329
  - vicprice slope 2p0 partner_missing False truth at mode True: n 781, truth mean +0.80, RMSE b2 0.223, null 0.211, chain5 0.442, b0t 0.218; bias b2 +0.093, null +0.075, chain5 +0.183, b0t +0.057
  - vicprice slope 2p0 partner_missing True truth at mode False: n 1983, truth mean +2.10, RMSE b2 4.038, null 3.964, chain5 3.793, b0t 3.965; bias b2 -1.772, null -1.570, chain5 -1.178, b0t -1.544
  - vicprice slope 2p0 partner_missing True truth at mode True: n 2236, truth mean +0.80, RMSE b2 0.200, null 0.211, chain5 0.302, b0t 0.213; bias b2 -0.009, null +0.051, chain5 +0.155, b0t -0.018
  - vicdemand slope 0p0 partner_missing False truth at mode False: n 1432, truth mean +0.04, RMSE b2 0.707, null 0.734, chain5 0.670, b0t 0.731; bias b2 -0.070, null -0.044, chain5 -0.068, b0t -0.046
  - vicdemand slope 0p0 partner_missing False truth at mode True: n 963, truth mean -0.00, RMSE b2 0.378, null 0.449, chain5 0.337, b0t 0.372; bias b2 +0.034, null +0.040, chain5 +0.014, b0t +0.011
  - vicdemand slope 0p0 partner_missing True truth at mode False: n 2254, truth mean -0.00, RMSE b2 1.012, null 1.030, chain5 1.010, b0t 1.027; bias b2 -0.055, null -0.011, chain5 -0.015, b0t +0.011
  - vicdemand slope 0p0 partner_missing True truth at mode True: n 1351, truth mean -0.00, RMSE b2 0.222, null 0.268, chain5 0.223, b0t 0.269; bias b2 +0.038, null +0.077, chain5 +0.056, b0t -0.001
  - vicdemand slope 2p0 partner_missing False truth at mode False: n 1093, truth mean +0.13, RMSE b2 0.850, null 0.891, chain5 0.852, b0t 0.795; bias b2 -0.198, null -0.255, chain5 -0.226, b0t -0.073
  - vicdemand slope 2p0 partner_missing False truth at mode True: n 621, truth mean +0.60, RMSE b2 0.168, null 0.196, chain5 0.165, b0t 0.216; bias b2 -0.010, null -0.015, chain5 -0.032, b0t -0.044
  - vicdemand slope 2p0 partner_missing True truth at mode False: n 2734, truth mean +1.68, RMSE b2 1.531, null 1.146, chain5 0.993, b0t 1.059; bias b2 -1.185, null -0.694, chain5 -0.419, b0t -0.568
  - vicdemand slope 2p0 partner_missing True truth at mode True: n 1552, truth mean +0.60, RMSE b2 0.141, null 0.161, chain5 0.151, b0t 0.155; bias b2 +0.039, null +0.086, chain5 +0.081, b0t +0.050

# E. Composition: the mechanism's scored cells are not the twin's. Truth mean/SD (ledger units) by variant and partner state

                                 size   mean    std
slope partner_missing column                       
0p0   False           date       2373  0.032  1.017
                      nswdemand  2395  0.007  0.976
                      nswprice   2439 -0.014  0.982
                      transfer   2373  0.000  1.022
                      vicdemand  2395  0.023  1.011
                      vicprice   2439  0.017  1.321
      True            date       3627  0.009  1.010
                      nswdemand  3605 -0.016  0.989
                      nswprice   3561 -0.022  0.844
                      transfer   3627  0.002  1.004
                      vicdemand  3605 -0.001  0.984
                      vicprice   3561 -0.006  0.898
2p0   False           date       1932 -0.444  0.828
                      nswdemand  1714 -0.179  1.020
                      nswprice   1781  0.052  0.593
                      transfer   1932 -0.727  1.117
                      vicdemand  1714  0.299  0.865
                      vicprice   1781  0.526  1.750
      True            date       4068  0.977  0.643
                      nswdemand  4286  1.264  0.724
                      nswprice   4219  0.838  1.506
                      transfer   4068  1.761  1.456
                      vicdemand  4286  1.290  0.922
                      vicprice   4219  1.413  2.603

ledger unit / complete-table SD unit (scale_to_common), mean by variant and column: >1 means the ledger's unit is smaller than the complete table's SD
slope        0p0    2p0
column                 
date       1.007  1.015
nswdemand  0.989  1.109
nswprice   0.927  1.184
transfer   1.007  1.592
vicdemand  0.997  1.120
vicprice   1.002  2.050

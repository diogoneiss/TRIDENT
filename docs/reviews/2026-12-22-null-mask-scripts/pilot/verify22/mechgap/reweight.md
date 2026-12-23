# 1. Twin reweighted to the mechanism variant's truth distribution (per column and draw), errors in complete-table SD units

## partner missing: effective sample size of the twin's weights per fold: mean 1449 of 2159 cells (min 1391); mechanism mass in bins the twin lacks: 0.00%; max weight 2.3
   weighted twin truth mean per column (ledger units) vs mechanism: date +0.64/+0.98, transfer +0.74/+1.76, nswprice +0.33/+0.84, vicprice +0.34/+1.41, nswdemand +0.66/+1.26, vicdemand +0.61/+1.29
- rmse chain5 vs null: mechanism -7.5% [-10.1%, -4.9%]; twin as is +1.8% [-3.7%, +7.8%], net -9.2% [-16.0%, -1.9%]; twin reweighted -0.1% [-5.5%, +5.6%], net -7.4% [-14.2%, -0.2%] (10/10 folds < 0)
- rmse chain5 vs b0t: mechanism -6.0% [-8.4%, -3.5%]; twin as is -1.1% [-4.1%, +2.0%], net -4.9% [-9.5%, -0.1%]; twin reweighted -2.2% [-4.8%, +0.3%], net -3.8% [-7.0%, -0.5%] (9/10 folds < 0)
- rmse chain5 vs bag: mechanism -5.4% [-7.3%, -3.4%]; twin as is +0.8% [-3.1%, +4.8%], net -6.1% [-11.2%, -0.8%]; twin reweighted -0.3% [-3.5%, +3.0%], net -5.1% [-9.3%, -0.7%] (10/10 folds < 0)
- rmse b0t vs null: mechanism -1.7% [-4.0%, +0.7%]; twin as is +3.0% [-1.1%, +7.2%], net -4.5% [-9.3%, +0.6%]; twin reweighted +2.2% [-3.1%, +7.8%], net -3.8% [-9.7%, +2.4%] (7/10 folds < 0)
- rmse null vs b2: mechanism -8.8% [-12.2%, -5.3%]; twin as is +1.3% [-1.0%, +3.6%], net -10.0% [-13.2%, -6.6%]; twin reweighted +1.5% [-1.6%, +4.7%], net -10.2% [-14.1%, -6.1%] (10/10 folds < 0)
- mae chain5 vs null: mechanism -8.8% [-11.1%, -6.4%]; twin as is +0.6% [-2.9%, +4.1%], net -9.3% [-13.7%, -4.7%]; twin reweighted -1.3% [-4.8%, +2.4%], net -7.6% [-11.8%, -3.2%] (10/10 folds < 0)
- mae chain5 vs b0t: mechanism -4.3% [-6.4%, -2.1%]; twin as is +0.4% [-2.2%, +3.0%], net -4.7% [-8.5%, -0.7%]; twin reweighted -1.2% [-3.4%, +1.0%], net -3.1% [-6.5%, +0.4%] (9/10 folds < 0)
- mae chain5 vs bag: mechanism -3.7% [-5.3%, -2.0%]; twin as is +1.6% [-1.1%, +4.4%], net -5.2% [-8.9%, -1.4%]; twin reweighted +0.3% [-2.1%, +2.8%], net -4.0% [-7.1%, -0.6%] (9/10 folds < 0)
- mae b0t vs null: mechanism -4.7% [-7.6%, -1.6%]; twin as is +0.2% [-3.5%, +4.0%], net -4.8% [-9.8%, +0.4%]; twin reweighted -0.0% [-3.7%, +3.8%], net -4.7% [-9.3%, +0.3%] (8/10 folds < 0)
- mae null vs b2: mechanism -11.1% [-13.8%, -8.4%]; twin as is +2.1% [-0.8%, +5.2%], net -13.0% [-15.9%, -10.0%]; twin reweighted +2.4% [-1.7%, +6.6%], net -13.2% [-17.1%, -9.1%] (10/10 folds < 0)
   mean over columns of |bias|, complete-table SD units: mechanism b2 0.463, null 0.304, b0t 0.280, bag 0.287, chain5 0.190; reweighted twin b2 0.345, null 0.360, b0t 0.308, bag 0.311, chain5 0.327

## partner seen: effective sample size of the twin's weights per fold: mean 921 of 1441 cells (min 880); mechanism mass in bins the twin lacks: 0.00%; max weight 5.1
   weighted twin truth mean per column (ledger units) vs mechanism: date -0.68/-0.44, transfer -0.83/-0.73, nswprice -0.24/+0.05, vicprice -0.08/+0.53, nswdemand -0.61/-0.18, vicdemand -0.27/+0.30
- rmse chain5 vs null: mechanism -6.4% [-10.5%, -2.2%]; twin as is -10.7% [-15.9%, -5.2%], net +4.8% [-3.0%, +13.3%]; twin reweighted -8.7% [-14.1%, -3.0%], net +2.5% [-2.7%, +8.1%] (3/10 folds < 0)
- rmse chain5 vs b0t: mechanism -1.8% [-5.2%, +1.7%]; twin as is -7.9% [-13.6%, -1.9%], net +6.6% [-1.8%, +15.7%]; twin reweighted -7.3% [-10.6%, -4.0%], net +6.0% [+0.4%, +11.8%] (1/10 folds < 0)
- rmse chain5 vs bag: mechanism -0.3% [-4.3%, +3.7%]; twin as is -6.8% [-11.2%, -2.1%], net +6.9% [-1.3%, +15.8%]; twin reweighted -6.0% [-9.1%, -2.8%], net +6.0% [+0.2%, +12.1%] (1/10 folds < 0)
- rmse b0t vs null: mechanism -4.7% [-8.4%, -0.8%]; twin as is -3.1% [-10.7%, +5.2%], net -1.7% [-10.4%, +8.0%]; twin reweighted -1.5% [-8.2%, +5.8%], net -3.3% [-10.2%, +4.3%] (6/10 folds < 0)
- rmse null vs b2: mechanism +1.9% [-2.0%, +6.1%]; twin as is +5.0% [+1.9%, +8.3%], net -2.9% [-7.7%, +2.1%]; twin reweighted +2.0% [-2.0%, +6.2%], net -0.0% [-4.1%, +4.2%] (4/10 folds < 0)
- mae chain5 vs null: mechanism -7.9% [-12.3%, -3.4%]; twin as is -14.4% [-20.4%, -8.0%], net +7.6% [-1.7%, +17.8%]; twin reweighted -11.8% [-18.4%, -4.7%], net +4.4% [-4.3%, +13.8%] (2/10 folds < 0)
- mae chain5 vs b0t: mechanism -3.0% [-7.1%, +1.2%]; twin as is -10.1% [-13.1%, -7.0%], net +7.8% [+1.8%, +14.2%]; twin reweighted -8.5% [-11.7%, -5.2%], net +6.0% [-0.0%, +12.4%] (2/10 folds < 0)
- mae chain5 vs bag: mechanism -0.9% [-4.3%, +2.7%]; twin as is -8.2% [-11.1%, -5.2%], net +8.0% [+2.0%, +14.3%]; twin reweighted -6.7% [-9.5%, -3.8%], net +6.3% [+1.0%, +11.8%] (0/10 folds < 0)
- mae b0t vs null: mechanism -5.0% [-9.2%, -0.7%]; twin as is -4.8% [-11.5%, +2.4%], net -0.2% [-8.5%, +8.8%]; twin reweighted -3.6% [-12.0%, +5.6%], net -1.5% [-10.7%, +8.6%] (6/10 folds < 0)
- mae null vs b2: mechanism +0.4% [-6.4%, +7.7%]; twin as is +6.8% [+0.7%, +13.4%], net -6.1% [-14.2%, +2.8%]; twin reweighted +3.5% [-2.6%, +10.1%], net -3.1% [-8.5%, +2.8%] (7/10 folds < 0)
   mean over columns of |bias|, complete-table SD units: mechanism b2 0.072, null 0.085, b0t 0.043, bag 0.048, chain5 0.085; reweighted twin b2 0.215, null 0.218, b0t 0.200, bag 0.204, chain5 0.218

## all: effective sample size of the twin's weights per fold: mean 3128 of 3600 cells (min 3086); mechanism mass in bins the twin lacks: 0.00%; max weight 1.6
   weighted twin truth mean per column (ledger units) vs mechanism: date +0.21/+0.52, transfer +0.24/+0.96, nswprice +0.17/+0.60, vicprice +0.23/+1.15, nswdemand +0.30/+0.85, vicdemand +0.36/+1.01
- rmse chain5 vs null: mechanism -7.3% [-9.8%, -4.8%]; twin as is -2.7% [-7.6%, +2.4%], net -4.7% [-11.2%, +2.3%]; twin reweighted -3.8% [-8.7%, +1.5%], net -3.7% [-10.4%, +3.5%] (8/10 folds < 0)
- rmse chain5 vs b0t: mechanism -5.3% [-7.3%, -3.1%]; twin as is -3.3% [-5.0%, -1.5%], net -2.1% [-5.0%, +1.0%]; twin reweighted -3.8% [-5.7%, -1.9%], net -1.5% [-4.1%, +1.1%] (9/10 folds < 0)
- rmse chain5 vs bag: mechanism -4.6% [-6.1%, -3.0%]; twin as is -1.7% [-3.4%, +0.1%], net -3.0% [-5.7%, -0.1%]; twin reweighted -2.3% [-3.6%, -1.0%], net -2.3% [-4.6%, +0.1%] (9/10 folds < 0)
- rmse b0t vs null: mechanism -2.2% [-4.6%, +0.3%]; twin as is +0.5% [-5.2%, +6.7%], net -2.7% [-8.9%, +4.0%]; twin reweighted +0.1% [-6.6%, +7.2%], net -2.2% [-9.3%, +5.4%] (7/10 folds < 0)
- rmse null vs b2: mechanism -7.3% [-10.4%, -4.0%]; twin as is +2.7% [+0.5%, +4.8%], net -9.7% [-12.7%, -6.5%]; twin reweighted +2.5% [-0.2%, +5.2%], net -9.5% [-13.0%, -5.9%] (10/10 folds < 0)
- mae chain5 vs null: mechanism -8.6% [-10.9%, -6.2%]; twin as is -4.8% [-8.8%, -0.6%], net -4.0% [-9.1%, +1.4%]; twin reweighted -5.5% [-9.2%, -1.5%], net -3.3% [-8.0%, +1.7%] (8/10 folds < 0)
- mae chain5 vs b0t: mechanism -4.0% [-6.0%, -2.0%]; twin as is -3.2% [-4.9%, -1.5%], net -0.8% [-3.7%, +2.2%]; twin reweighted -3.7% [-5.2%, -2.2%], net -0.3% [-3.0%, +2.5%] (6/10 folds < 0)
- mae chain5 vs bag: mechanism -3.0% [-4.5%, -1.5%]; twin as is -1.7% [-3.2%, -0.2%], net -1.3% [-3.7%, +1.2%]; twin reweighted -2.3% [-3.6%, -0.9%], net -0.8% [-2.9%, +1.4%] (7/10 folds < 0)
- mae b0t vs null: mechanism -4.8% [-7.8%, -1.6%]; twin as is -1.6% [-6.3%, +3.3%], net -3.2% [-9.1%, +3.1%]; twin reweighted -1.8% [-6.1%, +2.7%], net -3.0% [-8.5%, +2.8%] (7/10 folds < 0)
- mae null vs b2: mechanism -8.8% [-11.9%, -5.6%]; twin as is +3.8% [-0.1%, +7.7%], net -12.1% [-16.0%, -8.0%]; twin reweighted +3.6% [-0.3%, +7.6%], net -12.0% [-16.1%, -7.6%] (10/10 folds < 0)
   mean over columns of |bias|, complete-table SD units: mechanism b2 0.336, null 0.232, b0t 0.205, bag 0.209, chain5 0.140; reweighted twin b2 0.120, null 0.127, b0t 0.092, bag 0.095, chain5 0.101

# 2. Where the pooled squared-error gap sits (ledger units, mechanism variant and twin, all 10 folds pooled)

- slope 2p0, chain5 - null: SSE gap -8557 (-12.5% of the reference's SSE); partner missing 85%, partner seen 15%; vicprice+nswprice 49%; by column date 2%, transfer 31%, nswprice 10%, vicprice 38%, nswdemand 8%, vicdemand 11%
- slope 2p0, chain5 - b0t: SSE gap -6484 (-9.8% of the reference's SSE); partner missing 91%, partner seen 9%; vicprice+nswprice 64%; by column date 2%, transfer 27%, nswprice 17%, vicprice 47%, nswdemand 2%, vicdemand 4%
- slope 2p0, b0t - null: SSE gap -2073 (-3.0% of the reference's SSE); partner missing 67%, partner seen 33%; vicprice+nswprice -1%; by column date 0%, transfer 42%, nswprice -12%, vicprice 11%, nswdemand 24%, vicdemand 34%
- slope 2p0, null - b2: SSE gap -5680 (-7.7% of the reference's SSE); partner missing 105%, partner seen -5%; vicprice+nswprice 25%; by column date 15%, transfer -6%, nswprice 5%, vicprice 20%, nswdemand 18%, vicdemand 48%
- slope 0p0, chain5 - null: SSE gap -1823 (-7.5% of the reference's SSE); partner missing -6%, partner seen 106%; vicprice+nswprice 46%; by column date 1%, transfer 21%, nswprice 8%, vicprice 38%, nswdemand 14%, vicdemand 18%
- slope 0p0, chain5 - b0t: SSE gap -1615 (-6.7% of the reference's SSE); partner missing 31%, partner seen 69%; vicprice+nswprice 48%; by column date 8%, transfer 17%, nswprice 33%, vicprice 15%, nswdemand 12%, vicdemand 16%
- slope 0p0, b0t - null: SSE gap -208 (-0.9% of the reference's SSE); partner missing -295%, partner seen 395%; vicprice+nswprice 31%; by column date -51%, transfer 55%, nswprice -189%, vicprice 220%, nswdemand 28%, vicdemand 38%
- slope 0p0, null - b2: SSE gap +1206 (+5.2% of the reference's SSE); partner missing 32%, partner seen 68%; vicprice+nswprice 46%; by column date 11%, transfer 11%, nswprice 8%, vicprice 38%, nswdemand 13%, vicdemand 19%

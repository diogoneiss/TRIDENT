<!-- Single read of E238 Front 2, full (ticket imputation-protocol/120), run 2026-12-20 01:55 GMT-3 with `uv run --python 3.11 python -B scripts/explore/e238_downstream.py tally full` on the reader as committed in 5ef8ed3 (snapshot at 69c435b); copied verbatim. -->

## E238 Front 2, full (descriptive, no call)

### Block 1 · 60nan (12 variants)

Median over variants of the mean B2 − method (positive: B2's fill reads better); B2 better / none / worse.

| method | logistic f1 | logistic prauc | mlp f1 | mlp prauc | forest f1 | forest prauc | kmeans ari |
|---|---|---|---|---|---|---|---|
| remasker | +0.0098 (2/5/1) | +0.0160 (1/6/1) | +0.0039 (0/7/1) | +0.0135 (0/7/1) | +0.0015 (0/7/1) | +0.0045 (0/7/1) | +0.0137 (0/8/0) |
| macode | +0.0272 (5/6/1) | +0.0325 (7/4/1) | +0.0357 (5/6/1) | +0.0260 (6/5/1) | +0.0310 (5/5/2) | +0.0200 (4/6/2) | +0.0766 (8/3/1) |

ReMasker's Block 1 medians run over its 8 numerical tables, not the 12 of the other methods.

### Block 1 · 80nan (12 variants)

Median over variants of the mean B2 − method (positive: B2's fill reads better); B2 better / none / worse.

| method | logistic f1 | logistic prauc | mlp f1 | mlp prauc | forest f1 | forest prauc | kmeans ari |
|---|---|---|---|---|---|---|---|
| remasker | +0.0125 (3/4/1) | +0.0328 (3/4/1) | +0.0104 (1/6/1) | +0.0185 (2/5/1) | +0.0062 (2/5/1) | +0.0127 (1/5/2) | +0.0262 (1/7/0) |
| macode | +0.0263 (4/7/1) | +0.0355 (7/4/1) | +0.0224 (4/7/1) | +0.0351 (5/6/1) | +0.0073 (4/6/2) | +0.0131 (5/6/1) | +0.0473 (7/4/1) |

ReMasker's Block 1 medians run over its 8 numerical tables, not the 12 of the other methods.

### Block 2 · 60nan (4 variants)

Median over variants of the mean B2 − method (positive: B2's fill reads better); B2 better / none / worse.

| method | logistic f1 | logistic prauc | mlp f1 | mlp prauc | forest f1 | forest prauc | kmeans ari |
|---|---|---|---|---|---|---|---|
| remasker | +0.0245 (1/3/0) | +0.0285 (2/2/0) | +0.0160 (2/2/0) | +0.0208 (2/2/0) | +0.0125 (1/3/0) | +0.0169 (3/1/0) | +0.0173 (0/4/0) |
| macode | +0.0514 (3/1/0) | +0.0782 (4/0/0) | +0.0301 (2/2/0) | +0.0410 (3/1/0) | +0.0084 (1/3/0) | +0.0187 (1/2/1) | +0.0570 (3/1/0) |

### Block 2 · 80nan (4 variants)

Median over variants of the mean B2 − method (positive: B2's fill reads better); B2 better / none / worse.

| method | logistic f1 | logistic prauc | mlp f1 | mlp prauc | forest f1 | forest prauc | kmeans ari |
|---|---|---|---|---|---|---|---|
| remasker | +0.0316 (2/2/0) | +0.0423 (2/2/0) | +0.0275 (2/2/0) | +0.0331 (3/1/0) | +0.0186 (2/2/0) | +0.0375 (3/1/0) | +0.0281 (1/3/0) |
| macode | +0.0455 (2/2/0) | +0.0590 (3/1/0) | +0.0237 (2/2/0) | +0.0379 (3/1/0) | +0.0237 (1/3/0) | +0.0191 (2/2/0) | +0.0682 (3/1/0) |

### Block 3 · probit_60nan (4 variants)

Median over variants of the mean B2 − method (positive: B2's fill reads better); B2 better / none / worse.

| method | logistic f1 | logistic prauc | mlp f1 | mlp prauc | forest f1 | forest prauc | kmeans ari |
|---|---|---|---|---|---|---|---|
| remasker | +0.0486 (4/0/0) | +0.0428 (3/1/0) | +0.0271 (3/1/0) | +0.0315 (3/1/0) | +0.0232 (3/1/0) | +0.0236 (3/1/0) | +0.0227 (1/3/0) |
| macode | +0.0821 (4/0/0) | +0.0908 (4/0/0) | +0.0255 (2/2/0) | +0.0364 (3/1/0) | +0.0053 (1/3/0) | +0.0171 (1/3/0) | +0.0655 (3/1/0) |

### Drift of the remasker refits from E236's recorded impute_score (GPU nondeterminism; descriptive)

Relative |E238 − E236| / E236 per (seed, fold); 48 items expected.

| block | fold pairs | median | max |
|---|---|---|---|
| 1 | 240 | 0.00e+00 | 0.00e+00 |

Without five finite fold pairs: none.


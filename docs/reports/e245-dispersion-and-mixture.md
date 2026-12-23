# E245 · Dispersion of the fills, and an equal-weight mixture: B2 against TabPFN v2 (ticket 124)

Read 2026-12-23 02:51 GMT-3 from commit `e76d6b8cfb3dd1018976946434063f0deffcc9e1`, command `scripts/explore/e245_read.py read`, 6 processes.

r: per numerical column sd(fills) / sd(truths) over the scored cells, averaged over columns; |r − 1| is 0 when the fills spread as the truths do. Differences are B2 minus TabPFN v2, lower is better. NB: Nadeau–Bengio 95% interval over the (seed, fold) pairs at that test/train ratio; 1/4 carries the calls, 2/7 and the older t rule are beside.

## Coverage and gate

| block | source | items with 5 folds / expected |
|---|---|---|
| 1 | B2 (`e237-b1-b2`, ledgers) | 120 / 120 |
| 1 | TabPFN v2 record | 120 / 120 |
| 1 | TabPFN v2 fills | 120 / 120 |
| 2 | B2 (`e236-b2-b2`, ledgers) | 48 / 48 |
| 2 | TabPFN v2 record | 48 / 48 |
| 2 | TabPFN v2 fills | 48 / 48 |
| 3 | B2 (`e237-b3-b2`, ledgers) | 24 / 24 |
| 3 | TabPFN v2 record | 24 / 24 |
| 3 | TabPFN v2 fills | 24 / 24 |

Items dropped by the gate: 0 of 192.

Folds flagged (drift within 0.005) and kept: 5 (TabPFN v2 pendigits_40nan_s7002 fold 3: check 2, drift 7.24e-07; TabPFN v2 letter_20nan_s7002 fold 1: check 2, drift 3.50e-06; TabPFN v2 letter_20nan_s7002 fold 2: check 2, drift 1.18e-06; TabPFN v2 letter_20nan_s7002 fold 4: check 2, drift 5.94e-07; TabPFN v2 letter_20nan_s7002 fold 5: check 2, drift 1.78e-06).

Folds without r (no column with two distinct truths), out of the dispersion pairs: 0.

## Block 1: 40 variants

- **Primary call, |r − 1|, B2 minus TabPFN v2, two-sided Wilcoxon over 10 tables: SUPPORTED**, p 0.00391, median table difference -0.0544.
- Rule: supported with p < 0.05 and B2 closer to the truth's spread; refuted with p < 0.05 and TabPFN v2 closer; mixed otherwise.

### 1.1 B2 minus TabPFN v2: better / none / worse per variant

| measure | median table difference | NB 1/4 | NB 2/7 | old t | Wilcoxon p over tables |
|---|---|---|---|---|---|
| abs(r − 1), the measure | -0.0544 | 21 / 18 / 1 | 20 / 19 / 1 | 26 / 10 / 4 | 0.00391 (n 10) |
| mean over columns of abs(r − 1), beside | -0.0418 | 16 / 21 / 3 | 16 / 21 / 3 | 22 / 14 / 4 | 0.00586 (n 10) |
| per-column 1-Wasserstein distance (z), beside | -0.0184 | 14 / 17 / 9 | 14 / 17 / 9 | 20 / 11 / 9 | 0.00195 (n 10) |

### 1.2 Dispersion per variant

| variant | r, B2 | r, TabPFN v2 | abs(r − 1), B2 | abs(r − 1), TabPFN v2 | difference [NB 1/4] | call |
|---|---|---|---|---|---|---|
| climate-model-simulation-crashes_20nan | 0.0788 | 0.0310 | 0.9212 | 0.9690 | -0.0479 [-0.0967, +0.0009] | none |
| climate-model-simulation-crashes_40nan | 0.1130 | 0.0437 | 0.8870 | 0.9563 | -0.0693 [-0.1805, +0.0419] | none |
| climate-model-simulation-crashes_60nan | 0.0983 | 0.0765 | 0.9017 | 0.9235 | -0.0218 [-0.0906, +0.0470] | none |
| climate-model-simulation-crashes_80nan | 0.1356 | 0.0984 | 0.8644 | 0.9016 | -0.0373 [-0.1820, +0.1075] | none |
| wall-robot-navigation_20nan | 0.8868 | 0.8251 | 0.1132 | 0.1749 | -0.0618 [-0.0733, -0.0503] | better |
| wall-robot-navigation_40nan | 0.8614 | 0.7869 | 0.1386 | 0.2131 | -0.0745 [-0.0938, -0.0552] | better |
| wall-robot-navigation_60nan | 0.8162 | 0.7075 | 0.1838 | 0.2925 | -0.1087 [-0.1295, -0.0879] | better |
| wall-robot-navigation_80nan | 0.6649 | 0.5088 | 0.3351 | 0.4912 | -0.1561 [-0.2080, -0.1043] | better |
| mfeat-zernike_20nan | 0.9534 | 0.9606 | 0.0466 | 0.0394 | +0.0072 [-0.0006, +0.0151] | none |
| mfeat-zernike_40nan | 0.9251 | 0.9222 | 0.0749 | 0.0778 | -0.0030 [-0.0121, +0.0062] | none |
| mfeat-zernike_60nan | 0.8531 | 0.8318 | 0.1469 | 0.1682 | -0.0212 [-0.0341, -0.0084] | better |
| mfeat-zernike_80nan | 0.7472 | 0.6331 | 0.2528 | 0.3669 | -0.1141 [-0.1377, -0.0906] | better |
| segment_20nan | 0.8854 | 0.7578 | 0.1226 | 0.2422 | -0.1196 [-0.1780, -0.0612] | better |
| segment_40nan | 0.9255 | 0.7856 | 0.1180 | 0.2144 | -0.0964 [-0.1857, -0.0072] | better |
| segment_60nan | 0.8521 | 0.6907 | 0.2122 | 0.3093 | -0.0970 [-0.1805, -0.0136] | better |
| segment_80nan | 0.7913 | 0.5654 | 0.2921 | 0.4346 | -0.1425 [-0.2799, -0.0050] | better |
| cmc_20nan | 0.6291 | 0.5338 | 0.3709 | 0.4662 | -0.0953 [-0.1505, -0.0400] | better |
| cmc_40nan | 0.4737 | 0.4228 | 0.5263 | 0.5772 | -0.0509 [-0.1421, +0.0402] | none |
| cmc_60nan | 0.4055 | 0.3545 | 0.5945 | 0.6455 | -0.0509 [-0.2075, +0.1057] | none |
| cmc_80nan | 0.2566 | 0.1730 | 0.7434 | 0.8270 | -0.0835 [-0.2162, +0.0491] | none |
| steel-plates-fault_20nan | 0.9472 | 0.9275 | 0.0528 | 0.0725 | -0.0197 [-0.0302, -0.0092] | better |
| steel-plates-fault_40nan | 0.8983 | 0.8675 | 0.1017 | 0.1325 | -0.0309 [-0.0480, -0.0138] | better |
| steel-plates-fault_60nan | 0.8372 | 0.7845 | 0.1628 | 0.2155 | -0.0527 [-0.0724, -0.0329] | better |
| steel-plates-fault_80nan | 0.8099 | 0.6004 | 0.1919 | 0.3996 | -0.2077 [-0.3112, -0.1042] | better |
| wdbc_20nan | 0.8830 | 0.9338 | 0.1170 | 0.0662 | +0.0508 [+0.0085, +0.0930] | worse |
| wdbc_40nan | 0.8571 | 0.9012 | 0.1429 | 0.0988 | +0.0442 [-0.0030, +0.0913] | none |
| wdbc_60nan | 0.8039 | 0.8090 | 0.1961 | 0.1910 | +0.0051 [-0.0364, +0.0466] | none |
| wdbc_80nan | 0.7801 | 0.5196 | 0.2199 | 0.4804 | -0.2604 [-0.3114, -0.2095] | better |
| texture_20nan | 1.0000 | 0.9834 | 0.0030 | 0.0166 | -0.0136 [-0.0195, -0.0076] | better |
| texture_40nan | 0.9933 | 0.9755 | 0.0069 | 0.0245 | -0.0176 [-0.0212, -0.0139] | better |
| texture_60nan | 0.9863 | 0.9716 | 0.0137 | 0.0284 | -0.0146 [-0.0253, -0.0040] | better |
| texture_80nan | 0.9630 | 0.9286 | 0.0370 | 0.0714 | -0.0343 [-0.0459, -0.0228] | better |
| churn_20nan | 0.5169 | 0.5114 | 0.4831 | 0.4886 | -0.0054 [-0.0198, +0.0089] | none |
| churn_40nan | 0.4429 | 0.4456 | 0.5571 | 0.5544 | +0.0027 [-0.0215, +0.0269] | none |
| churn_60nan | 0.3588 | 0.3645 | 0.6412 | 0.6355 | +0.0057 [-0.0154, +0.0268] | none |
| churn_80nan | 0.2073 | 0.2713 | 0.7927 | 0.7287 | +0.0640 [-0.0396, +0.1677] | none |
| diabetes_20nan | 0.5424 | 0.4746 | 0.4576 | 0.5254 | -0.0678 [-0.1552, +0.0196] | none |
| diabetes_40nan | 0.4908 | 0.4070 | 0.5092 | 0.5930 | -0.0838 [-0.1390, -0.0286] | better |
| diabetes_60nan | 0.3456 | 0.3164 | 0.6544 | 0.6836 | -0.0292 [-0.2193, +0.1608] | none |
| diabetes_80nan | 0.2704 | 0.1926 | 0.7296 | 0.8074 | -0.0778 [-0.3315, +0.1760] | none |

### 1.3 The equal-weight mixture, `impute_score`

- **Mixture call (NB 1/4): NO CALL**, better than both on 9 of 40: wall-robot-navigation_20nan, wall-robot-navigation_40nan, wall-robot-navigation_60nan, wall-robot-navigation_80nan, mfeat-zernike_40nan, mfeat-zernike_60nan, mfeat-zernike_80nan, steel-plates-fault_40nan, steel-plates-fault_80nan.
- Rule: complementary with 13 or more of 40; not complementary with 3 or fewer; no call in between.

| mixture | NB 1/4 | NB 2/7 | old t |
|---|---|---|---|
| better than both | 9 | 9 | 16 |
| against B2, better / none / worse | 31 / 8 / 1 | 31 / 8 / 1 | 37 / 2 / 1 |
| against TabPFN v2, better / none / worse | 12 / 22 / 6 | 12 / 24 / 4 | 19 / 12 / 9 |

| variant | B2 | TabPFN v2 | mixture | mixture − B2 [NB 1/4] | mixture − TabPFN v2 [NB 1/4] | both |
|---|---|---|---|---|---|---|
| climate-model-simulation-crashes_20nan | 1.0112 | 1.0038 | 1.0039 | -0.0073 [-0.0153, +0.0007] | +0.0001 [-0.0066, +0.0067] | no |
| climate-model-simulation-crashes_40nan | 1.0160 | 1.0018 | 1.0037 | -0.0123 [-0.0292, +0.0046] | +0.0019 [-0.0055, +0.0094] | no |
| climate-model-simulation-crashes_60nan | 1.0138 | 1.0068 | 1.0053 | -0.0085 [-0.0175, +0.0006] | -0.0014 [-0.0076, +0.0047] | no |
| climate-model-simulation-crashes_80nan | 1.0249 | 1.0065 | 1.0084 | -0.0164 [-0.0403, +0.0074] | +0.0020 [-0.0113, +0.0152] | no |
| wall-robot-navigation_20nan | 0.5763 | 0.5737 | 0.5556 | -0.0207 [-0.0255, -0.0159] | -0.0181 [-0.0230, -0.0131] | yes |
| wall-robot-navigation_40nan | 0.6286 | 0.6240 | 0.6036 | -0.0249 [-0.0285, -0.0214] | -0.0204 [-0.0258, -0.0150] | yes |
| wall-robot-navigation_60nan | 0.7116 | 0.7110 | 0.6840 | -0.0276 [-0.0313, -0.0238] | -0.0270 [-0.0336, -0.0205] | yes |
| wall-robot-navigation_80nan | 0.8820 | 0.8719 | 0.8513 | -0.0307 [-0.0372, -0.0243] | -0.0207 [-0.0272, -0.0141] | yes |
| mfeat-zernike_20nan | 0.2988 | 0.2546 | 0.2528 | -0.0460 [-0.0516, -0.0405] | -0.0018 [-0.0071, +0.0035] | no |
| mfeat-zernike_40nan | 0.4040 | 0.3811 | 0.3652 | -0.0388 [-0.0430, -0.0347] | -0.0159 [-0.0203, -0.0115] | yes |
| mfeat-zernike_60nan | 0.5503 | 0.5435 | 0.5180 | -0.0322 [-0.0367, -0.0278] | -0.0255 [-0.0319, -0.0191] | yes |
| mfeat-zernike_80nan | 0.7948 | 0.7478 | 0.7363 | -0.0585 [-0.0648, -0.0522] | -0.0115 [-0.0167, -0.0062] | yes |
| segment_20nan | 0.5354 | 0.5697 | 0.5281 | -0.0073 [-0.0504, +0.0358] | -0.0415 [-0.0890, +0.0059] | no |
| segment_40nan | 0.5653 | 0.5322 | 0.5212 | -0.0440 [-0.0838, -0.0043] | -0.0110 [-0.0322, +0.0102] | no |
| segment_60nan | 0.6824 | 0.6621 | 0.6518 | -0.0307 [-0.0567, -0.0046] | -0.0103 [-0.0211, +0.0005] | no |
| segment_80nan | 0.8303 | 0.8079 | 0.7992 | -0.0311 [-0.0453, -0.0168] | -0.0087 [-0.0177, +0.0002] | no |
| cmc_20nan | 0.8950 | 0.8849 | 0.8890 | -0.0060 [-0.0116, -0.0005] | +0.0041 [-0.0412, +0.0494] | no |
| cmc_40nan | 0.9280 | 0.9018 | 0.9239 | -0.0041 [-0.0084, +0.0003] | +0.0221 [-0.0045, +0.0488] | no |
| cmc_60nan | 0.9708 | 0.9382 | 0.9660 | -0.0047 [-0.0074, -0.0021] | +0.0279 [+0.0011, +0.0547] | no |
| cmc_80nan | 1.0321 | 0.9889 | 1.0273 | -0.0048 [-0.0085, -0.0011] | +0.0384 [+0.0034, +0.0733] | no |
| steel-plates-fault_20nan | 0.4410 | 0.4149 | 0.4091 | -0.0319 [-0.0548, -0.0091] | -0.0058 [-0.0185, +0.0069] | no |
| steel-plates-fault_40nan | 0.5496 | 0.5434 | 0.5265 | -0.0230 [-0.0378, -0.0083] | -0.0168 [-0.0313, -0.0024] | yes |
| steel-plates-fault_60nan | 0.6648 | 0.6415 | 0.6317 | -0.0330 [-0.0514, -0.0147] | -0.0097 [-0.0248, +0.0054] | no |
| steel-plates-fault_80nan | 0.8224 | 0.7821 | 0.7702 | -0.0522 [-0.0642, -0.0401] | -0.0119 [-0.0202, -0.0036] | yes |
| wdbc_20nan | 0.4923 | 0.4331 | 0.4383 | -0.0540 [-0.0720, -0.0360] | +0.0053 [-0.0203, +0.0308] | no |
| wdbc_40nan | 0.5450 | 0.4817 | 0.4836 | -0.0613 [-0.0871, -0.0356] | +0.0019 [-0.0153, +0.0192] | no |
| wdbc_60nan | 0.6600 | 0.5923 | 0.5985 | -0.0615 [-0.0790, -0.0440] | +0.0062 [-0.0094, +0.0218] | no |
| wdbc_80nan | 0.8386 | 0.7956 | 0.7808 | -0.0579 [-0.0719, -0.0438] | -0.0149 [-0.0301, +0.0004] | no |
| texture_20nan | 0.1158 | 0.1131 | 0.1030 | -0.0128 [-0.0187, -0.0069] | -0.0101 [-0.0217, +0.0015] | no |
| texture_40nan | 0.1353 | 0.1491 | 0.1306 | -0.0047 [-0.0095, +0.0000] | -0.0185 [-0.0260, -0.0109] | no |
| texture_60nan | 0.1742 | 0.2020 | 0.1737 | -0.0005 [-0.0033, +0.0023] | -0.0283 [-0.0347, -0.0218] | no |
| texture_80nan | 0.2885 | 0.3426 | 0.2924 | +0.0039 [+0.0008, +0.0071] | -0.0502 [-0.0547, -0.0457] | no |
| churn_20nan | 0.7703 | 0.7634 | 0.7665 | -0.0038 [-0.0051, -0.0024] | +0.0031 [+0.0001, +0.0061] | no |
| churn_40nan | 0.8462 | 0.8337 | 0.8400 | -0.0063 [-0.0082, -0.0044] | +0.0063 [+0.0013, +0.0113] | no |
| churn_60nan | 0.9104 | 0.8968 | 0.9042 | -0.0061 [-0.0089, -0.0033] | +0.0075 [+0.0005, +0.0144] | no |
| churn_80nan | 0.9892 | 0.9497 | 0.9709 | -0.0183 [-0.0267, -0.0099] | +0.0211 [+0.0124, +0.0298] | no |
| diabetes_20nan | 0.8925 | 0.8630 | 0.8664 | -0.0261 [-0.0382, -0.0140] | +0.0034 [-0.0057, +0.0124] | no |
| diabetes_40nan | 0.9443 | 0.9117 | 0.9158 | -0.0285 [-0.0409, -0.0161] | +0.0041 [-0.0062, +0.0144] | no |
| diabetes_60nan | 0.9940 | 0.9516 | 0.9586 | -0.0354 [-0.0525, -0.0183] | +0.0069 [-0.0038, +0.0177] | no |
| diabetes_80nan | 1.0410 | 0.9916 | 0.9998 | -0.0413 [-0.0756, -0.0069] | +0.0082 [-0.0066, +0.0229] | no |

## Block 2: 16 variants

- **Block 2 call, |r − 1|, B2 against TabPFN v2 (NB 1/4): SUPPORTED**, better / none / worse 16 / 0 / 0 of 16.
- Rule: supported with better on at least half and worse on at most 1; refuted with more worse than better; mixed otherwise.

### 2.1 B2 minus TabPFN v2: better / none / worse per variant

| measure | median table difference | NB 1/4 | NB 2/7 | old t | Wilcoxon p over tables |
|---|---|---|---|---|---|
| abs(r − 1), the measure | -0.0867 | 16 / 0 / 0 | 16 / 0 / 0 | 16 / 0 / 0 | 0.125 (n 4) |
| mean over columns of abs(r − 1), beside | -0.0799 | 15 / 1 / 0 | 15 / 1 / 0 | 16 / 0 / 0 | 0.125 (n 4) |
| per-column 1-Wasserstein distance (z), beside | -0.0242 | 8 / 5 / 3 | 8 / 5 / 3 | 10 / 2 / 4 | 0.25 (n 4) |

### 2.2 Dispersion per variant

| variant | r, B2 | r, TabPFN v2 | abs(r − 1), B2 | abs(r − 1), TabPFN v2 | difference [NB 1/4] | call |
|---|---|---|---|---|---|---|
| pendigits_20nan | 0.9713 | 0.9477 | 0.0287 | 0.0523 | -0.0236 [-0.0293, -0.0180] | better |
| pendigits_40nan | 0.9413 | 0.8938 | 0.0587 | 0.1062 | -0.0475 [-0.0532, -0.0418] | better |
| pendigits_60nan | 0.8810 | 0.8028 | 0.1190 | 0.1972 | -0.0782 [-0.0849, -0.0715] | better |
| pendigits_80nan | 0.6490 | 0.5975 | 0.3510 | 0.4025 | -0.0515 [-0.0887, -0.0142] | better |
| letter_20nan | 0.9312 | 0.8769 | 0.0688 | 0.1231 | -0.0544 [-0.0600, -0.0487] | better |
| letter_40nan | 0.8709 | 0.7753 | 0.1291 | 0.2247 | -0.0955 [-0.1010, -0.0901] | better |
| letter_60nan | 0.7556 | 0.6184 | 0.2444 | 0.3816 | -0.1371 [-0.1512, -0.1230] | better |
| letter_80nan | 0.5250 | 0.4153 | 0.4750 | 0.5847 | -0.1097 [-0.1354, -0.0840] | better |
| vehicle_20nan | 0.9091 | 0.8740 | 0.0909 | 0.1260 | -0.0351 [-0.0590, -0.0112] | better |
| vehicle_40nan | 0.8551 | 0.8170 | 0.1449 | 0.1830 | -0.0380 [-0.0604, -0.0157] | better |
| vehicle_60nan | 0.8200 | 0.7638 | 0.1800 | 0.2362 | -0.0562 [-0.0836, -0.0288] | better |
| vehicle_80nan | 0.7922 | 0.6243 | 0.2078 | 0.3757 | -0.1679 [-0.2233, -0.1124] | better |
| biodeg_20nan | 0.8434 | 0.7461 | 0.1566 | 0.2539 | -0.0974 [-0.1451, -0.0496] | better |
| biodeg_40nan | 0.8086 | 0.6654 | 0.1914 | 0.3346 | -0.1432 [-0.1976, -0.0888] | better |
| biodeg_60nan | 0.7045 | 0.5543 | 0.2955 | 0.4457 | -0.1502 [-0.2245, -0.0759] | better |
| biodeg_80nan | 0.5682 | 0.3469 | 0.4318 | 0.6531 | -0.2214 [-0.4107, -0.0320] | better |

## Block 3: 8 variants

- **Block 3 call, |r − 1|, B2 against TabPFN v2 (NB 1/4): SUPPORTED**, better / none / worse 7 / 1 / 0 of 8.
- Rule: supported with better on at least half and worse on at most 1; refuted with more worse than better; mixed otherwise.

### 3.1 B2 minus TabPFN v2: better / none / worse per variant

| measure | median table difference | NB 1/4 | NB 2/7 | old t | Wilcoxon p over tables |
|---|---|---|---|---|---|
| abs(r − 1), the measure | -0.0751 | 7 / 1 / 0 | 7 / 1 / 0 | 7 / 1 / 0 | 0.125 (n 4) |
| mean over columns of abs(r − 1), beside | -0.0730 | 7 / 1 / 0 | 7 / 1 / 0 | 7 / 1 / 0 | 0.125 (n 4) |
| per-column 1-Wasserstein distance (z), beside | -0.0066 | 4 / 1 / 3 | 3 / 2 / 3 | 4 / 1 / 3 | 0.625 (n 4) |

### 3.2 Dispersion per variant

| variant | r, B2 | r, TabPFN v2 | abs(r − 1), B2 | abs(r − 1), TabPFN v2 | difference [NB 1/4] | call |
|---|---|---|---|---|---|---|
| pendigits_marf_60nan | 0.9474 | 0.9164 | 0.0526 | 0.0836 | -0.0310 [-0.0426, -0.0194] | better |
| pendigits_probit_60nan | 0.9016 | 0.8246 | 0.0984 | 0.1754 | -0.0771 [-0.0837, -0.0704] | better |
| letter_marf_60nan | 0.8883 | 0.8445 | 0.1117 | 0.1555 | -0.0439 [-0.0537, -0.0340] | better |
| letter_probit_60nan | 0.7368 | 0.5884 | 0.2632 | 0.4116 | -0.1484 [-0.1599, -0.1368] | better |
| vehicle_marf_60nan | 0.8699 | 0.8854 | 0.1301 | 0.1146 | +0.0155 [-0.0336, +0.0646] | none |
| vehicle_probit_60nan | 0.8252 | 0.7433 | 0.1748 | 0.2567 | -0.0818 [-0.0977, -0.0660] | better |
| biodeg_marf_60nan | 0.7492 | 0.6239 | 0.2508 | 0.3761 | -0.1253 [-0.1766, -0.0740] | better |
| biodeg_probit_60nan | 0.5158 | 0.4062 | 0.4842 | 0.5938 | -0.1095 [-0.1413, -0.0777] | better |


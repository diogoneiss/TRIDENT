# ReMasker: the authors' code, their published numbers and ours

30% MCAR through the authors' own evaluation (at most 8 columns get gaps), 5 seeds, 600 epochs. RMSE on the hidden cells, on the [0, 1] min-max scale. Every arm fits and fills the same whole table (transductive), with the same gaps. The tolerance was fixed before any run.

## Reading

- **The module's validation (`remask=reference` against the official code, the rule fixed beforehand) passes on `letter` and misses on `compression`.** On `letter` it is +0.8% [-0.7%, +2.3%]. On `compression` it is +5.5% [-1.7%, +12.8%]: half a point over the 5% limit, with an interval that contains zero, so five seeds do not tell a small real gap from noise. The cause was not looked for.
- **`remask=paper`, the mode of the project's B2 comparisons, agrees on both:** +2.8% [-0.8%, +6.3%] on `compression`, +2.4% [-0.2%, +5.0%] on `letter`. Both lean towards a slightly higher error of ours. It is a different rule by design, so this is a size of the difference, not a proof of the port.
- **The official code reproduces the published number on `letter` and not on `compression`.** There it scores 0.1373 against 0.1547: 11% *lower* error than the paper's bar, so the miss is not a weaker run of ours. We did not find the cause; the bar is read from a figure, and the arXiv v1 text gives no MCAR table to check it against.
- **`letter`'s ±0.0275 is the row number, not the method.** Two of the five seeds hide cells of that column and score about 0.12, the other three about 0.055, in all three arms alike.
- **What this does not cover:** on `letter`, ours was set from outside to the authors' width 64, depth 8 + 6 for this comparison. Every ReMasker run in the project, `letter` included, uses 32 and 6 + 4 (the authors' setting for `compression`), so the agreement on `letter` is about the code, not about that smaller network.
- One difference stays between the two codes: the cell embedding's bias starts at zero in ours and at U(-1, 1) in the released code.

## Against the published numbers

Published: the bars of the MCAR 0.3 figure in arXiv 2309.13793v1 (Appendix, "Overall Performance"), read from its vector file; the paper prints no MCAR number. "Allowed" is the published error bar or 5%, whichever is larger. ± is 1.96·std/√n, the spread the authors' code reports.

| table | arm | RMSE | published | difference | allowed | call | RMSE without the row number |
| --- | --- | --- | --- | --- | --- | --- | --- |
| compression | official code | 0.1373 ± 0.0031 | 0.1547 ± 0.0085 | -0.0174 (-11.3%) | 0.0085 | not reproduced | 0.1338 |
| compression | ours, `remask=reference` | 0.1449 ± 0.0081 | 0.1547 ± 0.0085 | -0.0098 (-6.3%) | 0.0085 | no call | 0.1405 |
| compression | ours, `remask=paper` | 0.1411 ± 0.0029 | 0.1547 ± 0.0085 | -0.0136 (-8.8%) | 0.0085 | no call | 0.1374 |
| letter | official code | 0.0805 ± 0.0275 | 0.0780 ± 0.0100 | +0.0025 (+3.1%) | 0.0100 | reproduced | 0.0539 |
| letter | ours, `remask=reference` | 0.0811 ± 0.0282 | 0.0780 ± 0.0100 | +0.0031 (+4.0%) | 0.0100 | no call | 0.0538 |
| letter | ours, `remask=paper` | 0.0824 ± 0.0278 | 0.0780 ± 0.0100 | +0.0044 (+5.6%) | 0.0100 | no call | 0.0554 |

The authors' files carry the row number as a feature, and their code imputes and scores it like any other. The last column leaves it out. In `letter` the class label is also one of the features.

## Ours against the official code

Difference of means over the official mean, paired by seed, with a 95% t interval over the seeds. "Agrees" is a mean difference within 5%.

| table | arm | difference | 95% interval | interval inside ±5% | call |
| --- | --- | --- | --- | --- | --- |
| compression | ours, `remask=reference` | +5.5% | [-1.7%, +12.8%] | no | differs |
| compression | ours, `remask=paper` | +2.8% | [-0.8%, +6.3%] | no | agrees |
| letter | ours, `remask=reference` | +0.8% | [-0.7%, +2.3%] | yes | agrees |
| letter | ours, `remask=paper` | +2.4% | [-0.2%, +5.0%] | yes | agrees |

## Runs

| table | arm | median minutes | alone on the card | device | rows that re-mask nothing | rows that show a gap |
| --- | --- | --- | --- | --- | --- | --- |
| compression | official code | 2.2 | 1 of 5 | NVIDIA GeForce RTX 5090 | 5.3% | 1.1% |
| compression | ours, `remask=reference` | 2.2 | 1 of 5 | NVIDIA GeForce RTX 5090 | 5.3% | 1.1% |
| compression | ours, `remask=paper` | 2.2 | 1 of 5 | NVIDIA GeForce RTX 5090 | 5.3% | 1.1% |
| letter | official code | 53.3 | 0 of 5 | NVIDIA GeForce RTX 5090 | 0.0% | 0.0% |
| letter | ours, `remask=reference` | 56.7 | 0 of 5 | NVIDIA GeForce RTX 5090 | 0.0% | 0.0% |
| letter | ours, `remask=paper` | 55.1 | 0 of 5 | NVIDIA GeForce RTX 5090 | 0.0% | 0.0% |

The last two columns are the released code's re-mask count on these gaps; under `remask=paper` they do not apply.

Upstream `69b4108`; `src/training/remasker.py` SHA-256 `3b1949b7fdf5`; python 3.11.16, torch 2.11.0+cu128, timm 1.0.32, numpy 1.23.5, pandas 2.3.3, scikit-learn 1.7.2, hyperimpute 0.1.17.

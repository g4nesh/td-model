# Search validation at smaller target ceilings

- Exploratory search validation only. Regret is final validation loss of the best completed rate minus the best of all 24 on that search seed, in nats per byte. Lower is better.
- Each point truncates the original funded trace to whole rounds. Qwen still saw its original 12-run, 600-second budget. This cannot estimate how it would respond to a smaller budget prompt.
- One full fit is 3,276,800 training targets. Fraction used divides by the current target ceiling. Charged search seconds include ranking and measured training costs. Actual spend can differ. The sequential grid fits even the smallest ceiling. The four-at-once grid is omitted.
- Uniform k samples k distinct completed rates from 24 without replacement. Its exact expectation matches only the target ceiling. Seconds use mean recorded fit time times k, excluding selection overhead. The 600-second cutoff is not applied to this reference.
- Means give each work equal weight across its two seeds and included nested prefixes. The 60k minus 180k difference mixes data reuse with content. The width-512 panel repeats two of the six works.
- Fixed slates use the same four rates at 20% and complete two. Only rounds funded by all five rankers in the same context enter the matched comparison. No adaptive proposals or prior results.
- No fresh-seed test losses, deployment costs or claims of generalization enter these diagnostics.
- Post hoc controls choose two rates without a training prefix. The analysis runs no new training, deployment, test or Qwen calls. The comparison holds the offers fixed, with two full fits implied per group versus 2.4 for a prefix ranker. No time is imputed to the controls.
- The reuse_32 rule was chosen after inspecting pair0 and pair1, covering four of the six works. At 32 or more planned training targets per training byte it takes the two smallest rates, otherwise the middle two. Its pooled results are exploratory and include the discovery data.

## Width 320 across 24 contexts

Each cell shows mean regret / charged search seconds / percent of ceiling used. The last column shows the 60k minus 180k regret gap at 12 fits.

| Method | 3 fits | 6 fits | 9 fits | 12 fits | Gap |
|---|---:|---:|---:|---:|---:|
| grid_full | 0.06569 / 26.5 / 100% | 0.00841 / 52.9 / 100% | 0.00835 / 79.5 / 100% | 0.00620 / 106.1 / 100% | +0.00995 |
| uniform_k | 0.08470 / 26.5 / 100% | 0.03346 / 53.0 / 100% | 0.01673 / 79.5 / 100% | 0.00917 / 106.1 / 100% | +0.01440 |
| qwen | 0.30281 / 23.6 / 80% | 0.23351 / 47.2 / 80% | 0.19018 / 71.0 / 80% | 0.09004 / 118.7 / 100% | +0.17859 |
| rp_local | 0.09744 / 22.7 / 80% | 0.05602 / 45.5 / 80% | 0.01948 / 68.3 / 80% | 0.00441 / 114.0 / 100% | +0.00558 |
| reversal_split | 0.11653 / 22.7 / 80% | 0.06718 / 45.5 / 80% | 0.02529 / 68.3 / 80% | 0.00988 / 114.0 / 100% | +0.01918 |
| blend50 | 0.09631 / 22.7 / 80% | 0.05557 / 45.5 / 80% | 0.01740 / 68.3 / 80% | 0.00384 / 114.0 / 100% | +0.00671 |
| slate_qwen | 0.23872 / 23.0 / 80% | 0.23865 / 46.1 / 80% | 0.19306 / 69.3 / 80% | 0.18654 / 115.6 / 100% | +0.36984 |
| slate_blend50 | 0.06569 / 22.2 / 80% | 0.00835 / 44.4 / 80% | 0.00644 / 66.8 / 80% | 0.00490 / 111.3 / 100% | +0.00786 |

### Matched promotions at 20% of training

Retention counts how often one of the two promoted rates achieves the best final validation loss among the four offers. Promotion regret is the loss gap to that best offer. Each context contributes its own mean over matched rounds.

| Ranker | Rounds per context | Retained | Promotion regret | 60k | 180k | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| slate_qwen | 5.00 | 37.5% | 0.22355 | 0.44425 | 0.00284 | 115.6 |
| slate_rp_local | 5.00 | 65.8% | 0.00611 | 0.00118 | 0.01105 | 111.3 |
| slate_reversal_split | 5.00 | 90.8% | 0.00838 | 0.01641 | 0.00034 | 111.3 |
| slate_blend50 | 5.00 | 94.2% | 0.00081 | 0.00118 | 0.00043 | 111.3 |
| slate_early | 5.00 | 37.5% | 0.22576 | 0.44867 | 0.00284 | 111.2 |

## Width 512 across 8 contexts

Each cell shows mean regret / charged search seconds / percent of ceiling used. The last column shows the 60k minus 180k regret gap at 12 fits.

| Method | 3 fits | 6 fits | 9 fits | 12 fits | Gap |
|---|---:|---:|---:|---:|---:|
| grid_full | 0.07366 / 40.4 / 100% | 0.00161 / 80.9 / 100% | 0.00161 / 121.3 / 100% | 0.00051 / 161.9 / 100% | -0.00103 |
| uniform_k | 0.09233 / 40.6 / 100% | 0.03565 / 81.1 / 100% | 0.01860 / 121.7 / 100% | 0.01069 / 162.2 / 100% | +0.01725 |
| qwen | 0.25580 / 35.6 / 80% | 0.13028 / 71.3 / 80% | 0.13028 / 106.9 / 80% | 0.06357 / 179.2 / 100% | +0.12358 |
| rp_local | 0.13016 / 34.8 / 80% | 0.09838 / 69.9 / 80% | 0.05432 / 104.7 / 80% | 0.00109 / 174.5 / 100% | -0.00217 |
| reversal_split | 0.15385 / 34.8 / 80% | 0.10026 / 69.6 / 80% | 0.05719 / 104.2 / 80% | 0.02150 / 174.4 / 100% | +0.04300 |
| blend50 | 0.12903 / 34.8 / 80% | 0.09697 / 69.6 / 80% | 0.05564 / 104.3 / 80% | 0.00086 / 174.1 / 100% | -0.00173 |
| slate_qwen | 0.28280 / 35.0 / 80% | 0.28280 / 70.1 / 80% | 0.19102 / 105.3 / 80% | 0.19076 / 176.0 / 100% | +0.37588 |
| slate_blend50 | 0.07366 / 34.1 / 80% | 0.00161 / 68.3 / 80% | 0.00051 / 102.8 / 80% | 0.00051 / 171.7 / 100% | -0.00103 |

### Matched promotions at 20% of training

Retention counts how often one of the two promoted rates achieves the best final validation loss among the four offers. Promotion regret is the loss gap to that best offer. Each context contributes its own mean over matched rounds.

| Ranker | Rounds per context | Retained | Promotion regret | 60k | 180k | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| slate_qwen | 5.00 | 27.5% | 0.27676 | 0.54637 | 0.00714 | 176.0 |
| slate_rp_local | 5.00 | 72.5% | 0.00251 | 0.00000 | 0.00501 | 171.7 |
| slate_reversal_split | 5.00 | 82.5% | 0.03649 | 0.07299 | 0.00000 | 171.7 |
| slate_blend50 | 5.00 | 97.5% | 0.00380 | 0.00760 | 0.00000 | 171.7 |
| slate_early | 5.00 | 27.5% | 0.27676 | 0.54637 | 0.00714 | 171.6 |

## Can rate alone explain the result?

Four controls use only the offered rates. The exploratory reuse_32 control also uses training size and was chosen after inspecting pair0 and pair1. The random pair averages all six choices per group and all joint paths across groups. Each cell shows promotion regret / retention / incumbent regret against all 24. Only the last two tables match both widths on the same two works, sizes, seeds and offers. These are validation comparisons at a fixed number of offers. No extra fit or test was run.

### Width 320, all six works (120 groups)

| Rule | 60k | 180k | Pooled |
|---|---:|---:|---:|
| slate_qwen | 0.44425 / 0.0% / 0.37146 | 0.00284 / 75.0% / 0.00162 | 0.22355 / 37.5% / 0.18654 |
| slate_rp_local | 0.00118 / 98.3% / 0.00883 | 0.01105 / 33.3% / 0.00298 | 0.00611 / 65.8% / 0.00590 |
| slate_reversal_split | 0.01641 / 86.7% / 0.00883 | 0.00034 / 95.0% / 0.00054 | 0.00838 / 90.8% / 0.00468 |
| slate_blend50 | 0.00118 / 98.3% / 0.00883 | 0.00043 / 90.0% / 0.00097 | 0.00081 / 94.2% / 0.00490 |
| slate_early | 0.44867 / 0.0% / 0.38198 | 0.00284 / 75.0% / 0.00162 | 0.22576 / 37.5% / 0.19180 |
| two_smallest | 0.00000 / 100.0% / 0.00883 | 0.01318 / 25.0% / 0.00530 | 0.00659 / 62.5% / 0.00707 |
| two_largest | 0.44867 / 0.0% / 0.38198 | 0.00284 / 75.0% / 0.00162 | 0.22576 / 37.5% / 0.19180 |
| extremes | 0.10736 / 50.0% / 0.01120 | 0.01716 / 11.7% / 0.01073 | 0.06226 / 30.8% / 0.01097 |
| middle | 0.11817 / 50.0% / 0.05901 | 0.00045 / 88.3% / 0.00097 | 0.05931 / 69.2% / 0.02999 |
| reuse_32 | 0.00000 / 100.0% / 0.00883 | 0.00045 / 88.3% / 0.00097 | 0.00023 / 94.2% / 0.00490 |
| uniform_pair | 0.14770 / 50.0% / 0.03277 | 0.00724 / 50.0% / 0.00300 | 0.07747 / 50.0% / 0.01789 |

### Width 320, matched works (40 groups)

| Rule | 60k | 180k | Pooled |
|---|---:|---:|---:|
| slate_qwen | 0.35092 / 0.0% / 0.25602 | 0.00440 / 60.0% / 0.00320 | 0.17766 / 30.0% / 0.12961 |
| slate_rp_local | 0.00354 / 95.0% / 0.01356 | 0.00953 / 40.0% / 0.00313 | 0.00653 / 67.5% / 0.00835 |
| slate_reversal_split | 0.03231 / 75.0% / 0.01356 | 0.00000 / 100.0% / 0.00116 | 0.01616 / 87.5% / 0.00736 |
| slate_blend50 | 0.00354 / 95.0% / 0.01356 | 0.00000 / 100.0% / 0.00116 | 0.00177 / 97.5% / 0.00736 |
| slate_early | 0.36419 / 0.0% / 0.28758 | 0.00440 / 60.0% / 0.00320 | 0.18430 / 30.0% / 0.14539 |
| two_smallest | 0.00000 / 100.0% / 0.01356 | 0.00953 / 40.0% / 0.00313 | 0.00476 / 70.0% / 0.00835 |
| two_largest | 0.36419 / 0.0% / 0.28758 | 0.00440 / 60.0% / 0.00320 | 0.18430 / 30.0% / 0.14539 |
| extremes | 0.13618 / 40.0% / 0.01521 | 0.02403 / 0.0% / 0.01605 | 0.08010 / 20.0% / 0.01563 |
| middle | 0.05872 / 60.0% / 0.03601 | 0.00000 / 100.0% / 0.00116 | 0.02936 / 80.0% / 0.01859 |
| reuse_32 | 0.00000 / 100.0% / 0.01356 | 0.00000 / 100.0% / 0.00116 | 0.00000 / 100.0% / 0.00736 |
| uniform_pair | 0.12351 / 50.0% / 0.03984 | 0.00813 / 50.0% / 0.00333 | 0.06582 / 50.0% / 0.02159 |

### Width 512, matched works (40 groups)

| Rule | 60k | 180k | Pooled |
|---|---:|---:|---:|
| slate_qwen | 0.54637 / 0.0% / 0.37869 | 0.00714 / 55.0% / 0.00282 | 0.27676 / 27.5% / 0.19076 |
| slate_rp_local | 0.00000 / 100.0% / 0.00000 | 0.00501 / 45.0% / 0.00259 | 0.00251 / 72.5% / 0.00130 |
| slate_reversal_split | 0.07299 / 65.0% / 0.02033 | 0.00000 / 100.0% / 0.00103 | 0.03649 / 82.5% / 0.01068 |
| slate_blend50 | 0.00760 / 95.0% / 0.00000 | 0.00000 / 100.0% / 0.00103 | 0.00380 / 97.5% / 0.00051 |
| slate_early | 0.54637 / 0.0% / 0.37869 | 0.00714 / 55.0% / 0.00282 | 0.27676 / 27.5% / 0.19076 |
| two_smallest | 0.00000 / 100.0% / 0.00000 | 0.00501 / 45.0% / 0.00259 | 0.00251 / 72.5% / 0.00130 |
| two_largest | 0.54637 / 0.0% / 0.37869 | 0.00714 / 55.0% / 0.00282 | 0.27676 / 27.5% / 0.19076 |
| extremes | 0.13244 / 40.0% / 0.00000 | 0.03370 / 0.0% / 0.02119 | 0.08307 / 20.0% / 0.01060 |
| middle | 0.07950 / 60.0% / 0.04974 | 0.00000 / 100.0% / 0.00103 | 0.03975 / 80.0% / 0.02539 |
| reuse_32 | 0.00000 / 100.0% / 0.00000 | 0.00000 / 100.0% / 0.00103 | 0.00000 / 100.0% / 0.00051 |
| uniform_pair | 0.16156 / 50.0% / 0.03247 | 0.00949 / 50.0% / 0.00340 | 0.08553 / 50.0% / 0.01794 |

# Phase 1 paired seed summary

Pairs: 10 run, 6 with both conditions converged. Non-converged: [(100, 'supervised'), (101, 'supervised'), (102, 'supervised'), (106, 'supervised')].

## Per-seed

| seed | sup step | KD step | sup val acc | KD val acc | sup time (s) | KD time (s) | sup FLOPs | KD FLOPs | step rel. improv. |
|---|---|---|---|---|---|---|---|---|---|
| 100 | NOT CONVERGED | 26600 | 0.0164 | 1.0000 | NOT CONVERGED | 60.9 | NOT CONVERGED | 9.528e+13 | NOT CONVERGED |
| 101 | NOT CONVERGED | 21600 | 0.0078 | 1.0000 | NOT CONVERGED | 49.0 | NOT CONVERGED | 7.737e+13 | NOT CONVERGED |
| 102 | NOT CONVERGED | 20100 | 0.0439 | 1.0000 | NOT CONVERGED | 45.9 | NOT CONVERGED | 7.200e+13 | NOT CONVERGED |
| 103 | 8250 | 17500 | 1.0000 | 1.0000 | 17.7 | 39.7 | 2.955e+13 | 6.269e+13 | -112.1% |
| 104 | 15800 | 9700 | 1.0000 | 1.0000 | 33.6 | 22.1 | 5.660e+13 | 3.475e+13 | 38.6% |
| 105 | 28500 | 14700 | 1.0000 | 1.0000 | 61.5 | 33.4 | 1.021e+14 | 5.266e+13 | 48.4% |
| 106 | NOT CONVERGED | 9100 | 0.0415 | 1.0000 | NOT CONVERGED | 20.8 | NOT CONVERGED | 3.260e+13 | NOT CONVERGED |
| 107 | 14200 | 16400 | 0.9992 | 1.0000 | 31.1 | 36.9 | 5.087e+13 | 5.875e+13 | -15.5% |
| 108 | 11500 | 8500 | 1.0000 | 1.0000 | 24.7 | 19.5 | 4.119e+13 | 3.045e+13 | 26.1% |
| 109 | 21700 | 12100 | 1.0000 | 1.0000 | 46.7 | 27.4 | 7.773e+13 | 4.334e+13 | 44.2% |

## Aggregate (converged pairs only)

| metric | condition | mean | median | std | 95% t-CI of mean |
|---|---|---|---|---|---|
| steps to sustained 95% val | supervised | 16658.3 | 15000.0 | 7344.8 | [8950.4, 24366.3] |
| steps to sustained 95% val | kd | 13150.0 | 13400.0 | 3647.3 | [9322.4, 16977.6] |
| train time to conv (s) | supervised | 35.9 | 32.3 | 15.9 | [19.2, 52.5] |
| train time to conv (s) | kd | 29.8 | 30.4 | 8.1 | [21.3, 38.4] |
| student FLOPs to conv | supervised | 5.967e+13 | 5.373e+13 | 2.631e+13 | [3.206e+13, 8.728e+13] |
| student FLOPs to conv | kd | 4.711e+13 | 4.800e+13 | 1.307e+13 | [3.339e+13, 6.082e+13] |

## Paired comparison (supervised vs KD)

- Steps saved (sup − KD): mean 3508, median 4550, std 8311, 95% t-CI [-5214, 12230]
- Per-pair relative improvement 1 − KD/sup: mean 5.0%, median 32.3%, std 61.9%, 95% t-CI [-60.0%, 69.9%], bootstrap CI [-45.8%, 41.4%]
- Ratio of means (1 − mean KD / mean sup): 21.1%
- KD faster in 4/6 pairs; paired t-test p=0.3485; Wilcoxon signed-rank p=0.3125
- log-ratio (geometric) speedup sup/KD: 1.21x

## Censored analysis (all 10 pairs; non-converged supervised runs set to the 30000-step budget = lower bound)

- Supervised non-converged: 4/10; KD non-converged: 0/10
- Steps saved (lower bound): mean 6365, median 7250, 95% t-CI [375, 12355]
- Relative improvement (lower bound): mean 17.2%, median 30.5%, std 50.8%, 95% t-CI [-19.1%, 53.5%], bootstrap CI [-15.6%, 41.8%]
- Ratio of means: 28.9%; KD faster in 8/10 pairs; sign test p=0.1094; Wilcoxon p=0.0371; paired t p=0.0397
- Marginal student FLOPs saved (lower bound, ratio of means): 28.9% (FLOPs/step identical)

## Compute accounting (FLOPs to sustained 95%)

- Marginal student-training FLOPs saved (1 − KD/sup), per pair: mean 5.0% (95% t-CI [-60.0%, 69.9%]). Student FLOPs/step are identical, so this equals the step saving; FLOPs are analytic matmul counts and exclude KD-loss arithmetic.
- Teacher training (one-time): 4.183e+14 FLOPs, 77.2 s. Teacher logit caching: 4.648e+09 FLOPs.
- Fully accounted, teacher used for a single student (KD + cache + teacher training): mean 4.654e+14 vs supervised 5.967e+13 → KD is 7.8x MORE expensive (relative change -818%).
- Break-even: teacher training amortizes only over ≥ 33 students at the mean per-student saving.
- Wall-clock to convergence: KD saves 16.8% on average (KD loss adds per-step overhead).

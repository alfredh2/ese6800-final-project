# KD pipeline equivalence audit (Phase 3A, Step 1)

Question: the original cached-logit KD pipeline (teacher forward over the 3,830 training rows) and the full-grid target pipeline (teacher forward over all 12,769 inputs in 16,384-row chunks, then the training rows) gave convergence steps differing by up to 2,400 under nominally identical settings. Is that a bug, numerical instability, or legitimate sensitivity of grokking dynamics? Detailed checks below are for pair A:104; the reproducibility runs cover four pairs.

## 1. Teacher logits, elementwise (training rows, float32)

| comparison | max abs diff | rms diff | max relative diff | fraction bitwise equal | argmax equal |
|---|---|---|---|---|---|
| original path vs `full.pt` consumed by the full_grid runs | 2.29e-05 | 2.87e-06 | 3.30e-03 | 0.206 | True |
| original path vs grid path recomputed now | 2.29e-05 | 2.87e-06 | 3.30e-03 | 0.206 | True |
| `full.pt` vs grid path recomputed now | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000 | True |
| original path vs the SAME rows evaluated in batches of 500 (same code path) | 3.81e-05 | 4.46e-06 | 5.98e-03 | 0.136 | True |
| eval mode vs train mode | 0.00e+00 | 0.00e+00 | 0.00e+00 | 1.000 | True |

Largest logit magnitude 59.1; float32 epsilon 1.2e-07 (a relative 1e-7 error on a logit of 59 is 7e-6). TF32 for matmuls is off. The two pipelines differ at the float32 rounding level, and so do two evaluations of the *same* rows in different batch shapes: CUDA matmul kernels reduce in a batch-shape dependent order. No dropout, normalization or other stochastic layer exists, so eval/train mode is irrelevant (confirmed bitwise).

## 2. Ordering, labels, checkpoint

- training rows sorted ascending, `tokens[idx]` equal to the training tokens, labels equal, grid row = a·113 + b: **True** ({'train_rows_sorted': True, 'tokens_equal': True, 'labels_equal': True, 'grid_row_is_a_times_p_plus_b': True})
- teacher weights loaded by the two pipelines are bitwise equal: **True** (final checkpoint step 30000, float32, eval mode, gradients off, no dropout/norm layers).

## 3. Objective, loss, gradient and one optimizer step (identical initialization)

Both pipelines call the same `kd_loss`: alpha * T^2 * KL(teacher_T || student_T) + (1 - alpha) * CE, float64 losses, batchmean with α = 0.5, T = 2.0 (T² = 4.0). The code path differs only in where the cached teacher-logit tensor comes from, so the objective and effective loss scaling are identical.

| quantity | original | full-grid file | difference |
|---|---|---|---|
| total loss (step 1) | 11.8185168786 | 11.8185168784 | 2.2e-10 |
| gradient (l2 norm 0.1179) | | | max abs 4.7e-09, relative l2 1.4e-07 |
| parameters after one AdamW step | | | max abs 3.9e-07 |

## 4. Divergence of two otherwise identical trainings (parameter max-abs difference)

| step | original vs original repeat | original vs full-grid file | val acc original | val acc full-grid |
|---|---|---|---|---|
| 100 | 0.0e+00 | 7.49e-02 | 0.005 | 0.006 |
| 500 | 0.0e+00 | 5.13e-01 | 0.110 | 0.099 |
| 1000 | 0.0e+00 | 5.71e-01 | 0.159 | 0.179 |
| 2000 | 0.0e+00 | 9.42e-01 | 0.258 | 0.256 |
| 3000 | 0.0e+00 | 1.19e+00 | 0.286 | 0.281 |
| 6000 | 0.0e+00 | 1.62e+00 | 0.328 | 0.364 |

Two runs of the original pipeline are bitwise identical at every step (training is deterministic), while a 1e-7-relative difference in the targets grows by ~6 orders of magnitude within 100 steps (Adam's per-parameter normalization turns tiny gradient differences into O(lr) parameter differences, which the grokking dynamics then amplify).

## 5. Reproducibility runs (steps to sustained 95% validation accuracy, window metric; same init/split/optimizer, T = 2, α = 0.5)

| pair | stored KD run | full_grid pilot run | original pipeline re-run | batch-shape variants (500 / 1000) | + noise at the measured discrepancy (σ = 3e-6), 4 draws | spread (max−min) of all |
|---|---|---|---|---|---|---|
| A:104 | 9700 | 8100 | 9700 | 8100 / 10100 | 8900, 8600, 9100, 7300 | 2800 |
| A:103 | 17500 | 16250 | 17500 | 16700 / 14900 | 16200, 14400, 16200, 14900 | 3100 |
| C:105 | 6400 | 6000 | 6400 | 6100 / 5800 | 5100, 5700, 5500, 5700 | 1300 |
| A:100 | 26600 | 29000 | 26600 | NC / NC | 24400, 25250, NC, 24900 | 4600 (3 NC) |

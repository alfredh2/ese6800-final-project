# Phase 3A pilot results (auto-generated)

Pairs: A/100, A/104, A/103, B/102, C/105 (of 5). alpha = 0.5, T = 2, 30,000 steps, same initialization/split/optimizer as the reused supervised and standard-KD runs. Validation data only. Non-converged runs are charged the 30,000-step cap in truncated statistics and flagged.

## Per-pair outcomes (steps to sustained 95% validation accuracy; NC = not converged in 30,000 steps; final validation accuracy)

| pair | supervised | kd_existing | full_grid | key_only | key_removed | rand_removed | rand_only | scaled_to_key_removed | onehot_matched_full | onehot_matched_key_removed | key_only_matched_key_removed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A/100 | NC (0.02) | 26600 (1.00) | 29000 (1.00) | 26700 (1.00) | NC (0.94) | 25100 (1.00) | NC (0.91) | 500 (1.00) | NC (0.03) | NC (0.91) | 500 (1.00) |
| A/104 | 15800 (1.00) | 9700 (1.00) | 8100 (1.00) | 7900 (1.00) | NC (0.93) | 7900 (1.00) | 21300 (0.99) | 453 (1.00) | NC (0.30) | NC (0.76) | 453 (1.00) |
| A/103 | 8250 (1.00) | 17500 (1.00) | 16250 (1.00) | 13900 (1.00) | NC (0.93) | 13500 (1.00) | 24200 (1.00) | 600 (1.00) | NC (0.07) | 13900 (1.00) | 642 (1.00) |
| B/102 | NC (0.05) | NC (0.50) | NC (0.30) | 22500 (1.00) | NC (0.92) | NC (0.59) | NC (0.10) | 500 (1.00) | NC (0.06) | NC (0.21) | 500 (1.00) |
| C/105 | 6800 (1.00) | 6400 (1.00) | 6000 (1.00) | 6000 (1.00) | NC (0.81) | 5600 (1.00) | NC (0.27) | 300 (1.00) | NC (0.28) | NC (0.61) | 300 (1.00) |

## Aggregate over the pilot pairs

| condition | converged / pairs | RMST (mean truncated step) | mean final val acc | paired T_sup − T_v: mean [min, max] | pairs faster than supervised | pairs faster than full_grid | retained fraction R = mean(T_sup − T_v) / mean(T_sup − T_full_grid) |
|---|---|---|---|---|---|---|---|
| supervised | 3/5 | 18170 | 0.613 | 0 [0, 0] | 0/5 | 1/5 | 0.00 |
| kd_existing | 4/5 | 18040 | 0.900 | 130 [-9250, 6100] | 3/5 | 1/5 | 0.43 |
| full_grid | 4/5 | 17870 | 0.860 | 300 [-8000, 7700] | 3/5 | 0/5 | 1.00 |
| key_only | 5/5 | 15400 | 1.000 | 2770 [-5650, 7900] | 4/5 | 4/5 | 9.23 |
| key_removed | 0/5 | 30000 | 0.908 | -11830 [-23200, 0] | 0/5 | 0/5 | -39.43 |
| rand_removed | 4/5 | 16420 | 0.917 | 1750 [-5250, 7900] | 3/5 | 4/5 | 5.83 |
| rand_only | 2/5 | 27100 | 0.654 | -8930 [-23200, 0] | 0/5 | 0/5 | -29.77 |
| scaled_to_key_removed | 5/5 | 471 | 1.000 | 17699 [6500, 29500] | 5/5 | 5/5 | 59.00 |
| onehot_matched_full | 0/5 | 30000 | 0.147 | -11830 [-23200, 0] | 0/5 | 0/5 | -39.43 |
| onehot_matched_key_removed | 1/5 | 26780 | 0.697 | -8610 [-23200, 0] | 0/5 | 1/5 | -28.70 |
| key_only_matched_key_removed | 5/5 | 479 | 1.000 | 17691 [6500, 29500] | 5/5 | 5/5 | 58.97 |

Numerical noise floor: |T(standard KD, existing run) − T(full_grid)| per pair = 2400, 1600, 1250, 0, 400 steps (same targets; differences arise only from floating-point differences in how the targets were computed).
Benefit of standard KD in this pilot B = mean(T_sup − T_full_grid) = 300 steps. Retained-fraction reading rules are in `docs/phase3a/pilot_protocol.md` (descriptive; 5 pairs).

## Post-hoc secondary view: steps to sustained 90% validation accuracy and best validation accuracy (NOT pre-stated; added after seeing that several variants plateau just below 95%)

| pair | supervised | kd_existing | full_grid | key_only | key_removed | rand_removed | rand_only | scaled_to_key_removed | onehot_matched_full | onehot_matched_key_removed | key_only_matched_key_removed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A/100 | NC (0.02) | 26500 (1.00) | 28900 (1.00) | 26500 (1.00) | 2250 (0.95) | 24900 (1.00) | NC (0.91) | 453 (1.00) | NC (0.03) | NC (0.91) | 453 (1.00) |
| A/104 | 15700 (1.00) | 9500 (1.00) | 7900 (1.00) | 7800 (1.00) | 3250 (0.94) | 7800 (1.00) | 18900 (0.99) | 453 (1.00) | NC (0.30) | NC (0.77) | 453 (1.00) |
| A/103 | 8200 (1.00) | 17200 (1.00) | 16000 (1.00) | 13600 (1.00) | 1832 (0.95) | 13100 (1.00) | 22700 (1.00) | 600 (1.00) | NC (0.07) | 13100 (1.00) | 642 (1.00) |
| B/102 | NC (0.05) | NC (0.50) | NC (0.30) | 22300 (1.00) | 8300 (0.94) | NC (0.59) | NC (0.11) | 500 (1.00) | NC (0.07) | NC (0.21) | 500 (1.00) |
| C/105 | 6700 (1.00) | 6200 (1.00) | 5600 (1.00) | 5700 (1.00) | NC (0.83) | 5400 (1.00) | NC (0.27) | 300 (1.00) | NC (0.28) | NC (0.61) | 300 (1.00) |

Values are steps to sustained 90% (best validation accuracy in parentheses).


## Compute and wall-clock (mean over pilot pairs; non-converged runs charged the full 30,000 steps)

| condition | student FLOPs to convergence | target construction FLOPs | teacher training FLOPs | fully accounted FLOPs (single student) | student train time (s) | target build time (s) | teacher train time (s) |
|---|---|---|---|---|---|---|---|
| supervised | 6.509e+13 | 0.00e+00 | 0.00e+00 | 6.509e+13 | 39.3 | 0.000 | 0.0 |
| kd_existing | 6.462e+13 | 4.65e+09 | 4.18e+14 | 4.829e+14 | 41.5 | 0.000 | 77.2 |
| full_grid | 6.401e+13 | 1.55e+10 | 4.18e+14 | 4.823e+14 | 40.8 | 0.022 | 77.2 |
| key_only | 5.516e+13 | 1.55e+10 | 4.18e+14 | 4.735e+14 | 35.0 | 0.022 | 77.2 |
| key_removed | 1.075e+14 | 1.55e+10 | 4.18e+14 | 5.258e+14 | 67.9 | 0.022 | 77.2 |
| rand_removed | 5.882e+13 | 1.55e+10 | 4.18e+14 | 4.771e+14 | 37.3 | 0.022 | 77.2 |
| rand_only | 9.708e+13 | 1.55e+10 | 4.18e+14 | 5.154e+14 | 61.8 | 0.022 | 77.2 |
| scaled_to_key_removed | 1.686e+12 | 1.55e+10 | 4.18e+14 | 4.200e+14 | 1.1 | 0.022 | 77.2 |
| onehot_matched_full | 1.075e+14 | 1.55e+10 | 4.18e+14 | 5.258e+14 | 67.9 | 0.022 | 77.2 |
| onehot_matched_key_removed | 9.593e+13 | 1.55e+10 | 4.18e+14 | 5.142e+14 | 62.6 | 0.020 | 77.2 |
| key_only_matched_key_removed | 1.716e+12 | 1.55e+10 | 4.18e+14 | 4.200e+14 | 1.1 | 0.020 | 77.2 |

The marginal student cost per step is identical across conditions (analytic matmul FLOPs); target construction is a one-off (teacher forward over the 12,769-input grid plus the projection), negligible next to teacher training, which is the dominant fully accounted cost for any single student (Phase 1).

## Teacher-amortization break-even vs supervised students (analytic FLOPs; supervised charged to convergence or the 30,000-step cap, so this is a conservative lower bound on its cost)

| condition | saving per student (FLOPs) | students needed to repay the 30k-step teacher | students needed if the teacher is stopped at its own convergence |
|---|---|---|---|
| kd_existing | 4.61e+11 | 908 | 200 |
| full_grid | 1.06e+12 | 395 | 88 |
| key_only | 9.91e+12 | 43 | 10 |
| key_removed | -4.24e+13 | never (no saving) | never (no saving) |
| rand_removed | 6.25e+12 | 67 | 15 |
| rand_only | -3.20e+13 | never (no saving) | never (no saving) |
| scaled_to_key_removed | 6.34e+13 | 7 | 2 |
| onehot_matched_full | -4.24e+13 | never (no saving) | never (no saving) |
| onehot_matched_key_removed | -3.09e+13 | never (no saving) | never (no saving) |
| key_only_matched_key_removed | 6.34e+13 | 7 | 2 |

## Teacher-frequency adoption at the final checkpoint (own key set from the student's final model; candidate sets for non-converged models)

| pair | supervised | kd_existing | full_grid | key_only | key_removed | rand_removed | rand_only | scaled_to_key_removed | onehot_matched_full | onehot_matched_key_removed | key_only_matched_key_removed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A/100 (teacher [5, 8, 44, 50]) | 1/4 (n=27, cand.) | 3/4 (n=8) | 3/4 (n=9) | 2/4 (n=8) | 4/4 (n=8, cand.) | 2/4 (n=9) | 1/4 (n=26, cand.) | 4/4 (n=8) | 1/4 (n=33, cand.) | 0/4 (n=22, cand.) | 4/4 (n=6) |
| A/104 (teacher [5, 8, 44, 50]) | 0/4 (n=3) | 3/4 (n=6) | 3/4 (n=6) | 2/4 (n=5) | 4/4 (n=8, cand.) | 3/4 (n=6) | 3/4 (n=27) | 4/4 (n=8) | 3/4 (n=31, cand.) | 2/4 (n=24, cand.) | 4/4 (n=7) |
| A/103 (teacher [5, 8, 44, 50]) | 0/4 (n=4) | 2/4 (n=5) | 2/4 (n=5) | 2/4 (n=5) | 3/4 (n=7, cand.) | 2/4 (n=5) | 1/4 (n=22) | 4/4 (n=8) | 2/4 (n=18, cand.) | 1/4 (n=23) | 4/4 (n=5) |
| B/102 (teacher [11, 16, 26]) | 2/3 (n=24, cand.) | 3/3 (n=18, cand.) | 3/3 (n=20, cand.) | 3/3 (n=5) | 3/3 (n=5, cand.) | 3/3 (n=18, cand.) | 3/3 (n=30, cand.) | 3/3 (n=5) | 3/3 (n=31, cand.) | 1/3 (n=31, cand.) | 3/3 (n=4) |
| C/105 (teacher [5, 10, 14, 53]) | 1/4 (n=3) | 4/4 (n=4) | 4/4 (n=5) | 4/4 (n=4) | 3/4 (n=7, cand.) | 4/4 (n=5) | 3/4 (n=29, cand.) | 4/4 (n=5) | 4/4 (n=24, cand.) | 3/4 (n=20, cand.) | 4/4 (n=5) |

| condition | mean recall of teacher set | mean excess recall (vs random set of the student's size) | mean effective # embedding frequencies | mean ‖W_E‖² | mean key-set size (converged students) |
|---|---|---|---|---|---|
| supervised | 0.23 | 0.02 | 21.6 | 249 | 3.3 |
| kd_existing | 0.80 | 0.65 | 14.2 | 607 | 5.8 |
| full_grid | 0.80 | 0.64 | 17.3 | 769 | 6.2 |
| key_only | 0.70 | 0.60 | 8.4 | 570 | 5.4 |
| key_removed | 0.90 | 0.78 | 14.2 | 1110 | - |
| rand_removed | 0.75 | 0.60 | 14.6 | 658 | 6.2 |
| rand_only | 0.60 | 0.12 | 41.8 | 1092 | 24.5 |
| scaled_to_key_removed | 1.00 | 0.88 | 8.1 | 1279 | 6.8 |
| onehot_matched_full | 0.70 | 0.21 | 48.6 | 1334 | - |
| onehot_matched_key_removed | 0.37 | -0.06 | 40.7 | 1170 | 23.0 |
| key_only_matched_key_removed | 1.00 | 0.90 | 7.6 | 1011 | 5.4 |

# Phase 3A target diagnostics (frozen teacher-logit variants; training rows unless stated)

T = 2 for entropies/probabilities marked T2. `KL(full‖v)` is at T = 2. Validation rows are shown only to judge whether a variant is a functioning predictor; they are never used for training.

## Teacher A: key set [5, 8, 44, 50], random control set (pair A/100) [4, 38, 41, 42]

| variant | rows | argmax acc | p(correct) T1 | p(correct) T2 | entropy T1 | entropy T2 | mean margin | logit row-std | KL(full‖v) T2 | scale c |
|---|---|---|---|---|---|---|---|---|---|---|
| full | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.009 | 17.59 | 21.39 | 0.000 |  |
| full | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.010 | 17.13 | 21.25 | 0.000 |  |
| key_only | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.008 | 18.25 | 21.24 | 0.000 |  |
| key_only | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.008 | 18.22 | 21.23 | 0.000 |  |
| key_removed | train | 0.019 | 0.013 | 0.011 | 3.371 | 4.237 | -4.35 | 2.08 | 5.090 |  |
| key_removed | val | 0.026 | 0.012 | 0.010 | 3.335 | 4.215 | -4.93 | 2.14 | 5.350 |  |
| rand_removed | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.009 | 17.59 | 21.39 | 0.000 |  |
| rand_removed | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.011 | 17.13 | 21.25 | 0.000 |  |
| rand_only | train | 0.009 | 0.009 | 0.009 | 4.653 | 4.708 | -0.89 | 0.40 | 4.740 |  |
| rand_only | val | 0.008 | 0.009 | 0.009 | 4.653 | 4.708 | -0.87 | 0.40 | 4.727 |  |
| scaled_to_key_removed | train | 1.000 | 0.273 | 0.075 | 3.239 | 4.237 | 1.78 | 2.16 | 2.580 | 0.10092578342237904 |
| scaled_to_key_removed | val | 1.000 | 0.266 | 0.074 | 3.262 | 4.243 | 1.73 | 2.14 | 2.598 |  |
| scaled_to_key_only | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.008 | 17.75 | 21.57 | 0.000 | 1.0086540927259608 |
| scaled_to_key_only | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.010 | 17.28 | 21.43 | 0.000 |  |
| onehot_matched_full | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.009 | 24.09 | 2.27 | 0.002 | 24.090834435297758 |
| onehot_matched_full | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.009 | 24.09 | 2.27 | 0.003 |  |

## Teacher B: key set [11, 16, 26], random control set (pair B/102) [17, 37, 56]

| variant | rows | argmax acc | p(correct) T1 | p(correct) T2 | entropy T1 | entropy T2 | mean margin | logit row-std | KL(full‖v) T2 | scale c |
|---|---|---|---|---|---|---|---|---|---|---|
| full | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.007 | 17.42 | 36.27 | 0.000 |  |
| full | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.008 | 17.08 | 36.29 | 0.000 |  |
| key_only | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.006 | 17.92 | 36.13 | 0.000 |  |
| key_only | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.007 | 17.89 | 36.17 | 0.000 |  |
| key_removed | train | 0.034 | 0.025 | 0.016 | 2.849 | 3.880 | -6.49 | 3.07 | 5.754 |  |
| key_removed | val | 0.028 | 0.023 | 0.016 | 2.827 | 3.878 | -6.62 | 3.06 | 5.798 |  |
| rand_removed | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.007 | 17.42 | 36.27 | 0.000 |  |
| rand_removed | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.008 | 17.08 | 36.29 | 0.000 |  |
| rand_only | train | 0.019 | 0.009 | 0.009 | 3.122 | 4.252 | -4.54 | 1.74 | 5.159 |  |
| rand_only | val | 0.017 | 0.010 | 0.009 | 3.123 | 4.252 | -4.47 | 1.74 | 5.121 |  |
| scaled_to_key_removed | train | 1.000 | 0.290 | 0.096 | 2.823 | 3.880 | 1.50 | 3.12 | 2.337 | 0.08608739815669368 |
| scaled_to_key_removed | val | 1.000 | 0.286 | 0.095 | 2.830 | 3.881 | 1.47 | 3.12 | 2.344 |  |
| scaled_to_key_only | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.006 | 17.61 | 36.66 | 0.000 | 1.010848380077451 |
| scaled_to_key_only | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.007 | 17.27 | 36.69 | 0.000 |  |
| onehot_matched_full | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.007 | 24.52 | 2.31 | 0.002 | 24.517609720866805 |
| onehot_matched_full | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.007 | 24.52 | 2.31 | 0.002 |  |

## Teacher C: key set [5, 10, 14, 53], random control set (pair C/105) [6, 19, 40, 48]

| variant | rows | argmax acc | p(correct) T1 | p(correct) T2 | entropy T1 | entropy T2 | mean margin | logit row-std | KL(full‖v) T2 | scale c |
|---|---|---|---|---|---|---|---|---|---|---|
| full | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.007 | 17.42 | 23.74 | 0.000 |  |
| full | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.009 | 16.91 | 23.67 | 0.000 |  |
| key_only | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.008 | 17.17 | 23.52 | 0.000 |  |
| key_only | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.008 | 17.14 | 23.56 | 0.001 |  |
| key_removed | train | 0.010 | 0.007 | 0.008 | 2.509 | 3.698 | -7.07 | 3.47 | 5.783 |  |
| key_removed | val | 0.006 | 0.006 | 0.007 | 2.503 | 3.694 | -7.42 | 3.50 | 5.945 |  |
| rand_removed | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.007 | 17.41 | 23.74 | 0.000 |  |
| rand_removed | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.009 | 16.90 | 23.67 | 0.000 |  |
| rand_only | train | 0.008 | 0.008 | 0.008 | 3.420 | 4.151 | -4.59 | 2.24 | 5.404 |  |
| rand_only | val | 0.010 | 0.009 | 0.009 | 3.420 | 4.151 | -4.49 | 2.24 | 5.356 |  |
| scaled_to_key_removed | train | 1.000 | 0.566 | 0.165 | 2.006 | 3.698 | 2.48 | 3.37 | 1.803 | 0.142178670904607 |
| scaled_to_key_removed | val | 1.000 | 0.555 | 0.162 | 2.042 | 3.708 | 2.40 | 3.36 | 1.822 |  |
| scaled_to_key_only | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.008 | 17.15 | 23.37 | 0.000 | 0.9843849687818893 |
| scaled_to_key_only | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.010 | 16.64 | 23.30 | 0.000 |  |
| onehot_matched_full | train | 1.000 | 1.000 | 0.999 | 0.000 | 0.007 | 24.54 | 2.31 | 0.002 | 24.536385570908017 |
| onehot_matched_full | val | 1.000 | 1.000 | 0.999 | 0.000 | 0.007 | 24.54 | 2.31 | 0.003 |  |


# Verification on the real teacher logits (full 113×113 grid)

| teacher | key set | max |key_only + key_removed − B − L| | max |proj_key(key_only) − proj_key(L)| | max |proj_key(key_removed)| | max |proj_other(key_removed) − proj_other(L)| | max column-mean change (all filtered) | grad check (max abs err vs analytic) |
|---|---|---|---|---|---|---|---|
| A | [5, 8, 44, 50] | 7.1e-15 | 5.0e-14 | 3.2e-14 | 2.6e-15 | 8.9e-16 | 8.7e-19 |
| B | [11, 16, 26] | 1.4e-14 | 6.4e-14 | 2.9e-14 | 2.9e-15 | 1.4e-15 | 8.7e-19 |
| C | [5, 10, 14, 53] | 1.4e-14 | 5.7e-14 | 3.0e-14 | 3.0e-15 | 1.0e-15 | 8.7e-19 |

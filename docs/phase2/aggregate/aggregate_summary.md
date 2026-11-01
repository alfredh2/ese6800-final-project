# Phase 2 aggregate analysis (30 paired students; protocol 1f88e514aece, pilot-informed thresholds, frozen)

Pairs are grouped by teacher/split configuration (A, B, C: 10 pairs each). **Own** = the student's own candidate key frequencies (from its final checkpoint); **teacher-ref** = the configuration teacher's key frequencies. Differences are KD − supervised unless marked (sup − KD for milestone steps, positive = KD earlier). CIs: *pair* = pair-level bootstrap, *hier* = two-stage bootstrap (resample configs then pairs; only 3 configs, so coarse). Descriptive; no population-level significance claims.

## Master table: all 30 pairs

| cfg | seed | sup gen | KD gen | sup status (n) | KD status (n) | sup recall / KD recall | sup eff-n / KD eff-n | sup W_E²/ KD W_E² | sup dominate / KD dominate | sup detect / KD detect | sup own-key energy / KD | teacher-set emb. drop (specific) sup / KD |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 100 | - | 26750 | candidate (27) | established (8) | 0.25 / 0.75 | 48.4 / 9.7 | 408 / 417 | - / 27000 | - / 22250 | 0.05 / 0.98 | -0.00 / 0.82 |
| A | 101 | - | 21750 | candidate (26) | established (5) | 0.50 / 1.00 | 49.2 / 6.9 | 413 / 730 | - / 22250 | - / 12000 | 0.04 / 0.99 | 0.00 / 0.99 |
| A | 102 | - | 20250 | candidate (30) | established (6) | 0.50 / 0.75 | 44.5 / 9.5 | 389 / 560 | - / 20750 | - / 6000 | 0.26 / 0.99 | 0.02 / 0.80 |
| A | 103 | 8250 | 17500 | established (4) | established (5) | 0.00 / 0.50 | 5.0 / 9.9 | 153 / 585 | 8500 / 18500 | 6225 / 6500 | 0.99 / 0.98 | -0.20 / 0.68 |
| A | 104 | 16000 | 9750 | established (3) | established (6) | 0.00 / 0.75 | 3.4 / 8.7 | 141 / 475 | 16500 / 10000 | 3500 / 3500 | 0.99 / 0.99 | -0.19 / 0.86 |
| A | 105 | 28500 | 14750 | established (6) | established (4) | 0.00 / 1.00 | 6.7 / 6.0 | 167 / 516 | 29000 / 14750 | 19750 / 4000 | 0.98 / 0.99 | -0.17 / 0.98 |
| A | 106 | - | 9250 | candidate (30) | established (6) | 1.00 / 0.75 | 48.1 / 9.0 | 408 / 506 | - / 9500 | - / 5750 | 0.06 / 0.99 | 0.00 / 0.88 |
| A | 107 | 14250 | 16500 | established (5) | established (6) | 0.25 / 0.75 | 7.3 / 7.6 | 164 / 623 | 15750 / 16750 | 9250 / 6250 | 0.97 / 0.97 | 0.32 / 0.95 |
| A | 108 | 11500 | 8500 | established (5) | established (4) | 0.00 / 1.00 | 7.4 / 6.1 | 172 / 581 | 12750 / 9000 | 5500 / 6000 | 0.94 / 0.99 | -0.14 / 0.97 |
| A | 109 | 21750 | 12250 | established (4) | established (8) | 0.00 / 0.50 | 5.1 / 10.0 | 160 / 740 | 22000 / 13250 | 7750 / 6500 | 0.99 / 0.98 | -0.12 / 0.74 |
| B | 100 | 22000 | 12000 | established (4) | established (4) | 0.00 / 1.00 | 4.9 / 5.4 | 155 / 567 | 22500 / 12250 | 17250 / 8500 | 0.99 / 0.99 | -0.07 / 0.98 |
| B | 101 | 24750 | 23000 | established (3) | established (8) | 0.00 / 0.67 | 4.0 / 11.5 | 150 / 760 | 25191 / 25000 | 7750 / 15750 | 0.99 / 0.97 | -0.10 / 0.39 |
| B | 102 | - | - | candidate (24) | candidate (18) | 0.67 / 1.00 | 47.6 / 37.2 | 406 / 1282 | - / - | - / - | 0.07 / 0.65 | 0.00 / 0.42 |
| B | 103 | - | 17500 | candidate (15) | established (6) | 0.33 / 0.33 | 33.8 / 11.2 | 363 / 583 | - / 18500 | - / 5500 | 0.39 / 0.98 | -0.02 / 0.23 |
| B | 104 | 17500 | 13750 | established (3) | established (6) | 0.00 / 1.00 | 3.4 / 9.2 | 147 / 579 | 17500 / 14750 | 1750 / 11500 | 0.99 / 0.98 | -0.11 / 0.64 |
| B | 105 | - | 11250 | candidate (9) | established (3) | 0.33 / 1.00 | 22.1 / 4.9 | 294 / 513 | - / 11500 | 14750 / 7500 | 0.82 / 0.99 | -0.08 / 0.98 |
| B | 106 | 6500 | 20250 | established (4) | established (4) | 0.00 / 1.00 | 4.8 / 5.9 | 147 / 544 | 6500 / 20500 | 4250 / 11500 | 0.99 / 0.99 | -0.09 / 0.98 |
| B | 107 | 21000 | 24750 | established (3) | established (5) | 0.00 / 0.67 | 3.4 / 8.0 | 144 / 499 | 21750 / 25750 | 6000 / 20250 | 0.99 / 0.98 | -0.13 / 0.90 |
| B | 108 | 24000 | 10750 | established (4) | established (5) | 0.33 / 1.00 | 4.0 / 9.4 | 144 / 682 | 24500 / 11500 | 2750 / 250 | 0.99 / 0.98 | 0.48 / 0.81 |
| B | 109 | 23000 | 16500 | established (3) | established (8) | 0.00 / 0.67 | 3.5 / 12.4 | 142 / 629 | 23750 / 19000 | 19000 / 10250 | 0.99 / 0.98 | -0.15 / 0.46 |
| C | 100 | 4000 | 7000 | established (3) | established (5) | 0.25 / 1.00 | 3.4 / 6.3 | 144 / 339 | 3250 / 7000 | 189 / 225 | 0.99 / 0.99 | 0.64 / 0.99 |
| C | 101 | 4250 | 14250 | established (2) | established (5) | 0.25 / 0.75 | 2.5 / 10.4 | 150 / 571 | 3500 / 14914 | 500 / 911 | 0.99 / 0.98 | 0.76 / 0.96 |
| C | 102 | 29000 | 13500 | established (6) | established (4) | 0.25 / 1.00 | 8.7 / 5.7 | 185 / 298 | - / 13750 | 23250 / 9000 | 0.97 / 0.98 | 0.05 / 0.98 |
| C | 103 | 5500 | 13000 | established (3) | established (5) | 0.25 / 1.00 | 3.3 / 6.5 | 147 / 372 | 5227 / 12000 | 500 / 2182 | 0.99 / 0.99 | 0.62 / 0.99 |
| C | 104 | 17750 | 10750 | established (4) | established (5) | 0.25 / 1.00 | 5.1 / 6.6 | 154 / 358 | 18000 / 10500 | 14000 / 4750 | 0.99 / 0.99 | 0.47 / 0.99 |
| C | 105 | 7000 | 6500 | established (3) | established (4) | 0.25 / 1.00 | 3.4 / 5.7 | 140 / 276 | 7000 / 6500 | 2250 / 1250 | 0.99 / 0.99 | 0.60 / 0.99 |
| C | 106 | 8750 | 10250 | established (3) | established (5) | 0.00 / 1.00 | 3.4 / 6.5 | 141 / 354 | 9000 / 13750 | 5227 / 8000 | 0.99 / 0.99 | -0.21 / 0.98 |
| C | 107 | 8250 | 8000 | established (3) | established (4) | 0.25 / 1.00 | 3.3 / 6.0 | 145 / 413 | 8750 / 8250 | 4750 / 5500 | 0.99 / 0.99 | 0.59 / 0.99 |
| C | 108 | 22000 | 10250 | established (4) | established (4) | 0.25 / 1.00 | 4.5 / 5.6 | 155 / 268 | 22250 / 11000 | 12500 / 6750 | 0.99 / 0.99 | -0.16 / 0.98 |
| C | 109 | 10500 | 10250 | established (4) | established (7) | 0.25 / 0.75 | 4.4 / 12.0 | 154 / 689 | 10750 / 12000 | 4750 / 2000 | 0.99 / 0.97 | 0.57 / 0.73 |

`-` = never reached / undefined (no fabricated values). Full table with all columns: `master_table.csv`.

# RQ1: does KD promote teacher-frequency inheritance?

Overlap with the configuration teacher's key set. recall = |S∩T|/|T|; excess recall = recall − |S|/56 (expectation under a random set of the student's size); cross-teacher null = the same student's recall against the other two configurations' teacher sets (a null that accounts for set sizes and for selecting S from the evaluated model). Per-run hypergeometric p-values are not used.

## Level by condition (mean over 10 students per configuration)

| metric | cond | A | B | C |
|---|---|---|---|---|
| key-set size | supervised | 14.000 | 7.200 | 3.500 |
| key-set size | kd | 5.800 | 6.700 | 4.800 |
| recall of teacher set | supervised | 0.250 | 0.167 | 0.225 |
| recall of teacher set | kd | 0.775 | 0.833 | 0.950 |
| precision | supervised | 0.051 | 0.051 | 0.275 |
| precision | kd | 0.583 | 0.483 | 0.823 |
| excess recall (vs random of same size) | supervised | -0.000 | 0.038 | 0.163 |
| excess recall (vs random of same size) | kd | 0.671 | 0.714 | 0.864 |
| recall vs OTHER teachers (null) | supervised | 0.325 | 0.087 | 0.058 |
| recall vs OTHER teachers (null) | kd | 0.188 | 0.100 | 0.125 |
| recall − cross-teacher null | supervised | -0.075 | 0.079 | 0.167 |
| recall − cross-teacher null | kd | 0.588 | 0.733 | 0.825 |

## Paired differences KD − supervised (all 30 pairs)


**recall of teacher set**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | 0.525 | 0.500 | 0.362 | 1.45 | pair [0.300, 0.725] |
| B | 10 | 0.667 | 0.667 | 0.314 | 2.12 | pair [0.467, 0.833] |
| C | 10 | 0.725 | 0.750 | 0.142 | 5.11 | pair [0.650, 0.800] |
| POOLED | 30 | 0.639 | 0.667 | 0.291 | 2.19 | pair [0.531, 0.736]; hier [0.489, 0.756] |

**excess recall (vs random of same size)**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | 0.671 | 0.688 | 0.278 | 2.41 | pair [0.505, 0.830] |
| B | 10 | 0.676 | 0.640 | 0.266 | 2.54 | pair [0.517, 0.828] |
| C | 10 | 0.702 | 0.732 | 0.153 | 4.58 | pair [0.613, 0.786] |
| POOLED | 30 | 0.683 | 0.714 | 0.231 | 2.95 | pair [0.600, 0.763]; hier [0.596, 0.762] |

**recall minus cross-teacher null**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | 0.662 | 0.688 | 0.298 | 2.23 | pair [0.479, 0.825] |
| B | 10 | 0.654 | 0.667 | 0.353 | 1.85 | pair [0.446, 0.858] |
| C | 10 | 0.658 | 0.625 | 0.184 | 3.58 | pair [0.550, 0.762] |
| POOLED | 30 | 0.658 | 0.646 | 0.277 | 2.38 | pair [0.560, 0.754]; hier [0.557, 0.754] |

**key-set size**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | -8.2 | -1.5 | 12.08 | -0.68 | pair [-15.4, -1.3] |
| B | 10 | -0.5 | 0.5 | 4.882 | -0.10 | pair [-3.5, 2.2] |
| C | 10 | 1.3 | 1.5 | 1.494 | 0.87 | pair [0.4, 2.1] |
| POOLED | 30 | -2.467 | 1 | 8.423 | -0.29 | pair [-5.6, 0.2333]; hier [-8.467, 1.4] |

**effective # embedding frequencies**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | -14.18 | -0.9882 | 21.38 | -0.66 | pair [-26.96, -1.832] |
| B | 10 | -1.637 | 2.788 | 11.09 | -0.15 | pair [-8.479, 4.407] |
| C | 10 | 2.908 | 2.765 | 3.087 | 0.94 | pair [1.126, 4.711] |
| POOLED | 30 | -4.303 | 1.92 | 15.39 | -0.28 | pair [-9.989, 0.6876]; hier [-14.9, 3.039] |

**embedding ‖W_E‖²**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | 316 | 341.5 | 175.1 | 1.81 | pair [209.7, 414.4] |
| B | 10 | 454.8 | 422.1 | 193.1 | 2.35 | pair [348.3, 574] |
| C | 10 | 242.6 | 209.1 | 136.5 | 1.78 | pair [170.6, 330.4] |
| POOLED | 30 | 337.8 | 341.5 | 186.7 | 1.81 | pair [275.4, 404.8]; hier [232.5, 458.1] |

**total sum of squared weights**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | 632 | 1146 | 890.7 | 0.71 | pair [88.37, 1132] |
| B | 10 | 1761 | 1873 | 545.3 | 3.23 | pair [1424, 2057] |
| C | 10 | 995.4 | 824.4 | 404.1 | 2.46 | pair [792.8, 1265] |
| POOLED | 30 | 1129 | 1180 | 786.3 | 1.44 | pair [847.2, 1397]; hier [580.1, 1727] |

**key-(a+b) logit-energy share**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | 0.358 | 0.028 | 0.458 | 0.78 | pair [0.097, 0.637] |
| B | 10 | 0.128 | -0.005 | 0.248 | 0.52 | pair [-0.007, 0.289] |
| C | 10 | -0.004 | -0.007 | 0.009 | -0.46 | pair [-0.009, 0.002] |
| POOLED | 30 | 0.161 | -0.005 | 0.328 | 0.49 | pair [0.054, 0.282]; hier [-0.004, 0.380] |

**specialized-neuron fraction**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | 0.237 | 0.127 | 0.395 | 0.60 | pair [0.013, 0.470] |
| B | 10 | 0.133 | 0.080 | 0.369 | 0.36 | pair [-0.074, 0.357] |
| C | 10 | -0.000 | 0.018 | 0.143 | -0.00 | pair [-0.085, 0.083] |
| POOLED | 30 | 0.123 | 0.033 | 0.327 | 0.38 | pair [0.013, 0.239]; hier [-0.016, 0.287] |

## Paired differences KD − supervised (sensitivity: pairs where both students converged)


**recall of teacher set**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 0.708 | 0.625 | 0.246 | 2.88 | pair [0.542, 0.875] |
| B | 7 | 0.810 | 0.667 | 0.178 | 4.54 | pair [0.714, 0.952] |
| C | 10 | 0.725 | 0.750 | 0.142 | 5.11 | pair [0.650, 0.800] |
| POOLED | 23 | 0.746 | 0.750 | 0.180 | 4.14 | pair [0.678, 0.819]; hier [0.659, 0.838] |

**excess recall (vs random of same size)**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 0.690 | 0.589 | 0.276 | 2.50 | pair [0.500, 0.884] |
| B | 7 | 0.769 | 0.649 | 0.202 | 3.80 | pair [0.645, 0.917] |
| C | 10 | 0.702 | 0.732 | 0.153 | 4.58 | pair [0.613, 0.786] |
| POOLED | 23 | 0.719 | 0.714 | 0.198 | 3.63 | pair [0.643, 0.798]; hier [0.631, 0.812] |

**recall minus cross-teacher null**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 0.701 | 0.625 | 0.264 | 2.66 | pair [0.514, 0.896] |
| B | 7 | 0.756 | 0.667 | 0.289 | 2.61 | pair [0.571, 0.952] |
| C | 10 | 0.658 | 0.625 | 0.184 | 3.58 | pair [0.550, 0.762] |
| POOLED | 23 | 0.699 | 0.625 | 0.233 | 3.00 | pair [0.609, 0.792]; hier [0.604, 0.817] |

**key-set size**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 1 | 1 | 2.28 | 0.44 | pair [-0.6667, 2.667] |
| B | 7 | 2.286 | 2 | 2.138 | 1.07 | pair [0.8571, 3.714] |
| C | 10 | 1.3 | 1.5 | 1.494 | 0.87 | pair [0.4, 2.1] |
| POOLED | 23 | 1.522 | 1 | 1.904 | 0.80 | pair [0.7826, 2.261]; hier [0.5909, 2.542] |

**effective # embedding frequencies**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 2.226 | 2.577 | 3.102 | 0.72 | pair [0.04088, 4.252] |
| B | 7 | 4.822 | 5.399 | 3.134 | 1.54 | pair [2.622, 6.876] |
| C | 10 | 2.908 | 2.765 | 3.087 | 0.94 | pair [1.126, 4.711] |
| POOLED | 23 | 3.313 | 3.051 | 3.144 | 1.05 | pair [2.072, 4.571]; hier [1.704, 5.058] |

**embedding ‖W_E‖²**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 427.3 | 420.8 | 88.92 | 4.81 | pair [367.9, 495] |
| B | 7 | 461.8 | 432.3 | 88.88 | 5.20 | pair [403.7, 525.6] |
| C | 10 | 242.6 | 209.1 | 136.5 | 1.78 | pair [170.6, 330.4] |
| POOLED | 23 | 357.5 | 396.8 | 149.5 | 2.39 | pair [297.7, 416.7]; hier [246.4, 474.8] |

**total sum of squared weights**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 1301 | 1219 | 185.7 | 7.00 | pair [1173, 1431] |
| B | 7 | 1863 | 1891 | 276.3 | 6.74 | pair [1650, 2026] |
| C | 10 | 995.4 | 824.4 | 404.1 | 2.46 | pair [792.8, 1265] |
| POOLED | 23 | 1339 | 1233 | 486.6 | 2.75 | pair [1150, 1534]; hier [981.4, 1841] |

**key-(a+b) logit-energy share**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 0.006 | 0.001 | 0.021 | 0.30 | pair [-0.006, 0.024] |
| B | 7 | -0.009 | -0.009 | 0.008 | -1.14 | pair [-0.014, -0.003] |
| C | 10 | -0.004 | -0.007 | 0.009 | -0.46 | pair [-0.009, 0.002] |
| POOLED | 23 | -0.003 | -0.007 | 0.014 | -0.21 | pair [-0.008, 0.003]; hier [-0.010, 0.008] |

**specialized-neuron fraction**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | -0.053 | -0.096 | 0.156 | -0.34 | pair [-0.160, 0.067] |
| B | 7 | -0.019 | -0.020 | 0.224 | -0.08 | pair [-0.175, 0.119] |
| C | 10 | -0.000 | 0.018 | 0.143 | -0.00 | pair [-0.085, 0.083] |
| POOLED | 23 | -0.020 | -0.020 | 0.168 | -0.12 | pair [-0.087, 0.046]; hier [-0.098, 0.047] |

## Causal importance of the teacher's frequencies (embedding-space removal; generalized models only)

specific drop = val acc after removing equal-size random non-key frequencies − val acc after removing the set (higher = more specific dependence). Energy-matching ratios are weak (see below).

| group | cond | n generalized | teacher-set specific drop mean | median | own-set specific drop mean | median | teacher-set keep-only acc median |
|---|---|---|---|---|---|---|---|
| A | supervised | 6 | -0.082 | -0.152 | 0.987 | 0.985 | 0.009 |
| A | kd | 10 | 0.868 | 0.871 | 0.979 | 0.982 | 0.732 |
| B | supervised | 7 | -0.024 | -0.098 | 0.988 | 0.987 | 0.011 |
| B | kd | 9 | 0.708 | 0.813 | 0.979 | 0.980 | 0.346 |
| C | supervised | 10 | 0.392 | 0.578 | 0.991 | 0.992 | 0.040 |
| C | kd | 10 | 0.958 | 0.985 | 0.988 | 0.988 | 1.000 |
| ALL | supervised | 23 | 0.142 | -0.090 | 0.989 | 0.991 | 0.013 |
| ALL | kd | 29 | 0.849 | 0.959 | 0.982 | 0.984 | 0.983 |

**Teacher-set specific drop, paired KD − supervised (pairs where both converged)**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 0.946 | 0.965 | 0.193 | 4.91 | pair [0.794, 1.078] |
| B | 7 | 0.761 | 0.756 | 0.296 | 2.57 | pair [0.558, 0.963] |
| C | 10 | 0.565 | 0.397 | 0.381 | 1.48 | pair [0.357, 0.803] |
| POOLED | 23 | 0.724 | 0.756 | 0.342 | 2.12 | pair [0.588, 0.861]; hier [0.533, 0.952] |

Energy-matching quality (mean ratio of matched non-key to key energy, embedding space, generalized models): own sets median 0.0567 (range 0.0088–0.19); teacher sets median 0.936 (range 0.056–1.8). A ratio far below 1 means the matched control carries much less energy than the key set; a genuinely energy-matched control is not available when the key set holds almost all of the energy, so these are key-vs-non-key comparisons.

## Does teacher-frequency overlap relate to generalization? (Spearman, descriptive; not causal)

| subset | n | rho(excess recall, generalization step) among generalized | n | rho(excess recall, generalized 0/1) |
|---|---|---|---|---|
| supervised, all | 23 | -0.33 | 30 | -0.13 |
| KD, all | 29 | -0.46 | 30 | 0.03 |
| config A | 16 | -0.15 | 20 | 0.30 |
| config B | 16 | -0.30 | 20 | 0.04 |
| config C | 20 | -0.18 | 20 | - |
| all 60 | 52 | -0.24 | 60 | 0.21 |

Caveat: key sets are selected from the final model, KD students inherit teacher frequencies by construction of the objective, and condition confounds both overlap and speed; pooled correlations mix the two conditions.

# RQ2: does KD change the timing of Fourier circuit dominance?

Milestones (own frequencies). Steps are absolute training steps. **Never-reached milestones are undefined, not imputed**, except in the explicitly labelled lower-bound version (undefined → 30,000).

## Undefined counts (of 30 students per condition)

| milestone | supervised undefined | KD undefined |
|---|---|---|
| detect | 6 | 1 |
| dependence | 4 | 0 |
| dominate | 8 | 1 |
| generalize | 7 | 1 |
| sufficient | 1 | 0 |

**detect: sup − KD (positive = KD earlier), defined in both**
undefined (sup, KD) per config: A (4, 0), B (2, 1), C (0, 0)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 3204 | 625 | 6283 | 0.51 | pair [-50, 8375] |
| B | 8 | -1500 | -2375 | 9325 | -0.16 | pair [-7500, 4469] |
| C | 10 | 2735 | 482 | 5444 | 0.50 | pair [-172, 6157] |
| POOLED | 24 | 1441 | 500 | 7154 | 0.20 | pair [-1363, 4215]; hier [-2547, 4697] |

**detect: sup − KD (positive = KD earlier), undefined imputed at 30,000 (lower bound)**
undefined (sup, KD) per config: A (4, 0), B (2, 1), C (0, 0)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | 9322 | 5375 | 10209 | 0.91 | pair [3545, 15475] |
| B | 10 | 1250 | 1250 | 11601 | 0.11 | pair [-5200, 8250] |
| C | 10 | 2735 | 482 | 5444 | 0.50 | pair [-172, 6157] |
| POOLED | 30 | 4436 | 1875 | 9800 | 0.45 | pair [1092, 7973]; hier [-350, 9824] |

**dependence: sup − KD (positive = KD earlier), defined in both**
undefined (sup, KD) per config: A (3, 0), B (1, 0), C (0, 0)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 7 | 1540 | -1225 | 7833 | 0.20 | pair [-3457, 7250] |
| B | 9 | 151 | 250 | 10207 | 0.01 | pair [-6195, 6274] |
| C | 10 | 872 | -672 | 5510 | 0.16 | pair [-2253, 4171] |
| POOLED | 26 | 802 | -512 | 7701 | 0.10 | pair [-2136, 3668]; hier [-2209, 3762] |

**dependence: sup − KD (positive = KD earlier), undefined imputed at 30,000 (lower bound)**
undefined (sup, KD) per config: A (3, 0), B (1, 0), C (0, 0)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | 5580 | 6012 | 9851 | 0.57 | pair [5, 11558] |
| B | 10 | 1761 | 2186 | 10887 | 0.16 | pair [-4576, 8000] |
| C | 10 | 872 | -672 | 5510 | 0.16 | pair [-2253, 4171] |
| POOLED | 30 | 2738 | 1070 | 8980 | 0.30 | pair [-330, 5979]; hier [-868, 6793] |

**dominate: sup − KD (positive = KD earlier), defined in both**
undefined (sup, KD) per config: A (4, 0), B (3, 1), C (1, 0)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 3708 | 5125 | 8419 | 0.44 | pair [-2750, 9458] |
| B | 7 | 1849 | 2750 | 9058 | 0.20 | pair [-4687, 7742] |
| C | 9 | -910 | -1250 | 6984 | -0.13 | pair [-5045, 3426] |
| POOLED | 22 | 1227 | 500 | 7921 | 0.15 | pair [-2074, 4401]; hier [-2316, 5410] |

**dominate: sup − KD (positive = KD earlier), undefined imputed at 30,000 (lower bound)**
undefined (sup, KD) per config: A (4, 0), B (3, 1), C (1, 0)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | 6275 | 7125 | 8287 | 0.76 | pair [1300, 11025] |
| B | 10 | 4294 | 3750 | 9465 | 0.45 | pair [-1400, 9669] |
| C | 10 | 806 | -375 | 8532 | 0.09 | pair [-4019, 6023] |
| POOLED | 30 | 3792 | 3375 | 8775 | 0.43 | pair [702, 6858]; hier [-151, 7546] |

**generalize: sup − KD (positive = KD earlier), defined in both**
undefined (sup, KD) per config: A (4, 0), B (3, 1), C (0, 0)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 3500 | 4625 | 8301 | 0.42 | pair [-2833, 9292] |
| B | 7 | 2536 | 3750 | 9065 | 0.28 | pair [-4107, 8286] |
| C | 10 | 1325 | 250 | 8011 | 0.17 | pair [-3225, 6200] |
| POOLED | 23 | 2261 | 1750 | 8073 | 0.28 | pair [-978, 5402]; hier [-1050, 5778] |

**generalize: sup − KD (positive = KD earlier), undefined imputed at 30,000 (lower bound)**
undefined (sup, KD) per config: A (4, 0), B (3, 1), C (0, 0)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | 6300 | 7250 | 8336 | 0.76 | pair [1325, 11150] |
| B | 10 | 4900 | 5125 | 9462 | 0.52 | pair [-826, 10250] |
| C | 10 | 1325 | 250 | 8011 | 0.17 | pair [-3225, 6200] |
| POOLED | 30 | 4175 | 3500 | 8591 | 0.49 | pair [1142, 7167]; hier [400, 7808] |

**sufficient: sup − KD (positive = KD earlier), defined in both** — secondary diagnostic
undefined (sup, KD) per config: A (1, 0), B (0, 0), C (0, 0)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 9 | 8936 | 11405 | 7732 | 1.16 | pair [4073, 13471] |
| B | 10 | 12738 | 16576 | 9986 | 1.28 | pair [6535, 18130] |
| C | 10 | 4716 | 1375 | 6726 | 0.70 | pair [1032, 8889] |
| POOLED | 29 | 8792 | 10250 | 8670 | 1.01 | pair [5728, 11870]; hier [4342, 13631] |

**sufficient: sup − KD (positive = KD earlier), undefined imputed at 30,000 (lower bound)** — secondary diagnostic
undefined (sup, KD) per config: A (1, 0), B (0, 0), C (0, 0)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 10 | 9118 | 11078 | 7312 | 1.25 | pair [4707, 13233] |
| B | 10 | 12738 | 16576 | 9986 | 1.28 | pair [6535, 18130] |
| C | 10 | 4716 | 1375 | 6726 | 0.70 | pair [1032, 8889] |
| POOLED | 30 | 8857 | 10386 | 8527 | 1.04 | pair [5842, 11841]; hier [4389, 13618] |

## Dominance vs generalization (generalized students only)

| milestone | cond | n | median lag (generalize − milestone) | IQR | mean |lag| | rho(milestone, generalize) |
|---|---|---|---|---|---|---|
| dominate | supervised | 22 | -250 | [-500, -62] | 476 | 1.00 |
| dominate | kd | 29 | -500 | [-1000, -250] | 756 | 0.97 |
| dominate | both | 51 | -250 | [-750, -250] | 635 | 0.99 |
| dependence | supervised | 23 | 6111 | [3888, 9625] | 7342 | 0.82 |
| dependence | kd | 29 | 4500 | [2250, 6750] | 4836 | 0.80 |
| dependence | both | 52 | 5125 | [3017, 7812] | 5944 | 0.78 |
| detect | supervised | 23 | 5000 | [3780, 11000] | 7711 | 0.75 |
| detect | kd | 29 | 6250 | [3750, 10250] | 6911 | 0.63 |
| detect | both | 52 | 5750 | [3750, 10312] | 7265 | 0.69 |

Per-configuration Spearman(milestone, generalize), generalized students pooled over both conditions:

| milestone | A | B | C |
|---|---|---|---|
| dominate | 1.00 (n=16) | 0.98 (n=16) | 0.96 (n=19) |
| dependence | 0.78 (n=16) | 0.61 (n=16) | 0.81 (n=20) |
| detect | 0.63 (n=16) | 0.47 (n=16) | 0.72 (n=20) |

**Paired lag (generalize − dominate), KD − supervised, pairs where both generalized and the milestone is defined**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 208 | 375 | 813 | 0.26 | pair [-375, 792] |
| B | 7 | -687 | -250 | 757 | -0.91 | pair [-1212, -179] |
| C | 9 | -660 | -500 | 1252 | -0.53 | pair [-1490, 35] |
| POOLED | 22 | -432 | -250 | 1039 | -0.42 | pair [-873, -26]; hier [-967, 207] |

**Paired lag (generalize − detect), KD − supervised, pairs where both generalized and the milestone is defined**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | -296 | -750 | 6797 | -0.04 | pair [-5083, 4654] |
| B | 7 | -5286 | -9750 | 7707 | -0.69 | pair [-10321, 107] |
| C | 10 | 1410 | 1375 | 4301 | 0.33 | pair [-1071, 3964] |
| POOLED | 23 | -1073 | -1000 | 6548 | -0.16 | pair [-3747, 1492]; hier [-5881, 2243] |

**Paired lag (generalize − dependence), KD − supervised, pairs where both generalized and the milestone is defined**

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | -4120 | -5125 | 3483 | -1.18 | pair [-6192, -1262] |
| B | 7 | -4197 | -3000 | 7050 | -0.60 | pair [-8984, 500] |
| C | 10 | -453 | -909 | 3867 | -0.12 | pair [-2627, 1910] |
| POOLED | 23 | -2549 | -2103 | 5095 | -0.50 | pair [-4593, -520]; hier [-5770, -76] |

## State of the model at the generalization step (EXPLORATORY: added after viewing the relative-trajectory plots; not in the frozen protocol)

Paired KD − supervised over pairs where both generalized.


**key-logit-energy share at generalization** (median supervised 0.875, KD 0.876)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 0.019 | 0.028 | 0.054 | 0.35 | pair [-0.023, 0.056] |
| B | 7 | -0.070 | -0.096 | 0.051 | -1.36 | pair [-0.102, -0.033] |
| C | 10 | -0.037 | -0.036 | 0.074 | -0.50 | pair [-0.081, 0.005] |
| POOLED | 23 | -0.032 | -0.038 | 0.069 | -0.47 | pair [-0.060, -0.006]; hier [-0.073, 0.016] |

**effective # embedding frequencies at generalization** (median supervised 17, KD 29.5)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 12.5 | 13 | 2.43 | 5.15 | pair [10.5, 13.9] |
| B | 7 | 11.9 | 12.4 | 2.03 | 5.87 | pair [10.5, 13.2] |
| C | 10 | 11.9 | 11.9 | 2.66 | 4.46 | pair [10.4, 13.5] |
| POOLED | 23 | 12.1 | 12.3 | 2.34 | 5.17 | pair [11.1, 13]; hier [11.1, 13.1] |

**‖W_E‖² at generalization** (median supervised 251.8, KD 1065)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 754.9 | 803.6 | 96.69 | 7.81 | pair [676.7, 815.3] |
| B | 7 | 877.9 | 853.9 | 111.6 | 7.86 | pair [806.8, 956.6] |
| C | 10 | 762.5 | 707.1 | 131 | 5.82 | pair [691.9, 843.3] |
| POOLED | 23 | 795.6 | 799.6 | 125.1 | 6.36 | pair [747.1, 846.8]; hier [728.4, 878.9] |

**total sum of squared weights at generalization** (median supervised 1491, KD 3904)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | 2449 | 2458 | 146.2 | 16.76 | pair [2341, 2554] |
| B | 7 | 2600 | 2630 | 107.7 | 24.13 | pair [2528, 2675] |
| C | 10 | 2287 | 2322 | 188.5 | 12.14 | pair [2170, 2389] |
| POOLED | 23 | 2425 | 2448 | 202.6 | 11.97 | pair [2341, 2504]; hier [2279, 2599] |

**specialized-neuron fraction at generalization** (median supervised 0.230, KD 0.082)

| group | n pairs | mean | median | sd | d_z | 95% CI of mean |
|---|---|---|---|---|---|---|
| A | 6 | -0.112 | -0.111 | 0.057 | -1.98 | pair [-0.151, -0.070] |
| B | 7 | -0.166 | -0.172 | 0.025 | -6.71 | pair [-0.181, -0.147] |
| C | 10 | -0.145 | -0.135 | 0.052 | -2.81 | pair [-0.176, -0.115] |
| POOLED | 23 | -0.143 | -0.148 | 0.049 | -2.91 | pair [-0.162, -0.123]; hier [-0.168, -0.110] |

## Is each milestone reached by the models that generalize? (all 60 students)

| milestone | reached & generalized | reached, not generalized | not reached, generalized | not reached, not generalized |
|---|---|---|---|---|
| detect | 52 | 1 | 0 | 7 |
| dependence | 52 | 4 | 0 | 4 |
| dominate | 51 | 0 | 1 | 8 |
| generalize | 52 | 0 | 0 | 8 |
| sufficient | 52 | 7 | 0 | 1 |

# RQ3: what distinguishes successful and unsuccessful students?

Groups: converged supervised; non-converged supervised; the KD counterparts of each; the non-converged KD student. Medians [min, max]. Non-converged = censored at 30,000 steps, not proven to fail; an incomplete circuit is not assumed to cause failure.

| group | n | key-set size | effective # emb. frequencies | emb. top-5 share | key-logit-energy share (own) | specialized neurons | Δ key energy, steps 25k→30k | own-set embedding drop (specific) | teacher-set embedding drop (specific) | teacher-set logit-energy share | excess recall | ‖W_E‖² |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| supervised converged | 23 | 4 [2, 6] | 3.99 [2.5, 8.7] | 0.986 [0.84, 0.99] | 0.99 [0.94, 0.99] | 0.793 [0.56, 1] | 8.52e-05 [-0.0027, 0.46] | 0.991 [0.98, 1] | -0.0899 [-0.21, 0.76] | 0.00291 [1.2e-07, 0.36] | -0.0536 [-0.11, 0.26] | 150 [1.4e+02, 1.9e+02] |
| supervised NOT converged | 7 | 26 [9, 30] | 47.6 [22, 49] | 0.24 [0.22, 0.56] | 0.0688 [0.042, 0.82] | 0 [0, 0.12] | 0.0153 [0.0067, 0.25] | 0.0243 [0.0062, 0.65] | 6.26e-05 [-0.079, 0.024] | 0.000989 [0.00046, 0.23] | 0.0655 [-0.23, 0.46] | 406 [2.9e+02, 4.1e+02] |
| KD counterpart of converged sup | 23 | 5 [4, 8] | 6.63 [5.4, 12] | 0.921 [0.66, 0.96] | 0.985 [0.97, 0.99] | 0.766 [0.39, 0.95] | -2.05e-05 [-0.0044, 0.19] | 0.984 [0.97, 1] | 0.975 [0.39, 0.99] | 0.984 [0.27, 0.99] | 0.911 [0.36, 0.93] | 544 [2.7e+02, 7.6e+02] |
| KD counterpart of NOT-converged sup | 6 | 6 [3, 8] | 9.27 [4.9, 11] | 0.778 [0.71, 0.95] | 0.985 [0.98, 0.99] | 0.674 [0.59, 0.97] | 0.00333 [-0.00014, 0.39] | 0.971 [0.96, 0.99] | 0.853 [0.23, 0.99] | 0.921 [0.37, 0.99] | 0.643 [0.23, 0.95] | 537 [4.2e+02, 7.3e+02] |
| KD NOT converged | 1 | 18 [18, 18] | 37.2 [37, 37] | 0.4 [0.4, 0.4] | 0.648 [0.65, 0.65] | 0 [0, 0] | 0.205 [0.21, 0.21] | 0.419 [0.42, 0.42] | 0.415 [0.42, 0.42] | 0.574 [0.57, 0.57] | 0.679 [0.68, 0.68] | 1.28e+03 [1.3e+03, 1.3e+03] |

| group | n | status established | reached detect | reached dominate | reached dependence | median own-set restricted val acc (secondary) |
|---|---|---|---|---|---|---|
| supervised converged | 23 | 23 | 23 | 22 | 23 | 1.00 |
| supervised NOT converged | 7 | 0 | 1 | 0 | 3 | 0.98 |
| KD counterpart of converged sup | 23 | 23 | 23 | 23 | 23 | 1.00 |
| KD counterpart of NOT-converged sup | 6 | 6 | 6 | 6 | 6 | 1.00 |
| KD NOT converged | 1 | 0 | 0 | 0 | 1 | 1.00 |

**Per non-converged student**

| cfg/seed | cond | final val acc | n key | eff-n | key energy | Δ energy 25k→30k | spec. neurons | teacher-set energy | reached detect / dependence / dominate |
|---|---|---|---|---|---|---|---|---|---|
| A/100 | supervised | 0.016 | 27 | 48.4 | 0.049 | +0.007 | 0.00 | 0.000 | - / - / - |
| A/101 | supervised | 0.008 | 26 | 49.2 | 0.042 | +0.009 | 0.00 | 0.001 | - / - / - |
| A/102 | supervised | 0.044 | 30 | 44.5 | 0.255 | +0.150 | 0.00 | 0.226 | - / 26250 / - |
| A/106 | supervised | 0.042 | 30 | 48.1 | 0.059 | +0.014 | 0.00 | 0.003 | - / - / - |
| B/102 | supervised | 0.046 | 24 | 47.6 | 0.069 | +0.015 | 0.00 | 0.001 | - / - / - |
| B/102 | kd | 0.502 | 18 | 37.2 | 0.648 | +0.205 | 0.00 | 0.574 | - / 13750 / - |
| B/103 | supervised | 0.201 | 15 | 33.8 | 0.389 | +0.253 | 0.01 | 0.001 | - / 24500 / - |
| B/105 | supervised | 0.655 | 9 | 22.1 | 0.818 | +0.220 | 0.12 | 0.001 | 14750 / 8500 / - |

# Sensitivity analysis (NOT part of the frozen protocol; alternative thresholds recomputed from the stored own-set trajectories)

Question: does the near-coincidence of key-energy dominance with generalization depend on the 0.90 threshold? Generalized students only; lag = generalize − milestone.

| milestone definition | n defined | median lag | mean |lag| | rho(milestone, generalize) |
|---|---|---|---|---|
| dominate ≥ 0.75 | 52 | 750 | 1261 | 0.98 |
| dominate ≥ 0.80 | 52 | 500 | 769 | 0.99 |
| dominate ≥ 0.90 (frozen) | 51 | -250 | 635 | 0.99 |
| dominate ≥ 0.95 | 49 | -750 | 1286 | 0.98 |
| detect ≥ max(0.15, 3n/56) | 52 | 5875 | 7589 | 0.67 |
| detect ≥ max(0.25, 3n/56) (frozen) | 52 | 5750 | 7265 | 0.69 |
| detect ≥ max(0.40, 3n/56) | 52 | 4625 | 6013 | 0.77 |

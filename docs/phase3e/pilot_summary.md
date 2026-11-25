# Teacher-frequency-guided KD pilot (auto-generated; exploratory, five Phase 3A pilot pairs)

Steps to sustained 95% validation accuracy (final val acc). All KD rows use alpha = 0.5; new rows: T_student = 8 plus the alignment term. NC = not converged in the 30,000-step budget.

| condition | A:100 | A:104 | A:103 | B:102 | C:105 | converged | median (conv.) | RMST | mean final val acc | regressed <95% | mean student FLOPs to conv. | mean clean wall-clock to conv. (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| supervised | NC (0.02) | 15800 (1.00) | 8250 (1.00) | NC (0.05) | 6800 (1.00) | 3/5 | 8250 | 18170 | 0.613 | 0/5 | 6.51e+13 | 36.42 |
| std_T8 | 1200 (1.00) | 575 (1.00) | 850 (1.00) | 1250 (1.00) | 400 (1.00) | 5/5 | 850 | 855 | 1.000 | 0/5 | 3.06e+12 | 1.71 |
| tonly_T16 | 450 (1.00) | 475 (1.00) | 600 (1.00) | 475 (1.00) | 300 (1.00) | 5/5 | 475 | 460 | 1.000 | 0/5 | 1.65e+12 | 0.92 |
| key_l100 | 1200 (1.00) | 800 (1.00) | 1600 (1.00) | 975 (1.00) | 500 (1.00) | 5/5 | 975 | 1015 | 1.000 | 2/5 | 3.65e+12 | 2.16 |
| key_l300 | 2200 (0.99) | 975 (1.00) | 1800 (1.00) | 1500 (1.00) | 642 (0.98) | 5/5 | 1500 | 1423 | 0.992 | 1/5 | 5.12e+12 | 3.03 |
| key_l1000 | 8900 (1.00) | 9700 (1.00) | 1800 (1.00) | 6400 (1.00) | 9100 (1.00) | 5/5 | 8900 | 7180 | 1.000 | 0/5 | 2.58e+13 | 15.30 |
| rand_l100 | 650 (1.00) | 750 (1.00) | 725 (1.00) | 750 (1.00) | 300 (1.00) | 5/5 | 725 | 635 | 1.000 | 0/5 | 2.28e+12 | 1.35 |
| rand_l300 | 1085 (1.00) | 600 (1.00) | 750 (1.00) | 900 (1.00) | 450 (0.97) | 5/5 | 750 | 757 | 0.994 | 0/5 | 2.72e+12 | 1.61 |
| rand_l1000 | 1400 (1.00) | 675 (1.00) | 1500 (1.00) | 1700 (1.00) | 650 (1.00) | 5/5 | 1400 | 1185 | 1.000 | 0/5 | 4.26e+12 | 2.53 |
| noise_T8_0 | 1200 (1.00) | 600 (1.00) | 825 (1.00) | 1500 (1.00) | 400 (1.00) | 5/5 | 825 | 905 | 1.000 | 0/5 | 3.24e+12 | 1.81 |
| noise_T8_1 | 1200 (1.00) | 550 (1.00) | 800 (1.00) | 1700 (1.00) | 400 (1.00) | 5/5 | 800 | 930 | 1.000 | 0/5 | 3.33e+12 | 1.86 |
| noise_T8_2 | 1200 (1.00) | 600 (1.00) | 850 (1.00) | 1600 (1.00) | 400 (1.00) | 5/5 | 850 | 930 | 1.000 | 0/5 | 3.33e+12 | 1.86 |

Noise floor (T=8 baseline vs 3 replicates with 3e-6 logit noise): max |difference| = 450 steps, median 25; per pair range {'A:100': [1200, 1200], 'A:104': [550, 600], 'A:103': [800, 850], 'B:102': [1500, 1700], 'C:105': [400, 400]}.
Frozen lambda by the pre-specified rule (lowest key RMST): **100**.

Counts of pairs (of 5) faster by more than the noise floor:

- key_l100_vs_std_T8: {'faster': 0, 'slower': 1, 'rmst_diff': 160.0}
- rand_l100_vs_std_T8: {'faster': 2, 'slower': 0, 'rmst_diff': -220.0}
- key_l100_vs_rand_l100: {'key_faster': 0, 'rand_faster': 2, 'rmst_diff': 380.0}
- key_l300_vs_std_T8: {'faster': 0, 'slower': 2, 'rmst_diff': 568.4000000000001}
- rand_l300_vs_std_T8: {'faster': 0, 'slower': 0, 'rmst_diff': -98.0}
- key_l300_vs_rand_l300: {'key_faster': 0, 'rand_faster': 3, 'rmst_diff': 666.4000000000001}
- key_l1000_vs_std_T8: {'faster': 0, 'slower': 5, 'rmst_diff': 6325.0}
- rand_l1000_vs_std_T8: {'faster': 0, 'slower': 1, 'rmst_diff': 330.0}
- key_l1000_vs_rand_l1000: {'key_faster': 0, 'rand_faster': 4, 'rmst_diff': 5995.0}
- key_frozen_vs_tonly_T16: {'key_faster': 0, 'tonly_faster': 3, 'rmst_diff': 555.0}

Gradient balance ||lambda g_aux|| / ||g_KD|| (lambda = 100 runs; random control uses its gradient-matched lambda), median over pairs at selected steps:

| step | key | random control |
|---|---|---|
| 0 | 0.300 | 0.300 |
| 10 | 0.764 | 0.774 |
| 500 | 0.689 | 0.225 |
| 1000 | 0.630 | 0.121 |
| 2000 | 0.328 | 0.072 |

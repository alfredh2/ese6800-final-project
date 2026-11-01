# Phase 3A Step 2: temperature, softness and gradient-scale screening (auto-generated)

**Exploratory screening, five pilot pairs (A/100, A/104, A/103, B/102, C/105), one deterministic run per cell.** α = 0.5; the student KD temperature is T_s, the teacher's is T_t; loss = (1−α) CE + α·λ·T_s²·KL(softmax(t/T_t) ‖ softmax(s/T_s)). Teacher logits are the teacher's outputs on the training rows only. Steps are 'sustained 95% validation accuracy' (all evals ≥ 0.95 over ≥ 400 steps; evaluated every 25 steps up to step 1,000, then every 100). NC = not converged within the horizon (30,000 steps unless a run was stopped 3,000 steps after reaching the target; stopped runs are converged runs, so no NC run was stopped early). Numerical noise floor from the Step-1 audit: nominally identical runs differ by up to ~1,000–2,400 steps in slow regimes, so differences of that size between slow conditions are not interpretable.

## Condition definitions, target properties and initial gradients

T_t^eff = effective teacher temperature. Target entropy and p(correct) are means over training rows for config A / B / C. Gradient columns: mean over the five pairs at the saved student initialization (parameter space, full training batch): ‖g_total‖ relative to the supervised-CE gradient norm, and cosine with the supervised-CE gradient.

| condition | family | T_s | T_t (eff.) | λ (A / B / C) | target entropy (nats) A / B / C | p(correct) A / B / C | ‖g_tot‖/‖g_CE‖ | cos(g_tot, g_CE) | cos(g_KD-term, g_CE) |
|---|---|---|---|---|---|---|---|---|---|
| std_T1 | std | 1 | 1.0 / 1.0 / 1.0 | 1 / 1 / 1 | 0.000 / 0.000 / 0.000 | 1.000 / 1.000 / 1.000 | 1.00 | 1.00 | 1.00 |
| std_T2 | std | 2 | 2.0 / 2.0 / 2.0 | 1 / 1 / 1 | 0.009 / 0.007 / 0.007 | 0.999 / 0.999 / 0.999 | 1.09 | 0.99 | 0.96 |
| std_T4 | std | 4 | 4.0 / 4.0 / 4.0 | 1 / 1 / 1 | 0.548 / 0.419 / 0.439 | 0.910 / 0.929 / 0.927 | 1.29 | 0.93 | 0.83 |
| std_T8 | std | 8 | 8.0 / 8.0 / 8.0 | 1 / 1 / 1 | 2.694 / 2.053 / 2.407 | 0.407 / 0.506 / 0.465 | 1.31 | 0.92 | 0.81 |
| std_T16 | std | 16 | 16.0 / 16.0 / 16.0 | 1 / 1 / 1 | 4.024 / 3.362 / 3.889 | 0.109 / 0.173 / 0.129 | 1.18 | 0.89 | 0.73 |
| std_T32 | std | 32 | 32.0 / 32.0 / 32.0 | 1 / 1 / 1 | 4.521 / 4.209 / 4.476 | 0.038 / 0.060 / 0.043 | 1.23 | 0.77 | 0.53 |
| std_T64 | std | 64 | 64.0 / 64.0 / 64.0 | 1 / 1 / 1 | 4.673 / 4.577 / 4.661 | 0.019 / 0.027 / 0.021 | 1.36 | 0.69 | 0.43 |
| tonly_T4 | tonly | 2 | 4.0 / 4.0 / 4.0 | 1 / 1 / 1 | 0.548 / 0.419 / 0.439 | 0.910 / 0.929 / 0.927 | 1.07 | 0.99 | 0.97 |
| tonly_T8 | tonly | 2 | 8.0 / 8.0 / 8.0 | 1 / 1 / 1 | 2.694 / 2.053 / 2.407 | 0.407 / 0.506 / 0.465 | 0.99 | 1.00 | 0.99 |
| tonly_T16 | tonly | 2 | 16.0 / 16.0 / 16.0 | 1 / 1 / 1 | 4.024 / 3.362 / 3.889 | 0.109 / 0.173 / 0.129 | 0.95 | 0.99 | 0.94 |
| tonly_T32 | tonly | 2 | 32.0 / 32.0 / 32.0 | 1 / 1 / 1 | 4.521 / 4.209 / 4.476 | 0.038 / 0.060 / 0.043 | 0.93 | 0.98 | 0.93 |
| tonly_T64 | tonly | 2 | 64.0 / 64.0 / 64.0 | 1 / 1 / 1 | 4.673 / 4.577 / 4.661 | 0.019 / 0.027 / 0.021 | 0.93 | 0.98 | 0.92 |
| pilot_equiv | pilot_equiv | 2 | 19.8 / 23.2 / 14.1 | 1 / 1 / 1 | 4.237 / 3.880 / 3.698 | 0.075 / 0.096 / 0.165 | 0.94 | 0.99 | 0.94 |
| gc_std2_matchsoft | gc | 2 | 2.0 / 2.0 / 2.0 | 0.143 / 0.226 / 0.165 | 0.009 / 0.007 / 0.007 | 0.999 / 0.999 / 0.999 | 0.59 | 1.00 | 0.96 |
| gc_std2_x10 | gc | 2 | 2.0 / 2.0 / 2.0 | 10 / 10 / 10 | 0.009 / 0.007 / 0.007 | 0.999 / 0.999 / 0.999 | 6.46 | 0.97 | 0.96 |
| gc_tonly16_matchstd | gc | 2 | 16.0 / 16.0 / 16.0 | 6.97 / 4.43 / 6.05 | 4.024 / 3.362 / 3.889 | 0.109 / 0.173 / 0.129 | 3.34 | 0.96 | 0.94 |
| gc_tonly16_x0p1 | gc | 2 | 16.0 / 16.0 / 16.0 | 0.1 / 0.1 / 0.1 | 4.024 / 3.362 / 3.889 | 0.109 / 0.173 / 0.129 | 0.54 | 1.00 | 0.94 |
| gc_tonly16_x10 | gc | 2 | 16.0 / 16.0 / 16.0 | 10 / 10 / 10 | 4.024 / 3.362 / 3.889 | 0.109 / 0.173 / 0.129 | 5.06 | 0.96 | 0.94 |
| ls_matched_tonly16 | ls | 2 | 1.0 / 1.0 / 1.0 | 1 / 1 / 1 | 4.024 / 3.362 / 3.889 | 0.271 / 0.432 / 0.306 | 0.96 | 1.00 | 0.99 |

## Steps to sustained 95% validation accuracy (final validation accuracy in parentheses)

| condition | A/100 | A/104 | A/103 | B/102 | C/105 | converged | median steps (converged) | RMST (NC = 30,000) | mean final val acc | regressed below 95% after first reaching it |
|---|---|---|---|---|---|---|---|---|---|---|
| supervised | NC (0.02) | 15800 (1.00) | 8250 (1.00) | NC (0.05) | 6800 (1.00) | 3/5 | 8250 | 18170 | 0.613 | 0/5 |
| std_T1 | NC (0.04) | 20100 (1.00) | 10300 (1.00) | NC (0.03) | 8500 (1.00) | 3/5 | 10300 | 19780 | 0.615 | 0/5 |
| std_T2 | 29000 (1.00) | 8100 (1.00) | 16250 (1.00) | NC (0.30) | 6000 (1.00) | 4/5 | 12175 | 17870 | 0.860 | 0/5 |
| std_T4 | 9900 (1.00) | 3500 (1.00) | 6900 (1.00) | 8750 (1.00) | 1539 (1.00) | 5/5 | 6900 | 6118 | 1.000 | 0/5 |
| std_T8 | 1200 (1.00) | 575 (1.00) | 850 (1.00) | 1250 (1.00) | 400 (1.00) | 5/5 | 850 | 855 | 1.000 | 0/5 |
| std_T16 | 1539 (1.00) | 1400 (1.00) | 1200 (1.00) | 319 (1.00) | 800 (1.00) | 5/5 | 1200 | 1052 | 1.000 | 1/5 |
| std_T32 | 2500 (1.00) | 1800 (1.00) | 1300 (1.00) | 375 (1.00) | 1300 (1.00) | 5/5 | 1300 | 1455 | 1.000 | 1/5 |
| std_T64 | 2400 (1.00) | 2000 (1.00) | 1400 (1.00) | 500 (1.00) | 950 (0.99) | 5/5 | 1400 | 1450 | 0.998 | 1/5 |
| tonly_T4 | 7400 (1.00) | 1900 (1.00) | 3800 (1.00) | 8200 (1.00) | 1250 (1.00) | 5/5 | 3800 | 4510 | 1.000 | 0/5 |
| tonly_T8 | 475 (1.00) | 450 (1.00) | 750 (1.00) | 575 (1.00) | 300 (1.00) | 5/5 | 475 | 510 | 1.000 | 0/5 |
| tonly_T16 | 450 (1.00) | 475 (1.00) | 600 (1.00) | 475 (1.00) | 300 (1.00) | 5/5 | 475 | 460 | 1.000 | 0/5 |
| tonly_T32 | 850 (1.00) | 525 (1.00) | 1085 (1.00) | 425 (1.00) | 525 (1.00) | 5/5 | 525 | 682 | 1.000 | 0/5 |
| tonly_T64 | 3600 (1.00) | 1400 (1.00) | 5750 (1.00) | 775 (1.00) | 2250 (1.00) | 5/5 | 2250 | 2755 | 0.999 | 0/5 |
| pilot_equiv | 475 (1.00) | 425 (1.00) | 550 (1.00) | 475 (1.00) | 300 (1.00) | 5/5 | 475 | 445 | 1.000 | 0/5 |
| gc_std2_matchsoft | 25900 (1.00) | 7700 (1.00) | 13100 (1.00) | 19200 (1.00) | 4250 (1.00) | 5/5 | 13100 | 14030 | 1.000 | 0/5 |
| gc_std2_x10 | 25600 (1.00) | 12700 (1.00) | 19400 (1.00) | 27400 (1.00) | 6600 (1.00) | 5/5 | 19400 | 18340 | 1.000 | 0/5 |
| gc_tonly16_matchstd | 539 (1.00) | 625 (1.00) | 575 (1.00) | 675 (1.00) | 350 (1.00) | 5/5 | 575 | 553 | 1.000 | 1/5 |
| gc_tonly16_x0p1 | 6800 (1.00) | 3600 (1.00) | 4700 (1.00) | 5200 (1.00) | 1750 (1.00) | 5/5 | 4700 | 4410 | 1.000 | 0/5 |
| gc_tonly16_x10 | 539 (1.00) | 625 (1.00) | 575 (1.00) | 700 (1.00) | 350 (1.00) | 5/5 | 575 | 558 | 1.000 | 1/5 |
| ls_matched_tonly16 | NC (0.26) | NC (0.44) | 18500 (1.00) | NC (0.13) | NC (0.95) | 1/5 | 18500 | 27700 | 0.556 | 0/5 |
| pilot_scaled_full | 500 (1.00) | 453 (1.00) | 600 (1.00) | 500 (1.00) | 300 (1.00) | 5/5 | 500 | 471 | 1.000 | 0/5 |
| pilot_key_only_soft | 500 (1.00) | 453 (1.00) | 642 (1.00) | 500 (1.00) | 300 (1.00) | 5/5 | 500 | 479 | 1.000 | 0/5 |
| pilot_onehot_soft | NC (0.91) | NC (0.76) | 13900 (1.00) | NC (0.21) | NC (0.61) | 1/5 | 13900 | 26780 | 0.697 | 0/5 |

## Student compute and wall-clock to convergence (mean over pairs; non-converged runs charged the full horizon)

FLOPs are analytic matmul counts, identical per step for every condition (1.07e14 per 30,000 steps). The logged wall-clock was measured while other jobs shared the GPU for part of this study, so the clean estimate uses a separate benchmark with the GPU otherwise idle (2.26 ms per KD training step, evaluation excluded): clean wall-clock = steps to convergence (or horizon) × that.

| condition | student FLOPs | logged wall-clock (s, contended) | clean wall-clock estimate (s) | teacher training FLOPs (one-off) | fully accounted FLOPs (single student) |
|---|---|---|---|---|---|
| supervised | 6.51e+13 | 39.3 | 41.1 | 0.00e+00 | 6.509e+13 |
| std_T1 | 7.09e+13 | 46.9 | 44.7 | 4.18e+14 | 4.891e+14 |
| std_T2 | 6.40e+13 | 40.8 | 40.4 | 4.18e+14 | 4.823e+14 |
| std_T4 | 2.19e+13 | 14.7 | 13.8 | 4.18e+14 | 4.402e+14 |
| std_T8 | 3.06e+12 | 3.4 | 1.9 | 4.18e+14 | 4.214e+14 |
| std_T16 | 3.77e+12 | 4.2 | 2.4 | 4.18e+14 | 4.221e+14 |
| std_T32 | 5.21e+12 | 5.4 | 3.3 | 4.18e+14 | 4.235e+14 |
| std_T64 | 5.19e+12 | 3.5 | 3.3 | 4.18e+14 | 4.235e+14 |
| tonly_T4 | 1.62e+13 | 10.8 | 10.2 | 4.18e+14 | 4.344e+14 |
| tonly_T8 | 1.83e+12 | 2.0 | 1.2 | 4.18e+14 | 4.201e+14 |
| tonly_T16 | 1.65e+12 | 1.8 | 1.0 | 4.18e+14 | 4.199e+14 |
| tonly_T32 | 2.44e+12 | 2.7 | 1.5 | 4.18e+14 | 4.207e+14 |
| tonly_T64 | 9.87e+12 | 6.7 | 6.2 | 4.18e+14 | 4.282e+14 |
| pilot_equiv | 1.59e+12 | 1.8 | 1.0 | 4.18e+14 | 4.199e+14 |
| gc_std2_matchsoft | 5.03e+13 | 56.8 | 31.7 | 4.18e+14 | 4.686e+14 |
| gc_std2_x10 | 6.57e+13 | 43.8 | 41.5 | 4.18e+14 | 4.840e+14 |
| gc_tonly16_matchstd | 1.98e+12 | 2.2 | 1.2 | 4.18e+14 | 4.203e+14 |
| gc_tonly16_x0p1 | 1.58e+13 | 10.6 | 10.0 | 4.18e+14 | 4.341e+14 |
| gc_tonly16_x10 | 2.00e+12 | 1.3 | 1.3 | 4.18e+14 | 4.203e+14 |
| ls_matched_tonly16 | 9.92e+13 | 111.9 | 62.6 | 4.18e+14 | 5.175e+14 |
| pilot_scaled_full | 1.69e+12 | 1.1 | 1.1 | 4.18e+14 | 4.200e+14 |
| pilot_key_only_soft | 1.72e+12 | 1.1 | 1.1 | 4.18e+14 | 4.200e+14 |
| pilot_onehot_soft | 9.59e+13 | 62.6 | 60.5 | 4.18e+14 | 5.142e+14 |

## Early learning: mean validation accuracy at steps 200 / 500 / 1,000 / 3,000

| condition | 200 | 500 | 1,000 | 3,000 |
|---|---|---|---|---|
| supervised | 0.03 | 0.06 | 0.08 | 0.11 |
| std_T1 | 0.03 | 0.06 | 0.07 | 0.11 |
| std_T2 | 0.02 | 0.04 | 0.07 | 0.13 |
| std_T4 | 0.01 | 0.06 | 0.13 | 0.42 |
| std_T8 | 0.06 | 0.50 | 0.78 | 1.00 |
| std_T16 | 0.12 | 0.48 | 0.61 | 1.00 |
| std_T32 | 0.14 | 0.41 | 0.61 | 0.95 |
| std_T64 | 0.16 | 0.36 | 0.73 | 0.99 |
| tonly_T4 | 0.02 | 0.11 | 0.24 | 0.53 |
| tonly_T8 | 0.15 | 0.89 | 1.00 | 1.00 |
| tonly_T16 | 0.20 | 0.95 | 1.00 | 1.00 |
| tonly_T32 | 0.16 | 0.82 | 0.98 | 1.00 |
| tonly_T64 | 0.13 | 0.41 | 0.62 | 0.83 |
| pilot_equiv | 0.18 | 0.95 | 1.00 | 1.00 |
| gc_std2_matchsoft | 0.03 | 0.05 | 0.10 | 0.17 |
| gc_std2_x10 | 0.01 | 0.03 | 0.05 | 0.11 |
| gc_tonly16_matchstd | 0.22 | 0.52 | 0.99 | 1.00 |
| gc_tonly16_x0p1 | 0.05 | 0.17 | 0.29 | 0.59 |
| gc_tonly16_x10 | 0.23 | 0.53 | 0.99 | 1.00 |
| ls_matched_tonly16 | 0.04 | 0.16 | 0.19 | 0.22 |
| pilot_scaled_full | 0.18 | 0.95 | 1.00 | 1.00 |
| pilot_key_only_soft | 0.17 | 0.93 | 1.00 | 1.00 |
| pilot_onehot_soft | 0.05 | 0.16 | 0.21 | 0.24 |

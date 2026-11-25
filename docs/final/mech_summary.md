# Mechanistic analysis of fast KD students (auto-generated; 3 representative out-of-pilot pairs, one per teacher; descriptive, not a statistical test)

Milestones (frozen Phase 2 definitions, own key frequencies from the final checkpoint; sustained over 5 consecutive checkpoints; checkpoints every 25 steps for the T=8 / teacher-only re-runs, Phase 1 spacing for supervised and T=2). tau = milestone / generalization step.

| pair | model | gen step | detect | dependence | dominate | sufficient | dominate tau | gen - dominate | own key set (n; overlap with teacher) | neurons specialized | status | key removal in W_E: val acc (random non-key) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A:108 | supervised | 11500 | 5500 | 5000 | 12750 | 9250 | 1.11 | -1250 | [18, 24, 26, 45, 54] (5; 0/4) | 0.82 | established | 0.012 (1.000) |
| A:108 | kd_T2 | 8500 | 6000 | 7250 | 9000 | 5227 | 1.06 | -500 | [5, 8, 44, 50] (4; 4/4) | 0.77 | established | 0.025 (1.000) |
| A:108 | kd_T8 | 1350 | 125 | 500 | 159 | 1275 | 0.12 | 1191 | [5, 8, 25, 44] (4; 3/4) | 0.64 | established | 0.005 (1.000) |
| A:108 | tonly_T16 | 375 | 112 | 319 | 225 | 300 | 0.60 | 150 | [5, 8, 16, 25, 44, 50] (6; 4/4) | 0.60 | established | 0.005 (1.000) |
| B:101 | supervised | 24750 | 7750 | 11750 | 25191 | 22750 | 1.02 | -441 | [3, 27, 32] (3; 0/3) | 0.81 | established | 0.016 (1.000) |
| B:101 | kd_T2 | 23000 | 15750 | 11500 | 25000 | 3750 | 1.09 | -2000 | [5, 11, 15, 26, 27, 32, 37, 52] (8; 2/3) | 0.39 | established | 0.004 (1.000) |
| B:101 | kd_T8 | 875 | 150 | 225 | 225 | 200 | 0.26 | 650 | [11, 16, 26] (3; 3/3) | 0.77 | established | 0.009 (1.000) |
| B:101 | tonly_T16 | 500 | 112 | 200 | 175 | 189 | 0.35 | 325 | [11, 16, 26, 52] (4; 3/3) | 0.77 | established | 0.016 (1.000) |
| C:108 | supervised | 22000 | 12500 | 14500 | 22250 | 19500 | 1.01 | -250 | [7, 24, 53, 54] (4; 1/4) | 0.82 | established | 0.011 (1.000) |
| C:108 | kd_T2 | 10250 | 6750 | 8250 | 11000 | 5250 | 1.07 | -750 | [5, 10, 14, 53] (4; 4/4) | 0.88 | established | 0.016 (1.000) |
| C:108 | kd_T8 | 475 | 112 | 400 | 175 | 400 | 0.37 | 300 | [5, 10, 14, 53] (4; 4/4) | 0.65 | established | 0.007 (1.000) |
| C:108 | tonly_T16 | 300 | 112 | 268 | 175 | 250 | 0.58 | 125 | [5, 10, 14, 28, 53] (5; 4/4) | 0.60 | established | 0.006 (1.000) |

Median over the three pairs of tau = milestone / generalization step (1 = coincident with generalization; < 1 = precedes it):

| model | detect | dependence | dominate | sufficient | median (gen - dominate) steps |
|---|---|---|---|---|---|
| supervised | 0.48 | 0.47 | 1.02 | 0.89 | -441 |
| kd_T2 | 0.68 | 0.80 | 1.07 | 0.51 | -750 |
| kd_T8 | 0.17 | 0.37 | 0.26 | 0.84 | 650 |
| tonly_T16 | 0.30 | 0.85 | 0.58 | 0.80 | 150 |

Teacher-referenced milestones (teacher key set): sufficient / dominate, and sum of squared weights at generalization vs at the end of the run:

| pair | model | gen | sufficient (teacher key set) | dominate (teacher key set) | sum sq. weights at gen / final |
|---|---|---|---|---|---|
| A:108 | supervised | 11500 | None | None | 1582 / 1005 |
| A:108 | kd_T2 | 8500 | 5227 | 9000 | 4225 / 2238 |
| A:108 | kd_T8 | 1350 | 600 | 159 | 1819 / 2770 |
| A:108 | tonly_T16 | 375 | 300 | 225 | 1226 / 1889 |
| B:101 | supervised | 24750 | None | None | 1531 / 867 |
| B:101 | kd_T2 | 23000 | None | None | 4161 / 2759 |
| B:101 | kd_T8 | 875 | 200 | 225 | 1750 / 2101 |
| B:101 | tonly_T16 | 500 | 189 | 175 | 1230 / 1723 |
| C:108 | supervised | 22000 | None | None | 1491 / 899 |
| C:108 | kd_T2 | 10250 | 5250 | 11000 | 3862 / 1651 |
| C:108 | kd_T8 | 475 | 400 | 175 | 1741 / 1789 |
| C:108 | tonly_T16 | 300 | 250 | 175 | 1204 / 1606 |

## Breadth: all 25 out-of-pilot pairs (converged models only for timing)

| model | models analysed | established | median fraction of teacher key set recovered [min, max] | median n own key freqs | median tau detect | median tau dominate | dominate precedes gen by >100 steps | dominate within +-100 steps of gen | Spearman(dominate step, gen step) |
|---|---|---|---|---|---|---|---|---|---|
| supervised | 25 (19 with all milestones) | 20/25 | 0.25 [0.00, 1.00] | 4 | 0.48 | 1.02 (10-90%: 0.92-1.07) | 3/19 | 2/19 | 1.00 |
| kd_T2 | 25 (25 with all milestones) | 25/25 | 1.00 [0.33, 1.00] | 5 | 0.57 | 1.03 (10-90%: 1.00-1.13) | 2/25 | 2/25 | 0.96 |
| kd_T8 | 25 (25 with all milestones) | 24/25 | 0.75 [0.50, 1.00] | 3 | 0.16 | 0.25 (10-90%: 0.08-0.42) | 24/25 | 1/25 | -0.02 |
| tonly_T16 | 25 (25 with all milestones) | 25/25 | 1.00 [1.00, 1.00] | 5 | 0.28 | 0.44 (10-90%: 0.31-0.73) | 22/25 | 3/25 | 0.00 |

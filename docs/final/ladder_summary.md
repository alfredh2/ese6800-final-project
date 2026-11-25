# Baseline ladder (auto-generated)

Out-of-pilot = 25 pairs (A 7, B 9, C 9; never used in Phase 3A/3E); pilot = 5 outcome-selected pairs, reported separately. Steps: sustained 95% validation accuracy; NC charged 30000. Pooled = equal-weight mean of the three configuration means; CI = stratified paired bootstrap over pairs, conditional on the three teachers.

## out_of_pilot (25 pairs)

| condition | converged | regressed <95% | median steps (conv.) | pooled RMST [CI] | student FLOPs [CI] | clean wall-clock s [CI] | per-config RMST A / B / C |
|---|---|---|---|---|---|---|---|
| supervised | 20/25 | 0 | 17500 | 19274 [16288, 22180] | 6.90e+13 [5.84e+13, 7.94e+13] | 35.74 [30.23, 41.18] | 23700 (4/7) / 22011 (7/9) / 12111 (9/9) |
| KD T=2 (original) | 25/25 | 0 | 13000 | 13992 [12352, 15666] | 5.01e+13 [4.42e+13, 5.61e+13] | 28.21 [24.86, 31.55] | 14643 (7/7) / 16589 (9/9) / 10744 (9/9) |
| KD T=8 | 25/25 | 0 | 850 | 1232 [901, 1645] | 4.41e+12 [3.21e+12, 5.88e+12] | 2.48 [1.81, 3.30] | 1511 (7/7) / 1439 (9/9) / 747 (9/9) |
| teacher-only softened KD (T_t=16, T_s=2) | 25/25 | 0 | 375 | 415 [386, 444] | 1.49e+12 [1.38e+12, 1.59e+12] | 0.84 [0.78, 0.89] | 449 (7/7) / 496 (9/9) / 299 (9/9) |

Relative reduction of the second condition versus the first (pooled, [CI]; per-config A/B/C; configurations with a reduction):

- **kd2_vs_sup**: steps 27% [13%, 39%] (A/B/C 38%/25%/11%, 3/3 configs); FLOPs 27%; wall-clock 21%; faster in 18/25 pairs (16 beyond the 450-step noise floor, 7 slower beyond it); median step ratio 0.86 over 20 both-converged pairs
- **std_T8_vs_sup**: steps 94% [91%, 95%] (A/B/C 94%/93%/94%, 3/3 configs); FLOPs 94%; wall-clock 93%; faster in 25/25 pairs (25 beyond the 450-step noise floor, 0 slower beyond it); median step ratio 0.06 over 20 both-converged pairs
- **tonly_vs_sup**: steps 98% [97%, 98%] (A/B/C 98%/98%/98%, 3/3 configs); FLOPs 98%; wall-clock 98%; faster in 25/25 pairs (25 beyond the 450-step noise floor, 0 slower beyond it); median step ratio 0.03 over 20 both-converged pairs
- **std_T8_vs_kd2**: steps 91% [87%, 94%] (A/B/C 90%/91%/93%, 3/3 configs); FLOPs 91%; wall-clock 91%; faster in 25/25 pairs (25 beyond the 450-step noise floor, 0 slower beyond it); median step ratio 0.05 over 25 both-converged pairs
- **tonly_vs_std_T8**: steps 66% [54%, 74%] (A/B/C 70%/66%/60%, 3/3 configs); FLOPs 66%; wall-clock 66%; faster in 25/25 pairs (10 beyond the 450-step noise floor, 0 slower beyond it); median step ratio 0.53 over 25 both-converged pairs

## pilot (5 pairs)

| condition | converged | regressed <95% | median steps (conv.) | pooled RMST [CI] | student FLOPs [CI] | clean wall-clock s [CI] | per-config RMST A / B / C |
|---|---|---|---|---|---|---|---|
| supervised | 3/5 | 0 | 8250 | 18170 | 6.51e+13 | 33.69 | 18017 (2/3) / 30000 (0/1) / 6800 (1/1) |
| KD T=2 (original) | 4/5 | 0 | 13600 | 18040 | 6.46e+13 | 36.38 | 17933 (3/3) / 30000 (0/1) / 6400 (1/1) |
| KD T=8 | 5/5 | 0 | 850 | 855 | 3.06e+12 | 1.72 | 875 (3/3) / 1250 (1/1) / 400 (1/1) |
| teacher-only softened KD (T_t=16, T_s=2) | 5/5 | 0 | 475 | 460 | 1.65e+12 | 0.93 | 508 (3/3) / 475 (1/1) / 300 (1/1) |

Relative reduction of the second condition versus the first (pooled, [CI]; per-config A/B/C; configurations with a reduction):

- **kd2_vs_sup**: steps 1% (A/B/C 0%/0%/6%, 2/3 configs); FLOPs 1%; wall-clock -8%; faster in 3/5 pairs (2 beyond the 450-step noise floor, 1 slower beyond it); median step ratio 0.94 over 3 both-converged pairs
- **std_T8_vs_sup**: steps 95% (A/B/C 95%/96%/94%, 3/3 configs); FLOPs 95%; wall-clock 95%; faster in 5/5 pairs (5 beyond the 450-step noise floor, 0 slower beyond it); median step ratio 0.06 over 3 both-converged pairs
- **tonly_vs_sup**: steps 97% (A/B/C 97%/98%/96%, 3/3 configs); FLOPs 97%; wall-clock 97%; faster in 5/5 pairs (5 beyond the 450-step noise floor, 0 slower beyond it); median step ratio 0.04 over 3 both-converged pairs
- **std_T8_vs_kd2**: steps 95% (A/B/C 95%/96%/94%, 3/3 configs); FLOPs 95%; wall-clock 95%; faster in 5/5 pairs (5 beyond the 450-step noise floor, 0 slower beyond it); median step ratio 0.05 over 4 both-converged pairs
- **tonly_vs_std_T8**: steps 46% (A/B/C 42%/62%/25%, 3/3 configs); FLOPs 46%; wall-clock 46%; faster in 5/5 pairs (2 beyond the 450-step noise floor, 0 slower beyond it); median step ratio 0.71 over 5 both-converged pairs

## Teacher cost and amortisation

| config | teacher converged at | teacher FLOPs (30k budget / to convergence) | teacher clean s (budget / conv.) | cached-logit inference | key-frequency identification | alignment setup |
|---|---|---|---|---|---|---|
| A | 7414 | 4.18e+14 / 1.03e+14 | 73 / 18 | 4.65e+09 | 2.14e+10 | 6.93e+06 |
| B | 5900 | 4.18e+14 / 8.23e+13 | 73 / 14 | 4.65e+09 | 2.14e+10 | 5.19e+06 |
| C | 4900 | 4.18e+14 / 6.83e+13 | 73 / 12 | 4.65e+09 | 2.14e+10 | 6.93e+06 |

Break-even number of students (teacher + cache cost / marginal supervised-minus-KD student saving; supervised non-converged runs charged the 30,000-step budget):

| scope | KD variant / teacher cost basis | A | B | C | cost ratio KD/supervised at N=1 / 10 / 25 / 100 (pooled over configs) |
|---|---|---|---|---|---|
| out_of_pilot | kd2/full_budget | 12.9 | 21.5 | 85.4 | 7.38 / 1.42 / 1.02 / 0.82 |
| out_of_pilot | std_T8/full_budget | 5.3 | 5.7 | 10.3 | 6.69 / 0.73 / 0.33 / 0.13 |
| out_of_pilot | tonly/full_budget | 5.0 | 5.4 | 9.9 | 6.65 / 0.68 / 0.29 / 0.09 |
| out_of_pilot | kd2/to_convergence | 3.2 | 4.2 | 14.0 | 2.03 / 0.88 / 0.80 / 0.77 |
| out_of_pilot | std_T8/to_convergence | 1.3 | 1.1 | 1.7 | 1.34 / 0.19 / 0.11 / 0.08 |
| out_of_pilot | tonly/to_convergence | 1.2 | 1.1 | 1.6 | 1.30 / 0.15 / 0.07 / 0.03 |

Five pilot pairs only (pair means; teacher charged at the 30,000-step budget, break-even vs supervised): KD T=2 (original): 898.3 students; KD T=8: 6.7 students; teacher-only softened KD (T_t=16, T_s=2): 6.6 students; T=8 + key alignment (lambda=100): 6.8 students.

## Five-pair pilot including the frequency-guided condition (NOT confirmed on the 25 out-of-pilot pairs)

| condition | converged | mean student FLOPs | + one-off per teacher |
|---|---|---|---|
| supervised | 3/5 | 6.51e+13 (wall-clock 33.69 s) | teacher + cache |
| KD T=2 (original) | 4/5 | 6.46e+13 (wall-clock 36.38 s) | teacher + cache |
| KD T=8 | 5/5 | 3.06e+12 (wall-clock 1.72 s) | teacher + cache |
| teacher-only softened KD (T_t=16, T_s=2) | 5/5 | 1.65e+12 (wall-clock 0.93 s) | teacher + cache |
| T=8 + key-frequency alignment (lambda=100) | 5/5 | 3.65e+12 (incl. +0.6%/step aux FLOPs; wall-clock 2.16 s incl. +6.3%/step) | teacher + cache + 2.14e+10 identification |

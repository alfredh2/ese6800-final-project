# Phase 1 robustness summary (3 teacher/split configurations x 10 paired students)

Config = (teacher init seed, split seed): A=(0,0) [original], B=(1,1), C=(2,2). Teacher init and split vary together; their effects are confounded. n=3 independent teacher/split configurations, so cross-configuration generalization is weakly identified.

## Teachers

| cfg | converged step (sustained 95% val) | final val acc | test acc | train FLOPs (30k steps) | train time (s) |
|---|---|---|---|---|---|
| A | 7414 | 1.0000 | 1.0000 | 4.183e+14 | 77.2 |
| B | 5900 | 1.0000 | 1.0000 | 4.183e+14 | 77.3 |
| C | 4900 | 1.0000 | 1.0000 | 4.183e+14 | 76.8 |

## Convergence reliability and speed (steps to sustained 95% val acc; cap 30,000)

| cfg | sup converged | KD converged | KD earlier / later / tie | sup mean/median step (converged only) | KD mean/median step (converged only) | RMST sup | RMST KD | RMST diff (sup-KD) [95% paired bootstrap CI] | rel. reduction [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| A | 6/10 | 10/10 | 8 / 2 / 0 | 16658 / 15000 | 15630 / 15550 | 21995 | 15630 | 6365 [1380, 11220] | 28.9% [7.7%, 45.1%] |
| B | 7/10 | 9/10 | 7 / 2 / 1 | 19729 / 21900 | 16589 / 16500 | 22810 | 17930 | 4880 [-985, 10185] | 21.4% [-5.1%, 40.5%] |
| C | 10/10 | 10/10 | 6 / 4 / 0 | 11580 / 8400 | 10310 / 10200 | 11580 | 10310 | 1270 [-3260, 6060] | 11.0% [-43.9%, 36.9%] |
| ALL 30 (pair-level bootstrap) | 23/30 | 29/30 | 21 / 8 / 1 | 15385 / 15800 | 14093 / 13000 | 18795 | 14623 | 4172 [1112, 7188] | 22.2% [6.9%, 34.1%] |

Hierarchical bootstrap over ALL (resample the 3 configs, then pairs): RMST diff 95% CI [313, 7980], relative reduction 95% CI [2.4%, 35.0%]. With only 3 clusters this is coarse and mainly shows the intervals are wide once configuration-level variability is respected.

Mean/median step columns exclude non-converged runs and are therefore biased low (more so for supervised, which censors more); RMST (mean of min(step, 30,000)) treats non-converged runs as lasting at least the cap, so RMST differences are lower bounds on the true advantage when KD is better and the censoring is on the supervised side.

## Non-converged runs

A/100/supervised, A/101/supervised, A/102/supervised, A/106/supervised, B/102/supervised, B/102/kd, B/103/supervised, B/105/supervised

## Compute accounting (analytic matmul FLOPs and measured training wall-clock; restricted at the 30k cap)

Student FLOPs/step are identical across conditions; KD adds loss arithmetic that is not in the FLOP count but is in wall-clock. Non-converged runs are charged the full 30k steps, so savings are lower bounds.

| scope | sup FLOPs RMST | KD FLOPs RMST | marginal FLOP saving | marginal wall-clock saving | teacher train FLOPs (30k) | teacher FLOPs to its own conv | cache FLOPs | single-student fully-accounted cost ratio (KD+cache+teacher)/sup | break-even students, teacher 30k (formula / verified) | break-even, teacher stopped at conv | break-even by wall-clock |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A | 7.879e+13 | 5.599e+13 | 28.9% | 24.5% | 4.183e+14 | 1.034e+14 | 4.65e+09 | 6.0x | 18.3 / 19 | 4.5 / 5 | 6.7 / 7 |
| B | 8.171e+13 | 6.423e+13 | 21.4% | 16.4% | 4.183e+14 | 8.226e+13 | 4.65e+09 | 5.9x | 23.9 / 24 | 4.7 / 5 | 9.5 / 10 |
| C | 4.148e+13 | 3.693e+13 | 11.0% | 5.1% | 4.183e+14 | 6.832e+13 | 4.65e+09 | 11.0x | 92.0 / 93 | 15.0 / 16 | 60.4 / 61 |
| ALL | 6.733e+13 | 5.238e+13 | 22.2% | 17.2% | 4.183e+14 | 8.465e+13 | 4.65e+09 | 7.0x | 28.0 / 29 | 5.7 / 6 | 11.1 / 12 |

Break-even = smallest N such that teacher cost + N*(KD student + cache) < N*(supervised student); the verified integer is found by brute-force search and equals ceil(formula) (the inequality is strict). One teacher is assumed shared by all N students on the same split.

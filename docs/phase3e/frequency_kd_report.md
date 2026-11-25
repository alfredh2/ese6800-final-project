# Teacher-frequency-guided KD: loss definition, interpretation, and pilot

**Status: exploratory pilot, five Phase 3A pilot pairs (A/100, A/104, A/103, B/102, C/105), single deterministic runs per cell. Result: negative.**
Auxiliary key-frequency alignment did not speed up KD at T = 8, was beaten by a gradient-matched random-frequency control, and costs extra compute.
A larger confirmatory experiment is not justified. Branch `feat/teacher-frequency-guided-kd`; protocol frozen before any aligned student was trained
(`pilot_protocol.json`, commit `c50f418`). Full table: `pilot_summary.md`; figure `pilot.png`; data in this directory.
Reproduce: `scripts/{freq_prepare,check_freq_equivalence,run_freq_pilot,bench_freq_overhead,analyze_freq_pilot}.py`, then `export_phase3e_results.sh`.

## 1. The intervention
`L_total = L_KD + λ L_freq`, with `L_KD = (1−α)·CE + α·T²·KL` (α = 0.5, student T = 8). For a teacher's key frequency set S (Phase 2 rule; A {5,8,44,50},
B {11,16,26}, C {5,10,14,53}), let Φ ∈ R^{2|S|×n} be the unit cos/sin(2πw(a+b)/p) directions of the p×p grid restricted to the n training rows, and
let s, t be row-centered student/teacher logits (centering makes it invariant to the per-row shift, like softmax). Then

    L_freq = ‖Φ s − Φ t‖²_F / ‖Φ t‖²_F

the squared error of the student's key-frequency Fourier coefficients relative to the teacher's key energy: 0 = matched, 1 = student has no key component, so
λ weighs a dimensionless fraction. Only training rows enter; Φ t is cached once from the same cached teacher logits KD uses (`src/freq_loss.py`).
The random control uses an equal-size random non-key set (the Phase 3A sets) with the *same* normalizer, so its scale is comparable.

## 2. Mathematical interpretation (is it new? no)
- On the full grid Φᵀ Φ is the orthogonal projector P_S onto the key components, so `‖Φt‖² · L_freq = ‖P_S(s − t)‖²`: **squared-error logit matching restricted to the
  key subspace**. With the KD term in its large-T limit (logit matching, tested in Phase 3A), `L_KD + λ L_freq` is logit matching with anisotropic weights (upweighting the
  key subspace), not a new teacher signal. At T = 8 it is KL matching of softened distributions plus that weighting.
- Against ordinary logit matching on the filtered (key-only) target of Phase 3A: `‖s − P t‖² = ‖P(s−t)‖² + ‖(I−P)s‖²`. The frequency loss equals filtered-target
  matching *minus* the penalty that pushes the student's non-key part to zero. It is strictly less restrictive but contains no extra information.
- The teacher's key subspace carries 97.7% to 99.2% of its centered logit energy (full grid), so filtered targets are nearly the full logits.
  **Hence the loss adds no teacher information beyond the logits KD already uses**; any benefit would have to come from reweighting by subspace, which the controls test.
- Checked numerically on the real teachers and their Phase 1 KD/supervised students (`equivalence.json`): the identity holds to 1e-16; the training-row loss estimates
  the full-grid key error (A: 0.0416 vs 0.0409, B: 0.355 vs 0.388, C: 0.00027 vs 0.00027 for KD students). On training rows Φ Φᵀ has eigenvalues 0.28 to 0.32 (≈ the 30%
  sampling fraction, near-orthogonal), so the training-row version is a faithful but noisy projector. Tests: `tests/test_freq_loss.py` (projector, equivalence, decomposition,
  invariances, analytic gradient lying in the key subspace, end-to-end gradient flow and FLOP accounting).

## 3. Compute overhead
| item | cost |
|---|---|
| key-frequency identification (one-off per teacher; Phase 2 rule) | ≈ 2.1e10 FLOPs, 0.004 to 0.16 s (teacher training is 4.18e14 FLOPs) |
| caching Φ t (one-off) | 5 to 7e6 FLOPs |
| auxiliary term per step (forward + backward, 4·m·n·p) | 1.0 to 1.4e7 FLOPs, ≈ 0.6% of a student step (≈ 2.2e9) |
| clean wall-clock per step, T=8 KD vs + alignment | 2.00 ms vs 2.13 ms (+6.3%; many small float64 kernels) |

Overhead is negligible in FLOPs and small in time; the outcome depends on convergence steps.

## 4. Pilot
Identical initialization, split, optimizer and budget within a pair; α = 0.5; dense evaluation every 25 steps to step 1,000; runs stopped 3,000 steps after the 95% target is
held. Reused baselines (identical config): supervised, KD T = 8, teacher-only T_t = 16 (T_s = 2). New: key alignment λ ∈ {100, 300, 1000} (initial gradient ratio to KD of
about 0.1 to 0.4, 0.3 to 1.1, 1 to 3.7), the random control with the same λ gradient-matched at initialization per pair (factors 21 to 33), and three 3e-6 logit-noise replicates of T = 8.

| condition | A/100 | A/104 | A/103 | B/102 | C/105 | converged | RMST | student FLOPs to conv. | clean wall-clock (s) |
|---|---|---|---|---|---|---|---|---|---|
| supervised | NC | 15800 | 8250 | NC | 6800 | 3/5 | 18170 | 6.5e13 | 36.4 |
| KD T = 8 | 1200 | 575 | 850 | 1250 | 400 | 5/5 | 855 | 3.1e12 | 1.71 |
| teacher-only T_t = 16 | 450 | 475 | 600 | 475 | 300 | 5/5 | 460 | 1.7e12 | 0.92 |
| **T = 8 + key alignment, λ = 100** | 1200 | 800 | 1600 | 975 | 500 | 5/5 | 1015 | 3.7e12 | 2.16 |
| T = 8 + key alignment, λ = 300 | 2200 | 975 | 1800 | 1500 | 642 | 5/5 | 1423 | 5.1e12 | 3.03 |
| T = 8 + key alignment, λ = 1000 | 8900 | 9700 | 1800 | 6400 | 9100 | 5/5 | 7180 | 2.6e13 | 15.3 |
| T = 8 + random alignment, λ = 100 (matched) | 650 | 750 | 725 | 750 | 300 | 5/5 | 635 | 2.3e12 | 1.35 |
| T = 8 + random alignment, λ = 300 | 1085 | 600 | 750 | 900 | 450 | 5/5 | 757 | 2.7e12 | 1.61 |
| T = 8 + random alignment, λ = 1000 | 1400 | 675 | 1500 | 1700 | 650 | 5/5 | 1185 | 4.3e12 | 2.53 |
| T = 8, logit noise (3 replicates) | 1200 ×3 | 550 to 600 | 800 to 850 | 1500 to 1700 | 400 ×3 | 5/5 | 905 to 930 | | |

All runs reached ≈ 1.00 final validation accuracy except λ = 300 key (A/100 0.99, C/105 0.98) and two others at 0.97 to 0.99; key runs at λ = 100 dipped below 95% after first
reaching it in 2/5 pairs (λ = 300: 1/5; baseline: 0/5). No run failed to converge among the aligned/KD conditions. The T = 8 noise floor is up to 450 steps (B/102: 1,250 vs 1,500 to 1,700), median 25.
Frozen λ by the pre-specified rule (lowest key RMST over the five pairs): **100**, the lowest grid value, so the grid's lower edge is the best; the trend with λ is monotone harm.
The auxiliary/KD gradient ratio stays 0.3 to 0.8 (key) during the first 1,000 steps, so the term is not negligible.

## 5. Assessment (pre-specified criteria)
1. Key alignment vs tuned KD T = 8: faster in **0/5** pairs beyond the noise floor (slower in 1/5); RMST 1015 vs 855. Not met.
2. Key vs the gradient-matched random control: the random control is faster in 2/5 pairs beyond the noise floor, the key never; at λ = 1000 random is faster in 4/5. Not met.
3. Versus teacher-only softening (T_t = 16): worse in 3/5 beyond noise, never better.
4. Compute: the +19% student FLOPs (3.65e12 vs 3.06e12 at λ = 100) and +26% clean wall-clock to convergence mean the term does not pay for itself; identification cost (2e10 FLOPs) is irrelevant next to that.

**Conclusion:** key-frequency guidance gives no measurable advantage over temperature-tuned or teacher-only softened KD. This is consistent with the Phase 2 and 3A findings: KD already transfers
the key frequencies, and the teacher's logits are almost entirely key-frequency content, so re-supervising them adds weight, not information.

**Unexpected, post-hoc and not tested further:** the random-frequency control converged faster than T = 8 in 4/5 pairs (RMST 635 vs 855; 2 pairs beyond the noise floor). Its target coefficients are ≈ 0,
so it acts as a penalty on student power at four non-key frequencies, i.e. a non-key suppression regularizer, not teacher-frequency guidance. This could be a generic regularization effect and needs its own controls before any claim.

## 6. Limitations and next steps
Five outcome-selected pairs already used for temperature screening; single runs; λ grid at 0.1 to 3.7 of the KD gradient only (λ below 100 would approach the baseline, so no improvement is expected from it,
though lower values were not run); one alignment form (coefficient MSE on training rows); T = 8 only. Not launched: the 30-pair evaluation.
If the project proceeds regardless, the evaluation that the evidence supports is the baseline ladder on the 25 unseen pairs (supervised, T = 8, teacher-only T_t = 16, optionally one
noise replicate), reporting convergence reliability, RMST, student FLOPs/wall-clock, teacher training and cached inference, and amortization (teacher ≈ 4.18e14 FLOPs; break-even ≈ 7 students versus
supervised at ≈ 6.5e13 FLOPs each, essentially unchanged for T = 8 at 3.1e12 or T_t = 16 at 1.7e12), with the five pilot pairs reported separately. The frequency-alignment arm
would be reported there only as a pre-registered negative-control result.

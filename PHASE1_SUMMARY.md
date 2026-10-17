# Phase 1 Summary: Logit KD vs. Supervised Training on Modular Addition

Final summary of Phase 1 (baseline training dynamics). Phase 1 is complete; no further baseline training is planned before Phase 2.

## Setup
- Task: (a + b) mod 113, one-layer transformer without LayerNorm or biases. Teacher d_model 128 / d_mlp 512; student d_model 64 / d_mlp 256.
- Three teacher/split configurations (teacher init and dataset split vary together): A = (0, 0), B = (1, 1), C = (2, 2). Each has 10 paired supervised/KD students (init seeds 100–109), each pair from identical initial weights.
- Hyperparameters were fixed and never tuned: AdamW, lr 1e-3, weight decay 1.0, full batch, 30,000 steps; KD with T = 2, α = 0.5 and cached teacher logits.
- All three teachers reached sustained 95% validation accuracy (steps 7,414 / 5,900 / 4,900) and 1.0 test accuracy.

## Findings
1. **Reliability:** KD converged to sustained 95% validation accuracy in **29/30** runs; supervised training converged in **23/30**.
2. **Pairwise timing:** KD reached 95% earlier in **21/30** paired comparisons (later in 8, one tie where both runs failed to converge).
3. **Restricted mean convergence time (RMST, 30,000-step cap)** was lower with KD in **all three** configurations (A 21,995 → 15,630; B 22,810 → 17,930; C 11,580 → 10,310 steps). Pooled, this is a **22.2% marginal student-FLOP reduction** under the cap (A 28.9%, B 21.4%, C 11.0%).
4. **Where it helped:** the advantage was largest in the configurations where supervised students most often failed to generalize within the budget (supervised non-convergence: A 4/10, B 3/10, C 0/10; KD advantage 28.9% / 21.4% / 11.0%). This is consistent with KD mainly rescuing stalled runs, not uniformly speeding up the generalization transition. With three configurations this is an observation, not an established relationship.
5. **Compute:** marginal student savings are real, but the teacher (4.18e14 FLOPs) costs about 6–11× one supervised student. KD only pays off in total cost when one teacher is shared by roughly 29 students (pooled, teacher charged at 30k steps), or about 6 if the teacher is stopped at its own convergence.

## What we do NOT claim
- **We do not claim that KD accelerates circuit formation.** No circuits have been measured. All Phase 1 results concern validation accuracy and loss only; whether KD speeds, skips or changes the mechanism of circuit formation is a Phase 2 question.
- We do not claim KD is uniformly faster: it was slower in 8/30 pairs (4/10 in config C), and one KD run (B/102) also failed to converge.

## Limitations
- **Few independent configurations:** only three teacher/split configurations, with teacher init and split confounded. Pooled pair-level bootstrap intervals treat the 30 pairs as independent, which is optimistic; the configuration-level hierarchical bootstrap gives a wider interval ([313, 7,980] steps for the RMST difference). Per-configuration intervals for B and C include zero. Statistical significance should not be overstated.
- **Right-censoring:** 7 supervised and 1 KD runs did not converge within 30,000 steps. RMST treats them as lasting at least the cap, so reported RMST differences and savings are lower bounds on the true effect. Means and medians over converged runs only are biased and are not used for comparison.
- **Untuned optimization:** lr, weight decay, batch size, T and α were not tuned for either condition. Weight decay in particular strongly controls grokking time, so KD may partly substitute for better regularization; a tuned supervised baseline could narrow the gap. The α = 0.5 label CE term also means teacher signal and extra regularization are not separated.
- **Measurement:** FLOPs are analytic matmul counts and exclude KD loss arithmetic; wall-clock times come from sequential runs on one GPU. Split-level, teacher-seed-level and student-seed-level variance are not separately identified.
- **Reference fidelity:** architecture and optimizer follow the TransformerLens Grokking_Demo notebook; the original Colab was not accessible, and split scheme (30/10/60, numpy) and initialization differ (see README).

## Figures and tables (tracked in `docs/phase1/`)
- All 30 paired comparisons: [`docs/phase1/all_pairs.md`](docs/phase1/all_pairs.md) (CSV alongside); full statistics and compute/break-even tables: [`docs/phase1/summary.md`](docs/phase1/summary.md).

![Validation accuracy by configuration](docs/phase1/aggregate_curves_by_config.png)

![Restricted mean time, speedup CI and reliability by configuration](docs/phase1/config_comparison.png)

![All 30 pairs](docs/phase1/paired_steps_all.png)

Teacher curves: [A](docs/phase1/teachers/teacher_A_curves.png), [B](docs/phase1/teachers/teacher_B_curves.png), [C](docs/phase1/teachers/teacher_C_curves.png). Earlier pilot results (single init-seed pair, 10-seed config-A analysis) are in `docs/phase1/pilot/`.

Refresh these copies after any rerun with `scripts/export_phase1_results.sh`.

## Artifacts
`results/phase1_robustness/` (source of the tracked `docs/phase1/` copies), `results/seeds/` (config A details), `PROGRESS.md` (running log). `results/` is gitignored; regenerate with `scripts/run_teacher.py`, `scripts/run_seeds.py`, `scripts/aggregate_configs.py`.

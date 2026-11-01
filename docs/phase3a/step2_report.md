# Phase 3A Steps 1–2: KD-pipeline audit and the temperature / softness / gradient-scale study

Exploratory, five pilot pairs (A/100, A/104, A/103, B/102, C/105), one deterministic run per cell, α = 0.5, 30,000-step budget, same initializations/splits/teachers as before. Nothing here is confirmatory; the frozen conditions proposed at the end are for the 30-pair test. Details: [`audit/kd_pipeline_audit.md`](audit/kd_pipeline_audit.md), [`step2/step2_summary.md`](step2/step2_summary.md), figures in `step2/`.

## Step 1: audit: the 2,400-step discrepancy is numerical sensitivity, not a bug
- **Inputs are identical.** Row order, labels, tokens, checkpoint weights (bitwise equal), eval mode, dtype and the objective (`kd_loss`, α = 0.5, T = 2, T² = 4, float64 losses) are the same in both pipelines; there is no dropout or normalization layer.
- **Targets differ only at float32 rounding level.** Original-vs-grid teacher logits differ by at most 2.3e-5 (rms 2.9e-6, logit magnitude up to 59); evaluating the *same* rows in batches of 500 in the *same* code path differs just as much (3.8e-5), because CUDA matmul reduction order depends on batch shape. The saved `full.pt` equals the recomputed grid logits bitwise.
- **Single-step quantities agree** (loss 2e-10, gradient relative l2 1.4e-7, parameters after one AdamW step 3.9e-7), but the trajectories diverge fast: parameter difference ≈ 0.07 after 100 steps and 1.6 after 6,000, while two runs of the *same* pipeline are bitwise identical (training is deterministic).
- **Reproducibility runs (4 pairs, T = 2).** Re-running the original pipeline reproduces the stored result exactly (9,700 / 17,500 / 6,400 / 26,600 steps). Perturbing the targets at the measured discrepancy (σ = 3e-6 noise, or different batch shapes) changes steps to 95% by 1,300 (C/105), 2,800 (A/104), 3,100 (A/103) and 4,600 steps (A/100, where 3 of the 7 perturbed variants fail to converge within 30,000), i.e. as large as the 2,400-step differences observed. **Verdict:** legitimate sensitivity of grokking dynamics to floating-point noise (Adam amplifies 1e-7 gradient differences), not an implementation discrepancy. Practical consequence: in slow regimes (≳ 5,000 steps) differences below ~15% or ~3,000 steps are not interpretable; the fast regimes below (300–1,500 steps) are far outside this noise.

## Step 2: what produces the fast convergence?
**Equivalences used** (unit-tested): scaling the teacher logits by c at student temperature T_s is *exactly* teacher-only temperature T_t = T_s/c, so the pilot's procedure and a teacher-only temperature are one condition (the pilot corresponds to T_t ≈ 14–23; no redundant run was made); conventional KD at temperature T is T_s = T_t = T, which is different (the student's logits are tempered too); softmax(c·onehot) is a label-smoothing target. The KD logit gradient is α·λ·T_s·(p_s − p_t), so the T² factor makes conventional KD gradients roughly T-independent at large T (logit-matching limit).

Steps to sustained 95% validation accuracy (all evals ≥ 0.95 over ≥ 400 steps; NC = not converged in 30,000):
| condition | A/100 | A/104 | A/103 | B/102 | C/105 | converged | median |
|---|---|---|---|---|---|---|---|
| supervised | NC | 15,800 | 8,250 | NC | 6,800 | 3/5 | 8,250 |
| conventional KD T = 2 (the standard setting) | 29,000 | 8,100 | 16,250 | NC | 6,000 | 4/5 | 12,175 |
| conventional KD T = 4 | 9,900 | 3,500 | 6,900 | 8,750 | 1,539 | 5/5 | 6,900 |
| **conventional KD T = 8** | 1,200 | 575 | 850 | 1,250 | 400 | 5/5 | **850** |
| conventional KD T = 16 | 1,539 | 1,400 | 1,200 | 319 | 800 | 5/5 | 1,200 |
| conventional KD T = 32 / 64 | 2,500 / 2,400 | 1,800 / 2,000 | 1,300 / 1,400 | 375 / 500 | 1,300 / 950 | 5/5 | 1,300 / 1,400 |
| teacher-only T_t = 4 / 8 | 7,400 / 475 | 1,900 / 450 | 3,800 / 750 | 8,200 / 575 | 1,250 / 300 | 5/5 | 3,800 / **475** |
| **teacher-only T_t = 16** (T_s = 2) | 450 | 475 | 600 | 475 | 300 | 5/5 | **475** |
| teacher-only T_t = 32 / 64 | 850 / 3,600 | 525 / 1,400 | 1,085 / 5,750 | 425 / 775 | 525 / 2,250 | 5/5 | 525 / 2,250 |
| pilot-equivalent (T_t = 2/c, re-run with training-row logits only) | 475 | 425 | 550 | 475 | 300 | 5/5 | 475 (pilot: 500 / 453 / 600 / 500 / 300) |
| std T = 2 with λ = 10 (gradient ×6.5) | 25,600 | 12,700 | 19,400 | 27,400 | 6,600 | 5/5 | 19,400 |
| std T = 2 with λ matched down to the soft target (0.14–0.23) | 25,900 | 7,700 | 13,100 | 19,200 | 4,250 | 5/5 | 13,100 |
| soft (T_t = 16) with λ = 0.1 | 6,800 | 3,600 | 4,700 | 5,200 | 1,750 | 5/5 | 4,700 |
| soft (T_t = 16) with λ matched up to the standard target (4.4–7.0) / λ = 10 | 539 | 625 | 575 | 675 / 700 | 350 | 5/5 | 575 |
| label smoothing, entropy-matched to T_t = 16 | NC (0.26) | NC (0.44) | 18,500 | NC (0.13) | NC (0.95) | 1/5 | 18,500 |
Convergence is U-shaped in target entropy (figure `step2/steps_vs_target_entropy.png`); target entropies: T_t = 2 → ≈ 0.01 nats, 8 → 2.1–2.7, 16 → 3.4–4.0, 64 → 4.6 (the pilot's ≈ 3.7–4.2 lies between T_t = 16 and 32).

### Answers
1. **Can ordinary KD temperature tuning reproduce the 300–600-step convergence? Largely, yes.** Conventional KD at T = 8–16 converges in 5/5 pairs in 319–1,539 steps (median 850–1,200), ~10–20× faster than supervised training or standard T = 2 KD, with about 2 s of student training (clean wall-clock). It does not reach the pilot's 300–600 steps: the best conventional setting (T = 8, median 850; RMST 855) is ~1.8× slower than teacher-only softening (T_t = 8–32 at T_s = 2: median 475–525; RMST 460–680) and shows brief regressions below 95% in 1/5 runs for T ≥ 16 (teacher-only softening had none). So the effect is a generic temperature/softness effect, not specific to the pilot's entropy-matching procedure, and the pilot's parameterization is a particularly effective way to realize it.
2. **Softness, not gradient scaling, is the dominant factor.** At the standard T = 2 targets (almost one-hot) neither a 6.5× larger KD gradient (λ = 10: median 19,400) nor a matched-down one (13,100) helps; soft targets stay fast for λ from 1 to ~10 (475–575) and slow down only when the KD term is scaled to 0.1 (4,700). Initial gradients are nearly identical across conditions (norm within ~20% of the supervised-CE gradient, cosine 0.98–0.99 with it at T_s = 2; 0.69–0.92 for conventional T ≥ 8), so the differences arise later in training, not from the first-step gradient magnitude.
3. **The result needs the teacher's structured soft probabilities.** Label smoothing matched to the same entropy (and the pilot's soft one-hot) converges in only 1/5 pairs; teacher-structured targets at the same entropy converge in 5/5.
4. **The full-grid projection gives no information advantage.** All Step-2 targets use the teacher's logits on the training rows only (no grid forward, no projection), and the pilot-equivalent condition reproduces the pilot's convergence steps to within ≤ 50 steps (the pilot's key-only soft target matched the full soft target within 42 steps and never beat it).

### Compute (mean over the five pairs; analytic FLOPs, 3.58e9 per step; clean wall-clock 2.26 ms/step)
Student cost to convergence: supervised 6.5e13 FLOPs (41 s); standard T = 2 KD 6.4e13; conventional KD T = 8 3.1e12 (≈ 2 s); teacher-only T_t = 16 1.7e12 (≈ 1 s). Fully accounted (single student) all KD settings cost ≈ 4.2e14 FLOPs because the teacher's 4.18e14 dominates; the teacher pays for itself against supervised students after 7 students (T = 8 or T_t = 16; 2 students if the teacher is stopped at its own convergence step). Early-stopped runs (horizon recorded in `summary.json`) are not suitable for final-circuit measurements.

### Caveats
Five outcome-selected pairs, single runs, with the numerical noise above; the temperature grid has coarse spacing and the best values (T = 8; T_t = 8–32) were picked from this screening; all conditions use α = 0.5, one KD weight per condition, no tuning per seed. Conventional-KD runs at large T showed transient regressions below 95% in 3 of 15 runs, and the first-sustained-95% metric does not capture them. LS/one-hot controls ran to the full horizon but are 5-pair results only. Scaling the teacher logits (T_s = 2) makes the student fit small-scale logits; whether that matters beyond speed (e.g. for the learned circuit) is untested.

## Recommended frozen conditions for the 30-pair confirmatory test
Fixed now, before any further runs, with settings taken from this exploratory screening (the five pilot pairs are therefore not independent of them; report the 25 unseen pairs separately from the five):
1. supervised CE (existing runs);
2. conventional KD T = 2, α = 0.5 (existing runs; the standard baseline);
3. conventional KD T = 8 and 4. T = 16 (conventional temperature tuning; T_s = T_t, λ = 1);
5. teacher-only softening T_t = 16 at T_s = 2 (the pilot-equivalent; λ = 1);
6. label smoothing entropy-matched to the T_t = 16 target of the same configuration (teacher-structure control);
7. conventional T = 2 with λ = 10 (gradient-magnitude control);
8. T_t = 16 with the key components kept (`key_only`) and 9. with them removed (`key_removed`), both built with the Phase 3A projection on the full grid, to repeat the original frequency-content question in the regime where KD actually works;
plus one replicate per fast condition perturbed at σ = 3e-6 to measure the noise floor. Report restricted mean time to 95% (30,000 cap), convergence probability, regressions below 95%, steps, FLOPs, wall-clock and fully accounted cost, with paired comparisons within pairs and configuration-clustered intervals as in Phases 1–2; keep exploratory (pilot pairs) and confirmatory (the other 25) results separate. Conditions 1–2 and the pilot-pair cells of 3–7 already exist.

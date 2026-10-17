# Progress Report

Running log for *Interpretability-Accelerated Knowledge Distillation* (modular addition, p=113).
Newest entries at the bottom. Branch: `feat/pipeline-foundation`.

---

## 2026-10-17

**Status: Phase 1 (baseline training dynamics) complete. Phase 2 not started.**

### 1. Pipeline foundation (Steps 1–2)
- Created branch `feat/pipeline-foundation`; `.venv` with torch 2.11 (CUDA 12.8, needed for the RTX 5090), numpy, pyyaml, pytest, matplotlib, scipy (`requirements.txt`).
- Implemented: modular-addition dataset with seeded, persisted 30/10/60 train/val/test split (`src/data.py`); transparent one-layer transformer with named components and activation cache (`src/model.py`); dataclass/YAML configs with CLI overrides (`src/config.py`); full-batch AdamW training loop (`src/train.py`); evaluation, metrics logging (JSONL/CSV), sustained-threshold convergence detection, log-spaced + regular checkpointing with metadata (`src/evaluate.py`, `metrics.py`, `checkpointing.py`).
- Smoke test (2000 steps): train loss 4.74 → ~0, train acc 0.9% → 100%, val acc ~12% (memorization phase, as expected). Two same-seed runs gave bit-identical curves on GPU; checkpoint resume works. Results preserved in `results/preserved/`.

### 2. Reference comparison (Nanda et al.)
- Source used: TransformerLens `Grokking_Demo.ipynb`. The original Colab is login-gated, the arXiv appendix was unreadable, and the `neelnanda-io/Grokking` repo holds only saved runs/plots, so equality with the original is **unverified**.
- Matches: 1 layer, 4 heads, d_model 128, d_mlp 512, ReLU, no LayerNorm, `=` token id 113, AdamW lr 1e-3 / wd 1.0 / betas (0.9, 0.98), full batch.
- Differences: float64 cross-entropy added to match the reference (smoke test used fp32); split is numpy seed 0 with a 30/10/60 train/val/test split (reference: torch seed 598, 30/70, no val); our Gaussian init (reference: TransformerLens default, not inspected); no bias params at all (reference freezes biases at init); 30,000-step budget (reference 25,000). Full table in `README.md`.

### 3. Teacher (Step 3)
- Config `configs/teacher.yaml` (d_model 128, d_mlp 512), 30,000 steps, seed 0.
- **First sustained 95% val accuracy: step 7,414.** Final train/val/test accuracy 1.0/1.0/1.0. Train time 77 s, 4.18e14 analytic FLOPs. No regression after the transition. Train acc ~100% by step ~150; val near chance until ~5k.
- 350 checkpoints saved (log-spaced + every 250 steps). Plot: `results/teacher/curves.png`.

### 4. First student comparison (init seed 1)
- Added logit KD loss `(1-α)·CE + α·T²·KL(teacher‖student)` (T=2, α=0.5), teacher logits cached once on the training set, frozen teacher; `src/losses.py`, `scripts/run_students.py`, `configs/student_{supervised,kd}.yaml`.
- Students: d_model 64, d_mlp 256, 4 heads, shared saved init (`results/student_init.pt`, asserted identical).
- Result: supervised 17,900 steps vs KD 12,100 steps to sustained 95%; both final val/test acc 1.0. Student FLOPs identical (1.07e14); wall-clock 64.6 s vs 69.5 s. Teacher cached-logit cost 4.6e9 FLOPs.
- Tests (17 total): KL direction, loss composition, α=0 reduces to CE, gradients reach student not teacher, temperature gradient scale. Plot: `results/students_comparison.png`.

### 5. 10-seed paired experiment (completes Phase 1)
- Student init seeds 100–109; each pair starts from identical weights; reused teacher, split, hyperparameters, T=2, α=0.5, 30,000 steps. No tuning. Runs in `results/seeds/`; code `scripts/run_seeds.py`, `scripts/aggregate_seeds.py`.
- **4/10 supervised runs never reached 95% in 30,000 steps** (seeds 100, 101, 102, 106; val acc 0.8–4.4%, still memorizing). **KD converged in 10/10.**
- Converged pairs only (n=6, biased against KD): mean steps sup 16,658 vs KD 13,150; paired p≈0.35.
- Censored analysis (all 10 pairs, non-converged supervised set to the 30,000-step budget, i.e. a lower bound on KD's advantage): KD faster in 8/10 pairs; mean steps saved ≥ 6,365 (95% t-CI [375, 12,355]); mean per-pair relative improvement ≥ 17% (median 30%), t-CI [−19%, 54%]; ratio of means ≥ 29%; paired t p=0.040, Wilcoxon p=0.037, sign test p=0.11. KD slower in seeds 103 and 107.
- Compute: marginal student FLOPs saving ≥ 29% (FLOPs/step identical); wall-clock saving 17% on converged pairs. Fully accounted for a single student, KD costs ~7.8× supervised (teacher training 4.18e14 vs ~5.97e13 student); break-even needs ~33 students sharing one teacher.
- Outputs: `results/seeds/summary.{md,csv,json}`, `aggregate_curves.png`, `paired_steps.png`.

### Phase 1 conclusions
- KD tends to accelerate grokking and never failed to converge, but not in every pair; the evidence at n=10 is suggestive, not conclusive.
- The efficiency claim depends on amortizing teacher cost; the marginal student saving alone does not justify KD.

### Limitations / open issues
- Single teacher (seed 0) and single dataset split (seed 0); teacher-seed and split variance untested.
- 30,000-step cap censors supervised runs, so the true saving is probably underestimated.
- Weight decay / lr never tuned for either condition; KD might only be substituting for better regularization. α=0.5 label CE is kept, so teacher signal and extra regularization are not separated.
- FLOPs are analytic matmul counts and exclude KD-loss arithmetic.
- Reference init and original Colab not verified.

### Repo state
- 4 commits on `feat/pipeline-foundation` after `first commit` on `main`, no co-author trailers; latest `93cd7b2`. `results/` is gitignored (not versioned). 17 unit tests pass.

### Next (not started)
- Phase 2: Fourier embedding diagnostic, restricted/excluded loss, causal ablations; compare supervised vs KD circuit formation.
- Candidate follow-ups: multiple teacher seeds and splits, tuned-baseline control (weight decay), longer budget for censored runs.

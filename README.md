# Interpretability-Accelerated Knowledge Distillation

**Central question:** can information about the timing and extent of computational circuit formation during
training make knowledge distillation (KD) more compute-efficient? The primary goal is a training-efficiency
improvement, not just finding interpretable features. Task: modular addition `(a + b) mod 113` with a
one-layer transformer (Nanda et al. 2023 setup).

## Project phases
| Phase | Goal | Status |
|---|---|---|
| 1. Baseline training dynamics | Train a teacher and paired supervised / logit-KD students; track full trajectories and compare generalization | **Complete** ([summary](PHASE1_SUMMARY.md), [results](docs/phase1/)) |
| 2. Identify and track circuit formation | Measure Fourier circuit emergence in saved checkpoints (embedding/weight Fourier decomposition, Fourier restricted/excluded loss, causal frequency and component ablations, representational similarity); determine whether KD accelerates, skips, or changes circuit development | **In progress** (Steps 1–4 done on teacher + 5 representative pairs: [docs](docs/phase2/)) |
| 3. Interpretability-guided interventions | Based on Phase 2: (A) development-aware circuit alignment (early/middle/late/continuous/circuit-triggered), (B) interpretability-informed data scheduling, (C) development-aware progressive distillation using circuit maturity to pick teacher checkpoints | Not started |
| 4. Systems evaluation | Compare supervised, logit KD and continuous circuit distillation by FLOPs and wall-clock to a target accuracy, final accuracy, accuracy-vs-compute curves, and interpretability overhead; report marginal and fully accounted cost (teacher training, cached logits, student optimization, analysis) | Not started |

Phase 1 result in brief: KD converged in 29/30 paired runs vs 23/30 for supervised training, was earlier in 21/30
pairs, and had lower restricted mean convergence time in all three teacher/split configurations (22.2% marginal
student-FLOP reduction under the 30,000-step cap). Caveats: three independent teacher/split configurations,
right-censoring, untuned hyperparameters, and no circuits measured yet. See `PHASE1_SUMMARY.md` and the running log in
`PROGRESS.md`.

## Setup
    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # torch needs a CUDA 12.8 wheel for RTX 50-series
    .venv/bin/python -m pytest -q

## Run
    .venv/bin/python scripts/run_teacher.py configs/teacher.yaml [train.steps=2000 train.run_dir=results/smoke]

Each run dir holds `split.npz` (exact indices), `init.pt`, `run_info.json` (config, versions, device, seed),
`metrics.jsonl/.csv`, `summary.json` and `checkpoints/` (log-spaced; weights + metadata JSON).

## Reference comparison (Nanda et al. TransformerLens Grokking_Demo notebook)
Source: `TransformerLensOrg/TransformerLens/demos/Grokking_Demo.ipynb` (read verbatim). Nanda's original Colab is
login-gated and the arXiv appendix was unreadable, so equality with the original is unverified; the
`neelnanda-io/Grokking` repo only holds saved runs/plots, not training code.

| Item | Reference notebook | This repo |
|---|---|---|
| Arch | 1 layer, 4 heads, d_model 128, d_head 32, d_mlp 512, ReLU, no LayerNorm, biases frozen at init (bias params exist but untrained) | same, with no bias params at all |
| Vocab/ctx | p+1 tokens, `=` is token 113, n_ctx 3, output at last position | same |
| Optimizer | AdamW lr 1e-3, wd 1.0, betas (0.9, 0.98), full batch | same |
| Budget | 25,000 epochs, checkpoint every 100 | 30,000 steps, log-spaced + every 250 |
| Loss | float64 log-softmax at final position | float64 (added after comparison; smoke test used fp32) |
| Split | `torch.randperm`, seed 598, 30% train / 70% test (no val) | numpy permutation, seed 0, 30/10/60 train/val/test |
| Init | TransformerLens default `init_weights=True` (not inspected) | Gaussian, std 1/sqrt(d_model) for embeds/Q/K/V/in/unembed, 1/sqrt(fan_in) for W_O/W_out |

## Teacher run (configs/teacher.yaml, seed 0)
- First step of sustained 95% val accuracy (5 consecutive evals): **7414**. Final train/val/test accuracy 1.0/1.0/1.0.
- 30,000 steps took 77 s of training time on an RTX 5090. Train accuracy hit ~100% by step ~150; validation stayed
  near chance until ~5k, then jumped. No regression after the transition.

## Other deviations
- Separate `=` token (id 113) as in the reference; FLOPs are analytic matmul counts (fwd+bwd = 3x fwd).
- Test split is evaluated only once per finished run (`scripts/final_eval.py`).

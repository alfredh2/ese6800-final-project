# Reference setup and deviations

Moved from the README. Compares this repository's modular-addition setup with the reference grokking implementation.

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

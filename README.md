# Interpretability-Accelerated Knowledge Distillation

Modular addition `(a + b) mod 113` with a one-layer transformer. Current status: dataset, model,
supervised training loop, configs, tests. KD, Fourier analysis and plots are not implemented yet.

## Setup
    python3 -m venv .venv && .venv/bin/pip install -r requirements.txt   # torch needs a CUDA 12.8 wheel for RTX 50-series
    .venv/bin/python -m pytest -q

## Run
    .venv/bin/python scripts/run_teacher.py configs/teacher.yaml [train.steps=2000 train.run_dir=results/smoke]

Each run dir holds `split.npz` (exact indices), `init.pt`, `run_info.json` (config, versions, device, seed),
`metrics.jsonl/.csv`, `summary.json` and `checkpoints/` (log-spaced; weights + metadata JSON).

## Reference-setup notes / deviations
- Matches Nanda et al.: 1 layer, 4 heads, ReLU MLP, no LayerNorm, no biases, untied embeddings, AdamW
  lr 1e-3, wd 1.0, betas (0.9, 0.98), full-batch. Teacher d_model=128, d_mlp=512 (d_head=32).
- Deviations: 30/10/60 split (reference uses 30% train only); separate `=` token (id 113); init scale
  1/sqrt(fan_in) Gaussian (reference's exact init not copied); FLOPs are analytic matmul counts (fwd+bwd = 3x fwd).
- Test split is never evaluated during training.

"""Per-example student trajectories on train and validation rows (all 60 Phase 1 students; test rows never loaded).
Writes results/phase3d/traj/<cfg>_<seed>_<cond>.npz with per-checkpoint CE and correctness [n_ckpt, n_rows].
Usage: python scripts/student_trajectories.py"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from src.analysis.importance import student_trajectory
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model, run_config

ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
dev = "cuda"
os.makedirs("results/phase3d/traj", exist_ok=True)
t0 = time.time()
for c, root in ROOT.items():
    for seed in range(100, 110):
        for cond in ("supervised", "kd"):
            out = f"results/phase3d/traj/{c}_{seed}_{cond}.npz"
            if os.path.exists(out):
                continue
            run = f"{root}/seed_{seed}/{cond}"
            d = load_grid_data(run, dev); cfg = run_config(run)
            rows = torch.cat([d["train"], d["val"]])
            steps = checkpoint_steps(run)
            loader = lambda s, run=run, cfg=cfg: load_model(run, s, dev, cfg)
            ce, ok = student_trajectory(loader, steps, d["tokens"][rows], d["labels"][rows])
            np.savez_compressed(out, steps=np.array(steps), ce=ce.astype(np.float32), ok=ok, rows=rows.cpu().numpy(), n_train=len(d["train"]))
    print(c, f"{time.time()-t0:.0f}s", flush=True)

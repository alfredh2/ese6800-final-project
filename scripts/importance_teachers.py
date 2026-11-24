"""Diagnostic steps 1-2: per-example circuit importance for the three teachers (teacher-only; no student outcomes read).
Writes results/phase3d/importance_<cfg>.npz (all grid rows) and importance_teachers.json (timing/FLOPs/summary).
Usage: python scripts/importance_teachers.py"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from src.analysis.circuits import FourierGrid, grid_forward, neuron_frequency_stats, select_key_frequencies
from src.analysis.importance import circuit_importance, teacher_baselines
from src.analysis.loading import checkpoint_steps, load_grid_data, load_model
from src.model import forward_flops

TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
EXPECTED = {"A": [5, 8, 44, 50], "B": [11, 16, 26], "C": [5, 10, 14, 53]}
dev = "cuda"
os.makedirs("results/phase3d", exist_ok=True)
summ = {}
sync = torch.cuda.synchronize
for c, run in TEACHER.items():
    data = load_grid_data(run, dev); grid = FourierGrid(data["p"], dev)
    m = load_model(run, checkpoint_steps(run)[-1], dev)
    L, acts = grid_forward(m, data["tokens"], want_acts=True)
    key = select_key_frequencies(neuron_frequency_stats(acts, grid)[0]); assert key == EXPECTED[c], (c, key)
    sync(); t0 = time.perf_counter()
    imp, sets = circuit_importance(m, data, grid, key, L_base=L, n_random=20, seed=0)
    sync(); dt = time.perf_counter() - t0
    base = teacher_baselines(L, data["labels"], 1.0); base2 = teacher_baselines(L, data["labels"], 2.0)
    arrs = {k: v.cpu().numpy() for k, v in imp.items()}
    arrs.update({k: v.cpu().numpy() for k, v in base.items()}); arrs.update({k + "_T2": v.cpu().numpy() for k, v in base2.items()})
    arrs.update(labels=data["labels"].cpu().numpy(), train=data["train"].cpu().numpy(), val=data["val"].cpu().numpy())
    np.savez(f"results/phase3d/importance_{c}.npz", **arrs)
    tr = data["train"].cpu().numpy()
    q = lambda a: [float(x) for x in np.quantile(a[tr], [0, .05, .25, .5, .75, .95, 1])]
    summ[c] = dict(key=key, n_controls=len(sets), seconds=dt, flops=forward_flops(m, data["p"] ** 2) * (2 + len(sets)),
                   emb_margin_drop_q=q(arrs["emb_margin_drop"]), logit_margin_drop_q=q(arrs["logit_margin_drop"]),
                   margin_full_q=q(arrs["margin_full"]), emb_flip_rate_train=float(arrs["emb_flip"][tr].mean()),
                   embrand_flip_rate_train=float(arrs["embrand_flip_mean"][tr].mean()))
    print(c, json.dumps(summ[c], indent=1))
json.dump(summ, open("results/phase3d/importance_teachers.json", "w"), indent=1)

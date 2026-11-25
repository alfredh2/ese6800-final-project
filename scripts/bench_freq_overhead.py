"""Clean per-step wall-clock of KD (T=8) with and without the frequency-alignment term, nothing else running on the GPU.
Writes results/phase3e/bench_clean.json. Usage: python scripts/bench_freq_overhead.py"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from src.config import load_config
from src.data import build_dataset
from src.freq_loss import FreqAux, frequency_loss
from src.losses import kd_loss
from src.model import build_model
from src.train import load_teacher

dev = "cuda"
cfg = load_config("configs/student_kd.yaml", ["data.split_seed=0"])
data, _ = build_dataset(cfg.data, dev); xtr, ytr = data["train"]
teacher, _ = load_teacher("results/teacher", dev)
with torch.no_grad():
    tl = teacher(xtr)
a = torch.load("results/phase3e/aux/A_key.pt"); aux = FreqAux(a["Phi"], a["C_T"], a["norm"], a["freqs"]).to(dev)
res = {}
for name, lam in (("kd_T8", 0.0), ("kd_T8_plus_freq", 100.0)):
    ts = []
    for rep in range(5):
        model = build_model(cfg.model, 113).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
        for i in range(450):
            if i == 50:
                torch.cuda.synchronize(); t0 = time.perf_counter()
            lg = model(xtr)
            loss, _, _ = kd_loss(lg, tl, ytr, 0.5, 8.0)
            if lam:
                loss = loss + lam * frequency_loss(lg, aux)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) / 400)
    res[name] = dict(ms_per_step_median=1000 * float(np.median(ts)), ms_per_step_all=[1000 * t for t in ts])
res["overhead_fraction"] = res["kd_T8_plus_freq"]["ms_per_step_median"] / res["kd_T8"]["ms_per_step_median"] - 1
json.dump(res, open("results/phase3e/bench_clean.json", "w"), indent=1); print(json.dumps(res))

"""Clean per-step wall-clock (nothing else on the GPU) of the supervised student, cached-logit KD student (any temperature: identical cost) and the
teacher. Writes results/ladder/bench_clean.json. Usage: python scripts/bench_ladder.py"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, torch
from src.config import load_config
from src.data import build_dataset
from src.losses import kd_loss
from src.model import build_model
from src.train import load_teacher

dev = "cuda"
cfg = load_config("configs/student_kd.yaml", ["data.split_seed=0"])
data, _ = build_dataset(cfg.data, dev); xtr, ytr = data["train"]
teacher, _ = load_teacher("results/teacher", dev)
with torch.no_grad():
    tl = teacher(xtr)
tcfg = load_config("configs/teacher.yaml", [])
tdata, _ = build_dataset(tcfg.data, dev); ttr, tytr = tdata["train"]


def bench(mcfg, x, y, loss_fn):
    ts = []
    for rep in range(5):
        m = build_model(mcfg, 113).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1.0, betas=(0.9, 0.98))
        for i in range(450):
            if i == 50:
                torch.cuda.synchronize(); t0 = time.perf_counter()
            loss = loss_fn(m(x), y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize(); ts.append((time.perf_counter() - t0) / 400)
    return 1000 * float(np.median(ts))


res = {"supervised_student": bench(cfg.model, xtr, ytr, lambda lg, y: torch.nn.functional.cross_entropy(lg, y)),
       "kd_student": bench(cfg.model, xtr, ytr, lambda lg, y: kd_loss(lg, tl, y, 0.5, 8.0)[0]),
       "teacher": bench(tcfg.model, ttr, tytr, lambda lg, y: torch.nn.functional.cross_entropy(lg, y))}
res = {"ms_per_step_median": res}
json.dump(res, open("results/ladder/bench_clean.json", "w"), indent=1); print(json.dumps(res))

"""Step 1 reproducibility experiments: is the ~1e3-step spread between nominally identical KD runs a bug or numerical sensitivity?
For each pair: (a) re-run the ORIGINAL pipeline unchanged (determinism), (b) teacher logits computed with a different batch shape
(float32 kernel reduction order differs), (c) the original logits plus Gaussian noise at the measured discrepancy level (rms 3e-6),
all through the same cached-logit KD training (T=2, alpha=0.5, same init/split). Early-stopped 1,500 steps after the 95% target is held.
Usage: python scripts/run_audit_repro.py [A:104 ...]"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.config import load_config
from src.data import build_dataset
from src.train import load_teacher, train

PAIRS = ["A:104", "A:103", "C:105", "A:100"]
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
SPLIT = {"A": 0, "B": 1, "C": 2}
NOISE_SIGMA = 3e-6        # measured rms discrepancy between the two teacher-logit computations (audit_kd_pipelines.py)
dev = "cuda"

for spec in (sys.argv[1:] or PAIRS):
    c, seed = spec.split(":"); seed = int(seed)
    base = f"results/phase3a/audit/runs/{c}_{seed}"
    mk = lambda extra: load_config("configs/student_kd.yaml", [f"model.init_seed={seed}", f"train.seed={seed}", f"data.split_seed={SPLIT[c]}", f"train.init_path={ROOT[c]}/seed_{seed}/init.pt",
                                                                f"train.teacher_run_dir={TEACHER[c]}", "train.early_stop_after=1500", *extra])
    data, _ = build_dataset(mk([]).data, dev); xtr = data["train"][0]
    teacher, _ = load_teacher(TEACHER[c], dev)
    with torch.no_grad():
        t0 = teacher(xtr)
        variants = {"chunk500": torch.cat([teacher(xtr[i:i + 500]) for i in range(0, len(xtr), 500)]),
                    "chunk1000": torch.cat([teacher(xtr[i:i + 1000]) for i in range(0, len(xtr), 1000)])}
    for k in range(4):
        g = torch.Generator(device=dev).manual_seed(1000 + k)
        variants[f"noise{k}"] = t0 + NOISE_SIGMA * torch.randn(t0.shape, generator=g, device=dev)
    os.makedirs(f"results/phase3a/audit/targets/{c}_{seed}", exist_ok=True)
    runs = [("orig_rerun", [f"train.run_dir={base}/orig_rerun"])]
    for name, tl in variants.items():
        path = f"results/phase3a/audit/targets/{c}_{seed}/{name}.pt"; torch.save(tl.cpu(), path)
        runs.append((name, [f"train.run_dir={base}/{name}", f"train.teacher_logits_path={path}"]))
    for name, extra in runs:
        if os.path.exists(f"{base}/{name}/summary.json"):
            continue
        _, _, summ = train(mk(extra))
        print(spec, name, "converged at", summ["first_sustained_step_by_window"], "horizon", summ["horizon_steps"], flush=True)

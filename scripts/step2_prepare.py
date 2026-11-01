"""Step 2 preparation: build the frozen condition registry per configuration (teacher training-row logits only) and save it.
Outputs results/phase3a/step2/conditions_{A,B,C}.json and label-smoothing target logits."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.analysis.kd_conditions import build_conditions
from src.config import load_config
from src.data import build_dataset
from src.train import load_teacher

TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
SPLIT = {"A": 0, "B": 1, "C": 2}
os.makedirs("results/phase3a/step2", exist_ok=True)
for c in "ABC":
    cfg = load_config("configs/student_kd.yaml", [f"data.split_seed={SPLIT[c]}"])
    data, _ = build_dataset(cfg.data, "cuda"); xtr, ytr = data["train"]
    teacher, _ = load_teacher(TEACHER[c], "cuda")
    with torch.no_grad():
        t = teacher(xtr)                                   # training rows only: no grid forward, no validation/test rows
    C, ls_t = build_conditions(t.double(), ytr, c)
    torch.save(ls_t.float().cpu(), f"results/phase3a/step2/ls_logits_{c}.pt")
    json.dump(C, open(f"results/phase3a/step2/conditions_{c}.json", "w"), indent=1)
    print(c, {k: (round(v["entropy"], 3) if v.get("entropy") is not None else None) for k, v in C.items()})
    print("   lambda (matched):", {k: round(v["kd_weight"], 4) for k, v in C.items() if v["family"] == "gc"}, "ls eps", round(C["ls_matched_tonly16"]["ls_eps"], 4))

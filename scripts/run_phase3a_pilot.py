"""Phase 3A pilot: train KD students on frozen (filtered) teacher targets from the pair's saved initialization.
Usage: python scripts/run_phase3a_pilot.py [A:100 ...]   (default: the five pilot pairs; skips finished runs)"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.config import load_config
from src.train import train

PAIRS = ["A:100", "A:104", "A:103", "B:102", "C:105"]
VARIANTS = ["full_grid", "key_only", "key_removed", "rand_removed", "rand_only", "scaled_to_key_removed", "onehot_matched_full"]
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
SPLIT = {"A": 0, "B": 1, "C": 2}


def target_file(cfg, seed, variant):
    # 'full_grid' is the unfiltered teacher logits obtained through the same grid pipeline
    return f"results/phase3a/targets/{cfg}_{seed}/{'full' if variant == 'full_grid' else variant}.pt"


POSTHOC = ["onehot_matched_key_removed", "key_only_matched_key_removed"]   # added after viewing the pilot (see protocol amendment 2)
args = sys.argv[1:]
if args and args[0] == "--posthoc":
    VARIANTS = POSTHOC; args = args[1:]
for spec in (args or PAIRS):
    cfg_name, seed = spec.split(":"); seed = int(seed)
    base = f"{ROOT[cfg_name]}/seed_{seed}"
    for v in VARIANTS:
        run = f"results/phase3a/runs/{cfg_name}_{seed}/{v}"
        if os.path.exists(f"{run}/summary.json"):
            continue
        cfg = load_config("configs/student_kd.yaml", [f"model.init_seed={seed}", f"train.seed={seed}", f"data.split_seed={SPLIT[cfg_name]}",
                                                       f"train.run_dir={run}", f"train.init_path={base}/init.pt", f"train.teacher_run_dir={TEACHER[cfg_name]}",
                                                       f"train.teacher_logits_path={target_file(cfg_name, seed, v)}"])
        _, _, summ = train(cfg)
        a = torch.load(f"{run}/init.pt")["model"]; b = torch.load(f"{base}/kd/init.pt")["model"]
        assert all(torch.equal(a[k], b[k]) for k in a), f"{spec}/{v}: initialization differs from the reused KD run"
        print(spec, v, "converged at", summ["first_sustained_step"], "final val acc", round(summ["final"]["val_acc"], 4), flush=True)

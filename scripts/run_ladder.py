"""Baseline-ladder confirmation: conventional KD T=8 and teacher-only softened KD (T_teacher=16, T_student=2) on the 25 pairs NOT used in the
Phase 3A/3E pilots (seeds 100-109 in each of three teacher/split configurations, minus the five pilot pairs). Same teacher, split, student
initialization (asserted against the reused pair), optimizer, dense evaluation and early-stop rule as the Phase 3A step-2 runs; conditions are the frozen
step-2 ones (alpha 0.5). Supervised and T=2 KD runs are reused from Phase 1. Usage: python scripts/run_ladder.py [A:101 ...]"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.config import load_config
from src.train import train

PILOT = {"A:100", "A:104", "A:103", "B:102", "C:105"}
ALL = [f"{c}:{s}" for c in "ABC" for s in range(100, 110)]
PAIRS = [p for p in ALL if p not in PILOT]
assert len(PAIRS) == 25
CONDS = {"std_T8": dict(kd_temperature=8.0, kd_teacher_temperature=0.0), "tonly_T16": dict(kd_temperature=2.0, kd_teacher_temperature=16.0)}
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
SPLIT = {"A": 0, "B": 1, "C": 2}
if __name__ == "__main__":
    pairs = sys.argv[1:] or PAIRS
    for spec in pairs:
        assert spec not in PILOT
        c, seed = spec.split(":"); seed = int(seed)
        for name, cd in CONDS.items():
            run = f"results/ladder/runs/{c}_{seed}/{name}"
            if os.path.exists(f"{run}/summary.json"):
                continue
            ov = [f"model.init_seed={seed}", f"train.seed={seed}", f"data.split_seed={SPLIT[c]}", f"train.run_dir={run}", f"train.init_path={ROOT[c]}/seed_{seed}/init.pt",
                  f"train.teacher_run_dir={TEACHER[c]}", f"train.kd_temperature={cd['kd_temperature']}", f"train.kd_teacher_temperature={cd['kd_teacher_temperature']}",
                  "train.kd_weight=1.0", "train.eval_dense_until=1000", "train.eval_dense_every=25", "train.early_stop_after=3000"]
            _, _, summ = train(load_config("configs/student_kd.yaml", ov))
            a = torch.load(f"{run}/init.pt")["model"]; b = torch.load(f"{ROOT[c]}/seed_{seed}/kd/init.pt")["model"]
            assert all(torch.equal(a[k], b[k]) for k in a), f"{spec}/{name}: initialization differs"
            print(spec, name, "converged at", summ["first_sustained_step_by_window"], "horizon", summ["horizon_steps"], "val", round(summ["final"]["val_acc"], 4), flush=True)

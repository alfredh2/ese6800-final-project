"""Step 2 exploratory screening: temperature / softness / gradient-scale conditions on the five pilot pairs.
Conditions come from results/phase3a/step2/conditions_{A,B,C}.json (scripts/step2_prepare.py), frozen per configuration (no per-seed tuning).
Teacher targets are the teacher's logits on the TRAINING ROWS only (standard cached-logit path; no grid forward). Dense evaluation (every 25 steps)
for the first 1,000 steps; runs are stopped 3,000 steps after the 95% target has been held for 400 steps (horizon recorded in summary.json), otherwise
run to the 30,000-step budget. Skips finished runs. Usage: python scripts/run_phase3a_step2.py [A:100 ...]"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.config import load_config
from src.train import train

PAIRS = ["A:100", "A:104", "A:103", "B:102", "C:105"]
ORDER = ["pilot_equiv", "tonly_T16", "std_T16", "ls_matched_tonly16", "gc_std2_matchsoft", "gc_tonly16_matchstd", "tonly_T8", "tonly_T32", "std_T8", "std_T32",
         "tonly_T4", "tonly_T64", "std_T4", "std_T64", "std_T1", "gc_std2_x10", "gc_tonly16_x0p1", "gc_tonly16_x10"]
TEACHER = {"A": "results/teacher", "B": "results/config_B/teacher", "C": "results/config_C/teacher"}
ROOT = {"A": "results/seeds", "B": "results/config_B/seeds", "C": "results/config_C/seeds"}
SPLIT = {"A": 0, "B": 1, "C": 2}

pairs = sys.argv[1:] or PAIRS
for name in ORDER:
    for spec in pairs:
        c, seed = spec.split(":"); seed = int(seed)
        run = f"results/phase3a/step2/runs/{c}_{seed}/{name}"
        if os.path.exists(f"{run}/summary.json"):
            continue
        cd = json.load(open(f"results/phase3a/step2/conditions_{c}.json"))[name]
        ov = [f"model.init_seed={seed}", f"train.seed={seed}", f"data.split_seed={SPLIT[c]}", f"train.run_dir={run}", f"train.init_path={ROOT[c]}/seed_{seed}/init.pt",
              f"train.teacher_run_dir={TEACHER[c]}", f"train.kd_temperature={cd['kd_temperature']}", f"train.kd_teacher_temperature={cd['kd_teacher_temperature']}",
              f"train.kd_weight={cd['kd_weight']}", "train.eval_dense_until=1000", "train.eval_dense_every=25", "train.early_stop_after=3000"]
        if cd["family"] == "ls":
            ov.append(f"train.teacher_logits_path=results/phase3a/step2/ls_logits_{c}.pt")
        cfg = load_config("configs/student_kd.yaml", ov)
        _, _, summ = train(cfg)
        a = torch.load(f"{run}/init.pt")["model"]; b = torch.load(f"{ROOT[c]}/seed_{seed}/kd/init.pt")["model"]
        assert all(torch.equal(a[k], b[k]) for k in a), f"{spec}/{name}: initialization differs from the reused pair initialization"
        print(spec, name, "converged at", summ["first_sustained_step_by_window"], "horizon", summ["horizon_steps"], "final val acc", round(summ["final"]["val_acc"], 4), flush=True)

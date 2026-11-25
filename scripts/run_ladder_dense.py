"""Dense-checkpoint re-runs (every 25 steps) of the fast conditions on the three representative out-of-pilot pairs, for the mechanistic analysis.
Representative pair rule (fixed before any circuit analysis): within each configuration, the out-of-pilot pair with the (lower) median T=8 convergence step
(A:108, B:101, C:108). Same init (asserted), teacher, split, optimizer and conditions as scripts/run_ladder.py; only checkpoint density differs, so the
re-run's own convergence step is reported (it may differ from the original run by numerical noise). Output: results/ladder/dense/<cfg>_<seed>/<cond>."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.config import load_config
from src.train import train
from run_ladder import CONDS, PAIRS, ROOT, SPLIT, TEACHER

REP = ["A:108", "B:101", "C:108"]
if __name__ == "__main__":
    for spec in (PAIRS if "--all" in sys.argv else REP):   # --all: dense re-runs of all 25 out-of-pilot pairs (breadth check of the circuit-timing results)
        c, seed = spec.split(":"); seed = int(seed)
        for name, cd in CONDS.items():
            run = f"results/ladder/dense/{c}_{seed}/{name}"
            if os.path.exists(f"{run}/summary.json"):
                continue
            ov = [f"model.init_seed={seed}", f"train.seed={seed}", f"data.split_seed={SPLIT[c]}", f"train.run_dir={run}", f"train.init_path={ROOT[c]}/seed_{seed}/init.pt",
                  f"train.teacher_run_dir={TEACHER[c]}", f"train.kd_temperature={cd['kd_temperature']}", f"train.kd_teacher_temperature={cd['kd_teacher_temperature']}",
                  "train.kd_weight=1.0", "train.eval_dense_until=1000", "train.eval_dense_every=25", "train.early_stop_after=3000", "train.ckpt_every=25"]
            _, _, summ = train(load_config("configs/student_kd.yaml", ov))
            a = torch.load(f"{run}/init.pt")["model"]; b = torch.load(f"{ROOT[c]}/seed_{seed}/kd/init.pt")["model"]
            assert all(torch.equal(a[k], b[k]) for k in a)
            print(spec, name, "converged at", summ["first_sustained_step_by_window"], "horizon", summ["horizon_steps"], flush=True)

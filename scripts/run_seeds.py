"""Paired supervised/KD student runs over init seeds. Reuses teacher, split, hyperparameters.
Usage: python scripts/run_seeds.py [--seeds 100 101 ...]  (skips pairs already finished)"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.config import load_config
from src.train import train

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=list(range(100, 110)))
ap.add_argument("--root", default="results/seeds")
ap.add_argument("--teacher-dir", default="results/teacher")
ap.add_argument("--split-seed", type=int, default=0)
a = ap.parse_args()

for s in a.seeds:
    base = f"{a.root}/seed_{s}"
    inits = []
    for name, path in (("supervised", "configs/student_supervised.yaml"), ("kd", "configs/student_kd.yaml")):
        if os.path.exists(f"{base}/{name}/summary.json"):
            continue
        os.makedirs(base, exist_ok=True)
        cfg = load_config(path, [f"model.init_seed={s}", f"train.seed={s}", f"train.run_dir={base}/{name}",
                                 f"train.init_path={base}/init.pt", f"data.split_seed={a.split_seed}",
                                 f"train.teacher_run_dir={a.teacher_dir}"])
        _, _, summ = train(cfg)
        print(s, name, summ["first_sustained_step"], flush=True)
    sd = [torch.load(f"{base}/{n}/init.pt")["model"] for n in ("supervised", "kd")]
    assert all(torch.equal(sd[0][k], sd[1][k]) for k in sd[0]), f"seed {s}: inits differ"

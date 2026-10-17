"""Run supervised and KD students from one shared saved init.
Usage: python scripts/run_students.py [section.key=value ...]   (overrides apply to both)"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.config import load_config
from src.train import train
from src.analysis.plots import plot_comparison

CONFIGS = {"supervised": "configs/student_supervised.yaml", "kd": "configs/student_kd.yaml"}

if __name__ == "__main__":
    overrides = sys.argv[1:]
    summaries, dirs = {}, {}
    for name, path in CONFIGS.items():
        cfg = load_config(path, overrides)
        _, rows, s = train(cfg)
        summaries[name], dirs[name] = s, cfg.train.run_dir
        print(name, "first sustained 95%:", s["first_sustained_step"], "final val_acc", s["final"]["val_acc"])
    a = torch.load(os.path.join(dirs["supervised"], "init.pt"))["model"]
    b = torch.load(os.path.join(dirs["kd"], "init.pt"))["model"]
    assert all(torch.equal(a[k], b[k]) for k in a), "student inits differ"
    print("student inits identical")
    plot_comparison(dirs, "results/students_comparison.png")

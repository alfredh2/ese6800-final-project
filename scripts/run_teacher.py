"""Usage: python scripts/run_teacher.py configs/teacher.yaml [section.key=value ...]"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.config import load_config
from src.train import train

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()
    cfg = load_config(a.config, a.overrides)
    _, rows, summary = train(cfg, a.resume)
    print(f"step 0: train_loss={rows[0]['train_loss']:.4f} train_acc={rows[0]['train_acc']:.4f}")
    print(json.dumps(summary, indent=2))

"""One-time test-set evaluation of a finished run's final checkpoint, plus curve plot.
Usage: python scripts/final_eval.py results/teacher"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from src.config import load_config, Config, DataConfig, ModelConfig, TrainConfig
from src.data import build_dataset
from src.evaluate import evaluate
from src.model import build_model
from src.analysis.plots import plot_curves

run = sys.argv[1]
info = json.load(open(f"{run}/run_info.json"))
c = info["config"]
cfg = Config(DataConfig(**c["data"]), ModelConfig(**c["model"]), TrainConfig(**c["train"]))
data, _ = build_dataset(cfg.data, "cuda")
m = build_model(cfg.model, cfg.data.p).to("cuda")
m.load_state_dict(torch.load(f"{run}/checkpoints/step_{cfg.train.steps:07d}.pt")["model"])
loss, acc = evaluate(m, *data["test"])
summ = json.load(open(f"{run}/summary.json"))
summ["test_loss"], summ["test_acc"] = loss, acc
json.dump(summ, open(f"{run}/summary.json", "w"), indent=2)
plot_curves(run, f"{run}/curves.png", os.path.basename(run), summ["first_sustained_step"])
print("test", loss, acc)

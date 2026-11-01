"""Load runs, checkpoints, and train/val index sets for analysis. The test split is never exposed."""
import glob
import json
import os
import re
import numpy as np
import torch

from ..config import Config, DataConfig, ModelConfig, TrainConfig
from ..data import load_split, make_pairs
from ..model import build_model


def run_config(run_dir):
    c = json.load(open(os.path.join(run_dir, "run_info.json")))["config"]
    return Config(DataConfig(**c["data"]), ModelConfig(**c["model"]), TrainConfig(**c["train"]))


def checkpoint_steps(run_dir):
    steps = [int(re.search(r"step_(\d+)\.pt", f).group(1)) for f in glob.glob(os.path.join(run_dir, "checkpoints", "step_*.pt"))]
    return sorted(steps)


def load_model(run_dir, step, device="cuda", cfg=None):
    cfg = cfg or run_config(run_dir)
    m = build_model(cfg.model, cfg.data.p).to(device)
    m.load_state_dict(torch.load(os.path.join(run_dir, "checkpoints", f"step_{step:07d}.pt"), map_location=device)["model"])
    m.eval()
    return m


def load_grid_data(run_dir, device="cuda"):
    """Full-grid tokens/labels and train/val row indices (test indices deliberately not returned)."""
    cfg = run_config(run_dir)
    tokens, labels = make_pairs(cfg.data.p)
    sp = load_split(os.path.join(run_dir, "split.npz"))
    to = lambda a: torch.as_tensor(a, dtype=torch.long, device=device)
    return dict(tokens=tokens.to(device), labels=labels.to(device), train=to(sp.train), val=to(sp.val), p=cfg.data.p)

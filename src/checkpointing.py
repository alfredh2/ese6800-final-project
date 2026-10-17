import json
import os
import platform
import sys
import numpy as np
import torch


def log_spaced_steps(total_steps, n_points, regular_every=0):
    """Set of checkpoint steps: 0, log-spaced up to total_steps, optionally every `regular_every`."""
    steps = {0, total_steps}
    if n_points > 0:
        steps |= set(np.unique(np.round(np.geomspace(1, total_steps, n_points)).astype(int)).tolist())
    if regular_every > 0:
        steps |= set(range(0, total_steps + 1, regular_every))
    return sorted(steps)


def env_info(device):
    info = {"python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform(),
            "device": device}
    if device.startswith("cuda") and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def save_checkpoint(run_dir, step, model, optimizer, cfg, extra=None, with_optimizer=False):
    d = os.path.join(run_dir, "checkpoints")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"step_{step:07d}.pt")
    payload = {"step": step, "model": model.state_dict()}
    if with_optimizer:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, path)
    meta = {"step": step, "config_hash": cfg.hash(), "seed": cfg.train.seed, **(extra or {})}
    with open(path.replace(".pt", ".json"), "w") as f:
        json.dump(meta, f)
    return path


def load_checkpoint(path, model, optimizer=None, map_location=None):
    payload = torch.load(path, map_location=map_location)
    model.load_state_dict(payload["model"])
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return payload["step"]

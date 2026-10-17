"""Modular-addition dataset: (a + b) mod p, inputs [a, b, =]."""
from dataclasses import dataclass
import numpy as np
import torch


@dataclass
class Split:
    train: np.ndarray  # indices into the full ordered-pair table
    val: np.ndarray
    test: np.ndarray


def make_pairs(p):
    """All ordered pairs. Row i = (a, b) with i = a * p + b. Returns tokens [N,3], labels [N]."""
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    eq = torch.full_like(a, p)  # '=' token id is p (vocab size p + 1)
    return torch.stack([a, b, eq], dim=1), (a + b) % p


def make_split(p, train_frac, val_frac, seed):
    """Deterministic disjoint split. Reversed pairs (b, a) may land in different splits (standard setup)."""
    n = p * p
    perm = np.random.default_rng(seed).permutation(n)
    n_tr, n_val = int(round(n * train_frac)), int(round(n * val_frac))
    return Split(np.sort(perm[:n_tr]), np.sort(perm[n_tr:n_tr + n_val]), np.sort(perm[n_tr + n_val:]))


def save_split(split, path):
    np.savez(path, train=split.train, val=split.val, test=split.test)


def load_split(path):
    d = np.load(path)
    return Split(d["train"], d["val"], d["test"])


def build_dataset(cfg, device="cpu"):
    """Returns dict with 'train'/'val'/'test' -> (tokens, labels) on device, plus the Split."""
    tokens, labels = make_pairs(cfg.p)
    split = make_split(cfg.p, cfg.train_frac, cfg.val_frac, cfg.split_seed)
    out = {}
    for name in ("train", "val", "test"):
        idx = torch.from_numpy(getattr(split, name)).long()
        out[name] = (tokens[idx].to(device), labels[idx].to(device))
    return out, split

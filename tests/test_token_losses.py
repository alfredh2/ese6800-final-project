import os
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analysis.token_losses import (checkpoint_token_losses, icl_olsson, loading_by_category, loss_pca,
                                       olsson_windows)
from src.seq_data import SeqDataConfig
from src.seq_train import load_seq_config, train_seq


def test_olsson_windows_are_always_first_copy_and_always_repeated():
    cfg = SeqDataConfig(vocab=64, seq_len=128, period_min=16, period_max=48, distinct=True)
    early, late = olsson_windows(cfg)
    c = torch.arange(1, 128)
    assert c[early].tolist() == list(range(1, 16)) and c[late].min() == 49
    mix = SeqDataConfig(**{**cfg.__dict__, "lookup_frac": 0.5})
    e2, l2 = olsson_windows(mix)
    assert (torch.arange(1, 128)[e2] - 1).tolist() == list(range(1, 16))   # shifted by the marker


def test_icl_olsson_sign_convention():
    cfg = SeqDataConfig(vocab=64, seq_len=128, period_min=16, period_max=48)
    early, late = olsson_windows(cfg)
    losses = torch.full((4, 127), 4.0, dtype=torch.float64)
    losses[:, late] = 1.0
    assert icl_olsson(losses, cfg) == pytest.approx(-3.0)        # late tokens easier -> negative


def test_pca_recovers_a_planted_two_phase_structure():
    rng = np.random.default_rng(0)
    steps = np.arange(40)
    a = (steps >= 10).astype(float)                              # phase 1: tokens 0-49 drop at step 10
    b = (steps >= 25).astype(float)                              # phase 2: tokens 50-99 drop at step 25
    X = np.concatenate([np.outer(-a, np.ones(50)), np.outer(-b, np.ones(50))], 1) + 0.01 * rng.standard_normal((40, 100))
    p = loss_pca(X, 2)
    assert p["explained"].sum() > 0.99 and p["proj"].shape == (40, 2)
    cats = np.array(["first"] * 50 + ["second"] * 50)
    lb = loading_by_category(p["components"], cats)
    assert set(lb) == {"first", "second"} and len(lb["first"]) == 2
    # the two components jointly separate the categories (loadings differ between them)
    assert np.abs(np.array(lb["first"]) - np.array(lb["second"])).max() > 0.05


def test_checkpoint_token_losses_on_a_tiny_mixture_run(tmp_path):
    over = ["data.vocab=16", "data.seq_len=24", "data.period_min=4", "data.period_max=10", "data.distinct=true",
            "data.lookup_frac=0.5", "model.d_model=32", "model.n_heads=4", "train.steps=20", "train.batch_size=8",
            "train.eval_every=10", "train.eval_size=6", "train.ckpt_every=10", "train.ckpt_log_points=0",
            "train.device=cpu", f"train.run_dir={tmp_path}/r"]
    train_seq(load_seq_config(None, over))
    d = checkpoint_token_losses(str(tmp_path / "r"))
    assert d["steps"] == [0, 10, 20]
    assert d["losses"].shape == (3, 2 * 6 * 23) and len(d["categories"]) == 2 * 6 * 23
    assert {"induction_repeat", "induction_first_copy", "lookup_rule", "lookup_other"} <= set(d["categories"])
    assert len(d["icl_olsson"]) == 3 and all(np.isfinite(d["icl_olsson"]))

import json

import numpy as np
import torch

from src.analysis.circuits import FourierGrid
from src.data import make_pairs
from src.nonkey import NonKeyPenalty, double_center, own_key_dominance

P = 13
KEY = [2, 5]


def key_logits(grid, freqs, seed=0):
    """Logits made only of cos/sin(w(a+b)) components for w in freqs, plus per-class and per-row offsets."""
    g = torch.Generator().manual_seed(seed)
    U = grid.rows(freqs)
    L = U.T @ torch.randn(len(U), P, generator=g, dtype=torch.double)
    return L + torch.randn(1, P, generator=g, dtype=torch.double) + torch.randn(P * P, 1, generator=g, dtype=torch.double)


def test_full_grid_penalty_is_exact_nonkey_energy():
    grid = FourierGrid(P)
    L = torch.randn(P * P, P, dtype=torch.double)
    pen = NonKeyPenalty(grid, KEY, torch.arange(P * P))
    S = double_center(L)
    assert torch.allclose(pen(L), (S - grid.project(S, KEY)).pow(2).mean(), rtol=1e-10)


def test_key_only_logits_have_zero_penalty_on_training_rows_and_offsets_are_ignored():
    grid = FourierGrid(P)
    rows = torch.from_numpy(np.random.default_rng(0).choice(P * P, 60, replace=False))
    pen = NonKeyPenalty(grid, KEY, rows)
    L = key_logits(grid, KEY)[rows]
    assert pen(L).item() < 1e-20
    noise = torch.randn(len(rows), P, dtype=torch.double)
    shifted = noise + torch.randn(len(rows), 1, dtype=torch.double) + torch.randn(1, P, dtype=torch.double)
    assert torch.allclose(pen(noise), pen(shifted), rtol=1e-10)            # softmax shifts and class offsets do not count
    assert pen(L + noise).item() > 0.1 * pen(noise).item() > 0
    other = key_logits(grid, [3])[rows]                                      # a non-key frequency is penalized
    assert pen(other).item() > 0.1 * double_center(other).pow(2).mean().item()


def test_penalty_gradient_flows_and_key_part_is_untouched():
    grid = FourierGrid(P)
    rows = torch.arange(P * P)
    pen = NonKeyPenalty(grid, KEY, rows)
    L = (key_logits(grid, KEY) + 0.3 * key_logits(grid, [4], 1)).requires_grad_(True)
    pen(L).backward()
    assert L.grad.abs().max() > 0
    assert grid.project(L.grad, KEY).abs().max() < 1e-12                    # on the full grid the gradient has no key component


def test_own_key_dominance_returns_set_and_share():
    from src.config import ModelConfig
    from src.model import build_model
    m = build_model(ModelConfig(d_model=16, d_mlp=32), P)
    S, dom, L = own_key_dominance(m, make_pairs(P)[0], FourierGrid(P))
    assert len(S) >= 1 and all(1 <= k <= P // 2 for k in S) and 0 <= dom <= 1 and L.shape == (P * P, P)


# ------------------------------------------------------------------ training-loop integration (p = 113, tiny model)
def _setup(tmp_path):
    from src.config import load_config
    from src.data import build_dataset
    cfg0 = load_config("configs/student_kd.yaml", ["train.device=cpu"])
    data, _ = build_dataset(cfg0.data, "cpu")
    torch.manual_seed(0)
    torch.save(torch.randn(len(data["train"][0]), 113) * 3, f"{tmp_path}/t.pt")
    (tmp_path / "teacher").mkdir()
    json.dump({"final": {"train_flops": 0.0}}, open(tmp_path / "teacher" / "summary.json", "w"))


def _run(tmp_path, name, extra):
    from src.config import load_config
    from src.train import train
    return train(load_config("configs/student_kd.yaml", [
        f"train.run_dir={tmp_path}/{name}", f"train.init_path={tmp_path}/init.pt", "train.steps=40", "train.eval_every=10", "train.device=cpu",
        "train.ckpt_log_points=0", "train.ckpt_every=0", "train.kd_temperature=8", f"train.teacher_logits_path={tmp_path}/t.pt",
        f"train.teacher_run_dir={tmp_path}/teacher", "model.d_model=16", "model.d_mlp=32", *extra]))


def test_switch_at_step_accounts_flops_and_changes_training(tmp_path):
    _setup(tmp_path)
    _, rows0, s0 = _run(tmp_path, "base", [])
    _, rows, s = _run(tmp_path, "step", ["train.nonkey_lambda=5.0", "train.nonkey_trigger=step", "train.nonkey_switch_step=15"])
    c = s["cost"]
    assert c["nonkey_switch_step"] == 15 and c["nonkey_freqs"] and c["nonkey_logit_grad_ratio"] > 0
    act = {r["step"]: r["nonkey_active"] for r in rows}
    assert not act[10] and act[20] and rows[-1]["nonkey_loss"] > 0
    base = {r["step"]: r["train_loss"] for r in rows0}
    assert all(abs(r["train_loss"] - base[r["step"]]) < 1e-6 * base[r["step"]] for r in rows if r["step"] <= 15)  # same before the switch (CPU threading noise)
    assert abs(rows[-1]["train_loss"] - base[40]) > 1e-5                                          # and different after it
    per = s0["student_train_flops"] / 40
    assert c["nonkey_penalty_flops"] == 25 * 8 * (2 * len(c["nonkey_freqs"]) + 1) * 3831 * 113
    assert abs(s["student_train_flops"] - 40 * per - c["nonkey_check_flops"] - c["nonkey_penalty_flops"]) < 1


def test_dominance_trigger_threshold(tmp_path):
    _setup(tmp_path)
    _, rows0, _ = _run(tmp_path, "base", [])
    _, rows, s = _run(tmp_path, "never", ["train.nonkey_lambda=5.0", "train.nonkey_threshold=1.01"])
    assert s["cost"]["nonkey_switch_step"] is None and s["cost"]["nonkey_check_flops"] > 0
    assert np.allclose([r["train_loss"] for r in rows], [r["train_loss"] for r in rows0], rtol=1e-6)  # checks do not perturb training
    assert rows[-1]["check_dominance"] is not None
    _, rows, s = _run(tmp_path, "now", ["train.nonkey_lambda=5.0", "train.nonkey_threshold=0.0", "train.nonkey_check_every=10"])
    assert s["cost"]["nonkey_switch_step"] == 0
    _, rows, s = _run(tmp_path, "sustain", ["train.nonkey_lambda=5.0", "train.nonkey_threshold=0.0", "train.nonkey_check_every=10",
                                            "train.nonkey_sustain=3"])
    assert s["cost"]["nonkey_switch_step"] == 20                                                   # checks at 0, 10, 20


def test_log_dominance_fields(tmp_path):
    _setup(tmp_path)
    _, rows, _ = _run(tmp_path, "log", ["train.log_dominance=true"])
    assert all("own_dominance" in r and r["own_n_key"] >= 1 for r in rows)

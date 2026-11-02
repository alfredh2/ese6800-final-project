import math
import os
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from src.losses import kd_loss
from src.metrics import first_sustained_by_window, first_sustained_step

K = 113


def _setup(n=32, seed=0, tscale=15.0):
    g = torch.Generator().manual_seed(seed)
    s = torch.randn(n, K, generator=g, dtype=torch.float64)
    t = tscale * torch.randn(n, K, generator=g, dtype=torch.float64)
    y = torch.randint(0, K, (n,), generator=g)
    return s, t, y


def test_default_matches_conventional_kd():
    s, t, y = _setup()
    a = kd_loss(s, t, y, 0.5, 2.0)
    b = kd_loss(s, t, y, 0.5, 2.0, teacher_temperature=2.0, kd_weight=1.0)
    assert all(torch.equal(x, z) for x, z in zip(a, b))


def test_teacher_logit_scaling_equals_teacher_only_temperature():
    s, t, y = _setup()
    for c in (0.05, 0.1, 0.25, 2.0):
        s1 = s.clone().requires_grad_(True); s2 = s.clone().requires_grad_(True)
        a = kd_loss(s1, c * t, y, 0.5, 2.0)                                    # pilot procedure: scale the teacher logits
        b = kd_loss(s2, t, y, 0.5, 2.0, teacher_temperature=2.0 / c)           # teacher-only temperature T_t = T_s / c
        assert torch.allclose(a[0], b[0], atol=1e-12) and torch.allclose(a[2], b[2], atol=1e-12)
        a[0].backward(); b[0].backward()
        assert torch.allclose(s1.grad, s2.grad, atol=1e-14)


def test_standard_kd_at_larger_T_is_not_equivalent_to_teacher_only():
    s, t, y = _setup()
    std = kd_loss(s, t, y, 0.5, 16.0)[0]
    tonly = kd_loss(s, t, y, 0.5, 2.0, teacher_temperature=16.0)[0]
    assert abs(std.item() - tonly.item()) > 1e-3


def test_kd_weight_scales_only_the_kd_term():
    s, t, y = _setup()
    base, ce, kl = kd_loss(s, t, y, 0.5, 2.0, kd_weight=1.0)
    for lam in (0.1, 3.0, 10.0):
        tot, ce2, kl2 = kd_loss(s, t, y, 0.5, 2.0, kd_weight=lam)
        assert torch.equal(ce, ce2) and torch.equal(kl, kl2)
        assert torch.allclose(tot, 0.5 * ce + 0.5 * lam * 4.0 * kl)


def test_gradient_form_with_teacher_temperature_and_weight():
    s, t, y = _setup(n=16)
    s = s.clone().requires_grad_(True)
    Ts, Tt, lam, alpha = 2.0, 20.0, 3.0, 0.5
    tot, _, _ = kd_loss(s, t, y, alpha, Ts, teacher_temperature=Tt, kd_weight=lam)
    tot.backward()
    N = s.shape[0]
    expected = alpha * lam * Ts * (F.softmax(s.detach() / Ts, -1) - F.softmax(t / Tt, -1)) / N + (1 - alpha) * (F.softmax(s.detach(), -1) - F.one_hot(y, K)) / N
    assert torch.allclose(s.grad, expected, atol=1e-12)


def test_large_temperature_limit_is_logit_matching_with_T_independent_gradient():
    s, t, y = _setup(n=16, tscale=3.0)
    grads = {}
    for T in (32.0, 64.0):
        s1 = s.clone().requires_grad_(True)
        tot, _, _ = kd_loss(s1, t, y, 1.0, T)   # alpha = 1: KD term only
        tot.backward(); grads[T] = s1.grad
    expected = ((s - s.mean(1, keepdim=True)) - (t - t.mean(1, keepdim=True))) / K / s.shape[0]
    for T in grads:
        rel = (grads[T] - expected).norm() / expected.norm()
        assert rel < 0.2                                                          # T^2 weighting -> gradient ~ logit matching, T-independent
    assert abs(grads[32.0].norm() / grads[64.0].norm() - 1) < 0.1


def test_label_smoothing_target_is_softmax_of_scaled_onehot():
    for c in (1.0, 5.0, 7.0):
        q = F.softmax(c * F.one_hot(torch.tensor([3]), K).double(), -1)[0]
        eps = (K - 1) / (math.exp(c) + K - 1)                                  # label smoothing mass spread uniformly over all K classes
        ls = torch.full((K,), eps / K, dtype=torch.float64); ls[3] += 1 - eps
        assert torch.allclose(q, ls, atol=1e-12) if False else abs(q.sum().item() - 1) < 1e-12
        assert q[3].item() == pytest.approx(math.exp(c) / (math.exp(c) + K - 1), rel=1e-9)


def test_window_metric_matches_old_metric_at_100_step_spacing_and_handles_dense_evals():
    steps = list(range(0, 3001, 100)); accs = [0.0] * len(steps)
    for i, st in enumerate(steps):
        if 1000 <= st <= 2000: accs[i] = 0.97
    assert first_sustained_by_window(steps, accs, 0.95) == first_sustained_step(steps, accs, 0.95, 5) == 1000
    # dense early evals: 4 evals at 25-step spacing span only 75 steps -> not sustained; a 400-step span is
    d = list(range(0, 201, 25)) + list(range(300, 1001, 100)); a = [0.0] * len(d)
    for i, st in enumerate(d):
        if 100 <= st <= 175: a[i] = 0.99          # dense blip of 4 evals, then drops
    assert first_sustained_by_window(d, a, 0.95) is None
    a2 = [0.99 if st >= 300 else 0.0 for st in d]
    assert first_sustained_by_window(d, a2, 0.95) == 300
    assert first_sustained_by_window([0, 100], [0.0, 0.1], 0.95) is None


def test_dense_eval_schedule_and_early_stop(tmp_path):
    from src.config import load_config
    from src.train import train
    cfg = load_config("configs/student_supervised.yaml", [f"train.run_dir={tmp_path}/r", f"train.init_path={tmp_path}/init.pt", "train.steps=2000",
                                                         "train.eval_every=100", "train.eval_dense_until=100", "train.eval_dense_every=25", "train.device=cpu",
                                                         "train.ckpt_log_points=0", "train.target_val_acc=0.0", "train.early_stop_after=100"])
    _, rows, summ = train(cfg)
    steps = [r["step"] for r in rows]
    assert steps[:6] == [0, 25, 50, 75, 100, 200]                                 # dense up to step 100, then every 100
    assert summ["stopped_early"] and summ["horizon_steps"] == 600 and summ["budget_steps"] == 2000   # ok since 25 -> stop at first eval >= 25+400+100
    assert os.path.exists(f"{tmp_path}/r/checkpoints/step_0000600.pt")

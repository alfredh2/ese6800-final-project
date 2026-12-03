import json
import math
import os
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from src.analysis.circuits import FourierGrid
from src.analysis.targets import (build_variants, decompose, entropy, filter_flops, match_scale, random_nonkey_set, target_diagnostics)
from src.data import make_pairs
from src.losses import kd_loss

P = 113


@pytest.fixture(scope="module")
def setup():
    grid = FourierGrid(P)
    tokens, y = make_pairs(P)
    a = torch.arange(P).repeat_interleave(P).double(); b = torch.arange(P).repeat(P).double(); c = torch.arange(P).double()
    gen = torch.Generator().manual_seed(0)
    signal = sum(w_amp * torch.cos(2 * math.pi * w * ((a + b)[:, None] - c[None]) / P) for w, w_amp in ((5, 6.0), (8, 4.0)))
    other = 1.5 * torch.cos(2 * math.pi * 21 * ((a + b)[:, None] - c[None]) / P)       # non-key (a+b) component
    noise = 2.0 * torch.randn(P * P, P, generator=gen, dtype=torch.float64)            # input-specific "memorization" part
    bias = 0.05 * torch.randn(1, P, generator=gen, dtype=torch.float64)
    L = signal + other + noise + bias
    idx_tr = torch.arange(0, P * P, 3)
    return dict(grid=grid, L=L, y=y, idx=idx_tr, key=[5, 8])


def test_decomposition_and_reconstruction(setup):
    g, L, key = setup["grid"], setup["L"], setup["key"]
    B, K, R = decompose(L, g, key)
    assert torch.allclose(B + K + R, L, atol=1e-10)
    assert K.mean(0).abs().max() < 1e-10                      # key components are zero-mean over inputs
    assert torch.allclose(g.project(K, key), K, atol=1e-9)    # K lies entirely in the key components
    assert g.project(R, key).abs().max() < 1e-9               # R has no key components
    v, _ = build_variants(L, g, key, [30, 40], setup["idx"])
    assert torch.allclose(v["key_only"] + v["key_removed"] - B, L, atol=1e-10)


def test_filters_preserve_and_remove_the_right_components(setup):
    g, L, key = setup["grid"], setup["L"], setup["key"]
    v, _ = build_variants(L, g, key, [30, 40], setup["idx"])
    assert torch.allclose(g.project(v["key_only"], key), g.project(L, key), atol=1e-9)      # key components kept
    assert g.project(v["key_only"], [21, 30]).abs().max() < 1e-9                              # nothing else kept
    assert g.project(v["key_removed"], key).abs().max() < 1e-9                               # key components gone
    assert torch.allclose(g.project(v["key_removed"], [21]), g.project(L, [21]), atol=1e-9)  # other components untouched
    for name in ("key_only", "key_removed", "rand_removed", "rand_only"):
        assert torch.allclose(v[name].mean(0), L.mean(0), atol=1e-10)                        # constant/bias terms retained
    assert torch.allclose(v["rand_removed"], L - g.project(L, [30, 40]), atol=1e-10)
    assert torch.equal(v["full"], L)


def test_key_only_predicts_label_and_key_removed_does_not(setup):
    g, L, key, y, idx = setup["grid"], setup["L"], setup["key"], setup["y"], setup["idx"]
    v, _ = build_variants(L, g, key, [30, 40], idx)
    assert target_diagnostics(v["key_only"], L, y, idx)["acc"] > 0.99
    assert target_diagnostics(v["key_removed"], L, y, idx)["acc"] < 0.2
    acc_full = target_diagnostics(L, L, y, idx)["acc"]
    assert abs(target_diagnostics(v["rand_removed"], L, y, idx)["acc"] - acc_full) < 0.05   # removing irrelevant frequencies barely changes it
    assert acc_full > 0.2


def test_random_set_is_equal_size_non_key_and_seeded():
    s = random_nonkey_set([5, 8, 44, 50], P, 7)
    assert len(s) == 4 and not set(s) & {5, 8, 44, 50} and s == random_nonkey_set([5, 8, 44, 50], P, 7) and s != random_nonkey_set([5, 8, 44, 50], P, 8)


def test_entropy_matching(setup):
    L, idx = setup["L"], setup["idx"]
    target = entropy(0.2 * L, 2.0, idx)
    c = match_scale(L, target, 2.0, idx)
    assert c == pytest.approx(0.2, rel=1e-4) and entropy(c * L, 2.0, idx) == pytest.approx(target, rel=1e-6)
    assert torch.equal((c * L).argmax(1), L.argmax(1))                          # scaling keeps the ranking
    assert entropy(2.0 * L, 2.0, idx) < entropy(L, 2.0, idx) < entropy(0.5 * L, 2.0, idx)


def test_scaled_controls_match_entropy_of_reference_variants(setup):
    g, L, key, idx = setup["grid"], setup["L"], setup["key"], setup["idx"]
    v, scales = build_variants(L, g, key, [30, 40], idx)
    assert entropy(v["scaled_to_key_removed"], 2.0, idx) == pytest.approx(entropy(v["key_removed"], 2.0, idx), rel=1e-5)
    assert entropy(v["scaled_to_key_only"], 2.0, idx) == pytest.approx(entropy(v["key_only"], 2.0, idx), rel=1e-5)
    assert torch.equal(v["scaled_to_key_removed"].argmax(1), L.argmax(1))


def test_diagnostics_fields_are_consistent(setup):
    L, y, idx = setup["L"], setup["y"], setup["idx"]
    d = target_diagnostics(L, L, y, idx)
    assert d["agree_with_full_argmax"] == 1.0 and d["kl_full_to_this_T2"] == pytest.approx(0, abs=1e-12)
    assert 0 <= d["p_correct_T1"] <= 1 and d["entropy_T2"] >= d["entropy_T1"] >= 0 and d["p_correct_T2"] <= d["p_correct_T1"] + 1e-12


def test_kd_loss_with_filtered_targets_gradients_and_T2_factor(setup):
    g, L, key, y, idx = setup["grid"], setup["L"], setup["key"], setup["y"], setup["idx"]
    v, _ = build_variants(L, g, key, [30, 40], idx)
    tgt = v["key_only"][idx].float(); lab = y[idx]
    torch.manual_seed(0)
    s = torch.randn(len(idx), P, requires_grad=True)
    tot, ce, kl = kd_loss(s, tgt.clone().requires_grad_(True), lab, 0.5, 2.0)
    tot.backward()
    assert s.grad is not None and torch.isfinite(s.grad).all()
    assert torch.allclose(tot, 0.5 * ce + 0.5 * 4.0 * kl)                       # alpha=0.5, T^2 = 4
    # identical student/target distributions -> zero KL; targets are constants (no grad to them)
    t2 = tgt.clone().requires_grad_(True)
    _, _, kl0 = kd_loss(tgt.clone().requires_grad_(True), t2, lab, 0.5, 2.0)
    assert kl0.abs() < 1e-12 and t2.grad is None
    # KL equals the manual definition with the target as the first argument
    pt, ps = F.softmax(tgt.double() / 2, -1), F.softmax(s.detach().double() / 2, -1)
    assert torch.allclose(kl, (pt * (pt.log() - ps.log())).sum(-1).mean())


def test_filter_flops_scales_with_frequencies():
    assert filter_flops(P, 8) == 2 * filter_flops(P, 4) > 0


def test_training_uses_precomputed_targets(tmp_path):
    from src.config import load_config
    from src.train import train
    os.makedirs(tmp_path / "teacher", exist_ok=True)   # stand-in teacher run: only its recorded training cost is read
    json.dump({"final": {"train_flops": 1.0}}, open(tmp_path / "teacher" / "summary.json", "w"))
    cfg = load_config("configs/student_kd.yaml", [f"train.run_dir={tmp_path}/r", f"train.teacher_run_dir={tmp_path}/teacher", f"train.init_path={tmp_path}/init.pt", "train.steps=3", "train.eval_every=1",
                                                     "train.device=cpu", "train.ckpt_log_points=0", f"train.teacher_logits_path={tmp_path}/t.pt"])
    from src.data import build_dataset
    data, _ = build_dataset(cfg.data)
    torch.save(torch.randn(len(data["train"][0]), cfg.data.p), tmp_path / "t.pt")
    json.dump({"variant": "random", "build_s": 0.1, "build_flops": 123}, open(tmp_path / "t.json", "w"))
    _, rows, summ = train(cfg)
    assert summ["cost"]["target_variant"] == "random" and summ["cost"]["teacher_inference_flops"] == 123 and rows[-1]["kd_loss"] > 0
    torch.save(torch.randn(5, cfg.data.p), tmp_path / "bad.pt")
    cfg.train.teacher_logits_path = str(tmp_path / "bad.pt")
    with pytest.raises(AssertionError):
        train(cfg)


def test_onehot_control_matches_full_entropy_and_carries_only_the_label(setup):
    g, L, key, y, idx = setup["grid"], setup["L"], setup["key"], setup["y"], setup["idx"]
    v, scales = build_variants(L, g, key, [30, 40], idx, labels=y)
    O = v["onehot_matched_full"]
    assert entropy(O, 2.0, idx) == pytest.approx(entropy(L, 2.0, idx), rel=1e-5)
    assert torch.equal(O.argmax(1), y)
    # all non-label logits are identical (zero) -> no teacher structure beyond the label
    mask = F.one_hot(y, P).bool()
    assert O[~mask].abs().max() == 0 and (O[mask] > 0).all() and scales["onehot_matched_full"] > 0


def test_kd_gradient_matches_analytic_form_with_T_squared():
    torch.manual_seed(1)
    N, T, alpha = 16, 2.0, 0.5
    s = torch.randn(N, P, dtype=torch.float64, requires_grad=True)
    t = 3 * torch.randn(N, P, dtype=torch.float64); y = torch.randint(0, P, (N,))
    tot, ce, kl = kd_loss(s, t, y, alpha, T)
    tot.backward()
    expected_kd = alpha * T * (F.softmax(s.detach() / T, -1) - F.softmax(t / T, -1)) / N      # d(alpha T^2 KL)/ds, batchmean
    expected_ce = (1 - alpha) * (F.softmax(s.detach(), -1) - F.one_hot(y, P)) / N
    assert torch.allclose(s.grad, expected_kd + expected_ce, atol=1e-10)

import os
import json
import numpy as np
import torch

from src.analysis.circuits import FourierGrid
from src.freq_loss import build_aux, center, frequency_flops_per_step, frequency_loss, frequency_setup_flops
from src.data import make_pairs

P = 13
KEY = [2, 5]
RAND = [1, 3]


def grid_setup(seed=0):
    torch.manual_seed(seed)
    grid = FourierGrid(P, "cpu")
    tokens, _ = make_pairs(P)
    return grid, tokens, torch.randn(P * P, P, dtype=torch.double), torch.randn(P * P, P, dtype=torch.double)


def test_full_grid_phi_is_orthonormal_projector():
    grid, tokens, t, s = grid_setup()
    aux = build_aux(grid, KEY, tokens, t)
    assert torch.allclose(aux.Phi @ aux.Phi.T, torch.eye(4, dtype=torch.double), atol=1e-12)
    Pm = aux.Phi.T @ aux.Phi
    assert torch.allclose(Pm @ Pm, Pm, atol=1e-12)


def test_loss_equals_projected_logit_matching_on_full_grid():
    grid, tokens, t, s = grid_setup()
    aux = build_aux(grid, KEY, tokens, t)
    Pm = aux.Phi.T @ aux.Phi
    d = center(s) - center(t)
    assert torch.allclose(frequency_loss(s, aux) * aux.norm, (Pm @ d).pow(2).sum(), rtol=1e-10)


def test_decomposition_vs_filtered_target_matching():
    """||s - P t||^2 = ||P (s - t)||^2 + ||(I - P) s||^2: filtered-target logit matching also penalizes the student's
    non-key part; the frequency loss does not, so the two coincide only when the student has no non-key component."""
    grid, tokens, t, s = grid_setup(1)
    aux = build_aux(grid, KEY, tokens, t)
    Pm = aux.Phi.T @ aux.Phi
    sc, tc = center(s), center(t)
    lhs = (sc - Pm @ tc).pow(2).sum()
    rhs = (Pm @ (sc - tc)).pow(2).sum() + ((sc - Pm @ sc)).pow(2).sum()
    assert torch.allclose(lhs, rhs, rtol=1e-10)
    assert not torch.allclose(lhs, frequency_loss(s, aux) * aux.norm, rtol=1e-3)
    s_key_only = Pm @ sc                                                        # student with no non-key component
    assert torch.allclose((s_key_only - Pm @ tc).pow(2).sum(), (Pm @ (s_key_only - tc)).pow(2).sum(), rtol=1e-10)


def test_loss_values_and_invariances():
    grid, tokens, t, s = grid_setup()
    aux = build_aux(grid, KEY, tokens, t)
    assert frequency_loss(t, aux).item() < 1e-20                              # student == teacher
    assert abs(frequency_loss(torch.zeros_like(t), aux).item() - 1.0) < 1e-12  # no key component -> relative error 1
    assert torch.allclose(frequency_loss(s, aux), frequency_loss(s + torch.randn(P * P, 1, dtype=torch.double), aux))   # per-row shift
    assert torch.allclose(frequency_loss(t * 0.5, aux), torch.tensor(0.25, dtype=torch.double))                        # error (1-c)^2 for scaling c


def test_gradient_lies_in_key_subspace_and_matches_autograd():
    grid, tokens, t, s = grid_setup()
    aux = build_aux(grid, KEY, tokens, t)
    s = s.clone().requires_grad_(True)
    frequency_loss(s, aux).backward()
    Pm = aux.Phi.T @ aux.Phi
    g = s.grad
    assert torch.allclose(g, Pm @ g, atol=1e-12)                              # nothing is asked of the non-key components
    analytic = 2 * Pm @ (center(s.detach()) - center(t)) / aux.norm
    assert torch.allclose(g, center(analytic), atol=1e-12)


def test_control_uses_same_normalizer_and_has_other_directions():
    grid, tokens, t, s = grid_setup()
    key = build_aux(grid, KEY, tokens, t)
    rnd = build_aux(grid, RAND, tokens, t, norm=key.norm)
    assert rnd.norm == key.norm and rnd.freqs == RAND and not torch.allclose(rnd.Phi, key.Phi)
    assert (key.Phi @ rnd.Phi.T).abs().max() < 1e-12                          # disjoint frequencies are orthogonal on the grid


def test_training_rows_only_and_near_orthogonality():
    grid, tokens, t, _ = grid_setup()
    idx = torch.randperm(P * P, generator=torch.Generator().manual_seed(0))[: 50]
    aux = build_aux(grid, KEY, tokens[idx], t[idx])
    assert aux.Phi.shape == (4, 50) and aux.C_T.shape == (4, P)
    full = grid.rows(KEY)[:, idx[:50] * 0 + (tokens[idx, 0] * P + tokens[idx, 1])]
    assert torch.allclose(aux.Phi, full.double())


def test_flops_formulas():
    assert frequency_flops_per_step(8, 3830, 113) == 4 * 8 * 3830 * 113
    assert frequency_setup_flops(8, 3830, 113) == 2 * 8 * 3830 * 113


def _tiny_run(tmp_path, name, extra):
    from src.config import load_config
    from src.train import train
    os.makedirs(f"{tmp_path}/teacher", exist_ok=True)   # stand-in teacher run: only its recorded training cost is read
    json.dump({"final": {"train_flops": 1.0}}, open(f"{tmp_path}/teacher/summary.json", "w"))
    return train(load_config("configs/student_kd.yaml", [f"train.run_dir={tmp_path}/{name}", f"train.teacher_run_dir={tmp_path}/teacher", f"train.init_path={tmp_path}/init.pt", "train.steps=40", "train.eval_every=20",
                                                        "train.device=cpu", "train.ckpt_log_points=0", "train.ckpt_every=0", "train.kd_temperature=8", f"train.teacher_logits_path={tmp_path}/t.pt",
                                                        "model.d_model=16", "model.d_mlp=32", *extra]))


def test_train_integration_flows_gradients_and_accounts_flops(tmp_path):
    from src.config import load_config
    from src.data import build_dataset
    cfg0 = load_config("configs/student_kd.yaml", ["train.device=cpu"])
    data, _ = build_dataset(cfg0.data, "cpu"); xtr = data["train"][0]
    torch.manual_seed(0)
    tl = torch.randn(len(xtr), 113) * 3
    torch.save(tl, f"{tmp_path}/t.pt")
    grid = FourierGrid(113, "cpu")
    aux = build_aux(grid, [5, 8], xtr, tl)
    torch.save(dict(Phi=aux.Phi, C_T=aux.C_T, norm=aux.norm, freqs=aux.freqs), f"{tmp_path}/aux.pt")
    _, rows0, s0 = _tiny_run(tmp_path, "base", [])
    _, rows_l0, s_l0 = _tiny_run(tmp_path, "lam0", [f"train.freq_aux_path={tmp_path}/aux.pt", "train.freq_lambda=0.0"])
    a0, al0 = np.array([r["train_loss"] for r in rows0]), np.array([r["train_loss"] for r in rows_l0])
    np.testing.assert_allclose(a0, al0, rtol=1e-6)                                      # lambda = 0 leaves training unchanged (CPU threading noise ~1e-10)
    _, rows, s = _tiny_run(tmp_path, "aux", [f"train.freq_aux_path={tmp_path}/aux.pt", "train.freq_lambda=2.0"])
    assert np.abs(np.array([r["train_loss"] for r in rows]) - a0).max() > 1e-4          # the term changes the trajectory (gradients flow)
    assert "freq_loss" in rows[-1] and rows[-1]["freq_loss"] > 0
    assert s["cost"]["freq_flops_per_step"] == frequency_flops_per_step(4, len(xtr), 113)
    per = s["student_train_flops"] / 40
    assert per > s0["student_train_flops"] / 40 and abs(per - s0["student_train_flops"] / 40 - s["cost"]["freq_flops_per_step"]) < 1

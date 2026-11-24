import numpy as np
import torch

from src.analysis.circuits import FourierGrid, grid_forward
from src.analysis.importance import (auc_loss, circuit_importance, first_sustained_correct, head_ablated, importance_from_logits,
                                     margins, neurons_ablated, teacher_baselines)
from src.analysis.importance_eval import cv_spearman, rank_norm, residualize_by_class, target_encode
from src.data import make_pairs
from src.model import Transformer

P = 11


def tiny():
    torch.manual_seed(0)
    m = Transformer(P, d_model=16, n_heads=4, d_mlp=32).double().eval()
    tokens, labels = make_pairs(P)
    return m, dict(tokens=tokens, labels=labels, p=P)


def test_margins_and_flip():
    L = torch.tensor([[3., 1., 0.], [0., 2., 5.]], dtype=torch.double)
    y = torch.tensor([0, 1])
    assert torch.allclose(margins(L, y), torch.tensor([2., -3.], dtype=torch.double))
    imp = importance_from_logits(L, torch.tensor([[0., 1., 3.], [0., 4., 1.]], dtype=torch.double), y)
    assert imp["flip"].tolist() == [1.0, 0.0]                 # row 0 correct->wrong; row 1 was already wrong
    assert torch.allclose(imp["margin_drop"], torch.tensor([2. + 3., -3. - 3.], dtype=torch.double))


def test_head_and_neuron_ablation_change_only_the_target():
    m, d = tiny()
    h = head_ablated(m, 2)
    assert (h.blocks[0].W_O[2] == 0).all() and torch.equal(h.blocks[0].W_O[1], m.blocks[0].W_O[1]) and (m.blocks[0].W_O[2] != 0).any()
    n = neurons_ablated(m, [3, 5])
    assert (n.blocks[0].W_out[[3, 5]] == 0).all() and torch.equal(n.blocks[0].W_out[4], m.blocks[0].W_out[4])
    L, Lh = grid_forward(m, d["tokens"]), grid_forward(h, d["tokens"])
    assert not torch.allclose(L, Lh)


def test_ablating_nothing_gives_zero_importance():
    m, d = tiny()
    L = grid_forward(m, d["tokens"])
    imp = importance_from_logits(L, L, d["labels"])
    assert imp["margin_drop"].abs().max() == 0 and imp["ce_increase"].abs().max() == 0 and imp["flip"].sum() == 0


def test_circuit_importance_shapes_and_controls():
    m, d = tiny()
    grid = FourierGrid(P, "cpu")
    imp, sets = circuit_importance(m, d, grid, [1, 2], n_random=3, seed=0)
    assert len(sets) == 3 and all(len(s) == 2 and not set(s) & {1, 2} for s in sets)
    n = P * P
    for k in ("emb_margin_drop", "logit_margin_drop", "emb_flip", "emb_margin_specific", "margin_full", "embrand_margin_drop_mean"):
        assert imp[k].shape == (n,)
    assert torch.allclose(imp["emb_margin_specific"], imp["emb_margin_drop"] - imp["embrand_margin_drop_mean"])


def test_teacher_baselines_consistent():
    L = torch.randn(20, 7, dtype=torch.double); y = torch.randint(0, 7, (20,))
    b = teacher_baselines(L, y, 1.0)
    assert (b["t_entropy"] >= 0).all() and (b["t_maxprob"] <= 1).all() and torch.allclose(b["t_margin"], margins(L, y))


def test_first_sustained_correct_and_censoring():
    ok = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1, 0]], dtype=bool)   # 5 checkpoints x 3 examples
    steps = np.array([0, 10, 20, 30, 40])
    out = first_sustained_correct(ok, steps)
    assert out[0] == 30 and out[1] == 20 and np.isnan(out[2])    # ex0: wrong at ckpt 0-2 then right, but ckpt1 (step10) was right -> sustained from 30
    ok2 = np.array([[1, 1], [1, 0], [1, 1]], dtype=bool)
    assert first_sustained_correct(ok2, np.array([0, 1, 2])).tolist()[0] == 0 and first_sustained_correct(ok2, np.array([0, 1, 2]))[1] == 2


def test_auc_loss_constant_and_window():
    steps = np.array([0, 10, 20, 40]); ce = np.array([[2.0], [2.0], [2.0], [9.0]])
    assert np.allclose(auc_loss(ce, steps, 20), 2.0)


def test_residualize_by_class_has_zero_class_means():
    rng = np.random.default_rng(0); cls = rng.integers(0, 5, 500); x = rng.normal(size=500) + cls
    r = residualize_by_class(x, cls, 5)
    assert all(abs(r[cls == c].mean()) < 1e-10 for c in range(5))


def test_rank_norm_range_and_ties():
    r = rank_norm(np.array([5., 1., 3., 3.]))
    assert r.min() > -0.5 and r.max() <= 0.5 and r[0] > r[2] == r[3] > r[1]


def test_target_encode_shrinks_to_global_mean():
    cls = np.array([0, 0, 1]); y = np.array([1., 3., 10.])
    tr, te = target_encode(cls, y, np.array([0, 2]), 3, shrink=5.0)
    assert te[1] == y.mean() and abs(tr[0] - (4 + 5 * y.mean()) / 7) < 1e-12


def test_cv_spearman_credits_signal_and_not_noise():
    rng = np.random.default_rng(0); n = 800
    cls = rng.integers(0, 10, n); sig = rng.normal(size=n); y = sig + 0.3 * rng.normal(size=n) + 0.3 * cls
    s_with = cv_spearman(rank_norm(sig)[:, None], y, cls, 10)
    s_without = cv_spearman(np.zeros((n, 0)), y, cls, 10)
    s_noise = cv_spearman(rank_norm(rng.normal(size=n))[:, None], y, cls, 10)
    assert s_with > s_without + 0.3 and abs(s_noise - s_without) < 0.05

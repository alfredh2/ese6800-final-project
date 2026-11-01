import math
import numpy as np
import pytest
import torch
from src.analysis.circuits import (FourierGrid, ablate_embedding, ablation_report, component_directions, excluded_logits,
                                   grid_forward, keep_only_embedding, make_controls, neuron_frequency_stats,
                                   restricted_logits, select_key_frequencies, subset_metrics)
from src.config import ModelConfig
from src.data import make_pairs
from src.model import build_model

P = 113


@pytest.fixture(scope="module")
def grid():
    return FourierGrid(P)


def _cos_logits(w, scale=5.0):
    a = torch.arange(P).repeat_interleave(P).double(); b = torch.arange(P).repeat(P).double(); c = torch.arange(P).double()
    return scale * torch.cos(2 * math.pi * w * (a + b)[:, None] / P - 2 * math.pi * w * c[None] / P)


def test_component_directions_orthonormal_and_zero_mean(grid):
    U = torch.cat([grid.U_cos, grid.U_sin])
    assert torch.allclose(U @ U.T, torch.eye(2 * (P // 2), dtype=torch.float64), atol=1e-10)
    assert U.sum(1).abs().max() < 1e-10
    # direction equals cos(w(a+b)) up to normalization
    a = torch.arange(P).repeat_interleave(P).double(); b = torch.arange(P).repeat(P).double()
    ref = torch.cos(2 * math.pi * 6 * (a + b) / P); ref /= ref.norm()
    assert torch.allclose(grid.U_cos[5], ref, atol=1e-10)


def test_projection_idempotent_and_exact_for_pure_component(grid):
    L = _cos_logits(7)
    assert torch.allclose(grid.project(L, [7]), L, atol=1e-9)  # logits live entirely in freq-7 (a+b) components
    assert grid.project(L, [3]).abs().max() < 1e-9
    R = torch.randn(P * P, P, dtype=torch.float64)
    Pk = grid.project(R, [2, 9, 40])
    assert torch.allclose(grid.project(Pk, [2, 9, 40]), Pk, atol=1e-9)
    assert torch.allclose(grid.project(R, []), torch.zeros_like(R))


def test_restricted_excluded_definitions(grid):
    _, y = make_pairs(P)
    L = _cos_logits(7) + 0.5 * _cos_logits(11) + 3.0  # + constant bias
    # restricted to the true frequencies keeps the answer; bias correction restores the constant
    assert torch.allclose(restricted_logits(L, grid, [7, 11]), L, atol=1e-9)
    assert (restricted_logits(L, grid, [7, 11]).argmax(1) == y).all()
    # excluded removes them (leaving only the constant): chance behaviour
    ex = excluded_logits(L, grid, [7, 11])
    assert torch.allclose(ex, torch.full_like(L, 3.0), atol=1e-9)
    # restricting to an irrelevant frequency drops accuracy to chance-ish; empty restriction == column means
    assert (restricted_logits(L, grid, [30]).argmax(1) == y).double().mean() < 0.1
    # excluding the empty set changes nothing
    assert torch.equal(excluded_logits(L, grid, []), L)


def test_neuron_frequency_selection_recovers_planted_frequencies(grid):
    a = torch.arange(P).repeat_interleave(P).double(); b = torch.arange(P).repeat(P).double()
    ws = [4, 4, 9, 20, 20, 20]
    acts = torch.stack([torch.relu(torch.cos(2 * math.pi * w * (a + b) / P + 0.3 * i)) for i, w in enumerate(ws)], 1)
    best, frac = neuron_frequency_stats(acts, grid)
    assert best.tolist() == ws and (frac > 0.5).all()
    assert select_key_frequencies(best) == [4, 9, 20]
    assert select_key_frequencies(best, min_neurons=2) == [4, 20]


def test_subset_metrics_margin_and_loss():
    L = torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 3.0]], dtype=torch.float64)
    y = torch.tensor([0, 1])
    m = subset_metrics(L, y, torch.tensor([0, 1]))
    assert m["acc"] == 0.5
    assert m["margin_mean"] == pytest.approx((2.0 + (0.0 - 3.0)) / 2)


def test_controls_exclude_key_and_match_size():
    energy = np.linspace(1, 56, 56)
    rnd, matched, ratio = make_controls(energy, [5, 8], 10, 0)
    assert all(len(s) == 2 and not set(s) & {5, 8} for s in rnd) and len(matched) == 2 and not set(matched) & {5, 8}
    assert rnd == make_controls(energy, [5, 8], 10, 0)[0]  # seeded


@pytest.fixture(scope="module")
def tiny():
    m = build_model(ModelConfig(d_model=32, n_heads=4, d_mlp=64, init_seed=0), P)
    tokens, labels = make_pairs(P)
    data = dict(tokens=tokens, labels=labels, train=torch.arange(0, 3000), val=torch.arange(3000, 4000), p=P)
    return m, data


def test_no_ablation_leaves_model_unchanged(tiny, grid):
    m, data = tiny
    L = grid_forward(m, data["tokens"])
    assert torch.allclose(grid_forward(ablate_embedding(m, [], grid), data["tokens"]), L, atol=1e-10)
    assert torch.equal(excluded_logits(L, grid, []), L)
    keep_all = keep_only_embedding(m, range(1, P // 2 + 1), grid)
    assert torch.allclose(grid_forward(keep_all, data["tokens"]), L, atol=1e-5)


def test_embedding_ablation_preserves_other_parameters_and_real_values(tiny, grid):
    m, _ = tiny
    a = ablate_embedding(m, [3, 7], grid)
    for (n, p0), (_, p1) in zip(m.named_parameters(), a.named_parameters()):
        if n != "W_E":
            assert torch.equal(p0, p1)
    assert torch.equal(a.W_E[P], m.W_E[P]) and torch.isfinite(a.W_E).all() and a.W_E.dtype == m.W_E.dtype
    assert not torch.equal(a.W_E[:P], m.W_E[:P])


def test_ablating_all_numeric_components_gives_input_independent_output(tiny, grid):
    m, data = tiny
    a = ablate_embedding(m, range(1, P // 2 + 1), grid)  # only the DC component of the number embedding survives
    L = grid_forward(a, data["tokens"])
    assert (L - L[0:1]).abs().max() < 1e-4  # every (a, b) now looks identical to the network
    z = ablate_embedding(m, range(1, P // 2 + 1), grid, remove_dc=True)
    Lz = grid_forward(z, data["tokens"])
    assert (Lz - Lz[0:1]).abs().max() < 1e-4


def test_ablation_report_runs_and_empty_controls(tiny, grid):
    m, data = tiny
    rep = ablation_report(m, data, grid, [3, 10], extra_sets=[[20]], n_random=5, seed=0)
    assert rep["logit"]["key_all"]["val_loss"] >= 0 and set(rep) >= {"baseline", "logit", "embed"}
    assert set(rep["embed"]["key_single"]) == {3, 10}


def test_controls_capped_for_diffuse_key_sets():
    energy = np.linspace(1, 56, 56)
    key = list(range(1, 31))                      # 30 key frequencies -> only 26 non-key ones
    rnd, matched, ratio = make_controls(energy, key, 5, 0)
    assert all(len(s) == 26 and not set(s) & set(key) for s in rnd) and len(matched) == 26 and np.isfinite(ratio)
    rnd, matched, ratio = make_controls(energy, list(range(1, 57)), 5, 0)   # no non-key frequency at all
    assert rnd == [] and matched == [] and np.isnan(ratio)

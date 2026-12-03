import math
import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analysis.progress import (attention_score, by_layer, component_attribution, first_sustained,
                                   head_ablation_hook, layer_matched_controls, mean_z)
from src.seq_model import SeqModelConfig, build_seq_model

VOCAB, SEQ = 16, 24


def model(seed=0):
    return build_seq_model(SeqModelConfig(d_model=32, n_heads=4, init_seed=seed), VOCAB, SEQ)


def tokens(batch=6, seed=0):
    return torch.randint(0, VOCAB, (batch, SEQ), generator=torch.Generator().manual_seed(seed))


# ------------------------------------------------------------------ structural
def test_attention_score_on_planted_patterns():
    Q = 5
    prev = torch.zeros(Q, Q)
    prev[0, 0] = 1
    for k in range(1, Q):
        prev[k, k - 1] = 1                                         # head 0: exact previous-token head
    uniform = torch.tril(torch.ones(Q, Q))
    uniform = uniform / uniform.sum(-1, keepdim=True)              # head 1: uniform causal attention
    pattern = torch.stack([prev, uniform])[None].expand(2, -1, -1, -1)   # [B=2, H=2, Q, K]
    k = torch.arange(Q)
    target, query = k[None, :] == k[:, None] - 1, k >= 1
    s = attention_score(pattern, target, query)
    assert s.shape == (2,) and s.dtype == torch.float64
    assert s[0] == pytest.approx(1.0)
    assert s[1] == pytest.approx(sum(1 / (q + 1) for q in range(1, Q)) / (Q - 1))


def test_attention_score_accepts_batched_masks_and_returns_nan_without_queries():
    pattern = torch.rand(3, 2, 4, 4).softmax(-1)
    target = torch.ones(3, 4, 4, dtype=torch.bool)
    s = attention_score(pattern, target, torch.ones(3, 4, dtype=torch.bool))
    torch.testing.assert_close(s, torch.ones(2, dtype=torch.float64))   # all keys are targets -> rows sum to 1
    assert all(math.isnan(v) for v in attention_score(pattern, target, torch.zeros(4, dtype=torch.bool)).tolist())


# ------------------------------------------------------------------ hooks
def test_identity_hook_leaves_logits_unchanged():
    m, t = model(), tokens()
    with torch.no_grad():
        torch.testing.assert_close(m(t), m(t, z_hook=lambda layer, z: z), rtol=0, atol=0)


def test_zero_hook_equals_zeroing_the_heads_W_O_slice():
    m, t = model(), tokens()
    with torch.no_grad():
        hooked = m(t, z_hook=head_ablation_hook([(1, 2), (0, 3)], mode="zero"))
        m.blocks[1].W_O[2] = 0
        m.blocks[0].W_O[3] = 0
        torch.testing.assert_close(hooked, m(t))


def test_mean_hook_makes_the_head_output_identical_across_the_batch_and_spares_other_heads():
    m, t = model(), tokens()
    with torch.no_grad():
        _, cache = m(t, return_cache=True)
        means = mean_z(cache, 2)
        _, ab = m(t, return_cache=True, z_hook=head_ablation_hook([(0, 1)], "mean", means))
    z = ab["blocks.0.z"]
    torch.testing.assert_close(z[:, 1], means[0][1].expand_as(z[:, 1]))     # replaced by the batch mean
    torch.testing.assert_close(z[:, [0, 2, 3]], cache["blocks.0.z"][:, [0, 2, 3]])   # untouched in layer 0
    assert not torch.allclose(ab["blocks.1.z"], cache["blocks.1.z"])        # downstream layer sees the change


def test_mean_hook_requires_means():
    with pytest.raises(AssertionError):
        head_ablation_hook([(0, 0)], "mean")


# ------------------------------------------------------------------ controls
def test_layer_matched_controls_enumerate_small_spaces_and_exclude_the_circuit():
    circuit = [(0, 1), (1, 3)]
    ctrl = layer_matched_controls(circuit, n_layers=2, n_heads=4, n_random=20)
    assert len(ctrl) == 9                                         # 3 other heads per layer, one from each
    for c in ctrl:
        assert {l: len(h) for l, h in by_layer(c).items()} == {0: 1, 1: 1}
        assert not set(c) & set(circuit)
    assert len({tuple(c) for c in ctrl}) == 9


def test_layer_matched_controls_sample_distinct_deterministic_sets_in_large_spaces():
    circuit = [(0, 0), (0, 1), (1, 0)]
    a = layer_matched_controls(circuit, 2, 16, n_random=10, seed=3)
    b = layer_matched_controls(circuit, 2, 16, n_random=10, seed=3)
    assert a == b and len({tuple(c) for c in a}) == 10
    for c in a:
        assert {l: len(h) for l, h in by_layer(c).items()} == {0: 2, 1: 1} and not set(c) & set(circuit)
    assert layer_matched_controls([(0, 0), (0, 1)], 1, n_heads=3) == []   # only one other head: impossible


# ------------------------------------------------------------------ attribution
def test_component_attribution_reports_drops_and_ablating_nothing_changes_nothing():
    m, t = model(), tokens()
    behavior = lambda logits: float(logits[:, :, 0].mean())
    att = component_attribution(m, t, behavior, [(1, 0)], controls=[[(1, 1)], []], mode="mean")
    with torch.no_grad():
        assert att["full"] == pytest.approx(behavior(m(t)))
    assert att["drop"] == pytest.approx(att["full"] - att["ablated"])
    assert att["control_ablated"][1] == pytest.approx(att["full"])   # empty set = intact model
    assert len(att["control_ablated"]) == 2


def test_frac_removed_is_nan_when_the_behavior_is_not_positive():
    m, t = model(), tokens()
    att = component_attribution(m, t, lambda logits: -1.0, [(0, 0)], controls=[[(0, 1)]])
    assert math.isnan(att["frac_removed"]) and math.isnan(att["control_frac_removed_mean"])


# ------------------------------------------------------------------ temporal
ROWS = [dict(step=s, v=v) for s, v in [(0, 0), (25, 1), (50, 1), (75, 0), (100, 1), (150, 1), (250, 1), (300, 0)]]


def test_first_sustained_uses_a_step_window_and_resets_on_interruption():
    ok = lambda r: r["v"] == 1
    assert first_sustained(ROWS, ok, 0) == 25        # first hit
    assert first_sustained(ROWS, ok, 25) == 25       # 25 -> 50 spans 25 steps
    assert first_sustained(ROWS, ok, 50) == 100      # the 25-50 run is interrupted at 75
    assert first_sustained(ROWS, ok, 150) == 100     # 100 -> 250
    assert first_sustained(ROWS, ok, 200) is None    # the run ends before spanning 200 steps: never fabricated


def test_first_sustained_is_independent_of_checkpoint_density():
    ok = lambda r: r["v"] == 1
    sparse = [dict(step=s, v=int(s >= 1000)) for s in range(0, 3001, 250)]
    dense = [dict(step=s, v=int(s >= 1000)) for s in range(0, 3001, 25)]
    assert first_sustained(sparse, ok, 500) == first_sustained(dense, ok, 500) == 1000

import math
import os
import sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_data import (SeqDataConfig, icl_score, lm_losses, position_masks, sample_tokens, transition_matrix,
                          uniform_loss)

CFG = SeqDataConfig(vocab=16, seq_len=64, period_min=8, period_max=24)


def gen(seed=0):
    g = torch.Generator()
    g.manual_seed(seed)
    return g


def test_repeat_structure_matches_each_sequences_period():
    tokens, period = sample_tokens(CFG, 32, gen())
    assert tokens.shape == (32, CFG.seq_len) and period.shape == (32,)
    assert tokens.min() >= 0 and tokens.max() < CFG.vocab
    for b in range(32):
        p = int(period[b])
        assert torch.equal(tokens[b, p:], tokens[b, : CFG.seq_len - p])  # exact tiling at this sequence's period


def test_periods_vary_so_a_fixed_positional_offset_cannot_work():
    _, period = sample_tokens(CFG, 64, gen())
    assert period.unique().numel() > 1
    assert CFG.period_min <= int(period.min()) and int(period.max()) <= CFG.period_max
    fixed = SeqDataConfig(vocab=16, seq_len=64, period_min=12, period_max=12)
    _, p2 = sample_tokens(fixed, 16, gen())
    assert p2.unique().tolist() == [12]  # the deliberate positional-shortcut control


def test_masks_partition_induction_and_baseline_positions():
    _, period = sample_tokens(CFG, 16, gen())
    ind, base = position_masks(period, CFG.seq_len)
    assert ind.shape == base.shape == (16, CFG.seq_len - 1)
    assert not (ind & base).any()  # disjoint
    i = torch.arange(1, CFG.seq_len)[None, :].expand_as(ind)
    p = period[:, None]
    assert torch.equal(ind, i >= p + 1) and torch.equal(base, i <= p - 1)
    assert torch.equal(~(ind | base), i == p)  # i == period is neither: no earlier occurrence yet
    assert ind.sum(1).min() > 0 and base.sum(1).min() > 0


def test_induction_positions_have_a_copyable_earlier_occurrence():
    tokens, period = sample_tokens(CFG, 16, gen())
    ind, _ = position_masks(period, CFG.seq_len)
    for b in range(16):
        p = int(period[b])
        for i in torch.nonzero(ind[b])[:, 0].tolist():
            i += 1  # mask index j corresponds to prediction index i = j + 1
            assert tokens[b, i - 1] == tokens[b, i - 1 - p]  # the current token occurred earlier
            assert tokens[b, i] == tokens[b, i - p]          # and what followed it is the target


def test_sampling_is_deterministic_and_seed_dependent():
    a, pa = sample_tokens(CFG, 8, gen(0))
    b, pb = sample_tokens(CFG, 8, gen(0))
    c, _ = sample_tokens(CFG, 8, gen(1))
    assert torch.equal(a, b) and torch.equal(pa, pb)
    assert not torch.equal(a, c)


def test_transition_matrix_is_fixed_by_seed_and_absent_without_markov():
    assert transition_matrix(CFG) is None  # markov_alpha = 0 -> i.i.d. uniform tokens
    cfg = SeqDataConfig(vocab=8, seq_len=32, period_min=8, period_max=8, markov_alpha=0.05)
    T1, T2 = transition_matrix(cfg), transition_matrix(cfg)
    assert torch.equal(T1, T2)
    np.testing.assert_allclose(T1.sum(1).numpy(), np.ones(8), atol=1e-12)
    other = transition_matrix(SeqDataConfig(vocab=8, seq_len=32, period_min=8, period_max=8,
                                            markov_alpha=0.05, matrix_seed=1))
    assert not torch.equal(T1, other)


def test_uniform_tokens_are_uniform_and_markov_tokens_are_predictable():
    tokens, _ = sample_tokens(SeqDataConfig(vocab=8, seq_len=32, period_min=8, period_max=8), 400, gen())
    freq = torch.bincount(tokens[:, :8].reshape(-1), minlength=8).double() / (400 * 8)
    assert (freq - 1 / 8).abs().max() < 0.03  # i.i.d. uniform base tokens

    cfg = SeqDataConfig(vocab=8, seq_len=32, period_min=8, period_max=8, markov_alpha=0.05)
    T = transition_matrix(cfg)
    tok, _ = sample_tokens(cfg, 400, gen())
    base = tok[:, :8]  # one period, so no wrap-boundary pairs
    nll = -T[base[:, :-1].reshape(-1), base[:, 1:].reshape(-1)].log().mean()
    assert nll < 0.5 * math.log(8)  # peaked rows: observed transitions are far more likely than chance


def test_lm_losses_match_flat_cross_entropy_and_align_with_targets():
    tokens, _ = sample_tokens(CFG, 4, gen())
    torch.manual_seed(0)
    logits = torch.randn(4, CFG.seq_len, CFG.vocab)
    out = lm_losses(logits, tokens)
    assert out.shape == (4, CFG.seq_len - 1) and out.dtype == torch.float64
    ref = torch.nn.functional.cross_entropy(logits[:, :-1].double().reshape(-1, CFG.vocab),
                                            tokens[:, 1:].reshape(-1), reduction="none").view(4, -1)
    torch.testing.assert_close(out, ref)
    # position j of the output scores the prediction of token j + 1
    j, b = 5, 2
    single = torch.nn.functional.cross_entropy(logits[b, j].double()[None], tokens[b, j + 1][None])
    torch.testing.assert_close(out[b, j], single.double())


def test_perfect_predictions_give_near_zero_loss_on_induction_positions():
    tokens, period = sample_tokens(CFG, 8, gen())
    ind, base = position_masks(period, CFG.seq_len)
    oracle = torch.nn.functional.one_hot(tokens, CFG.vocab).double() * 30.0  # predicts the token AT each position
    shifted = torch.zeros_like(oracle)
    shifted[:, :-1] = oracle[:, 1:]  # a perfect next-token predictor
    losses = lm_losses(shifted, tokens)
    assert float(losses[ind].max()) < 1e-6
    assert icl_score(losses, ind, base) < 1e-6  # both masks near zero -> no induction advantage to report


def test_icl_score_is_baseline_minus_induction_and_handles_empty_masks():
    losses = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float64)
    base = torch.tensor([[True, True, False, False]])
    ind = torch.tensor([[False, False, True, True]])
    assert icl_score(losses, ind, base) == pytest.approx(1.5 - 3.5)
    assert math.isnan(icl_score(losses, torch.zeros_like(ind), base))


def test_uniform_loss_reference():
    assert uniform_loss(CFG) == pytest.approx(math.log(16))


def test_config_rejects_impossible_geometry():
    with pytest.raises(AssertionError):
        SeqDataConfig(vocab=16, seq_len=16, period_min=8, period_max=15)  # no induction position left
    with pytest.raises(AssertionError):
        SeqDataConfig(vocab=16, seq_len=64, period_min=20, period_max=10)  # empty period range
    with pytest.raises(AssertionError):
        SeqDataConfig(vocab=16, seq_len=64, period_min=1, period_max=10)  # no baseline position

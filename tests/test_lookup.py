"""Lookup-family measures, validated on a planted lag head: L0H0 attends from position p to p - (lag - 1) by
position and maps the attended token through pi into the output; every other weight is zero."""
import math
import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analysis.lookup import lag_masks, lookup_milestones, lookup_progress
from src.seq_data import SeqDataConfig, lookup_batch, lookup_permutation
from src.seq_model import SeqModelConfig, build_seq_model

C = 60.0


def cfg(lag=2, kind="perm", mode="block"):
    return SeqDataConfig(vocab=16, seq_len=30, period_min=4, period_max=10, distinct=True, lookup_frac=0.5,
                         lookup_lag=lag, lookup_block=6, lookup_kind=kind, lookup_mode=mode)


def planted(c, scale=10.0):
    """scale: logit given to pi(attended token). log(1 + pV/(1-p)) makes the dense-mode prediction exactly calibrated
    (marker outputs are suppressed through the constant direction sum_t TOK_t = 1)."""
    V, L = c.model_vocab, c.seq_len
    TOK, POS, OUT = 0, V, V + L
    m = build_seq_model(SeqModelConfig(d_model=2 * V + L, n_heads=2), V, L)   # d_head 33 >= L
    pi = lookup_permutation(c)
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        for t in range(V):
            m.W_E[t, TOK + t] = 1
            m.W_U[OUT + t, t] = 1
        for p in range(L):
            m.W_pos[p, POS + p] = 1
        b0, k = m.blocks[0], c.lookup_lag - 1
        for p in range(L):
            b0.W_Q[0, POS + p, p] = C
            if p + k < L:
                b0.W_K[0, POS + p, p + k] = 1                 # query p matches key p - k
        for t in range(c.vocab):
            b0.W_V[0, TOK + t, t] = 1
            b0.W_O[0, t, OUT + int(pi[t])] = scale
            m.W_U[TOK + t, c.vocab] = m.W_U[TOK + t, c.vocab + 1] = -20.0
    m.eval()
    return m


def batch(c):
    return lookup_batch(c, 64, torch.Generator().manual_seed(0))


def test_lag_masks_on_a_hand_example():
    target, query = lag_masks(seq_len=14, lag=2, block=6, offset=1)
    # content indices 2 and 8 are pi(a) slots -> token indices 3 and 9; queries 2 and 8 look back at 1 and 7
    assert query.nonzero()[:, 0].tolist() == [2, 8]
    assert target.nonzero().tolist() == [[2, 1], [8, 7]]


@pytest.mark.parametrize("lag", [2, 5])
def test_planted_lag_head_is_found_and_solves_the_lookup(lag):
    c = cfg(lag)
    row = lookup_progress(planted(c), batch(c))
    assert row["lag_scores"][0][0] > 0.99 and row["lag_scores"][0][1] < 0.5
    assert row["best_lag_head"] == [0, 0] and row["max_lag_score"] > 0.99
    assert row["lookup_acc"] == 1.0 and row["lookup_solved"] > 0.99


def test_noise_family_cannot_be_solved_by_the_planted_head():
    c = cfg(2, "noise")
    row = lookup_progress(planted(c), batch(c))
    assert row["lookup_acc"] < 0.2 and row["lookup_solved"] < 0       # confidently wrong


def test_random_init_is_at_chance():
    c = cfg()
    m = build_seq_model(SeqModelConfig(d_model=32, n_heads=4), c.model_vocab, c.seq_len)
    row = lookup_progress(m, batch(c))
    # at init the loss is ~ln(18) (two marker outputs), a little above the ln(16) reference: slightly negative
    assert abs(row["lookup_solved"]) < 0.1 and abs(row["lookup_filler_loss"] - math.log(16)) < 0.3
    assert len(row["lag_scores"]) == 2 and len(row["lag_total_by_layer"]) == 2


def test_lookup_milestones():
    rows = [dict(step=s, lookup_solved=.1 if s < 100 else .8, max_lag_score=.2 if s < 50 else .9)
            for s in range(0, 400, 25)]
    assert lookup_milestones(rows, window_steps=50) == dict(lookup=100, lag_attn=50)


def test_lag_masks_cover_every_position_in_dense_mode():
    target, query = lag_masks(seq_len=8, lag=2, block=6, offset=1, mode="dense")
    # content index >= 2 -> token indices 3..7; queries 2..6, each looking one back
    assert query.nonzero()[:, 0].tolist() == [2, 3, 4, 5, 6]
    assert target.nonzero().tolist() == [[q, q - 1] for q in range(2, 7)]


@pytest.mark.parametrize("lag", [2, 5])
def test_calibrated_planted_head_reaches_the_dense_optimum(lag):
    c = cfg(lag, mode="dense")
    p, V = c.lookup_prob, c.vocab
    row = lookup_progress(planted(c, math.log(1 + p * V / (1 - p))), batch(c))
    assert row["max_lag_score"] > 0.99 and row["best_lag_head"] == [0, 0]
    assert row["lookup_acc_on_rule"] == 1.0
    assert abs(row["lookup_solved"] - 1) < 0.03                      # loss at the noisy-rule optimum
    assert row["lookup_optimal_loss"] > 1.5                          # dense optimum is far from 0


def test_noise_dense_family_is_unsolvable():
    c = cfg(2, "noise", "dense")
    row = lookup_progress(planted(c, math.log(1 + 0.5 * 16 / 0.5)), batch(c))
    assert row["lookup_solved"] < 0.05

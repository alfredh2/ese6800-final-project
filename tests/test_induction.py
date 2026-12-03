"""Induction measures, validated on a hand-built model that implements induction exactly.

Planted model (2 layers, 2 heads each, attention-only). Residual subspaces: token one-hot [TOK], position
one-hot [POS], previous token [PREV], output [OUT].
  L0H0  previous-token head: query = position p, key = position p' with score high iff p' = p - 1; copies the
        attended token into PREV.
  L1H0  induction head: query = current token, key = PREV, so position m scores high iff tokens[m-1] equals the
        current token; key position 0 is suppressed (its PREV is not a real previous token), using the constant
        direction sum_t TOK_t = 1. Copies the attended token into OUT, which W_U reads.
  L0H1, L1H1  inert (all-zero weights): the circuit's layer-matched controls.
Zero-ablating L0H0 turns L1H0 into a copier that attends to every earlier position: the negative controls.
"""
import json
import math
import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analysis.induction import (InductionThresholds, head_scores, induction_behaviors, induction_masks,
                                    induction_milestones, induction_progress, previous_token_masks,
                                    select_induction_circuit)
from src.analysis.progress import head_ablation_hook
from src.seq_data import SeqDataConfig, paired_batch
from src.seq_model import SeqModelConfig, build_seq_model

V, L, C, S = 8, 12, 60.0, 10.0           # vocab, length, attention sharpness, output scale
TOK, POS, PREV, OUT = 0, V, V + L, 2 * V + L
D = 3 * V + L                            # 36 -> d_head 18 with 2 heads


def planted_model():
    m = build_seq_model(SeqModelConfig(d_model=D, n_heads=2), V, L)
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
        for t in range(V):
            m.W_E[t, TOK + t] = 1
            m.W_U[OUT + t, t] = 1
        for p in range(L):
            m.W_pos[p, POS + p] = 1
        b0, b1 = m.blocks
        for p in range(L):                                   # L0H0: previous-token head
            b0.W_Q[0, POS + p, p] = C
            if p + 1 < L:
                b0.W_K[0, POS + p, p + 1] = 1
        for t in range(V):
            b0.W_V[0, TOK + t, t] = 1
            b0.W_O[0, t, PREV + t] = 1
            b1.W_Q[0, TOK + t, t] = C                        # L1H0: induction head
            b1.W_K[0, PREV + t, t] = 1
            b1.W_Q[0, TOK + t, V] = 1                        # constant query direction ...
            b1.W_V[0, TOK + t, t] = 1
            b1.W_O[0, t, OUT + t] = S
        b1.W_K[0, POS + 0, V] = -C                           # ... suppresses key position 0
    m.eval()
    return m


def batch(distinct=True, n=256, seed=0):
    cfg = SeqDataConfig(vocab=V, seq_len=L, period_min=3, period_max=6, distinct=distinct)
    return paired_batch(cfg, n, torch.Generator().manual_seed(seed))


def gap(model, b, hook=None):
    with torch.no_grad():
        return induction_behaviors(b)["gap"](model(b["tokens"], z_hook=hook))


def test_masks_on_a_hand_example():
    t = torch.tensor([[0, 1, 2, 0, 1, 2]])
    target, query = induction_masks(t)
    assert query[0].tolist() == [False, False, False, True, True, True]
    assert target[0, 3].nonzero()[:, 0].tolist() == [1]         # after the earlier 0 comes position 1
    assert target[0, 5].nonzero()[:, 0].tolist() == [3]         # after the earlier 2 comes position 3
    acc = torch.tensor([[4, 4, 4]])                               # accidental repeats count as well
    ta, qa = induction_masks(acc)
    assert qa[0].tolist() == [False, True, True] and ta[0, 2].nonzero()[:, 0].tolist() == [1, 2]
    pt, pq = previous_token_masks(4)
    assert pq.tolist() == [False, True, True, True] and pt[2].nonzero()[:, 0].tolist() == [1]


def test_planted_model_is_scored_as_an_induction_circuit():
    m, b = planted_model(), batch()
    with torch.no_grad():
        _, cache = m(b["tokens"], return_cache=True)
    prev, ind = head_scores(cache, b["tokens"][: b["n"]], 2)
    assert prev[0][0] > 0.99 and prev[0][1] < 0.5               # L0H0 is the previous-token head
    assert ind[1][0] > 0.99 and ind[1][1] < 0.5                 # L1H0 is the induction head
    assert ind[0][0] < 0.5                                       # one layer cannot do prefix matching
    assert select_induction_circuit(prev, ind) == [(0, 0), (1, 0)]


def test_planted_model_ablations_remove_the_gap_and_controls_do_not():
    m, b = planted_model(), batch()
    row = induction_progress(m, b, circuit=[(0, 0), (1, 0)])
    assert row["gap"] > 5 and row["loss_induction"] < 0.01      # perfect on repeats, confidently wrong on controls
    assert row["circuit_frac_removed"] > 0.9
    assert row["n_controls"] == 1 and abs(row["control_frac_removed_mean"]) < 1e-9   # inert heads carry nothing
    assert row["per_head"]["L1H0"]["frac_removed"] > 0.9
    assert row["prev_head_frac_removed"] > 0.8                   # the K-composition signature of induction
    assert abs(row["prev_head_control_frac_removed_mean"]) < 1e-9
    assert row["own_circuit"] == [[0, 0], [1, 0]]
    assert math.isnan(row["gap_frac"])                           # no reference given
    json.dumps(row)                                              # loggable as is


def test_gap_frac_uses_the_reference():
    m, b = planted_model(), batch()
    row = induction_progress(m, b, reference_gap=2.0)
    assert row["gap_frac"] == pytest.approx(row["gap"] / 2.0)


def _copier(kind):
    """Planted model with the previous-token head zero-ablated: L1H0 then attends to earlier positions without regard
    to order. kind: 'count' (every position equally), 'ignore0' (all but position 0), 'recency' (later ones more)."""
    m = planted_model()
    with torch.no_grad():
        if kind in ("count", "recency"):
            m.blocks[1].W_K[0, POS + 0, V] = 0
        if kind == "recency":
            for p in range(L):
                m.blocks[1].W_K[0, POS + p, V] = 0.15 * p * (18 ** .5)
    return m


def test_count_based_copier_has_exactly_zero_gap_but_a_large_raw_icl_score():
    m, b = _copier("count"), batch()
    hook = head_ablation_hook([(0, 0)], "zero")
    assert abs(gap(m, b, hook)) < 1e-9                          # the shuffled control nulls count-based copying exactly
    with torch.no_grad():
        raw = induction_behaviors(b)["icl"](m(b["tokens"], z_hook=hook))
    assert raw > 1.0                                             # while the raw ICL score credits it heavily


@pytest.mark.parametrize("kind,max_share", [("recency", 0.05), ("ignore0", 0.1)])
def test_position_weighted_copiers_leak_only_a_small_share_of_the_gap(kind, max_share):
    b = batch()
    intact = gap(planted_model(), b)
    leak = gap(_copier(kind), b, head_ablation_hook([(0, 0)], "zero"))
    assert 0 < leak < max_share * intact


def test_seen_matched_score_needs_accidental_repeats():
    m = planted_model()
    assert induction_progress(m, batch(distinct=True))["n_baseline_seen"] == 0
    row = induction_progress(m, batch(distinct=False))
    assert row["n_baseline_seen"] > 100 and row["icl_seen"] > 0


def test_behaviors_match_the_progress_row():
    m, b = planted_model(), batch(distinct=False)
    row = induction_progress(m, b)
    with torch.no_grad():
        lg = m(b["tokens"])
    fns = induction_behaviors(b)
    assert fns["gap"](lg) == pytest.approx(row["gap"])
    assert fns["icl_seen"](lg) == pytest.approx(row["icl_seen"]) and fns["icl"](lg) == pytest.approx(row["icl"])


def test_random_init_model_has_no_induction():
    m = build_seq_model(SeqModelConfig(d_model=32, n_heads=4), V, L)
    row = induction_progress(m, batch(), circuit=[(0, 0), (1, 0)])
    assert abs(row["gap"]) < 0.05 and abs(row["icl_frac"]) < 0.05
    assert row["max_induction_l1plus"] < 0.5
    assert {"circuit_frac_removed", "per_head", "prev_head_frac_removed"} <= set(row)


def _row(step, prev, ind, g, seen=None, raw=None, frac=None, ctrl=None, prev_frac=None):
    r = dict(step=step, max_prev_token_l0=prev, max_induction_l1plus=ind, gap=g,
             icl_seen_frac=g if seen is None else seen, icl_frac=g if raw is None else raw)
    if frac is not None:
        r.update(circuit_frac_removed=frac, control_frac_removed_mean=ctrl)
    if prev_frac is not None:
        r.update(prev_head_frac_removed=prev_frac, prev_head_control_frac_removed_mean=ctrl)
    return r


def test_milestones_order_window_and_default_reference():
    th = InductionThresholds(window_steps=50)
    rows = [_row(0, .1, .1, 0, 0, 0, 0, 0), _row(25, .6, .1, 0, frac=0, ctrl=0), _row(50, .7, .2, .05, frac=.2, ctrl=0),
            _row(75, .8, .6, .3, frac=.7, ctrl=0), _row(100, .9, .7, .6, frac=.9, ctrl=.02),
            _row(125, .9, .8, .7, frac=.95, ctrl=.2), _row(150, .9, .8, 1.0, frac=.95, ctrl=.2)]
    ms = induction_milestones(rows, th)
    assert ms["reference_gap"] == 1.0                            # the run's final gap
    assert ms["prev_token"] == 25 and ms["induction_attn"] == 75 and ms["icl"] == 100
    assert ms["dependence"] is None                  # controls also hurt from 125 on: the 75-100 run spans only 25 steps
    assert induction_milestones(rows, InductionThresholds(window_steps=25))["dependence"] == 75
    assert "prev_token_dependence" not in ms
    assert ms["thresholds"]["window_steps"] == 50


def test_milestones_with_an_external_reference_and_an_unusable_one():
    rows = [_row(s, .9, .9, g) for s, g in zip(range(0, 300, 25), [0, .5, 1, 1.5, 2, 2, 2, 2, 2, 2, 2, 2])]
    th = InductionThresholds(window_steps=50)
    assert induction_milestones(rows, th)["icl"] == 50                       # 50% of the run's own final gap (2)
    assert induction_milestones(rows, th, reference_gap=4.0)["icl"] == 100   # 50% of a teacher's gap of 4
    none = induction_milestones([_row(s, .9, .9, 0.0) for s in range(0, 300, 25)], th)
    assert none["icl"] is None and none["reference_gap"] is None


def test_raw_and_gap_milestones_can_differ():
    """A copier of seen tokens reaches the raw-ICL threshold early, without any paired gap."""
    rows = [_row(s, .9, .2, 0.0 if s < 200 else 1.0, raw=.6) for s in range(0, 400, 25)]
    ms = induction_milestones(rows, InductionThresholds(window_steps=50))
    assert ms["icl_raw"] == 0 and ms["icl"] == 200


def test_prev_token_dependence_milestone():
    rows = [_row(s, .9, .9, 1.0, frac=.95, ctrl=0.0, prev_frac=.2 if s < 100 else .8) for s in range(0, 300, 25)]
    ms = induction_milestones(rows, InductionThresholds(window_steps=50))
    assert ms["dependence"] == 0 and ms["prev_token_dependence"] == 100


def test_milestones_are_none_when_never_reached_and_dependence_needs_circuit_columns():
    rows = [_row(s, .1, .1, .0) for s in range(0, 500, 25)]
    ms = induction_milestones(rows)
    assert ms["prev_token"] is None and ms["induction_attn"] is None and ms["icl"] is None and ms["icl_raw"] is None
    assert "dependence" not in ms
    nan_rows = [_row(s, .9, .9, 1.0, seen=float("nan")) for s in range(0, 500, 25)]
    assert induction_milestones(nan_rows)["icl_seen"] is None    # nan never satisfies a threshold

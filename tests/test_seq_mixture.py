"""Induction / lookup mixtures: sampler, offset handling, and an end-to-end mixture training run."""
import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analysis.seq_runs import sweep_run
from src.seq_data import (SeqDataConfig, lookup_optimal_loss, lookup_permutation, lookup_target_mask, markers, paired_batch,
                          position_masks, sample_lookup, sample_tokens, sample_train_batch, shuffled_control)
from src.seq_train import load_seq_config, load_seq_model, train_seq

MCFG = SeqDataConfig(vocab=16, seq_len=40, period_min=4, period_max=12, distinct=True,
                     lookup_frac=0.5, lookup_lag=2, lookup_block=6)
DCFG = SeqDataConfig(vocab=32, seq_len=64, period_min=8, period_max=24, distinct=True)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def with_(**kw):
    return SeqDataConfig(**{**MCFG.__dict__, **kw})


def test_mixture_geometry_and_backward_compatibility():
    assert (MCFG.offset, MCFG.model_vocab, MCFG.content_len) == (1, 18, 39) and markers(MCFG) == (16, 17)
    assert (DCFG.offset, DCFG.model_vocab, DCFG.content_len) == (0, 32, 64)
    a, _ = sample_tokens(DCFG, 8, gen())
    assert torch.equal(sample_train_batch(DCFG, 8, gen()), a)        # no lookup family: the induction sampler
    for bad in (dict(lookup_lag=6), dict(lookup_lag=1), dict(lookup_kind="x"), dict(lookup_frac=1.5)):
        with pytest.raises(AssertionError):
            with_(**bad)


def test_mixture_induction_sequences_carry_the_marker_and_tile_after_it():
    tokens, period = sample_tokens(MCFG, 16, gen())
    assert (tokens[:, 0] == 16).all() and tokens[:, 1:].max() < 16
    for b in range(16):
        p = int(period[b])
        body = tokens[b, 1:]
        assert torch.equal(body[p:], body[: len(body) - p]) and body[:p].unique().numel() == p


def test_permutation_is_a_fixed_derangement():
    pi = lookup_permutation(MCFG)
    assert sorted(pi.tolist()) == list(range(16)) and not (pi == torch.arange(16)).any()
    assert torch.equal(pi, lookup_permutation(MCFG))
    assert not torch.equal(pi, lookup_permutation(with_(perm_seed=1)))


@pytest.mark.parametrize("lag", [2, 5])
def test_lookup_targets_are_pi_of_the_token_lag_positions_back(lag):
    cfg = with_(lookup_lag=lag)
    tok = sample_lookup(cfg, 32, gen())
    pi = lookup_permutation(cfg)
    i = torch.arange(1, cfg.seq_len)[lookup_target_mask(cfg.seq_len, lag, cfg.lookup_block, cfg.offset)]
    assert (tok[:, 0] == 17).all() and len(i) == len(range(lag, cfg.content_len, cfg.lookup_block))
    assert torch.equal(tok[:, i], pi[tok[:, i - lag]])
    assert ((i - 1) % cfg.lookup_block == lag).all()                  # content index `lag` within every block


def test_noise_lookup_targets_carry_no_mapping():
    cfg = with_(lookup_kind="noise")
    tok = sample_lookup(cfg, 2000, gen())
    i = torch.arange(1, cfg.seq_len)[lookup_target_mask(cfg.seq_len, 2, 6, 1)]
    hit = (tok[:, i] == lookup_permutation(cfg)[tok[:, i - 2]]).double().mean()
    assert abs(float(hit) - 1 / 16) < 0.01


def test_train_batch_mixes_the_families_at_the_requested_rate():
    x = sample_train_batch(MCFG, 4000, gen())
    assert set(x[:, 0].unique().tolist()) == {16, 17}
    assert abs(float((x[:, 0] == 17).double().mean()) - 0.5) < 0.03


def test_offset_masks_and_control_keep_the_marker_and_the_count_profile():
    tokens, period = sample_tokens(MCFG, 16, gen())
    ind, base = position_masks(period, MCFG.seq_len, offset=1)
    c = torch.arange(1, MCFG.seq_len)[None, :] - 1
    assert torch.equal(ind, c >= period[:, None] + 1) and torch.equal(base, (c >= 1) & (c <= period[:, None] - 1))
    ctrl = shuffled_control(tokens, period, gen(2), offset=1)
    assert torch.equal(ctrl[:, 0], tokens[:, 0])
    for b in range(16):
        for j in torch.nonzero(ind[b])[:, 0].tolist():
            ca = torch.bincount(tokens[b, : j + 1], minlength=18)
            cc = torch.bincount(ctrl[b, : j + 1], minlength=18)
            assert ca[tokens[b, j + 1]] == cc[ctrl[b, j + 1]] and sorted(ca.tolist()) == sorted(cc.tolist())
    assert paired_batch(MCFG, 4, gen())["offset"] == 1


# ------------------------------------------------------------------ end to end
TINY = ["data.vocab=16", "data.seq_len=24", "data.period_min=4", "data.period_max=10", "data.distinct=true",
        "model.d_model=32", "model.n_heads=4", "train.steps=30", "train.batch_size=8", "train.eval_every=10",
        "train.eval_size=8", "train.ckpt_every=10", "train.ckpt_log_points=0", "train.device=cpu"]
MIX = ["data.lookup_frac=0.5", "data.lookup_lag=2", "data.lookup_block=6"]


def run(tmp_path, name, *extra):
    return train_seq(load_seq_config(None, TINY + [f"train.run_dir={tmp_path}/{name}", *extra]))


def test_mixture_run_logs_both_families_and_sweeps(tmp_path):
    _, rows, s = run(tmp_path, "mix", *MIX)
    for k in ("lookup_solved", "lookup_loss", "max_lag_score", "lag_scores", "gap", "prev_token_total_l0"):
        assert k in rows[-1]
    assert {"lookup", "lag_attn", "icl"} <= set(s["milestones"])
    m, cfg = load_seq_model(str(tmp_path / "mix"))
    assert m.vocab == cfg.data.vocab + 2
    sw, ms = sweep_run(str(tmp_path / "mix"))
    assert "lookup_solved" in sw[-1] and "lookup" in ms


def test_kd_teacher_must_share_the_data_distribution(tmp_path):
    run(tmp_path, "teacher", "model.d_model=64")
    with pytest.raises(AssertionError):
        run(tmp_path, "kd", *MIX, "train.loss=kd", f"train.teacher_dir={tmp_path}/teacher")



# ------------------------------------------------------------------ dense lookup mode
DENSE = dict(lookup_mode="dense", lookup_prob=0.5)


def test_dense_rule_holds_at_the_expected_rate_everywhere_and_nowhere_before_the_lag():
    cfg = with_(**DENSE)
    tok = sample_lookup(cfg, 3000, gen())
    pi = lookup_permutation(cfg)
    body = tok[:, 1:]
    holds = body[:, 2:] == pi[body[:, :-2]]                           # content index >= 2
    rate = holds.double().mean(0)
    assert abs(float(rate.mean()) - (0.5 + 0.5 / 16)) < 0.01
    assert float(rate.min()) > 0.45                                   # at every position, not at fixed slots
    first = body[:, 1] == pi[body[:, 0]]                              # content index 1 < lag: no rule
    assert abs(float(first.double().mean()) - 1 / 16) < 0.015


def test_dense_runs_differing_in_kind_or_lag_see_the_same_induction_data_and_families():
    batches = [sample_train_batch(with_(**DENSE, **kw), 64, gen(9)) for kw in
               (dict(lookup_kind="perm", lookup_lag=2), dict(lookup_kind="perm", lookup_lag=5), dict(lookup_kind="noise"))]
    fam = [b[:, 0] for b in batches]
    assert all(torch.equal(fam[0], f) for f in fam)
    ind = fam[0] == 16
    assert all(torch.equal(batches[0][ind], b[ind]) for b in batches)


def test_dense_config_validation_and_optimal_loss():
    with pytest.raises(AssertionError):
        with_(lookup_mode="dense", lookup_prob=0.0)
    with pytest.raises(AssertionError):
        with_(lookup_mode="other")
    assert lookup_optimal_loss(MCFG) == 0.0
    V, p = 16, 0.5
    q, r = p + (1 - p) / V, (1 - p) / V
    probs = torch.tensor([q] + [r] * (V - 1), dtype=torch.float64)
    assert abs(lookup_optimal_loss(with_(**DENSE)) - float(-(probs * probs.log()).sum())) < 1e-12
    assert lookup_optimal_loss(with_(lookup_mode="dense", lookup_prob=1.0)) == pytest.approx(0.0)


def test_dense_mixture_run_end_to_end(tmp_path):
    _, rows, s = run(tmp_path, "dense", *MIX, "data.lookup_mode=dense", "data.lookup_prob=0.5")
    assert {"lookup_solved", "lookup_acc_on_rule", "lookup_optimal_loss"} <= set(rows[-1])
    assert rows[-1]["lookup_optimal_loss"] > 0 and "lookup" in s["milestones"]

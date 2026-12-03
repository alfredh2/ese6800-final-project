"""Token-level circuit attribution: formation scores A (directional derivatives) checked against brute-force per-token
gradients and against the actual change of the progress measure after a training step; usage scores B on the planted
induction model; differentiable progress measures against the logged (no-grad) probe."""
import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analysis.attribution import (_token_ce, adam_preconditioner, formation_direction, formation_scores,
                                      progress_measure, reference_means, token_losses, usage_scores)
from src.analysis.text import text_repeat_progress
from src.seq_data import SeqDataConfig
from src.seq_model import SeqModelConfig, build_seq_model
from src.text_data import text_repeat_batch
from tests.test_induction import planted_model
from tests.test_text_data import planted_corpus

V, L = 8, 12


def tiny(layer_norm=True, seed=0):
    torch.manual_seed(seed)
    return build_seq_model(SeqModelConfig(d_model=16, n_heads=2, layer_norm=layer_norm, init_seed=seed), V, L).double()


def rep_batch(tmp_path, n=16, seed=0):
    cfg = SeqDataConfig(vocab=V, seq_len=L, probe_len=10, period_min=2, period_max=4, text_dir=planted_corpus(tmp_path))
    return text_repeat_batch(cfg, n, torch.Generator().manual_seed(seed))


def test_formation_scores_equal_brute_force_per_token_gradient_products():
    m = tiny()
    x = torch.randint(0, V, (3, L), generator=torch.Generator().manual_seed(1))
    g = torch.Generator().manual_seed(2)
    d = {k: torch.randn(p.shape, generator=g, dtype=p.dtype) for k, p in m.named_parameters()}
    A = formation_scores(m, x, d, chunk=2)
    brute = torch.zeros_like(A)
    for b in range(3):
        for j in range(L - 1):
            m.zero_grad()
            _token_ce(m(x[b:b + 1]), x[b:b + 1])[0, j].backward()
            brute[b, j] = -sum((p.grad * d[k]).sum() for k, p in m.named_parameters())
    torch.testing.assert_close(A, brute, rtol=1e-8, atol=1e-10)


def test_formation_score_predicts_the_change_of_the_measure_after_a_step_on_those_tokens(tmp_path):
    m = tiny(seed=3)
    batch = rep_batch(tmp_path)
    x = torch.randint(0, V, (4, L), generator=torch.Generator().manual_seed(4))
    g = torch.Generator().manual_seed(5)
    precond = {k: torch.rand(p.shape, generator=g, dtype=p.dtype) + 0.5 for k, p in m.named_parameters()}
    for kind, head in (("prev", (0, 1)), ("ind", (1, 0)), ("behavior", None)):
        d, M0 = formation_direction(m, batch, kind, head, precond)
        A = formation_scores(m, x, d)
        eta = 1e-5                                   # preconditioned SGD step on the mean loss of x
        m.zero_grad()
        _token_ce(m(x), x).mean().backward()
        with torch.no_grad():
            saved = {k: p.clone() for k, p in m.named_parameters()}
            for k, p in m.named_parameters():
                p -= eta * precond[k] * p.grad
            M1 = float(progress_measure(m, batch, kind, head))
            for k, p in m.named_parameters():
                p.copy_(saved[k])
        assert (M1 - M0) / eta == pytest.approx(float(A.mean()), rel=1e-3, abs=1e-6), kind


def test_adam_preconditioner_reproduces_the_first_adam_step():
    m = tiny(seed=6)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0, betas=(0.9, 0.99))
    x = torch.randint(0, V, (4, L), generator=torch.Generator().manual_seed(7))
    _token_ce(m(x), x).mean().backward()
    before = {k: p.detach().clone() for k, p in m.named_parameters()}
    grads = {k: p.grad.clone() for k, p in m.named_parameters()}
    opt.step()
    P = adam_preconditioner(m, opt.state_dict())
    for k, p in m.named_parameters():           # first step: m_hat = g, so the update is -lr * P * g
        torch.testing.assert_close(p.detach() - before[k], -1e-3 * P[k] * grads[k], rtol=1e-6, atol=1e-12)


def test_usage_scores_credit_the_planted_induction_head_on_repeated_tokens():
    m = planted_model()
    g = torch.Generator().manual_seed(0)
    first = torch.stack([torch.randperm(V, generator=g)[:5] for _ in range(64)])
    x = torch.cat([first, first, first[:, :2]], 1)          # period-5 repeats, length 12
    B = usage_scores(m, x, [(1, 0)], mode="zero")
    assert B[:, 5:].mean() > 2                                # second copy (ablated -> uniform, log 8): the head predicts it, ablation hurts
    assert B[:, :4].abs().max() < 1e-6 or B[:, :4].mean() < B[:, 5:].mean()
    assert usage_scores(m, x, [(1, 1)], mode="zero").abs().max() < 1e-9     # inert head: no usage
    means = reference_means(m, x)
    assert usage_scores(m, x, [(1, 0)], means=means)[:, 5:].mean() > 1      # mean ablation also removes it


def test_progress_measures_match_the_logged_repeat_probe(tmp_path):
    m = planted_model()
    batch = rep_batch(tmp_path, n=32)
    r = text_repeat_progress(m, batch)
    with torch.no_grad():
        assert float(progress_measure(m, batch, "prev", (0, 0))) == pytest.approx(r["text_rep_prev_scores"][0][0], abs=1e-5)
        assert float(progress_measure(m, batch, "ind", (1, 0))) == pytest.approx(r["text_rep_ind_scores"][1][0], abs=1e-5)
        assert float(progress_measure(m, batch, "behavior")) == pytest.approx(r["text_rep_ind_gap"], rel=1e-4)


def test_token_losses_chunking_is_exact():
    m = tiny()
    x = torch.randint(0, V, (5, L), generator=torch.Generator().manual_seed(8))
    torch.testing.assert_close(token_losses(m, x, chunk=2), token_losses(m, x, chunk=5))

import math
import pytest
import torch
import torch.nn.functional as F
from src.analysis.kd_conditions import (PILOT_C, build_conditions, label_smoothing_logits, logit_grad_norm, match_label_smoothing, softmax_target, target_stats)
from src.losses import kd_loss

K = 113


@pytest.fixture(scope="module")
def synth():
    g = torch.Generator().manual_seed(0)
    y = torch.randint(0, K, (200,), generator=g)
    t = 12 * torch.randn(200, K, generator=g, dtype=torch.float64)
    t[torch.arange(200), y] += 40.0                                          # confident teacher: correct class stands out
    return t, y


def test_entropy_increases_with_teacher_temperature_and_p_correct_falls(synth):
    t, y = synth
    ent = [target_stats(t, y, T)["entropy"] for T in (1, 2, 4, 8, 16, 32, 64)]
    pc = [target_stats(t, y, T)["p_correct"] for T in (1, 2, 4, 8, 16, 32, 64)]
    assert all(b >= a - 1e-12 for a, b in zip(ent, ent[1:])) and ent[-1] < math.log(K) and all(b <= a + 1e-12 for a, b in zip(pc, pc[1:]))


def test_label_smoothing_match_hits_target_entropy(synth):
    t, y = synth
    for H in (0.5, 2.0, 3.4, 4.2):
        eps = match_label_smoothing(H, K)
        q = softmax_target(label_smoothing_logits(y, eps, K), 1.0)
        assert float(-(q * q.clamp_min(1e-300).log()).sum(-1).mean()) == pytest.approx(H, rel=1e-6)
        assert (q.argmax(1) == y).all() and q.sum(1).allclose(torch.ones(len(y), dtype=torch.float64))


def test_condition_registry_equivalences_and_matching(synth):
    t, y = synth
    C, ls_t = build_conditions(t, y, "A")
    assert C["std_T8"]["kd_teacher_temperature"] == 0.0 and C["std_T8"]["kd_temperature"] == 8.0         # conventional KD: same temperature on both sides
    assert C["tonly_T8"]["kd_temperature"] == 2.0 and C["tonly_T8"]["kd_teacher_temperature"] == 8.0
    assert C["tonly_T8"]["entropy"] == pytest.approx(C["std_T8"]["entropy"])                               # the *target* depends only on T_t
    assert C["pilot_equiv"]["T_t_effective"] == pytest.approx(2.0 / PILOT_C["A"])                          # pilot scaling c == teacher-only temperature 2/c
    # gradient-scale matching is reciprocal and uses the analytic initial logit gradient
    assert C["gc_std2_matchsoft"]["kd_weight"] * C["gc_tonly16_matchstd"]["kd_weight"] == pytest.approx(1.0)
    g_std = logit_grad_norm(t, 2.0, 2.0); g_soft = logit_grad_norm(t, 2.0, 16.0)
    assert logit_grad_norm(t, 2.0, 2.0, C["gc_std2_matchsoft"]["kd_weight"]) == pytest.approx(g_soft)
    assert logit_grad_norm(t, 2.0, 16.0, C["gc_tonly16_matchstd"]["kd_weight"]) == pytest.approx(g_std)
    assert C["ls_matched_tonly16"]["entropy"] == pytest.approx(C["tonly_T16"]["entropy"], rel=1e-6)       # label smoothing matched to the soft teacher target
    assert (ls_t.argmax(1) == y).all()


def test_analytic_logit_gradient_matches_autograd_at_uniform_student(synth):
    t, y = synth
    s = torch.zeros(len(y), K, dtype=torch.float64, requires_grad=True)
    _, _, kl = kd_loss(s, t, y, 0.5, 2.0, teacher_temperature=16.0, kd_weight=3.0)
    (0.5 * 3.0 * 4.0 * kl).backward()
    assert s.grad.norm(dim=1).mean().item() * len(y) == pytest.approx(logit_grad_norm(t, 2.0, 16.0, 3.0), rel=1e-9)

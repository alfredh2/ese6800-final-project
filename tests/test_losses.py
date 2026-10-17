import torch
import torch.nn.functional as F
from src.losses import ce_loss, kd_loss


def _manual_kl(t_logits, s_logits, T):
    pt, ps = F.softmax(t_logits / T, -1), F.softmax(s_logits / T, -1)
    return (pt * (pt.log() - ps.log())).sum(-1).mean()  # KL(teacher || student)


def test_kl_direction_and_value():
    torch.manual_seed(0)
    s, t, y = torch.randn(16, 7), torch.randn(16, 7) * 3, torch.randint(0, 7, (16,))
    _, _, kl = kd_loss(s, t, y, 0.5, 2.0)
    assert torch.allclose(kl, _manual_kl(t.double(), s.double(), 2.0))
    # asymmetric: reversed direction gives a different number
    assert not torch.allclose(kl, _manual_kl(s.double(), t.double(), 2.0))


def test_total_combines_ce_and_scaled_kl():
    s, t, y = torch.randn(8, 5), torch.randn(8, 5), torch.randint(0, 5, (8,))
    for a, T in ((0.5, 2.0), (0.3, 4.0), (1.0, 1.0), (0.0, 2.0)):
        tot, ce, kl = kd_loss(s, t, y, a, T)
        assert torch.allclose(tot, (1 - a) * ce + a * T ** 2 * kl)
        assert torch.allclose(ce, F.cross_entropy(s.double(), y))


def test_alpha_zero_is_plain_ce_and_identical_dists_zero_kl():
    s, y = torch.randn(8, 5), torch.randint(0, 5, (8,))
    tot, ce, _ = kd_loss(s, torch.randn(8, 5), y, 0.0, 2.0)
    assert torch.allclose(tot, ce)
    _, _, kl = kd_loss(s, s.clone(), y, 0.5, 2.0)
    assert kl.abs() < 1e-12


def test_temperature_scaling_keeps_gradient_magnitude_comparable():
    # T^2 factor: gradient norm of the KD term should not vanish as T grows.
    torch.manual_seed(1)
    t, y = torch.randn(64, 20) * 3, torch.randint(0, 20, (64,))
    norms = []
    for T in (1.0, 2.0, 4.0):
        s = torch.randn(64, 20, requires_grad=True)
        _, _, kl = kd_loss(s, t, y, 1.0, T)
        (T ** 2 * kl).backward()
        norms.append(s.grad.norm().item())
    assert min(norms) > 0.2 * max(norms)


def test_gradients_flow_to_student_not_teacher():
    s = torch.randn(8, 5, requires_grad=True)
    t = torch.randn(8, 5, requires_grad=True)
    y = torch.randint(0, 5, (8,))
    tot, _, _ = kd_loss(s, t, y, 0.5, 2.0)
    tot.backward()
    assert s.grad is not None and s.grad.abs().sum() > 0
    assert t.grad is None


def test_ce_loss_float64_matches_float32_closely():
    s, y = torch.randn(8, 5), torch.randint(0, 5, (8,))
    assert torch.allclose(ce_loss(s, y).float(), F.cross_entropy(s, y), atol=1e-6)

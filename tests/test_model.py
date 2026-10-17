import torch
from src.config import ModelConfig
from src.model import build_model, forward_flops

P = 113


def test_shapes_and_cache():
    m = build_model(ModelConfig(d_model=64, n_heads=4, d_mlp=256), P)
    x = torch.randint(0, P, (5, 3)); x[:, 2] = P
    logits, cache = m(x, return_cache=True)
    assert logits.shape == (5, P)
    assert cache["blocks.0.pattern"].shape == (5, 4, 3, 3)
    assert cache["blocks.0.mlp_post"].shape == (5, 3, 256)
    assert m.W_E.shape == (P + 1, 64) and m.W_U.shape == (64, P)
    assert m.blocks[0].W_Q.shape == (4, 64, 16) and m.blocks[0].W_O.shape == (4, 16, 64)


def test_no_layernorm_or_bias():
    m = build_model(ModelConfig(), P)
    assert not any("bias" in n or "norm" in n.lower() for n, _ in m.named_parameters())


def test_causal_attention():
    m = build_model(ModelConfig(), P)
    _, c = m(torch.tensor([[1, 2, P]]), return_cache=True)
    assert torch.allclose(c["blocks.0.pattern"].sum(-1), torch.ones(1, 4, 3))
    assert (c["blocks.0.pattern"][0, :, 0, 1:] == 0).all()


def test_same_seed_same_init_different_seed_differs():
    a, b = build_model(ModelConfig(init_seed=3), P), build_model(ModelConfig(init_seed=3), P)
    c = build_model(ModelConfig(init_seed=4), P)
    assert all(torch.equal(p, q) for p, q in zip(a.parameters(), b.parameters()))
    assert not torch.equal(a.W_E, c.W_E)


def test_flops_positive_and_scales():
    m = build_model(ModelConfig(), P)
    assert forward_flops(m, 10) == 10 * forward_flops(m, 1) > 0

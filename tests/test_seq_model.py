import os
import sys
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.seq_model import SeqModelConfig, build_seq_model, seq_forward_flops

VOCAB, SEQ = 16, 32


def model(**kw):
    return build_seq_model(SeqModelConfig(d_model=32, n_heads=4, **kw), VOCAB, SEQ)


def tokens(batch=4, length=SEQ, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, VOCAB, (batch, length), generator=g)


def test_shapes_and_cache_keys():
    m = model()
    logits, cache = m(tokens(), return_cache=True)
    assert logits.shape == (4, SEQ, VOCAB)  # every position, not only the last
    for layer in (0, 1):
        assert cache[f"blocks.{layer}.pattern"].shape == (4, 4, SEQ, SEQ)
        assert f"blocks.{layer}.mlp_post" not in cache  # attn_only
    assert cache["resid_final"].shape == (4, SEQ, 32)


def test_causal_masking_logits_depend_only_on_the_past():
    m = model()
    k = 10
    a = tokens(seed=0)
    b = a.clone()
    b[:, k:] = (b[:, k:] + 7) % VOCAB  # change the future only
    with torch.no_grad():
        la, lb = m(a), m(b)
    torch.testing.assert_close(la[:, :k], lb[:, :k])
    assert not torch.allclose(la[:, k:], lb[:, k:])


def test_attention_rows_are_normalized_and_strictly_causal():
    m = model()
    with torch.no_grad():
        _, cache = m(tokens(), return_cache=True)
    p = cache["blocks.0.pattern"]
    torch.testing.assert_close(p.sum(-1), torch.ones_like(p.sum(-1)))
    assert float(p.triu(1).abs().max()) == 0.0  # no attention to later positions


def test_attn_only_has_no_mlp_parameters():
    names = dict(model().named_parameters())
    assert not any("W_in" in n or "W_out" in n for n in names)
    assert {"W_E", "W_pos", "W_U"} <= set(names)
    assert names["W_E"].shape == (VOCAB, 32) and names["W_U"].shape == (32, VOCAB)


def test_mlp_variant_adds_parameters_and_changes_the_output():
    a, b = model(), model(attn_only=False, d_mlp=64)
    nb = dict(b.named_parameters())
    assert nb["blocks.0.W_in"].shape == (32, 64) and nb["blocks.0.W_out"].shape == (64, 32)
    assert sum(p.numel() for p in b.parameters()) > sum(p.numel() for p in a.parameters())
    with torch.no_grad():
        _, cache = b(tokens(), return_cache=True)
    assert cache["blocks.1.mlp_post"].shape == (4, SEQ, 64)
    assert (cache["blocks.0.mlp_post"] >= 0).all()  # ReLU


def test_mlp_requires_positive_d_mlp():
    with pytest.raises(AssertionError):
        model(attn_only=False, d_mlp=0)


def test_same_seed_same_init_different_seed_differs():
    a = dict(model(init_seed=3).named_parameters())
    b = dict(model(init_seed=3).named_parameters())
    c = dict(model(init_seed=4).named_parameters())
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert not all(torch.equal(a[k], c[k]) for k in a)


def test_build_rejects_single_layer():
    with pytest.raises(AssertionError):
        build_seq_model(SeqModelConfig(d_model=32, n_heads=4, n_layers=1), VOCAB, SEQ)


def test_accepts_sequences_shorter_than_seq_len_and_rejects_longer():
    m = model()
    assert m(tokens(length=SEQ - 8)).shape == (4, SEQ - 8, VOCAB)  # W_pos is sliced
    with pytest.raises(AssertionError):
        m(tokens(length=SEQ + 1))


def test_zeroing_one_head_W_O_changes_output_and_leaves_other_parameters_intact():
    m = model()
    before = {k: v.clone() for k, v in m.named_parameters()}
    with torch.no_grad():
        base = m(tokens()).clone()
        m.blocks[0].W_O[2] = 0  # the ablation convention used by src/analysis/importance.py
        after = m(tokens())
    assert not torch.allclose(base, after)
    for k, v in m.named_parameters():
        if k != "blocks.0.W_O":
            assert torch.equal(v, before[k])
    assert float(m.blocks[0].W_O.detach()[2].abs().max()) == 0.0
    assert float(m.blocks[0].W_O.detach()[0].abs().max()) > 0.0


def test_flops_scale_with_sequences_length_and_mlp():
    a = model()
    assert seq_forward_flops(a, 10) == 10 * seq_forward_flops(a, 1)
    assert seq_forward_flops(a, 1, seq_len=SEQ // 2) < seq_forward_flops(a, 1)
    assert seq_forward_flops(model(attn_only=False, d_mlp=64), 1) > seq_forward_flops(a, 1)


def test_flops_match_the_analytic_formula_including_all_position_unembedding():
    m = model()
    d, h, e, P = 32, 4, 8, SEQ
    per_block = 3 * 2 * P * d * h * e + 2 * 2 * h * P * P * e + 2 * P * h * e * d
    unembed = 2 * P * d * VOCAB  # every position, unlike src/model.py's single-position version
    assert seq_forward_flops(m, 1) == 2 * per_block + unembed
    mlp = model(attn_only=False, d_mlp=64)
    assert seq_forward_flops(mlp, 1) == 2 * (per_block + 2 * 2 * P * d * 64) + unembed


def test_layer_norm_shares_other_weights_and_stays_causal():
    plain, ln = model(), model(layer_norm=True)
    sp, sl = plain.state_dict(), ln.state_dict()
    assert set(sp) < set(sl) and all(torch.equal(sp[k], sl[k]) for k in sp)       # LN consumes no random numbers
    assert any("ln1" in k for k in sl) and any("ln_final" in k for k in sl)
    x = tokens()
    assert not torch.allclose(plain(x), ln(x))
    y = x.clone()
    y[:, 20:] = (y[:, 20:] + 1) % VOCAB
    torch.testing.assert_close(ln(x)[:, :20], ln(y)[:, :20])
    with_mlp = model(layer_norm=True, attn_only=False, d_mlp=64)
    assert any("ln2" in k for k in with_mlp.state_dict())


def test_layer_norm_output_is_invariant_to_rescaling_the_embeddings():
    m = model(layer_norm=True)
    x = tokens()
    before = m(x)
    with torch.no_grad():
        m.W_E.mul_(5.0); m.W_pos.mul_(5.0)
        for b in m.blocks:
            b.W_O.mul_(5.0)            # keep the residual stream uniformly scaled
    torch.testing.assert_close(m(x), before, rtol=0, atol=3e-3)    # up to LayerNorm eps

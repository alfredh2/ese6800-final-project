"""Two-layer transformer for next-token prediction on token sequences (induction-head experiments).

Conventions and parameter names follow `src/model.py` (no LayerNorm, no biases, untied embed/unembed,
learned positional embeddings, per-head W_Q/W_K/W_V/W_O, activation cache with the same keys), so the
Phase 2 analysis tooling transfers. `layer_norm=True` adds pre-LayerNorm (before every attention / MLP sublayer
and before the unembedding, as in Olsson et al. 2022 and GPT-2); without it, token-embedding norms grow with
training on natural text and drown the positional signal a previous-token head needs. The LayerNorm modules
consume no random numbers, so the other weights are identical with and without it for a given init_seed.
Three differences are required for sequence modelling:
  * logits at **every** position, not only the last;
  * `attn_only`: no MLP at all -- the minimal setting in which induction heads were isolated (layer 0
    forms a previous-token head, layer 1 composes with it to match on token identity);
  * one vocabulary for input and output.
`n_layers` must be >= 2 for induction: the circuit is a composition of two attention layers, so depth is
the one dimension that cannot be shrunk.

`src/model.py` is deliberately left untouched so the frozen Phase 1-2 modular-addition runs stay loadable.
"""
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class SeqModelConfig:
    d_model: int = 128
    n_heads: int = 4
    d_mlp: int = 0        # ignored when attn_only is True
    n_layers: int = 2     # >= 2: induction composes a previous-token head with a matching head
    attn_only: bool = True
    init_seed: int = 0
    layer_norm: bool = False   # pre-LayerNorm before each sublayer and the unembedding


class SeqBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_mlp, attn_only=True, layer_norm=False):
        super().__init__()
        assert d_model % n_heads == 0
        self.ln1 = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.ln2 = nn.LayerNorm(d_model) if layer_norm and not attn_only else nn.Identity()
        self.n_heads, self.d_head, self.attn_only = n_heads, d_model // n_heads, attn_only
        s = 1 / math.sqrt(d_model)
        self.W_Q = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) * s)
        self.W_K = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) * s)
        self.W_V = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) * s)
        self.W_O = nn.Parameter(torch.randn(n_heads, self.d_head, d_model) / math.sqrt(d_model))
        if not attn_only:
            assert d_mlp > 0, "d_mlp must be positive unless attn_only"
            self.W_in = nn.Parameter(torch.randn(d_model, d_mlp) * s)
            self.W_out = nn.Parameter(torch.randn(d_mlp, d_model) / math.sqrt(d_mlp))

    def forward(self, x, cache=None, z_hook=None):
        """z_hook: optional callable z -> z on the per-head attention outputs z [B, heads, P, d_head], applied
        before W_O (zero / mean ablation, activation patching). The cache records the post-hook z."""
        h = self.ln1(x)
        q = torch.einsum("bpd,hde->bhpe", h, self.W_Q)
        k = torch.einsum("bpd,hde->bhpe", h, self.W_K)
        v = torch.einsum("bpd,hde->bhpe", h, self.W_V)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d_head)
        P = x.shape[1]
        mask = torch.triu(torch.ones(P, P, dtype=torch.bool, device=x.device), 1)
        pattern = F.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        z = pattern @ v
        if z_hook is not None:
            z = z_hook(z)
        attn_out = torch.einsum("bhpe,hed->bpd", z, self.W_O)
        resid_mid = x + attn_out
        if cache is not None:
            cache.update(q=q, k=k, v=v, scores=scores, pattern=pattern, z=z, attn_out=attn_out, resid_mid=resid_mid)
        if self.attn_only:
            return resid_mid
        pre = self.ln2(resid_mid) @ self.W_in
        post = F.relu(pre)
        mlp_out = post @ self.W_out
        if cache is not None:
            cache.update(mlp_pre=pre, mlp_post=post, mlp_out=mlp_out)
        return resid_mid + mlp_out


class SeqTransformer(nn.Module):
    def __init__(self, vocab, seq_len, d_model=128, n_heads=4, d_mlp=0, n_layers=2, attn_only=True,
                 layer_norm=False):
        super().__init__()
        self.vocab, self.seq_len, self.attn_only = vocab, seq_len, attn_only
        self.W_E = nn.Parameter(torch.randn(vocab, d_model) / math.sqrt(d_model))
        self.W_pos = nn.Parameter(torch.randn(seq_len, d_model) / math.sqrt(d_model))
        self.blocks = nn.ModuleList(SeqBlock(d_model, n_heads, d_mlp, attn_only, layer_norm) for _ in range(n_layers))
        self.ln_final = nn.LayerNorm(d_model) if layer_norm else nn.Identity()
        self.W_U = nn.Parameter(torch.randn(d_model, vocab) / math.sqrt(d_model))

    def forward(self, tokens, return_cache=False, z_hook=None):
        """tokens [B, L] -> logits [B, L, vocab]; position j predicts token j+1 (causally masked).
        z_hook: optional callable (layer, z) -> z on each layer's per-head outputs (see SeqBlock.forward)."""
        assert tokens.shape[1] <= self.seq_len, (tokens.shape, self.seq_len)
        cache = {} if return_cache else None
        x = self.W_E[tokens] + self.W_pos[:tokens.shape[1]]
        for i, blk in enumerate(self.blocks):
            bc = {} if return_cache else None
            x = blk(x, bc, None if z_hook is None else (lambda z, i=i: z_hook(i, z)))
            if return_cache:
                cache.update({f"blocks.{i}.{k}": v for k, v in bc.items()})
        logits = self.ln_final(x) @ self.W_U
        if return_cache:
            cache["resid_final"] = x
            return logits, cache
        return logits


def build_seq_model(model_cfg, vocab, seq_len):
    """Seeded construction: the same init_seed always yields identical weights (paired-init experiments)."""
    assert model_cfg.n_layers >= 2, "induction requires at least two attention layers"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(model_cfg.init_seed)
        return SeqTransformer(vocab, seq_len, model_cfg.d_model, model_cfg.n_heads, model_cfg.d_mlp,
                              model_cfg.n_layers, model_cfg.attn_only, model_cfg.layer_norm)


def seq_forward_flops(model, n_sequences, seq_len=None):
    """Analytic matmul FLOPs (2*MACs) for a forward pass over n_sequences, unembedding at every position.
    Unlike `src/model.py:forward_flops` (one output position) the unembed term scales with sequence length,
    which is where most of the cost sits for small models and large vocabularies."""
    b = model.blocks[0]
    d = model.W_E.shape[1]
    h, e = b.n_heads, b.d_head
    P = seq_len or model.seq_len
    per_block = (3 * 2 * P * d * h * e        # QKV
                 + 2 * 2 * h * P * P * e      # scores + attn @ v
                 + 2 * P * h * e * d)         # W_O
    if not model.attn_only:
        per_block += 2 * 2 * P * d * b.W_in.shape[1]   # MLP in/out
    unembed = 2 * P * d * model.vocab
    return (len(model.blocks) * per_block + unembed) * n_sequences

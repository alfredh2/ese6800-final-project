"""One-layer transformer following the Nanda et al. modular-addition model.

Conventions matched to the reference: no LayerNorm, no biases, ReLU MLP, untied
embed/unembed, learned positional embeddings, pre-attention residual stream.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, d_model, n_heads, d_mlp):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        s = 1 / math.sqrt(d_model)
        # Per-head attention matrices: [heads, d_model, d_head] / [heads, d_head, d_model]
        self.W_Q = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) * s)
        self.W_K = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) * s)
        self.W_V = nn.Parameter(torch.randn(n_heads, d_model, self.d_head) * s)
        self.W_O = nn.Parameter(torch.randn(n_heads, self.d_head, d_model) / math.sqrt(d_model))
        self.W_in = nn.Parameter(torch.randn(d_model, d_mlp) * s)
        self.W_out = nn.Parameter(torch.randn(d_mlp, d_model) / math.sqrt(d_mlp))

    def forward(self, x, cache=None):
        q = torch.einsum("bpd,hde->bhpe", x, self.W_Q)
        k = torch.einsum("bpd,hde->bhpe", x, self.W_K)
        v = torch.einsum("bpd,hde->bhpe", x, self.W_V)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d_head)
        P = x.shape[1]
        mask = torch.triu(torch.ones(P, P, dtype=torch.bool, device=x.device), 1)
        pattern = F.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        z = pattern @ v
        attn_out = torch.einsum("bhpe,hed->bpd", z, self.W_O)
        resid_mid = x + attn_out
        pre = resid_mid @ self.W_in
        post = F.relu(pre)
        mlp_out = post @ self.W_out
        if cache is not None:
            cache.update(q=q, k=k, v=v, scores=scores, pattern=pattern, z=z, attn_out=attn_out,
                         resid_mid=resid_mid, mlp_pre=pre, mlp_post=post, mlp_out=mlp_out)
        return resid_mid + mlp_out


class Transformer(nn.Module):
    def __init__(self, p=113, d_model=128, n_heads=4, d_mlp=512, n_layers=1, n_ctx=3):
        super().__init__()
        self.p, self.n_ctx = p, n_ctx
        self.W_E = nn.Parameter(torch.randn(p + 1, d_model) / math.sqrt(d_model))  # vocab = p numbers + '='
        self.W_pos = nn.Parameter(torch.randn(n_ctx, d_model) / math.sqrt(d_model))
        self.blocks = nn.ModuleList(Block(d_model, n_heads, d_mlp) for _ in range(n_layers))
        self.W_U = nn.Parameter(torch.randn(d_model, p) / math.sqrt(d_model))

    def forward(self, tokens, return_cache=False):
        """tokens [B, 3] -> logits [B, p] read from the final ('=') position."""
        cache = {} if return_cache else None
        x = self.W_E[tokens] + self.W_pos
        for i, blk in enumerate(self.blocks):
            bc = {} if return_cache else None
            x = blk(x, bc)
            if return_cache:
                cache.update({f"blocks.{i}.{k}": v for k, v in bc.items()})
        logits = x[:, -1] @ self.W_U
        if return_cache:
            cache["resid_final"] = x
            return logits, cache
        return logits


def build_model(model_cfg, p):
    """Seeded construction: the same init_seed always yields identical weights."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(model_cfg.init_seed)
        return Transformer(p, model_cfg.d_model, model_cfg.n_heads, model_cfg.d_mlp, model_cfg.n_layers)


def forward_flops(model, n_examples):
    """Analytic matmul FLOPs (2*MACs) for a forward pass over n_examples sequences."""
    b = model.blocks[0]
    d, h, e, m, P = model.W_E.shape[1], b.n_heads, b.d_head, b.W_in.shape[1], model.n_ctx
    per_block = (3 * 2 * P * d * h * e      # QKV
                 + 2 * 2 * h * P * P * e    # scores + attn@v
                 + 2 * P * h * e * d        # W_O
                 + 2 * 2 * P * d * m)       # MLP in/out
    unembed = 2 * d * model.p               # final position only
    return (len(model.blocks) * per_block + unembed) * n_examples

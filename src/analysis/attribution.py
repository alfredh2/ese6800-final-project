"""Token-level attribution of a circuit: which data does the circuit serve (B), and which data built it (A)?

Both scores are per token (the prediction of tokens[:, j+1] at position j of a window), so a window, document or
batch score is exactly the mean of its token scores: compute once, aggregate to whatever unit an intervention
reweights.

B, usage (at a trained checkpoint):
    B_t = loss_t(circuit heads ablated) - loss_t(intact)        positive = the circuit helps predict this token
A, formation (at a checkpoint inside the circuit's formation window):
    A_t = -dloss_t/dtheta . P grad_theta M                      = the first-order increase of the progress measure M
    caused by one optimizer step on token t alone (up to the learning rate). P is Adam's diagonal preconditioner
    1 / (sqrt(v_hat) + eps) from the optimizer state at that checkpoint (identity when none is given), so the step is
    the one Adam would take. It is a directional derivative of every token's loss along the single direction
    d = P grad M, so one forward-mode (JVP) pass scores all tokens at once. Summing A over checkpoints across the
    window (weighted by the learning rate) gives a TracIn-style formation score.

Progress measures M (differentiable, on a repeated-text batch from src.text_data.text_repeat_batch):
    "prev"      attention of a layer-0 head to the previous token (second-copy queries)
    "ind"       attention of a layer-l head from each second-copy token to the token after its first occurrence
    "behavior"  induction gain: second-copy loss after a shuffled copy minus after an exact copy
"""
import torch
import torch.nn.functional as F
from torch.func import functional_call, jvp

from .progress import head_ablation_hook


def _token_ce(logits, tokens):
    """Per-token next-token cross-entropy, at least float32 (float64 stays float64): [B, L-1]."""
    V = logits.shape[-1]
    lg = logits[:, :-1] if logits.dtype == torch.float64 else logits[:, :-1].float()
    return F.cross_entropy(lg.reshape(-1, V), tokens[:, 1:].reshape(-1),
                           reduction="none").view(tokens.shape[0], -1)


@torch.no_grad()
def token_losses(model, tokens, chunk=8, z_hook=None):
    return torch.cat([_token_ce(model(tokens[i:i + chunk], z_hook=z_hook), tokens[i:i + chunk])
                      for i in range(0, len(tokens), chunk)])


@torch.no_grad()
def reference_means(model, tokens, chunk=8):
    """Mean per-head output z per position over `tokens` (mean-ablation values): list per layer of [H, L, d_head]."""
    sums, n = None, 0
    for i in range(0, len(tokens), chunk):
        _, cache = model(tokens[i:i + chunk], return_cache=True)
        z = [cache[f"blocks.{l}.z"].sum(0) for l in range(len(model.blocks))]
        sums = z if sums is None else [a + b for a, b in zip(sums, z)]
        n += min(chunk, len(tokens) - i)
    return [s / n for s in sums]


def usage_scores(model, tokens, circuit, means=None, mode="mean", chunk=8):
    """B per token [N, L-1]: loss with the circuit heads ablated minus intact loss. circuit: [(layer, head), ...]."""
    hook = head_ablation_hook(circuit, mode, means)
    return token_losses(model, tokens, chunk, z_hook=hook) - token_losses(model, tokens, chunk)


def progress_measure(model, batch, kind, head=None):
    """Differentiable progress measure on a repeated-text batch (see module docstring). head: (layer, head)."""
    tok, n, P = batch["tokens"], batch["n"], batch["seg_len"]
    q = torch.arange(P + 1, 2 * P, device=tok.device)
    if kind == "behavior":
        rows = tok[n:]                                          # shuffled rows, then exact-repeat rows
        loss = _token_ce(model(rows), rows)[:, P + 1:2 * P]
        return loss[:n].mean() - loss[n:].mean()
    layer, h = head
    _, cache = model(tok[2 * n:], return_cache=True)
    pat = cache[f"blocks.{layer}.pattern"][:, h]                # [n, L, L]
    if kind == "prev":
        return pat[:, q, q - 1].mean()
    if kind == "ind":
        return pat[:, q, q - P + 1].mean()
    raise ValueError(kind)


def adam_preconditioner(model, opt_state, eps=1e-8):
    """{param name: 1 / (sqrt(v_hat) + eps)} from a torch.optim.Adam(W) state_dict of an optimizer built over
    model.parameters() in their default order (as in src/seq_train.py)."""
    group = opt_state["param_groups"][0]
    beta2 = group["betas"][1]
    eps = group.get("eps", eps)
    out = {}
    for (name, p), idx in zip(model.named_parameters(), group["params"]):
        st = opt_state["state"][idx]
        t = float(st["step"])
        v_hat = st["exp_avg_sq"].to(p.device) / (1 - beta2 ** t)
        out[name] = 1.0 / (v_hat.sqrt() + eps)
    return out


def formation_direction(model, batch, kind, head=None, precond=None):
    """(d, M): d = P grad_theta M as {param name: tensor} (P = identity if precond is None), and the value of M."""
    params = dict(model.named_parameters())
    model.zero_grad(set_to_none=True)
    M = progress_measure(model, batch, kind, head)
    grads = torch.autograd.grad(M, list(params.values()), allow_unused=True)
    d = {}
    for (name, p), g in zip(params.items(), grads):
        g = torch.zeros_like(p) if g is None else g
        d[name] = g * precond[name] if precond is not None else g
    return {k: v.detach() for k, v in d.items()}, float(M.detach())


_AMP_JVP_OK = [True]   # cleared (with a warning) if fp16 autocast forward mode fails on this torch build


def formation_scores(model, tokens, direction, chunk=4, amp=False):
    """A per token [N, L-1] = -(dloss_t/dtheta . direction), via one forward-mode pass per chunk of windows.
    amp: run the passes in CUDA fp16 autocast (the tangent is propagated exactly, so there is no finite-difference
    cancellation); falls back to float32 if forward mode fails under autocast."""
    params = {k: v.detach() for k, v in model.named_parameters()}
    tangents = {k: direction[k].to(v.dtype) for k, v in params.items()}
    out = []
    for i in range(0, len(tokens), chunk):
        x = tokens[i:i + chunk]
        f = lambda p: _token_ce(functional_call(model, p, (x,)), x)
        use_amp = amp and _AMP_JVP_OK[0]
        try:
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                _, dl = jvp(f, (params,), (tangents,))
        except RuntimeError as e:
            if not use_amp or isinstance(e, torch.OutOfMemoryError):
                raise
            print(f"formation_scores: fp16 forward mode failed ({str(e)[:120]}); using float32", flush=True)
            _AMP_JVP_OK[0] = False
            _, dl = jvp(f, (params,), (tangents,))
        out.append(-dl.detach().float())
    return torch.cat(out)

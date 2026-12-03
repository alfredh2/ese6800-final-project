"""Per-token losses across checkpoints: the Olsson et al. (2022) ICL score over training tokens and the PCA of
per-token losses.

A run's fixed evaluation tokens (the aligned half of its paired induction batch, plus its lookup batch in a mixture;
the shuffled controls are excluded as off-distribution) are scored at every saved checkpoint, giving a matrix
[checkpoints, tokens] of next-token losses.

Olsson-style ICL score (their sign convention: negative = in-context learning):
    icl_olsson = mean loss over late positions - mean loss over early positions, on induction sequences.
Windows are chosen so their meaning is guaranteed for every sequence: early = content positions 1 .. period_min - 1
(always the first copy), late = content positions >= period_max + 1 (always an induction position).

PCA: the loss matrix centred across checkpoints; each checkpoint is projected onto the leading components. Olsson et
al. show the induction phase change as a sharp turn of this trajectory. `loading_by_category` summarises which token
types (induction positions, first-copy positions, other induction-sequence positions, lookup positions where the
rule holds, other lookup positions) carry each component.
"""
import numpy as np
import torch

from ..seq_data import lm_losses, lookup_target_mask, position_masks
from ..seq_train import eval_batch, load_seq_model, lookup_eval_batch, run_seq_config
from .loading import checkpoint_steps


def olsson_windows(cfg):
    """(early, late) masks over prediction indices [seq_len-1] for induction sequences of this data config."""
    i = torch.arange(1, cfg.seq_len)
    c = i - cfg.offset
    return (c >= 1) & (c <= cfg.period_min - 1), c >= cfg.period_max + 1


def icl_olsson(losses, cfg):
    """losses [B, seq_len-1] on induction sequences -> late-window mean minus early-window mean (negative = ICL)."""
    early, late = olsson_windows(cfg)
    return float(losses[:, late.to(losses.device)].mean() - losses[:, early.to(losses.device)].mean())


def token_categories(cfg, ev, ev_look=None):
    """Category label per evaluation token (flattened in the same order as checkpoint_token_losses)."""
    n, L = ev["n"], cfg.seq_len
    ind, base = position_masks(ev["period"][:n].cpu(), L, cfg.offset)
    cat = np.full((n, L - 1), "induction_other", dtype=object)
    cat[ind.numpy()] = "induction_repeat"
    cat[base.numpy()] = "induction_first_copy"
    cats = [cat.reshape(-1)]
    if ev_look is not None:
        tok, lag = ev_look["tokens"].cpu(), ev_look["lag"]
        m = lookup_target_mask(L, lag, ev_look["block"], ev_look["offset"], mode=ev_look.get("mode", "block"))
        i = torch.arange(1, L)
        src = tok[:, (i - lag).clamp(min=0)].clamp(max=ev_look["vocab"] - 1)
        rule = (tok[:, 1:] == ev_look["perm"].cpu()[src]) & m[None]   # the token really is pi(token lag back)
        cats.append(np.where(rule.numpy(), "lookup_rule", "lookup_other").reshape(-1))
    return np.concatenate(cats)


@torch.no_grad()
def checkpoint_token_losses(run_dir, device="cpu", steps=None):
    """Returns dict(steps, losses [n_ckpt, n_tokens] float32, categories [n_tokens], icl_olsson [n_ckpt], cfg).
    Token order: induction eval sequences (aligned half) row by row, then lookup eval sequences (mixtures)."""
    cfg = run_seq_config(run_dir)
    ev = eval_batch(cfg, device)
    ev_look = lookup_eval_batch(cfg, device) if cfg.data.mixture else None
    steps = steps or checkpoint_steps(run_dir)
    aligned = ev["tokens"][: ev["n"]]
    rows, icl = [], []
    for s in steps:
        m, _ = load_seq_model(run_dir, s, device)
        li = lm_losses(m(aligned), aligned)
        parts = [li.reshape(-1)]
        if ev_look is not None:
            parts.append(lm_losses(m(ev_look["tokens"]), ev_look["tokens"]).reshape(-1))
        rows.append(torch.cat(parts).float().cpu())
        icl.append(icl_olsson(li, cfg.data))
    return dict(steps=list(steps), losses=torch.stack(rows).numpy(), categories=token_categories(cfg.data, ev, ev_look),
                icl_olsson=icl, cfg=cfg)


def loss_pca(losses, k=3):
    """PCA of a [n_ckpt, n_tokens] loss matrix, centred across checkpoints.
    Returns dict(proj [n_ckpt, k], components [k, n_tokens], explained [k] (variance ratios))."""
    X = losses - losses.mean(0, keepdims=True)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    k = min(k, len(S))
    sign = np.sign(Vt[:k].sum(1, keepdims=True))   # orient each component so its loadings sum positive
    sign[sign == 0] = 1
    var = S ** 2
    return dict(proj=U[:, :k] * S[:k] * sign.T, components=Vt[:k] * sign, explained=var[:k] / var.sum())


def loading_by_category(components, categories):
    """Mean loading per token category for each component: {category: [mean loading per component]}.
    A large positive mean = tokens of that type change together along that component."""
    return {c: components[:, categories == c].mean(1).tolist() for c in sorted(set(categories))}

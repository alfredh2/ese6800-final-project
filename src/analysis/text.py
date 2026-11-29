"""Progress measures on natural-language evaluation windows (text mode; see src/text_data.py).

text_loss          mean next-token loss on the validation windows (end-of-text targets excluded)
text_icl           Olsson et al. (2022)-style ICL score with their sign (negative = in-context learning): mean loss at
                   late story positions minus mean loss at early story positions, using each token's position within
                   its own story (windows start at story starts, so it is known). Defaults: early [10, 30),
                   late [150, 400), i.e. their 50th vs 500th token scaled to short stories.
text_icl_window    the same by position in the window (crosses story boundaries; for comparison with Olsson's
                   fixed-context definition)
text_loss_by_docpos  mean loss per story-position bin (edges in text_docpos_edges), for loss-vs-position plots

text_repeat_progress (repeated real text; batch from src.text_data.text_repeat_batch), all on the second-copy targets
except the first, which no context mechanism can predict:
text_rep_loss_fresh / _shuffled / _repeat   loss after a different segment / a shuffled copy / an exact copy
text_rep_copy_gap  fresh - shuffled: the gain from having seen the same tokens (unigram copying)
text_rep_ind_gap   shuffled - repeat: the gain from their order (induction); a count-based copier scores exactly 0
text_rep_prev_scores / text_rep_ind_scores  per layer and head, on the repeat rows: attention to the previous token,
                   and from each second-copy token to the token after its first occurrence (prefix matching)
Logits are computed in chunks of rows, so memory stays bounded with a 50k-token vocabulary.
"""
import torch

from ..seq_data import lm_losses

EDGES = [0, 5, 10, 20, 50, 100, 150, 200, 300, 400, 10 ** 9]


def _mean(x, m):
    return float(x[m].mean()) if m.any() else float("nan")


@torch.no_grad()
def text_progress(model, batch, cfg, chunk=4):
    tok, eot = batch["tokens"], batch["eot"]
    losses = torch.cat([lm_losses(model(tok[i:i + chunk]), tok[i:i + chunk]) for i in range(0, len(tok), chunk)])
    tgt = tok[:, 1:]
    dp = batch["docpos"][:, 1:]                       # story position of each target token
    ok = tgt != eot
    early = ok & (dp >= cfg.text_early_min) & (dp < cfg.text_early_max)
    late = ok & (dp >= cfg.text_late_min) & (dp < cfg.text_late_max)
    L = tok.shape[1]
    i = torch.arange(1, L, device=tok.device)[None].expand_as(tgt)   # window position of each target
    w_early = ok & (i >= cfg.text_early_min) & (i < cfg.text_early_max)
    w_late = ok & (i >= L - (cfg.text_late_max - cfg.text_late_min))
    by_bin = [_mean(losses, ok & (dp >= lo) & (dp < hi)) for lo, hi in zip(EDGES[:-1], EDGES[1:])]
    return dict(text_loss=_mean(losses, ok), text_icl=_mean(losses, late) - _mean(losses, early),
                text_icl_window=_mean(losses, w_late) - _mean(losses, w_early),
                text_n_early=int(early.sum()), text_n_late=int(late.sum()),
                text_loss_by_docpos=by_bin, text_docpos_edges=EDGES[:-1])


@torch.no_grad()
def text_repeat_progress(model, batch, chunk=16):
    tok, n, P = batch["tokens"], batch["n"], batch["seg_len"]
    losses = torch.cat([lm_losses(model(tok[i:i + chunk]), tok[i:i + chunk]) for i in range(0, len(tok), chunk)])
    second = losses[:, P + 1:2 * P]                   # targets B[1:] of the second copy
    lf, ls, lr = (float(second[k * n:(k + 1) * n].mean()) for k in range(3))
    q = torch.arange(P + 1, 2 * P, device=tok.device)   # query positions holding B[0..P-2] in the second copy
    prev, ind = [], []
    for i in range(0, n, chunk):
        _, cache = model(tok[2 * n + i:2 * n + min(i + chunk, n)], return_cache=True)
        pats = [cache[f"blocks.{l}.pattern"] for l in range(len(model.blocks))]
        prev.append(torch.stack([p[:, :, q, q - 1].sum((0, 2)) for p in pats]))
        ind.append(torch.stack([p[:, :, q, q - P + 1].sum((0, 2)) for p in pats]))
    norm = n * len(q)
    prev, ind = (torch.stack(x).sum(0) / norm for x in (prev, ind))
    return dict(text_rep_loss_fresh=lf, text_rep_loss_shuffled=ls, text_rep_loss_repeat=lr,
                text_rep_copy_gap=lf - ls, text_rep_ind_gap=ls - lr,
                text_rep_prev_scores=prev.tolist(), text_rep_ind_scores=ind.tolist(),
                text_rep_max_prev_l0=float(prev[0].max()), text_rep_max_ind_l1plus=float(ind[1:].max()))

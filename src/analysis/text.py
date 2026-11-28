"""Progress measures on natural-language evaluation windows (text mode; see src/text_data.py).

text_loss          mean next-token loss on the validation windows (end-of-text targets excluded)
text_icl           Olsson et al. (2022)-style ICL score with their sign (negative = in-context learning): mean loss at
                   late story positions minus mean loss at early story positions, using each token's position within
                   its own story (windows start at story starts, so it is known). Defaults: early [10, 30),
                   late [150, 400), i.e. their 50th vs 500th token scaled to short stories.
text_icl_window    the same by position in the window (crosses story boundaries; for comparison with Olsson's
                   fixed-context definition)
text_loss_by_docpos  mean loss per story-position bin (edges in text_docpos_edges), for loss-vs-position plots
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

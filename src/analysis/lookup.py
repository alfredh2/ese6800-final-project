"""Progress measures for the lookup family (the second capability in a mixture; see src/seq_data.py).

Structural: the lag score of a head is its share of attention, from the query just before each lookup target, on the
position `lag` back from the target (`lag - 1` back from the query): for lag 2 this is previous-token attention
measured on lookup sequences. Targets are the fixed slots in block mode and every content position from `lag` on in
dense mode, so in dense mode the score is averaged over all positions.
Behavioral, at the lookup targets:
  lookup_solved       (ln V - loss) / (ln V - optimal loss): 0 = chance, 1 = as good as knowing pi exactly. The optimum
                      is 0 in block mode; in dense mode it is computed for the tokens actually drawn (-log q where the
                      rule holds, -log r elsewhere), which removes the batch's sampling noise in the rule rate; for the
                      noise kind the expected perm optimum is used, so the score stays ~0 (nothing learnable).
  lookup_acc          top-1 accuracy at the targets (ceiling ~ lookup_prob + (1 - lookup_prob)/V in dense mode)
  lookup_acc_on_rule  accuracy where the token really is pi(token lag back) (ceiling 1)
Other content positions are unpredictable: lookup_filler_loss should stay at ln V.
"""
import math
import torch

from ..seq_data import lm_losses, lookup_target_mask
from .progress import first_sustained, layer_scores


def lag_masks(seq_len, lag, block, offset=0, device="cpu", mode="block"):
    """(target [Q, K], query [Q]): from query i-1 to key i-lag for every lookup target i."""
    i = torch.arange(1, seq_len, device=device)[lookup_target_mask(seq_len, lag, block, offset, device, mode)]
    target = torch.zeros(seq_len, seq_len, dtype=torch.bool, device=device)
    target[i - 1, i - lag] = True
    query = torch.zeros(seq_len, dtype=torch.bool, device=device)
    query[i - 1] = True
    return target, query


@torch.no_grad()
def lookup_progress(model, batch):
    tok, lag, mode = batch["tokens"], batch["lag"], batch.get("mode", "block")
    L = tok.shape[1]
    logits, cache = model(tok, return_cache=True)
    losses = lm_losses(logits, tok)
    m = lookup_target_mask(L, lag, batch["block"], batch["offset"], tok.device, mode)
    filler = torch.zeros_like(m)
    filler[batch["offset"]:] = True                  # predictions of content tokens after the first ...
    filler &= ~m                                     # ... that are not lookup targets (unpredictable: chance)
    tgt = tok[:, 1:]
    i = torch.arange(1, L, device=tok.device)
    src = tok[:, (i - lag).clamp(min=0)]             # the token `lag` back from each target
    rule = (tgt == batch["perm"][src.clamp(max=batch["vocab"] - 1)]) & (i >= lag)[None] & m[None]
    hit = logits[:, :-1].argmax(-1) == tgt
    loss_t = losses[:, m].mean().item()
    lnv, opt = math.log(batch["vocab"]), batch.get("optimal_loss", 0.0)
    if mode == "dense" and batch["kind"] == "perm":
        # optimum for the tokens actually drawn: -log q where the target is pi(token lag back), -log r elsewhere
        V, p = batch["vocab"], batch["prob"]
        q, r = p + (1 - p) / V, (1 - p) / V
        opt = float((rule[:, m].double() * -math.log(q) + (~rule[:, m]).double() * (-math.log(r) if r > 0 else 0.0)).mean())
    lt, lq = lag_masks(L, lag, batch["block"], batch["offset"], tok.device, mode)
    scores = layer_scores(cache, len(model.blocks), lt, lq)
    best = max((scores[l][h], l, h) for l in range(len(scores)) for h in range(len(scores[l])))
    return dict(lookup_loss=loss_t, lookup_acc=hit[:, m].double().mean().item(),
                lookup_acc_on_rule=hit[rule].double().mean().item() if rule.any() else float("nan"),
                lookup_solved=(lnv - loss_t) / (lnv - opt), lookup_optimal_loss=opt,
                lookup_filler_loss=losses[:, filler].mean().item() if filler.any() else float("nan"),
                lag_scores=scores, max_lag_score=best[0], best_lag_head=[best[1], best[2]],
                lag_total_by_layer=[sum(s) for s in scores])


def lookup_milestones(rows, solved=0.5, lag_attn=0.5, window_steps=100):
    """First step sustained over `window_steps` with lookup_solved >= solved / max lag score >= lag_attn.
    Provisional thresholds, like the induction ones."""
    return dict(lookup=first_sustained(rows, lambda r: r["lookup_solved"] >= solved, window_steps),
                lag_attn=first_sustained(rows, lambda r: r["max_lag_score"] >= lag_attn, window_steps))

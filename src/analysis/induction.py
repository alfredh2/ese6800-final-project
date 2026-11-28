"""Induction-circuit progress measures, built on the generic layer in src/analysis/progress.py.

Hypothesis (Olsson et al. 2022): a previous-token head in layer 0 writes "the token before me" into the residual
stream; an induction head in a later layer matches the current token against it, attends to the position after
an earlier occurrence of the current token, and copies that token to the output.

All measures run on an evaluation batch from `src.seq_data.paired_batch`: n aligned sequences (a base segment and
exact repeats) followed by their n shuffled controls (same base, later segments freshly permuted).

Structural scores (aligned half), from target masks defined by the tokens alone (no `period`), so they apply
unchanged to any token data:
  previous-token  query k -> key k - 1, for k >= 1.
  induction       query k -> every key m <= k with tokens[m-1] == tokens[k] (all positions that follow an earlier
                  occurrence of the current token, including accidental repeats), for queries with at least one such
                  m. The score is the head's total attention on that set (prefix matching).

Behavioral scores:
  gap       PRIMARY. Paired loss gap, control minus aligned, at matched repeated positions. With distinct base tokens
            any predictor that uses only token counts in context (in-context unigram copying, "predict a token not yet
            seen") contributes exactly zero, so the gap measures use of the *order* of earlier occurrences. Copiers
            that weight occurrences by position (recency) leak a little. Not bounded by a baseline loss: a working
            induction head is also confidently wrong on the control. `gap_frac` = gap / reference gap (the teacher's
            for a student; the run's own final gap by default in the milestones).
  icl_seen  aligned half: mean loss at baseline positions whose target already occurs in context minus mean loss at
            repeated positions. Reduces but does not remove the unigram-copying confound. Secondary.
  icl       aligned half: raw Olsson-style ICL score (all baseline positions). Not induction-specific: copying any
            token seen so far earns most of it. Kept for comparability. `*_frac` = score / its baseline loss.

Milestones (first step sustained over `window_steps` steps; None if never reached):
  prev_token             max layer-0 previous-token score >= thresholds.prev_token
  induction_attn         max induction score over layers >= 1 >= thresholds.induction_attn
  icl                    gap / reference gap >= thresholds.icl_frac       (icl_seen, icl_raw: the secondary scores)
  dependence             (tracked circuit) gap / reference >= icl_floor_frac, mean-ablating the circuit removes
                         >= dependence_frac of the gap, layer-matched random head sets remove <= control_frac_max
  prev_token_dependence  the same, ablating only the circuit's layer-0 head (with layer-0 single-head controls); a
                         single-layer copier does not need a previous-token head, induction does (K-composition)
**The default thresholds are provisional**: set before any model was trained, to be frozen in a protocol
(and pinned by a test, as in Phase 2) after a pilot and before any confirmatory comparison.
"""
from dataclasses import dataclass, asdict
import math
import torch

from ..seq_data import icl_score, lm_losses, paired_gap, position_masks, target_seen_mask
from .progress import component_attribution, first_sustained, layer_matched_controls, layer_scores, mean_z


# ------------------------------------------------------------------ target masks
def previous_token_masks(seq_len, device="cpu"):
    """(target [Q, K], query [Q]): query k attends to key k - 1; queries k >= 1."""
    k = torch.arange(seq_len, device=device)
    return k[None, :] == (k[:, None] - 1), k >= 1


def induction_masks(tokens):
    """(target [B, Q, K], query [B, Q]): key m qualifies for query k iff 1 <= m <= k and tokens[m-1] == tokens[k];
    a query qualifies iff it has at least one such key (its token occurred earlier)."""
    B, L = tokens.shape
    prev = torch.full_like(tokens, -1)
    prev[:, 1:] = tokens[:, :-1]                                   # prev[m] = tokens[m-1]; -1 never matches
    target = prev[:, None, :] == tokens[:, :, None]                # [B, Q=k, K=m]
    target &= torch.ones(L, L, dtype=torch.bool, device=tokens.device).tril()[None]   # m <= k (causal)
    return target, target.any(-1)


# ------------------------------------------------------------------ behavior
def behavior_masks(tokens, period, offset=0):
    """(induction, baseline, baseline_seen) position masks [B, L-1] for aligned sequences, aligned with lm_losses.
    `offset`: content start (1 when sequences begin with a family marker)."""
    ind, base = position_masks(period, tokens.shape[1], offset)
    return ind, base, base & target_seen_mask(tokens)


def induction_behaviors(batch):
    """{'gap', 'icl_seen', 'icl'}: behavior(logits of the whole paired batch) -> float, for component_attribution."""
    tok, per, n, off = batch["tokens"], batch["period"], batch["n"], batch.get("offset", 0)
    ind, base, seen = behavior_masks(tok[:n], per[:n], off)
    return {"gap": lambda lg: paired_gap(lm_losses(lg, tok), per, n, off),
            "icl_seen": lambda lg: icl_score(lm_losses(lg[:n], tok[:n]), ind, seen),
            "icl": lambda lg: icl_score(lm_losses(lg[:n], tok[:n]), ind, base)}


def loss_summary(logits, batch, reference_gap=None):
    tok, per, n = batch["tokens"], batch["period"], batch["n"]
    losses = lm_losses(logits, tok)
    la, lc = losses[:n], losses[n:]
    ind, base, seen = behavior_masks(tok[:n], per[:n], batch.get("offset", 0))
    mean = lambda x, m: float(x[m].mean()) if m.any() else float("nan")
    li, lb, ls, lcm = mean(la, ind), mean(la, base), mean(la, seen), mean(lc, ind)
    frac = lambda num, den: num / den if den is not None and den > 0 else float("nan")
    return dict(loss=float(la.mean()), loss_induction=li, loss_control_matched=lcm, gap=lcm - li,
                gap_frac=frac(lcm - li, reference_gap), loss_baseline=lb, loss_baseline_seen=ls,
                icl=lb - li, icl_frac=frac(lb - li, lb), icl_seen=ls - li, icl_seen_frac=frac(ls - li, ls),
                n_baseline_seen=int(seen.sum()))


# ------------------------------------------------------------------ circuit selection
def head_scores(cache, tokens, n_layers):
    """Per-layer, per-head previous-token and induction scores on `tokens` (lists of lists of floats).
    The cache may hold more rows than `tokens` (e.g. a paired batch); only the first len(tokens) are scored."""
    n = tokens.shape[0]
    sub = {f"blocks.{l}.pattern": cache[f"blocks.{l}.pattern"][:n] for l in range(n_layers)}
    pt, pq = previous_token_masks(tokens.shape[1], tokens.device)
    it, iq = induction_masks(tokens)
    return layer_scores(sub, n_layers, pt, pq), layer_scores(sub, n_layers, it, iq)


def select_induction_circuit(prev, ind):
    """[(0, best previous-token head in layer 0), (l*, h*) best induction head over layers >= 1]."""
    h0 = max(range(len(prev[0])), key=lambda h: prev[0][h])
    l1, h1 = max(((l, h) for l in range(1, len(ind)) for h in range(len(ind[l]))), key=lambda lh: ind[lh[0]][lh[1]])
    return [(0, h0), (l1, h1)]


# ------------------------------------------------------------------ per-checkpoint measures
@torch.no_grad()
def induction_progress(model, batch, circuit=None, reference_gap=None, n_random=20, seed=0, mode="mean"):
    """All induction progress measures for one checkpoint on one fixed paired evaluation batch.
    circuit: a fixed head set tracked across checkpoints (e.g. selected at the final checkpoint); the checkpoint's own
    selection is always reported as `own_circuit`. reference_gap: normalizer for gap_frac (e.g. the teacher's gap).
    Attribution keys without a suffix refer to the paired gap. Returns a JSON-serializable dict."""
    n_layers, n_heads = len(model.blocks), model.blocks[0].n_heads
    tok, n = batch["tokens"], batch["n"]
    logits, cache = model(tok, return_cache=True)
    prev, ind = head_scores(cache, tok[:n], n_layers)
    row = dict(loss_summary(logits, batch, reference_gap), prev_token_scores=prev, induction_scores=ind,
               max_prev_token_l0=max(prev[0]), max_induction_l1plus=max(max(s) for s in ind[1:]),
               prev_token_total_l0=sum(prev[0]), induction_total_l1plus=sum(sum(s) for s in ind[1:]),
               own_circuit=[list(c) for c in select_induction_circuit(prev, ind)])
    if circuit is None:
        return row
    circuit = [tuple(int(x) for x in c) for c in circuit]
    fns = induction_behaviors(batch)
    means = mean_z(cache, n_layers) if mode == "mean" else None
    controls = layer_matched_controls(circuit, n_layers, n_heads, n_random, seed)
    att = component_attribution(model, tok, {"gap": fns["gap"], "icl_seen": fns["icl_seen"]}, circuit, controls,
                                mode, means)
    row.update(circuit=[list(c) for c in circuit], n_controls=len(controls), ablation_mode=mode,
               circuit_frac_removed=att["gap"]["frac_removed"],
               control_frac_removed_mean=att["gap"]["control_frac_removed_mean"],
               control_frac_removed_max=att["gap"]["control_frac_removed_max"],
               circuit_frac_removed_icl_seen=att["icl_seen"]["frac_removed"],
               circuit_head_scores={f"L{l}H{h}": dict(prev_token=prev[l][h], induction=ind[l][h]) for l, h in circuit})
    per_head = {}
    for head in circuit:                                       # each head alone, with its own layer-matched controls
        hc = layer_matched_controls([head], n_layers, n_heads, n_random, seed)
        a = component_attribution(model, tok, fns["gap"], [head], hc, mode, means)
        per_head[f"L{head[0]}H{head[1]}"] = dict(frac_removed=a["frac_removed"],
                                                 control_frac_removed_mean=a["control_frac_removed_mean"])
    row["per_head"] = per_head
    l0 = [f"L{l}H{h}" for l, h in circuit if l == 0]
    if l0:
        row["prev_head_frac_removed"] = per_head[l0[0]]["frac_removed"]
        row["prev_head_control_frac_removed_mean"] = per_head[l0[0]]["control_frac_removed_mean"]
    return row


# ------------------------------------------------------------------ milestones
@dataclass(frozen=True)
class InductionThresholds:
    prev_token: float = 0.5
    induction_attn: float = 0.5
    icl_frac: float = 0.5
    dependence_frac: float = 0.5
    control_frac_max: float = 0.1
    icl_floor_frac: float = 0.1   # dependence is only meaningful once there is a gap to remove
    window_steps: int = 100       # provisional; depends on checkpoint density and run length


def induction_milestones(rows, th=InductionThresholds(), reference_gap=None):
    """Milestone steps from induction_progress rows (each with a 'step' key), ordered by step.
    reference_gap: the gap that defines 100% (pass the teacher's for a student); default: the run's final gap."""
    ref = rows[-1]["gap"] if (reference_gap is None and rows) else reference_gap
    ok_ref = ref is not None and not math.isnan(ref) and ref > 0
    gfrac = (lambda r: r["gap"] / ref) if ok_ref else (lambda r: float("nan"))
    w = th.window_steps
    out = dict(prev_token=first_sustained(rows, lambda r: r["max_prev_token_l0"] >= th.prev_token, w),
               induction_attn=first_sustained(rows, lambda r: r["max_induction_l1plus"] >= th.induction_attn, w),
               icl=first_sustained(rows, lambda r: gfrac(r) >= th.icl_frac, w),
               icl_seen=first_sustained(rows, lambda r: r["icl_seen_frac"] >= th.icl_frac, w),
               icl_raw=first_sustained(rows, lambda r: r["icl_frac"] >= th.icl_frac, w))
    floor = lambda r: gfrac(r) >= th.icl_floor_frac
    if rows and "circuit_frac_removed" in rows[0]:
        out["dependence"] = first_sustained(
            rows, lambda r: floor(r) and r["circuit_frac_removed"] >= th.dependence_frac
            and r["control_frac_removed_mean"] <= th.control_frac_max, w)
    if rows and "prev_head_frac_removed" in rows[0]:
        out["prev_token_dependence"] = first_sustained(
            rows, lambda r: floor(r) and r["prev_head_frac_removed"] >= th.dependence_frac
            and r["prev_head_control_frac_removed_mean"] <= th.control_frac_max, w)
    out["reference_gap"] = ref if ok_ref else None
    out["thresholds"] = asdict(th)
    return out

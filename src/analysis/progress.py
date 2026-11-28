"""Generic progress measures for circuit formation: nothing here is specific to induction or to one task.

A circuit hypothesis is a set of attention heads, `circuit = [(layer, head), ...]`. Four kinds of evidence:

  structural  `attention_score`: share of a head's attention that lands on a hypothesized target set, given as a
              boolean mask [B, Q, K] (which keys a head *should* attend to from each query) plus a query mask
              [B, Q] (which queries the hypothesis applies to). Any attention hypothesis -- previous-token,
              induction, a name-mover attending to the indirect object -- is just a different mask.
  behavioral  any `behavior(logits) -> float` on an evaluation batch (e.g. the in-context-learning score).
  causal      `component_attribution`: behavior drop when the circuit's per-head outputs are ablated (zero or
              mean over the batch, per position) via the model's `z_hook`, compared with layer-matched random
              head sets of the same size. The same hook supports activation patching (replace z by another run's).
  temporal    `first_sustained`: first step at which a condition holds without interruption over a window of
              *steps*. The window is in steps, not checkpoints, so runs saved at different checkpoint densities
              are judged by the same criterion (a count-based sustain rule does not have that property).

Works with any model exposing `blocks[i].n_heads`, a `z_hook=(layer, z) -> z` forward argument and the
`blocks.{i}.pattern` / `blocks.{i}.z` cache keys (src/seq_model.py).
"""
import itertools
import math
import numpy as np
import torch


# ------------------------------------------------------------------ structural
def attention_score(pattern, target_mask, query_mask):
    """Per-head share of attention on the target keys, averaged over the queries the hypothesis applies to.
    pattern [B, H, Q, K]; target_mask [B, Q, K] or [Q, K] (bool); query_mask [B, Q] or [Q] (bool).
    Returns a float64 tensor [H] in [0, 1]; nan for every head if no query qualifies."""
    tm = target_mask if target_mask.dim() == 3 else target_mask.unsqueeze(0)
    qm = query_mask if query_mask.dim() == 2 else query_mask.unsqueeze(0)
    tm = tm.expand(pattern.shape[0], -1, -1)
    qm = qm.expand(pattern.shape[0], -1).to(pattern.dtype)
    on_target = (pattern * tm.unsqueeze(1)).sum(-1)                          # [B, H, Q]
    n = qm.sum()
    if n == 0:
        return torch.full((pattern.shape[1],), float("nan"), dtype=torch.float64)
    return ((on_target * qm.unsqueeze(1)).sum((0, 2)) / n).double()


def layer_scores(cache, n_layers, target_mask, query_mask):
    """attention_score for every layer: list (per layer) of lists (per head) of floats."""
    return [attention_score(cache[f"blocks.{l}.pattern"], target_mask, query_mask).tolist() for l in range(n_layers)]


# ------------------------------------------------------------------ causal
def by_layer(circuit):
    out = {}
    for l, h in circuit:
        out.setdefault(int(l), []).append(int(h))
    return {l: sorted(set(hs)) for l, hs in out.items()}


def mean_z(cache, n_layers):
    """Per-layer mean per-head output over the batch, per position: list of [H, P, d_head] (mean-ablation values)."""
    return [cache[f"blocks.{l}.z"].mean(0) for l in range(n_layers)]


def head_ablation_hook(circuit, mode="mean", means=None):
    """z_hook replacing the circuit heads' outputs by zero (mode='zero') or by their batch mean per position
    (mode='mean', needs `means` from mean_z). Other heads and layers pass through unchanged."""
    assert mode in ("zero", "mean"), mode
    assert mode == "zero" or means is not None, "mean ablation needs means=mean_z(cache, n_layers)"
    groups = by_layer(circuit)

    def hook(layer, z):
        heads = groups.get(layer)
        if not heads:
            return z
        z = z.clone()
        if mode == "zero":
            z[:, heads] = 0
        else:
            z[:, heads] = means[layer][heads][:, : z.shape[2]].unsqueeze(0).to(z.dtype)
        return z
    return hook


def layer_matched_controls(circuit, n_layers, n_heads, n_random=20, seed=0):
    """Random head sets with the circuit's per-layer head counts, drawn from heads outside the circuit.
    Enumerates all such sets when there are at most n_random of them; returns [] if none exist."""
    groups = by_layer(circuit)
    per_layer = []
    for l, hs in groups.items():
        cand = [h for h in range(n_heads) if h not in hs]
        if len(cand) < len(hs):
            return []
        per_layer.append((l, cand, len(hs)))
    total = math.prod(math.comb(len(c), k) for _, c, k in per_layer)
    if total <= n_random:
        combos = itertools.product(*[itertools.combinations(c, k) for _, c, k in per_layer])
        sets = [sorted((l, h) for (l, _, _), hs in zip(per_layer, combo) for h in hs) for combo in combos]
        return sorted(sets)
    rng = np.random.default_rng(seed)
    seen = set()
    while len(seen) < n_random:
        s = tuple(sorted((l, int(h)) for l, c, k in per_layer for h in rng.choice(c, k, replace=False)))
        seen.add(s)
    return [list(s) for s in sorted(seen)]


def _summarize(full, ablated, ctrl, mode):
    frac = lambda v: (full - v) / full if full > 0 else float("nan")
    return dict(full=full, ablated=ablated, drop=full - ablated, frac_removed=frac(ablated), mode=mode,
                control_ablated=ctrl,
                control_drop_mean=float(np.mean([full - v for v in ctrl])) if ctrl else float("nan"),
                control_frac_removed_mean=float(np.mean([frac(v) for v in ctrl])) if ctrl else float("nan"),
                control_frac_removed_max=float(np.max([frac(v) for v in ctrl])) if ctrl else float("nan"))


@torch.no_grad()
def component_attribution(model, tokens, behavior, circuit, controls=(), mode="mean", means=None):
    """Behavior with the circuit ablated vs intact, and the same for each control set.
    `behavior` is a callable logits -> float, or a dict name -> callable (one ablated forward pass per head set
    serves every behavior; the result is then a dict of results per name).
    `frac_removed` = (full - ablated) / full: the share of the behavior the components carry (nan if full <= 0,
    where a share is not meaningful). The mean-ablation reference is the evaluation batch itself unless `means`
    is given."""
    multi = isinstance(behavior, dict)
    fns = behavior if multi else {"_": behavior}
    logits, cache = model(tokens, return_cache=True)
    if mode == "mean" and means is None:
        means = mean_z(cache, len(model.blocks))

    def run(c):
        lg = model(tokens, z_hook=head_ablation_hook(c, mode, means))
        return {n: f(lg) for n, f in fns.items()}

    full = {n: f(logits) for n, f in fns.items()}
    a, ctrl = run(circuit), [run(c) for c in controls]
    out = {n: _summarize(full[n], a[n], [x[n] for x in ctrl], mode) for n in fns}
    return out if multi else out["_"]


# ------------------------------------------------------------------ temporal
def first_sustained(rows, cond, window_steps=0, step_key="step"):
    """First step starting an uninterrupted run of rows satisfying `cond` that spans >= window_steps steps.
    window_steps = 0 -> first step at which cond holds. None if never reached (a run that is still going when the
    rows end but spans less than the window does not count: never fabricate a milestone). Rows ordered by step."""
    start = None
    for r in rows:
        if cond(r):
            start = r[step_key] if start is None else start
            if r[step_key] - start >= window_steps:
                return start
        else:
            start = None
    return None

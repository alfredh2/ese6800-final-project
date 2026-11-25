"""Per-example circuit importance for circuit-guided data selection (diagnostic feasibility study).

An example's importance is how much the teacher's correct-answer logit margin (or loss) degrades when the teacher's
key circuit is ablated, evaluated per row of the full (a, b) grid. Only teacher outputs and labels of the rows being
scored enter the score; validation rows are scored too but only used for evaluation, and the test split is never read.

Interventions (all generic over "model -> ablated model", so head/neuron/channel ablations plug in the same way):
    embedding ablation : key Fourier frequencies projected out of W_E (the Phase 2 weight-space intervention)
    logit projection   : key (a+b) components removed from the grid logits (the reference 'excluded' logits; a
                         post-hoc, grid-global linear projection, not a re-run of the network)
    head / neuron      : zero one attention head's W_O slice, or a set of MLP neurons' output rows
"""
import copy
import numpy as np
import torch

from .circuits import ablate_embedding, excluded_logits, grid_forward, make_controls


# ------------------------------------------------------------------ per-example quantities
def margins(logits, labels):
    """Correct-answer logit minus the best other logit, per row [N]."""
    correct = logits.gather(1, labels[:, None])[:, 0]
    other = logits.scatter(1, labels[:, None], float("-inf")).max(1).values
    return correct - other


def per_example_ce(logits, labels):
    return torch.nn.functional.cross_entropy(logits.double(), labels, reduction="none")


def importance_from_logits(L_base, L_abl, labels):
    """Importance of an ablation per row: margin drop (primary), CE increase, and whether it flips the prediction."""
    mb, ma = margins(L_base, labels), margins(L_abl, labels)
    return {"margin_drop": mb - ma,
            "ce_increase": per_example_ce(L_abl, labels) - per_example_ce(L_base, labels),
            "flip": ((mb > 0) & (ma <= 0)).double()}


# ------------------------------------------------------------------ interventions (model -> ablated model)
def head_ablated(model, head):
    m = copy.deepcopy(model)
    with torch.no_grad():
        m.blocks[0].W_O[head] = 0
    return m


def neurons_ablated(model, neuron_idx):
    m = copy.deepcopy(model)
    with torch.no_grad():
        m.blocks[0].W_out[list(int(i) for i in neuron_idx)] = 0
    return m


def ablation_logits(model, tokens, intervene):
    return grid_forward(intervene(model), tokens)


def circuit_importance(model, data, grid, key_freqs, L_base=None, n_random=20, seed=0):
    """Importance of the key-frequency circuit for every grid row, with equal-size random non-key controls.
    Returns dict name -> tensor [N] (float64, on the model's device) plus the controls used."""
    L = grid_forward(model, data["tokens"]) if L_base is None else L_base
    y = data["labels"]
    out = {}
    emb = importance_from_logits(L, ablation_logits(model, data["tokens"], lambda m: ablate_embedding(m, key_freqs, grid)), y)
    lg = importance_from_logits(L, excluded_logits(L, grid, key_freqs), y)
    for k, v in emb.items():
        out[f"emb_{k}"] = v
    for k, v in lg.items():
        out[f"logit_{k}"] = v
    sets, _, _ = make_controls([1.0] * (data["p"] // 2), key_freqs, n_random, seed)
    rnd = [importance_from_logits(L, ablation_logits(model, data["tokens"], lambda m, s=s: ablate_embedding(m, s, grid)), y) for s in sets]
    for k in ("margin_drop", "ce_increase", "flip"):
        stack = torch.stack([r[k] for r in rnd])
        out[f"embrand_{k}_mean"] = stack.mean(0)
        out[f"embrand_{k}_max"] = stack.max(0).values
    out["emb_margin_specific"] = out["emb_margin_drop"] - out["embrand_margin_drop_mean"]
    out["margin_full"] = margins(L, y)
    return out, sets


# ------------------------------------------------------------------ teacher-side baselines (no ablation)
def teacher_baselines(L, labels, T=1.0):
    """Teacher confidence/entropy features per row. At T=1 the converged teachers are near one-hot (CE ~ 1e-7), so
    log p(correct) and entropy are dominated by the logit margin; T=2 and the raw margin are reported alongside."""
    lp = torch.log_softmax(L.double() / T, dim=1)
    p = lp.exp()
    return {"t_logp_correct": lp.gather(1, labels[:, None])[:, 0],
            "t_entropy": -(p * lp).sum(1),
            "t_maxprob": p.max(1).values,
            "t_margin": margins(L, labels)}


# ------------------------------------------------------------------ student per-example trajectories
@torch.no_grad()
def student_trajectory(model_loader, steps, tokens, labels):
    """Per-example CE [n_steps, n_rows] and correctness [n_steps, n_rows] of a student over its checkpoints.
    model_loader(step) -> model. tokens/labels are the rows to score."""
    ce, ok = [], []
    for s in steps:
        lg = model_loader(s)(tokens).double()
        ce.append(per_example_ce(lg, labels).cpu())
        ok.append((lg.argmax(1) == labels).cpu())
    return torch.stack(ce).numpy(), torch.stack(ok).numpy()


def first_sustained_correct(ok, steps, min_tail=1):
    """Per example: the first checkpoint step after which the example stays correct at every later checkpoint
    (at least `min_tail` checkpoints). Examples not correct at the last checkpoint get nan (censored)."""
    ok = np.asarray(ok, dtype=bool)
    n, m = ok.shape
    out = np.full(m, np.nan)
    wrong_after = np.cumsum(~ok[::-1], axis=0)[::-1]          # wrong_after[i] = #wrong at checkpoints i..end
    good = (wrong_after == 0)
    tail_ok = ok[-1]
    for j in range(m):
        if tail_ok[j] and n - np.argmax(good[:, j]) >= min_tail and good[:, j].any():
            out[j] = steps[int(np.argmax(good[:, j]))]
    return out


def auc_loss(ce, steps, up_to):
    """Mean per-example CE over checkpoints with step <= up_to (checkpoint-spacing weighted by trapezoid in step)."""
    steps = np.asarray(steps, dtype=float)
    sel = steps <= up_to
    s, c = steps[sel], ce[sel]
    w = np.gradient(s) if len(s) > 1 else np.ones_like(s)
    return (c * w[:, None]).sum(0) / w.sum()

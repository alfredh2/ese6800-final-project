"""Fourier circuit measurements on the full (a, b) grid, following the logit-space definitions of
Nanda et al. (official Grokking_Analysis.ipynb): key frequencies from neuron activations, restricted
('trig') loss, excluded loss, plus causal ablations and controls.

All grid quantities use row = a * p + b (same ordering as src.data.make_pairs). The grid is the complete
p x p input set; selecting frequencies and projecting logits uses only model outputs/activations, never labels.
Losses/accuracies are reported on the train and validation index sets only; test indices are never used.
"""
import copy
import math
import numpy as np
import torch
import torch.nn.functional as F

from .fourier import cos_index, make_fourier_basis, sin_index, remove_numeric_frequencies


# ------------------------------------------------------------------ grid evaluation
@torch.no_grad()
def grid_forward(model, tokens, want_acts=False, chunk=16384):
    """Logits [p^2, p] (float64) for the full grid; optionally last-position MLP post-activations."""
    was = model.training
    model.eval()
    logits, acts = [], []
    for i in range(0, len(tokens), chunk):
        if want_acts:
            lg, c = model(tokens[i:i + chunk], return_cache=True)
            acts.append(c["blocks.0.mlp_post"][:, -1])
        else:
            lg = model(tokens[i:i + chunk])
        logits.append(lg)
    model.train(was)
    logits = torch.cat(logits).double()
    return (logits, torch.cat(acts).double()) if want_acts else logits


# ------------------------------------------------------------------ 2D components in logit space
def component_directions(p, basis):
    """Unit vectors over the p^2 grid for cos(w(a+b)) and sin(w(a+b)), w = 1..p//2. Returns (U_cos, U_sin)
    each [p//2, p^2]. Construction identical to the reference get_component_{cos,sin}_xpy."""
    Bc, Bs = basis[1::2], basis[2::2]
    outer = lambda u, v: torch.einsum("fa,fb->fab", u, v).reshape(len(u), -1)
    U_cos = (outer(Bc, Bc) - outer(Bs, Bs)) / math.sqrt(2)
    U_sin = (outer(Bs, Bc) + outer(Bc, Bs)) / math.sqrt(2)
    return U_cos, U_sin


class FourierGrid:
    """Caches the basis and component directions for a given p/device (float64)."""

    def __init__(self, p, device="cpu"):
        self.p, self.device = p, device
        self.basis = make_fourier_basis(p, device, torch.float64)
        self.U_cos, self.U_sin = component_directions(p, self.basis)

    def rows(self, freqs):
        f = torch.as_tensor(sorted(int(k) for k in freqs), dtype=torch.long, device=self.device) - 1
        return torch.cat([self.U_cos[f], self.U_sin[f]])  # [2|S|, p^2]

    def project(self, L, freqs):
        """Sum of the cos(w(a+b)) and sin(w(a+b)) components of L [p^2, p] for w in freqs."""
        if len(freqs) == 0:
            return torch.zeros_like(L)
        U = self.rows(freqs)
        return U.T @ (U @ L)

    def component_energy(self, L):
        """Squared norm of the (cos + sin) (a+b)-component of L per frequency; [p//2]."""
        return (self.U_cos @ L).pow(2).sum(-1) + (self.U_sin @ L).pow(2).sum(-1)


# ------------------------------------------------------------------ key frequencies
def neuron_frequency_stats(acts, grid):
    """Per-neuron best frequency and fraction of centered-activation variance explained by that frequency's
    2D Fourier terms (linear + quadratic: indices {0, 2f-1, 2f}^2 minus the constant), as in the notebook.
    acts [p^2, d_mlp]. Returns (best_freq [d] in 1..p//2, frac_explained [d])."""
    p, B = grid.p, grid.basis
    A = (acts - acts.mean(0, keepdim=True)).reshape(p, p, -1)
    Fm = torch.einsum("xyz,fx,Fy->fFz", A, B, B)  # 2D Fourier coefficients
    total = Fm.pow(2).sum((0, 1)).clamp_min(1e-30)
    ks = torch.arange(1, p // 2 + 1, device=acts.device)
    idx = torch.stack([torch.zeros_like(ks), 2 * ks - 1, 2 * ks], 1)  # [nf, 3]
    sub = Fm[idx[:, :, None], idx[:, None, :]]  # [nf, 3, 3, d]
    frac = sub.pow(2).sum((1, 2)) / total  # [nf, d]
    best_frac, best = frac.max(0)
    return best + 1, best_frac


def select_key_frequencies(best_freq, min_neurons=1):
    """Reference rule: the set of distinct per-neuron winners (min_neurons=1). A larger min_neurons keeps only
    frequencies that win at least that many neurons (a stricter variant, reported separately)."""
    f, c = np.unique(best_freq.cpu().numpy(), return_counts=True)
    return [int(a) for a, n in zip(f, c) if n >= min_neurons]


# ------------------------------------------------------------------ loss / accuracy / margins
def ce64(logits, labels):
    return F.cross_entropy(logits.double(), labels)


def subset_metrics(logits, labels, idx):
    lg, y = logits[idx], labels[idx]
    correct = lg.gather(1, y[:, None])[:, 0]
    other = lg.scatter(1, y[:, None], float("-inf")).max(1).values
    margin = correct - other
    return dict(loss=ce64(lg, y).item(), acc=(lg.argmax(1) == y).double().mean().item(),
                margin_mean=margin.mean().item(), margin_median=margin.median().item())


def restricted_logits(L, grid, key_freqs):
    """Reference 'trig' logits: key-frequency components only, plus the original batch-mean logits
    (bias correction)."""
    trig = grid.project(L, key_freqs)
    return trig + (L - trig).mean(0, keepdim=True)


def excluded_logits(L, grid, key_freqs):
    """Reference excluded logits: all key-frequency components removed together (no bias correction)."""
    return L - grid.project(L, key_freqs)


def key_energy_fraction(L, grid, key_freqs):
    """Share of the (batch-centered) logit energy carried by the key-frequency (a+b) components."""
    P = grid.project(L, key_freqs)
    return (P.pow(2).sum() / (L - L.mean(0, keepdim=True)).pow(2).sum().clamp_min(1e-30)).item()


# ------------------------------------------------------------------ weight-space ablation (extension)
def ablate_embedding(model, freqs, grid, remove_dc=False):
    """Copy of the model with the given numeric-token frequencies projected out of W_E (an intervention on
    the network, unlike the reference's post-hoc logit projection)."""
    m = copy.deepcopy(model)
    with torch.no_grad():
        m.W_E.copy_(remove_numeric_frequencies(m.W_E.data, freqs, grid.basis.to(m.W_E.dtype), remove_dc, grid.p))
    return m


def keep_only_embedding(model, freqs, grid, keep_dc=True):
    """Copy of the model whose numeric W_E rows retain only the given frequencies (and DC)."""
    m = copy.deepcopy(model)
    drop = [k for k in range(1, grid.p // 2 + 1) if k not in set(int(f) for f in freqs)]
    with torch.no_grad():
        m.W_E.copy_(remove_numeric_frequencies(m.W_E.data, drop, grid.basis.to(m.W_E.dtype), not keep_dc, grid.p))
    return m


# ------------------------------------------------------------------ controls
def make_controls(energy, key_freqs, n_random, seed):
    """Control frequency sets drawn from the non-key frequencies:
    - random: n_random uniform draws
    - energy_matched: for each key frequency (largest energy first) the unused non-key frequency whose
      energy (given vector, indexed by k-1) is closest in log scale. Returns also the achieved energy ratio.
    Sets have the key set's size, capped at the number of available non-key frequencies: a diffuse candidate set
    with more than half of all frequencies cannot be matched in size (the control then uses every non-key
    frequency or the largest-energy subset). With no non-key frequencies, no controls exist (empty sets, nan)."""
    nf = len(energy)
    non_key = [k for k in range(1, nf + 1) if k not in set(key_freqs)]
    m = min(len(key_freqs), len(non_key))
    if m == 0:
        return [], [], float("nan")
    rng = np.random.default_rng(seed)
    random_sets = [sorted(int(x) for x in rng.choice(non_key, m, replace=False)) for _ in range(n_random)]
    e = np.log(np.maximum(np.asarray(energy, dtype=float), 1e-300))
    used, matched = set(), []
    order = sorted(key_freqs, key=lambda k: -e[k - 1])[:m]
    for k in order:
        cand = [c for c in non_key if c not in used]
        c = min(cand, key=lambda c: abs(e[c - 1] - e[k - 1]))
        used.add(c); matched.append(c)
    ratio = float(np.mean([np.exp(e[c - 1] - e[k - 1]) for k, c in zip(order, matched)]))
    return random_sets, sorted(matched), ratio


# ------------------------------------------------------------------ per-checkpoint progress measures
def progress_metrics(model, data, grid, key_freqs, spec_threshold=0.85, precomputed=None):
    """Developmental measures at one checkpoint for a fixed key-frequency set. Also returns the checkpoint's own
    neuron-selected frequency set (for tracking how the set itself emerges) and the embedding spectrum."""
    from .fourier import embedding_spectrum
    p = grid.p
    L, acts = precomputed if precomputed is not None else grid_forward(model, data["tokens"], want_acts=True)
    y, tr, va = data["labels"], data["train"], data["val"]
    out = {}
    for name, lg in (("full", L), ("restricted", restricted_logits(L, grid, key_freqs)),
                     ("excluded", excluded_logits(L, grid, key_freqs))):
        for split, idx in (("train", tr), ("val", va)):
            for k, v in subset_metrics(lg, y, idx).items():
                out[f"{name}_{split}_{k}"] = v
    out["key_logit_energy_frac"] = key_energy_fraction(L, grid, key_freqs)
    best, frac = neuron_frequency_stats(acts, grid)
    out["frac_neurons_specialized"] = (frac >= spec_threshold).double().mean().item()
    out["mean_neuron_frac_explained"] = frac.mean().item()
    own = select_key_frequencies(best)
    out["own_n_key_freqs"] = len(own)
    out["own_key_freqs"] = own
    out["own_key_overlap"] = len(set(own) & set(key_freqs)) / max(len(key_freqs), 1)
    spec = embedding_spectrum(model.W_E.data[:p].double(), grid.basis)
    out["emb_top1"], out["emb_top5"], out["emb_eff_n"] = spec["top1"].item(), spec["top5"].item(), spec["eff_n"].item()
    out["emb_nondc_share"] = spec["nondc_share"].item()
    out["emb_key_frac"] = spec["frac"][[k - 1 for k in key_freqs]].sum().item()
    out["emb_dominant_freq"] = spec["dominant"]
    sq = {n: q.detach().pow(2).sum().item() for n, q in model.named_parameters()}
    out["sum_sq_weights"] = sum(sq.values())
    out["sum_sq_by_param"] = sq
    out["emb_spectrum"] = spec["frac"].tolist()
    return out


# ------------------------------------------------------------------ causal frequency-ablation report
def _eval(L, data, grid, key_freqs):
    v = subset_metrics(L, data["labels"], data["val"])
    t = subset_metrics(L, data["labels"], data["train"])
    return dict(val_loss=v["loss"], val_acc=v["acc"], val_margin_mean=v["margin_mean"], val_margin_median=v["margin_median"],
                train_loss=t["loss"], train_acc=t["acc"], key_logit_energy_frac=key_energy_fraction(L, grid, key_freqs))


def _summ(rows):
    out = {}
    for k in rows[0]:
        a = np.array([r[k] for r in rows])
        out[k] = dict(mean=float(a.mean()), std=float(a.std()), min=float(a.min()), max=float(a.max()))
    return out


def ablation_report(model, data, grid, key_freqs, extra_sets=None, n_random=100, seed=0):
    """Causal frequency ablations for a trained model. Two intervention types:
      logit  : remove the cos/sin(w(a+b)) components of the final logits (reference excluded-loss intervention;
               a post-hoc linear projection of the outputs, not a change to the network).
      embed  : project the frequencies out of the numeric rows of W_E and re-run the network (extension).
    Conditions: key set (all together), each key freq alone, random non-key sets of equal size, energy-matched
    non-key sets (matched in log energy of the corresponding space), plus caller-supplied extra sets.
    Everything is evaluated on the validation (and train) rows only."""
    from .fourier import frequency_energy
    p = grid.p
    L0 = grid_forward(model, data["tokens"])
    emb_e = frequency_energy(model.W_E.data[:p].double(), grid.basis)[1].tolist()
    logit_e = grid.component_energy(L0).tolist()
    rep = {"key_freqs": list(key_freqs), "baseline": _eval(L0, data, grid, key_freqs)}

    def embed_eval(freqs):
        m = ablate_embedding(model, freqs, grid)
        return _eval(grid_forward(m, data["tokens"]), data, grid, key_freqs)

    def logit_eval(freqs):
        return _eval(L0 - grid.project(L0, freqs), data, grid, key_freqs)

    for space, ev, energy in (("logit", logit_eval, logit_e), ("embed", embed_eval, emb_e)):
        r = {"key_all": ev(key_freqs), "key_single": {int(k): ev([k]) for k in key_freqs}}
        rnd, matched, ratio = make_controls(energy, key_freqs, n_random, seed)
        r["control_size"] = len(rnd[0]) if rnd else 0   # equals len(key_freqs) unless capped by available non-key frequencies
        r["random_nonkey"] = _summ([ev(s) for s in rnd]) if rnd else None
        r["energy_matched_nonkey"] = dict(freqs=matched, mean_energy_ratio_to_key=ratio, result=ev(matched)) if matched else None
        r["extra"] = {",".join(map(str, s)): ev(s) for s in (extra_sets or [])}
        r["energy"] = {"key": [energy[k - 1] for k in key_freqs], "nonkey_mean": float(np.mean([energy[k - 1] for k in range(1, p // 2 + 1) if k not in key_freqs]))}
        rep[space] = r
    # embedding-space sufficiency / extremes
    keep = keep_only_embedding(model, key_freqs, grid)
    rep["embed"]["keep_only_key_plus_dc"] = _eval(grid_forward(keep, data["tokens"]), data, grid, key_freqs)
    allf = list(range(1, p // 2 + 1))
    rep["embed"]["remove_all_nondc"] = _eval(grid_forward(ablate_embedding(model, allf, grid), data["tokens"]), data, grid, key_freqs)
    return rep


# ------------------------------------------------------------------ developmental milestones
def milestones(rows, sustain=5, n_key=None):
    """Reproducible circuit-development landmarks from progress_metrics rows (ordered by step).
    All are 'first step at which the measure crosses its threshold (sustained for `sustain` consecutive
    checkpoints)'; None if never. Thresholds are fixed a priori and are not tuned on any run.
      detect         : key (a+b) components carry >= 25% of logit energy AND >= 3x the share expected for a random
                       set of the same size (n_key/(p//2 = 56)); the second clause stops large candidate sets from
                       'detecting' trivially
      dominate       : key components carry >= 90% of logit energy
      dependence     : (full train acc >= 0.9 and) excluded (logit-space) train accuracy <= 50% of full train accuracy
      dependence_emb : (full train acc >= 0.9 and) train accuracy after removing the key frequencies from W_E
                       <= 50% of full train accuracy while equal-size random non-key removals keep >= 75% of it
                       (embedding-space intervention; only if rows carry the embabl_* columns)
      sufficient     : restricted val accuracy >= 0.95 (and, when the control column exists, restricted accuracy
                       of equal-size random non-key sets <= 0.5)
      generalize     : full val accuracy >= 0.95
    """
    n = n_key if n_key is not None else (len(rows[0].get("key_freqs", [])) or None)

    def first(cond):
        run = 0
        for i, r in enumerate(rows):
            run = run + 1 if cond(r) else 0
            if run >= sustain:
                return rows[i - sustain + 1]["step"]
        return None
    chance = (n / 56.0) if n else 0.0
    fit = lambda r: r["full_train_acc"] >= 0.9  # dependence only meaningful once the model fits the training set
    ctrl = "restricted_rand_val_acc" in rows[0]
    out = {"detect": first(lambda r: r["key_logit_energy_frac"] >= max(0.25, 3 * chance)),
           "dominate": first(lambda r: r["key_logit_energy_frac"] >= 0.90),
           "dependence": first(lambda r: fit(r) and r["excluded_train_acc"] <= 0.5 * r["full_train_acc"]),
           "sufficient": first(lambda r: r["restricted_val_acc"] >= 0.95 and (not ctrl or r["restricted_rand_val_acc"] <= 0.5)),
           "generalize": first(lambda r: r["full_val_acc"] >= 0.95)}
    if "embabl_key_train_acc" in rows[0]:
        out["dependence_emb"] = first(lambda r: fit(r) and r["embabl_key_train_acc"] <= 0.5 * r["full_train_acc"]
                                      and r["embabl_rand_train_acc"] >= 0.75 * r["full_train_acc"])
    return out


# ------------------------------------------------------------------ per-checkpoint causal effects and labelling
def causal_metrics(model, data, grid, key_freqs, rand_sets):
    """Embedding-space ablation at one checkpoint: key set removed from W_E, and the mean over equal-size random
    non-key control sets (rand_sets). Train and validation rows only."""
    def ev(freqs):
        L = grid_forward(ablate_embedding(model, freqs, grid), data["tokens"])
        return subset_metrics(L, data["labels"], data["train"]), subset_metrics(L, data["labels"], data["val"])
    t, v = ev(key_freqs)
    out = {"embabl_key_train_acc": t["acc"], "embabl_key_val_acc": v["acc"], "embabl_key_val_loss": v["loss"]}
    if not rand_sets:  # no non-key frequencies available (key set covers every frequency)
        out.update(embabl_rand_train_acc=float("nan"), embabl_rand_val_acc=float("nan"), embabl_rand_val_loss=float("nan"),
                   restricted_rand_val_acc=float("nan"))
        return out
    rs = [ev(s) for s in rand_sets]
    out["embabl_rand_train_acc"] = float(np.mean([a["acc"] for a, _ in rs]))
    out["embabl_rand_val_acc"] = float(np.mean([b["acc"] for _, b in rs]))
    out["embabl_rand_val_loss"] = float(np.mean([b["loss"] for _, b in rs]))
    # sufficiency control: restricted-logit val accuracy for the equal-size random non-key sets
    L = grid_forward(model, data["tokens"])
    out["restricted_rand_val_acc"] = float(np.mean([subset_metrics(restricted_logits(L, grid, s), data["labels"], data["val"])["acc"] for s in rand_sets]))
    return out


def circuit_status(final_val_acc, n_key, spec_frac, report, max_key=12, min_spec=0.25, drop=0.5, rand_drop=0.1):
    """Conservative label for a model's own key-frequency set, fixed a priori.
    'candidate' is the default and the only possible label for a model that has not generalized
    (final val acc < 0.95). 'established' additionally requires a compact set (<= max_key frequencies), a
    non-trivial share of frequency-specialized neurons, and causal specificity in the embedding space: removing
    the key set lowers val accuracy by >= `drop` (absolute) while equal-size random non-key sets lower it by
    <= `rand_drop` on average. Still not proof of the full Fourier algorithm. report = ablation_report() output."""
    reasons = []
    if final_val_acc < 0.95:
        reasons.append("model did not generalize (val acc < 0.95)")
    if n_key > max_key:
        reasons.append(f"diffuse candidate set ({n_key} > {max_key} frequencies)")
    if spec_frac < min_spec:
        reasons.append(f"few frequency-specialized neurons ({spec_frac:.2f} < {min_spec})")
    base, ablation = report["baseline"]["val_acc"], report["embed"]
    if base - ablation["key_all"]["val_acc"] < drop:
        reasons.append("key-set removal does not lower val accuracy by >= %.2f" % drop)
    if ablation["random_nonkey"] is None:
        reasons.append("no non-key frequencies available for a control")
    elif base - ablation["random_nonkey"]["val_acc"]["mean"] > rand_drop:
        reasons.append("random non-key controls also hurt")
    return ("established" if not reasons else "candidate"), reasons

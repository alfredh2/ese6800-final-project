"""Fourier-filtered teacher targets for the Phase 3A causal test.

Decomposition of the teacher's final logits L [N = p^2 grid rows, p classes] (row = a*p + b), following the
Phase 2 / reference projection definitions:
    L = B + K + R
    B : per-class mean over the grid (the input-independent constant/bias term)
    K : projection onto the cos(w(a+b)) and sin(w(a+b)) components of the key frequencies w in S (zero mean)
    R : everything else
Target variants (each [N, p]; the distillation targets are their training rows):
    full          = L
    key_only      = B + K       (reference 'restricted' logits, bias-corrected)
    key_removed   = L - K = B + R   (reference 'excluded' logits; the bias/constant part is kept)
    rand_removed  = L - K_rand       (same operation with an equal-size random non-key frequency set)
    rand_only     = B + K_rand
    onehot_matched_full = c * onehot(label), c chosen so its mean target entropy equals the full teacher's
                    (a label-only control: no teacher information beyond the label)
    scaled_to_X   = c * L, with c chosen so the mean target entropy (at the KD temperature, over the training
                    rows) equals that of variant X: same information as the full logits, X's confidence.
Reconstruction: key_only + key_removed - B = L exactly.
The projection integrates logits over the full input grid (label-free, as in Phase 2); the student only ever
sees the training rows of the resulting targets. Embedding ablations are not used here.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from .circuits import FourierGrid


def decompose(L, grid, key_freqs):
    B = L.mean(0, keepdim=True)
    K = grid.project(L, key_freqs)
    return B, K, L - B - K


def random_nonkey_set(key_freqs, p, seed):
    """Equal-size random set of non-key frequencies (1..p//2), seeded."""
    non_key = [k for k in range(1, p // 2 + 1) if k not in set(key_freqs)]
    rng = np.random.default_rng(seed)
    return sorted(int(x) for x in rng.choice(non_key, len(key_freqs), replace=False))


def entropy(logits, T=1.0, idx=None):
    """Mean entropy (nats) of softmax(logits / T) over rows idx."""
    lg = logits if idx is None else logits[idx]
    lp = F.log_softmax(lg.double() / T, -1)
    return float(-(lp.exp() * lp).sum(-1).mean())


def match_scale(L, target_entropy, T, idx, lo=1e-4, hi=1e4, iters=80):
    """Scale c > 0 with entropy(softmax(c L / T)) = target_entropy (mean over idx). Entropy decreases in c."""
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        if entropy(mid * L, T, idx) > target_entropy:
            lo = mid
        else:
            hi = mid
    return math.sqrt(lo * hi)


def build_variants(L, grid, key_freqs, rand_freqs, idx_train, T=2.0, labels=None):
    B, K, R = decompose(L, grid, key_freqs)
    Kr = grid.project(L, rand_freqs)
    v = {"full": L, "key_only": B + K, "key_removed": L - K, "rand_removed": L - Kr, "rand_only": B + Kr}
    scales = {}
    for name, ref in (("scaled_to_key_removed", v["key_removed"]), ("scaled_to_key_only", v["key_only"])):
        c = match_scale(L, entropy(ref, T, idx_train), T, idx_train)
        scales[name] = c
        v[name] = c * L
    if labels is not None:
        # label-only control: one-hot logits scaled so the mean soft-target entropy (T, train rows) equals the full
        # teacher's. Carries no teacher information beyond the label; isolates the effect of the KD loss form.
        base = F.one_hot(labels, L.shape[1]).double()
        c = match_scale(base, entropy(L, T, idx_train), T, idx_train)
        scales["onehot_matched_full"] = c
        v["onehot_matched_full"] = c * base
    return v, scales


def target_diagnostics(logits, full_logits, labels, idx, T=2.0):
    """Distribution diagnostics of one target variant on the rows idx."""
    lg, fl, y = logits[idx].double(), full_logits[idx].double(), labels[idx]
    p1, p2 = F.softmax(lg, -1), F.softmax(lg / T, -1)
    correct = lg.gather(1, y[:, None])[:, 0]
    other = lg.scatter(1, y[:, None], float("-inf")).max(1).values
    fp2 = F.softmax(fl / T, -1)
    return dict(acc=float((lg.argmax(1) == y).double().mean()), agree_with_full_argmax=float((lg.argmax(1) == fl.argmax(1)).double().mean()),
                p_correct_T1=float(p1.gather(1, y[:, None]).mean()), p_correct_T2=float(p2.gather(1, y[:, None]).mean()),
                nll_T1=float(F.cross_entropy(lg, y)), entropy_T1=entropy(lg, 1.0), entropy_T2=entropy(lg, T),
                margin_mean=float((correct - other).mean()), logit_row_std=float(lg.std(1).mean()), logit_abs_max=float(lg.abs().max()),
                kl_full_to_this_T2=float((fp2 * (fp2.clamp_min(1e-300).log() - p2.clamp_min(1e-300).log())).sum(-1).mean()))


def filter_flops(p, n_freqs, n_grid=None):
    """Analytic FLOPs of one projection (U L then U^T C) for n_freqs frequencies: 2 * (2 n_freqs) * p^2 * p MACs each way."""
    n = n_grid or p * p
    return 2 * (2 * 2 * n_freqs * n * p)


def soft_matched_variants(L, grid, key_freqs, labels, idx_train, T=2.0):
    """POST-HOC extra controls (added after seeing the pilot): label-only and key-only targets rescaled so their mean
    target entropy (T, training rows) equals that of the key-removed targets. Returns ({name: logits}, {name: scale})."""
    B, K, R = decompose(L, grid, key_freqs)
    ref = entropy(L - K, T, idx_train)
    onehot = F.one_hot(labels, L.shape[1]).double()
    out, scales = {}, {}
    for name, base in (("onehot_matched_key_removed", onehot), ("key_only_matched_key_removed", B + K)):
        c = match_scale(base, ref, T, idx_train)
        scales[name] = c
        out[name] = c * base
    return out, scales

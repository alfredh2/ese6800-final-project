"""Condition registry for the Phase 3A temperature / softness / gradient-scale study (Step 2).

Notation: student temperature T_s (the KD softmax temperature on the student), teacher temperature T_t, KD weight lambda.
Loss = (1-alpha) CE + alpha * lambda * T_s^2 * KL(softmax(t/T_t) || softmax(s/T_s)), alpha = 0.5.
Equivalences (verified in tests/test_kd_temperature.py):
  * scaling the teacher logits by c at student temperature T_s  <=>  teacher-only temperature T_t = T_s / c   (the Phase 3A pilot used c = 0.086-0.142 at T_s = 2, i.e. T_t = 14-23)
  * conventional KD at temperature T is T_s = T_t = T (different from teacher-only softening, because the student logits are also tempered)
  * softmax(c * onehot(y)) is a label-smoothing target (the pilot's 'onehot_matched_key_removed' control)
Families:  std (T_s = T_t = T), tonly (T_s = 2, T_t varied), pilot_equiv (T_t = 2/c from the pilot), gc (gradient-scale controls),
ls (label-smoothing target matched to the entropy of the soft teacher target).
"""
import math
import torch
import torch.nn.functional as F

ALPHA = 0.5
T_STUDENT = 2.0
STD_TEMPS = [1, 4, 8, 16, 32, 64]           # T = 2 is the existing pilot full_grid / standard-KD run
TONLY_TEMPS = [4, 8, 16, 32, 64]
PILOT_C = {"A": 0.10092578342237904, "B": 0.08608739815669368, "C": 0.142178670904607}   # pilot entropy-matching scales (results/phase3a/targets)
GC_REF_TT = 16.0                             # soft reference for the gradient-scale controls
GC_FIXED = {"gc_std2_x10": ("std", 10.0), "gc_tonly16_x0p1": ("tonly", 0.1), "gc_tonly16_x10": ("tonly", 10.0)}


def softmax_target(t, T_t):
    return F.softmax(t.double() / T_t, -1)


def target_stats(t, y, T_t):
    p = softmax_target(t, T_t)
    ent = float(-(p * p.clamp_min(1e-300).log()).sum(-1).mean())
    return dict(entropy=ent, p_correct=float(p.gather(1, y[:, None]).mean()), p_max=float(p.max(1).values.mean()))


def logit_grad_norm(t, T_s, T_t, lam=1.0, alpha=ALPHA):
    """Mean row L2 norm of d(KD term)/d(student logits) when the student is at its initialization (~uniform): alpha*lam*T_s*||u - p_t||."""
    p = softmax_target(t, T_t); u = torch.full_like(p, 1.0 / p.shape[1])
    return float((alpha * lam * T_s * (u - p).norm(dim=1)).mean())


def label_smoothing_logits(y, eps, K):
    """Logits whose softmax (at teacher temperature 1) is the label-smoothing distribution (1-eps) onehot + eps/K."""
    q = torch.full((len(y), K), eps / K, dtype=torch.float64, device=y.device)
    q[torch.arange(len(y)), y] += 1 - eps
    return q.log()


def match_label_smoothing(target_entropy, K, iters=100):
    """eps in (0, 1) such that the entropy of the label-smoothing distribution equals target_entropy (entropy increases with eps)."""
    lo, hi = 1e-12, 1.0 - 1e-12
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        q_l = 1 - mid + mid / K; q_o = mid / K
        h = -(q_l * math.log(q_l) + (K - 1) * q_o * math.log(q_o))
        lo, hi = (mid, hi) if h < target_entropy else (lo, mid)
    return 0.5 * (lo + hi)


def build_conditions(t_train, y_train, cfg_name):
    """All Step-2 conditions for one configuration from the teacher's training-row logits (no seed-specific tuning, no val/test rows).
    Returns {name: dict(family, kd_temperature, kd_teacher_temperature (0 = same), kd_weight, label_smoothing_eps?, stats)}."""
    K = t_train.shape[1]
    C = {}

    def add(name, family, T_s, T_t, lam=1.0, **extra):
        stats = target_stats(t_train, y_train, T_t) if "ls_eps" not in extra else None
        C[name] = dict(family=family, kd_temperature=T_s, kd_teacher_temperature=0.0 if T_t == T_s else T_t, kd_weight=lam, T_t_effective=T_t, **extra)
        if stats is not None:
            C[name].update(stats)
        C[name]["logit_grad_norm_init"] = logit_grad_norm(t_train, T_s, T_t, lam) if "ls_eps" not in extra else None
    for T in STD_TEMPS:
        add(f"std_T{T}", "std", float(T), float(T))
    add("std_T2", "std", 2.0, 2.0)                                   # the existing reference (pilot full_grid / standard KD); not rerun
    for T in TONLY_TEMPS:
        add(f"tonly_T{T}", "tonly", T_STUDENT, float(T))
    add("pilot_equiv", "pilot_equiv", T_STUDENT, T_STUDENT / PILOT_C[cfg_name])
    g_std2 = logit_grad_norm(t_train, 2.0, 2.0); g_soft = logit_grad_norm(t_train, T_STUDENT, GC_REF_TT)
    add("gc_std2_matchsoft", "gc", 2.0, 2.0, lam=g_soft / g_std2)       # hard-ish target, gradient scaled DOWN to the soft target's initial gradient
    add("gc_tonly16_matchstd", "gc", T_STUDENT, GC_REF_TT, lam=g_std2 / g_soft)   # soft target, gradient scaled UP to the standard target's
    add("gc_std2_x10", "gc", 2.0, 2.0, lam=10.0)
    add("gc_tonly16_x0p1", "gc", T_STUDENT, GC_REF_TT, lam=0.1)
    add("gc_tonly16_x10", "gc", T_STUDENT, GC_REF_TT, lam=10.0)
    ent16 = C["tonly_T16"]["entropy"]
    eps = match_label_smoothing(ent16, K)
    ls_t = label_smoothing_logits(y_train, eps, K)
    q = softmax_target(ls_t, 1.0)
    C["ls_matched_tonly16"] = dict(family="ls", kd_temperature=T_STUDENT, kd_teacher_temperature=1.0, kd_weight=1.0, T_t_effective=1.0, ls_eps=eps,
                                   entropy=float(-(q * q.clamp_min(1e-300).log()).sum(-1).mean()), p_correct=float(q.gather(1, y_train[:, None]).mean()),
                                   p_max=float(q.max(1).values.mean()), logit_grad_norm_init=logit_grad_norm(ls_t, T_STUDENT, 1.0))
    return C, ls_t

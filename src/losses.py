import torch
import torch.nn.functional as F


def ce_loss(logits, labels, float64=True, reduction="mean"):
    """Cross-entropy; float64 log-softmax as in the reference notebook (avoids fp32 precision
    noise once the training loss is ~1e-7 under weight decay)."""
    if float64:
        logits = logits.to(torch.float64)
    return F.cross_entropy(logits, labels, reduction=reduction)


def kd_loss(student_logits, teacher_logits, labels, alpha=0.5, temperature=2.0, float64=True,
            teacher_temperature=None, kd_weight=1.0):
    """L = (1 - alpha) * CE + alpha * kd_weight * T_s^2 * KL(softmax(t / T_t) || softmax(s / T_s)).
    T_s = `temperature` (student), T_t = `teacher_temperature` (defaults to T_s: conventional KD).
    Returns (total, ce, kl); kl is the un-weighted KL so components stay interpretable.
    Teacher logits are treated as constants (no gradient).
    Identities used by the Phase 3A temperature study: scaling the teacher logits by c at student temperature T_s
    equals teacher-only temperature T_t = T_s / c; the logit gradient of the KD term is alpha*kd_weight*T_s*(p_s - p_t)/N."""
    ce = ce_loss(student_logits, labels, float64)
    s, t = student_logits, teacher_logits.detach()
    if float64:
        s, t = s.to(torch.float64), t.to(torch.float64)
    t_temp = temperature if teacher_temperature is None else teacher_temperature
    # KL(teacher || student): target = teacher softmax, input = student log-softmax.
    kl = F.kl_div(F.log_softmax(s / temperature, -1), F.softmax(t / t_temp, -1), reduction="batchmean")
    return (1 - alpha) * ce + alpha * kd_weight * temperature ** 2 * kl, ce, kl

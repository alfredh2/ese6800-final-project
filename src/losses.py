import torch
import torch.nn.functional as F


def ce_loss(logits, labels, float64=True, reduction="mean"):
    """Cross-entropy; float64 log-softmax as in the reference notebook (avoids fp32 precision
    noise once the training loss is ~1e-7 under weight decay)."""
    if float64:
        logits = logits.to(torch.float64)
    return F.cross_entropy(logits, labels, reduction=reduction)


def kd_loss(student_logits, teacher_logits, labels, alpha=0.5, temperature=2.0, float64=True):
    """L = (1 - alpha) * CE + alpha * T^2 * KL(teacher_T || student_T).
    Returns (total, ce, kl); kl is the un-scaled KL so components stay interpretable.
    Teacher logits are treated as constants (no gradient)."""
    ce = ce_loss(student_logits, labels, float64)
    s, t = student_logits, teacher_logits.detach()
    if float64:
        s, t = s.to(torch.float64), t.to(torch.float64)
    # KL(teacher || student): target = teacher softmax, input = student log-softmax.
    kl = F.kl_div(F.log_softmax(s / temperature, -1), F.softmax(t / temperature, -1),
                  reduction="batchmean")
    return (1 - alpha) * ce + alpha * temperature ** 2 * kl, ce, kl

import torch
import torch.nn.functional as F


def ce_loss(logits, labels, float64=True, reduction="mean"):
    """Cross-entropy; float64 log-softmax as in the reference notebook (avoids fp32 precision
    noise once the training loss is ~1e-7 under weight decay)."""
    if float64:
        logits = logits.to(torch.float64)
    return F.cross_entropy(logits, labels, reduction=reduction)

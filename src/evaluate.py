import torch
from .losses import ce_loss


@torch.no_grad()
def evaluate(model, tokens, labels, chunk=8192):
    """Returns (mean CE loss, accuracy) over the given examples."""
    was_training = model.training
    model.eval()
    loss_sum, correct = 0.0, 0
    for i in range(0, len(tokens), chunk):
        logits = model(tokens[i:i + chunk])
        loss_sum += ce_loss(logits, labels[i:i + chunk], reduction="sum").item()
        correct += (logits.argmax(-1) == labels[i:i + chunk]).sum().item()
    model.train(was_training)
    return loss_sum / len(tokens), correct / len(tokens)

"""Non-static intervention for KD students: a penalty on the student's non-key logit power, switched on once the
student's own key-frequency dominance crosses a threshold (train.nonkey_* in src/config.py).

Dominance (the Phase 2 measure, docs/phase2/analysis_protocol.md, computed online): the student's own key set S_t is
the set of distinct per-neuron winning frequencies of its MLP activations on the full p x p input grid, and
d_t = share of the input-centered logit energy carried by the cos/sin(w(a+b)) components, w in S_t
(src/analysis/circuits.py: neuron_frequency_stats, select_key_frequencies, key_energy_fraction). Only model outputs
and activations are used, never labels. 'dominate' in the protocol is d >= 0.90.

Penalty (training rows only, like src/freq_loss.py): with S the student's training-row logits centered over classes
(softmax-invariant shifts) and B [m + 1, n] the key directions restricted to the training rows plus a constant row
(per-class offsets), the key part is the least-squares fit B^T (B B^T)^-1 B S (on the full grid this is exactly the
key projection plus the per-class mean) and

    L_nonkey(s) = mean over training rows and classes of (S - B^T (B B^T)^-1 B S)^2,

the mean squared non-key logit. It pushes the non-key components to zero without touching the key components."""
import torch

from .analysis.circuits import grid_forward, key_energy_fraction, neuron_frequency_stats, select_key_frequencies


def double_center(L):
    L = L - L.mean(0, keepdim=True)
    return L - L.mean(1, keepdim=True)


class NonKeyPenalty:
    def __init__(self, grid, freqs, rows):
        """grid: FourierGrid; freqs: key set; rows: training-row indices into the p^2 grid (row = a * p + b)."""
        self.freqs = sorted(int(f) for f in freqs)
        Phi = grid.rows(self.freqs)[:, rows.to(grid.device)].double()  # [m, n]
        # A per-class offset is fitted together with the key components: on a subset of rows the key directions are not
        # mean-zero, so centering first and fitting afterwards would leak key energy into the residual.
        self.B = torch.cat([Phi, torch.ones(1, Phi.shape[1], dtype=Phi.dtype, device=Phi.device)])  # [m + 1, n]
        self.Ginv = torch.linalg.inv(self.B @ self.B.T)

    def to(self, device):
        self.B, self.Ginv = self.B.to(device), self.Ginv.to(device)
        return self

    def residual(self, logits):
        S = logits.double()
        S = S - S.mean(1, keepdim=True)  # softmax-invariant per-row shifts
        return S - self.B.T @ (self.Ginv @ (self.B @ S))

    def __call__(self, logits):
        return self.residual(logits).pow(2).mean()

    def flops(self, n, p):
        """Analytic FLOPs per training step: Phi @ S and Phi^T @ C forward (2 * 2mnp) and the same backward."""
        return 8 * len(self.B) * n * p


def own_key_dominance(model, tokens_all, grid):
    """(own key set, dominance, logits) of the model on the full grid (tokens_all in row order a * p + b)."""
    L, acts = grid_forward(model, tokens_all, want_acts=True)
    best, _ = neuron_frequency_stats(acts, grid)
    S = select_key_frequencies(best)
    return S, key_energy_fraction(L, grid, S), L


def dominance_check_flops(model, p, n_key, forward_flops):
    """Analytic FLOPs of one dominance check: a forward over the p^2 grid, the 2D neuron Fourier transform
    (two contractions of the [p, p, d_mlp] activations with the [p, p] basis) and the key projection of the logits."""
    d_mlp = model.blocks[0].W_in.shape[1]
    return forward_flops(model, p * p) + 4 * p ** 3 * d_mlp + 8 * n_key * p ** 3

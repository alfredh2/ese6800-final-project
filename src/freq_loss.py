"""Teacher-frequency alignment loss (training-only auxiliary term for KD).

For a set S of frequencies w, let u_{w,cos}, u_{w,sin} be the unit vectors over the full p x p input grid of
cos(2 pi w (a+b)/p) and sin(2 pi w (a+b)/p) (the (a+b) logit components of Nanda et al.). Restricted to the
n training rows these give Phi in R^{m x n}, m = 2|S|; no other input is ever touched. With row-centered logits
(softmax-invariant, like KD), the student's / teacher's key coefficients are Phi @ s_c and Phi @ t_c, [m, p], and

    L_freq(s) = || Phi s_c - C_T ||_F^2 / E_norm ,   C_T = Phi t_c,   E_norm = ||C_T||_F^2 (key set's teacher energy)

i.e. the squared error of the student's key-frequency Fourier coefficients relative to the teacher's key energy
(0 = matched; 1 = student has no key component). The teacher part C_T is computed once from the cached
training-row logits. On the full grid Phi^T Phi is the orthogonal projector P_S onto the key components and
E_norm * L_freq = ||P_S (s_c - t_c)||^2: squared-error logit matching restricted to the key subspace, which is
ordinary logit matching with the non-key subspace left unweighted. The random control uses another
frequency set S' with the SAME normalizer E_norm, so the loss scale is comparable.
"""
from dataclasses import dataclass
import numpy as np
import torch

from .analysis.circuits import FourierGrid


@dataclass
class FreqAux:
    Phi: torch.Tensor       # [m, n] float64, key (or control) component directions on the training rows
    C_T: torch.Tensor       # [m, p] float64, teacher coefficients of the centered teacher logits
    norm: float             # E_norm
    freqs: list

    def to(self, device):
        return FreqAux(self.Phi.to(device), self.C_T.to(device), self.norm, self.freqs)


def center(logits):
    return logits - logits.mean(-1, keepdim=True)


def build_aux(grid: FourierGrid, freqs, tokens_train, teacher_logits_train, norm=None):
    """tokens_train [n, 3] (a, b, '='), teacher_logits_train [n, p]. norm: normalizer (default: this set's own energy)."""
    p = grid.p
    rows = tokens_train[:, 0].long() * p + tokens_train[:, 1].long()
    Phi = grid.rows(freqs)[:, rows.to(grid.rows(freqs).device)].double()
    C_T = Phi @ center(teacher_logits_train.double().to(Phi.device))
    return FreqAux(Phi, C_T, float(C_T.pow(2).sum()) if norm is None else float(norm), [int(f) for f in freqs])


def frequency_loss(student_logits, aux: FreqAux):
    """Normalized key-coefficient squared error (float64). Gradient flows to the student only."""
    s = center(student_logits.double())
    err = aux.Phi @ s - aux.C_T
    return err.pow(2).sum() / aux.norm


def frequency_flops_per_step(m, n, p):
    """Analytic FLOPs of one training step's auxiliary term: forward Phi @ s (2 m n p) and its backward Phi^T @ g (2 m n p)."""
    return 4 * m * n * p


def frequency_setup_flops(m, n, p):
    """One-off: C_T = Phi @ t_c."""
    return 2 * m * n * p


def random_nonkey_set(key_freqs, p, seed):
    """Equal-size random set of non-key frequencies (1..p//2), seeded: the random-frequency control."""
    non_key = [k for k in range(1, p // 2 + 1) if k not in set(key_freqs)]
    rng = np.random.default_rng(seed)
    return sorted(int(x) for x in rng.choice(non_key, len(key_freqs), replace=False))

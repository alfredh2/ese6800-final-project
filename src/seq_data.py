"""Synthetic token-sequence data for studying induction-head formation.

Tokens are integer ids with no semantics. The only learnable structure is
  (a) an optional fixed bigram (Markov) distribution, learnable from local statistics alone, and
  (b) exact repetition of a random base segment, predictable only by in-context token matching
      (induction: find the earlier occurrence of the current token, predict what followed it).

Each sequence is a random base segment of length `period` tiled to `seq_len`. **The period is drawn per
sequence** from [period_min, period_max], so the repeat offset varies and a model cannot exploit a fixed
positional offset (attending to i - period from positional embeddings alone, which would score perfectly
without any induction head). Setting period_min == period_max restores that fixed-offset variant and
should only be used deliberately, as a positional-shortcut control.

Scoring positions, indexed by prediction index i (predicting tokens[:, i] from tokens[:, :i], so i = 1..L-1
and index i-1 of the returned masks):
    induction positions : i >= period + 1  -- the current token tokens[i-1] has an earlier occurrence at
                          i-1-period and the token that followed it is exactly tokens[i].
    baseline positions  : 1 <= i <= period - 1  -- same token distribution, but no earlier occurrence to
                          copy from.
The in-context-learning score (`icl_score`) is mean baseline loss minus mean induction loss, so it isolates
the induction contribution on top of whatever the bigram statistics already provide.

Sampling always runs on CPU from an explicit torch.Generator and is then moved to `device`, so a run is
bit-identical whether it trains on CPU or GPU.
"""
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class SeqDataConfig:
    vocab: int = 64
    seq_len: int = 128
    period_min: int = 16
    period_max: int = 48
    markov_alpha: float = 0.0  # 0 -> i.i.d. uniform tokens; > 0 -> Dirichlet concentration of the fixed bigram matrix
    matrix_seed: int = 0       # the bigram matrix is a fixed property of the data distribution, not resampled per batch

    def __post_init__(self):
        assert self.vocab >= 2 and self.seq_len >= 4, (self.vocab, self.seq_len)
        assert 2 <= self.period_min <= self.period_max, (self.period_min, self.period_max)
        # need at least one induction position (i = period + 1 <= seq_len - 1) and one baseline position
        assert self.period_max <= self.seq_len - 2, (self.period_max, self.seq_len)


def transition_matrix(cfg):
    """Fixed row-Dirichlet bigram matrix [vocab, vocab], or None when markov_alpha == 0 (i.i.d. uniform tokens).
    Small alpha -> peaked rows (bigrams highly predictable); large alpha -> near-uniform rows."""
    if cfg.markov_alpha <= 0:
        return None
    rng = np.random.default_rng(cfg.matrix_seed)
    return torch.from_numpy(rng.dirichlet(np.full(cfg.vocab, cfg.markov_alpha), size=cfg.vocab)).double()


def sample_tokens(cfg, batch_size, generator, device="cpu", T=None):
    """Returns (tokens [B, seq_len] long, period [B] long), deterministic given the generator state.

    `T` is the cached `transition_matrix(cfg)` (rebuilt when omitted). The base segment is sampled at the
    maximum length and tiled modulo each sequence's own period, so one vectorized draw serves every period.
    Note: with markov_alpha > 0 the bigram at each wrap boundary (position period-1 -> 0) is not drawn from T,
    a small distributional artifact that is identical across every repeat within a sequence.
    """
    T = transition_matrix(cfg) if T is None else T
    period = torch.randint(cfg.period_min, cfg.period_max + 1, (batch_size,), generator=generator)
    if T is None:
        base = torch.randint(0, cfg.vocab, (batch_size, cfg.period_max), generator=generator)
    else:
        base = torch.empty(batch_size, cfg.period_max, dtype=torch.long)
        base[:, 0] = torch.randint(0, cfg.vocab, (batch_size,), generator=generator)
        for t in range(1, cfg.period_max):
            base[:, t] = torch.multinomial(T[base[:, t - 1]], 1, generator=generator)[:, 0]
    idx = torch.arange(cfg.seq_len)[None, :] % period[:, None]
    return base.gather(1, idx).to(device), period.to(device)


def position_masks(period, seq_len):
    """Boolean masks over prediction indices i = 1..seq_len-1, aligned with `lm_losses` output [B, seq_len-1].
    Returns (induction, baseline); the two are disjoint (i == period is neither: the current token has no
    earlier occurrence yet)."""
    i = torch.arange(1, seq_len, device=period.device)[None, :]
    p = period[:, None]
    return i >= p + 1, i <= p - 1


def lm_losses(logits, tokens):
    """Per-position next-token cross-entropy [B, seq_len-1] in float64 (as elsewhere in this repo).
    logits [B, L, vocab]; position j of the result predicts tokens[:, j+1] from tokens[:, :j+1]."""
    lg = logits[:, :-1].double()
    tgt = tokens[:, 1:]
    return F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="none").view(tgt.shape)


def _masked_mean(x, mask):
    n = int(mask.sum())
    return (x * mask).sum() / n if n else torch.tensor(float("nan"), dtype=x.dtype, device=x.device)


def icl_score(losses, induction, baseline):
    """Mean baseline-position loss minus mean induction-position loss; higher = induction is working.
    0 when the model treats repeated positions no better than first-occurrence ones; nan if a mask is empty."""
    return float(_masked_mean(losses, baseline) - _masked_mean(losses, induction))


def uniform_loss(cfg):
    """Loss of a uniform next-token predictor, the chance reference for i.i.d. uniform tokens."""
    return float(np.log(cfg.vocab))

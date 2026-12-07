"""Induction probes and per-position losses for the induction-head experiments.

Training batches are windows of a tokenized corpus (src/text_data.py). The induction progress measures are computed
on probe sequences: a random base segment of `period` mid-frequency corpus tokens (`probe_tokens`), tiled to
`probe_len` tokens. The period is drawn per sequence from [period_min, period_max], so the repeat offset varies and a
model cannot exploit a fixed positional offset. Each probe is paired with a shuffled control (the same base, every
later segment a fresh permutation of it), so that only induction -- using what followed the current token earlier --
separates the two.

Induction scoring positions, indexed by prediction index i (predicting tokens[:, i] from tokens[:, :i]; index i-1
of the masks):
    induction positions : i >= period + 1  -- the current token has an earlier occurrence one period back and the
                          token that followed it is exactly the target.
    baseline positions  : 1 <= i <= period - 1  -- same token distribution, no earlier occurrence to copy from.

Sampling always runs on CPU from an explicit torch.Generator and is then moved to `device`, so a run is
bit-identical whether it trains on CPU or GPU.
"""
from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class SeqDataConfig:
    text_dir: str = ""          # tokenized corpus (src/text_data.py)
    vocab: int = 32768          # must equal the corpus' vocabulary
    seq_len: int = 512          # training window length
    probe_len: int = 0          # induction-probe sequence length (0 = seq_len)
    period_min: int = 16
    period_max: int = 48
    distinct: bool = True       # probe base segments drawn without replacement (exact shuffled-control null)
    text_early_min: int = 10    # text ICL score: early = story positions [early_min, early_max),
    text_early_max: int = 30    # late = story positions [late_min, late_max) (Olsson et al.'s 50th vs 500th token,
    text_late_min: int = 150    # scaled to short stories)
    text_late_max: int = 400

    @property
    def probe_seq_len(self):
        return self.probe_len or self.seq_len

    def __post_init__(self):
        assert self.vocab >= 2 and self.seq_len >= 4, (self.vocab, self.seq_len)
        assert 2 <= self.period_min <= self.period_max <= self.probe_seq_len - 2, (self.period_min, self.period_max)
        assert 0 <= self.probe_len <= self.seq_len, (self.probe_len, self.seq_len)
        assert self.text_early_min < self.text_early_max and self.text_late_min < self.text_late_max


def sample_tokens(cfg, batch_size, generator, device="cpu"):
    """Induction probes: (tokens [B, probe_seq_len] long, period [B] long), deterministic given the generator. The base
    segment is sampled at the maximum length and tiled modulo each sequence's own period."""
    from .text_data import load_text
    period = torch.randint(cfg.period_min, cfg.period_max + 1, (batch_size,), generator=generator)
    pool = load_text(cfg.text_dir)["pool"]
    assert cfg.period_max <= len(pool), (cfg.period_max, len(pool))
    if cfg.distinct:
        base = pool[torch.rand(batch_size, len(pool), generator=generator).argsort(-1)[:, : cfg.period_max]]
    else:
        base = pool[torch.randint(0, len(pool), (batch_size, cfg.period_max), generator=generator)]
    idx = torch.arange(cfg.probe_seq_len)[None, :] % period[:, None]
    return base.gather(1, idx).to(device), period.to(device)


def sample_train_batch(cfg, batch_size, generator, device="cpu"):
    """Training batch: random corpus windows of seq_len tokens."""
    from .text_data import load_text, sample_text_windows
    return sample_text_windows(load_text(cfg.text_dir)["train"], batch_size, cfg.seq_len, generator).to(device)


def shuffled_control(tokens, period, generator, offset=0):
    """Paired control for `tokens` (content from `offset` on, tiled at `period`): the same base segment, but every
    later segment is a fresh random permutation of it; tokens before `offset` (a marker) are kept.
    With distinct base tokens, at every position the target has occurred exactly as often as in the aligned sequence
    and the context has the same token-count profile (r tokens seen c+1 times, the rest c times), so any predictor
    that uses only token counts in context assigns the target the same probability in both: its contribution to the
    paired gap is exactly zero. Only the order differs -- what followed the current token earlier -- which is what
    induction uses. Copiers that weight occurrences by position (e.g. recency) are not exactly controlled.
    Not valid with a bigram matrix: the aligned copy keeps global bigram statistics and the control does not."""
    head, body = tokens[:, :offset], tokens[:, offset:]
    B, L = body.shape
    per = period.cpu()
    pmax, n_seg = int(per.max()), -(-L // int(per.min()))
    keys = torch.rand(B, n_seg, pmax, generator=generator)
    keys = keys.masked_fill(torch.arange(pmax)[None, None, :] >= per[:, None, None], float("inf"))
    perm = keys.argsort(-1)                                    # first `period` entries: a permutation of 0..period-1
    perm[:, 0] = torch.arange(pmax)                            # segment 0 is the base itself
    j = torch.arange(L)[None, :]
    lin = (j // per[:, None]) * pmax + j % per[:, None]
    idx = perm.reshape(B, -1).gather(1, lin)                   # index into the base for every position
    ctrl = body.cpu()[:, :pmax].gather(1, idx).to(tokens.device)
    return torch.cat([head, ctrl], 1)


def paired_batch(cfg, batch_size, generator, device="cpu"):
    """Induction evaluation batch: dict(tokens [2n, L] = aligned sequences then their shuffled controls, period [2n],
    n, offset). Use cfg.distinct = True for the exact count-based null (see shuffled_control)."""
    aligned, period = sample_tokens(cfg, batch_size, generator)
    control = shuffled_control(aligned, period, generator)
    return dict(tokens=torch.cat([aligned, control]).to(device), period=torch.cat([period, period]).to(device),
                n=batch_size, offset=0)


def position_masks(period, seq_len, offset=0):
    """Boolean masks over prediction indices i = 1..seq_len-1, aligned with `lm_losses` output [B, seq_len-1].
    Returns (induction, baseline) for content starting at `offset`; the two are disjoint (content index c == period
    is neither: the current token has no earlier occurrence yet; c == 0 is never scored)."""
    i = torch.arange(1, seq_len, device=period.device)[None, :]
    p = period[:, None]
    return i >= p + 1 + offset, (i >= 1 + offset) & (i <= p - 1 + offset)


def target_seen_mask(tokens):
    """[B, seq_len-1], aligned with `lm_losses`: index j is True iff the target tokens[:, j+1] already occurs in
    the context tokens[:, :j+1]. Works on any token data. Restricting the baseline to such positions controls for
    in-context *unigram copying* (predicting any token seen so far), which lowers loss on repeated positions
    without an induction head and can be implemented by a single attention layer."""
    tgt = tokens[:, 1:]
    L = tokens.shape[1]
    eq = tokens[:, None, :] == tgt[:, :, None]                                          # [B, j, m]
    causal = torch.ones(L - 1, L, dtype=torch.bool, device=tokens.device).tril()        # m <= j
    return (eq & causal[None]).any(-1)


def lm_losses(logits, tokens, max_elems=2 ** 26):
    """Per-position next-token cross-entropy [B, seq_len-1] in float64 (as elsewhere in this repo).
    logits [B, L, vocab]; position j of the result predicts tokens[:, j+1] from tokens[:, :j+1]. Rows are processed
    in chunks of at most `max_elems` logits, so the float64 copy stays small with a large vocabulary."""
    B, L, V = logits.shape
    rows = max(1, max_elems // max(1, (L - 1) * V))
    out = []
    for i in range(0, B, rows):
        lg = logits[i:i + rows, :-1].double()
        tgt = tokens[i:i + rows, 1:]
        out.append(F.cross_entropy(lg.reshape(-1, V), tgt.reshape(-1), reduction="none").view(tgt.shape))
    return torch.cat(out)


def _masked_mean(x, mask):
    n = int(mask.sum())
    return (x * mask).sum() / n if n else torch.tensor(float("nan"), dtype=x.dtype, device=x.device)


def icl_score(losses, induction, baseline):
    """Mean baseline-position loss minus mean induction-position loss; higher = induction is working.
    0 when the model treats repeated positions no better than first-occurrence ones; nan if a mask is empty."""
    return float(_masked_mean(losses, baseline) - _masked_mean(losses, induction))


def paired_gap(losses, period, n, offset=0):
    """Mean over matched repeated positions of (control loss - aligned loss), for losses [2n, L-1] from a paired_batch
    (aligned rows first). Positive = the model exploits the order of the earlier occurrence (induction)."""
    ind, _ = position_masks(period[:n], losses.shape[1] + 1, offset)
    d = losses[n:] - losses[:n]
    return float((d * ind).sum() / ind.sum()) if ind.any() else float("nan")

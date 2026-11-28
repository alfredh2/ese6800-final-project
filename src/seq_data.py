"""Synthetic token-sequence data for studying induction-head formation, optionally mixed with a lookup family.

Tokens are integer ids with no semantics.

**Induction family.** A random base segment of length `period`, tiled. The only learnable structure is
  (a) an optional fixed bigram (Markov) distribution, learnable from local statistics alone, and
  (b) exact repetition of the base, predictable only by in-context token matching (induction: find the earlier
      occurrence of the current token, predict what followed it).
**The period is drawn per sequence** from [period_min, period_max], so the repeat offset varies and a model cannot
exploit a fixed positional offset (attending to i - period from positional embeddings alone would score perfectly
without any induction head). Setting period_min == period_max restores that fixed-offset variant and should only be
used deliberately, as a positional-shortcut control.

**Lookup family** (`lookup_frac` > 0; a second capability that needs a different head). Two modes.
`lookup_mode = "dense"` (use this one): every token from content index `lag` on is pi(token `lag` back) with probability
`lookup_prob`, otherwise uniform. The positions where the rule holds are random, so a solution must look `lag - 1`
back from *every* query: for lag 2 a general previous-token head. `lookup_mode = "block"` (original): blocks of `lookup_block`
tokens, each `a, r_1, ..., r_{lag-1}, pi(a), r, ...`: a fresh uniform `a`, random fillers, and at offset `lag` the
image of `a` under a fixed global derangement `pi` of the vocabulary (a fact stored in the weights, not in context).
Flaw found in the pilots: the slot is at the same position in every block, so the task is solved by a *phase-locked*
head (attend back only at slot positions, from position embeddings alone), which gives induction nothing.
Predicting pi(a) needs a head that attends `lag - 1` positions back from the query: lag 2 is a *previous-token head*,
the component induction also needs (a scaffold); larger lags need a head induction does not use (a competitor). A
fresh `a` per block prevents chains through pi's cycles, so in-context repeats are only accidental and induction on
them predicts a random filler, never pi(a). `lookup_kind = "noise"` replaces pi(a) by a random token: the same
sequences with nothing to learn, the dilution control. The block length is fixed, so every lag gets the same
number of targets per sequence.
**Natural-language mode** (`text_dir`): training batches are windows of a tokenized corpus (src/text_data.py) and
the induction family above is only used for evaluation probes, built from the corpus' mid-frequency `probe_tokens`
with length `probe_len`.

In a mixture every sequence starts with a family marker (token `vocab` for induction, `vocab + 1` for lookup), so
the model's vocabulary is `model_vocab = vocab + 2` and content starts at position `offset = 1`.

Induction scoring positions, indexed by prediction index i (predicting tokens[:, i] from tokens[:, :i]; index i-1
of the masks), with content index c = i - offset:
    induction positions : c >= period + 1  -- the current token has an earlier occurrence one period back and the
                          token that followed it is exactly the target.
    baseline positions  : 1 <= c <= period - 1  -- same token distribution, no earlier occurrence to copy from.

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
    distinct: bool = False     # base segment drawn without replacement (required for the exact shuffled-control null)
    lookup_frac: float = 0.0   # share of lookup-family sequences (0 = induction only, no markers)
    lookup_lag: int = 2        # pi(a) sits `lag` positions after a
    lookup_block: int = 6
    lookup_kind: str = "perm"  # "perm" (learnable) or "noise" (target is a random token: dilution control)
    perm_seed: int = 0
    lookup_mode: str = "block"  # "block": pi(a) at a fixed slot of every block; "dense": any position (see docstring)
    lookup_prob: float = 0.5    # dense mode: probability that a token is pi(token `lag` back)
    text_dir: str = ""          # natural-language mode: train on windows of this tokenized corpus (src/text_data.py);
                                # the induction probes are then drawn from its `probe_tokens` pool
    probe_len: int = 0          # induction-probe sequence length (0 = seq_len); shorter probes keep evaluation cheap
                                # with a large vocabulary
    text_early_min: int = 10    # text ICL score: early = story positions [early_min, early_max),
    text_early_max: int = 30    # late = story positions [late_min, late_max) (Olsson et al.'s 50th vs 500th token,
    text_late_min: int = 150    # scaled to short stories)
    text_late_max: int = 400

    @property
    def mixture(self):
        return self.lookup_frac > 0

    @property
    def text(self):
        return bool(self.text_dir)

    @property
    def probe_seq_len(self):
        """Length of induction sequences (the probes in text mode; also the training sequences otherwise)."""
        return self.probe_len or self.seq_len

    @property
    def offset(self):
        return 1 if self.mixture else 0

    @property
    def model_vocab(self):
        return self.vocab + (2 if self.mixture else 0)

    @property
    def content_len(self):
        return self.probe_seq_len - self.offset

    def __post_init__(self):
        assert self.vocab >= 2 and self.seq_len >= 4, (self.vocab, self.seq_len)
        assert 2 <= self.period_min <= self.period_max, (self.period_min, self.period_max)
        # need at least one induction position (c = period + 1 <= content_len - 1) and one baseline position
        assert self.period_max <= self.content_len - 2, (self.period_max, self.content_len)
        if self.distinct:
            assert self.period_max <= self.vocab, "distinct base tokens need period_max <= vocab"
            assert self.markov_alpha <= 0, "distinct bases are permutations: no bigram matrix"
        assert 0 <= self.lookup_frac <= 1, self.lookup_frac
        assert 0 <= self.probe_len <= self.seq_len, (self.probe_len, self.seq_len)
        if self.text:
            assert not self.mixture and self.markov_alpha <= 0, "text mode trains on the corpus only"
            assert self.text_early_min < self.text_early_max and self.text_late_min < self.text_late_max
        if self.mixture:
            assert self.lookup_kind in ("perm", "noise"), self.lookup_kind
            assert self.lookup_mode in ("block", "dense"), self.lookup_mode
            if self.lookup_mode == "block":
                assert 2 <= self.lookup_lag < self.lookup_block <= self.content_len, (self.lookup_lag, self.lookup_block)
            else:
                assert 2 <= self.lookup_lag < self.content_len and 0 < self.lookup_prob <= 1, (self.lookup_lag, self.lookup_prob)


def markers(cfg):
    """(induction marker, lookup marker) token ids in a mixture."""
    return cfg.vocab, cfg.vocab + 1


def transition_matrix(cfg):
    """Fixed row-Dirichlet bigram matrix [vocab, vocab], or None when markov_alpha == 0 (i.i.d. uniform tokens).
    Small alpha -> peaked rows (bigrams highly predictable); large alpha -> near-uniform rows."""
    if cfg.markov_alpha <= 0:
        return None
    rng = np.random.default_rng(cfg.matrix_seed)
    return torch.from_numpy(rng.dirichlet(np.full(cfg.vocab, cfg.markov_alpha), size=cfg.vocab)).double()


def lookup_permutation(cfg):
    """The fixed global derangement pi [vocab] (no fixed points, so copying `a` never predicts pi(a))."""
    rng = np.random.default_rng(cfg.perm_seed)
    while True:
        p = rng.permutation(cfg.vocab)
        if not (p == np.arange(cfg.vocab)).any():
            return torch.from_numpy(p).long()


def _with_marker(cfg, content, marker):
    if not cfg.offset:
        return content
    return torch.cat([torch.full((content.shape[0], 1), marker, dtype=torch.long), content], 1)


def sample_tokens(cfg, batch_size, generator, device="cpu", T=None):
    """Induction-family sequences: (tokens [B, seq_len] long, period [B] long), deterministic given the generator.

    `T` is the cached `transition_matrix(cfg)` (rebuilt when omitted). The base segment is sampled at the
    maximum length and tiled modulo each sequence's own period, so one vectorized draw serves every period.
    Note: with markov_alpha > 0 the bigram at each wrap boundary (position period-1 -> 0) is not drawn from T,
    a small distributional artifact that is identical across every repeat within a sequence.
    """
    T = transition_matrix(cfg) if T is None else T
    period = torch.randint(cfg.period_min, cfg.period_max + 1, (batch_size,), generator=generator)
    pool = probe_pool_of(cfg)
    if pool is not None:                                  # text mode: probes drawn from the corpus' probe pool
        assert cfg.period_max <= len(pool), (cfg.period_max, len(pool))
        if cfg.distinct:
            base = pool[torch.rand(batch_size, len(pool), generator=generator).argsort(-1)[:, : cfg.period_max]]
        else:
            base = pool[torch.randint(0, len(pool), (batch_size, cfg.period_max), generator=generator)]
    elif cfg.distinct:
        base = torch.rand(batch_size, cfg.vocab, generator=generator).argsort(-1)[:, : cfg.period_max]
    elif T is None:
        base = torch.randint(0, cfg.vocab, (batch_size, cfg.period_max), generator=generator)
    else:
        base = torch.empty(batch_size, cfg.period_max, dtype=torch.long)
        base[:, 0] = torch.randint(0, cfg.vocab, (batch_size,), generator=generator)
        for t in range(1, cfg.period_max):
            base[:, t] = torch.multinomial(T[base[:, t - 1]], 1, generator=generator)[:, 0]
    idx = torch.arange(cfg.content_len)[None, :] % period[:, None]
    tokens = _with_marker(cfg, base.gather(1, idx), markers(cfg)[0])
    return tokens.to(device), period.to(device)


def sample_lookup(cfg, batch_size, generator, device="cpu"):
    """Lookup-family sequences [B, seq_len] (see the module docstring). Every kind and lag draws the same random
    numbers, so runs that differ only in those settings see identical induction sequences and family assignments."""
    c = torch.arange(cfg.content_len)
    content = torch.randint(0, cfg.vocab, (batch_size, cfg.content_len), generator=generator)
    if cfg.lookup_mode == "dense":
        apply = torch.rand(batch_size, cfg.content_len, generator=generator) < cfg.lookup_prob
        if cfg.lookup_kind == "perm":
            pi = lookup_permutation(cfg)
            for j in range(cfg.lookup_lag, cfg.content_len):      # sequential: a replaced token can feed a later one
                content[:, j] = torch.where(apply[:, j], pi[content[:, j - cfg.lookup_lag]], content[:, j])
    else:
        tgt = c % cfg.lookup_block == cfg.lookup_lag
        if cfg.lookup_kind == "perm":
            content[:, tgt] = lookup_permutation(cfg)[content[:, c[tgt] - cfg.lookup_lag]]
    return _with_marker(cfg, content, markers(cfg)[1]).to(device)


def lookup_optimal_loss(cfg):
    """Expected loss at lookup target positions of a predictor that knows pi exactly (as if kind were "perm"):
    0 in block mode; in dense mode the entropy of 'pi(token lag back) with probability p + (1-p)/V, else uniform'."""
    if cfg.lookup_mode == "block":
        return 0.0
    V, p = cfg.vocab, cfg.lookup_prob
    q, r = p + (1 - p) / V, (1 - p) / V
    return float(-(q * np.log(q) + ((V - 1) * r * np.log(r) if r > 0 else 0.0)))


def probe_pool_of(cfg):
    """LongTensor of probe token ids in text mode, else None."""
    if not cfg.text:
        return None
    from .text_data import load_text
    return load_text(cfg.text_dir)["pool"]


def sample_train_batch(cfg, batch_size, generator, device="cpu", T=None):
    """Training sequences: corpus windows in text mode; otherwise induction sequences, or each row drawn from the
    lookup family with probability lookup_frac."""
    if cfg.text:
        from .text_data import load_text, sample_text_windows
        return sample_text_windows(load_text(cfg.text_dir)["train"], batch_size, cfg.seq_len, generator).to(device)
    ind, _ = sample_tokens(cfg, batch_size, generator, T=T)
    if not cfg.mixture:
        return ind.to(device)
    look = sample_lookup(cfg, batch_size, generator)
    fam = torch.rand(batch_size, generator=generator) < cfg.lookup_frac
    return torch.where(fam[:, None], look, ind).to(device)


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
    control = shuffled_control(aligned, period, generator, cfg.offset)
    return dict(tokens=torch.cat([aligned, control]).to(device), period=torch.cat([period, period]).to(device),
                n=batch_size, offset=cfg.offset)


def lookup_batch(cfg, batch_size, generator, device="cpu"):
    """Lookup evaluation batch: dict(tokens [n, L], n, lag, block, offset, kind, vocab, mode, perm, optimal_loss (expected),
    prob)."""
    return dict(tokens=sample_lookup(cfg, batch_size, generator, device), n=batch_size, lag=cfg.lookup_lag,
                block=cfg.lookup_block, offset=cfg.offset, kind=cfg.lookup_kind, vocab=cfg.vocab, mode=cfg.lookup_mode,
                perm=lookup_permutation(cfg).to(device), optimal_loss=lookup_optimal_loss(cfg),
                prob=cfg.lookup_prob)


def position_masks(period, seq_len, offset=0):
    """Boolean masks over prediction indices i = 1..seq_len-1, aligned with `lm_losses` output [B, seq_len-1].
    Returns (induction, baseline) for content starting at `offset`; the two are disjoint (content index c == period
    is neither: the current token has no earlier occurrence yet; c == 0 is never scored)."""
    i = torch.arange(1, seq_len, device=period.device)[None, :]
    p = period[:, None]
    return i >= p + 1 + offset, (i >= 1 + offset) & (i <= p - 1 + offset)


def lookup_target_mask(seq_len, lag, block, offset=0, device="cpu", mode="block"):
    """[seq_len-1] mask over prediction indices (aligned with lm_losses): True where the target may be pi(token lag
    back) -- the fixed slots in block mode, every content position from `lag` on in dense mode."""
    i = torch.arange(1, seq_len, device=device)
    c = i - offset
    return (c >= lag) & ((c % block == lag) if mode == "block" else torch.ones_like(c, dtype=torch.bool))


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


def uniform_loss(cfg):
    """Loss of a uniform next-token predictor over the content vocabulary (the chance reference)."""
    return float(np.log(cfg.vocab))

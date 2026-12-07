"""Tokenized natural-language data for the sequence experiments (e.g. TinyStories with the GPT-2 tokenizer).

A text directory (made by induction_heads/prep_data.py) holds
  train.npy, val.npy   flat uint16 token streams: stories concatenated, each followed by the end-of-text token
  counts.npy           training-token count per token id
  meta.json            tokenizer, vocab, eot id, sizes, and `probe_tokens`: the token pool that induction probes are
                       drawn from (mid-frequency tokens; Olsson et al. 2022 exclude the most and least common ones)
A compact-vocabulary directory (prep_data.py's mix_32k) remaps such a corpus onto its most frequent tokens plus UNK
(cheaper unembedding); its meta.json also records `unk` and `kept` (new id -> original tokenizer id).
Training batches are random windows of seq_len tokens from train.npy (windows cross story boundaries, as in ordinary
LM training). The text evaluation batch is a fixed set of windows from val.npy that each start at a story start, so
every token's position within its story is known (for the Olsson-style ICL score on text).
"""
import json
import os
import numpy as np
import torch

_CACHE = {}


def encode_stories(texts, encode_batch, eot):
    """Concatenate tokenized stories, each followed by `eot`. encode_batch: list[str] -> list[list[int]]."""
    out = []
    for ids in encode_batch(list(texts)):
        out.extend(ids)
        out.append(eot)
    arr = np.asarray(out, dtype=np.int64)
    assert arr.size == 0 or arr.max() < 2 ** 16, "token ids must fit in uint16"
    return arr.astype(np.uint16)


def probe_pool(counts, top_exclude=100, min_count=100, exclude=(), max_rank=0):
    """Token ids for induction probes: tokens seen at least `min_count` times, minus the `top_exclude` most frequent
    ones and any id in `exclude` (e.g. the end-of-text token); with max_rank > 0 only tokens among the `max_rank` most
    frequent (rare tokens have under-trained embeddings, which understates a real induction circuit). Sorted ascending."""
    counts = np.asarray(counts)
    order = np.argsort(-counts, kind="stable")
    drop = set(order[:top_exclude].tolist()) | {int(e) for e in exclude}
    keep = set(order[:max_rank].tolist()) if max_rank > 0 else None
    return [int(t) for t in np.nonzero(counts >= min_count)[0]
            if int(t) not in drop and (keep is None or int(t) in keep)]


def compact_vocab(counts, vocab, eot):
    """Map a tokenized corpus onto a smaller vocabulary: the vocab - 2 most frequent tokens (other than `eot`) get
    ids 0.. in frequency order, every other token becomes UNK = vocab - 2, and `eot` becomes vocab - 1.
    Returns (table, kept): table[old_id] = new id (uint16, covers every old id), kept[new_id] = old id."""
    counts = np.asarray(counts).copy()
    assert vocab >= 3 and vocab <= 2 ** 16
    counts[eot] = -1
    kept = np.argsort(-counts, kind="stable")[:vocab - 2]
    table = np.full(len(counts), vocab - 2, dtype=np.uint16)
    table[kept] = np.arange(len(kept), dtype=np.uint16)
    table[eot] = vocab - 1
    return table, kept


def story_starts(arr, eot):
    """Positions where a story starts: 0 and every position right after an end-of-text token (within the array)."""
    s = np.concatenate([[0], np.nonzero(np.asarray(arr) == eot)[0] + 1])
    return s[s < len(arr)]


def doc_positions(tokens, eot):
    """Position of every token within its story, counted from the most recent story start in the window (the first
    token of a window counts as a story start, so windows should begin at one). tokens [B, L] -> [B, L] long."""
    B, L = tokens.shape
    j = torch.arange(L, device=tokens.device).expand(B, L)
    start = torch.zeros(B, L, dtype=torch.bool, device=tokens.device)
    start[:, 0] = True
    start[:, 1:] = tokens[:, :-1] == eot
    last = torch.cummax(torch.where(start, j, torch.zeros_like(j)), dim=1).values
    return j - last


def load_text(text_dir):
    """Memory-mapped token streams, metadata and probe pool of a text directory (cached per process)."""
    if text_dir not in _CACHE:
        meta = json.load(open(os.path.join(text_dir, "meta.json")))
        _CACHE[text_dir] = dict(train=np.load(os.path.join(text_dir, "train.npy"), mmap_mode="r"),
                                val=np.load(os.path.join(text_dir, "val.npy"), mmap_mode="r"), meta=meta,
                                pool=torch.tensor(meta["probe_tokens"], dtype=torch.long))
    return _CACHE[text_dir]


def windows(arr, offsets, length):
    """Stack arr[o : o + length] for every offset -> LongTensor [len(offsets), length]."""
    return torch.from_numpy(np.stack([np.asarray(arr[o:o + length]) for o in offsets]).astype(np.int64))


def sample_text_windows(arr, batch_size, length, generator):
    """Random training windows (uniform offsets, drawn from `generator`, so a run's data stream is reproducible)."""
    offsets = torch.randint(0, len(arr) - length + 1, (batch_size,), generator=generator).tolist()
    return windows(arr, offsets, length)


def text_eval_batch(cfg, n, generator, device="cpu"):
    """Fixed evaluation windows from the validation stream, each starting at a story start.
    dict(tokens [n, L], docpos [n, L], eot)."""
    d = load_text(cfg.text_dir)
    val, eot, L = d["val"], d["meta"]["eot"], cfg.seq_len
    starts = story_starts(val, eot)
    starts = starts[starts <= len(val) - L]
    assert len(starts) >= n, f"only {len(starts)} usable story starts in the validation stream"
    pick = np.sort(starts[torch.randperm(len(starts), generator=generator)[:n].numpy()])
    tok = windows(val, pick.tolist(), L)
    return dict(tokens=tok.to(device), docpos=doc_positions(tok, eot).to(device), eot=eot)


def remap_tokens(arr, meta, src_eot):
    """Map original-tokenizer ids onto a compact vocabulary described by its meta.json (`kept`, `unk`, `eot`), e.g. an
    extra validation stream that was not part of the compaction."""
    kept = np.asarray(meta["kept"])
    table = np.full(int(max(int(np.max(arr)), int(kept.max()), int(src_eot))) + 1, meta["unk"], dtype=np.uint16)
    table[kept] = np.arange(len(kept), dtype=np.uint16)
    table[src_eot] = meta["eot"]
    return table[np.asarray(arr)]


def text_repeat_batch(cfg, n, generator, device="cpu", seg_len=0):
    """In-distribution induction probe (repeated real text, as in Olsson et al. 2022). n real validation segments B of
    seg_len tokens (default probe_len // 2; no end-of-text inside), each shown after an end-of-text token and
    (a) a different real segment A  -> [eot, A, B]   "fresh": B not seen before
    (b) a token-shuffled copy of B  -> [eot, pi(B), B]   same tokens seen before, order destroyed
    (c) B itself                    -> [eot, B, B]   exact repeat
    The second-half targets are identical in all three, so loss differences isolate context effects:
    fresh - shuffled = unigram copying (a count-based copier gains exactly this), shuffled - repeat = induction (order).
    dict(tokens [3n, 2 seg_len + 1] (fresh rows, then shuffled, then repeat), n, seg_len)."""
    d = load_text(cfg.text_dir)
    P = seg_len or cfg.probe_len // 2
    assert 2 * P + 1 <= cfg.seq_len, (P, cfg.seq_len)
    return repeat_segments(d["val"], d["meta"]["eot"], n, P, generator, device)


def repeat_segments(val, eot, n, P, generator, device="cpu"):
    """text_repeat_batch on any token stream (e.g. a transfer corpus), with segment length P."""
    c = np.concatenate([[0], np.cumsum(np.asarray(val) == eot)])
    starts = np.arange(len(val) - P + 1)
    valid = starts[c[starts + P] == c[starts]]
    assert len(valid) >= 2 * n, "validation stream too short for the repeat probe"
    pick = valid[torch.randint(0, len(valid), (2 * n,), generator=generator).numpy()]
    A, B = windows(val, pick[:n].tolist(), P), windows(val, pick[n:].tolist(), P)
    perm = torch.stack([torch.randperm(P, generator=generator) for _ in range(n)])
    shuf = torch.gather(B, 1, perm)
    e = torch.full((n, 1), eot, dtype=torch.long)
    tok = torch.cat([torch.cat([e, A, B], 1), torch.cat([e, shuf, B], 1), torch.cat([e, B, B], 1)])
    return dict(tokens=tok.to(device), n=n, seg_len=P)

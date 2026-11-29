"""Mix tokenized text directories (same tokenizer) into one training corpus, e.g. TinyStories + web text.
Usage: python scripts/mix_text.py --out results/text/ts_web --dirs results/text/tinystories results/text/web \
           --max-tokens 0 0 --val-from results/text/tinystories
  --max-tokens  per directory: use at most this many training tokens (0 = all), cut at a document boundary
  --val-from    the validation stream to keep (default: the first directory), so text metrics and probes stay
                comparable with runs on that corpus; every other directory's val.npy is kept as val_<name>.npy
Training windows are uniform over the concatenated stream, so each corpus's share of training equals its share of
the tokens (meta.json records it). Documents never mix: every document still ends with the end-of-text token.
Then shrink the vocabulary with scripts/compact_vocab.py (counts are over the mixed stream)."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.text_data import probe_pool

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--max-tokens", nargs="*", type=float, default=None)
    ap.add_argument("--val-from", default=None)
    a = ap.parse_args()
    limits = a.max_tokens or [0] * len(a.dirs)
    assert len(limits) == len(a.dirs)
    metas = [json.load(open(os.path.join(d, "meta.json"))) for d in a.dirs]
    assert len({(m["tokenizer"], m["vocab"], m["eot"]) for m in metas}) == 1, "directories must share a tokenizer"
    eot, vocab = metas[0]["eot"], metas[0]["vocab"]
    parts, shares = [], {}
    for d, lim in zip(a.dirs, limits):
        arr = np.load(os.path.join(d, "train.npy"), mmap_mode="r")
        if lim and lim < len(arr):
            ends = np.nonzero(np.asarray(arr[:int(lim)]) == eot)[0]
            arr = arr[:int(ends[-1]) + 1]
        parts.append(np.asarray(arr))
        shares[os.path.basename(d.rstrip("/"))] = len(arr)
    train = np.concatenate(parts)
    total = len(train)
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "train.npy"), train)
    val_from = a.val_from or a.dirs[0]
    np.save(os.path.join(a.out, "val.npy"), np.load(os.path.join(val_from, "val.npy")))
    for d in a.dirs:
        if os.path.abspath(d) != os.path.abspath(val_from):
            np.save(os.path.join(a.out, f"val_{os.path.basename(d.rstrip('/'))}.npy"), np.load(os.path.join(d, "val.npy")))
    counts = np.bincount(train, minlength=vocab)
    np.save(os.path.join(a.out, "counts.npy"), counts)
    pool = probe_pool(counts, 100, 100, exclude=[eot])
    meta = dict(tokenizer=metas[0]["tokenizer"], vocab=vocab, eot=eot, mixed_from=a.dirs, val_from=val_from,
                n_train_tokens=int(total), token_shares={k: v / total for k, v in shares.items()},
                n_val_tokens=int(len(np.load(os.path.join(a.out, "val.npy"), mmap_mode="r"))),
                distinct_train_tokens=int((counts > 0).sum()), probe_rule=dict(top_exclude=100, min_count=100),
                n_probe_tokens=len(pool), probe_tokens=pool)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"))
    print(json.dumps({k: v for k, v in meta.items() if k != "probe_tokens"}, indent=1))
    s = np.sort(counts)[::-1]
    for k in (8192, 16384, 32768):
        print(f"top-{k} coverage {s[:k].sum() / s.sum():.4f}")

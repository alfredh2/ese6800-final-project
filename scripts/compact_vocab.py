"""Remap a tokenized text directory onto a smaller vocabulary (cheaper unembedding; see src/text_data.compact_vocab).
Usage: python scripts/compact_vocab.py --src results/text/tinystories --out results/text/ts8k --vocab 8192
The vocab - 2 most frequent tokens keep their identity (new ids in frequency order), all others become UNK
(id vocab - 2), end-of-text is id vocab - 1. On TinyStories with GPT-2 BPE, 8,190 tokens cover 99.8% of the stream.
Probe pool: frequency ranks [--top-exclude, --max-rank) of the new vocabulary, UNK and end-of-text excluded."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.text_data import compact_vocab, probe_pool

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vocab", type=int, default=8192)
    ap.add_argument("--top-exclude", type=int, default=50)
    ap.add_argument("--max-rank", type=int, default=2000)
    ap.add_argument("--min-count", type=int, default=100)
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.src, "meta.json")))
    counts = np.load(os.path.join(a.src, "counts.npy"))
    table, kept = compact_vocab(counts, a.vocab, meta["eot"])
    os.makedirs(a.out, exist_ok=True)
    for split in ("train", "val"):
        arr = np.load(os.path.join(a.src, f"{split}.npy"), mmap_mode="r")
        out = np.empty(len(arr), dtype=np.uint16)
        for i in range(0, len(arr), 1 << 24):
            out[i:i + (1 << 24)] = table[np.asarray(arr[i:i + (1 << 24)])]
        np.save(os.path.join(a.out, f"{split}.npy"), out)
        if split == "train":
            new_counts = np.bincount(out, minlength=a.vocab)
    for extra in sorted(f for f in os.listdir(a.src) if f.startswith("val_") and f.endswith(".npy")):
        np.save(os.path.join(a.out, extra), table[np.load(os.path.join(a.src, extra))])   # e.g. val_web.npy (mix_text)
    unk, eot = a.vocab - 2, a.vocab - 1
    pool = probe_pool(new_counts, a.top_exclude, a.min_count, exclude=[unk, eot], max_rank=a.max_rank)
    np.save(os.path.join(a.out, "counts.npy"), new_counts)
    m = dict(meta, vocab=a.vocab, eot=eot, unk=unk, compacted_from=a.src, original_vocab=meta["vocab"],
             kept=[int(k) for k in kept], unk_fraction=float(new_counts[unk] / new_counts.sum()),
             probe_rule=dict(top_exclude=a.top_exclude, max_rank=a.max_rank, min_count=a.min_count),
             n_probe_tokens=len(pool), probe_tokens=pool)
    json.dump(m, open(os.path.join(a.out, "meta.json"), "w"))
    print(json.dumps({k: v for k, v in m.items() if k not in ("probe_tokens", "kept")}, indent=1))

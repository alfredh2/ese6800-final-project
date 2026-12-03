"""Tokenize a story corpus into a text directory for the sequence experiments (see src/text_data.py).
Usage:
  python scripts/tokenize_text.py --out results/text/tinystories                       # full TinyStories (HF hub)
  python scripts/tokenize_text.py --out results/text/ts_small --max-train 20000 --max-val 2000   # a slice
  python scripts/tokenize_text.py --out DIR --text-file train.txt --val-file val.txt   # local files, stories
                                                                                        # separated by --sep
  python scripts/tokenize_text.py --out results/text/web --dataset HuggingFaceFW/fineweb --config sample-10BT       --val-split holdout --max-train 500000 --max-val 5000      # web text: no validation split, so the first
                                                                 # --max-val documents are held out
Tokenizer: GPT-2 BPE via tiktoken (50,257 tokens; end-of-text id 50256 appended after every story).
Probe pool: tokens seen >= --min-count times in the training stream, minus the --top-exclude most frequent."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.text_data import encode_stories, probe_pool


def hf_stories(name, split, limit, config=None, skip=0):
    from datasets import load_dataset
    ds = load_dataset(name, config, split=split, streaming=True)
    for i, ex in enumerate(ds):
        if i < skip:
            continue
        if limit and i >= skip + limit:
            break
        yield ex["text"]


def file_stories(path, sep, limit):
    parts = [p.strip() for p in open(path, encoding="utf-8").read().split(sep)]
    parts = [p for p in parts if p]
    return parts[:limit] if limit else parts


def encode_all(stories, enc, chunk=2000):
    out, n, batch = [], 0, []
    encode_batch = lambda texts: enc.encode_ordinary_batch(texts, num_threads=os.cpu_count() or 1)
    for s in stories:
        batch.append(s)
        if len(batch) == chunk:
            out.append(encode_stories(batch, encode_batch, enc.eot_token)); n += len(batch); batch = []
            if n % 100000 == 0:
                print(f"  {n} stories", flush=True)
    if batch:
        out.append(encode_stories(batch, encode_batch, enc.eot_token)); n += len(batch)
    return (np.concatenate(out) if out else np.zeros(0, np.uint16)), n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--dataset", default="roneneldan/TinyStories")
    ap.add_argument("--config", default=None, help="dataset configuration name (e.g. sample-10BT for FineWeb)")
    ap.add_argument("--val-split", default="validation", help="'holdout': take validation documents from the start "
                    "of the train split (requires --max-val) and train on the documents after them")
    ap.add_argument("--max-train", type=int, default=0, help="number of training stories (0 = all)")
    ap.add_argument("--max-val", type=int, default=0, help="number of validation stories (0 = all)")
    ap.add_argument("--text-file", default=None)
    ap.add_argument("--val-file", default=None)
    ap.add_argument("--sep", default="<|endoftext|>")
    ap.add_argument("--top-exclude", type=int, default=100)
    ap.add_argument("--min-count", type=int, default=100)
    a = ap.parse_args()
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    if a.text_file:
        train_src = file_stories(a.text_file, a.sep, a.max_train)
        val_src = file_stories(a.val_file, a.sep, a.max_val)
    elif a.val_split == "holdout":
        assert a.max_val > 0, "--val-split holdout needs --max-val"
        train_src = hf_stories(a.dataset, "train", a.max_train, a.config, skip=a.max_val)
        val_src = hf_stories(a.dataset, "train", a.max_val, a.config)
    else:
        train_src = hf_stories(a.dataset, "train", a.max_train, a.config)
        val_src = hf_stories(a.dataset, a.val_split, a.max_val, a.config)
    train, n_train = encode_all(train_src, enc)
    val, n_val = encode_all(val_src, enc)
    counts = np.bincount(train, minlength=enc.n_vocab)
    pool = probe_pool(counts, a.top_exclude, a.min_count, exclude=[enc.eot_token])
    np.save(os.path.join(a.out, "train.npy"), train)
    np.save(os.path.join(a.out, "val.npy"), val)
    np.save(os.path.join(a.out, "counts.npy"), counts)
    meta = dict(tokenizer="gpt2", vocab=enc.n_vocab, eot=enc.eot_token, source=a.text_file or a.dataset, config=a.config, val_split=a.val_split,
                n_train_tokens=int(len(train)), n_val_tokens=int(len(val)), n_train_stories=n_train,
                n_val_stories=n_val, distinct_train_tokens=int((counts > 0).sum()),
                probe_rule=dict(top_exclude=a.top_exclude, min_count=a.min_count), n_probe_tokens=len(pool),
                probe_tokens=pool)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"))
    print(json.dumps({k: v for k, v in meta.items() if k != "probe_tokens"}, indent=1))
    print(f"done in {time.time() - t0:.0f} s")

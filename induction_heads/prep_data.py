"""Download and tokenize the text corpora (GPT-2 BPE via tiktoken; needs requirements-data.txt and internet).

  python induction_heads/prep_data.py [--out results/induction_heads/corpora] [--tinystories_8k]

Builds, skipping any directory that already has a meta.json:
  tinystories   all of roneneldan/TinyStories (train: 2.1M stories, 474M tokens; validation split)
  web           HuggingFaceFW/fineweb sample-10BT: the first 5,000 documents are held out for validation, the next
                600,000 are training text (415M tokens)
  mix           tinystories + web training text (889M tokens, 47% web); validation stays TinyStories, the web
                validation stream is kept as val_web.npy
  mix_32k       mix remapped onto a 32,768-token vocabulary: the 32,766 most frequent tokens keep their identity,
                all others become an unknown token (0.8% of the mix). This is the training corpus.
  heldout       1.5M tokens each of held-out domains for evaluate.py: Wikipedia (WikiText-103 test), books (PG-19
                test; 40,000 characters per book after skipping 5,000), arXiv abstracts, Python code
  tinystories_8k  (--tinystories_8k) TinyStories alone on an 8,192-token vocabulary, for the TinyStories-only teacher
Datasets are streamed in their stored order without shuffling, so the same documents are selected every time (as long
as the Hugging Face dataset revisions are unchanged). Each corpus directory holds train.npy, val.npy, counts.npy and
meta.json (token counts and the probe-token pool used by the progress measures)."""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from src.text_data import compact_vocab, encode_stories, probe_pool

HELDOUT = {"wiki": ("Salesforce/wikitext", "wikitext-103-raw-v1", "test"),
           "code": ("codeparrot/codeparrot-clean-valid", None, "train"),
           "books": ("emozilla/pg19-test", None, "test"),
           "arxiv": ("gfissore/arxiv-abstracts-2021", None, "train")}
WIKI_TITLE = re.compile(r"^ = [^=].* = $")   # a WikiText article title line (sections use = = ... = =)


def stream(name, split, limit=0, config=None, skip=0):
    from datasets import load_dataset
    for i, ex in enumerate(load_dataset(name, config, split=split, streaming=True)):
        if i < skip:
            continue
        if limit and i >= skip + limit:
            break
        yield ex["text"]


def encode_all(texts, enc, chunk=2000):
    out, n, batch = [], 0, []
    encode_batch = lambda t: enc.encode_ordinary_batch(t, num_threads=os.cpu_count() or 1)
    for s in texts:
        batch.append(s)
        if len(batch) == chunk:
            out.append(encode_stories(batch, encode_batch, enc.eot_token)); n += len(batch); batch = []
            if n % 100000 == 0:
                print(f"  {n} documents", flush=True)
    if batch:
        out.append(encode_stories(batch, encode_batch, enc.eot_token)); n += len(batch)
    return (np.concatenate(out) if out else np.zeros(0, np.uint16)), n


def tokenize(out, dataset, config=None, holdout=0, max_train=0):
    """holdout > 0: validation = the first `holdout` training documents (for datasets without a validation split)."""
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    if holdout:
        train_src, val_src = stream(dataset, "train", max_train, config, skip=holdout), stream(dataset, "train", holdout, config)
    else:
        train_src, val_src = stream(dataset, "train", max_train, config), stream(dataset, "validation", 0, config)
    train, n_train = encode_all(train_src, enc)
    val, n_val = encode_all(val_src, enc)
    counts = np.bincount(train, minlength=enc.n_vocab)
    pool = probe_pool(counts, 100, 100, exclude=[enc.eot_token])
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "train.npy"), train)
    np.save(os.path.join(out, "val.npy"), val)
    np.save(os.path.join(out, "counts.npy"), counts)
    return dict(tokenizer="gpt2", vocab=enc.n_vocab, eot=enc.eot_token, source=dataset, config=config,
                val_split="holdout" if holdout else "validation", n_train_tokens=int(len(train)), n_val_tokens=int(len(val)),
                n_train_stories=n_train, n_val_stories=n_val, distinct_train_tokens=int((counts > 0).sum()),
                probe_rule=dict(top_exclude=100, min_count=100), n_probe_tokens=len(pool), probe_tokens=pool)


def mix(out, dirs):
    """Concatenate training streams; validation from the first directory, the others' kept as val_<name>.npy."""
    metas = [json.load(open(os.path.join(d, "meta.json"))) for d in dirs]
    eot, vocab = metas[0]["eot"], metas[0]["vocab"]
    parts = [np.load(os.path.join(d, "train.npy")) for d in dirs]
    train = np.concatenate(parts)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "train.npy"), train)
    np.save(os.path.join(out, "val.npy"), np.load(os.path.join(dirs[0], "val.npy")))
    for d in dirs[1:]:
        np.save(os.path.join(out, f"val_{os.path.basename(d.rstrip('/'))}.npy"), np.load(os.path.join(d, "val.npy")))
    counts = np.bincount(train, minlength=vocab)
    np.save(os.path.join(out, "counts.npy"), counts)
    pool = probe_pool(counts, 100, 100, exclude=[eot])
    return dict(tokenizer=metas[0]["tokenizer"], vocab=vocab, eot=eot, mixed_from=dirs, val_from=dirs[0],
                n_train_tokens=int(len(train)), token_shares={os.path.basename(d.rstrip("/")): len(p) / len(train) for d, p in zip(dirs, parts)},
                n_val_tokens=int(len(np.load(os.path.join(out, "val.npy"), mmap_mode="r"))),
                distinct_train_tokens=int((counts > 0).sum()), probe_rule=dict(top_exclude=100, min_count=100),
                n_probe_tokens=len(pool), probe_tokens=pool)


def compact(out, src, vocab):
    """The vocab - 2 most frequent tokens keep their identity (new ids in frequency order), all others become UNK
    (id vocab - 2); end-of-text is id vocab - 1. Probe pool: frequency ranks 50-2000 of the new vocabulary."""
    meta = json.load(open(os.path.join(src, "meta.json")))
    table, kept = compact_vocab(np.load(os.path.join(src, "counts.npy")), vocab, meta["eot"])
    os.makedirs(out, exist_ok=True)
    for split in ("train", "val"):
        arr = np.load(os.path.join(src, f"{split}.npy"), mmap_mode="r")
        new = np.empty(len(arr), dtype=np.uint16)
        for i in range(0, len(arr), 1 << 24):
            new[i:i + (1 << 24)] = table[np.asarray(arr[i:i + (1 << 24)])]
        np.save(os.path.join(out, f"{split}.npy"), new)
        if split == "train":
            counts = np.bincount(new, minlength=vocab)
    for extra in sorted(f for f in os.listdir(src) if f.startswith("val_") and f.endswith(".npy")):
        np.save(os.path.join(out, extra), table[np.load(os.path.join(src, extra))])
    unk, eot = vocab - 2, vocab - 1
    pool = probe_pool(counts, 50, 100, exclude=[unk, eot], max_rank=2000)
    np.save(os.path.join(out, "counts.npy"), counts)
    return dict(meta, vocab=vocab, eot=eot, unk=unk, compacted_from=src, original_vocab=meta["vocab"],
                kept=[int(k) for k in kept], unk_fraction=float(counts[unk] / counts.sum()),
                probe_rule=dict(top_exclude=50, max_rank=2000, min_count=100), n_probe_tokens=len(pool), probe_tokens=pool)


def heldout_documents(name):
    from datasets import load_dataset
    ds = load_dataset(*HELDOUT[name][:2], split=HELDOUT[name][2], streaming=True)
    if name == "wiki":
        art = []
        for ex in ds:
            if WIKI_TITLE.match(ex["text"].rstrip("\n")) and art:
                yield "".join(art).strip()
                art = []
            art.append(ex["text"])
        if art:
            yield "".join(art).strip()
        return
    for ex in ds:
        if name == "code":
            yield ex["content"]
        elif name == "books":
            yield ex["text"][5000:45000]
        else:
            yield ex["title"].strip() + "\n\n" + ex["abstract"].strip()


def heldout(out, tokens=1_500_000):
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    os.makedirs(out, exist_ok=True)
    info = {}
    for name in HELDOUT:
        ids, n_docs = [], 0
        for doc in heldout_documents(name):
            if not doc.strip():
                continue
            ids.extend(enc.encode_ordinary(doc) + [enc.eot_token])
            n_docs += 1
            if len(ids) >= tokens:
                break
        arr = np.array(ids[:tokens], dtype=np.uint16)
        np.save(os.path.join(out, f"{name}.npy"), arr)
        info[name] = dict(source=HELDOUT[name], docs=n_docs, tokens=int(len(arr)))
        print(name, info[name], flush=True)
    return info


def build(path, make):
    if os.path.exists(os.path.join(path, "meta.json")):
        print("exists:", path)
        return
    print("building", path, flush=True)
    meta = make()
    json.dump(meta, open(os.path.join(path, "meta.json"), "w"))
    print({k: v for k, v in meta.items() if k not in ("probe_tokens", "kept")}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="results/induction_heads/corpora")
    ap.add_argument("--tinystories_8k", action="store_true", help="also build the TinyStories-only corpus")
    a = ap.parse_args()
    d = lambda name: os.path.join(a.out, name)
    build(d("tinystories"), lambda: tokenize(d("tinystories"), "roneneldan/TinyStories"))
    build(d("web"), lambda: tokenize(d("web"), "HuggingFaceFW/fineweb", "sample-10BT", holdout=5000, max_train=600000))
    build(d("mix"), lambda: mix(d("mix"), [d("tinystories"), d("web")]))
    build(d("mix_32k"), lambda: compact(d("mix_32k"), d("mix"), 32768))
    build(d("heldout"), lambda: heldout(d("heldout")))
    if a.tinystories_8k:
        build(d("tinystories_8k"), lambda: compact(d("tinystories_8k"), d("tinystories"), 8192))

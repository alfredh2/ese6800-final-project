"""Tokenize held-out transfer corpora (distributions the text students never trained on) for scripts/transfer_eval.py.
Usage: python scripts/tokenize_transfer.py --out results/text/transfer [--sets wiki code books arxiv] [--tokens 1500000]
Each set becomes OUT/<set>.npy: GPT-2 BPE ids (tiktoken), documents separated by end-of-text (50256), stopping once
--tokens tokens are collected (documents are streamed in the source's order, so the result is deterministic):
  wiki   WikiText-103 test split (Salesforce/wikitext, raw): encyclopedic prose; one document per article
  code   Python files (codeparrot/codeparrot-clean-valid): source code
  books  PG-19 test split (emozilla/pg19-test): 19th/early-20th-century books; --book-chars characters from each book
         after skipping its first --book-skip characters (the Project Gutenberg header), so many books contribute
  arxiv  arXiv abstracts (gfissore/arxiv-abstracts-2021): scientific prose; title + abstract per document
OUT/info.json records the sources, document and token counts."""
import argparse
import json
import os
import re

import numpy as np

SOURCES = {"wiki": ("Salesforce/wikitext", "wikitext-103-raw-v1", "test"),
           "code": ("codeparrot/codeparrot-clean-valid", None, "train"),
           "books": ("emozilla/pg19-test", None, "test"),
           "arxiv": ("gfissore/arxiv-abstracts-2021", None, "train")}
HEADING = re.compile(r"^ = [^=].* = $")   # a WikiText article title line (sections use = = ... = =)


def documents(name, a):
    from datasets import load_dataset
    ds = load_dataset(*SOURCES[name][:2], split=SOURCES[name][2], streaming=True)
    if name == "wiki":
        art = []
        for ex in ds:
            line = ex["text"]
            if HEADING.match(line.rstrip("\n")) and art:
                yield "".join(art).strip()
                art = []
            art.append(line)
        if art:
            yield "".join(art).strip()
    else:
        for ex in ds:
            if name == "code":
                yield ex["content"]
            elif name == "books":
                yield ex["text"][a.book_skip:a.book_skip + a.book_chars]
            else:
                yield ex["title"].strip() + "\n\n" + ex["abstract"].strip()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sets", nargs="+", default=list(SOURCES))
    ap.add_argument("--tokens", type=int, default=1_500_000)
    ap.add_argument("--book-skip", type=int, default=5000)
    ap.add_argument("--book-chars", type=int, default=40000)
    a = ap.parse_args()
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    os.makedirs(a.out, exist_ok=True)
    info = {}
    for name in a.sets:
        ids, n_docs = [], 0
        for doc in documents(name, a):
            if not doc.strip():
                continue
            ids.extend(enc.encode_ordinary(doc) + [enc.eot_token])
            n_docs += 1
            if len(ids) >= a.tokens:
                break
        arr = np.array(ids[:a.tokens], dtype=np.uint16)
        np.save(os.path.join(a.out, f"{name}.npy"), arr)
        info[name] = dict(source=SOURCES[name], docs=n_docs, tokens=int(len(arr)),
                          mean_doc_tokens=round(len(arr) / max(n_docs, 1), 1))
        print(name, info[name], flush=True)
    old = json.load(open(os.path.join(a.out, "info.json"))) if os.path.exists(os.path.join(a.out, "info.json")) else {}
    old.update(info)
    old["settings"] = dict(tokens=a.tokens, book_skip=a.book_skip, book_chars=a.book_chars, tokenizer="gpt2")
    json.dump(old, open(os.path.join(a.out, "info.json"), "w"), indent=1)

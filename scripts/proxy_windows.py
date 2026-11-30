"""Teacher-free priority scores for the windows of a scripts/score_windows.py file: the share of each window's targets
that the 1-token induction rule predicts (the token that followed the most recent earlier occurrence of the current
token is the next token; end-of-text keys and targets excluded, as in scripts/circuit_attribution.py prefix_rule).
Usage: python scripts/proxy_windows.py --scored results/text/priority_B_l1.npz --text-dir results/text/ts_web_32k \
           --out results/text/priority_ind1.npz
Saved: offsets (the same windows), ind1, flops = 0 (no model is run) and seconds (wall-clock), for
train.priority_key: ind1. Also prints the Spearman correlation of ind1 with the scored file's B and loss."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from src.text_data import load_text


def ind1_hits(tok, eot):
    """[N, L-1] bool, vectorized: position j's target tok[j+1] equals the token after the last earlier tok[j]."""
    N, L = tok.shape
    key = (np.arange(N)[:, None] * (int(tok.max()) + 1) + tok).ravel()
    order = np.argsort(key, kind="stable")              # within a key, positions stay in increasing order
    prev = np.full(N * L, -1)
    same = key[order[1:]] == key[order[:-1]]
    prev[order[1:][same]] = order[:-1][same]
    prev = prev.reshape(N, L)[:, :-1] - (np.arange(N) * L)[:, None]   # flat index -> position in the row
    has = prev >= 0
    nxt = np.take_along_axis(tok, np.where(has, prev + 1, 0), 1)
    return has & (tok[:, :-1] != eot) & (tok[:, 1:] != eot) & (nxt == tok[:, 1:])


def spearman(a, b):
    r = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return float(np.corrcoef(r(a), r(b))[0, 1])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", required=True)
    ap.add_argument("--text-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=4096)
    a = ap.parse_args()
    t0 = time.time()
    z = np.load(a.scored)
    T = load_text(a.text_dir)
    arr, eot, L = T["train"], T["meta"]["eot"], int(z["seq_len"])
    off = z["offsets"]
    ind1 = np.empty(len(off), np.float32)
    for i in range(0, len(off), a.batch):
        tok = np.stack([np.asarray(arr[o:o + L], dtype=np.int64) for o in off[i:i + a.batch]])
        ok = tok[:, 1:] != eot
        ind1[i:i + a.batch] = ind1_hits(tok, eot).sum(1) / np.maximum(ok.sum(1), 1)
    np.savez(a.out, offsets=off, ind1=ind1, flops=0.0, seconds=time.time() - t0, seq_len=L, source=a.scored)
    print(f"ind1 mean {ind1.mean():.3f}; top-10% threshold {np.quantile(ind1, 0.9):.3f}; "
          f"rho(ind1, B) {spearman(ind1, z['B']):+.3f}; rho(ind1, loss) {spearman(ind1, z['loss']):+.3f}")
    print("wrote", a.out)

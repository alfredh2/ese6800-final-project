"""How much does a corpus reward induction? Applies fixed induction rules to validation windows and counts how often
they predict the next token, overall and where the corpus's own most-likely bigram continuation is wrong (the part a
bigram model cannot get, so induction is needed rather than merely available).
Usage: python scripts/induction_signal.py TEXT_DIR [TEXT_DIR ...] [--window 512] [--max-windows 3000] [--bigram-tokens 6e7]
Rules (the most recent earlier match inside the window; end-of-text positions skipped):
  ind1  predict the token that followed the last earlier occurrence of the current token
  ind2  the same, matching the last two tokens
Columns: fires = share of positions where ind1 applies; prec = its precision when it fires; ok = share of positions it
predicts; ok>bigram = ... and the bigram argmax does not; likewise for ind2."""
import argparse
import json
import os

import numpy as np


def bigram_argmax(arr, vocab):
    a, b = arr[:-1].astype(np.int64), arr[1:].astype(np.int64)
    u, c = np.unique(a * vocab + b, return_counts=True)
    first, second = u // vocab, u % vocab
    order = np.lexsort((-c, first))
    f, s = first[order], second[order]
    head = np.r_[True, f[1:] != f[:-1]]
    out = np.full(vocab, -1, dtype=np.int64)
    out[f[head]] = s[head]
    return out


def signal(text_dir, window, max_windows, bigram_tokens):
    meta = json.load(open(os.path.join(text_dir, "meta.json")))
    V, eot = meta["vocab"], meta["eot"]
    train = np.load(os.path.join(text_dir, "train.npy"), mmap_mode="r")
    big = bigram_argmax(np.asarray(train[:int(bigram_tokens)]), V)
    val = np.load(os.path.join(text_dir, "val.npy")).astype(np.int64)
    stride = max(window, (len(val) - window) // max_windows)
    n = fired = ok1 = ok1b = ok2 = ok2b = 0
    for s in range(0, len(val) - window, stride):
        w = val[s:s + window].tolist()
        last, last2 = {}, {}
        for i in range(1, window - 1):
            t, nxt = w[i], w[i + 1]
            if t != eot and nxt != eot:
                n += 1
                if t in last:
                    fired += 1
                    if w[last[t] + 1] == nxt:
                        ok1 += 1
                        ok1b += big[t] != nxt
                k = (w[i - 1], t)
                if k in last2 and w[last2[k] + 1] == nxt:
                    ok2 += 1
                    ok2b += big[t] != nxt
            last[t] = i
            last2[(w[i - 1], t)] = i
    return dict(positions=n, fires=fired / n, prec=ok1 / max(fired, 1), ok1=ok1 / n, ok1_beyond_bigram=ok1b / n,
                ok2=ok2 / n, ok2_beyond_bigram=ok2b / n)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--max-windows", type=int, default=3000)
    ap.add_argument("--bigram-tokens", type=float, default=6e7)
    a = ap.parse_args()
    print(f"{'corpus':<28} {'positions':>9} {'fires':>6} {'prec':>6} {'ok1':>6} {'ok1>bigram':>10} {'ok2':>6} {'ok2>bigram':>10}")
    for d in a.dirs:
        r = signal(d, a.window, a.max_windows, a.bigram_tokens)
        print(f"{os.path.basename(d.rstrip('/')):<28} {r['positions']:>9} {r['fires']:6.3f} {r['prec']:6.3f} {r['ok1']:6.3f} "
              f"{r['ok1_beyond_bigram']:10.3f} {r['ok2']:6.3f} {r['ok2_beyond_bigram']:10.3f}", flush=True)

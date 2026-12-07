"""Held-out evaluation (report Fig. 6): next-token loss of each run's final checkpoint on the training mix's validation
streams (TinyStories, web) and on held-out domains it never trained on (Wikipedia, books, arXiv, code).

  python induction_heads/evaluate.py results/induction_heads/teacher results/induction_heads/students/* \
      --out results/induction_heads/heldout_eval.jsonl

Every run is scored on the same 128 random 512-token windows per domain (end-of-text and unknown-token targets
excluded). Held-out text is in GPT-2 token ids (prep_data.py) and is mapped onto the run's vocabulary; tokens outside
it become the unknown token. One jsonl row per run and domain; rows already in --out are skipped."""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import torch
from src.analysis.loading import checkpoint_steps
from src.seq_data import lm_losses
from src.seq_train import load_seq_model, run_seq_config
from src.text_data import load_text, remap_tokens, sample_text_windows

GPT2_EOT = 50256


def domains(cfg, heldout_dir):
    """{name: token stream in the run's vocabulary}, in a fixed order (the window sampling depends on it)."""
    T = load_text(cfg.data.text_dir)
    sets = {"tinystories": np.asarray(T["val"]),
            "web": remap_tokens(np.load(os.path.join(T["meta"]["compacted_from"], "val_web.npy")), T["meta"], GPT2_EOT)}
    for f in sorted(glob.glob(os.path.join(heldout_dir, "*.npy"))):
        sets[os.path.basename(f)[:-4]] = remap_tokens(np.load(f), T["meta"], GPT2_EOT)
    return sets, T["meta"]


@torch.no_grad()
def mean_loss(model, tok, eot, unk, chunk=16):
    losses = torch.cat([lm_losses(model(tok[i:i + chunk]), tok[i:i + chunk]) for i in range(0, len(tok), chunk)]).cpu()
    tgt = tok[:, 1:].cpu()
    ok = (tgt != eot) & (tgt != unk)
    return float(losses[ok].mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run directories")
    ap.add_argument("--heldout", default="results/induction_heads/corpora/heldout", help="held-out domains from prep_data.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    done = {(r["run"], r["set"]) for r in map(json.loads, open(a.out))} if os.path.exists(a.out) else set()
    cache = {}
    with open(a.out, "a") as f:
        for run in a.runs:
            name = os.path.basename(os.path.normpath(run))
            cfg = run_seq_config(run)
            key = (cfg.data.text_dir, cfg.data.seq_len)
            if key not in cache:
                sets, meta = domains(cfg, a.heldout)
                cache[key] = {n: (sample_text_windows(arr, 128, cfg.data.seq_len, torch.Generator().manual_seed(777 + i)),
                                  meta["eot"], meta["unk"]) for i, (n, arr) in enumerate(sets.items())}
            todo = [n for n in cache[key] if (name, n) not in done]
            if not todo:
                continue
            step = checkpoint_steps(run)[-1]
            m, _ = load_seq_model(run, step, device=a.device)
            for n in todo:
                win, eot, unk = cache[key][n]
                f.write(json.dumps(dict(run=name, step=step, set=n, loss=mean_loss(m, win.to(a.device), eot, unk))) + "\n")
                f.flush()
            print(f"{name} (step {step}): {', '.join(todo)}", flush=True)
    print("wrote", a.out)

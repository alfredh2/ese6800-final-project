"""Token-level formation (A) and usage (B) scores of a text run's induction circuit (src/analysis/attribution.py),
on a pool of held-out windows. Writes an .npz for scripts/plot_attribution_windows.py (report Fig. 3).
Usage:
  python scripts/circuit_attribution.py --run results/text/mix_32k_d512 --final 20000 \
      --steps 1000 1500 2000 2500 3000 --opt-run results/text/mix_replay --circuit 0.7 1.6 1.0 \
      --extra-val results/text/ts_web/val_web.npy --n-windows 256 --out results/text/attribution_mix.npz
  --steps     checkpoints inside the formation window, where A is computed (weights: their learning rates)
  --opt-run   a run with optimizer state at those steps (e.g. an exact replay with dense optimizer checkpoints);
              without it A uses the plain gradient (identity preconditioner)
  --circuit   layer.head entries; B is computed for the whole circuit, for its layer-0 heads and its layer>=1 heads
  --extra-val a second validation stream in the original tokenizer's ids (e.g. the web half of a mix), remapped onto
              the run's compact vocabulary; windows from it are labelled corpus 1 (the run's own val.npy is corpus 0)
Progress measures for A: each layer-0 circuit head's previous-token score ("prev"), each layer>=1 circuit head's
prefix-matching score ("ind"), and the behavioral induction gain on repeated text ("behavior").
Saved per token ([windows, L-1]): B_all / B_l0 / B_l1, loss_final, A_<measure>_<step>, loss_<step>, ind1 / ind2 (the
1- and 2-token prefix-match induction rule predicts the token), plus window corpus labels and the windows."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from src.analysis.attribution import (adam_preconditioner, formation_direction, formation_scores, reference_means,
                                      token_losses, usage_scores)
from src.seq_train import load_seq_model, run_seq_config
from src.text_data import load_text, remap_tokens, story_starts, text_repeat_batch, windows


def pick_windows(arr, eot, n, L, seed):
    starts = story_starts(arr, eot)
    starts = starts[starts <= len(arr) - L]
    g = np.random.default_rng(seed)
    return windows(arr, np.sort(g.choice(starts, size=n, replace=False)).tolist(), L)


def prefix_rule(tok, k, eot):
    """[N, L-1] bool: the most recent earlier occurrence of the k tokens ending at position j was followed by
    tokens[j+1] (and neither the target nor the key involves end-of-text)."""
    out = np.zeros((tok.shape[0], tok.shape[1] - 1), dtype=bool)
    for b, row in enumerate(tok.tolist()):
        last = {}
        for j in range(k - 1, len(row) - 1):
            key = tuple(row[j - k + 1:j + 1])
            if eot not in key and row[j + 1] != eot and key in last:
                out[b, j] = row[last[key] + 1] == row[j + 1]
            last[key] = j
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--final", type=int, required=True)
    ap.add_argument("--steps", type=int, nargs="+", required=True)
    ap.add_argument("--opt-run", default=None)
    ap.add_argument("--circuit", nargs="+", required=True)
    ap.add_argument("--extra-val", default=None)
    ap.add_argument("--extra-eot", type=int, default=50256)
    ap.add_argument("--n-windows", type=int, default=256, help="per corpus")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = a.device
    cfg = run_seq_config(a.run)
    T = load_text(cfg.data.text_dir)
    meta, eot, L = T["meta"], T["meta"]["eot"], cfg.data.seq_len
    circuit = [tuple(int(x) for x in c.split(".")) for c in a.circuit]
    parts, corpus = [pick_windows(T["val"], eot, a.n_windows, L, a.seed)], [np.zeros(a.n_windows, int)]
    if a.extra_val:
        extra = remap_tokens(np.load(a.extra_val), meta, a.extra_eot)
        parts.append(pick_windows(extra, eot, a.n_windows, L, a.seed + 1))
        corpus.append(np.ones(a.n_windows, int))
    tok = torch.cat(parts).to(dev)
    out = dict(tokens=tok.cpu().numpy().astype(np.int32), corpus=np.concatenate(corpus),
               ind1=prefix_rule(tok.cpu().numpy(), 1, eot), ind2=prefix_rule(tok.cpu().numpy(), 2, eot),
               target_eot=(tok[:, 1:] == eot).cpu().numpy())
    print(f"pool: {tok.shape[0]} windows x {L - 1} targets", flush=True)

    m, _ = load_seq_model(a.run, a.final, device=dev)
    means = reference_means(m, tok)
    out["loss_final"] = token_losses(m, tok).cpu().numpy()
    for name, heads in (("all", circuit), ("l0", [c for c in circuit if c[0] == 0]),
                        ("l1", [c for c in circuit if c[0] >= 1])):
        if heads:
            out[f"B_{name}"] = usage_scores(m, tok, heads, means=means).cpu().numpy()
            print(f"B_{name}: mean {out[f'B_{name}'].mean():+.4f}", flush=True)

    rep = text_repeat_batch(cfg.data, 32, torch.Generator().manual_seed(cfg.train.eval_seed + 3), dev)
    measures = [("prev", c) for c in circuit if c[0] == 0] + [("ind", c) for c in circuit if c[0] >= 1] + [("behavior", None)]
    rows = {r["step"]: r for r in map(json.loads, open(os.path.join(a.run, "metrics.jsonl")))}
    info = dict(run=a.run, final=a.final, steps=a.steps, circuit=a.circuit, opt_run=a.opt_run, measures={}, lr={})
    for s in a.steps:
        m, _ = load_seq_model(a.run, s, device=dev)
        P = None
        if a.opt_run:
            ck = torch.load(os.path.join(a.opt_run, "checkpoints", f"step_{s:07d}.pt"), map_location=dev)
            assert "optimizer" in ck, f"no optimizer state at step {s} in {a.opt_run}"
            P = adam_preconditioner(m, ck["optimizer"])
        out[f"loss_{s}"] = token_losses(m, tok).cpu().numpy()
        info["lr"][s] = rows[s]["lr"] if s in rows else None
        for kind, head in measures:
            name = kind if head is None else f"{kind}{head[0]}.{head[1]}"
            d, M = formation_direction(m, rep, kind, head, P)
            out[f"A_{name}_{s}"] = formation_scores(m, tok, d).cpu().numpy()
            info["measures"].setdefault(name, {})[s] = M
            print(f"step {s} {name}: M {M:.4f}  A mean {out[f'A_{name}_{s}'].mean():+.3e}", flush=True)
    np.savez_compressed(a.out, **out)
    json.dump(info, open(a.out.replace(".npz", ".json"), "w"), indent=1)
    print("wrote", a.out)

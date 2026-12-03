"""Score the windows of a scripts/score_windows.py file with the teacher's formation attribution A (src/analysis/
attribution.py) for pre-identified circuit heads: the oracle A-schedule (train.priority_key: A).
Usage: python scripts/score_windows_A.py --run results/text/mix_32k_d512 --opt-run results/text/mix_replay \
           --steps 1000 1500 2000 2500 3000 --measures prev:0.7 ind:1.6 --scored results/text/priority_B_l1.npz \
           --out results/text/priority_A_oracle.npz
At each checkpoint s of the teacher's formation window: d_s = sum over measures of P grad M / |P grad M| (each measure's
direction normalized to unit length, so the heads count equally; P = Adam's preconditioner from --opt-run at s), on
the repeated-text batch of scripts/circuit_attribution.py. A window's score at s = mean over its targets (end-of-text
excluded) of -dloss_t/dtheta . d_s (forward mode, fp16 autocast on CUDA); A = sum over s weighted by lr_s / max lr.
Saved: offsets (those of --scored), A, A_<step>, flops (the forward-mode passes, counted as 3 forwards per window and
checkpoint) and seconds (wall-clock), for comparison with B's scoring. Logged during the teacher's own training the
same quantity costs far less (per-window gradient dot products from the training backward pass); this script
is the post-hoc oracle."""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from src.analysis.attribution import adam_preconditioner, formation_direction, formation_scores
from src.seq_model import seq_forward_flops
from src.seq_train import load_seq_model, run_seq_config
from src.text_data import load_text, text_repeat_batch, windows

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--opt-run", required=True)
    ap.add_argument("--steps", type=int, nargs="+", required=True)
    ap.add_argument("--measures", nargs="+", required=True, help="kind:layer.head, e.g. prev:0.7 ind:1.6")
    ap.add_argument("--scored", required=True)
    ap.add_argument("--n-windows", type=int, default=0, help="score only the first n windows (0 = all)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_start = time.time()
    dev, amp = a.device, a.device == "cuda"
    cfg = run_seq_config(a.run)
    T = load_text(cfg.data.text_dir)
    arr, eot, L = T["train"], T["meta"]["eot"], cfg.data.seq_len
    z = np.load(a.scored)
    off = z["offsets"][:a.n_windows or None]
    measures = [(k, tuple(int(x) for x in h.split("."))) for k, h in (m.split(":") for m in a.measures)]
    rep = text_repeat_batch(cfg.data, 32, torch.Generator().manual_seed(cfg.train.eval_seed + 3), dev)
    rows = {r["step"]: r for r in map(json.loads, open(os.path.join(a.run, "metrics.jsonl")))}
    lr = {s: rows[s]["lr"] for s in a.steps}
    out, total, flops = {}, np.zeros(len(off), np.float64), 0.0
    for s in a.steps:
        m, _ = load_seq_model(a.run, s, device=dev)
        ck = torch.load(os.path.join(a.opt_run, "checkpoints", f"step_{s:07d}.pt"), map_location=dev)
        pre = adam_preconditioner(m, ck["optimizer"])
        d, Ms = None, {}
        for kind, head in measures:
            dk, M = formation_direction(m, rep, kind, head, pre)
            norm = float(torch.sqrt(sum((v.double() ** 2).sum() for v in dk.values())))
            dk = {k: v / norm for k, v in dk.items()}
            d = dk if d is None else {k: d[k] + dk[k] for k in d}
            Ms[f"{kind}{head[0]}.{head[1]}"] = M
        A = np.empty(len(off), np.float32)
        t0 = time.time()
        for i in range(0, len(off), a.batch):
            tok = windows(arr, off[i:i + a.batch].tolist(), L).to(dev)
            At = formation_scores(m, tok, d, chunk=a.chunk, amp=amp)
            ok = (tok[:, 1:] != eot).float()
            A[i:i + a.batch] = ((At * ok).sum(1) / ok.sum(1).clamp_min(1)).cpu().numpy()
            if (i // a.batch) % 200 == 0:
                print(f"step {s}: {i + len(tok)}/{len(off)} windows, {time.time() - t0:.0f} s", flush=True)
        out[f"A_{s}"] = A
        total += lr[s] / max(lr.values()) * A
        flops += 3 * seq_forward_flops(m, len(off))
        print(f"step {s}: measures {Ms}; A mean {A.mean():+.3e} sd {A.std():.3e}; {time.time() - t0:.0f} s", flush=True)
    seconds = time.time() - t_start
    np.savez(a.out, offsets=off, A=total.astype(np.float32), flops=flops, seconds=seconds, seq_len=L,
             steps=np.array(a.steps), measures=np.array(a.measures), run=a.run, **out)
    if len(off) == len(z["offsets"]):
        r = lambda x: np.argsort(np.argsort(x, kind="stable"), kind="stable")
        top = lambda x: x >= np.quantile(x, 0.9)
        for k in ("B", "loss"):
            print(f"rho(A, {k}) {np.corrcoef(r(total), r(z[k]))[0, 1]:+.3f}; top-10% overlap "
                  f"{(top(total) & top(z[k])).sum() / top(total).sum():.2f}")
    print(f"flops {flops:.3e}; {seconds:.0f} s; wrote {a.out}")

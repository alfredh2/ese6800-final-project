"""Score random training windows of a text corpus with a teacher's circuit usage B (src/analysis/attribution.py), for
a priority data schedule (train.priority_file in src/seq_train.py).
Usage: python scripts/score_windows.py --teacher results/text/mix_32k_d512 --step 22500 --circuit 1.6 1.0 \
           --n-windows 200000 --out results/text/priority_B_l1.npz
For each window (seq_len tokens at a uniform random offset of the training stream): B = mean over its targets (end-of-
text targets excluded) of loss with the circuit heads mean-ablated minus intact loss; also the teacher's mean loss
(key "loss", for a hard-data control schedule). Mean-ablation values come from --ref-windows separate windows.
The teacher runs in fp16 autocast (as it was trained). Saved: offsets, B, loss, flops (= 2 teacher forwards per
window) and seconds (wall-clock), the one-off cost charged to the scheduled student, and the settings."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from src.analysis.attribution import _token_ce, reference_means
from src.analysis.progress import head_ablation_hook
from src.seq_model import seq_forward_flops
from src.seq_train import load_seq_model
from src.text_data import load_text, windows

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--step", type=int, default=None)
    ap.add_argument("--circuit", nargs="+", required=True)
    ap.add_argument("--n-windows", type=int, default=200000)
    ap.add_argument("--ref-windows", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t_start = time.time()
    m, cfg = load_seq_model(a.teacher, a.step, device=a.device)
    T = load_text(cfg.data.text_dir)
    arr, eot, L = T["train"], T["meta"]["eot"], cfg.data.seq_len
    circuit = [tuple(int(x) for x in c.split(".")) for c in a.circuit]
    rng = np.random.default_rng(a.seed)
    amp = a.device == "cuda"
    ref = windows(arr, rng.integers(0, len(arr) - L + 1, a.ref_windows).tolist(), L).to(a.device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        means = reference_means(m, ref)
    hook = head_ablation_hook(circuit, "mean", means)
    offsets = rng.integers(0, len(arr) - L + 1, a.n_windows)
    B, loss = np.empty(a.n_windows, np.float32), np.empty(a.n_windows, np.float32)
    t0 = time.time()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        for i in range(0, a.n_windows, a.batch):
            x = windows(arr, offsets[i:i + a.batch].tolist(), L).to(a.device)
            ok = (x[:, 1:] != eot).float()
            l0 = _token_ce(m(x), x)
            l1 = _token_ce(m(x, z_hook=hook), x)
            n = ok.sum(1).clamp_min(1)
            B[i:i + a.batch] = (((l1 - l0) * ok).sum(1) / n).cpu().numpy()
            loss[i:i + a.batch] = ((l0 * ok).sum(1) / n).cpu().numpy()
            if (i // a.batch) % 500 == 0:
                print(f"{i + len(x)}/{a.n_windows} windows, {time.time() - t0:.0f} s", flush=True)
    flops = 2.0 * seq_forward_flops(m, a.n_windows)
    seconds = time.time() - t_start  # wall-clock incl. loading, the one-off time charged to the scheduled student
    np.savez(a.out, offsets=offsets, B=B, loss=loss, flops=flops, seconds=seconds, teacher=a.teacher, step=a.step or -1,
             circuit=np.array(a.circuit), seq_len=L)
    q = np.quantile(B, [0.1, 0.5, 0.9])
    print(f"B quantiles 10/50/90%: {q.round(3).tolist()}; mean loss {loss.mean():.3f}; corr(B, loss) "
          f"{np.corrcoef(B, loss)[0, 1]:+.3f}; flops {flops:.3e}; {time.time() - t0:.0f} s")
    print("wrote", a.out)
